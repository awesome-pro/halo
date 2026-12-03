"""Fused Blackwell Triton kernels for Inkling 2 / Inkling-2-Mini ``ShortConvolution`` and
``DynamicShortConvolution`` directly in BSHD/BTC layout with zero fp32 staging copies, zero transposes,
and zero ``[B, S, KV, D, K]`` unfold materialization."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_KERNEL_SIZE = 8
_MAX_HEAD_DIM = 256
_SHORT_BLOCK_T = 32
_SHORT_BLOCK_C = 128
_DYN_BLOCK_T = 32


# ---------------------------------------------------------------------------
# Fused ShortConvolution (B, S, C)
# y[b, t, c] = (x[b, t, c] + bias[c] + sum_{l=0}^{K-1} valid(t,l) * w[c, K-1-l] * x_m[b, t-l, c]) / sqrt(K + 1)
# ---------------------------------------------------------------------------

_SHORT_RUNTIME_ARGS = ("seq_len", "channels", "stride_xb", "stride_xs", "stride_mb", "scale")


@triton.jit(do_not_specialize=list(_SHORT_RUNTIME_ARGS))
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    channels,
    stride_xb,
    stride_xs,
    stride_mb,
    scale,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = t_offs < seq_len
    c_mask = c_offs < channels
    tc_mask = t_mask[:, None] & c_mask[None, :]
    t_offs64 = t_offs.to(tl.int64)
    c_offs64 = c_offs.to(tl.int64)

    x_base = b * stride_xb
    x0 = tl.load(x_ptr + x_base + t_offs64[:, None] * stride_xs + c_offs64[None, :], mask=tc_mask, other=0.0).to(
        tl.float32
    )
    acc = x0
    if HAS_BIAS:
        bias = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    if HAS_POS:
        pos_t = tl.load(pos_ptr + t_offs64, mask=t_mask, other=0).to(tl.int32)
    else:
        pos_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

    # Lag 0 reuses x0 directly
    w0 = tl.load(w_ptr + c_offs64 * K + (K - 1), mask=c_mask, other=0.0).to(tl.float32)
    if HAS_MASK:
        m0 = tl.load(mask_ptr + b * stride_mb + t_offs64, mask=t_mask, other=0) != 0
        acc = acc + tl.where(m0[:, None], x0 * w0[None, :], 0.0)
    else:
        acc = acc + x0 * w0[None, :]

    for lag in tl.static_range(1, K):
        src_t = t_offs - lag
        tap_valid = t_mask & (src_t >= 0)
        if HAS_POS:
            tap_valid = tap_valid & (pos_t >= lag)
        src_t64 = src_t.to(tl.int64)
        if HAS_MASK:
            m_src = tl.load(mask_ptr + b * stride_mb + src_t64, mask=tap_valid, other=0) != 0
            tap_valid = tap_valid & m_src
        w_l = tl.load(w_ptr + c_offs64 * K + (K - 1 - lag), mask=c_mask, other=0.0).to(tl.float32)
        x_src = tl.load(
            x_ptr + x_base + src_t64[:, None] * stride_xs + c_offs64[None, :],
            mask=tap_valid[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc + x_src * w_l[None, :]

    out = acc * scale
    out_offs = (b * seq_len + t_offs64[:, None]) * channels + c_offs64[None, :]
    tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=tc_mask)


@triton.jit(do_not_specialize=list(_SHORT_RUNTIME_ARGS) + ["stride_dyb", "stride_dys", "n_bt"])
def _short_conv_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    pdw_ptr,
    pdb_ptr,
    seq_len,
    channels,
    stride_xb,
    stride_xs,
    stride_dyb,
    stride_dys,
    stride_mb,
    scale,
    n_bt,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    grid_t = tl.num_programs(0).to(tl.int64)
    bt_idx = b * grid_t + pid_t.to(tl.int64)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = t_offs < seq_len
    c_mask = c_offs < channels
    tc_mask = t_mask[:, None] & c_mask[None, :]
    t_offs64 = t_offs.to(tl.int64)
    c_offs64 = c_offs.to(tl.int64)

    dy_base = b * stride_dyb
    dy0 = tl.load(dy_ptr + dy_base + t_offs64[:, None] * stride_dys + c_offs64[None, :], mask=tc_mask, other=0.0).to(
        tl.float32
    )

    if NEED_DX:
        dx = dy0
        if HAS_MASK:
            m0 = tl.load(mask_ptr + b * stride_mb + t_offs64, mask=t_mask, other=0) != 0
        else:
            m0 = tl.full((BLOCK_T,), 1, dtype=tl.int1)

        w0 = tl.load(w_ptr + c_offs64 * K + (K - 1), mask=c_mask, other=0.0).to(tl.float32)
        if HAS_MASK:
            dx = dx + tl.where(m0[:, None], dy0 * w0[None, :], 0.0)
        else:
            dx = dx + dy0 * w0[None, :]

        for lag in tl.static_range(1, K):
            dst_t = t_offs + lag
            tap_valid = t_mask & (dst_t < seq_len)
            dst_t64 = dst_t.to(tl.int64)
            if HAS_POS:
                pos_dst = tl.load(pos_ptr + dst_t64, mask=tap_valid, other=0).to(tl.int32)
                tap_valid = tap_valid & (pos_dst >= lag)
            if HAS_MASK:
                tap_valid = tap_valid & m0
            w_l = tl.load(w_ptr + c_offs64 * K + (K - 1 - lag), mask=c_mask, other=0.0).to(tl.float32)
            dy_dst = tl.load(
                dy_ptr + dy_base + dst_t64[:, None] * stride_dys + c_offs64[None, :],
                mask=tap_valid[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dx = dx + dy_dst * w_l[None, :]

        dx_out = dx * scale
        dx_offs = (b * seq_len + t_offs64[:, None]) * channels + c_offs64[None, :]
        tl.store(dx_ptr + dx_offs, dx_out.to(dx_ptr.dtype.element_ty), mask=tc_mask)

    if NEED_DW:
        x_base = b * stride_xb
        if HAS_POS:
            pos_t = tl.load(pos_ptr + t_offs64, mask=t_mask, other=0).to(tl.int32)
        else:
            pos_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        for lag in tl.static_range(0, K):
            src_t = t_offs - lag
            tap_valid = t_mask & (src_t >= 0)
            if HAS_POS and lag > 0:
                tap_valid = tap_valid & (pos_t >= lag)
            src_t64 = src_t.to(tl.int64)
            if HAS_MASK:
                m_src = tl.load(mask_ptr + b * stride_mb + src_t64, mask=tap_valid, other=0) != 0
                tap_valid = tap_valid & m_src
            x_src = tl.load(
                x_ptr + x_base + src_t64[:, None] * stride_xs + c_offs64[None, :],
                mask=tap_valid[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dw_l = tl.sum(tl.where(tc_mask, dy0 * x_src, 0.0), axis=0) * scale
            tl.store(pdw_ptr + (bt_idx * channels + c_offs64) * K + (K - 1 - lag), dw_l, mask=c_mask)

    if NEED_DB:
        db_c = tl.sum(tl.where(tc_mask, dy0, 0.0), axis=0) * scale
        tl.store(pdb_ptr + bt_idx * channels + c_offs64, db_c, mask=c_mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        doc_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        w = weight.contiguous()
        b_tensor = bias.contiguous() if bias is not None else None
        mask = (conv_mask != 0).to(torch.int8).contiguous() if conv_mask is not None else None
        pos = doc_positions.reshape(-1).contiguous() if doc_positions is not None else None

        batch, seq_len, channels = x.shape
        k = w.shape[-1]
        scale = 1.0 / math.sqrt(k + 1)
        out = torch.empty((batch, seq_len, channels), dtype=x.dtype, device=x.device)
        dummy_f = torch.empty((1,), dtype=w.dtype, device=x.device)
        dummy_i = torch.empty((1,), dtype=torch.int32, device=x.device)

        grid = (triton.cdiv(seq_len, _SHORT_BLOCK_T), triton.cdiv(channels, _SHORT_BLOCK_C), batch)
        _short_conv_fwd_kernel[grid](
            x,
            w,
            b_tensor if b_tensor is not None else dummy_f,
            mask if mask is not None else dummy_i,
            pos if pos is not None else dummy_i,
            out,
            seq_len,
            channels,
            x.stride(0),
            x.stride(1),
            mask.stride(0) if mask is not None else 0,
            scale,
            K=k,
            HAS_BIAS=b_tensor is not None,
            HAS_MASK=mask is not None,
            HAS_POS=pos is not None,
            BLOCK_T=_SHORT_BLOCK_T,
            BLOCK_C=_SHORT_BLOCK_C,
            num_warps=4,
        )
        # ShortConvolution is linear in x, so dx never reads x! Skip saving x when weight is frozen (LoRA).
        save_x = weight.requires_grad
        ctx.save_for_backward(
            x if save_x else dummy_f,
            w,
            mask if mask is not None else dummy_i,
            pos if pos is not None else dummy_i,
        )
        ctx.meta = (
            batch,
            seq_len,
            channels,
            k,
            scale,
            x.dtype,
            b_tensor.dtype if b_tensor is not None else None,
            save_x,
            mask is not None,
            pos is not None,
        )
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        saved_x, w, mask, pos = ctx.saved_tensors
        batch, seq_len, channels, k, scale, x_dtype, b_dtype, save_x, has_mask, has_pos = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = (b_dtype is not None) and ctx.needs_input_grad[2]
        if not (need_dx or need_dw or need_db):
            return None, None, None, None, None

        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        device = dy.device
        grid_t = triton.cdiv(seq_len, _SHORT_BLOCK_T)
        grid_c = triton.cdiv(channels, _SHORT_BLOCK_C)
        n_bt = batch * grid_t
        dummy_f = torch.empty((1,), dtype=torch.float32, device=device)

        dx = torch.empty((batch, seq_len, channels), dtype=x_dtype, device=device) if need_dx else None
        pdw = torch.empty((n_bt, channels, k), dtype=torch.float32, device=device) if need_dw else dummy_f
        pdb = torch.empty((n_bt, channels), dtype=torch.float32, device=device) if need_db else dummy_f

        _short_conv_bwd_kernel[(grid_t, grid_c, batch)](
            saved_x,
            w,
            dy,
            mask,
            pos,
            dx if dx is not None else dummy_f,
            pdw,
            pdb,
            seq_len,
            channels,
            saved_x.stride(0) if save_x else 0,
            saved_x.stride(1) if save_x else 0,
            dy.stride(0),
            dy.stride(1),
            mask.stride(0) if has_mask else 0,
            scale,
            n_bt,
            K=k,
            HAS_MASK=has_mask,
            HAS_POS=has_pos,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            NEED_DB=need_db,
            BLOCK_T=_SHORT_BLOCK_T,
            BLOCK_C=_SHORT_BLOCK_C,
            num_warps=4,
        )
        dw = pdw.sum(dim=0).to(w.dtype) if need_dw else None
        db = pdb.sum(dim=0).to(b_dtype) if need_db else None
        return dx, dw, db, None, None


@torch.compiler.disable
def fused_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    doc_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused BSHD/BTC short causal convolution + residual + ``1/sqrt(K+1)`` scaling."""
    return _FusedShortConv.apply(hidden_states, weight, bias, conv_mask, doc_positions)


# ---------------------------------------------------------------------------
# Fused DynamicShortConvolution (B, S, KV * D) with dyn_weights (B, S, KV, K)
# y[b, t, kv, d] = (x + sum_{l=0}^{K-1} valid(t,l) * (sw[l, kv, d] + dyn[b, t, kv, l]) * x_m[t-l]) / sqrt(2K+1)
# ---------------------------------------------------------------------------

_DYN_RUNTIME_ARGS = (
    "seq_len",
    "num_heads",
    "head_dim",
    "stride_xb",
    "stride_xs",
    "stride_db",
    "stride_ds",
    "stride_sw_k",
    "stride_mb",
    "scale",
)


@triton.jit(do_not_specialize=list(_DYN_RUNTIME_ARGS))
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    dyn_ptr,
    sw_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_db,
    stride_ds,
    stride_sw_k,
    stride_mb,
    scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    kv = bh % num_heads

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    td_mask = t_mask[:, None] & d_mask[None, :]
    t_offs64 = t_offs.to(tl.int64)
    d_offs64 = d_offs.to(tl.int64)

    x_base = b * stride_xb + kv * head_dim
    dyn_base = b * stride_db + kv * K
    sw_base = kv * head_dim

    x0 = tl.load(x_ptr + x_base + t_offs64[:, None] * stride_xs + d_offs64[None, :], mask=td_mask, other=0.0).to(
        tl.float32
    )
    acc = x0

    if HAS_POS:
        pos_t = tl.load(pos_ptr + t_offs64, mask=t_mask, other=0).to(tl.int32)
    else:
        pos_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

    # Lag 0
    sw0 = tl.load(sw_ptr + sw_base + d_offs64, mask=d_mask, other=0.0).to(tl.float32)
    dw0 = tl.load(dyn_ptr + dyn_base + t_offs64 * stride_ds, mask=t_mask, other=0.0).to(tl.float32)
    w0 = sw0[None, :] + dw0[:, None]
    if HAS_MASK:
        m0 = tl.load(mask_ptr + b * stride_mb + t_offs64, mask=t_mask, other=0) != 0
        acc = acc + tl.where(m0[:, None], x0 * w0, 0.0)
    else:
        acc = acc + x0 * w0

    for lag in tl.static_range(1, K):
        src_t = t_offs - lag
        tap_valid = t_mask & (src_t >= 0)
        if HAS_POS:
            tap_valid = tap_valid & (pos_t >= lag)
        src_t64 = src_t.to(tl.int64)
        if HAS_MASK:
            m_src = tl.load(mask_ptr + b * stride_mb + src_t64, mask=tap_valid, other=0) != 0
            tap_valid = tap_valid & m_src
        sw_l = tl.load(sw_ptr + lag * stride_sw_k + sw_base + d_offs64, mask=d_mask, other=0.0).to(tl.float32)
        dw_l = tl.load(dyn_ptr + dyn_base + t_offs64 * stride_ds + lag, mask=t_mask, other=0.0).to(tl.float32)
        w_l = sw_l[None, :] + dw_l[:, None]
        x_src = tl.load(
            x_ptr + x_base + src_t64[:, None] * stride_xs + d_offs64[None, :],
            mask=tap_valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = acc + x_src * w_l

    out = acc * scale
    hidden_size = num_heads * head_dim
    out_offs = (b * seq_len + t_offs64[:, None]) * hidden_size + kv * head_dim + d_offs64[None, :]
    tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=td_mask)


@triton.jit(do_not_specialize=list(_DYN_RUNTIME_ARGS) + ["stride_dyb", "stride_dys"])
def _dyn_short_conv_bwd_kernel(
    x_ptr,
    dyn_ptr,
    sw_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    ddyn_ptr,
    pdsw_ptr,
    seq_len,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_db,
    stride_ds,
    stride_sw_k,
    stride_dyb,
    stride_dys,
    stride_mb,
    scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DDYN: tl.constexpr,
    NEED_DSW: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    grid_t = tl.num_programs(0).to(tl.int64)
    b = bh // num_heads
    kv = bh % num_heads
    bt_idx = b * grid_t + pid_t.to(tl.int64)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offs = tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < head_dim
    td_mask = t_mask[:, None] & d_mask[None, :]
    t_offs64 = t_offs.to(tl.int64)
    d_offs64 = d_offs.to(tl.int64)

    hidden_size = num_heads * head_dim
    dy_base = b * stride_dyb + kv * head_dim
    dyn_base = b * stride_db + kv * K
    sw_base = kv * head_dim

    dy0 = tl.load(dy_ptr + dy_base + t_offs64[:, None] * stride_dys + d_offs64[None, :], mask=td_mask, other=0.0).to(
        tl.float32
    )

    if NEED_DX:
        dx = dy0
        if HAS_MASK:
            m0 = tl.load(mask_ptr + b * stride_mb + t_offs64, mask=t_mask, other=0) != 0
        else:
            m0 = tl.full((BLOCK_T,), 1, dtype=tl.int1)

        sw0 = tl.load(sw_ptr + sw_base + d_offs64, mask=d_mask, other=0.0).to(tl.float32)
        dw0 = tl.load(dyn_ptr + dyn_base + t_offs64 * stride_ds, mask=t_mask, other=0.0).to(tl.float32)
        if HAS_MASK:
            dx = dx + tl.where(m0[:, None], dy0 * (sw0[None, :] + dw0[:, None]), 0.0)
        else:
            dx = dx + dy0 * (sw0[None, :] + dw0[:, None])

        for lag in tl.static_range(1, K):
            dst_t = t_offs + lag
            tap_valid = t_mask & (dst_t < seq_len)
            dst_t64 = dst_t.to(tl.int64)
            if HAS_POS:
                pos_dst = tl.load(pos_ptr + dst_t64, mask=tap_valid, other=0).to(tl.int32)
                tap_valid = tap_valid & (pos_dst >= lag)
            if HAS_MASK:
                tap_valid = tap_valid & m0
            sw_l = tl.load(sw_ptr + lag * stride_sw_k + sw_base + d_offs64, mask=d_mask, other=0.0).to(tl.float32)
            dw_dst = tl.load(dyn_ptr + dyn_base + dst_t64 * stride_ds + lag, mask=tap_valid, other=0.0).to(tl.float32)
            dy_dst = tl.load(
                dy_ptr + dy_base + dst_t64[:, None] * stride_dys + d_offs64[None, :],
                mask=tap_valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dx = dx + dy_dst * (sw_l[None, :] + dw_dst[:, None])

        dx_out = dx * scale
        dx_offs = (b * seq_len + t_offs64[:, None]) * hidden_size + kv * head_dim + d_offs64[None, :]
        tl.store(dx_ptr + dx_offs, dx_out.to(dx_ptr.dtype.element_ty), mask=td_mask)

    if NEED_DDYN or NEED_DSW:
        x_base = b * stride_xb + kv * head_dim
        if HAS_POS:
            pos_t = tl.load(pos_ptr + t_offs64, mask=t_mask, other=0).to(tl.int32)
        else:
            pos_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        for lag in tl.static_range(0, K):
            src_t = t_offs - lag
            tap_valid = t_mask & (src_t >= 0)
            if HAS_POS and lag > 0:
                tap_valid = tap_valid & (pos_t >= lag)
            src_t64 = src_t.to(tl.int64)
            if HAS_MASK:
                m_src = tl.load(mask_ptr + b * stride_mb + src_t64, mask=tap_valid, other=0) != 0
                tap_valid = tap_valid & m_src
            x_src = tl.load(
                x_ptr + x_base + src_t64[:, None] * stride_xs + d_offs64[None, :],
                mask=tap_valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            prod = tl.where(td_mask, dy0 * x_src, 0.0)
            if NEED_DDYN:
                dd_l = tl.sum(prod, axis=1) * scale
                dd_offs = ((b * seq_len + t_offs64) * num_heads + kv) * K + lag
                tl.store(ddyn_ptr + dd_offs, dd_l.to(ddyn_ptr.dtype.element_ty), mask=t_mask)
            if NEED_DSW:
                dsw_l = tl.sum(prod, axis=0) * scale
                pdsw_offs = (bt_idx * K + lag) * hidden_size + kv * head_dim + d_offs64
                tl.store(pdsw_ptr + pdsw_offs, dsw_l, mask=d_mask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        num_heads: int,
        conv_mask: torch.Tensor | None,
        doc_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        dyn = dynamic_weights.contiguous()
        sw = static_weight.contiguous()
        mask = (conv_mask != 0).to(torch.int8).contiguous() if conv_mask is not None else None
        pos = doc_positions.reshape(-1).contiguous() if doc_positions is not None else None

        batch, seq_len, hidden_size = x.shape
        head_dim = hidden_size // num_heads
        k = sw.shape[0]
        scale = 1.0 / math.sqrt(2 * k + 1)
        out = torch.empty((batch, seq_len, hidden_size), dtype=x.dtype, device=x.device)
        dummy_i = torch.empty((1,), dtype=torch.int32, device=x.device)
        block_d = max(16, triton.next_power_of_2(head_dim))

        _dyn_short_conv_fwd_kernel[(triton.cdiv(seq_len, _DYN_BLOCK_T), batch * num_heads)](
            x,
            dyn,
            sw,
            mask if mask is not None else dummy_i,
            pos if pos is not None else dummy_i,
            out,
            seq_len,
            num_heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            dyn.stride(0),
            dyn.stride(1),
            sw.stride(0),
            mask.stride(0) if mask is not None else 0,
            scale,
            K=k,
            HAS_MASK=mask is not None,
            HAS_POS=pos is not None,
            BLOCK_T=_DYN_BLOCK_T,
            BLOCK_D=block_d,
            num_warps=4,
        )
        save_x = dynamic_weights.requires_grad or static_weight.requires_grad
        dummy_f = torch.empty((1,), dtype=x.dtype, device=x.device)
        ctx.save_for_backward(
            x if save_x else dummy_f,
            dyn,
            sw,
            mask if mask is not None else dummy_i,
            pos if pos is not None else dummy_i,
        )
        ctx.meta = (
            batch,
            seq_len,
            num_heads,
            head_dim,
            k,
            scale,
            x.dtype,
            dyn.dtype,
            sw.dtype,
            save_x,
            mask is not None,
            pos is not None,
        )
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None
        saved_x, dyn, sw, mask, pos = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim, k, scale, x_dtype, dyn_dtype, sw_dtype, save_x, has_mask, has_pos = (
            ctx.meta
        )
        need_dx, need_ddyn, need_dsw = ctx.needs_input_grad[:3]
        if not (need_dx or need_ddyn or need_dsw):
            return None, None, None, None, None, None

        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        device = dy.device
        hidden_size = num_heads * head_dim
        grid_t = triton.cdiv(seq_len, _DYN_BLOCK_T)
        n_bt = batch * grid_t
        block_d = max(16, triton.next_power_of_2(head_dim))
        dummy_f = torch.empty((1,), dtype=torch.float32, device=device)

        dx = torch.empty((batch, seq_len, hidden_size), dtype=x_dtype, device=device) if need_dx else None
        ddyn = torch.empty((batch, seq_len, num_heads * k), dtype=dyn_dtype, device=device) if need_ddyn else None
        pdsw = torch.empty((n_bt, k, hidden_size), dtype=torch.float32, device=device) if need_dsw else dummy_f

        _dyn_short_conv_bwd_kernel[(grid_t, batch * num_heads)](
            saved_x,
            dyn,
            sw,
            dy,
            mask,
            pos,
            dx if dx is not None else dummy_f,
            ddyn if ddyn is not None else dummy_f,
            pdsw,
            seq_len,
            num_heads,
            head_dim,
            saved_x.stride(0) if save_x else 0,
            saved_x.stride(1) if save_x else 0,
            dyn.stride(0),
            dyn.stride(1),
            sw.stride(0),
            dy.stride(0),
            dy.stride(1),
            mask.stride(0) if has_mask else 0,
            scale,
            K=k,
            HAS_MASK=has_mask,
            HAS_POS=has_pos,
            NEED_DX=need_dx,
            NEED_DDYN=need_ddyn,
            NEED_DSW=need_dsw,
            BLOCK_T=_DYN_BLOCK_T,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dsw = pdsw.sum(dim=0).to(sw_dtype) if need_dsw else None
        return dx, ddyn, dsw, None, None, None


@torch.compiler.disable
def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    conv_mask: torch.Tensor | None = None,
    doc_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused BSHD/BTC dynamic short causal convolution + residual + ``1/sqrt(2K+1)`` scaling with zero
    ``[B, S, KV, D, K]`` unfold materialization."""
    return _FusedDynamicShortConv.apply(
        hidden_states, dynamic_weights, static_weight, num_heads, conv_mask, doc_positions
    )


def can_use_fused_short_conv(hidden_states: torch.Tensor, kernel_size: int) -> bool:
    return (
        hidden_states.is_cuda
        and hidden_states.ndim == 3
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and 1 <= kernel_size <= _MAX_KERNEL_SIZE
        and hidden_states.numel() > 0
    )


def can_use_fused_dynamic_short_conv(hidden_states: torch.Tensor, num_heads: int, kernel_size: int) -> bool:
    return (
        can_use_fused_short_conv(hidden_states, kernel_size)
        and num_heads > 0
        and hidden_states.shape[-1] % num_heads == 0
        and 0 < (hidden_states.shape[-1] // num_heads) <= _MAX_HEAD_DIM
    )


def warm_inkling2_conv_kernels(
    device: torch.device,
    *,
    short_specs: set[tuple[torch.dtype, torch.dtype, int, bool]],
    dyn_specs: set[tuple[torch.dtype, torch.dtype, torch.dtype, int, int, int]],
) -> None:
    """Pre-compile ShortConvolution and DynamicShortConvolution Triton kernels at load time.
    ``short_specs`` holds ``(x_dtype, w_dtype, K, has_bias)``;
    ``dyn_specs`` holds ``(x_dtype, dyn_dtype, sw_dtype, num_heads, head_dim, K)``."""
    if device.type != "cuda":
        return
    for x_dt, w_dt, k, has_bias in sorted(short_specs, key=str):
        if x_dt not in _SUPPORTED_DTYPES or w_dt not in _SUPPORTED_DTYPES or not (1 <= k <= _MAX_KERNEL_SIZE):
            continue
        for w_grad in (False, True):
            x = torch.zeros((1, 8, 128), dtype=x_dt, device=device, requires_grad=True)
            w = torch.zeros((128, k), dtype=w_dt, device=device, requires_grad=w_grad)
            b = torch.zeros((128,), dtype=w_dt, device=device, requires_grad=w_grad) if has_bias else None
            out = fused_short_conv(x, w, b)
            targets = (x, w, b) if (w_grad and has_bias) else ((x, w) if w_grad else (x,))
            torch.autograd.grad(out, targets, torch.ones_like(out))

    for x_dt, dyn_dt, sw_dt, num_heads, head_dim, k in sorted(dyn_specs, key=str):
        if not all(d in _SUPPORTED_DTYPES for d in (x_dt, dyn_dt, sw_dt)):
            continue
        if not (1 <= k <= _MAX_KERNEL_SIZE and 0 < head_dim <= _MAX_HEAD_DIM):
            continue
        for sw_grad in (False, True):
            for dyn_grad in (True, False):
                x = torch.zeros((1, 8, num_heads * head_dim), dtype=x_dt, device=device, requires_grad=True)
                dyn = torch.zeros((1, 8, num_heads * k), dtype=dyn_dt, device=device, requires_grad=dyn_grad)
                sw = torch.zeros((k, num_heads * head_dim), dtype=sw_dt, device=device, requires_grad=sw_grad)
                out = fused_dynamic_short_conv(x, dyn, sw, num_heads)
                targets = [x]
                if dyn_grad:
                    targets.append(dyn)
                if sw_grad:
                    targets.append(sw)
                torch.autograd.grad(out, tuple(targets), torch.ones_like(out))
