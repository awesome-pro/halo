"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini norms, L2 clips, output gating and message gates.
Covers ``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``, ``GatedOutputProjection`` sigmoid gating, and
``Inkling2LoopMessageGate`` dual RMSNorm+concat and tanh blend with exact analytical backwards."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_L2_EPS = 1e-6
_MAX_L2_D = 256
_L2_TILE_ELEMS = 2048
_SIGMOID_BLOCK = 1024
_ROW_BLOCK_H = 512
_NUM_WARPS = 4
_MAX_I32 = (1 << 31) - 1

_L2_FWD_RUNTIME_ARGS = (
    "n_tokens",
    "seq_len",
    "num_heads",
    "head_dim",
    "stride_xn",
    "stride_xh",
    "stride_sh",
    "stride_pb",
    "stride_ps",
    "threshold",
    "alpha",
    "n_floor",
)
_L2_BWD_RUNTIME_ARGS = (*_L2_FWD_RUNTIME_ARGS, "need_dx")


def _leading_flattenable(tensor: torch.Tensor, trailing_dims: int) -> bool:
    if tensor.stride(-1) != 1:
        return False
    lead_end = tensor.ndim - trailing_dims
    for idx in range(lead_end - 1):
        if tensor.shape[idx] > 1 and tensor.stride(idx) != tensor.shape[idx + 1] * tensor.stride(idx + 1):
            return False
    return True


def _as_2d_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    hidden = tensor.shape[-1]
    if _leading_flattenable(tensor, trailing_dims=1):
        flat = tensor.reshape(-1, hidden)
        stride_n = flat.stride(0)
        if 0 <= stride_n <= _MAX_I32:
            return flat, stride_n
    flat = tensor.contiguous().view(-1, hidden)
    return flat, flat.stride(0)


def _as_3d_heads(tensor: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, int, int]:
    n_tokens = tensor.numel() // (num_heads * head_dim)
    if tensor.ndim >= 2 and tensor.shape[-2] == num_heads and _leading_flattenable(tensor, trailing_dims=2):
        flat = tensor.reshape(n_tokens, num_heads, head_dim)
        stride_n, stride_h = flat.stride(0), flat.stride(1)
        if 0 <= stride_n <= _MAX_I32 and 0 <= stride_h <= _MAX_I32:
            return flat, stride_n, stride_h
    flat = tensor.contiguous().view(n_tokens, num_heads, head_dim)
    return flat, flat.stride(0), flat.stride(1)


def _dummy_of(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty((1,), dtype=tensor.dtype, device=tensor.device)


def _l2_tile(head_dim: int) -> tuple[int, int]:
    block_d = max(16, triton.next_power_of_2(head_dim))
    block_n = max(1, min(64, _L2_TILE_ELEMS // block_d))
    return block_n, block_d


@triton.jit(
    do_not_specialize=list(_L2_FWD_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["x_ptr", "scale_ptr", "pos_ptr", "out_ptr"],
)
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    n_tokens,
    seq_len,
    num_heads,
    head_dim,
    stride_xn,
    stride_xh,
    stride_sh,
    stride_pb,
    stride_ps,
    threshold,
    alpha,
    n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_tok = tok < n_tokens
    d_offs = tl.arange(0, BLOCK_D)
    in_d = d_offs < head_dim
    mask = in_tok[:, None] & in_d[None, :]
    tok64 = tok.to(tl.int64)
    x_offs = tok64[:, None] * stride_xn + head * stride_xh + d_offs[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)

    if HAS_SCALE:
        w = tl.load(scale_ptr + head * stride_sh + d_offs, mask=in_d, other=0.0).to(tl.float32)
        v = x * w[None, :]
    else:
        v = x

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    coeff = tl.minimum(threshold / (norm + 1e-6), 1.0)
    if HAS_LOG_SCALE:
        b_idx = tok64 // seq_len
        s_idx = tok64 % seq_len
        pos = tl.load(pos_ptr + b_idx * stride_pb + s_idx * stride_ps, mask=in_tok, other=0).to(tl.float32)
        tau = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))
        factor = coeff * tau
    else:
        factor = coeff

    out = v * factor[:, None]
    out_offs = (tok64[:, None] * num_heads + head) * head_dim + d_offs[None, :]
    tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=list(_L2_BWD_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["x_ptr", "scale_ptr", "pos_ptr", "dout_ptr", "dx_ptr"],
)
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    partial_dscale_ptr,
    n_tokens,
    seq_len,
    num_heads,
    head_dim,
    stride_xn,
    stride_xh,
    stride_sh,
    stride_pb,
    stride_ps,
    threshold,
    alpha,
    n_floor,
    need_dx,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    tok = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_tok = tok < n_tokens
    d_offs = tl.arange(0, BLOCK_D)
    in_d = d_offs < head_dim
    mask = in_tok[:, None] & in_d[None, :]
    tok64 = tok.to(tl.int64)
    x_offs = tok64[:, None] * stride_xn + head * stride_xh + d_offs[None, :]
    contig_offs = (tok64[:, None] * num_heads + head) * head_dim + d_offs[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + contig_offs, mask=mask, other=0.0).to(tl.float32)

    if HAS_SCALE:
        w = tl.load(scale_ptr + head * stride_sh + d_offs, mask=in_d, other=0.0).to(tl.float32)
        v = x * w[None, :]
    else:
        v = x

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    raw_coeff = threshold / (norm + 1e-6)
    coeff = tl.minimum(raw_coeff, 1.0)
    if HAS_LOG_SCALE:
        b_idx = tok64 // seq_len
        s_idx = tok64 % seq_len
        pos = tl.load(pos_ptr + b_idx * stride_pb + s_idx * stride_ps, mask=in_tok, other=0).to(tl.float32)
        tau = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))
        dy_t = dy * tau[:, None]
    else:
        dy_t = dy

    clipped = (raw_coeff < 1.0) & (norm > 0.0)
    dot_dy_v = tl.sum(dy_t * v, axis=1)
    denom_a = tl.where(clipped, norm + 1e-6, 1.0)
    denom_b = tl.where(clipped, norm, 1.0)
    proj = tl.where(clipped, (dot_dy_v / denom_a) / denom_b, 0.0)
    dv = coeff[:, None] * (dy_t - proj[:, None] * v)

    if need_dx != 0:
        if HAS_SCALE:
            tl.store(dx_ptr + contig_offs, (dv * w[None, :]).to(dx_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dx_ptr + contig_offs, dv.to(dx_ptr.dtype.element_ty), mask=mask)
    if COMPUTE_DSCALE:
        local_dscale = tl.sum(tl.where(mask, dv * x, 0.0), axis=0)
        tl.store(partial_dscale_ptr + (n_blk * num_heads + head) * head_dim + d_offs, local_dscale, mask=in_d)


def l2_clip_eager(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Eager fp32 reference for ``L2Clip``, ``ScaledL2Clip`` and ``LogScaledL2Clip``."""
    input_dtype = hidden_states.dtype
    v = hidden_states.float()
    if scale is not None:
        v = v * scale.float()
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    out = v * (threshold / (norm + _L2_EPS)).clamp(max=1.0)
    if position_ids is not None:
        tau = 1.0 + log_scaling_alpha * torch.log(((position_ids + 1).float() / log_scaling_n_floor).clamp(min=1.0))
        out = out * tau[..., None, None]
    return out.to(input_dtype)


def _resolve_pos_strides(
    hidden_states: torch.Tensor, position_ids: torch.Tensor | None
) -> tuple[torch.Tensor | None, int, int, int] | None:
    if position_ids is None:
        return None, 1, 0, 0
    if hidden_states.ndim == 4 and position_ids.ndim == 2:
        batch, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        if position_ids.shape[1] != seq_len or position_ids.shape[0] not in (1, batch):
            return None
        stride_pb = 0 if position_ids.shape[0] == 1 else position_ids.stride(0)
        stride_ps = position_ids.stride(1)
        if 0 <= stride_pb <= _MAX_I32 and 0 <= stride_ps <= _MAX_I32:
            return position_ids, seq_len, stride_pb, stride_ps
        pos_c = position_ids.contiguous()
        return pos_c, seq_len, 0 if pos_c.shape[0] == 1 else pos_c.stride(0), pos_c.stride(1)
    if hidden_states.ndim == 3 and position_ids.ndim == 1 and position_ids.shape[0] == hidden_states.shape[0]:
        stride_ps = position_ids.stride(0)
        if 0 <= stride_ps <= _MAX_I32:
            return position_ids, hidden_states.shape[0], 0, stride_ps
        pos_c = position_ids.contiguous()
        return pos_c, hidden_states.shape[0], 0, pos_c.stride(0)
    return None


def _l2_triton_forward(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    log_scaling_alpha: float,
    log_scaling_n_floor: float,
    seq_len: int,
    stride_pb: int,
    stride_ps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int, int]:
    head_dim = hidden_states.shape[-1]
    num_heads = scale.shape[0] if scale is not None else (hidden_states.shape[-2] if position_ids is not None else 1)
    x_3d, stride_xn, stride_xh = _as_3d_heads(hidden_states, num_heads, head_dim)
    n_tokens = x_3d.shape[0]
    scale_2d = None
    stride_sh = 0
    if scale is not None:
        scale_2d = scale if (scale.stride(-1) == 1 and 0 <= scale.stride(0) <= _MAX_I32) else scale.contiguous()
        stride_sh = scale_2d.stride(0)

    out = torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device)
    block_n, block_d = _l2_tile(head_dim)
    grid = (num_heads, triton.cdiv(n_tokens, block_n))
    _l2_clip_fwd_kernel[grid](
        x_3d,
        scale_2d if scale_2d is not None else x_3d,
        position_ids if position_ids is not None else x_3d,
        out,
        n_tokens,
        seq_len,
        num_heads,
        head_dim,
        stride_xn,
        stride_xh,
        stride_sh,
        stride_pb,
        stride_ps,
        float(threshold),
        float(log_scaling_alpha),
        float(log_scaling_n_floor),
        HAS_SCALE=scale_2d is not None,
        HAS_LOG_SCALE=position_ids is not None,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=_NUM_WARPS,
    )
    return out, x_3d, scale_2d, stride_xn, stride_xh, stride_sh


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        threshold: float,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        log_scaling_alpha: float,
        log_scaling_n_floor: float,
        seq_len: int,
        stride_pb: int,
        stride_ps: int,
    ) -> torch.Tensor:
        out, x_3d, scale_2d, stride_xn, stride_xh, stride_sh = _l2_triton_forward(
            hidden_states,
            threshold,
            scale,
            position_ids,
            log_scaling_alpha,
            log_scaling_n_floor,
            seq_len,
            stride_pb,
            stride_ps,
        )
        ctx.save_for_backward(
            x_3d,
            scale_2d if scale_2d is not None else x_3d.new_empty(0),
            position_ids if position_ids is not None else x_3d.new_empty(0),
        )
        ctx.has_scale = scale_2d is not None
        ctx.has_log_scale = position_ids is not None
        ctx.in_shape = hidden_states.shape
        ctx.params = (
            float(threshold),
            float(log_scaling_alpha),
            float(log_scaling_n_floor),
            seq_len,
            stride_xn,
            stride_xh,
            stride_sh,
            stride_pb,
            stride_ps,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_dscale = ctx.has_scale and ctx.needs_input_grad[2]
        if not need_dx and not need_dscale:
            return None, None, None, None, None, None, None, None, None
        x_3d, saved_scale, saved_pos = ctx.saved_tensors
        threshold, alpha, n_floor, seq_len, stride_xn, stride_xh, stride_sh, stride_pb, stride_ps = ctx.params
        n_tokens, num_heads, head_dim = x_3d.shape
        dout = grad_out.contiguous()
        dx = torch.empty(ctx.in_shape, dtype=x_3d.dtype, device=x_3d.device) if need_dx else None
        block_n, block_d = _l2_tile(head_dim)
        n_blocks = triton.cdiv(n_tokens, block_n)
        partial_dscale = (
            torch.empty((n_blocks, num_heads, head_dim), dtype=torch.float32, device=x_3d.device)
            if need_dscale
            else torch.empty((1,), dtype=torch.float32, device=x_3d.device)
        )
        _l2_clip_bwd_kernel[(num_heads, n_blocks)](
            x_3d,
            saved_scale if ctx.has_scale else x_3d,
            saved_pos if ctx.has_log_scale else x_3d,
            dout,
            dx if dx is not None else _dummy_of(x_3d),
            partial_dscale,
            n_tokens,
            seq_len,
            num_heads,
            head_dim,
            stride_xn,
            stride_xh,
            stride_sh,
            stride_pb,
            stride_ps,
            threshold,
            alpha,
            n_floor,
            int(need_dx),
            HAS_SCALE=ctx.has_scale,
            HAS_LOG_SCALE=ctx.has_log_scale,
            COMPUTE_DSCALE=need_dscale,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=_NUM_WARPS,
        )
        dscale = partial_dscale.sum(dim=0).to(saved_scale.dtype) if need_dscale else None
        return dx, None, dscale, None, None, None, None, None, None


@torch.compiler.disable
def l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """Unified fused L2 clip: optional per-head ``scale`` multiply, vector-norm clip at ``threshold``, and optional
    ``1 + alpha * log(max((position + 1) / n_floor, 1))`` scaling."""
    head_dim = hidden_states.shape[-1] if hidden_states.ndim > 0 else 0
    can_triton = (
        hidden_states.is_cuda
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and hidden_states.numel() > 0
        and 0 < head_dim <= _MAX_L2_D
        and (
            scale is None
            or (
                scale.is_cuda
                and scale.dtype in _SUPPORTED_DTYPES
                and scale.ndim == 2
                and hidden_states.ndim >= 2
                and hidden_states.shape[-2:] == scale.shape
            )
        )
        and (position_ids is None or position_ids.is_cuda)
    )
    pos_info = _resolve_pos_strides(hidden_states, position_ids) if can_triton else None
    if not can_triton or pos_info is None:
        return l2_clip_eager(
            hidden_states,
            threshold,
            scale,
            position_ids,
            log_scaling_alpha=log_scaling_alpha,
            log_scaling_n_floor=log_scaling_n_floor,
        )
    pos_tensor, seq_len, stride_pb, stride_ps = pos_info
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or (scale is not None and scale.requires_grad)
    )
    if needs_grad:
        return _L2Clip.apply(
            hidden_states,
            threshold,
            scale,
            pos_tensor,
            log_scaling_alpha,
            log_scaling_n_floor,
            seq_len,
            stride_pb,
            stride_ps,
        )
    return _l2_triton_forward(
        hidden_states,
        threshold,
        scale,
        pos_tensor,
        log_scaling_alpha,
        log_scaling_n_floor,
        seq_len,
        stride_pb,
        stride_ps,
    )[0]


@triton.jit(
    do_not_specialize=["n_elements"],
    do_not_specialize_on_alignment=["attn_ptr", "gate_ptr", "out_ptr"],
)
def _sigmoid_gate_fwd_kernel(attn_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(attn_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["n_elements", "need_a", "need_g"],
    do_not_specialize_on_alignment=["attn_ptr", "gate_ptr", "dout_ptr", "da_ptr", "dg_ptr"],
)
def _sigmoid_gate_bwd_kernel(
    attn_ptr, gate_ptr, dout_ptr, da_ptr, dg_ptr, n_elements, need_a, need_g, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    if need_a != 0:
        tl.store(da_ptr + offs, (dy * s).to(da_ptr.dtype.element_ty), mask=mask)
    if need_g != 0:
        a = tl.load(attn_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, (dy * a * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


def sigmoid_gate_mul_eager(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)


class _SigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a_c, g_c = attn_output.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(a_c)
        n_elements = a_c.numel()
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n_elements, _SIGMOID_BLOCK),)](
            a_c, g_c, out, n_elements, BLOCK=_SIGMOID_BLOCK, num_warps=_NUM_WARPS
        )
        ctx.save_for_backward(a_c, g_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_a, need_g = ctx.needs_input_grad
        if not (need_a or need_g):
            return None, None
        a_c, g_c = ctx.saved_tensors
        dout = grad_out.contiguous()
        da = torch.empty_like(a_c) if need_a else None
        dg = torch.empty_like(g_c) if need_g else None
        n_elements = a_c.numel()
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n_elements, _SIGMOID_BLOCK),)](
            a_c,
            g_c,
            dout,
            da if da is not None else _dummy_of(a_c),
            dg if dg is not None else _dummy_of(g_c),
            n_elements,
            int(need_a),
            int(need_g),
            BLOCK=_SIGMOID_BLOCK,
            num_warps=_NUM_WARPS,
        )
        return da, dg


@torch.compiler.disable
def sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)`` in one kernel."""
    if attn_output.shape != gate_logits.shape:
        raise ValueError(
            f"sigmoid_gate_mul expects matching shapes, got {tuple(attn_output.shape)} and {tuple(gate_logits.shape)}."
        )
    if not (
        attn_output.is_cuda
        and gate_logits.is_cuda
        and attn_output.dtype in _SUPPORTED_DTYPES
        and gate_logits.dtype in _SUPPORTED_DTYPES
        and 0 < attn_output.numel() <= _MAX_I32
    ):
        return sigmoid_gate_mul_eager(attn_output, gate_logits)
    if torch.is_grad_enabled() and (attn_output.requires_grad or gate_logits.requires_grad):
        return _SigmoidGateMul.apply(attn_output, gate_logits)
    a_c, g_c = attn_output.contiguous(), gate_logits.contiguous()
    out = torch.empty_like(a_c)
    n_elements = a_c.numel()
    _sigmoid_gate_fwd_kernel[(triton.cdiv(n_elements, _SIGMOID_BLOCK),)](
        a_c, g_c, out, n_elements, BLOCK=_SIGMOID_BLOCK, num_warps=_NUM_WARPS
    )
    return out


@triton.jit(
    do_not_specialize=["hidden", "stride_h", "stride_m", "eps"],
    do_not_specialize_on_alignment=["h_ptr", "m_ptr", "out_ptr"],
)
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rstd_ptr, hidden, stride_h, stride_m, eps, BLOCK_H: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    out_row = row * (2 * hidden)
    sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)

    if side == 0:
        in_base = row * stride_h
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            x = tl.load(h_ptr + in_base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            sum_sq += x * x
        rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * 2, rstd)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(h_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_row + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)
    else:
        in_base = row * stride_m
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            x = tl.load(m_ptr + in_base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            sum_sq += x * x
        rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + row * 2 + 1, rstd)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(m_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_row + hidden + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit(
    do_not_specialize=["hidden", "stride_h", "stride_m", "need_h", "need_m"],
    do_not_specialize_on_alignment=["h_ptr", "m_ptr", "dout_ptr", "dh_ptr", "dm_ptr"],
)
def _dual_rms_norm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    dout_ptr,
    rstd_ptr,
    dh_ptr,
    dm_ptr,
    hidden,
    stride_h,
    stride_m,
    need_h,
    need_m,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    dout_row = row * (2 * hidden)
    out_base = row * hidden
    inv_h = 1.0 / hidden

    if side == 0:
        if need_h != 0:
            in_base = row * stride_h
            rstd = tl.load(rstd_ptr + row * 2)
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(h_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + dout_row + cols, mask=in_col, other=0.0).to(tl.float32)
                dot += dy * x
            coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) * inv_h
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(h_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + dout_row + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(dh_ptr + out_base + cols, (dy * rstd - x * coeff).to(dh_ptr.dtype.element_ty), mask=in_col)
    else:
        if need_m != 0:
            in_base = row * stride_m
            rstd = tl.load(rstd_ptr + row * 2 + 1)
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(m_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + dout_row + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
                dot += dy * x
            coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) * inv_h
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(m_ptr + in_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + dout_row + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(dm_ptr + out_base + cols, (dy * rstd - x * coeff).to(dm_ptr.dtype.element_ty), mask=in_col)


def dual_rms_norm_cat_eager(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    shape = (hidden_states.shape[-1],)
    h_norm = F.rms_norm(hidden_states.float(), shape, None, eps)
    m_norm = F.rms_norm(message.float(), shape, None, eps)
    return torch.cat([h_norm, m_norm], dim=-1).to(out_dtype)


def _dual_rms_norm_cat_triton_forward(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    leading, hidden = hidden_states.shape[:-1], hidden_states.shape[-1]
    h_2d, stride_h = _as_2d_rows(hidden_states)
    m_2d, stride_m = _as_2d_rows(message)
    n_rows = h_2d.shape[0]
    out = torch.empty((n_rows, 2 * hidden), dtype=out_dtype, device=hidden_states.device)
    rstd = torch.empty((n_rows, 2), dtype=torch.float32, device=hidden_states.device)
    _dual_rms_norm_cat_fwd_kernel[(n_rows, 2)](
        h_2d, m_2d, out, rstd, hidden, stride_h, stride_m, float(eps), BLOCK_H=_ROW_BLOCK_H, num_warps=_NUM_WARPS
    )
    return out.view(*leading, 2 * hidden), h_2d, m_2d, rstd, stride_h, stride_m


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        out, h_2d, m_2d, rstd, stride_h, stride_m = _dual_rms_norm_cat_triton_forward(
            hidden_states, message, eps, out_dtype
        )
        ctx.save_for_backward(h_2d, m_2d, rstd)
        ctx.in_shape = hidden_states.shape
        ctx.strides = (stride_h, stride_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_m, _, _ = ctx.needs_input_grad
        if not (need_h or need_m):
            return None, None, None, None
        h_2d, m_2d, rstd = ctx.saved_tensors
        stride_h, stride_m = ctx.strides
        n_rows, hidden = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, 2 * hidden)
        dh = torch.empty(ctx.in_shape, dtype=h_2d.dtype, device=h_2d.device) if need_h else None
        dm = torch.empty(ctx.in_shape, dtype=m_2d.dtype, device=m_2d.device) if need_m else None
        _dual_rms_norm_cat_bwd_kernel[(n_rows, 2)](
            h_2d,
            m_2d,
            dout,
            rstd,
            dh if dh is not None else _dummy_of(h_2d),
            dm if dm is not None else _dummy_of(m_2d),
            hidden,
            stride_h,
            stride_m,
            int(need_h),
            int(need_m),
            BLOCK_H=_ROW_BLOCK_H,
            num_warps=_NUM_WARPS,
        )
        return dh, dm, None, None


@torch.compiler.disable
def dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rms_norm(hidden_states), rms_norm(message)], dim=-1).to(out_dtype)`` in one fused kernel,
    reading strided ``message`` views (``messages.unbind(-2)``) in place without copying."""
    if hidden_states.shape != message.shape:
        raise ValueError(
            f"dual_rms_norm_cat expects matching shapes, got {tuple(hidden_states.shape)} and {tuple(message.shape)}."
        )
    if not (
        hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and message.dtype in _SUPPORTED_DTYPES
        and out_dtype in _SUPPORTED_DTYPES
        and hidden_states.numel() > 0
        and hidden_states.shape[-1] > 0
    ):
        return dual_rms_norm_cat_eager(hidden_states, message, eps, out_dtype)
    if torch.is_grad_enabled() and (hidden_states.requires_grad or message.requires_grad):
        return _DualRMSNormCat.apply(hidden_states, message, eps, out_dtype)
    return _dual_rms_norm_cat_triton_forward(hidden_states, message, eps, out_dtype)[0]


@triton.jit(
    do_not_specialize=["hidden", "stride_h", "stride_m", "stride_fg", "stride_mg"],
    do_not_specialize_on_alignment=["h_ptr", "m_ptr", "fg_ptr", "mg_ptr", "out_ptr"],
)
def _message_gate_blend_fwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    mg_ptr,
    out_ptr,
    hidden,
    stride_h,
    stride_m,
    stride_fg,
    stride_mg,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    h = tl.load(h_ptr + row * stride_h + cols, mask=in_col, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_m + cols, mask=in_col, other=0.0).to(tl.float32)
    fg = tl.load(fg_ptr + row * stride_fg + cols, mask=in_col, other=0.0).to(tl.float32)
    mg = tl.load(mg_ptr + row * stride_mg + cols, mask=in_col, other=0.0).to(tl.float32)
    out = (1.0 - _tanh(fg)) * h + _tanh(mg) * m
    tl.store(out_ptr + row * hidden + cols, out, mask=in_col)


@triton.jit(
    do_not_specialize=[
        "hidden",
        "stride_h",
        "stride_m",
        "stride_fg",
        "stride_mg",
        "need_h",
        "need_m",
        "need_fg",
        "need_mg",
    ],
    do_not_specialize_on_alignment=["h_ptr", "m_ptr", "fg_ptr", "mg_ptr", "dout_ptr"],
)
def _message_gate_blend_bwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    mg_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    dmg_ptr,
    hidden,
    stride_h,
    stride_m,
    stride_fg,
    stride_mg,
    need_h,
    need_m,
    need_fg,
    need_mg,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    out_offs = row * hidden + cols
    dy = tl.load(dout_ptr + out_offs, mask=in_col, other=0.0).to(tl.float32)
    fg = tl.load(fg_ptr + row * stride_fg + cols, mask=in_col, other=0.0).to(tl.float32)
    mg = tl.load(mg_ptr + row * stride_mg + cols, mask=in_col, other=0.0).to(tl.float32)
    th_fg = _tanh(fg)
    th_mg = _tanh(mg)

    if need_h != 0:
        tl.store(dh_ptr + out_offs, (dy * (1.0 - th_fg)).to(dh_ptr.dtype.element_ty), mask=in_col)
    if need_m != 0:
        tl.store(dm_ptr + out_offs, (dy * th_mg).to(dm_ptr.dtype.element_ty), mask=in_col)
    if need_fg != 0:
        h = tl.load(h_ptr + row * stride_h + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(dfg_ptr + out_offs, (-dy * h * (1.0 - th_fg * th_fg)).to(dfg_ptr.dtype.element_ty), mask=in_col)
    if need_mg != 0:
        m = tl.load(m_ptr + row * stride_m + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(dmg_ptr + out_offs, (dy * m * (1.0 - th_mg * th_mg)).to(dmg_ptr.dtype.element_ty), mask=in_col)


def message_gate_blend_eager(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    forget_gate = torch.tanh(forget_logits.float())
    message_gate = torch.tanh(message_logits.float())
    return (1.0 - forget_gate) * hidden_states.float() + message_gate * message.float()


def _message_gate_blend_triton_forward(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int, int]]:
    h_2d, stride_h = _as_2d_rows(hidden_states)
    m_2d, stride_m = _as_2d_rows(message)
    fg_2d, stride_fg = _as_2d_rows(forget_logits)
    mg_2d, stride_mg = _as_2d_rows(message_logits)
    n_rows, hidden = h_2d.shape
    out = torch.empty(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
    grid = (n_rows, triton.cdiv(hidden, _ROW_BLOCK_H))
    _message_gate_blend_fwd_kernel[grid](
        h_2d,
        m_2d,
        fg_2d,
        mg_2d,
        out,
        hidden,
        stride_h,
        stride_m,
        stride_fg,
        stride_mg,
        BLOCK_H=_ROW_BLOCK_H,
        num_warps=_NUM_WARPS,
    )
    return out, h_2d, m_2d, fg_2d, mg_2d, (stride_h, stride_m, stride_fg, stride_mg)


class _MessageGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        out, h_2d, m_2d, fg_2d, mg_2d, strides = _message_gate_blend_triton_forward(
            hidden_states, message, forget_logits, message_logits
        )
        ctx.save_for_backward(h_2d, m_2d, fg_2d, mg_2d)
        ctx.in_shape = hidden_states.shape
        ctx.strides = strides
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_m, need_fg, need_mg = ctx.needs_input_grad
        if not (need_h or need_m or need_fg or need_mg):
            return None, None, None, None
        h_2d, m_2d, fg_2d, mg_2d = ctx.saved_tensors
        stride_h, stride_m, stride_fg, stride_mg = ctx.strides
        n_rows, hidden = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, hidden)
        dh = torch.empty(ctx.in_shape, dtype=h_2d.dtype, device=h_2d.device) if need_h else None
        dm = torch.empty(ctx.in_shape, dtype=m_2d.dtype, device=m_2d.device) if need_m else None
        dfg = torch.empty(ctx.in_shape, dtype=fg_2d.dtype, device=fg_2d.device) if need_fg else None
        dmg = torch.empty(ctx.in_shape, dtype=mg_2d.dtype, device=mg_2d.device) if need_mg else None
        grid = (n_rows, triton.cdiv(hidden, _ROW_BLOCK_H))
        _message_gate_blend_bwd_kernel[grid](
            h_2d,
            m_2d,
            fg_2d,
            mg_2d,
            dout,
            dh if dh is not None else _dummy_of(h_2d),
            dm if dm is not None else _dummy_of(m_2d),
            dfg if dfg is not None else _dummy_of(fg_2d),
            dmg if dmg is not None else _dummy_of(mg_2d),
            hidden,
            stride_h,
            stride_m,
            stride_fg,
            stride_mg,
            int(need_h),
            int(need_m),
            int(need_fg),
            int(need_mg),
            BLOCK_H=_ROW_BLOCK_H,
            num_warps=_NUM_WARPS,
        )
        return dh, dm, dfg, dmg


@torch.compiler.disable
def message_gate_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32."""
    if not (hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape):
        raise ValueError(
            "message_gate_blend expects four tensors of matching shape, got "
            f"{tuple(hidden_states.shape)}, {tuple(message.shape)}, "
            f"{tuple(forget_logits.shape)}, {tuple(message_logits.shape)}."
        )
    tensors = (hidden_states, message, forget_logits, message_logits)
    if not (
        all(t.is_cuda and t.dtype in _SUPPORTED_DTYPES for t in tensors)
        and hidden_states.numel() > 0
        and hidden_states.shape[-1] > 0
    ):
        return message_gate_blend_eager(hidden_states, message, forget_logits, message_logits)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _MessageGateBlend.apply(hidden_states, message, forget_logits, message_logits)
    return _message_gate_blend_triton_forward(hidden_states, message, forget_logits, message_logits)[0]


# ---------------------------------------------------------------------------
# SRAM-fused MessageGate up-projection + tanh blend (for frozen W_fg, W_mg)
# Avoids materializing 2x [B, S, H] fp32 gate tensors (~906 MiB/call at 4k x 12)
# ---------------------------------------------------------------------------

_MG_UP_BLOCK_M = 64
_MG_UP_BLOCK_N = 128
_MG_UP_MAX_RANK = 128


@triton.jit(do_not_specialize=["n_rows", "hidden", "rank", "stride_h", "stride_m", "stride_g", "stride_wfg", "stride_wmg"])
def _message_gate_up_blend_fwd_kernel(
    h_ptr,
    m_ptr,
    g_ptr,
    wfg_ptr,
    wmg_ptr,
    out_ptr,
    n_rows,
    hidden,
    rank,
    stride_h,
    stride_m,
    stride_g,
    stride_wfg,
    stride_wmg,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    m_mask = m_offs < n_rows
    n_mask = n_offs < hidden
    k_mask = k_offs < rank
    m_offs64 = m_offs.to(tl.int64)
    n_offs64 = n_offs.to(tl.int64)
    k_offs64 = k_offs.to(tl.int64)

    dot_ty = tl.bfloat16 if USE_BF16_DOT else tl.float32
    prec: tl.constexpr = "tf32" if USE_BF16_DOT else "ieee"

    g = tl.load(
        g_ptr + m_offs64[:, None] * stride_g + k_offs64[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    wfg = tl.load(
        wfg_ptr + n_offs64[:, None] * stride_wfg + k_offs64[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    wmg = tl.load(
        wmg_ptr + n_offs64[:, None] * stride_wmg + k_offs64[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)

    fg = tl.dot(g, tl.trans(wfg), input_precision=prec)
    mg = tl.dot(g, tl.trans(wmg), input_precision=prec)

    mn_mask = m_mask[:, None] & n_mask[None, :]
    h = tl.load(h_ptr + m_offs64[:, None] * stride_h + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + m_offs64[:, None] * stride_m + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)

    out = (1.0 - _tanh(fg)) * h + _tanh(mg) * m
    tl.store(out_ptr + m_offs64[:, None] * hidden + n_offs64[None, :], out, mask=mn_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden",
        "rank",
        "stride_h",
        "stride_m",
        "stride_g",
        "stride_wfg",
        "stride_wmg",
        "stride_dy",
    ]
)
def _message_gate_up_blend_bwd_kernel(
    h_ptr,
    m_ptr,
    g_ptr,
    wfg_ptr,
    wmg_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    dmg_ptr,
    n_rows,
    hidden,
    rank,
    stride_h,
    stride_m,
    stride_g,
    stride_wfg,
    stride_wmg,
    stride_dy,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
    NEED_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    # 2D tiled backward (no loop, no atomics, zero register spilling); dg is finished by cuBLAS mm+addmm_.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    m_mask = m_offs < n_rows
    n_mask = n_offs < hidden
    k_mask = k_offs < rank
    mn_mask = m_mask[:, None] & n_mask[None, :]
    m_offs64 = m_offs.to(tl.int64)
    n_offs64 = n_offs.to(tl.int64)
    k_offs64 = k_offs.to(tl.int64)

    dot_ty = tl.bfloat16 if USE_BF16_DOT else tl.float32
    prec: tl.constexpr = "tf32" if USE_BF16_DOT else "ieee"

    g = tl.load(
        g_ptr + m_offs64[:, None] * stride_g + k_offs64[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    wfg = tl.load(
        wfg_ptr + n_offs64[:, None] * stride_wfg + k_offs64[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    wmg = tl.load(
        wmg_ptr + n_offs64[:, None] * stride_wmg + k_offs64[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)

    fg = tl.dot(g, tl.trans(wfg), input_precision=prec)
    mg = tl.dot(g, tl.trans(wmg), input_precision=prec)
    th_fg = _tanh(fg)
    th_mg = _tanh(mg)

    dy = tl.load(dy_ptr + m_offs64[:, None] * stride_dy + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
    out_offs = m_offs64[:, None] * hidden + n_offs64[None, :]

    if NEED_H:
        tl.store(dh_ptr + out_offs, (dy * (1.0 - th_fg)).to(dh_ptr.dtype.element_ty), mask=mn_mask)
    if NEED_M:
        tl.store(dm_ptr + out_offs, (dy * th_mg).to(dm_ptr.dtype.element_ty), mask=mn_mask)
    if NEED_G:
        h = tl.load(h_ptr + m_offs64[:, None] * stride_h + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_offs64[:, None] * stride_m + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        dfg = -dy * h * (1.0 - th_fg * th_fg)
        dmg = dy * m * (1.0 - th_mg * th_mg)
        tl.store(dfg_ptr + out_offs, dfg.to(dfg_ptr.dtype.element_ty), mask=mn_mask)
        tl.store(dmg_ptr + out_offs, dmg.to(dmg_ptr.dtype.element_ty), mask=mn_mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "hidden",
        "rank",
        "stride_h",
        "stride_m",
        "stride_g",
        "stride_wfg",
        "stride_wmg",
        "stride_dy",
    ]
)
def _message_gate_up_blend_bwd_fused_dg_kernel(
    h_ptr,
    m_ptr,
    g_ptr,
    wfg_ptr,
    wmg_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dg_ptr,
    n_rows,
    hidden,
    rank,
    stride_h,
    stride_m,
    stride_g,
    stride_wfg,
    stride_wmg,
    stride_dy,
    NEED_H: tl.constexpr,
    NEED_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    # Single-pass fused backward: keeps g [BLOCK_M, BLOCK_K] and fp32 dg_acc [BLOCK_M, BLOCK_K] in registers while
    # streaming across hidden in BLOCK_N tiles — eliminates both [T, H] dfg/dmg HBM buffers and two cuBLAS GEMMs.
    pid_m = tl.program_id(0)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_offs = tl.arange(0, BLOCK_K)
    m_mask = m_offs < n_rows
    k_mask = k_offs < rank
    m_offs64 = m_offs.to(tl.int64)
    k_offs64 = k_offs.to(tl.int64)

    dot_ty = tl.bfloat16 if USE_BF16_DOT else tl.float32
    prec: tl.constexpr = "tf32" if USE_BF16_DOT else "ieee"

    g = tl.load(
        g_ptr + m_offs64[:, None] * stride_g + k_offs64[None, :],
        mask=m_mask[:, None] & k_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    dg_acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n_start in range(0, hidden, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < hidden
        mn_mask = m_mask[:, None] & n_mask[None, :]
        n_offs64 = n_offs.to(tl.int64)

        wfg = tl.load(
            wfg_ptr + n_offs64[:, None] * stride_wfg + k_offs64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(dot_ty)
        wmg = tl.load(
            wmg_ptr + n_offs64[:, None] * stride_wmg + k_offs64[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(dot_ty)

        fg = tl.dot(g, tl.trans(wfg), input_precision=prec)
        mg = tl.dot(g, tl.trans(wmg), input_precision=prec)
        th_fg = _tanh(fg)
        th_mg = _tanh(mg)

        dy = tl.load(dy_ptr + m_offs64[:, None] * stride_dy + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        out_offs = m_offs64[:, None] * hidden + n_offs64[None, :]

        if NEED_H:
            tl.store(dh_ptr + out_offs, (dy * (1.0 - th_fg)).to(dh_ptr.dtype.element_ty), mask=mn_mask)
        if NEED_M:
            tl.store(dm_ptr + out_offs, (dy * th_mg).to(dm_ptr.dtype.element_ty), mask=mn_mask)

        h = tl.load(h_ptr + m_offs64[:, None] * stride_h + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_offs64[:, None] * stride_m + n_offs64[None, :], mask=mn_mask, other=0.0).to(tl.float32)
        dfg = tl.where(mn_mask, -dy * h * (1.0 - th_fg * th_fg), 0.0).to(dot_ty)
        dmg = tl.where(mn_mask, dy * m * (1.0 - th_mg * th_mg), 0.0).to(dot_ty)
        dg_acc += tl.dot(dfg, wfg, input_precision=prec)
        dg_acc += tl.dot(dmg, wmg, input_precision=prec)

    tl.store(
        dg_ptr + m_offs64[:, None] * rank + k_offs64[None, :],
        dg_acc.to(dg_ptr.dtype.element_ty),
        mask=m_mask[:, None] & k_mask[None, :],
    )


class _FusedMessageGateUpBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        gate_hidden: torch.Tensor,
        w_fg: torch.Tensor,
        w_mg: torch.Tensor,
    ) -> torch.Tensor:
        h_2d, stride_h = _as_2d_rows(hidden_states)
        m_2d, stride_m = _as_2d_rows(message)
        g_2d, stride_g = _as_2d_rows(gate_hidden)
        wfg_c = w_fg if w_fg.stride(-1) == 1 else w_fg.contiguous()
        wmg_c = w_mg if w_mg.stride(-1) == 1 else w_mg.contiguous()

        n_rows, hidden = h_2d.shape
        rank = g_2d.shape[-1]
        block_k = max(16, triton.next_power_of_2(rank))
        use_bf16_dot = gate_hidden.dtype != torch.float32
        out = torch.empty(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)

        grid = (triton.cdiv(n_rows, _MG_UP_BLOCK_M), triton.cdiv(hidden, _MG_UP_BLOCK_N))
        _message_gate_up_blend_fwd_kernel[grid](
            h_2d,
            m_2d,
            g_2d,
            wfg_c,
            wmg_c,
            out,
            n_rows,
            hidden,
            rank,
            stride_h,
            stride_m,
            stride_g,
            wfg_c.stride(0),
            wmg_c.stride(0),
            BLOCK_M=_MG_UP_BLOCK_M,
            BLOCK_N=_MG_UP_BLOCK_N,
            BLOCK_K=block_k,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=8 if use_bf16_dot else 4,
        )
        ctx.save_for_backward(h_2d, m_2d, g_2d, wfg_c, wmg_c)
        ctx.meta = (
            hidden_states.shape,
            gate_hidden.shape,
            stride_h,
            stride_m,
            stride_g,
            block_k,
            use_bf16_dot,
        )
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        need_h, need_m, need_g = ctx.needs_input_grad[:3]
        if not (need_h or need_m or need_g):
            return None, None, None, None, None
        h_2d, m_2d, g_2d, wfg_c, wmg_c = ctx.saved_tensors
        in_shape, g_shape, stride_h, stride_m, stride_g, block_k, use_bf16_dot = ctx.meta
        n_rows, hidden = h_2d.shape
        rank = g_2d.shape[-1]
        dy_2d, stride_dy = _as_2d_rows(grad_out)

        dot_dtype = torch.bfloat16 if use_bf16_dot else torch.float32
        dh = torch.empty(in_shape, dtype=h_2d.dtype, device=h_2d.device) if need_h else None
        dm = torch.empty(in_shape, dtype=m_2d.dtype, device=m_2d.device) if need_m else None
        dummy_f = torch.empty((1,), dtype=dot_dtype, device=h_2d.device)

        if need_g:
            dg = torch.empty(g_shape, dtype=g_2d.dtype, device=h_2d.device)
            if not use_bf16_dot or n_rows <= 2048:
                fused_bm = 16
            elif n_rows <= 8192 or block_k > 64:
                fused_bm = 32
            else:
                fused_bm = 64
            fused_warps = 8 if (use_bf16_dot and fused_bm >= 64) else 4
            _message_gate_up_blend_bwd_fused_dg_kernel[(triton.cdiv(n_rows, fused_bm),)](
                h_2d,
                m_2d,
                g_2d,
                wfg_c,
                wmg_c,
                dy_2d,
                dh if dh is not None else dummy_f,
                dm if dm is not None else dummy_f,
                dg,
                n_rows,
                hidden,
                rank,
                stride_h,
                stride_m,
                stride_g,
                wfg_c.stride(0),
                wmg_c.stride(0),
                stride_dy,
                NEED_H=need_h,
                NEED_M=need_m,
                BLOCK_M=fused_bm,
                BLOCK_N=_MG_UP_BLOCK_N,
                BLOCK_K=block_k,
                USE_BF16_DOT=use_bf16_dot,
                num_warps=fused_warps,
            )
            return dh, dm, dg, None, None

        grid = (triton.cdiv(n_rows, _MG_UP_BLOCK_M), triton.cdiv(hidden, _MG_UP_BLOCK_N))
        _message_gate_up_blend_bwd_kernel[grid](
            h_2d,
            m_2d,
            g_2d,
            wfg_c,
            wmg_c,
            dy_2d,
            dh if dh is not None else dummy_f,
            dm if dm is not None else dummy_f,
            dummy_f,
            dummy_f,
            n_rows,
            hidden,
            rank,
            stride_h,
            stride_m,
            stride_g,
            wfg_c.stride(0),
            wmg_c.stride(0),
            stride_dy,
            NEED_H=need_h,
            NEED_M=need_m,
            NEED_G=False,
            BLOCK_M=_MG_UP_BLOCK_M,
            BLOCK_N=_MG_UP_BLOCK_N,
            BLOCK_K=block_k,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=8 if use_bf16_dot else 4,
        )
        return dh, dm, None, None, None


@torch.compiler.disable
def fused_message_gate_up_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    gate_hidden: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
) -> torch.Tensor:
    """SRAM-fused ``(1 - tanh(gate_hidden @ w_fg.T)) * hidden_states + tanh(gate_hidden @ w_mg.T) * message``
    in fp32 for frozen gate projection weights ``w_fg`` and ``w_mg`` (rank <= 128)."""
    return _FusedMessageGateUpBlend.apply(hidden_states, message, gate_hidden, w_fg, w_mg)


def can_use_fused_message_gate_up_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    gate_hidden: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
) -> bool:
    return (
        hidden_states.is_cuda
        and message.is_cuda
        and gate_hidden.is_cuda
        and hidden_states.shape == message.shape
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and message.dtype in _SUPPORTED_DTYPES
        and gate_hidden.dtype in _SUPPORTED_DTYPES
        and w_fg.dtype in _SUPPORTED_DTYPES
        and w_mg.dtype in _SUPPORTED_DTYPES
        and not w_fg.requires_grad
        and not w_mg.requires_grad
        and hidden_states.numel() > 0
        and 0 < gate_hidden.shape[-1] <= _MG_UP_MAX_RANK
    )


def warm_inkling2_norm_kernels(
    device: torch.device,
    *,
    l2_specs: set[tuple[torch.dtype, torch.dtype | None, int, bool]],
    gate_specs: set[tuple[torch.dtype, torch.dtype]],
    message_gate_specs: set[tuple[torch.dtype, torch.dtype, torch.dtype]],
    message_gate_up_specs: set[tuple[torch.dtype, torch.dtype, torch.dtype, int]] | None = None,
) -> None:
    """Pre-compile the L2-clip, sigmoid-gate and message-gate Triton binaries on ``device``.
    ``l2_specs`` holds ``(x_dtype, scale_dtype_or_None, head_dim, has_log_scale)``; ``gate_specs`` holds
    ``(attn_dtype, gate_dtype)``; ``message_gate_specs`` holds ``(down_dtype, fg_dtype, mg_dtype)``."""
    if device.type != "cuda":
        return

    for x_dtype, scale_dtype, head_dim, has_log_scale in sorted(l2_specs, key=str):
        if x_dtype not in _SUPPORTED_DTYPES or not (0 < head_dim <= _MAX_L2_D):
            continue
        if scale_dtype is not None and scale_dtype not in _SUPPORTED_DTYPES:
            continue
        pos = torch.zeros((1, 2), dtype=torch.int64, device=device) if has_log_scale else None
        # Warm both COMPUTE_DSCALE=False (LoRA / frozen scale) and COMPUTE_DSCALE=True (full fine-tune).
        scale_grad_modes = (False, True) if scale_dtype is not None else (False,)
        for scale_grad in scale_grad_modes:
            x = torch.zeros((1, 2, 1, head_dim), dtype=x_dtype, device=device, requires_grad=True)
            scale = (
                torch.ones((1, head_dim), dtype=scale_dtype, device=device, requires_grad=scale_grad)
                if scale_dtype is not None
                else None
            )
            out = l2_clip(x, 1.0, scale, pos, log_scaling_alpha=0.1, log_scaling_n_floor=16.0)
            targets = (x, scale) if scale_grad else (x,)
            torch.autograd.grad(out, targets, torch.ones_like(out))

    for attn_dtype, gate_dtype in sorted(gate_specs, key=str):
        if attn_dtype not in _SUPPORTED_DTYPES or gate_dtype not in _SUPPORTED_DTYPES:
            continue
        a = torch.zeros((1, 2, 16), dtype=attn_dtype, device=device, requires_grad=True)
        g = torch.zeros((1, 2, 16), dtype=gate_dtype, device=device, requires_grad=True)
        out = sigmoid_gate_mul(a, g)
        torch.autograd.grad(out, (a, g), torch.ones_like(out))

    for down_dtype, fg_dtype, mg_dtype in sorted(message_gate_specs, key=str):
        if not all(d in _SUPPORTED_DTYPES for d in (down_dtype, fg_dtype, mg_dtype)):
            continue
        h = torch.zeros((1, 2, 16), dtype=torch.float32, device=device, requires_grad=True)
        m = torch.zeros((1, 2, 16), dtype=torch.float32, device=device, requires_grad=True)
        cat_out = dual_rms_norm_cat(h, m, 1e-6, down_dtype)
        torch.autograd.grad(cat_out, (h, m), torch.ones_like(cat_out))
        fg = torch.zeros((1, 2, 16), dtype=fg_dtype, device=device, requires_grad=True)
        mg = torch.zeros((1, 2, 16), dtype=mg_dtype, device=device, requires_grad=True)
        blend_out = message_gate_blend(h, m, fg, mg)
        torch.autograd.grad(blend_out, (h, m, fg, mg), torch.ones_like(blend_out))

    for down_dtype, fg_dtype, mg_dtype, rank in sorted(message_gate_up_specs or (), key=str):
        if not all(d in _SUPPORTED_DTYPES for d in (down_dtype, fg_dtype, mg_dtype)) or not (0 < rank <= _MG_UP_MAX_RANK):
            continue
        wfg = torch.zeros((128, rank), dtype=fg_dtype, device=device, requires_grad=False)
        wmg = torch.zeros((128, rank), dtype=mg_dtype, device=device, requires_grad=False)
        h = torch.zeros((1, 2, 128), dtype=torch.float32, device=device, requires_grad=True)
        m = torch.zeros((1, 2, 128), dtype=torch.float32, device=device, requires_grad=True)
        g = torch.zeros((1, 2, rank), dtype=down_dtype, device=device, requires_grad=True)
        out = fused_message_gate_up_blend(h, m, g, wfg, wmg)
        torch.autograd.grad(out, (h, m, g), torch.ones_like(out))
        # Pre-compile all BLOCK_M specializations (16, 32, 64) of the single-pass fused dg backward kernel so
        # larger batches (4k..48k) never trigger Triton JIT mid-step or inside CUDA Graph capture.
        block_k = max(16, triton.next_power_of_2(rank))
        use_bf16_dot = down_dtype != torch.float32
        dy = torch.zeros((2, 128), dtype=torch.float32, device=device)
        dh = torch.empty((2, 128), dtype=torch.float32, device=device)
        dm = torch.empty((2, 128), dtype=torch.float32, device=device)
        dg = torch.empty((2, rank), dtype=down_dtype, device=device)
        bm_list = (16, 32, 64) if (use_bf16_dot and block_k <= 64) else ((16, 32) if use_bf16_dot else (16,))
        for fused_bm in bm_list:
            fused_warps = 8 if (use_bf16_dot and fused_bm >= 64) else 4
            _message_gate_up_blend_bwd_fused_dg_kernel[(1,)](
                h.view(2, 128),
                m.view(2, 128),
                g.view(2, rank),
                wfg,
                wmg,
                dy,
                dh,
                dm,
                dg,
                2,
                128,
                rank,
                128,
                128,
                rank,
                wfg.stride(0),
                wmg.stride(0),
                128,
                NEED_H=True,
                NEED_M=True,
                BLOCK_M=fused_bm,
                BLOCK_N=_MG_UP_BLOCK_N,
                BLOCK_K=block_k,
                USE_BF16_DOT=use_bf16_dot,
                num_warps=fused_warps,
            )
