"""Fused Triton block and message attention residual for Inkling 2 and Inkling-2-Mini.
Reads ``block_states``, ``partial`` and ``queries`` in place without ``torch.cat`` or fp32 ``[N, K, H]`` copies,
loops dynamically over the block count so every layer shares one compiled binary, and skips the query reduction when
``queries`` is frozen."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SINGLE_QUERY_BLOCK_H = 512
_MULTI_QUERY_BUDGET = 1024
_DQ_BLOCK_H = 256
_DQ_MAX_SPLITS = 64
_NUM_WARPS = 4
_MAX_I32 = (1 << 31) - 1

_FWD_RUNTIME_ARGS = ("n_prev", "hidden", "stride_bn", "stride_bk", "stride_pn", "stride_q0", "eps", "inv_sqrt_h")
_BWD_RUNTIME_ARGS = (
    "n_prev",
    "hidden",
    "stride_bn",
    "stride_bk",
    "stride_pn",
    "stride_q0",
    "stride_dbn",
    "stride_dbk",
    "stride_dpn",
    "inv_sqrt_h",
    "need_db",
    "need_dp",
)
_DQ_RUNTIME_ARGS = ("n_tokens", "n_prev", "hidden", "chunk_size", "stride_bn", "stride_bk", "stride_pn", "inv_sqrt_h")


def _block_h_for_queries(num_queries: int) -> int:
    if num_queries == 1:
        return _SINGLE_QUERY_BLOCK_H
    q_pad = triton.next_power_of_2(num_queries)
    return max(64, _MULTI_QUERY_BUDGET // q_pad)


def _leading_flattenable(tensor: torch.Tensor, trailing_dims: int) -> bool:
    if tensor.stride(-1) != 1:
        return False
    lead_end = tensor.ndim - trailing_dims
    for idx in range(lead_end - 1):
        if tensor.shape[idx] > 1 and tensor.stride(idx) != tensor.shape[idx + 1] * tensor.stride(idx + 1):
            return False
    return True


def _as_3d_blocks(block_states: torch.Tensor, n_tokens: int) -> tuple[torch.Tensor, int, int]:
    """Flatten leading dims into ``[N, K_b, H]`` without copying when dim ``-2`` was sliced (``previous_block_states``)."""
    n_prev, hidden = block_states.shape[-2], block_states.shape[-1]
    if n_prev == 0:
        return block_states.reshape(n_tokens, 0, hidden), 0, 0
    if _leading_flattenable(block_states, trailing_dims=2):
        flat = block_states.reshape(n_tokens, n_prev, hidden)
        stride_bn, stride_bk = flat.stride(0), flat.stride(1)
        if 0 <= stride_bn <= _MAX_I32 and 0 <= stride_bk <= _MAX_I32:
            return flat, stride_bn, stride_bk
    flat = block_states.contiguous().view(n_tokens, n_prev, hidden)
    return flat, flat.stride(0), flat.stride(1)


def _as_2d_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    hidden = tensor.shape[-1]
    if _leading_flattenable(tensor, trailing_dims=1):
        flat = tensor.reshape(-1, hidden)
        stride_n = flat.stride(0)
        if 0 <= stride_n <= _MAX_I32:
            return flat, stride_n
    flat = tensor.contiguous().view(-1, hidden)
    return flat, flat.stride(0)


def _safe_ptr(tensor: torch.Tensor) -> torch.Tensor:
    """Replace a zero-element CUDA tensor with a 1-element dummy of the same dtype so Triton never sees address 0."""
    if tensor.numel() > 0:
        return tensor
    return torch.empty((1,), dtype=tensor.dtype, device=tensor.device)


@triton.jit(
    do_not_specialize=list(_FWD_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["block_ptr", "partial_ptr", "query_ptr"],
)
def _attn_res_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    scores_ptr,
    weights_ptr,
    n_prev,
    hidden,
    stride_bn,
    stride_bk,
    stride_pn,
    stride_q0,
    eps,
    inv_sqrt_h,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)
    n_blocks = n_prev + 1
    row_blocks = row * n_blocks

    if Q == 1:
        max_score = tl.full((), -float("inf"), dtype=tl.float32)
        for k in range(0, n_prev):
            k64 = zero64 + k
            base = row * stride_bn + k64 * stride_bk
            sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(block_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                q = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                sum_sq += x * x
                dot_acc += x * q
            rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
            score = tl.sum(dot_acc, axis=0) * rstd * inv_sqrt_h
            tl.store(rstd_ptr + row_blocks + k64, rstd)
            tl.store(scores_ptr + row_blocks + k64, score)
            max_score = tl.maximum(max_score, score)

        p_base = row * stride_pn
        sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            sum_sq += x * x
            dot_acc += x * q
        rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        score = tl.sum(dot_acc, axis=0) * rstd * inv_sqrt_h
        last_k = zero64 + n_prev
        tl.store(rstd_ptr + row_blocks + last_k, rstd)
        tl.store(scores_ptr + row_blocks + last_k, score)
        max_score = tl.maximum(max_score, score)

        denom = tl.zeros((), dtype=tl.float32)
        for k in range(0, n_blocks):
            k64 = zero64 + k
            w = tl.exp(tl.load(scores_ptr + row_blocks + k64) - max_score)
            tl.store(weights_ptr + row_blocks + k64, w)
            denom += w
        inv_denom = 1.0 / denom
        for k in range(0, n_blocks):
            k64 = zero64 + k
            w = tl.load(weights_ptr + row_blocks + k64) * inv_denom
            tl.store(weights_ptr + row_blocks + k64, w)

        out_base = row * hidden
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for k in range(0, n_prev):
                k64 = zero64 + k
                x = tl.load(block_ptr + row * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                    tl.float32
                )
                u = x * tl.load(rstd_ptr + row_blocks + k64)
                acc += tl.load(weights_ptr + row_blocks + k64) * u
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            u = x * tl.load(rstd_ptr + row_blocks + last_k)
            acc += tl.load(weights_ptr + row_blocks + last_k) * u
            tl.store(out_ptr + out_base + cols, acc, mask=in_col)
    else:
        q_lanes = tl.arange(0, Q_PAD)
        in_q = q_lanes < Q
        q_row_offs = q_lanes[:, None].to(tl.int64) * stride_q0
        max_score = tl.full((Q_PAD,), -float("inf"), dtype=tl.float32)

        for k in range(0, n_prev):
            k64 = zero64 + k
            base = row * stride_bn + k64 * stride_bk
            sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dot_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(block_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                q_mat = tl.load(
                    query_ptr + q_row_offs + cols[None, :],
                    mask=in_q[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                sum_sq += x * x
                dot_acc += q_mat * x[None, :]
            rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
            score = tl.sum(dot_acc, axis=1) * (rstd * inv_sqrt_h)
            tl.store(rstd_ptr + row_blocks + k64, rstd)
            tl.store(scores_ptr + (row_blocks + k64) * Q + q_lanes, score, mask=in_q)
            max_score = tl.maximum(max_score, tl.where(in_q, score, -float("inf")))

        p_base = row * stride_pn
        sum_sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            q_mat = tl.load(
                query_ptr + q_row_offs + cols[None, :],
                mask=in_q[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_sq += x * x
            dot_acc += q_mat * x[None, :]
        rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / hidden + eps)
        score = tl.sum(dot_acc, axis=1) * (rstd * inv_sqrt_h)
        last_k = zero64 + n_prev
        tl.store(rstd_ptr + row_blocks + last_k, rstd)
        tl.store(scores_ptr + (row_blocks + last_k) * Q + q_lanes, score, mask=in_q)
        max_score = tl.maximum(max_score, tl.where(in_q, score, -float("inf")))

        denom = tl.zeros((Q_PAD,), dtype=tl.float32)
        for k in range(0, n_blocks):
            k64 = zero64 + k
            s = tl.load(scores_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
            w = tl.where(in_q, tl.exp(tl.where(in_q, s - max_score, 0.0)), 0.0)
            tl.store(weights_ptr + (row_blocks + k64) * Q + q_lanes, w, mask=in_q)
            denom += w
        inv_denom = tl.where(in_q, 1.0 / tl.where(in_q, denom, 1.0), 0.0)
        for k in range(0, n_blocks):
            k64 = zero64 + k
            w = tl.load(weights_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0) * inv_denom
            tl.store(weights_ptr + (row_blocks + k64) * Q + q_lanes, w, mask=in_q)

        out_row_offs = (row * Q + q_lanes[:, None].to(tl.int64)) * hidden
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for k in range(0, n_prev):
                k64 = zero64 + k
                x = tl.load(block_ptr + row * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                    tl.float32
                )
                u = x * tl.load(rstd_ptr + row_blocks + k64)
                w = tl.load(weights_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
                acc += w[:, None] * u[None, :]
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            u = x * tl.load(rstd_ptr + row_blocks + last_k)
            w = tl.load(weights_ptr + (row_blocks + last_k) * Q + q_lanes, mask=in_q, other=0.0)
            acc += w[:, None] * u[None, :]
            tl.store(out_ptr + out_row_offs + cols[None, :], acc, mask=in_q[:, None] & in_col[None, :])


@triton.jit(
    do_not_specialize=list(_BWD_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["block_ptr", "partial_ptr", "query_ptr", "dout_ptr", "dblock_ptr", "dpartial_ptr"],
)
def _attn_res_bwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    dout_ptr,
    rstd_ptr,
    scores_ptr,
    weights_ptr,
    ds_ptr,
    dot_u_ptr,
    dblock_ptr,
    dpartial_ptr,
    n_prev,
    hidden,
    stride_bn,
    stride_bk,
    stride_pn,
    stride_q0,
    stride_dbn,
    stride_dbk,
    stride_dpn,
    inv_sqrt_h,
    need_db,
    need_dp,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # u_k = x_k * r_k, s_{k,q} = <u_k, q_q>/sqrt(H), p_{k,q} = softmax_k(s_{k,q}), y_q = sum_k p_{k,q} u_k.
    # <du_k, u_k> = sum_q (p_{k,q} * dp_{k,q} + ds_{k,q} * s_{k,q}) avoids a third pass over x_k.
    row = tl.program_id(0).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)
    n_blocks = n_prev + 1
    row_blocks = row * n_blocks
    last_k = zero64 + n_prev
    inv_h = 1.0 / hidden
    p_base = row * stride_pn

    if Q == 1:
        dout_base = row * hidden
        d_dot = tl.zeros((), dtype=tl.float32)
        for k in range(0, n_prev):
            k64 = zero64 + k
            base = row * stride_bn + k64 * stride_bk
            dp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(block_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy = tl.load(dout_ptr + dout_base + cols, mask=in_col, other=0.0).to(tl.float32)
                dp_acc += dy * x
            rstd = tl.load(rstd_ptr + row_blocks + k64)
            dp = tl.sum(dp_acc, axis=0) * rstd
            p_k = tl.load(weights_ptr + row_blocks + k64)
            tl.store(ds_ptr + row_blocks + k64, dp)
            d_dot += p_k * dp

        dp_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + dout_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dp_acc += dy * x
        rstd = tl.load(rstd_ptr + row_blocks + last_k)
        dp = tl.sum(dp_acc, axis=0) * rstd
        p_last = tl.load(weights_ptr + row_blocks + last_k)
        tl.store(ds_ptr + row_blocks + last_k, dp)
        d_dot += p_last * dp

        for k in range(0, n_blocks):
            k64 = zero64 + k
            dp_k = tl.load(ds_ptr + row_blocks + k64)
            p_k = tl.load(weights_ptr + row_blocks + k64)
            s_k = tl.load(scores_ptr + row_blocks + k64)
            ds_k = p_k * (dp_k - d_dot)
            tl.store(ds_ptr + row_blocks + k64, ds_k)
            tl.store(dot_u_ptr + row_blocks + k64, p_k * dp_k + ds_k * s_k)

        if need_db + need_dp > 0:
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy = tl.load(dout_ptr + dout_base + cols, mask=in_col, other=0.0).to(tl.float32)
                q = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
                if need_db != 0:
                    for k in range(0, n_prev):
                        k64 = zero64 + k
                        x = tl.load(block_ptr + row * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                            tl.float32
                        )
                        r_k = tl.load(rstd_ptr + row_blocks + k64)
                        p_k = tl.load(weights_ptr + row_blocks + k64)
                        ds_k = tl.load(ds_ptr + row_blocks + k64)
                        dot_k = tl.load(dot_u_ptr + row_blocks + k64)
                        du = p_k * dy + (ds_k * inv_sqrt_h) * q
                        dx = r_k * (du - (dot_k * inv_h) * (x * r_k))
                        tl.store(
                            dblock_ptr + row * stride_dbn + k64 * stride_dbk + cols,
                            dx.to(dblock_ptr.dtype.element_ty),
                            mask=in_col,
                        )
                if need_dp != 0:
                    x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    r_k = tl.load(rstd_ptr + row_blocks + last_k)
                    p_k = tl.load(weights_ptr + row_blocks + last_k)
                    ds_k = tl.load(ds_ptr + row_blocks + last_k)
                    dot_k = tl.load(dot_u_ptr + row_blocks + last_k)
                    du = p_k * dy + (ds_k * inv_sqrt_h) * q
                    dx = r_k * (du - (dot_k * inv_h) * (x * r_k))
                    tl.store(
                        dpartial_ptr + row * stride_dpn + cols,
                        dx.to(dpartial_ptr.dtype.element_ty),
                        mask=in_col,
                    )
    else:
        q_lanes = tl.arange(0, Q_PAD)
        in_q = q_lanes < Q
        q_row_offs = q_lanes[:, None].to(tl.int64) * stride_q0
        dout_row_offs = (row * Q + q_lanes[:, None].to(tl.int64)) * hidden
        d_dot = tl.zeros((Q_PAD,), dtype=tl.float32)

        for k in range(0, n_prev):
            k64 = zero64 + k
            base = row * stride_bn + k64 * stride_bk
            dp_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                x = tl.load(block_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
                dy_mat = tl.load(
                    dout_ptr + dout_row_offs + cols[None, :],
                    mask=in_q[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                dp_acc += dy_mat * x[None, :]
            rstd = tl.load(rstd_ptr + row_blocks + k64)
            dp = tl.sum(dp_acc, axis=1) * rstd
            p_k = tl.load(weights_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
            tl.store(ds_ptr + (row_blocks + k64) * Q + q_lanes, dp, mask=in_q)
            d_dot += p_k * dp

        dp_acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for h_start in range(0, hidden, BLOCK_H):
            cols = h_start + tl.arange(0, BLOCK_H)
            in_col = cols < hidden
            x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            dy_mat = tl.load(
                dout_ptr + dout_row_offs + cols[None, :],
                mask=in_q[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            dp_acc += dy_mat * x[None, :]
        rstd = tl.load(rstd_ptr + row_blocks + last_k)
        dp = tl.sum(dp_acc, axis=1) * rstd
        p_last = tl.load(weights_ptr + (row_blocks + last_k) * Q + q_lanes, mask=in_q, other=0.0)
        tl.store(ds_ptr + (row_blocks + last_k) * Q + q_lanes, dp, mask=in_q)
        d_dot += p_last * dp

        for k in range(0, n_blocks):
            k64 = zero64 + k
            dp_k = tl.load(ds_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
            p_k = tl.load(weights_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
            s_k = tl.load(scores_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
            ds_k = p_k * (dp_k - d_dot)
            tl.store(ds_ptr + (row_blocks + k64) * Q + q_lanes, ds_k, mask=in_q)
            tl.store(dot_u_ptr + row_blocks + k64, tl.sum(tl.where(in_q, p_k * dp_k + ds_k * s_k, 0.0), axis=0))

        if need_db + need_dp > 0:
            for h_start in range(0, hidden, BLOCK_H):
                cols = h_start + tl.arange(0, BLOCK_H)
                in_col = cols < hidden
                dy_mat = tl.load(
                    dout_ptr + dout_row_offs + cols[None, :],
                    mask=in_q[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                q_mat = tl.load(
                    query_ptr + q_row_offs + cols[None, :],
                    mask=in_q[:, None] & in_col[None, :],
                    other=0.0,
                ).to(tl.float32)
                if need_db != 0:
                    for k in range(0, n_prev):
                        k64 = zero64 + k
                        x = tl.load(block_ptr + row * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                            tl.float32
                        )
                        r_k = tl.load(rstd_ptr + row_blocks + k64)
                        dot_k = tl.load(dot_u_ptr + row_blocks + k64)
                        p_k = tl.load(weights_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
                        ds_k = tl.load(ds_ptr + (row_blocks + k64) * Q + q_lanes, mask=in_q, other=0.0)
                        du = tl.sum(p_k[:, None] * dy_mat + (ds_k * inv_sqrt_h)[:, None] * q_mat, axis=0)
                        dx = r_k * (du - (dot_k * inv_h) * (x * r_k))
                        tl.store(
                            dblock_ptr + row * stride_dbn + k64 * stride_dbk + cols,
                            dx.to(dblock_ptr.dtype.element_ty),
                            mask=in_col,
                        )
                if need_dp != 0:
                    x = tl.load(partial_ptr + p_base + cols, mask=in_col, other=0.0).to(tl.float32)
                    r_k = tl.load(rstd_ptr + row_blocks + last_k)
                    dot_k = tl.load(dot_u_ptr + row_blocks + last_k)
                    p_k = tl.load(weights_ptr + (row_blocks + last_k) * Q + q_lanes, mask=in_q, other=0.0)
                    ds_k = tl.load(ds_ptr + (row_blocks + last_k) * Q + q_lanes, mask=in_q, other=0.0)
                    du = tl.sum(p_k[:, None] * dy_mat + (ds_k * inv_sqrt_h)[:, None] * q_mat, axis=0)
                    dx = r_k * (du - (dot_k * inv_h) * (x * r_k))
                    tl.store(
                        dpartial_ptr + row * stride_dpn + cols,
                        dx.to(dpartial_ptr.dtype.element_ty),
                        mask=in_col,
                    )


@triton.jit(
    do_not_specialize=list(_DQ_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["block_ptr", "partial_ptr"],
)
def _attn_res_dq_kernel(
    block_ptr,
    partial_ptr,
    rstd_ptr,
    ds_ptr,
    partial_dq_ptr,
    n_tokens,
    n_prev,
    hidden,
    chunk_size,
    stride_bn,
    stride_bk,
    stride_pn,
    inv_sqrt_h,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    zero64 = tl.zeros((), dtype=tl.int64)
    n_blocks = n_prev + 1
    last_k = zero64 + n_prev
    n_start = split_id * chunk_size

    if Q == 1:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for step in range(0, chunk_size):
            n = n_start + step
            if n < n_tokens:
                n_blocks_off = n * n_blocks
                for k in range(0, n_prev):
                    k64 = zero64 + k
                    scale = tl.load(ds_ptr + n_blocks_off + k64) * tl.load(rstd_ptr + n_blocks_off + k64)
                    x = tl.load(block_ptr + n * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                        tl.float32
                    )
                    acc += scale * x
                scale = tl.load(ds_ptr + n_blocks_off + last_k) * tl.load(rstd_ptr + n_blocks_off + last_k)
                x = tl.load(partial_ptr + n * stride_pn + cols, mask=in_col, other=0.0).to(tl.float32)
                acc += scale * x
        tl.store(partial_dq_ptr + split_id * hidden + cols, acc * inv_sqrt_h, mask=in_col)
    else:
        q_lanes = tl.arange(0, Q_PAD)
        in_q = q_lanes < Q
        acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
        for step in range(0, chunk_size):
            n = n_start + step
            if n < n_tokens:
                n_blocks_off = n * n_blocks
                for k in range(0, n_prev):
                    k64 = zero64 + k
                    r_k = tl.load(rstd_ptr + n_blocks_off + k64)
                    w = tl.load(ds_ptr + (n_blocks_off + k64) * Q + q_lanes, mask=in_q, other=0.0) * r_k
                    x = tl.load(block_ptr + n * stride_bn + k64 * stride_bk + cols, mask=in_col, other=0.0).to(
                        tl.float32
                    )
                    acc += w[:, None] * x[None, :]
                r_k = tl.load(rstd_ptr + n_blocks_off + last_k)
                w = tl.load(ds_ptr + (n_blocks_off + last_k) * Q + q_lanes, mask=in_q, other=0.0) * r_k
                x = tl.load(partial_ptr + n * stride_pn + cols, mask=in_col, other=0.0).to(tl.float32)
                acc += w[:, None] * x[None, :]
        out_offs = (split_id * Q + q_lanes[:, None].to(tl.int64)) * hidden + cols[None, :]
        tl.store(partial_dq_ptr + out_offs, acc * inv_sqrt_h, mask=in_q[:, None] & in_col[None, :])


def attention_residual_eager(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Reference fp32 attention residual for CPU or unsupported dtypes, returning ``[..., Q, H]`` in fp32."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    hidden = stacked.shape[-1]
    stacked = F.rms_norm(stacked, (hidden,), None, eps)
    q = queries.float().view(-1, hidden)
    weights = (stacked @ q.T * (hidden**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _triton_forward(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int
]:
    leading = partial.shape[:-1]
    hidden = partial.shape[-1]
    q_2d = queries.reshape(-1, hidden)
    num_queries = q_2d.shape[0]
    if q_2d.stride(-1) != 1 or q_2d.stride(0) < 0 or q_2d.stride(0) > _MAX_I32:
        q_2d = q_2d.contiguous()
    partial_2d, stride_pn = _as_2d_rows(partial)
    n_tokens = partial_2d.shape[0]
    blocks_3d, stride_bn, stride_bk = _as_3d_blocks(block_states, n_tokens)
    n_prev = blocks_3d.shape[1]
    n_blocks = n_prev + 1

    out = torch.empty((n_tokens, num_queries, hidden), dtype=torch.float32, device=partial.device)
    rstd = torch.empty((n_tokens, n_blocks), dtype=torch.float32, device=partial.device)
    scores = torch.empty((n_tokens, n_blocks, num_queries), dtype=torch.float32, device=partial.device)
    weights = torch.empty((n_tokens, n_blocks, num_queries), dtype=torch.float32, device=partial.device)
    q_pad = triton.next_power_of_2(num_queries)
    block_h = _block_h_for_queries(num_queries)
    _attn_res_fwd_kernel[(n_tokens,)](
        _safe_ptr(blocks_3d),
        partial_2d,
        q_2d,
        out,
        rstd,
        scores,
        weights,
        n_prev,
        hidden,
        stride_bn,
        stride_bk,
        stride_pn,
        q_2d.stride(0),
        float(eps),
        hidden**-0.5,
        Q=num_queries,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
        num_warps=_NUM_WARPS,
    )
    return (
        out.view(*leading, num_queries, hidden),
        blocks_3d,
        partial_2d,
        q_2d,
        rstd,
        scores,
        weights,
        stride_bn,
        stride_bk,
        stride_pn,
    )


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
    ) -> torch.Tensor:
        out, blocks_3d, partial_2d, q_2d, rstd, scores, weights, stride_bn, stride_bk, stride_pn = _triton_forward(
            block_states, partial, queries, eps
        )
        ctx.save_for_backward(blocks_3d, partial_2d, q_2d, rstd, scores, weights)
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial.shape
        ctx.query_shape = queries.shape
        ctx.strides = (stride_bn, stride_bk, stride_pn)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_db, need_dp, need_dq, _ = ctx.needs_input_grad
        if not (need_db or need_dp or need_dq):
            return None, None, None, None
        blocks_3d, partial_2d, q_2d, rstd, scores, weights = ctx.saved_tensors
        stride_bn, stride_bk, stride_pn = ctx.strides
        n_tokens, n_prev, hidden = blocks_3d.shape
        num_queries = q_2d.shape[0]
        n_blocks = n_prev + 1
        q_pad = triton.next_power_of_2(num_queries)
        block_h = _block_h_for_queries(num_queries)
        inv_sqrt_h = hidden**-0.5

        dout = grad_out.contiguous().view(n_tokens, num_queries, hidden)
        ds = torch.empty((n_tokens, n_blocks, num_queries), dtype=torch.float32, device=partial_2d.device)
        dot_u = torch.empty((n_tokens, n_blocks), dtype=torch.float32, device=partial_2d.device)

        d_block = None
        if need_db:
            d_block = torch.empty(ctx.block_shape, dtype=blocks_3d.dtype, device=blocks_3d.device)
            d_block_3d = d_block.view(n_tokens, n_prev, hidden)
            d_block_arg = _safe_ptr(d_block_3d)
            stride_dbn, stride_dbk = (d_block_3d.stride(0), d_block_3d.stride(1)) if n_prev > 0 else (0, 0)
        else:
            d_block_arg = torch.empty((1,), dtype=blocks_3d.dtype, device=blocks_3d.device)
            stride_dbn = stride_dbk = 0

        d_partial = None
        if need_dp:
            d_partial = torch.empty(ctx.partial_shape, dtype=partial_2d.dtype, device=partial_2d.device)
            d_partial_2d = d_partial.view(n_tokens, hidden)
            d_partial_arg = d_partial_2d
            stride_dpn = d_partial_2d.stride(0)
        else:
            d_partial_arg = torch.empty((1,), dtype=partial_2d.dtype, device=partial_2d.device)
            stride_dpn = 0

        blocks_arg = _safe_ptr(blocks_3d)
        _attn_res_bwd_kernel[(n_tokens,)](
            blocks_arg,
            partial_2d,
            q_2d,
            dout,
            rstd,
            scores,
            weights,
            ds,
            dot_u,
            d_block_arg,
            d_partial_arg,
            n_prev,
            hidden,
            stride_bn,
            stride_bk,
            stride_pn,
            q_2d.stride(0),
            stride_dbn,
            stride_dbk,
            stride_dpn,
            inv_sqrt_h,
            int(need_db and n_prev > 0),
            int(need_dp),
            Q=num_queries,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            num_warps=_NUM_WARPS,
        )

        d_queries = None
        if need_dq:
            splits = min(_DQ_MAX_SPLITS, n_tokens)
            chunk_size = triton.cdiv(n_tokens, splits)
            partial_dq = torch.empty((splits, num_queries, hidden), dtype=torch.float32, device=q_2d.device)
            dq_block_h = min(_DQ_BLOCK_H, _block_h_for_queries(num_queries))
            grid = (splits, triton.cdiv(hidden, dq_block_h))
            _attn_res_dq_kernel[grid](
                blocks_arg,
                partial_2d,
                rstd,
                ds,
                partial_dq,
                n_tokens,
                n_prev,
                hidden,
                chunk_size,
                stride_bn,
                stride_bk,
                stride_pn,
                inv_sqrt_h,
                Q=num_queries,
                Q_PAD=q_pad,
                BLOCK_H=dq_block_h,
                num_warps=_NUM_WARPS,
            )
            d_queries = partial_dq.sum(dim=0).to(q_2d.dtype).view(ctx.query_shape)

        return d_block, d_partial, d_queries, None


def _can_run_triton(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> bool:
    return (
        block_states.is_cuda
        and partial.is_cuda
        and queries.is_cuda
        and block_states.dtype in _SUPPORTED_DTYPES
        and partial.dtype in _SUPPORTED_DTYPES
        and queries.dtype in _SUPPORTED_DTYPES
        and partial.numel() > 0
        and queries.numel() > 0
        and partial.shape[-1] > 0
    )


@torch.compiler.disable
def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """``[..., K_b, H]`` ``block_states``, ``[..., H]`` ``partial`` and ``[Q, H]`` (or ``[H]``) ``queries`` ->
    ``[..., Q, H]`` fp32 attention residual over the unweighted-RMS-normalized stack ``[block_states, partial]``."""
    hidden = partial.shape[-1]
    if block_states.shape[:-2] != partial.shape[:-1] or block_states.shape[-1] != hidden:
        raise ValueError(
            f"attention_residual expects block_states {tuple(partial.shape[:-1]) + ('K', hidden)}, "
            f"got {tuple(block_states.shape)}."
        )
    if queries.numel() == 0 or queries.numel() % hidden != 0:
        raise ValueError(
            f"attention_residual expects queries divisible by hidden={hidden}, got {tuple(queries.shape)}."
        )
    if not _can_run_triton(block_states, partial, queries):
        return attention_residual_eager(block_states, partial, queries, eps=eps)
    if torch.is_grad_enabled() and (block_states.requires_grad or partial.requires_grad or queries.requires_grad):
        return _AttentionResidual.apply(block_states, partial, queries, eps)
    return _triton_forward(block_states, partial, queries, eps)[0]


def warm_attention_residual_kernels(
    device: torch.device,
    specs: set[tuple[torch.dtype, torch.dtype, torch.dtype, int]],
    hidden: int = 64,
    eps: float = 1e-6,
) -> None:
    """Pre-compile forward, backward and query-grad binaries for each ``(block_dtype, partial_dtype, query_dtype, Q)``
    on ``device``. All shapes and block counts are runtime arguments, so ``hidden`` need not match the model."""
    if device.type != "cuda":
        return
    width = max(1, min(hidden, 64))
    for block_dtype, partial_dtype, query_dtype, num_queries in sorted(specs, key=str):
        if (
            block_dtype not in _SUPPORTED_DTYPES
            or partial_dtype not in _SUPPORTED_DTYPES
            or query_dtype not in _SUPPORTED_DTYPES
        ):
            continue
        blocks = torch.zeros((1, 2, 1, width), dtype=block_dtype, device=device, requires_grad=True)
        partial = torch.zeros((1, 2, width), dtype=partial_dtype, device=device, requires_grad=True)
        queries = torch.zeros((num_queries, width), dtype=query_dtype, device=device, requires_grad=True)
        out = attention_residual(blocks, partial, queries, eps=eps)
        torch.autograd.grad(out, (blocks, partial, queries), torch.ones_like(out))
