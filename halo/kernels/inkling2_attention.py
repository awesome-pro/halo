"""Blackwell-optimized Triton BSHD Near-1024 relative-bias attention + Split-FA4 Far Causal attention for Inkling 2 /
Inkling-2-Mini.

Key design points:
1. Batched across all ``B * H`` (zero serial per-row loop) and directly in BSHD layout (zero Q/K/V/O/sink transposes).
2. Reversed distance indexing ``dist_rev = (k - q) + (extent - 1)`` gives unit +1 contiguity along ``k``, unlocking
   128-bit vectorized loads/stores and cp.async SMEM pipelining on Blackwell SM100/SM103.
3. For ``CompactRelativeBias(rel_states, proj)``, computes ``bias_rev = rel_states @ proj.flip(-1)`` in row-chunks
   and frees it immediately after forward (never saved across checkpoint boundaries; backward recomputes per chunk
   and computes ``d_rel = dbias_rev @ proj_rev.T`` directly without any transpose copy).
4. Fuses per-query attention sinks directly into the near-window online softmax (``m_i = sink, l_i = 1``).
5. On full-attention layers (``S > extent``, unpadded single-doc), offloads zero-bias far causal keys
   (``k <= q - extent``) to FA4 (``flash_attn.cute.flash_attn_func(..., causal=True, return_lse=True)``) and merges
   with exact online-LSE forward + analytical backward feeding ``dlse`` into both branches.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

try:
    from flash_attn.cute import flash_attn_func as _fa4_flash_attn_func
except Exception:  # pragma: no cover - CPU or Hopper builds without FA4
    _fa4_flash_attn_func = None

try:
    import flash_attn_interface as _fa3_interface  # Hopper SM90 FlashAttention-3
except Exception:  # pragma: no cover - CPU or Blackwell builds without FA3
    _fa3_interface = None

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Cap temporary bias_rev chunk to <= ~192 MiB (4,096 tokens at H=24, extent=1024 bf16 = 192 MiB) across both batch
# and sequence dimensions so even 32k/64k/128k single-row sequences stay memory-bounded and L2-friendly.
_BIAS_CHUNK_TOKENS = 4096
_PREPROC_BLOCK_Q = 16


class CompactRelativeBias(NamedTuple):
    """Unmaterialized ``relative_states @ proj`` carried from ``RelativePositionBias`` into attention."""

    rel_states: torch.Tensor  # [B, S, H, D_REL]
    proj: torch.Tensor  # [D_REL, EXTENT]


@functools.lru_cache(maxsize=None)
def _cuda_sm(device_idx: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_idx)


def _current_cuda_sm() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    return _cuda_sm(torch.cuda.current_device())


def _fa4_available() -> bool:
    """True when FA4 (``flash_attn.cute``) is importable and running on datacenter Blackwell (SM 10.x, not SM 12.0)."""
    if _fa4_flash_attn_func is None:
        return False
    sm = _current_cuda_sm()
    return sm is not None and sm[0] == 10


def _fa3_available() -> bool:
    """True when FA3 (``flash_attn_interface``) is importable and running on Hopper (SM 9.0)."""
    if not (
        _fa3_interface is not None
        and hasattr(_fa3_interface, "_flash_attn_forward")
        and hasattr(_fa3_interface, "_flash_attn_backward")
    ):
        return False
    return _current_cuda_sm() == (9, 0)


def fa4_available() -> bool:
    """True when a fast far-causal FlashAttention backend (FA4 on Blackwell SM10.x or FA3 on Hopper SM9.0) is usable."""
    return _fa4_available() or _fa3_available()


# ---------------------------------------------------------------------------
# Online-LSE merge of (O_near, LSE_near) [0..S) and (O_far, LSE_far) [W..S)
# ---------------------------------------------------------------------------

_MERGE_RUNTIME_ARGS = (
    "seq_len",
    "far_offset",
    "num_heads",
    "head_dim",
    "stride_on_b",
    "stride_on_s",
    "stride_on_h",
    "stride_of_b",
    "stride_of_s",
    "stride_of_h",
    "stride_ln_b",
    "stride_ln_h",
    "stride_lf_b",
    "stride_lf_h",
)


@triton.jit(do_not_specialize=list(_MERGE_RUNTIME_ARGS))
def _merge_far_near_fwd_kernel(
    o_near_ptr,
    lse_near_ptr,
    o_far_ptr,
    lse_far_ptr,
    out_ptr,
    seq_len,
    far_offset,
    num_heads,
    head_dim,
    stride_on_b,
    stride_on_s,
    stride_on_h,
    stride_of_b,
    stride_of_s,
    stride_of_h,
    stride_ln_b,
    stride_ln_h,
    stride_lf_b,
    stride_lf_h,
    BLOCK_D: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    on_base = b * stride_on_b + q * stride_on_s + h * stride_on_h
    out_base = ((b * seq_len + q) * num_heads + h) * head_dim
    o_n = tl.load(o_near_ptr + on_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    if q < far_offset:
        tl.store(out_ptr + out_base + d_offs, o_n.to(out_ptr.dtype.element_ty), mask=d_mask)
    else:
        qf = q - far_offset
        lse_n = tl.load(lse_near_ptr + b * stride_ln_b + h * stride_ln_h + q)
        lse_f = tl.load(lse_far_ptr + b * stride_lf_b + h * stride_lf_h + qf)
        of_base = b * stride_of_b + qf * stride_of_s + h * stride_of_h
        o_f = tl.load(o_far_ptr + of_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w_f = tl.where(lse_f > -1e30, tl.sigmoid(lse_f - lse_n), 0.0)
        w_n = 1.0 - w_f
        merged = w_n * o_n + w_f * o_f
        tl.store(out_ptr + out_base + d_offs, merged.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=list(_MERGE_RUNTIME_ARGS) + ["stride_do_b", "stride_do_s", "stride_do_h"])
def _merge_far_near_bwd_kernel(
    o_near_ptr,
    lse_near_ptr,
    o_far_ptr,
    lse_far_ptr,
    do_ptr,
    don_ptr,
    dln_ptr,
    dof_ptr,
    dlf_ptr,
    seq_len,
    far_offset,
    num_heads,
    head_dim,
    stride_on_b,
    stride_on_s,
    stride_on_h,
    stride_of_b,
    stride_of_s,
    stride_of_h,
    stride_ln_b,
    stride_ln_h,
    stride_lf_b,
    stride_lf_h,
    stride_do_b,
    stride_do_s,
    stride_do_h,
    BLOCK_D: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    do_base = b * stride_do_b + q * stride_do_s + h * stride_do_h
    don_base = ((b * seq_len + q) * num_heads + h) * head_dim
    d_o = tl.load(do_ptr + do_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    if q < far_offset:
        tl.store(don_ptr + don_base + d_offs, d_o.to(don_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dln_ptr + (b * num_heads + h) * seq_len + q, tl.zeros((), dtype=tl.float32))
    else:
        qf = q - far_offset
        far_len = seq_len - far_offset
        lse_n = tl.load(lse_near_ptr + b * stride_ln_b + h * stride_ln_h + q)
        lse_f = tl.load(lse_far_ptr + b * stride_lf_b + h * stride_lf_h + qf)
        w_f = tl.where(lse_f > -1e30, tl.sigmoid(lse_f - lse_n), 0.0)
        w_n = 1.0 - w_f

        on_base = b * stride_on_b + q * stride_on_s + h * stride_on_h
        of_base = b * stride_of_b + qf * stride_of_s + h * stride_of_h
        o_n = tl.load(o_near_ptr + on_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        o_f = tl.load(o_far_ptr + of_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dof_base = ((b * far_len + qf) * num_heads + h) * head_dim
        tl.store(don_ptr + don_base + d_offs, (w_n * d_o).to(don_ptr.dtype.element_ty), mask=d_mask)
        tl.store(dof_ptr + dof_base + d_offs, (w_f * d_o).to(dof_ptr.dtype.element_ty), mask=d_mask)

        dot_diff = tl.sum(tl.where(d_mask, d_o * (o_f - o_n), 0.0), axis=0)
        dlse_f = w_f * w_n * dot_diff
        tl.store(dlf_ptr + (b * num_heads + h) * far_len + qf, dlse_f)
        tl.store(dln_ptr + (b * num_heads + h) * seq_len + q, -dlse_f)


class _MergeFarNearAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o_near: torch.Tensor,
        lse_near: torch.Tensor,
        o_far: torch.Tensor,
        lse_far: torch.Tensor,
        far_offset: int,
    ) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = o_near.shape
        out = torch.empty((batch, seq_len, num_heads, head_dim), dtype=o_near.dtype, device=o_near.device)
        block_d = max(16, triton.next_power_of_2(head_dim))
        _merge_far_near_fwd_kernel[(seq_len, batch * num_heads)](
            o_near,
            lse_near,
            o_far,
            lse_far,
            out,
            seq_len,
            far_offset,
            num_heads,
            head_dim,
            o_near.stride(0),
            o_near.stride(1),
            o_near.stride(2),
            o_far.stride(0),
            o_far.stride(1),
            o_far.stride(2),
            lse_near.stride(0),
            lse_near.stride(1),
            lse_far.stride(0),
            lse_far.stride(1),
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(o_near, lse_near, o_far, lse_far)
        ctx.far_offset = far_offset
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        o_near, lse_near, o_far, lse_far = ctx.saved_tensors
        far_offset = ctx.far_offset
        batch, seq_len, num_heads, head_dim = o_near.shape
        far_len = seq_len - far_offset
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        do_near = torch.empty((batch, seq_len, num_heads, head_dim), dtype=o_near.dtype, device=o_near.device)
        dlse_near = torch.empty((batch, num_heads, seq_len), dtype=torch.float32, device=o_near.device)
        do_far = torch.empty((batch, far_len, num_heads, head_dim), dtype=o_far.dtype, device=o_far.device)
        dlse_far = torch.empty((batch, num_heads, far_len), dtype=torch.float32, device=o_far.device)

        block_d = max(16, triton.next_power_of_2(head_dim))
        _merge_far_near_bwd_kernel[(seq_len, batch * num_heads)](
            o_near,
            lse_near,
            o_far,
            lse_far,
            grad_out,
            do_near,
            dlse_near,
            do_far,
            dlse_far,
            seq_len,
            far_offset,
            num_heads,
            head_dim,
            o_near.stride(0),
            o_near.stride(1),
            o_near.stride(2),
            o_far.stride(0),
            o_far.stride(1),
            o_far.stride(2),
            lse_near.stride(0),
            lse_near.stride(1),
            lse_far.stride(0),
            lse_far.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            BLOCK_D=block_d,
            num_warps=4,
        )
        return do_near, dlse_near, do_far, dlse_far, None


# ---------------------------------------------------------------------------
# Vectorized Blackwell Triton BSHD Near-1024 FlashAttention (reversed bias)
# bias_rev[b, q, h, c] = rel_bias(b, h, q, dist = extent - 1 - c)
# so c = k - q + (extent - 1) has POSITIVE +1 stride along k -> 128-bit loads!
# ---------------------------------------------------------------------------

_FWD_NEAR_RUNTIME = (
    "seq_len",
    "q_offset",
    "q_len",
    "num_heads",
    "num_kv_heads",
    "scaling",
    "stride_sb",
    "stride_ss",
    "stride_sh",
    "stride_fb",
    "stride_vlb",
)


@triton.jit(do_not_specialize=list(_FWD_NEAR_RUNTIME))
def _near_rel_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    sinks_ptr,
    bias_rev_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    seq_len,
    q_offset,
    q_len,
    num_heads,
    num_kv_heads,
    head_dim,
    extent,
    scaling,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_sb,
    stride_ss,
    stride_sh,
    stride_bb,
    stride_bs,
    stride_bh,
    stride_fb,
    stride_vlb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_FIRST: tl.constexpr,
    HAS_VALID: tl.constexpr,
    INPUT_PREC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    kv_h = h // (num_heads // num_kv_heads)

    q_local_start = pid_m * BLOCK_M
    q_local = q_local_start + tl.arange(0, BLOCK_M)
    q_mask = q_local < q_len
    q_start = q_offset + q_local_start
    q_offs = q_offset + q_local
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim

    q_offs64 = q_offs.to(tl.int64)
    q_local64 = q_local.to(tl.int64)
    q_base = b * stride_qb + h * stride_qh
    q_tile = tl.load(
        q_ptr + q_base + q_offs64[:, None] * stride_qs + d_offs[None, :],
        mask=q_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    sink_i = tl.load(
        sinks_ptr + b * stride_sb + q_offs64 * stride_ss + h * stride_sh,
        mask=q_mask,
        other=0.0,
    ).to(tl.float32)

    if HAS_FIRST:
        first_q = tl.load(first_ptr + b * stride_fb + q_offs64, mask=q_mask, other=seq_len).to(tl.int32)
        k_min_first = tl.min(first_q, axis=0)
    else:
        first_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
        k_min_first = 0

    k_min_arith = q_start - extent + 1
    k_min = tl.maximum(0, tl.maximum(k_min_arith, k_min_first))
    k_lo = (k_min // BLOCK_N) * BLOCK_N
    k_hi = tl.minimum(seq_len, q_start + BLOCK_M)

    m_i = sink_i * _LOG2E
    l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    k_base = b * stride_kb + kv_h * stride_kh
    v_base = b * stride_vb + kv_h * stride_vh
    q_bias_base = b * stride_bb + h * stride_bh + q_local64[:, None] * stride_bs
    scale_log2 = scaling * _LOG2E
    ext_m1 = extent - 1
    k_lanes = tl.arange(0, BLOCK_N)

    for k_start in range(k_lo, k_hi, BLOCK_N):
        k_offs = k_start + k_lanes
        k_mask = k_offs < seq_len
        k_offs64 = k_offs.to(tl.int64)

        k_tile = tl.load(
            k_ptr + k_base + k_offs64[:, None] * stride_ks + d_offs[None, :],
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        # Positive +1 stride along k_lanes: c = k - q + (extent - 1) in [0, extent - 1]
        c_idx = (k_start - q_offs[:, None] + ext_m1) + k_lanes[None, :]
        in_near = q_mask[:, None] & k_mask[None, :] & (c_idx >= 0) & (c_idx < extent)
        if HAS_FIRST:
            in_near = in_near & (k_offs[None, :] >= first_q[:, None])
        if HAS_VALID:
            valid_k = tl.load(valid_ptr + b * stride_vlb + k_offs64, mask=k_mask, other=0)
            in_near = in_near & (valid_k[None, :] > 0)

        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PREC)
        bias_ptrs = bias_rev_ptr + q_bias_base + c_idx.to(tl.int64)
        bias = tl.load(bias_ptrs, mask=in_near, other=0.0).to(tl.float32)

        s_log2 = tl.where(in_near, qk * scale_log2 + bias * _LOG2E, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(s_log2, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.where(in_near, tl.math.exp2(s_log2 - m_ij[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            v_ptr + v_base + k_offs64[:, None] * stride_vs + d_offs[None, :],
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(p.to(v_tile.dtype), v_tile, input_precision=INPUT_PREC)
        m_i = m_ij

    inv_l = 1.0 / l_i
    out_tile = acc * inv_l[:, None]
    lse_i = (m_i + tl.math.log2(l_i)) * _LN2

    out_offs = ((b * seq_len + q_offs64[:, None]) * num_heads + h) * head_dim + d_offs[None, :]
    tl.store(out_ptr + out_offs, out_tile.to(out_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])
    tl.store(lse_ptr + (b * num_heads + h) * seq_len + q_offs64, lse_i, mask=q_mask)


# ---------------------------------------------------------------------------
# Backward preprocess: delta[b, h, q] = dot(dO, O) - dLSE, d_sink = -p_sink * delta
# ---------------------------------------------------------------------------

_PREPROC_RUNTIME = (
    "seq_len",
    "num_heads",
    "head_dim",
    "stride_do_b",
    "stride_do_s",
    "stride_do_h",
    "stride_sb",
    "stride_ss",
    "stride_sh",
)


@triton.jit(do_not_specialize=list(_PREPROC_RUNTIME))
def _near_rel_bwd_preprocess_kernel(
    o_ptr,
    do_ptr,
    lse_ptr,
    dlse_ptr,
    sinks_ptr,
    delta_ptr,
    dsinks_ptr,
    seq_len,
    num_heads,
    head_dim,
    stride_do_b,
    stride_do_s,
    stride_do_h,
    stride_sb,
    stride_ss,
    stride_sh,
    HAS_DLSE: tl.constexpr,
    NEED_DSINK: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_q = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    q_mask = q_offs < seq_len
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    qd_mask = q_mask[:, None] & d_mask[None, :]

    o_offs = ((b * seq_len + q_offs[:, None]) * num_heads + h) * head_dim + d_offs[None, :]
    do_offs = b * stride_do_b + q_offs[:, None] * stride_do_s + h * stride_do_h + d_offs[None, :]
    o_vec = tl.load(o_ptr + o_offs, mask=qd_mask, other=0.0).to(tl.float32)
    do_vec = tl.load(do_ptr + do_offs, mask=qd_mask, other=0.0).to(tl.float32)
    delta = tl.sum(o_vec * do_vec, axis=1)

    bhs = (b * num_heads + h) * seq_len + q_offs
    if HAS_DLSE:
        delta = delta - tl.load(dlse_ptr + bhs, mask=q_mask, other=0.0)
    tl.store(delta_ptr + bhs, delta, mask=q_mask)

    if NEED_DSINK:
        lse = tl.load(lse_ptr + bhs, mask=q_mask, other=0.0)
        sink = tl.load(
            sinks_ptr + b * stride_sb + q_offs * stride_ss + h * stride_sh, mask=q_mask, other=0.0
        ).to(tl.float32)
        p_sink = tl.where(sink > -1e30, tl.exp(sink - lse), 0.0)
        d_sink = -p_sink * delta
        tl.store(
            dsinks_ptr + (b * seq_len + q_offs) * num_heads + h,
            d_sink.to(dsinks_ptr.dtype.element_ty),
            mask=q_mask,
        )


# ---------------------------------------------------------------------------
# Backward Pass 1 (atomic-free, 128-bit vectorized): dQ + d_bias_rev (BSH-ext)
# ---------------------------------------------------------------------------

_BWD_DQ_RUNTIME = (
    "seq_len",
    "q_offset",
    "q_len",
    "num_heads",
    "num_kv_heads",
    "scaling",
    "stride_fb",
    "stride_vlb",
)

_BWD_DKV_RUNTIME = (
    "seq_len",
    "k_offset",
    "k_len",
    "q_bias_offset",
    "q_bias_end",
    "num_heads",
    "num_kv_heads",
    "scaling",
    "stride_fb",
    "stride_vlb",
)


@triton.jit(do_not_specialize=list(_BWD_DQ_RUNTIME))
def _near_rel_attn_bwd_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    bias_rev_ptr,
    first_ptr,
    valid_ptr,
    dq_ptr,
    dbias_rev_ptr,
    seq_len,
    q_offset,
    q_len,
    num_heads,
    num_kv_heads,
    head_dim,
    extent,
    scaling,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_do_b,
    stride_do_s,
    stride_do_h,
    stride_bb,
    stride_bs,
    stride_bh,
    stride_fb,
    stride_vlb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DBIAS: tl.constexpr,
    HAS_FIRST: tl.constexpr,
    HAS_VALID: tl.constexpr,
    INPUT_PREC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // num_heads
    h = bh % num_heads
    kv_h = h // (num_heads // num_kv_heads)

    q_local_start = pid_m * BLOCK_M
    q_local = q_local_start + tl.arange(0, BLOCK_M)
    q_mask = q_local < q_len
    q_start = q_offset + q_local_start
    q_offs = q_offset + q_local
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    q_offs64 = q_offs.to(tl.int64)
    q_local64 = q_local.to(tl.int64)

    q_base = b * stride_qb + h * stride_qh
    do_base = b * stride_do_b + h * stride_do_h
    q_tile = tl.load(
        q_ptr + q_base + q_offs64[:, None] * stride_qs + d_offs[None, :],
        mask=q_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    do_tile = tl.load(
        do_ptr + do_base + q_offs64[:, None] * stride_do_s + d_offs[None, :],
        mask=q_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    bhs_base = (b * num_heads + h) * seq_len
    lse_log2 = tl.load(lse_ptr + bhs_base + q_offs64, mask=q_mask, other=0.0) * _LOG2E
    delta_q = tl.load(delta_ptr + bhs_base + q_offs64, mask=q_mask, other=0.0)

    if HAS_FIRST:
        first_q = tl.load(first_ptr + b * stride_fb + q_offs64, mask=q_mask, other=seq_len).to(tl.int32)
        k_min_first = tl.min(first_q, axis=0)
    else:
        first_q = tl.zeros((BLOCK_M,), dtype=tl.int32)
        k_min_first = 0

    k_min_arith = q_start - extent + 1
    k_min = tl.maximum(0, tl.maximum(k_min_arith, k_min_first))
    k_lo = (k_min // BLOCK_N) * BLOCK_N
    k_hi = tl.minimum(seq_len, q_start + BLOCK_M)

    dq_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    k_base = b * stride_kb + kv_h * stride_kh
    v_base = b * stride_vb + kv_h * stride_vh
    q_bias_base = b * stride_bb + h * stride_bh + q_local64[:, None] * stride_bs
    dbias_q_base = ((b * q_len + q_local64[:, None]) * num_heads + h) * extent
    scale_log2 = scaling * _LOG2E
    ext_m1 = extent - 1
    k_lanes = tl.arange(0, BLOCK_N)

    for k_start in range(k_lo, k_hi, BLOCK_N):
        k_offs = k_start + k_lanes
        k_mask = k_offs < seq_len
        k_offs64 = k_offs.to(tl.int64)

        k_tile = tl.load(
            k_ptr + k_base + k_offs64[:, None] * stride_ks + d_offs[None, :],
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            v_ptr + v_base + k_offs64[:, None] * stride_vs + d_offs[None, :],
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        c_idx = (k_start - q_offs[:, None] + ext_m1) + k_lanes[None, :]
        in_extent = q_mask[:, None] & k_mask[None, :] & (c_idx >= 0) & (c_idx < extent)
        in_near = in_extent
        if HAS_FIRST:
            in_near = in_near & (k_offs[None, :] >= first_q[:, None])
        if HAS_VALID:
            valid_k = tl.load(valid_ptr + b * stride_vlb + k_offs64, mask=k_mask, other=0)
            in_near = in_near & (valid_k[None, :] > 0)

        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PREC)
        c_idx64 = c_idx.to(tl.int64)
        bias = tl.load(bias_rev_ptr + q_bias_base + c_idx64, mask=in_near, other=0.0).to(tl.float32)
        s_log2 = qk * scale_log2 + bias * _LOG2E

        p = tl.math.exp2(tl.where(in_near, s_log2 - lse_log2[:, None], -float("inf")))
        dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PREC)
        ds = tl.where(in_near, p * (dp - delta_q[:, None]), 0.0)

        if NEED_DQ:
            dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile, input_precision=INPUT_PREC)

        if NEED_DBIAS:
            tl.store(dbias_rev_ptr + dbias_q_base + c_idx64, ds.to(dbias_rev_ptr.dtype.element_ty), mask=in_extent)

    if NEED_DQ:
        dq_out = dq_acc * scaling
        dq_offs = ((b * seq_len + q_offs64[:, None]) * num_heads + h) * head_dim + d_offs[None, :]
        tl.store(dq_ptr + dq_offs, dq_out.to(dq_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])


# ---------------------------------------------------------------------------
# Backward Pass 2 (atomic-free, GQA-fused, 128-bit vectorized): dK + dV
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=list(_BWD_DKV_RUNTIME))
def _near_rel_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    bias_rev_ptr,
    first_ptr,
    valid_ptr,
    dk_ptr,
    dv_ptr,
    seq_len,
    k_offset,
    k_len,
    q_bias_offset,
    q_bias_end,
    num_heads,
    num_kv_heads,
    head_dim,
    extent,
    scaling,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_do_b,
    stride_do_s,
    stride_do_h,
    stride_bb,
    stride_bs,
    stride_bh,
    stride_fb,
    stride_vlb,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DK: tl.constexpr,
    NEED_DV: tl.constexpr,
    HAS_FIRST: tl.constexpr,
    HAS_VALID: tl.constexpr,
    INPUT_PREC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    bkv = tl.program_id(1).to(tl.int64)
    b = bkv // num_kv_heads
    kv_h = bkv % num_kv_heads
    gqa_groups = num_heads // num_kv_heads

    k_local_start = pid_n * BLOCK_N
    k_lanes = tl.arange(0, BLOCK_N)
    k_local = k_local_start + k_lanes
    k_mask = k_local < k_len
    k_start = k_offset + k_local_start
    k_offs = k_offset + k_local
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    k_offs64 = k_offs.to(tl.int64)

    k_base = b * stride_kb + kv_h * stride_kh
    v_base = b * stride_vb + kv_h * stride_vh
    k_tile = tl.load(
        k_ptr + k_base + k_offs64[:, None] * stride_ks + d_offs[None, :],
        mask=k_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    v_tile = tl.load(
        v_ptr + v_base + k_offs64[:, None] * stride_vs + d_offs[None, :],
        mask=k_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    if HAS_VALID:
        valid_k = tl.load(valid_ptr + b * stride_vlb + k_offs64, mask=k_mask, other=0)
        k_valid_mask = k_mask & (valid_k > 0)
    else:
        k_valid_mask = k_mask

    dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    q_lo = k_start
    q_hi = tl.minimum(q_bias_end, k_start + BLOCK_N + extent - 1)
    scale_log2 = scaling * _LOG2E
    ext_m1 = extent - 1

    for g in range(0, gqa_groups):
        h = kv_h * gqa_groups + g
        q_base = b * stride_qb + h * stride_qh
        do_base = b * stride_do_b + h * stride_do_h
        bias_base = b * stride_bb + h * stride_bh
        bhs_base = (b * num_heads + h) * seq_len

        for q_start in range(q_lo, q_hi, BLOCK_M):
            q_offs = q_start + tl.arange(0, BLOCK_M)
            q_mask = q_offs < q_bias_end
            q_offs64 = q_offs.to(tl.int64)
            q_bias_offs64 = (q_offs - q_bias_offset).to(tl.int64)

            c_idx = (k_start - q_offs[:, None] + ext_m1) + k_lanes[None, :]
            in_near = q_mask[:, None] & k_valid_mask[None, :] & (c_idx >= 0) & (c_idx < extent)
            if HAS_FIRST:
                first_q = tl.load(first_ptr + b * stride_fb + q_offs64, mask=q_mask, other=seq_len).to(tl.int32)
                in_near = in_near & (k_offs[None, :] >= first_q[:, None])

            q_tile = tl.load(
                q_ptr + q_base + q_offs64[:, None] * stride_qs + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            do_tile = tl.load(
                do_ptr + do_base + q_offs64[:, None] * stride_do_s + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            lse_log2 = tl.load(lse_ptr + bhs_base + q_offs64, mask=q_mask, other=0.0) * _LOG2E
            delta_q = tl.load(delta_ptr + bhs_base + q_offs64, mask=q_mask, other=0.0)

            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision=INPUT_PREC)
            bias_ptrs = bias_rev_ptr + bias_base + q_bias_offs64[:, None] * stride_bs + c_idx.to(tl.int64)
            bias = tl.load(bias_ptrs, mask=in_near, other=0.0).to(tl.float32)
            s_log2 = qk * scale_log2 + bias * _LOG2E

            p = tl.math.exp2(tl.where(in_near, s_log2 - lse_log2[:, None], -float("inf")))
            if NEED_DV:
                dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile, input_precision=INPUT_PREC)
            if NEED_DK:
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision=INPUT_PREC)
                ds = tl.where(in_near, p * (dp - delta_q[:, None]), 0.0)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile, input_precision=INPUT_PREC)

    kv_offs = ((b * seq_len + k_offs64[:, None]) * num_kv_heads + kv_h) * head_dim + d_offs[None, :]
    if NEED_DK:
        dk_out = dk_acc * scaling
        tl.store(dk_ptr + kv_offs, dk_out.to(dk_ptr.dtype.element_ty), mask=k_mask[:, None] & d_mask[None, :])
    if NEED_DV:
        tl.store(dv_ptr + kv_offs, dv_acc.to(dv_ptr.dtype.element_ty), mask=k_mask[:, None] & d_mask[None, :])


# ---------------------------------------------------------------------------
# Autograd Function + High-level dispatchers
# ---------------------------------------------------------------------------


def _select_fwd_tiles(head_dim: int, dtype: torch.dtype) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim <= 64 else (32, 32, 4, 1)
    if head_dim <= 64:
        return 64, 64, 4, 3
    return 128, 128, 8, 2


def _select_bwd_dq_tiles(head_dim: int, dtype: torch.dtype) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim <= 64 else (32, 32, 4, 1)
    if head_dim <= 64:
        return 64, 64, 4, 2
    return 64, 64, 8, 3


def _select_bwd_dkv_tiles(head_dim: int, dtype: torch.dtype, total_tokens: int = 8192) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim <= 64 else (32, 32, 4, 1)
    if head_dim <= 64:
        return 64, 64, 4, 2
    # Double CTA count for small B*S (e.g. 1k*1..4k*1 with 8 KV heads: 64 -> 128 CTAs on H200/B300).
    if total_tokens <= 4096:
        return 64, 64, 4, 2
    return 64, 128, 8, 2


def _ensure_unit_last_stride(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _chunk_schedule(batch: int, seq_len: int) -> tuple[int, int]:
    """Return ``(b_chunk, s_chunk)`` capping materialized ``bias_rev`` to ``_BIAS_CHUNK_TOKENS`` rows across both
    batch and sequence dimensions."""
    if batch * seq_len <= _BIAS_CHUNK_TOKENS:
        return batch, seq_len
    if seq_len <= _BIAS_CHUNK_TOKENS:
        return max(1, _BIAS_CHUNK_TOKENS // max(1, seq_len)), seq_len
    return 1, _BIAS_CHUNK_TOKENS


def _launch_fwd_chunk(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    sinks_c: torch.Tensor,
    bias_rev_c: torch.Tensor,
    first_c: torch.Tensor | None,
    valid_c: torch.Tensor | None,
    out_c: torch.Tensor,
    lse_c: torch.Tensor,
    scaling: float,
    extent: int,
    dummy_int: torch.Tensor,
    *,
    q_offset: int = 0,
    q_len: int | None = None,
) -> None:
    batch_c, seq_len, num_heads, head_dim = q_c.shape
    num_kv_heads = k_c.shape[2]
    eff_q_len = seq_len if q_len is None else q_len
    block_m, block_n, num_warps, num_stages = _select_fwd_tiles(head_dim, q_c.dtype)
    block_d = max(16, triton.next_power_of_2(head_dim))
    input_prec = "ieee" if q_c.dtype == torch.float32 else "tf32"

    grid = (triton.cdiv(eff_q_len, block_m), batch_c * num_heads)
    _near_rel_attn_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        sinks_c,
        bias_rev_c,
        first_c if first_c is not None else dummy_int,
        valid_c if valid_c is not None else dummy_int,
        out_c,
        lse_c,
        seq_len,
        q_offset,
        eff_q_len,
        num_heads,
        num_kv_heads,
        head_dim,
        extent,
        float(scaling),
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        sinks_c.stride(0),
        sinks_c.stride(1),
        sinks_c.stride(2),
        bias_rev_c.stride(0),
        bias_rev_c.stride(1),
        bias_rev_c.stride(2),
        first_c.stride(0) if first_c is not None else 0,
        valid_c.stride(0) if valid_c is not None else 0,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        HAS_FIRST=first_c is not None,
        HAS_VALID=valid_c is not None,
        INPUT_PREC=input_prec,
        num_warps=num_warps,
        num_stages=num_stages,
    )


class _NearRelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        v_bshd: torch.Tensor,
        sinks_bsh: torch.Tensor,
        rel_or_bias: torch.Tensor,
        proj: torch.Tensor | None,
        first_key: torch.Tensor | None,
        valid_key: torch.Tensor | None,
        scaling: float,
        extent: int,
        return_lse: bool,
    ):
        q_bshd = _ensure_unit_last_stride(q_bshd)
        k_bshd = _ensure_unit_last_stride(k_bshd)
        v_bshd = _ensure_unit_last_stride(v_bshd)
        rel_or_bias = _ensure_unit_last_stride(rel_or_bias)

        compact_rel = proj is not None
        if first_key is not None:
            first_key = first_key.contiguous()
        if valid_key is not None:
            valid_key = valid_key.contiguous()

        batch, seq_len, num_heads, head_dim = q_bshd.shape
        device = q_bshd.device
        out = torch.empty((batch, seq_len, num_heads, head_dim), dtype=q_bshd.dtype, device=device)
        lse = torch.empty((batch, num_heads, seq_len), dtype=torch.float32, device=device)
        dummy_int = torch.empty((1,), dtype=torch.int32, device=device)

        if compact_rel:
            proj_rev = proj.flip(-1).contiguous()
            b_chunk, s_chunk = _chunk_schedule(batch, seq_len)
            d_rel = proj_rev.shape[0]
            for b0 in range(0, batch, b_chunk):
                b1 = min(b0 + b_chunk, batch)
                bc = b1 - b0
                rel_b = rel_or_bias[b0:b1]
                q_b = q_bshd[b0:b1]
                k_b = k_bshd[b0:b1]
                v_b = v_bshd[b0:b1]
                sinks_b = sinks_bsh[b0:b1]
                first_b = first_key[b0:b1] if first_key is not None else None
                valid_b = valid_key[b0:b1] if valid_key is not None else None
                out_b = out[b0:b1]
                lse_b = lse[b0:b1]
                for q0 in range(0, seq_len, s_chunk):
                    q1 = min(q0 + s_chunk, seq_len)
                    ql = q1 - q0
                    rel_q = rel_b[:, q0:q1]
                    # [bc, ql, H, d_rel] @ [d_rel, extent] -> contiguous [bc, ql, H, extent]
                    bias_rev_c = torch.mm(rel_q.reshape(-1, d_rel).to(proj_rev.dtype), proj_rev).view(
                        bc, ql, num_heads, extent
                    )
                    _launch_fwd_chunk(
                        q_b,
                        k_b,
                        v_b,
                        sinks_b,
                        bias_rev_c,
                        first_b,
                        valid_b,
                        out_b,
                        lse_b,
                        scaling,
                        extent,
                        dummy_int,
                        q_offset=q0,
                        q_len=ql,
                    )
                    del bias_rev_c
            saved_bias = rel_or_bias
            saved_proj = proj_rev
        else:
            # rel_or_bias is [B, H, S, extent] -> [B, S, H, extent] flipped along extent for +1 k-stride
            bias_rev = rel_or_bias.transpose(1, 2).flip(-1).contiguous()
            _launch_fwd_chunk(
                q_bshd,
                k_bshd,
                v_bshd,
                sinks_bsh,
                bias_rev,
                first_key,
                valid_key,
                out,
                lse,
                scaling,
                extent,
                dummy_int,
            )
            saved_bias = bias_rev
            saved_proj = torch.empty((1,), dtype=q_bshd.dtype, device=device)

        ctx.save_for_backward(
            q_bshd,
            k_bshd,
            v_bshd,
            sinks_bsh,
            saved_bias,
            saved_proj,
            first_key if first_key is not None else dummy_int,
            valid_key if valid_key is not None else dummy_int,
            out,
            lse,
        )
        ctx.meta = (
            scaling,
            extent,
            compact_rel,
            first_key is not None,
            valid_key is not None,
            return_lse,
            proj.dtype if compact_rel else rel_or_bias.dtype,
            rel_or_bias.dtype,
        )
        ctx.set_materialize_grads(False)
        if return_lse:
            return out, lse
        ctx.mark_non_differentiable(lse)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None, grad_lse: torch.Tensor | None = None):
        (
            q_bshd,
            k_bshd,
            v_bshd,
            sinks_bsh,
            saved_bias,
            saved_proj,
            first_key,
            valid_key,
            out,
            lse,
        ) = ctx.saved_tensors
        (
            scaling,
            extent,
            compact_rel,
            has_first,
            has_valid,
            return_lse,
            proj_dtype,
            rel_dtype,
        ) = ctx.meta

        need_dq, need_dk, need_dv, need_dsink, need_drel_or_bias, need_dproj = ctx.needs_input_grad[:6]
        if not return_lse:
            grad_lse = None
        if grad_out is None and grad_lse is None:
            return (None,) * 11

        batch, seq_len, num_heads, head_dim = q_bshd.shape
        num_kv_heads = k_bshd.shape[2]
        device = q_bshd.device
        if grad_out is None:
            grad_out = torch.zeros_like(out)
        else:
            grad_out = _ensure_unit_last_stride(grad_out)
        if grad_lse is not None:
            grad_lse = grad_lse.contiguous()

        block_d = max(16, triton.next_power_of_2(head_dim))
        delta = torch.empty((batch, num_heads, seq_len), dtype=torch.float32, device=device)
        d_sinks = torch.empty((batch, seq_len, num_heads), dtype=sinks_bsh.dtype, device=device) if need_dsink else None
        dummy_fp = torch.empty((1,), dtype=q_bshd.dtype, device=device)
        dummy_int = torch.empty((1,), dtype=torch.int32, device=device)

        _near_rel_bwd_preprocess_kernel[(triton.cdiv(seq_len, _PREPROC_BLOCK_Q), batch * num_heads)](
            out,
            grad_out,
            lse,
            grad_lse if grad_lse is not None else delta,
            sinks_bsh,
            delta,
            d_sinks if d_sinks is not None else dummy_fp,
            seq_len,
            num_heads,
            head_dim,
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            sinks_bsh.stride(0),
            sinks_bsh.stride(1),
            sinks_bsh.stride(2),
            HAS_DLSE=grad_lse is not None,
            NEED_DSINK=need_dsink,
            BLOCK_Q=_PREPROC_BLOCK_Q,
            BLOCK_D=block_d,
            num_warps=4,
        )

        dq_bm, dq_bn, dq_warps, dq_stages = _select_bwd_dq_tiles(head_dim, q_bshd.dtype)
        input_prec = "ieee" if q_bshd.dtype == torch.float32 else "tf32"
        need_dbias = need_drel_or_bias or (compact_rel and need_dproj)

        dq = torch.empty((batch, seq_len, num_heads, head_dim), dtype=q_bshd.dtype, device=device) if need_dq else None
        dk = (
            torch.empty((batch, seq_len, num_kv_heads, head_dim), dtype=k_bshd.dtype, device=device)
            if need_dk
            else None
        )
        dv = (
            torch.empty((batch, seq_len, num_kv_heads, head_dim), dtype=v_bshd.dtype, device=device)
            if need_dv
            else None
        )

        if compact_rel:
            d_rel = saved_proj.shape[0]
            grad_rel = (
                torch.empty((batch, seq_len, num_heads, d_rel), dtype=rel_dtype, device=device)
                if need_drel_or_bias
                else None
            )
            grad_proj_rev = (
                torch.zeros((d_rel, extent), dtype=torch.float32, device=device) if need_dproj else None
            )
            b_chunk, s_chunk = _chunk_schedule(batch, seq_len)
            proj_rev_t = saved_proj.t()
            for b0 in range(0, batch, b_chunk):
                b1 = min(b0 + b_chunk, batch)
                bc = b1 - b0
                rel_b = saved_bias[b0:b1]
                q_b = q_bshd[b0:b1]
                k_b = k_bshd[b0:b1]
                v_b = v_bshd[b0:b1]
                go_b = grad_out[b0:b1]
                lse_b = lse[b0:b1]
                delta_b = delta[b0:b1]
                dq_b = dq[b0:b1] if dq is not None else dummy_fp
                dk_b = dk[b0:b1] if dk is not None else dummy_fp
                dv_b = dv[b0:b1] if dv is not None else dummy_fp
                first_c = first_key[b0:b1] if has_first else dummy_int
                valid_c = valid_key[b0:b1] if has_valid else dummy_int

                for q0 in range(0, seq_len, s_chunk):
                    q1 = min(q0 + s_chunk, seq_len)
                    ql = q1 - q0
                    # For dK/dV on keys [q0, q1), queries up to min(seq_len, q1 + extent - 1) can attend to them.
                    q_b1 = min(seq_len, q1 + extent - 1) if (need_dk or need_dv) else q1
                    q_blen = q_b1 - q0
                    rel_q = rel_b[:, q0:q_b1]
                    bias_rev_c = torch.mm(rel_q.reshape(-1, d_rel).to(saved_proj.dtype), saved_proj).view(
                        bc, q_blen, num_heads, extent
                    )

                    if need_dbias:
                        if has_first:
                            dbias_rev_c = torch.zeros(
                                (bc, ql, num_heads, extent), dtype=saved_proj.dtype, device=device
                            )
                        else:
                            dbias_rev_c = torch.empty(
                                (bc, ql, num_heads, extent), dtype=saved_proj.dtype, device=device
                            )
                            if q0 < extent - 1:
                                prefix = min(ql, extent - 1 - q0)
                                if prefix > 0:
                                    dbias_rev_c[:, :prefix].zero_()
                    else:
                        dbias_rev_c = dummy_fp

                    if need_dq or need_dbias:
                        _near_rel_attn_bwd_dq_kernel[(triton.cdiv(ql, dq_bm), bc * num_heads)](
                            q_b,
                            k_b,
                            v_b,
                            go_b,
                            lse_b,
                            delta_b,
                            bias_rev_c,
                            first_c,
                            valid_c,
                            dq_b,
                            dbias_rev_c,
                            seq_len,
                            q0,
                            ql,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            extent,
                            float(scaling),
                            q_bshd.stride(0),
                            q_bshd.stride(1),
                            q_bshd.stride(2),
                            k_bshd.stride(0),
                            k_bshd.stride(1),
                            k_bshd.stride(2),
                            v_bshd.stride(0),
                            v_bshd.stride(1),
                            v_bshd.stride(2),
                            grad_out.stride(0),
                            grad_out.stride(1),
                            grad_out.stride(2),
                            bias_rev_c.stride(0),
                            bias_rev_c.stride(1),
                            bias_rev_c.stride(2),
                            first_c.stride(0) if has_first else 0,
                            valid_c.stride(0) if has_valid else 0,
                            BLOCK_M=dq_bm,
                            BLOCK_N=dq_bn,
                            BLOCK_D=block_d,
                            NEED_DQ=need_dq,
                            NEED_DBIAS=need_dbias,
                            HAS_FIRST=has_first,
                            HAS_VALID=has_valid,
                            INPUT_PREC=input_prec,
                            num_warps=dq_warps,
                            num_stages=dq_stages,
                        )

                    if need_dk or need_dv:
                        dkv_bm, dkv_bn, dkv_warps, dkv_stages = _select_bwd_dkv_tiles(
                            head_dim, q_bshd.dtype, total_tokens=bc * ql
                        )
                        _near_rel_attn_bwd_dkv_kernel[(triton.cdiv(ql, dkv_bn), bc * num_kv_heads)](
                            q_b,
                            k_b,
                            v_b,
                            go_b,
                            lse_b,
                            delta_b,
                            bias_rev_c,
                            first_c,
                            valid_c,
                            dk_b,
                            dv_b,
                            seq_len,
                            q0,
                            ql,
                            q0,
                            q_b1,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            extent,
                            float(scaling),
                            q_bshd.stride(0),
                            q_bshd.stride(1),
                            q_bshd.stride(2),
                            k_bshd.stride(0),
                            k_bshd.stride(1),
                            k_bshd.stride(2),
                            v_bshd.stride(0),
                            v_bshd.stride(1),
                            v_bshd.stride(2),
                            grad_out.stride(0),
                            grad_out.stride(1),
                            grad_out.stride(2),
                            bias_rev_c.stride(0),
                            bias_rev_c.stride(1),
                            bias_rev_c.stride(2),
                            first_c.stride(0) if has_first else 0,
                            valid_c.stride(0) if has_valid else 0,
                            BLOCK_M=dkv_bm,
                            BLOCK_N=dkv_bn,
                            BLOCK_D=block_d,
                            NEED_DK=need_dk,
                            NEED_DV=need_dv,
                            HAS_FIRST=has_first,
                            HAS_VALID=has_valid,
                            INPUT_PREC=input_prec,
                            num_warps=dkv_warps,
                            num_stages=dkv_stages,
                        )
                    del bias_rev_c

                    if need_dbias:
                        dbias_flat = dbias_rev_c.view(-1, extent)
                        if need_drel_or_bias:
                            out_slice = grad_rel[b0:b1, q0:q1]
                            if out_slice.is_contiguous() and grad_rel.dtype == saved_proj.dtype:
                                torch.mm(dbias_flat, proj_rev_t, out=out_slice.view(-1, d_rel))
                            else:
                                out_slice.copy_(
                                    torch.mm(dbias_flat, proj_rev_t).view(bc, ql, num_heads, d_rel)
                                )
                        if need_dproj:
                            rel_flat = rel_b[:, q0:q1].reshape(-1, d_rel).to(dbias_flat.dtype)
                            grad_proj_rev.add_(torch.mm(rel_flat.t(), dbias_flat).float())
                        del dbias_rev_c

            grad_rel_or_bias = grad_rel
            grad_proj = grad_proj_rev.flip(-1).to(proj_dtype) if need_dproj else None
        else:
            bias_rev = saved_bias
            if need_dbias:
                if has_first:
                    dbias_rev = torch.zeros((batch, seq_len, num_heads, extent), dtype=rel_dtype, device=device)
                else:
                    dbias_rev = torch.empty((batch, seq_len, num_heads, extent), dtype=rel_dtype, device=device)
                    prefix = min(seq_len, extent - 1)
                    if prefix > 0:
                        dbias_rev[:, :prefix].zero_()
            else:
                dbias_rev = dummy_fp

            if need_dq or need_dbias:
                _near_rel_attn_bwd_dq_kernel[(triton.cdiv(seq_len, dq_bm), batch * num_heads)](
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    grad_out,
                    lse,
                    delta,
                    bias_rev,
                    first_key,
                    valid_key,
                    dq if dq is not None else dummy_fp,
                    dbias_rev,
                    seq_len,
                    0,
                    seq_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    extent,
                    float(scaling),
                    q_bshd.stride(0),
                    q_bshd.stride(1),
                    q_bshd.stride(2),
                    k_bshd.stride(0),
                    k_bshd.stride(1),
                    k_bshd.stride(2),
                    v_bshd.stride(0),
                    v_bshd.stride(1),
                    v_bshd.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    bias_rev.stride(0),
                    bias_rev.stride(1),
                    bias_rev.stride(2),
                    first_key.stride(0) if has_first else 0,
                    valid_key.stride(0) if has_valid else 0,
                    BLOCK_M=dq_bm,
                    BLOCK_N=dq_bn,
                    BLOCK_D=block_d,
                    NEED_DQ=need_dq,
                    NEED_DBIAS=need_dbias,
                    HAS_FIRST=has_first,
                    HAS_VALID=has_valid,
                    INPUT_PREC=input_prec,
                    num_warps=dq_warps,
                    num_stages=dq_stages,
                )

            if need_dk or need_dv:
                dkv_bm, dkv_bn, dkv_warps, dkv_stages = _select_bwd_dkv_tiles(
                    head_dim, q_bshd.dtype, total_tokens=batch * seq_len
                )
                _near_rel_attn_bwd_dkv_kernel[(triton.cdiv(seq_len, dkv_bn), batch * num_kv_heads)](
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    grad_out,
                    lse,
                    delta,
                    bias_rev,
                    first_key,
                    valid_key,
                    dk if dk is not None else dummy_fp,
                    dv if dv is not None else dummy_fp,
                    seq_len,
                    0,
                    seq_len,
                    0,
                    seq_len,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    extent,
                    float(scaling),
                    q_bshd.stride(0),
                    q_bshd.stride(1),
                    q_bshd.stride(2),
                    k_bshd.stride(0),
                    k_bshd.stride(1),
                    k_bshd.stride(2),
                    v_bshd.stride(0),
                    v_bshd.stride(1),
                    v_bshd.stride(2),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    bias_rev.stride(0),
                    bias_rev.stride(1),
                    bias_rev.stride(2),
                    first_key.stride(0) if has_first else 0,
                    valid_key.stride(0) if has_valid else 0,
                    BLOCK_M=dkv_bm,
                    BLOCK_N=dkv_bn,
                    BLOCK_D=block_d,
                    NEED_DK=need_dk,
                    NEED_DV=need_dv,
                    HAS_FIRST=has_first,
                    HAS_VALID=has_valid,
                    INPUT_PREC=input_prec,
                    num_warps=dkv_warps,
                    num_stages=dkv_stages,
                )

            grad_rel_or_bias = dbias_rev.flip(-1).transpose(1, 2) if need_drel_or_bias else None
            grad_proj = None

        return dq, dk, dv, d_sinks, grad_rel_or_bias, grad_proj, None, None, None, None, None


class _SplitFA3FarAndMerge(torch.autograd.Function):
    """Hopper SM90 exact split-FA3 far-causal attention + online-LSE merge.

    Uses the exact identity: for far keys ``j`` with full softmax weight ``P_total(j) = w_far * P_far(j)``,
    passing ``dout = w_far * grad_out[:, extent:]`` and ``out = out_merged[:, extent:]`` into FA3's backward
    computes ``D_i = dot(w_far * grad_out, out_merged) = dot(do_far, o_far) - dlse_far``, yielding algebraically
    exact ``dQ_far, dK_far, dV_far`` without requiring FA3 to accept ``grad_lse`` directly!"""

    @staticmethod
    def forward(
        ctx,
        o_near: torch.Tensor,
        lse_near: torch.Tensor,
        q_far: torch.Tensor,
        k_far: torch.Tensor,
        v_far: torch.Tensor,
        scaling: float,
        far_offset: int,
    ) -> torch.Tensor:
        fwd_out = _fa3_interface._flash_attn_forward(
            q_far,
            k_far,
            v_far,
            softmax_scale=float(scaling),
            causal=True,
        )
        o_far, lse_far = fwd_out[0], fwd_out[1]
        batch, seq_len, num_heads, head_dim = o_near.shape
        out = torch.empty((batch, seq_len, num_heads, head_dim), dtype=o_near.dtype, device=o_near.device)
        block_d = max(16, triton.next_power_of_2(head_dim))
        _merge_far_near_fwd_kernel[(seq_len, batch * num_heads)](
            o_near,
            lse_near,
            o_far,
            lse_far,
            out,
            seq_len,
            far_offset,
            num_heads,
            head_dim,
            o_near.stride(0),
            o_near.stride(1),
            o_near.stride(2),
            o_far.stride(0),
            o_far.stride(1),
            o_far.stride(2),
            lse_near.stride(0),
            lse_near.stride(1),
            lse_far.stride(0),
            lse_far.stride(1),
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(o_near, lse_near, o_far, lse_far, out, q_far, k_far, v_far)
        ctx.scaling = float(scaling)
        ctx.far_offset = far_offset
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        o_near, lse_near, o_far, lse_far, out_merged, q_far, k_far, v_far = ctx.saved_tensors
        far_offset = ctx.far_offset
        scaling = ctx.scaling
        batch, seq_len, num_heads, head_dim = o_near.shape
        far_len = seq_len - far_offset
        device = o_near.device
        grad_out = grad_out.contiguous()

        do_near = torch.empty_like(o_near)
        dlse_near = torch.empty((batch, num_heads, seq_len), dtype=torch.float32, device=device)
        do_far = torch.empty((batch, far_len, num_heads, head_dim), dtype=o_far.dtype, device=device)
        dlse_far_unused = torch.empty((batch, num_heads, far_len), dtype=torch.float32, device=device)

        block_d = max(16, triton.next_power_of_2(head_dim))
        _merge_far_near_bwd_kernel[(seq_len, batch * num_heads)](
            o_near,
            lse_near,
            o_far,
            lse_far,
            grad_out,
            do_near,
            dlse_near,
            do_far,
            dlse_far_unused,
            seq_len,
            far_offset,
            num_heads,
            head_dim,
            o_near.stride(0),
            o_near.stride(1),
            o_near.stride(2),
            o_far.stride(0),
            o_far.stride(1),
            o_far.stride(2),
            lse_near.stride(0),
            lse_near.stride(1),
            lse_far.stride(0),
            lse_far.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            BLOCK_D=block_d,
            num_warps=4,
        )

        dq_far = torch.empty_like(q_far)
        dk_far = torch.empty_like(k_far)
        dv_far = torch.empty_like(v_far)
        out_far_merged = out_merged[:, far_offset:, :, :].contiguous()
        _fa3_interface._flash_attn_backward(
            do_far,
            q_far,
            k_far,
            v_far,
            out_far_merged,
            lse_far,
            dq=dq_far,
            dk=dk_far,
            dv=dv_far,
            softmax_scale=float(scaling),
            is_causal=True,
        )
        return do_near, dlse_near, dq_far, dk_far, dv_far, None, None


@torch.compiler.disable
def near_relative_attention(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    sinks_bsh: torch.Tensor,
    rel_or_bias: torch.Tensor,
    *,
    proj: torch.Tensor | None = None,
    first_key: torch.Tensor | None = None,
    valid_key: torch.Tensor | None = None,
    scaling: float,
    extent: int,
    return_lse: bool = False,
):
    """BSHD near-window (``0 <= q - k < extent``) FlashAttention with fused per-query sinks and either chunked
    rank-``d_rel`` relative bias (``proj is not None``) or dense ``[B, H, S, extent]`` bias (``proj is None``)."""
    return _NearRelativeAttention.apply(
        q_bshd,
        k_bshd,
        v_bshd,
        sinks_bsh,
        rel_or_bias,
        proj,
        first_key,
        valid_key,
        scaling,
        extent,
        return_lse,
    )


@torch.compiler.disable
def split_fa4_full_relative_attention(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    sinks_bsh: torch.Tensor,
    rel_or_bias: torch.Tensor,
    *,
    proj: torch.Tensor | None = None,
    scaling: float,
    extent: int,
) -> torch.Tensor:
    """Full causal attention for unpadded single-document rows with ``seq_len > extent``:
    - Near window ``[q - extent + 1, q]`` + fused per-query sinks on Triton BSHD kernel.
    - Far causal ``[0, q - extent]`` (zero relative bias!) on FA4 SM100 CuTe DSL or FA3 SM90 Hopper.
    - Merged via exact online-LSE Triton forward + analytical backward."""
    seq_len = q_bshd.shape[1]
    if seq_len <= extent:
        return near_relative_attention(
            q_bshd,
            k_bshd,
            v_bshd,
            sinks_bsh,
            rel_or_bias,
            proj=proj,
            scaling=scaling,
            extent=extent,
            return_lse=False,
        )
    if not fa4_available():
        raise RuntimeError("split_fa4_full_relative_attention requires flash_attn.cute (FA4) or flash_attn_interface (FA3)")

    o_near, lse_near = near_relative_attention(
        q_bshd,
        k_bshd,
        v_bshd,
        sinks_bsh,
        rel_or_bias,
        proj=proj,
        scaling=scaling,
        extent=extent,
        return_lse=True,
    )
    q_far = q_bshd[:, extent:, :, :].contiguous()
    k_far = k_bshd[:, :-extent, :, :].contiguous()
    v_far = v_bshd[:, :-extent, :, :].contiguous()
    if _fa4_available():
        o_far, lse_far = _fa4_flash_attn_func(
            q_far,
            k_far,
            v_far,
            softmax_scale=scaling,
            causal=True,
            return_lse=True,
        )
        return _MergeFarNearAttn.apply(o_near, lse_near, o_far, lse_far, extent)
    return _SplitFA3FarAndMerge.apply(o_near, lse_near, q_far, k_far, v_far, scaling, extent)


def warm_inkling2_attention_kernels(
    device: torch.device,
    specs: set[tuple[torch.dtype, int, int, int, int, int, float, bool]],
) -> None:
    """Pre-compile Near-1024 Triton (forward + preprocess + bwd_dq + bwd_dkv), Merge, and FA4/FA3 kernels at load time.
    Each spec is ``(dtype, num_heads, num_kv_heads, head_dim, d_rel, extent, scaling, is_full)``."""
    if device.type != "cuda" or not specs:
        return
    for dtype, heads, kv_heads, head_dim, d_rel, extent, scaling, is_full in sorted(specs, key=str):
        if dtype not in _SUPPORTED_DTYPES:
            continue
        seq = 128
        for sinks_grad in (True, False):
            q = torch.zeros((1, seq, heads, head_dim), dtype=dtype, device=device, requires_grad=True)
            k = torch.zeros((1, seq, kv_heads, head_dim), dtype=dtype, device=device, requires_grad=True)
            v = torch.zeros((1, seq, kv_heads, head_dim), dtype=dtype, device=device, requires_grad=True)
            sinks = torch.zeros((1, seq, heads), dtype=dtype, device=device, requires_grad=sinks_grad)
            rel = torch.zeros((1, seq, heads, d_rel), dtype=dtype, device=device, requires_grad=True)
            proj = torch.zeros((d_rel, extent), dtype=dtype, device=device, requires_grad=False)
            out = near_relative_attention(
                q, k, v, sinks, rel, proj=proj, scaling=scaling, extent=extent, return_lse=False
            )
            inputs = (q, k, v, sinks, rel) if sinks_grad else (q, k, v, rel)
            torch.autograd.grad(out, inputs, torch.ones_like(out))
            # Also pre-compile the large-batch dKV specialization (BLOCK_N=128) when head_dim > 64.
            if head_dim > 64 and dtype != torch.float32 and sinks_grad:
                block_d = max(16, triton.next_power_of_2(head_dim))
                dummy_int = torch.zeros((1,), dtype=torch.int32, device=device)
                dummy_lse = torch.zeros((1, heads, seq), dtype=torch.float32, device=device)
                dummy_bias = torch.zeros((1, seq, heads, extent), dtype=dtype, device=device)
                dk = torch.empty_like(k)
                dv = torch.empty_like(v)
                _near_rel_attn_bwd_dkv_kernel[(1, kv_heads)](
                    q,
                    k,
                    v,
                    out,
                    dummy_lse,
                    dummy_lse,
                    dummy_bias,
                    dummy_int,
                    dummy_int,
                    dk,
                    dv,
                    seq,
                    0,
                    seq,
                    0,
                    seq,
                    heads,
                    kv_heads,
                    head_dim,
                    extent,
                    float(scaling),
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    dummy_bias.stride(0),
                    dummy_bias.stride(1),
                    dummy_bias.stride(2),
                    0,
                    0,
                    BLOCK_M=64,
                    BLOCK_N=128,
                    BLOCK_D=block_d,
                    NEED_DK=True,
                    NEED_DV=True,
                    HAS_FIRST=False,
                    HAS_VALID=False,
                    INPUT_PREC="tf32",
                    num_warps=8,
                    num_stages=2,
                )

        if is_full and fa4_available() and dtype in (torch.bfloat16, torch.float16):
            seq_full = extent + 128
            for sinks_grad in (True, False):
                q = torch.zeros((1, seq_full, heads, head_dim), dtype=dtype, device=device, requires_grad=True)
                k = torch.zeros((1, seq_full, kv_heads, head_dim), dtype=dtype, device=device, requires_grad=True)
                v = torch.zeros((1, seq_full, kv_heads, head_dim), dtype=dtype, device=device, requires_grad=True)
                sinks = torch.zeros((1, seq_full, heads), dtype=dtype, device=device, requires_grad=sinks_grad)
                rel = torch.zeros((1, seq_full, heads, d_rel), dtype=dtype, device=device, requires_grad=True)
                proj = torch.zeros((d_rel, extent), dtype=dtype, device=device, requires_grad=False)
                out = split_fa4_full_relative_attention(
                    q, k, v, sinks, rel, proj=proj, scaling=scaling, extent=extent
                )
                inputs = (q, k, v, sinks, rel) if sinks_grad else (q, k, v, rel)
                torch.autograd.grad(out, inputs, torch.ones_like(out))
