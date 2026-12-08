"""Hopper SM90 + Blackwell SM100 block-scaled FP8 frozen-base linear path for Muse Glimmer LoRA.

Quantizes frozen base weights (``W_qkvg``, ``W_o``, ``W_gate_up``, ``W_down``) once into 128x128 UE8M0
block-scaled ``float8_e4m3fn`` and frees the BF16 weight storage (``~25.2 GiB`` saved on Muse-Glimmer-30B,
feeding directly into Adaptive SAC's VRAM budget).

Forward (``X @ W^T``) and backward dgrad (``dY @ W``) quantize activations/gradients per ``1x128`` tile
(using ``GRADIENT_AMAX_FLOOR = 0.0`` on backward gradients so mean-reduced gradients never underflow) and
dispatch to:
  1. ``deep_gemm`` dense FP8 GEMM (``fp8_gemm_nt`` / ``fp8_gemm_nn``) when installed (Blackwell SM100),
  2. A block-scaled Triton FP8 Tensor Core GEMM with identical ``1x128`` x ``128x128`` UE8M0 scaling on
     Hopper SM90 (where ``deep_gemm`` is absent) or whenever ``deep_gemm`` rejects a shape/layout.

LoRA ``A``/``B``, norms, FlashAttention, ``lm_head``, and configurable boundary layers
(``HALO_MUSE_FP8_SKIP_BOUNDARY``, default first 2 + last 2 layers = 48/52 FP8) remain in BF16/FP32.
Gated behind ``HALO_MUSE_FP8_BASE`` (default ``0``).
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.env import env_flag, env_non_negative_int
from halo.runtime.ranks import is_global_main_process

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

FP8_BLOCK_SIZE = 128
E4M3_MAX = 448.0
REFERENCE_AMAX_FLOOR = 1e-4
GRADIENT_AMAX_FLOOR = 0.0

_DENSE_ROWS_PER_PROGRAM = 16
_DENSE_ROWS_WARPS = 1
_WEIGHT_BLOCK_WARPS = 4


def fp8_base_enabled() -> bool:
    """Opt-in flag for Muse Glimmer frozen-base FP8 linear projections (default off until parity verified)."""
    return env_flag("HALO_MUSE_FP8_BASE", False)


def fp8_skip_boundary() -> int:
    """Number of leading and trailing decoder layers kept in BF16 (default 2 -> layers [2 .. L-3] in FP8)."""
    return env_non_negative_int("HALO_MUSE_FP8_SKIP_BOUNDARY", 2)


def should_quantize_layer(layer_idx: int, num_layers: int, skip_boundary: int | None = None) -> bool:
    """Return True if decoder layer ``layer_idx`` of ``num_layers`` is eligible for frozen-base FP8."""
    sb = fp8_skip_boundary() if skip_boundary is None else max(0, int(skip_boundary))
    return sb <= layer_idx < (num_layers - sb)


@dataclass
class FrozenFP8Weight:
    """Block-scaled (128x128 UE8M0) FP8 representation of a frozen ``[N, K]`` linear base weight."""

    data: torch.Tensor  # [N, K] float8_e4m3fn, contiguous
    scales: torch.Tensor  # [ceil(N/128), ceil(K/128)] float32, contiguous
    orig_dtype: torch.dtype

    @property
    def shape(self) -> tuple[int, int]:
        return (self.data.shape[0], self.data.shape[1])

    @property
    def device(self) -> torch.device:
        return self.data.device


@functools.lru_cache(maxsize=1)
def _resolve_deepgemm_dense():
    """Return ``(dg_module, api_kind)`` where ``api_kind`` is ``'v2'`` (``fp8_gemm_nt`` + ``fp8_gemm_nn``),
    ``'v1'`` (``gemm_fp8_fp8_bf16_nt``), or ``None`` if ``deep_gemm`` is not installed."""
    try:
        import deep_gemm  # noqa: PLC0415
    except Exception:
        return None, None
    if hasattr(deep_gemm, "fp8_gemm_nt") and hasattr(deep_gemm, "fp8_gemm_nn"):
        return deep_gemm, "v2"
    if hasattr(deep_gemm, "gemm_fp8_fp8_bf16_nt"):
        return deep_gemm, "v1"
    return None, None


def _is_sm90_or_newer(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 9
    except Exception:
        return False


if triton is not None:

    @triton.jit
    def _ue8m0_scale_dense(amax, FLOOR: tl.constexpr, FMAX: tl.constexpr):
        """Power-of-two UE8M0 scale ``ceil_pow2(max(amax, FLOOR) / FMAX)`` and its exact reciprocal."""
        bits = tl.math.div_rn(tl.maximum(amax, FLOOR), FMAX).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        return (exp << 23).to(tl.float32, bitcast=True), ((254 - exp) << 23).to(tl.float32, bitcast=True)

    @triton.jit(do_not_specialize=["rows"])
    def _cast_dense_rows_to_fp8_kernel(
        x_ptr,
        out_ptr,
        sf_ptr,
        rows,
        cols,
        x_stride,
        ROWS: tl.constexpr,
        TILE: tl.constexpr,
        FLOOR: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        c = tl.program_id(1) * TILE + tl.arange(0, TILE)
        rm = r < rows
        cm = c < cols
        mask = rm[:, None] & cm[None, :]
        r64 = r.to(tl.int64)
        x = tl.load(x_ptr + r64[:, None] * x_stride + c[None, :], mask=mask, other=0.0).to(tl.float32)
        scale, inv = _ue8m0_scale_dense(tl.max(tl.abs(x), axis=1), FLOOR, FMAX)
        q = (x * inv[:, None]).to(tl.float8e4nv)
        tl.store(out_ptr + r64[:, None] * cols + c[None, :], q, mask=mask)
        tl.store(sf_ptr + r64 * tl.num_programs(1) + tl.program_id(1), scale, mask=rm)

    @triton.jit
    def _cast_dense_weight_blocks_to_fp8_kernel(
        w_ptr,
        out_ptr,
        sf_ptr,
        n_rows,
        k_cols,
        s_n,
        s_k,
        TILE: tl.constexpr,
        FLOOR: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        rn = tl.program_id(0) * TILE + tl.arange(0, TILE)
        rk = tl.program_id(1) * TILE + tl.arange(0, TILE)
        mask = (rn < n_rows)[:, None] & (rk < k_cols)[None, :]
        w = tl.load(w_ptr + rn[:, None].to(tl.int64) * s_n + rk[None, :] * s_k, mask=mask, other=0.0).to(tl.float32)
        scale, inv = _ue8m0_scale_dense(tl.max(tl.max(tl.abs(w), axis=1), axis=0), FLOOR, FMAX)
        q = (w * inv).to(tl.float8e4nv)
        tl.store(out_ptr + rn[:, None].to(tl.int64) * k_cols + rk[None, :], q, mask=mask)
        tl.store(sf_ptr + tl.program_id(0).to(tl.int64) * tl.num_programs(1) + tl.program_id(1), scale)

    @triton.jit(do_not_specialize=["M"])
    def _triton_fp8_gemm_nt_kernel(
        a_ptr,
        a_sf_ptr,
        b_ptr,
        b_sf_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_asf_m,
        stride_asf_k,
        stride_bn,
        stride_bk,
        stride_bsf_n,
        stride_bsf_k,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Block-scaled FP8 GEMM ``C = A @ B^T`` where ``A`` is ``[M, K]`` (1x128 scaled) and ``B`` is ``[N, K]``
        (128x128 scaled). ``BLOCK_N`` and ``BLOCK_K`` divide 128 so each K-iteration uses one ``B`` scale."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        group_m = 8
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = tl.minimum(num_pid_m - first_pid_m, group_m)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_blk = (pid_n * BLOCK_N) // 128

        for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
            k_start = k_idx * BLOCK_K
            k_offs = k_start + offs_k
            k_mask = k_offs < K
            a_tile = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            # Load B[n, k] transposed to [k, n] for tl.dot(A[m, k], B^T[k, n]).
            b_tile = tl.load(
                b_ptr + offs_n[None, :] * stride_bn + k_offs[:, None] * stride_bk,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            k_blk = k_start // 128
            a_s = tl.load(a_sf_ptr + offs_m * stride_asf_m + k_blk * stride_asf_k, mask=m_mask, other=0.0)
            b_s = tl.load(b_sf_ptr + n_blk * stride_bsf_n + k_blk * stride_bsf_k)
            dot_part = tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            acc += dot_part * (a_s[:, None] * b_s)

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit(do_not_specialize=["M"])
    def _triton_fp8_gemm_nn_kernel(
        a_ptr,
        a_sf_ptr,
        b_ptr,
        b_sf_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_asf_m,
        stride_asf_k,
        stride_bk,
        stride_bn,
        stride_bsf_k,
        stride_bsf_n,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Block-scaled FP8 GEMM ``C = A @ B`` where ``A`` is ``[M, K]`` (1x128 scaled) and ``B`` is ``[K, N]``
        (128x128 scaled, same physical storage as ``W [N_fwd, K_fwd]`` for dgrad ``dY @ W``)."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        group_m = 8
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = tl.minimum(num_pid_m - first_pid_m, group_m)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_blk = (pid_n * BLOCK_N) // 128

        for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
            k_start = k_idx * BLOCK_K
            k_offs = k_start + offs_k
            k_mask = k_offs < K
            a_tile = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_offs[None, :] * stride_ak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptr + k_offs[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            k_blk = k_start // 128
            a_s = tl.load(a_sf_ptr + offs_m * stride_asf_m + k_blk * stride_asf_k, mask=m_mask, other=0.0)
            b_s = tl.load(b_sf_ptr + k_blk * stride_bsf_k + n_blk * stride_bsf_n)
            dot_part = tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            acc += dot_part * (a_s[:, None] * b_s)

        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU/fallback UE8M0 block-scaled FP8 reference
# ---------------------------------------------------------------------------


def _ue8m0_scale_torch(amax: torch.Tensor, amax_floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-identical UE8M0 power-of-two scale matching ``_ue8m0_scale_dense``."""
    val = torch.clamp(amax.float(), min=amax_floor) / E4M3_MAX
    bits = val.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    scale = (exp << 23).view(torch.float32)
    inv = ((254 - exp) << 23).view(torch.float32)
    return scale, inv


def quantize_weight_128x128_fp8(w: torch.Tensor) -> FrozenFP8Weight:
    """Quantize a frozen 2D weight ``[N, K]`` into 128x128 UE8M0 block-scaled ``float8_e4m3fn``."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(w.shape)}")
    n_rows, k_cols = w.shape
    orig_dtype = w.dtype

    if triton is not None and w.is_cuda:
        n_blks = triton.cdiv(n_rows, FP8_BLOCK_SIZE)
        k_blks = triton.cdiv(k_cols, FP8_BLOCK_SIZE)
        data = w.new_empty((n_rows, k_cols), dtype=torch.float8_e4m3fn)
        scales = w.new_empty((n_blks, k_blks), dtype=torch.float32)
        _cast_dense_weight_blocks_to_fp8_kernel[(n_blks, k_blks)](
            w,
            data,
            scales,
            n_rows,
            k_cols,
            w.stride(0),
            w.stride(1),
            TILE=FP8_BLOCK_SIZE,
            FLOOR=REFERENCE_AMAX_FLOOR,
            FMAX=E4M3_MAX,
            num_warps=_WEIGHT_BLOCK_WARPS,
        )
        return FrozenFP8Weight(data=data, scales=scales, orig_dtype=orig_dtype)

    # Pure-PyTorch exact reference (CPU / non-Triton hosts).
    n_blks = (n_rows + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE
    k_blks = (k_cols + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE
    n_pad = n_blks * FP8_BLOCK_SIZE
    k_pad = k_blks * FP8_BLOCK_SIZE
    wf = w.float()
    if n_pad != n_rows or k_pad != k_cols:
        wf = torch.nn.functional.pad(wf, (0, k_pad - k_cols, 0, n_pad - n_rows))
    blocks = wf.view(n_blks, FP8_BLOCK_SIZE, k_blks, FP8_BLOCK_SIZE).permute(0, 2, 1, 3)
    amax = blocks.abs().amax(dim=(-2, -1))
    scales, inv = _ue8m0_scale_torch(amax, REFERENCE_AMAX_FLOOR)
    q = (blocks * inv[:, :, None, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    data = q.permute(0, 2, 1, 3).reshape(n_pad, k_pad)[:n_rows, :k_cols].contiguous()
    return FrozenFP8Weight(data=data, scales=scales.contiguous(), orig_dtype=orig_dtype)


def quantize_act_1x128_fp8(
    x: torch.Tensor, *, amax_floor: float = REFERENCE_AMAX_FLOOR
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D activation/gradient ``[M, K]`` per ``1x128`` tile into UE8M0 ``float8_e4m3fn``."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D activation [M, K], got {tuple(x.shape)}")
    rows, cols = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()

    if triton is not None and x.is_cuda:
        k_blks = triton.cdiv(cols, FP8_BLOCK_SIZE)
        out = x.new_empty((rows, cols), dtype=torch.float8_e4m3fn)
        sf = x.new_empty((rows, k_blks), dtype=torch.float32)
        grid = (triton.cdiv(rows, _DENSE_ROWS_PER_PROGRAM), k_blks)
        _cast_dense_rows_to_fp8_kernel[grid](
            x,
            out,
            sf,
            rows,
            cols,
            x.stride(0),
            ROWS=_DENSE_ROWS_PER_PROGRAM,
            TILE=FP8_BLOCK_SIZE,
            FLOOR=amax_floor,
            FMAX=E4M3_MAX,
            num_warps=_DENSE_ROWS_WARPS,
        )
        return out, sf

    k_blks = (cols + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE
    k_pad = k_blks * FP8_BLOCK_SIZE
    xf = x.float()
    if k_pad != cols:
        xf = torch.nn.functional.pad(xf, (0, k_pad - cols))
    tiles = xf.view(rows, k_blks, FP8_BLOCK_SIZE)
    amax = tiles.abs().amax(dim=-1)
    scales, inv = _ue8m0_scale_torch(amax, amax_floor)
    q = (tiles * inv[:, :, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    data = q.reshape(rows, k_pad)[:, :cols].contiguous()
    return data, scales.contiguous()


def dequantize_weight_128x128_fp8(fw: FrozenFP8Weight, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Reconstruct approximate floating-point ``[N, K]`` weight from ``FrozenFP8Weight`` (reference/testing)."""
    n_rows, k_cols = fw.shape
    n_blks, k_blks = fw.scales.shape
    n_pad = n_blks * FP8_BLOCK_SIZE
    k_pad = k_blks * FP8_BLOCK_SIZE
    wf = fw.data.float()
    if n_pad != n_rows or k_pad != k_cols:
        wf = torch.nn.functional.pad(wf, (0, k_pad - k_cols, 0, n_pad - n_rows))
    blocks = wf.view(n_blks, FP8_BLOCK_SIZE, k_blks, FP8_BLOCK_SIZE)
    deq = (blocks * fw.scales[:, None, :, None]).reshape(n_pad, k_pad)[:n_rows, :k_cols]
    return deq.to(fw.orig_dtype if dtype is None else dtype)


def dequantize_act_1x128_fp8(
    data: torch.Tensor, scales: torch.Tensor, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reconstruct approximate floating-point ``[M, K]`` tensor from 1x128 FP8 ``(data, scales)``."""
    rows, cols = data.shape
    k_blks = scales.shape[1]
    k_pad = k_blks * FP8_BLOCK_SIZE
    xf = data.float()
    if k_pad != cols:
        xf = torch.nn.functional.pad(xf, (0, k_pad - cols))
    deq = (xf.view(rows, k_blks, FP8_BLOCK_SIZE) * scales[:, :, None]).reshape(rows, k_pad)[:, :cols]
    return deq.to(dtype)


# Track whether DeepGEMM dense call works for this process so we never re-try after a layout mismatch.
_deepgemm_dense_broken: bool = False


def _triton_fp8_mm_nt(
    a_fp8: torch.Tensor, a_sf: torch.Tensor, b_fp8: torch.Tensor, b_sf: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    M, K = a_fp8.shape
    N, _ = b_fp8.shape
    out = torch.empty((M, N), dtype=out_dtype, device=a_fp8.device)
    block_m, block_n, block_k = 128, 128, 128
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _triton_fp8_gemm_nt_kernel[grid](
        a_fp8,
        a_sf,
        b_fp8,
        b_sf,
        out,
        M,
        N,
        K,
        a_fp8.stride(0),
        a_fp8.stride(1),
        a_sf.stride(0),
        a_sf.stride(1),
        b_fp8.stride(0),
        b_fp8.stride(1),
        b_sf.stride(0),
        b_sf.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=8,
        num_stages=3,
    )
    return out


def _triton_fp8_mm_nn(
    a_fp8: torch.Tensor, a_sf: torch.Tensor, b_fp8: torch.Tensor, b_sf: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    M, K = a_fp8.shape
    _, N = b_fp8.shape
    out = torch.empty((M, N), dtype=out_dtype, device=a_fp8.device)
    block_m, block_n, block_k = 128, 128, 128
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _triton_fp8_gemm_nn_kernel[grid](
        a_fp8,
        a_sf,
        b_fp8,
        b_sf,
        out,
        M,
        N,
        K,
        a_fp8.stride(0),
        a_fp8.stride(1),
        a_sf.stride(0),
        a_sf.stride(1),
        b_fp8.stride(0),
        b_fp8.stride(1),
        b_sf.stride(0),
        b_sf.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=8,
        num_stages=3,
    )
    return out


def fp8_frozen_mm_nt(x_2d: torch.Tensor, fw: FrozenFP8Weight, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Compute ``x_2d @ W^T`` (``[M, K] @ [N, K]^T -> [M, N]``) in block-scaled FP8."""
    global _deepgemm_dense_broken
    dt = fw.orig_dtype if out_dtype is None else out_dtype
    x_fp8, x_sf = quantize_act_1x128_fp8(x_2d, amax_floor=REFERENCE_AMAX_FLOOR)

    if x_2d.is_cuda and _is_sm90_or_newer(x_2d.device):
        dg, api_kind = _resolve_deepgemm_dense()
        if dg is not None and not _deepgemm_dense_broken and dt == torch.bfloat16:
            M = x_fp8.shape[0]
            N = fw.data.shape[0]
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x_2d.device)
            try:
                if api_kind == "v2":
                    dg.fp8_gemm_nt((x_fp8, x_sf), (fw.data, fw.scales), out)
                else:
                    dg.gemm_fp8_fp8_bf16_nt((x_fp8, x_sf), (fw.data, fw.scales), out)
                return out
            except Exception as exc:
                _deepgemm_dense_broken = True
                logger.warning(
                    f"deep_gemm dense FP8 nt failed ({type(exc).__name__}: {exc}); falling back to Triton FP8 GEMM."
                )
        if triton is not None:
            return _triton_fp8_mm_nt(x_fp8, x_sf, fw.data, fw.scales, dt)

    # Pure-PyTorch CPU/pre-SM90 reference path.
    x_deq = dequantize_act_1x128_fp8(x_fp8, x_sf, dtype=torch.float32)
    w_deq = dequantize_weight_128x128_fp8(fw, dtype=torch.float32)
    return torch.mm(x_deq, w_deq.t()).to(dt)


def fp8_frozen_mm_nn(
    dy_2d: torch.Tensor, fw: FrozenFP8Weight, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Compute backward dgrad ``dy_2d @ W`` (``[M, N] @ [N, K] -> [M, K]``) in block-scaled FP8 with
    ``GRADIENT_AMAX_FLOOR = 0.0`` so small mean-reduced gradients never underflow."""
    global _deepgemm_dense_broken
    dt = fw.orig_dtype if out_dtype is None else out_dtype
    dy_fp8, dy_sf = quantize_act_1x128_fp8(dy_2d, amax_floor=GRADIENT_AMAX_FLOOR)

    if dy_2d.is_cuda and _is_sm90_or_newer(dy_2d.device):
        dg, api_kind = _resolve_deepgemm_dense()
        if dg is not None and not _deepgemm_dense_broken and api_kind == "v2" and dt == torch.bfloat16:
            M = dy_fp8.shape[0]
            K = fw.data.shape[1]
            out = torch.empty((M, K), dtype=torch.bfloat16, device=dy_2d.device)
            try:
                dg.fp8_gemm_nn((dy_fp8, dy_sf), (fw.data, fw.scales), out)
                return out
            except Exception as exc:
                _deepgemm_dense_broken = True
                logger.warning(
                    f"deep_gemm dense FP8 nn failed ({type(exc).__name__}: {exc}); falling back to Triton FP8 GEMM."
                )
        if triton is not None:
            return _triton_fp8_mm_nn(dy_fp8, dy_sf, fw.data, fw.scales, dt)

    # Pure-PyTorch CPU/pre-SM90 reference path.
    dy_deq = dequantize_act_1x128_fp8(dy_fp8, dy_sf, dtype=torch.float32)
    w_deq = dequantize_weight_128x128_fp8(fw, dtype=torch.float32)
    return torch.mm(dy_deq, w_deq).to(dt)


def _is_quantizable_frozen_weight(w: torch.Tensor) -> bool:
    return (
        isinstance(w, torch.Tensor)
        and not w.requires_grad
        and not hasattr(w, "_local_tensor")
        and w.ndim == 2
        and w.dtype in (torch.bfloat16, torch.float16)
        and w.shape[0] >= FP8_BLOCK_SIZE
        and w.shape[1] >= FP8_BLOCK_SIZE
        and w.shape[0] % FP8_BLOCK_SIZE == 0
        and w.shape[1] % FP8_BLOCK_SIZE == 0
    )


def _quantize_packed_base_weights(
    holder: nn.Module,
    fp8_attr: str,
    bf16_cache_attr: str | None,
    weights: tuple[nn.Parameter, ...],
) -> int:
    """Quantize a group of frozen base weights (packed contiguously along dim 0) to 128x128 FP8, re-point each
    parameter's ``.data`` to its FP8 slice to free BF16 storage immediately, and attach ``FrozenFP8Weight`` on
    ``holder.<fp8_attr>``. Returns freed bytes."""
    if not weights or not all(_is_quantizable_frozen_weight(w) for w in weights):
        return 0
    if len(weights) == 1:
        w_full = weights[0].data
        bf16_bytes = w_full.numel() * w_full.element_size()
    else:
        cached = getattr(holder, bf16_cache_attr, None) if bf16_cache_attr else None
        if cached is not None and isinstance(cached, tuple) and len(cached) == 2:
            w_full = cached[1]
            bf16_bytes = w_full.numel() * w_full.element_size()
        else:
            w_full = torch.cat([w.data for w in weights], dim=0).contiguous()
            bf16_bytes = sum(w.numel() * w.element_size() for w in weights)

    fw = quantize_weight_128x128_fp8(w_full)
    # Re-point each frozen base Parameter.data into the contiguous FP8 storage so BF16 storage is freed!
    offset = 0
    for w in weights:
        n = w.shape[0]
        w.data = fw.data[offset : offset + n]
        offset += n
    if bf16_cache_attr and hasattr(holder, bf16_cache_attr):
        delattr(holder, bf16_cache_attr)
    setattr(holder, fp8_attr, fw)

    fp8_bytes = fw.data.numel() * fw.data.element_size() + fw.scales.numel() * fw.scales.element_size()
    return max(0, bf16_bytes - fp8_bytes)


def _find_muse_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Locate ``MuseGlimmerTextModel.layers`` through PEFT / wrapper shells."""
    for mod in model.modules():
        if type(mod).__name__ == "MuseGlimmerTextModel" and hasattr(mod, "layers"):
            return list(mod.layers)
    return []


def quantize_muse_glimmer_frozen_weights(
    model: nn.Module, *, skip_boundary: int | None = None
) -> tuple[int, int]:
    """Quantize frozen base weights (``W_qkvg``, ``W_o``, ``W_gate_up``, ``W_down``) of interior Muse Glimmer
    decoder layers to 128x128 block-scaled FP8 and free their BF16 storage.

    Returns ``(quantized_projections, bytes_freed)``. No-op if ``HALO_MUSE_FP8_BASE`` is not enabled unless
    called directly after checking."""
    layers = _find_muse_decoder_layers(model)
    if not layers:
        return 0, 0
    sb = fp8_skip_boundary() if skip_boundary is None else max(0, int(skip_boundary))
    num_layers = len(layers)
    quantized = 0
    bytes_freed = 0

    for idx, layer in enumerate(layers):
        if not should_quantize_layer(idx, num_layers, sb):
            continue
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is not None:
            # Quantize packed QKVG if all 4 frozen weights are present and aligned.
            q_base = getattr(getattr(attn, "q_proj", None), "base_layer", None)
            k_base = getattr(getattr(attn, "k_proj", None), "base_layer", None)
            v_base = getattr(getattr(attn, "v_proj", None), "base_layer", None)
            g_mod = getattr(attn, "gate_proj", None)
            if (
                q_base is not None
                and k_base is not None
                and v_base is not None
                and g_mod is not None
                and type(g_mod) is nn.Linear
                and not g_mod.weight.requires_grad
            ):
                freed = _quantize_packed_base_weights(
                    attn,
                    "_halo_fp8_w_qkvg",
                    "_halo_w_qkvg",
                    (q_base.weight, k_base.weight, v_base.weight, g_mod.weight),
                )
                if freed > 0:
                    quantized += 1
                    bytes_freed += freed
            o_proj = getattr(attn, "o_proj", None)
            o_base = getattr(o_proj, "base_layer", None)
            if o_proj is not None and o_base is not None:
                freed = _quantize_packed_base_weights(o_proj, "_halo_fp8_w_base", None, (o_base.weight,))
                if freed > 0:
                    quantized += 1
                    bytes_freed += freed

        if mlp is not None:
            g_base = getattr(getattr(mlp, "gate_proj", None), "base_layer", None)
            u_base = getattr(getattr(mlp, "up_proj", None), "base_layer", None)
            if g_base is not None and u_base is not None:
                freed = _quantize_packed_base_weights(
                    mlp, "_halo_fp8_w_gate_up", "_halo_w_gate_up", (g_base.weight, u_base.weight)
                )
                if freed > 0:
                    quantized += 1
                    bytes_freed += freed
            d_proj = getattr(mlp, "down_proj", None)
            d_base = getattr(d_proj, "base_layer", None)
            if d_proj is not None and d_base is not None:
                freed = _quantize_packed_base_weights(d_proj, "_halo_fp8_w_base", None, (d_base.weight,))
                if freed > 0:
                    quantized += 1
                    bytes_freed += freed

    if quantized > 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if is_global_main_process():
            dg, api_kind = _resolve_deepgemm_dense()
            backend = f"deep_gemm ({api_kind})" if dg is not None else "triton-fp8"
            logger.info(
                f"Quantized {quantized} frozen Muse Glimmer base projections across layers [{sb}..{num_layers - sb - 1}] "
                f"to 128x128 FP8 ({bytes_freed / (1024**3):.2f} GiB VRAM freed; backend={backend})"
            )
    return quantized, bytes_freed
