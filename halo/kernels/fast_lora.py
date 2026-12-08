"""Fast cuBLAS/FP8 LoRA execution, Philox-replayed zero-mask dropout, fused SwiGLU+Dropout+down_proj, and
zero-VRAM horizontal frozen-base projection fusion for Muse Glimmer attention (Q/K/V/Gate) and SwiGLU MLP
(Gate/Up + Down) modules."""

from __future__ import annotations

import contextlib
import threading

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp8_frozen_linear import FrozenFP8Weight, fp8_frozen_mm_nn, fp8_frozen_mm_nt

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# 8 BF16 elements/thread at num_warps=8 -> 128-bit coalesced LDG.E.128 / STG.E.128.
_MASKED_ADD_BLOCK = 2048
_MASKED_ADD_WARPS = 8
# Keep chunked Philox x_drop / dx_lora scratch buffers 100% L2-resident (H200 50 MB / B200 126 MB L2)
# and bound peak transient VRAM even at 32k tokens.
_PHILOX_L2_SCRATCH_BYTES = 28 * 1024 * 1024
_DX_LORA_CHUNK_ELEMS = 256 * 1024 * 1024
_SWIGLU_BWD_CHUNK_ROWS = 4096

# ---------------------------------------------------------------------------
# Thread-local Philox seed context (CUDA-Graph-safe & bit-exact across recompute)
# ---------------------------------------------------------------------------

_philox_tls = threading.local()
_salt_lock = threading.Lock()
_next_salt_id = 1


def philox_lora_enabled() -> bool:
    """Use compact Philox (seed, salt) dropout replay instead of saving BF16 ``x_drop`` + bool masks."""
    return env_flag("HALO_PHILOX_LORA", True)


def get_philox_site_salt(mod: nn.Module | None, sub_index: int = 0) -> int:
    """Assign a deterministic, unique positive 31-bit integer salt per LoRA projection site."""
    global _next_salt_id
    if mod is None:
        return (sub_index + 1) * 0x1F123BB5 & 0x7FFFFFFF
    salt = getattr(mod, "_halo_philox_salt", None)
    if salt is None:
        with _salt_lock:
            salt = getattr(mod, "_halo_philox_salt", None)
            if salt is None:
                salt = _next_salt_id
                _next_salt_id += 1
                mod._halo_philox_salt = salt
    return ((salt * 0x9E3779B + (sub_index + 1) * 0x45D9F3B) & 0x7FFFFFFF) or 1


@contextlib.contextmanager
def philox_seed_context(seed_tensor: torch.Tensor):
    """Bind a 1-element int64 GPU/CPU seed tensor for all Philox-LoRA dropouts inside this scope.

    Used by Split-CG (pointing to a static GPU step counter incremented once per ``graph_fwd`` replay so
    ``graph_fwd`` and ``graph_bwd`` — including checkpoint recompute — observe identical masks per step and
    fresh IID masks every step) and by Level-1 Skip-down_proj SAC for zero-overhead exact recompute."""
    stack = getattr(_philox_tls, "stack", None)
    if stack is None:
        stack = _philox_tls.stack = []
    stack.append(seed_tensor)
    try:
        yield seed_tensor
    finally:
        stack.pop()


def active_philox_seed() -> torch.Tensor | None:
    stack = getattr(_philox_tls, "stack", None)
    return stack[-1] if stack else None


def resolve_philox_seed(device: torch.device) -> torch.Tensor:
    """Return the active context's 1-element int64 seed tensor, or draw a fresh one via PyTorch RNG."""
    bound = active_philox_seed()
    if bound is not None:
        return bound if bound.device == device else bound.to(device=device)
    return torch.empty((1,), dtype=torch.int64, device=device).random_()


def _mix_philox_seed_py(step_seed: int, site_salt: int) -> tuple[int, int]:
    """Pure-Python/int32 Wang-hash seed mixer matching Triton ``_mix_philox_seed`` bit-for-bit."""
    mask32 = 0xFFFFFFFF

    def _s32(v: int) -> int:
        v &= mask32
        return v - 0x100000000 if v >= 0x80000000 else v

    lo = _s32(step_seed & mask32)
    hi = _s32((step_seed >> 32) & mask32)
    salt = _s32(site_salt)
    s = _s32(lo ^ hi ^ salt)
    s = _s32((s ^ (s >> 16)) * 0x45D9F3B)
    s = _s32((s ^ (s >> 16)) * 0x45D9F3B)
    s = _s32(s ^ (s >> 16))
    o = _s32((_s32(lo + _s32(salt * 0x27D4EB2D))) ^ hi)
    o = _s32((o ^ (o >> 15)) * 0x2C1B3C6D)
    o = _s32(o ^ (o >> 12))
    return s, o


def philox_dropout_reference(
    x: torch.Tensor, p: float, seed: int | torch.Tensor, site_salt: int = 1, *, base_elem_offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic counter-based reference Philox dropout for CPU testing (exact IID Bernoulli ``1 - p``).
    Uses a fast stateless counter hash over ``(seed_i32, off_salt ^ (base_elem_offset + idx))`` so CPU tests verify
    determinism, chunk invariance, mask statistics, and step-to-step independence without requiring Triton/CUDA."""
    if p <= 0.0:
        return x, torch.ones_like(x, dtype=torch.bool)
    step_seed = int(seed.item()) if isinstance(seed, torch.Tensor) else int(seed)
    seed_i32, off_salt = _mix_philox_seed_py(step_seed, site_salt)
    n = x.numel()
    # Stateless 3-round SplitMix32 hash over element offsets (matching Triton's per-element counter property).
    idx = torch.arange(base_elem_offset, base_elem_offset + n, dtype=torch.int64, device=x.device)
    v = (idx ^ (off_salt & 0xFFFFFFFF)) + (seed_i32 & 0xFFFFFFFF)
    v = ((v ^ (v >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    v = ((v ^ (v >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    v = (v ^ (v >> 16)) & 0xFFFFFFFF
    u = v.to(torch.float32) * (1.0 / 4294967296.0)
    keep = (u >= float(p)).view(x.shape)
    inv_keep = 1.0 / (1.0 - float(p))
    out = torch.where(keep, x.float() * inv_keep, 0.0).to(x.dtype)
    return out, keep


# ---------------------------------------------------------------------------
# Triton kernels: Philox dropout, fused rank-r LoRA dx, fused SwiGLU+Dropout
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _mix_philox_seed(seed_ptr, site_salt):
        """Derive uncorrelated 32-bit ``(philox_seed, offset_salt)`` from a GPU ``int64`` step counter and site salt."""
        raw = tl.load(seed_ptr).to(tl.int64)
        lo = (raw & 0xFFFFFFFF).to(tl.int32)
        hi = ((raw >> 32) & 0xFFFFFFFF).to(tl.int32)
        s = lo ^ hi ^ site_salt
        s = (s ^ (s >> 16)) * 0x45D9F3B
        s = (s ^ (s >> 16)) * 0x45D9F3B
        s = s ^ (s >> 16)
        o = (lo + site_salt * 0x27D4EB2D) ^ hi
        o = (o ^ (o >> 15)) * 0x2C1B3C6D
        o = o ^ (o >> 12)
        return s, o

    @triton.jit(do_not_specialize=["n_elements", "p", "inv_keep", "base_elem_offset", "site_salt"])
    def _philox_dropout_fwd_kernel(
        x_ptr,
        out_ptr,
        seed_ptr,
        site_salt,
        p,
        inv_keep,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        seed_i32, off_salt = _mix_philox_seed(seed_ptr, site_salt)
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        keep = tl.rand(seed_i32, elem_i32 ^ off_salt) >= p
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = tl.where(keep, x * inv_keep, 0.0)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit(
        do_not_specialize=["n_elements", "p1", "inv1", "p2", "inv2", "base_elem_offset", "salt1", "salt2"]
    )
    def _philox_dropout_2_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        seed_ptr,
        salt1,
        p1,
        inv1,
        salt2,
        p2,
        inv2,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Load shared ``x`` ONCE and write 2 independently Philox-masked outputs (for GateUp)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)

        s1, o1 = _mix_philox_seed(seed_ptr, salt1)
        k1 = tl.rand(s1, elem_i32 ^ o1) >= p1
        tl.store(out1_ptr + offs, tl.where(k1, x * inv1, 0.0).to(out1_ptr.dtype.element_ty), mask=m)

        s2, o2 = _mix_philox_seed(seed_ptr, salt2)
        k2 = tl.rand(s2, elem_i32 ^ o2) >= p2
        tl.store(out2_ptr + offs, tl.where(k2, x * inv2, 0.0).to(out2_ptr.dtype.element_ty), mask=m)

    @triton.jit(
        do_not_specialize=[
            "n_elements",
            "p1",
            "inv1",
            "p2",
            "inv2",
            "p3",
            "inv3",
            "base_elem_offset",
            "salt1",
            "salt2",
            "salt3",
        ]
    )
    def _philox_dropout_3_fwd_kernel(
        x_ptr,
        out1_ptr,
        out2_ptr,
        out3_ptr,
        seed_ptr,
        salt1,
        p1,
        inv1,
        salt2,
        p2,
        inv2,
        salt3,
        p3,
        inv3,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Load shared ``x`` ONCE and write 3 independently Philox-masked outputs (for QKVG)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)

        s1, o1 = _mix_philox_seed(seed_ptr, salt1)
        k1 = tl.rand(s1, elem_i32 ^ o1) >= p1
        tl.store(out1_ptr + offs, tl.where(k1, x * inv1, 0.0).to(out1_ptr.dtype.element_ty), mask=m)

        s2, o2 = _mix_philox_seed(seed_ptr, salt2)
        k2 = tl.rand(s2, elem_i32 ^ o2) >= p2
        tl.store(out2_ptr + offs, tl.where(k2, x * inv2, 0.0).to(out2_ptr.dtype.element_ty), mask=m)

        s3, o3 = _mix_philox_seed(seed_ptr, salt3)
        k3 = tl.rand(s3, elem_i32 ^ o3) >= p3
        tl.store(out3_ptr + offs, tl.where(k3, x * inv3, 0.0).to(out3_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_elements", "p1", "scale1", "base_elem_offset", "salt1"])
    def _philox_masked_add1_inplace_kernel(
        dst_ptr,
        src1_ptr,
        seed_ptr,
        salt1,
        p1,
        scale1,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        seed1, off1 = _mix_philox_seed(seed_ptr, salt1)
        keep1 = tl.rand(seed1, elem_i32 ^ off1) >= p1
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        acc = acc + tl.where(keep1, s1 * scale1, 0.0)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(
        do_not_specialize=["n_elements", "p1", "scale1", "p2", "scale2", "base_elem_offset", "salt1", "salt2"]
    )
    def _philox_masked_add2_inplace_kernel(
        dst_ptr,
        src1_ptr,
        src2_ptr,
        seed_ptr,
        salt1,
        p1,
        scale1,
        salt2,
        p2,
        scale2,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused 2-projection Philox masked accumulate into ``dst`` in a single pass over ``dst``."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)

        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        seed1, off1 = _mix_philox_seed(seed_ptr, salt1)
        acc = acc + tl.where(tl.rand(seed1, elem_i32 ^ off1) >= p1, s1 * scale1, 0.0)

        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        seed2, off2 = _mix_philox_seed(seed_ptr, salt2)
        acc = acc + tl.where(tl.rand(seed2, elem_i32 ^ off2) >= p2, s2 * scale2, 0.0)

        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(
        do_not_specialize=[
            "n_elements",
            "p1",
            "scale1",
            "p2",
            "scale2",
            "p3",
            "scale3",
            "base_elem_offset",
            "salt1",
            "salt2",
            "salt3",
        ]
    )
    def _philox_masked_add3_inplace_kernel(
        dst_ptr,
        src1_ptr,
        src2_ptr,
        src3_ptr,
        seed_ptr,
        salt1,
        p1,
        scale1,
        salt2,
        p2,
        scale2,
        salt3,
        p3,
        scale3,
        base_elem_offset,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused 3-projection Philox masked accumulate into ``dst`` in a single pass over ``dst``."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        elem_i32 = (base_elem_offset + offs).to(tl.int32)
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)

        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        seed1, off1 = _mix_philox_seed(seed_ptr, salt1)
        acc = acc + tl.where(tl.rand(seed1, elem_i32 ^ off1) >= p1, s1 * scale1, 0.0)

        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        seed2, off2 = _mix_philox_seed(seed_ptr, salt2)
        acc = acc + tl.where(tl.rand(seed2, elem_i32 ^ off2) >= p2, s2 * scale2, 0.0)

        s3 = tl.load(src3_ptr + offs, mask=m, other=0.0).to(tl.float32)
        seed3, off3 = _mix_philox_seed(seed_ptr, salt3)
        acc = acc + tl.where(tl.rand(seed3, elem_i32 ^ off3) >= p3, s3 * scale3, 0.0)

        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_rows", "site_salt", "p", "inv_keep"])
    def _swiglu_philox_dropout_fwd_kernel(
        gate_up_ptr,
        y_ptr,
        y_drop_ptr,
        seed_ptr,
        site_salt,
        p,
        inv_keep,
        n_rows,
        width,
        stride_gu,
        HAS_DROPOUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Fused packed SwiGLU + Philox Dropout: reads ``gate_up [T, 2*I]`` once and writes ``y`` and ``y_drop``."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        if HAS_DROPOUT:
            seed_i32, off_salt = _mix_philox_seed(seed_ptr, site_salt)
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g_base = gate_up_ptr + row * stride_gu
            gate = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(g_base + width + cols, mask=mask, other=0.0).to(tl.float32)
            y = gate * tl.sigmoid(gate) * up
            out_off = row * width + cols
            tl.store(y_ptr + out_off, y.to(y_ptr.dtype.element_ty), mask=mask)
            if HAS_DROPOUT:
                keep = tl.rand(seed_i32, (out_off.to(tl.int32) ^ off_salt)) >= p
                yd = tl.where(keep, y * inv_keep, 0.0)
                tl.store(y_drop_ptr + out_off, yd.to(y_drop_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "row_offset", "site_salt", "p", "inv_keep", "alpha"])
    def _swiglu_philox_lora_bwd_kernel(
        gate_up_ptr,
        dy_base_ptr,
        dx_lora_ptr,
        d_gate_up_ptr,
        y_drop_out_ptr,
        seed_ptr,
        site_salt,
        p,
        inv_keep,
        alpha,
        n_rows,
        row_offset,
        width,
        stride_gu,
        stride_dy,
        stride_dxl,
        stride_dgu,
        HAS_DROPOUT: tl.constexpr,
        HAS_DX_LORA: tl.constexpr,
        WRITE_DGU: tl.constexpr,
        WRITE_Y_DROP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Fused SwiGLU backward + Philox LoRA ``dx`` add + optional ``y_drop`` recompute for ``dA`` in ONE pass."""
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        if HAS_DROPOUT:
            seed_i32, off_salt = _mix_philox_seed(seed_ptr, site_salt)
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g_base = gate_up_ptr + row * stride_gu
            gate = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(g_base + width + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(gate)
            act = gate * sig

            if HAS_DROPOUT:
                elem_idx = ((row_offset + row) * width + cols).to(tl.int32)
                keep = tl.rand(seed_i32, elem_idx ^ off_salt) >= p

            if WRITE_Y_DROP:
                y = act * up
                yd = tl.where(keep, y * inv_keep, 0.0) if HAS_DROPOUT else y
                tl.store(y_drop_out_ptr + row * width + cols, yd.to(y_drop_out_ptr.dtype.element_ty), mask=mask)

            if WRITE_DGU:
                dout = tl.load(dy_base_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_DX_LORA:
                    dxl = tl.load(dx_lora_ptr + row * stride_dxl + cols, mask=mask, other=0.0).to(tl.float32)
                    dout = dout + (tl.where(keep, dxl * alpha, 0.0) if HAS_DROPOUT else dxl * alpha)
                dgate = dout * up * (sig * (1.0 + gate * (1.0 - sig)))
                dup = dout * act
                dg_base = d_gate_up_ptr + row * stride_dgu
                tl.store(dg_base + cols, dgate.to(d_gate_up_ptr.dtype.element_ty), mask=mask)
                tl.store(dg_base + width + cols, dup.to(d_gate_up_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_elements", "scale1"])
    def _masked_add1_inplace_kernel(dst_ptr, src1_ptr, mask1_ptr, scale1, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        acc = acc + tl.where(k1 != 0, s1 * scale1, 0.0)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_elements", "scale1", "scale2"])
    def _masked_add2_inplace_kernel(
        dst_ptr, src1_ptr, mask1_ptr, scale1, src2_ptr, mask2_ptr, scale2, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(mask2_ptr + offs, mask=m, other=0)
        acc = acc + tl.where(k1 != 0, s1 * scale1, 0.0) + tl.where(k2 != 0, s2 * scale2, 0.0)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_elements", "scale1", "scale2", "scale3"])
    def _masked_add3_inplace_kernel(
        dst_ptr,
        src1_ptr,
        mask1_ptr,
        scale1,
        src2_ptr,
        mask2_ptr,
        scale2,
        src3_ptr,
        mask3_ptr,
        scale3,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(mask2_ptr + offs, mask=m, other=0)
        s3 = tl.load(src3_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k3 = tl.load(mask3_ptr + offs, mask=m, other=0)
        acc = (
            acc
            + tl.where(k1 != 0, s1 * scale1, 0.0)
            + tl.where(k2 != 0, s2 * scale2, 0.0)
            + tl.where(k3 != 0, s3 * scale3, 0.0)
        )
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# Host launch helpers
# ---------------------------------------------------------------------------


def _swiglu_tile(width: int) -> tuple[int, int, int]:
    if width >= 8192:
        return 1024, 4, 8
    if width <= 1024:
        return 1024, 4, 4
    return 512, 8, 4


def _philox_chunk_rows(m_rows: int, k_cols: int, n_projs: int, elem_size: int) -> int:
    """Choose a power-of-2 row chunk size keeping ``n_projs * chunk_rows * k_cols * elem_size`` L2-resident."""
    if m_rows <= 0:
        return 0
    row_bytes = max(1, n_projs * k_cols * elem_size)
    max_rows = max(1, _PHILOX_L2_SCRATCH_BYTES // row_bytes)
    if max_rows >= m_rows:
        return m_rows
    p2 = 1 << (max_rows.bit_length() - 1)
    return min(m_rows, max(256, p2))


def _philox_dropout_into(
    x_2d: torch.Tensor,
    out_2d: torch.Tensor,
    seed_t: torch.Tensor,
    site_salt: int,
    p: float,
    *,
    base_elem_offset: int = 0,
) -> torch.Tensor:
    n = x_2d.numel()
    if n == 0 or p <= 0.0:
        out_2d.copy_(x_2d)
        return out_2d
    inv_keep = 1.0 / (1.0 - p)
    if triton is not None and x_2d.is_cuda and x_2d.is_contiguous() and out_2d.is_contiguous():
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _philox_dropout_fwd_kernel[grid](
            x_2d,
            out_2d,
            seed_t,
            int(site_salt),
            float(p),
            float(inv_keep),
            int(base_elem_offset),
            n,
            BLOCK=_MASKED_ADD_BLOCK,
            num_warps=_MASKED_ADD_WARPS,
        )
        return out_2d
    y, _ = philox_dropout_reference(x_2d, p, seed_t, site_salt, base_elem_offset=base_elem_offset)
    out_2d.copy_(y)
    return out_2d


def _philox_dropout_multi_into(
    x_2d: torch.Tensor,
    outs: list[torch.Tensor],
    seed_t: torch.Tensor,
    salts: list[int],
    ps: list[float],
    *,
    base_elem_offset: int = 0,
) -> None:
    """Apply 1..3 independent Philox dropouts to shared ``x_2d`` in a single read pass over ``x_2d``."""
    n = x_2d.numel()
    n_p = len(outs)
    if n == 0 or n_p == 0:
        return
    if (
        triton is not None
        and x_2d.is_cuda
        and x_2d.is_contiguous()
        and all(o.is_contiguous() for o in outs)
        and all(p > 0.0 for p in ps)
    ):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        if n_p == 1:
            _philox_dropout_fwd_kernel[grid](
                x_2d,
                outs[0],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(1.0 / (1.0 - ps[0])),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
        if n_p == 2:
            _philox_dropout_2_fwd_kernel[grid](
                x_2d,
                outs[0],
                outs[1],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(1.0 / (1.0 - ps[0])),
                int(salts[1]),
                float(ps[1]),
                float(1.0 / (1.0 - ps[1])),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
        if n_p == 3:
            _philox_dropout_3_fwd_kernel[grid](
                x_2d,
                outs[0],
                outs[1],
                outs[2],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(1.0 / (1.0 - ps[0])),
                int(salts[1]),
                float(ps[1]),
                float(1.0 / (1.0 - ps[1])),
                int(salts[2]),
                float(ps[2]),
                float(1.0 / (1.0 - ps[2])),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
    for out_t, salt_t, p_t in zip(outs, salts, ps, strict=True):
        _philox_dropout_into(x_2d, out_t, seed_t, salt_t, p_t, base_elem_offset=base_elem_offset)


def _philox_lora_h_fwd_multi(
    x_2d: torch.Tensor,
    seed_t: torch.Tensor,
    projs: list[tuple[torch.Tensor, int, float]],
) -> list[torch.Tensor]:
    """Compute ``[philox_drop_j(x_2d) @ A_j^T for j in projs]`` using L2-resident chunking and batched cuBLAS
    ``bmm`` (zero full-size ``[M, K]`` HBM round-trips for ``x_drop``)."""
    m_rows, k_cols = x_2d.shape
    n_p = len(projs)
    if m_rows == 0:
        return [torch.empty((0, a_c.shape[0]), dtype=x_2d.dtype, device=x_2d.device) for a_c, _, _ in projs]

    # Batched multi-output path when 2..3 projections all have dropout > 0 and identical LoRA rank.
    if (
        n_p in (2, 3)
        and x_2d.is_contiguous()
        and all(p > 0.0 for _, _, p in projs)
        and len({a_c.shape[0] for a_c, _, _ in projs}) == 1
    ):
        rank = projs[0][0].shape[0]
        chunk_rows = _philox_chunk_rows(m_rows, k_cols, n_p, x_2d.element_size())
        buf = torch.empty((n_p, chunk_rows, k_cols), dtype=x_2d.dtype, device=x_2d.device)
        a_t_stack = torch.stack([a_c for a_c, _, _ in projs], dim=0).transpose(1, 2)  # [n_p, K, r]
        salts = [salt for _, salt, _ in projs]
        ps = [p for _, _, p in projs]
        if chunk_rows == m_rows:
            _philox_dropout_multi_into(x_2d, [buf[i] for i in range(n_p)], seed_t, salts, ps, base_elem_offset=0)
            h_stack = torch.bmm(buf, a_t_stack)
            return [h_stack[i] for i in range(n_p)]
        h_stack = torch.empty((n_p, m_rows, rank), dtype=x_2d.dtype, device=x_2d.device)
        for start in range(0, m_rows, chunk_rows):
            end = min(start + chunk_rows, m_rows)
            c = end - start
            _philox_dropout_multi_into(
                x_2d[start:end],
                [buf[i, :c] for i in range(n_p)],
                seed_t,
                salts,
                ps,
                base_elem_offset=start * k_cols,
            )
            torch.bmm(buf[:, :c, :], a_t_stack, out=h_stack[:, start:end, :])
        return [h_stack[i] for i in range(n_p)]

    # Single-projection or heterogeneous-rank/mixed-dropout L2-resident chunked path.
    chunk_rows = _philox_chunk_rows(m_rows, k_cols, 1, x_2d.element_size())
    buf: torch.Tensor | None = None
    results: list[torch.Tensor] = []
    for a_c, salt, p in projs:
        if p <= 0.0:
            results.append(torch.mm(x_2d, a_c.t()))
            continue
        if buf is None:
            buf = torch.empty((chunk_rows, k_cols), dtype=x_2d.dtype, device=x_2d.device)
        if chunk_rows == m_rows:
            _philox_dropout_into(x_2d, buf, seed_t, salt, p, base_elem_offset=0)
            results.append(torch.mm(buf, a_c.t()))
        else:
            h_out = torch.empty((m_rows, a_c.shape[0]), dtype=x_2d.dtype, device=x_2d.device)
            for start in range(0, m_rows, chunk_rows):
                end = min(start + chunk_rows, m_rows)
                c = end - start
                _philox_dropout_into(x_2d[start:end], buf[:c], seed_t, salt, p, base_elem_offset=start * k_cols)
                torch.mm(buf[:c], a_c.t(), out=h_out[start:end])
            results.append(h_out)
    return results


def _philox_da_chunked(
    dh: torch.Tensor,
    x_2d: torch.Tensor,
    seed_t: torch.Tensor,
    site_salt: int,
    p: float,
    scaling: float,
    out_dtype: torch.dtype,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``(dh^T @ dropout_philox(x_2d)) * scaling`` using an L2-resident chunk scratch buffer."""
    m_rows, k_cols = x_2d.shape
    if p <= 0.0:
        da = torch.mm(dh.t(), x_2d).to(out_dtype)
        if scaling != 1.0:
            da.mul_(scaling)
        return da

    chunk_rows = _philox_chunk_rows(m_rows, k_cols, 1, x_2d.element_size())
    if scratch is None or scratch.shape[0] < chunk_rows or scratch.shape[1] != k_cols or scratch.dtype != x_2d.dtype:
        scratch = torch.empty((chunk_rows, k_cols), dtype=x_2d.dtype, device=x_2d.device)

    if chunk_rows == m_rows:
        buf = scratch[:m_rows]
        _philox_dropout_into(x_2d, buf, seed_t, site_salt, p, base_elem_offset=0)
        da = torch.mm(dh.t(), buf).to(out_dtype)
        if scaling != 1.0:
            da.mul_(scaling)
        return da

    da_acc = torch.zeros((dh.shape[1], k_cols), dtype=torch.float32, device=x_2d.device)
    for start in range(0, m_rows, chunk_rows):
        end = min(start + chunk_rows, m_rows)
        c = end - start
        buf = scratch[:c]
        _philox_dropout_into(x_2d[start:end], buf, seed_t, site_salt, p, base_elem_offset=start * k_cols)
        da_acc.add_(torch.mm(dh[start:end].t(), buf))
    if scaling != 1.0:
        da_acc.mul_(scaling)
    return da_acc.to(out_dtype)


def _philox_da_multi_chunked(
    x_2d: torch.Tensor,
    seed_t: torch.Tensor,
    projs: list[tuple[torch.Tensor, int, float, float, torch.dtype]],
) -> list[torch.Tensor]:
    """Compute ``[(dh_j^T @ philox_drop_j(x_2d)) * s_j]`` for 1..3 projections sharing ``x_2d`` in ONE L2-resident
    fused pass (reads ``x_2d`` once from HBM and runs batched cuBLAS ``bmm`` directly from L2)."""
    m_rows, k_cols = x_2d.shape
    n_p = len(projs)
    if n_p == 0:
        return []

    if (
        n_p in (2, 3)
        and m_rows > 0
        and x_2d.is_contiguous()
        and all(p > 0.0 for _, _, p, _, _ in projs)
        and len({dh.shape[1] for dh, _, _, _, _ in projs}) == 1
    ):
        rank = projs[0][0].shape[1]
        chunk_rows = _philox_chunk_rows(m_rows, k_cols, n_p, x_2d.element_size())
        buf = torch.empty((n_p, chunk_rows, k_cols), dtype=x_2d.dtype, device=x_2d.device)
        dh_stack = torch.stack([dh for dh, _, _, _, _ in projs], dim=0)  # [n_p, M, r]
        salts = [salt for _, salt, _, _, _ in projs]
        ps = [p for _, _, p, _, _ in projs]

        if chunk_rows == m_rows:
            _philox_dropout_multi_into(x_2d, [buf[i] for i in range(n_p)], seed_t, salts, ps, base_elem_offset=0)
            da_all = torch.bmm(dh_stack.transpose(1, 2), buf)  # [n_p, r, K]
            outs: list[torch.Tensor] = []
            for i, (_, _, _, scaling, out_dtype) in enumerate(projs):
                da = da_all[i].to(out_dtype).contiguous()
                if scaling != 1.0:
                    da.mul_(scaling)
                outs.append(da)
            return outs

        da_acc = torch.zeros((n_p, rank, k_cols), dtype=torch.float32, device=x_2d.device)
        for start in range(0, m_rows, chunk_rows):
            end = min(start + chunk_rows, m_rows)
            c = end - start
            _philox_dropout_multi_into(
                x_2d[start:end],
                [buf[i, :c] for i in range(n_p)],
                seed_t,
                salts,
                ps,
                base_elem_offset=start * k_cols,
            )
            da_acc.add_(torch.bmm(dh_stack[:, start:end, :].transpose(1, 2), buf[:, :c, :]))
        outs = []
        for i, (_, _, _, scaling, out_dtype) in enumerate(projs):
            da = da_acc[i]
            if scaling != 1.0:
                da = da * scaling
            outs.append(da.to(out_dtype).contiguous())
        return outs

    chunk_rows = _philox_chunk_rows(m_rows, k_cols, 1, x_2d.element_size())
    scratch = torch.empty((chunk_rows, k_cols), dtype=x_2d.dtype, device=x_2d.device) if m_rows > 0 else None
    return [
        _philox_da_chunked(dh, x_2d, seed_t, salt, p, scaling, out_dtype, scratch)
        for dh, salt, p, scaling, out_dtype in projs
    ]


def _philox_masked_add_multi_inplace_(
    dst: torch.Tensor,
    srcs: list[torch.Tensor],
    seed_t: torch.Tensor,
    salts: list[int],
    ps: list[float],
    alphas: list[float],
    *,
    base_elem_offset: int = 0,
) -> None:
    """In-place ``dst += sum_j where(philox_keep_j, srcs[j] * alphas[j], 0)`` in ONE pass over ``dst``."""
    n = dst.numel()
    n_p = len(srcs)
    if n == 0 or n_p == 0:
        return
    if triton is not None and dst.is_cuda and dst.is_contiguous() and all(s.is_contiguous() for s in srcs):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        if n_p == 1:
            _philox_masked_add1_inplace_kernel[grid](
                dst,
                srcs[0],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(alphas[0]),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
        if n_p == 2:
            _philox_masked_add2_inplace_kernel[grid](
                dst,
                srcs[0],
                srcs[1],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(alphas[0]),
                int(salts[1]),
                float(ps[1]),
                float(alphas[1]),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
        if n_p == 3:
            _philox_masked_add3_inplace_kernel[grid](
                dst,
                srcs[0],
                srcs[1],
                srcs[2],
                seed_t,
                int(salts[0]),
                float(ps[0]),
                float(alphas[0]),
                int(salts[1]),
                float(ps[1]),
                float(alphas[1]),
                int(salts[2]),
                float(ps[2]),
                float(alphas[2]),
                int(base_elem_offset),
                n,
                BLOCK=_MASKED_ADD_BLOCK,
                num_warps=_MASKED_ADD_WARPS,
            )
            return
    for src, salt, p, alpha in zip(srcs, salts, ps, alphas, strict=True):
        _, keep = philox_dropout_reference(src, p, seed_t, salt, base_elem_offset=base_elem_offset)
        dst.add_(torch.where(keep, src * alpha, 0))


def _philox_lora_dx_add_inplace_(
    dx_2d: torch.Tensor,
    seed_t: torch.Tensor,
    projs: list[tuple[torch.Tensor, torch.Tensor, int, float, float]],
) -> None:
    """In-place ``dx_2d += sum_j where(philox_keep_j, (dh_j @ A_j) * (s_j / (1 - p_j)), 0)``.
    Computes rank-r ``dh_j @ A_j`` in cuBLAS (batched ``bmm`` into an L2-resident chunk buffer) and accumulates all
    projections into ``dx_2d`` in ONE vectorized 128-bit Triton pass per chunk."""
    if not projs or dx_2d.numel() == 0:
        return
    drop_projs: list[tuple[torch.Tensor, torch.Tensor, int, float, float]] = []
    for dh, a_c, salt, p, s in projs:
        if p <= 0.0:
            dx_2d.addmm_(dh, a_c, alpha=s, beta=1.0)
        else:
            drop_projs.append((dh, a_c, salt, p, s))
    if not drop_projs:
        return

    m_rows, k_cols = dx_2d.shape
    n_p = len(drop_projs)
    salts = [salt for _, _, salt, _, _ in drop_projs]
    ps = [p for _, _, _, p, _ in drop_projs]
    alphas = [s / (1.0 - p) for _, _, _, p, s in drop_projs]
    chunk_rows = _philox_chunk_rows(m_rows, k_cols, n_p, dx_2d.element_size())

    can_bmm = n_p in (2, 3) and len({dh.shape[1] for dh, _, _, _, _ in drop_projs}) == 1
    if can_bmm:
        dh_stack = torch.stack([dh for dh, _, _, _, _ in drop_projs], dim=0)  # [n_p, M, r]
        a_stack = torch.stack([a_c for _, a_c, _, _, _ in drop_projs], dim=0)  # [n_p, r, K]
        buf = torch.empty((n_p, chunk_rows, k_cols), dtype=dx_2d.dtype, device=dx_2d.device)
        if chunk_rows == m_rows:
            torch.bmm(dh_stack, a_stack, out=buf)
            _philox_masked_add_multi_inplace_(
                dx_2d, [buf[i] for i in range(n_p)], seed_t, salts, ps, alphas, base_elem_offset=0
            )
            return
        for start in range(0, m_rows, chunk_rows):
            end = min(start + chunk_rows, m_rows)
            c = end - start
            torch.bmm(dh_stack[:, start:end, :], a_stack, out=buf[:, :c, :])
            _philox_masked_add_multi_inplace_(
                dx_2d[start:end],
                [buf[i, :c] for i in range(n_p)],
                seed_t,
                salts,
                ps,
                alphas,
                base_elem_offset=start * k_cols,
            )
        return

    bufs = [torch.empty((chunk_rows, k_cols), dtype=dx_2d.dtype, device=dx_2d.device) for _ in range(n_p)]
    for start in range(0, m_rows, chunk_rows):
        end = min(start + chunk_rows, m_rows)
        c = end - start
        chunk_srcs = []
        for i, (dh, a_c, _, _, _) in enumerate(drop_projs):
            dst_i = bufs[i][:c]
            torch.mm(dh[start:end], a_c, out=dst_i)
            chunk_srcs.append(dst_i)
        _philox_masked_add_multi_inplace_(
            dx_2d[start:end], chunk_srcs, seed_t, salts, ps, alphas, base_elem_offset=start * k_cols
        )


def _fused_masked_add1_(dst: torch.Tensor, src1: torch.Tensor, mask1: torch.Tensor, scale1: float) -> None:
    n = dst.numel()
    if n == 0:
        return
    if triton is not None and dst.is_cuda and dst.is_contiguous() and src1.is_contiguous() and mask1.is_contiguous():
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add1_inplace_kernel[grid](
            dst, src1, mask1, float(scale1), n, BLOCK=_MASKED_ADD_BLOCK, num_warps=_MASKED_ADD_WARPS
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))


def _fused_masked_add2_(
    dst: torch.Tensor,
    src1: torch.Tensor,
    mask1: torch.Tensor,
    scale1: float,
    src2: torch.Tensor,
    mask2: torch.Tensor,
    scale2: float,
) -> None:
    n = dst.numel()
    if n == 0:
        return
    if (
        triton is not None
        and dst.is_cuda
        and dst.is_contiguous()
        and src1.is_contiguous()
        and mask1.is_contiguous()
        and src2.is_contiguous()
        and mask2.is_contiguous()
    ):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add2_inplace_kernel[grid](
            dst, src1, mask1, float(scale1), src2, mask2, float(scale2), n,
            BLOCK=_MASKED_ADD_BLOCK, num_warps=_MASKED_ADD_WARPS,
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))
    dst.add_(torch.where(mask2, src2 * scale2, 0))


def _fused_masked_add3_(
    dst: torch.Tensor,
    src1: torch.Tensor,
    mask1: torch.Tensor,
    scale1: float,
    src2: torch.Tensor,
    mask2: torch.Tensor,
    scale2: float,
    src3: torch.Tensor,
    mask3: torch.Tensor,
    scale3: float,
) -> None:
    n = dst.numel()
    if n == 0:
        return
    if (
        triton is not None
        and dst.is_cuda
        and dst.is_contiguous()
        and src1.is_contiguous()
        and mask1.is_contiguous()
        and src2.is_contiguous()
        and mask2.is_contiguous()
        and src3.is_contiguous()
        and mask3.is_contiguous()
    ):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add3_inplace_kernel[grid](
            dst, src1, mask1, float(scale1), src2, mask2, float(scale2), src3, mask3, float(scale3), n,
            BLOCK=_MASKED_ADD_BLOCK, num_warps=_MASKED_ADD_WARPS,
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))
    dst.add_(torch.where(mask2, src2 * scale2, 0))
    dst.add_(torch.where(mask3, src3 * scale3, 0))


# ---------------------------------------------------------------------------
# LoRA inspection + base weight packing/FP8 helpers
# ---------------------------------------------------------------------------


def _is_plain_frozen_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not hasattr(mod.weight, "_local_tensor")
    )


def _extract_fast_lora_parts(
    mod: nn.Module,
    *,
    allow_cpu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(base_w, lora_a_w, lora_b_w, scaling, active_dropout_p)`` for a single-active-adapter vanilla PEFT LoRA
    linear over a frozen bias-free ``nn.Linear`` (BF16/FP16/FP32 or quantized FP8) with plain ``nn.Identity`` or
    ``nn.Dropout`` (``0 <= p < 1``) and no hooks or DTensors; else ``None``."""
    if not hasattr(mod, "lora_A") or not hasattr(mod, "base_layer"):
        return None
    if mod._forward_hooks or mod._forward_pre_hooks:
        return None
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in mod.lora_A or adapter not in mod.lora_B:
        return None
    if adapter in getattr(mod, "lora_variant", ()):
        return None
    base = mod.base_layer
    if not _is_plain_frozen_linear(base):
        return None
    dropout = mod.lora_dropout[adapter]
    if type(dropout) is nn.Identity:
        dropout_p = 0.0
    elif (
        type(dropout) is nn.Dropout
        and not dropout.inplace
        and not dropout._forward_hooks
        and not dropout._forward_pre_hooks
        and 0.0 <= float(dropout.p) < 1.0
    ):
        dropout_p = float(dropout.p) if (mod.training and dropout.training) else 0.0
    else:
        return None
    lora_a = mod.lora_A[adapter]
    lora_b = mod.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or lora_a._forward_hooks
        or lora_a._forward_pre_hooks
        or lora_b._forward_hooks
        or lora_b._forward_pre_hooks
        or hasattr(lora_a.weight, "_local_tensor")
        or hasattr(lora_b.weight, "_local_tensor")
    ):
        return None
    base_w = base.weight
    if base_w.dtype not in _SUPPORTED_DTYPES and base_w.dtype != torch.float8_e4m3fn:
        return None
    if not allow_cpu and not base_w.is_cuda:
        return None
    return base_w, lora_a.weight, lora_b.weight, float(mod.scaling[adapter]), dropout_p


def _prep_2d(t: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    if t.ndim == 2:
        t2 = t
    else:
        try:
            t2 = t.view(-1, cols)
        except RuntimeError:
            t2 = t.reshape(-1, cols)
    if t2.dtype != dtype:
        t2 = t2.to(dtype)
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


def _base_mm_fwd(x_2d: torch.Tensor, base_w: torch.Tensor, fp8_w: FrozenFP8Weight | None) -> torch.Tensor:
    if fp8_w is not None:
        return fp8_frozen_mm_nt(x_2d, fp8_w, out_dtype=x_2d.dtype)
    return torch.mm(x_2d, base_w.t())


def _base_mm_bwd(dy_2d: torch.Tensor, base_w: torch.Tensor, fp8_w: FrozenFP8Weight | None) -> torch.Tensor:
    if fp8_w is not None:
        return fp8_frozen_mm_nn(dy_2d, fp8_w, out_dtype=dy_2d.dtype)
    return torch.mm(dy_2d, base_w)


# ---------------------------------------------------------------------------
# 1. Single-projection Fast LoRA (Philox-compact + FP8-capable)
# ---------------------------------------------------------------------------


class _FastLoraLinear(torch.autograd.Function):
    """Frozen base linear (BF16 or 128x128 FP8) + single vanilla LoRA adapter with Philox-replayed dropout."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
        site_salt: int,
        fp8_w: FrozenFP8Weight | None,
    ) -> torch.Tensor:
        in_shape = x.shape
        compute_dtype = fp8_w.orig_dtype if fp8_w is not None else base_w.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        y = _base_mm_fwd(x_2d, base_w, fp8_w)
        use_philox = dropout_p > 0.0 and philox_lora_enabled()
        if use_philox:
            seed_t = resolve_philox_seed(x_2d.device)
            (h,) = _philox_lora_h_fwd_multi(x_2d, seed_t, [(a_c, site_salt, dropout_p)])
            saved_x, mask = x_2d, None
        elif dropout_p > 0.0:
            seed_t = None
            saved_x, mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
            h = torch.mm(saved_x, a_c.t())
        else:
            seed_t, saved_x, mask = None, x_2d, None
            h = torch.mm(x_2d, a_c.t())
        y.addmm_(h, b_c.t(), alpha=scaling, beta=1.0)

        ctx.save_for_backward(saved_x, h, base_w, a_c, b_c, mask, seed_t)
        ctx.fp8_w = fp8_w
        ctx.meta = (in_shape, scaling, dropout_p, site_salt, use_philox, compute_dtype, x.dtype, lora_a_w.dtype, lora_b_w.dtype)
        ctx.set_materialize_grads(False)
        return y.view(*in_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None, None, None
        need_dx, _, need_da, need_db = ctx.needs_input_grad[:4]
        if not (need_dx or need_da or need_db):
            return None, None, None, None, None, None, None, None

        saved_x, h, base_w, a_c, b_c, mask, seed_t = ctx.saved_tensors
        fp8_w = ctx.fp8_w
        in_shape, scaling, dropout_p, site_salt, use_philox, compute_dtype, x_dtype, a_dtype, b_dtype = ctx.meta

        dy_2d = _prep_2d(grad_out, base_w.shape[0], compute_dtype)
        dh = torch.mm(dy_2d, b_c) if (need_dx or need_da) else None

        dx = None
        if need_dx:
            dx_2d = _base_mm_bwd(dy_2d, base_w, fp8_w)
            if dropout_p <= 0.0:
                dx_2d.addmm_(dh, a_c, alpha=scaling, beta=1.0)
            elif use_philox:
                _philox_lora_dx_add_inplace_(dx_2d, seed_t, [(dh, a_c, site_salt, dropout_p, scaling)])
            else:
                alpha = scaling / (1.0 - dropout_p)
                m_rows, k_cols = dx_2d.shape
                if m_rows * k_cols <= _DX_LORA_CHUNK_ELEMS:
                    dx_lora = torch.mm(dh, a_c)
                    _fused_masked_add1_(dx_2d, dx_lora, mask, alpha)
                else:
                    chunk_rows = max(1, _DX_LORA_CHUNK_ELEMS // max(1, k_cols))
                    for start in range(0, m_rows, chunk_rows):
                        end = min(start + chunk_rows, m_rows)
                        dx_lora = torch.mm(dh[start:end], a_c)
                        _fused_masked_add1_(dx_2d[start:end], dx_lora, mask[start:end], alpha)
            if dx_2d.dtype != x_dtype:
                dx_2d = dx_2d.to(x_dtype)
            dx = dx_2d.view(in_shape)

        db = None
        if need_db:
            db = torch.mm(dy_2d.t(), h).to(b_dtype)
            if scaling != 1.0:
                db.mul_(scaling)

        da = None
        if need_da:
            if use_philox:
                da = _philox_da_chunked(dh, saved_x, seed_t, site_salt, dropout_p, scaling, a_dtype)
            else:
                da = torch.mm(dh.t(), saved_x).to(a_dtype)
                if scaling != 1.0:
                    da.mul_(scaling)

        return dx, None, da, db, None, None, None, None


def fast_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast cuBLAS/FP8 LoRA path for a plain single-adapter vanilla PEFT LoRA linear on CUDA, else ``mod(x)``."""
    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES and not hasattr(x, "_local_tensor"):
        parts = _extract_fast_lora_parts(mod)
        if parts is not None:
            base_w, lora_a_w, lora_b_w, scaling, dropout_p = parts
            fp8_w = getattr(mod, "_halo_fp8_w_base", None)
            if fp8_w is not None and isinstance(fp8_w, FrozenFP8Weight):
                if x.dtype == fp8_w.orig_dtype:
                    salt = get_philox_site_salt(mod, 0)
                    return _FastLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling, dropout_p, salt, fp8_w)
            elif x.dtype == base_w.dtype:
                salt = get_philox_site_salt(mod, 0)
                return _FastLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling, dropout_p, salt, None)
    return mod(x)


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU + Philox Dropout + down_proj LoRA (Zero y/y_drop/mask Saved!)
# ---------------------------------------------------------------------------


def _swiglu_philox_fwd(
    gate_up_2d: torch.Tensor, seed_t: torch.Tensor | None, site_salt: int, dropout_p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(y, y_drop)`` from packed ``gate_up_2d [T, 2*I]`` in ONE Triton kernel pass."""
    n_rows = gate_up_2d.shape[0]
    width = gate_up_2d.shape[1] // 2
    y = torch.empty((n_rows, width), dtype=gate_up_2d.dtype, device=gate_up_2d.device)
    has_drop = dropout_p > 0.0 and seed_t is not None
    y_drop = torch.empty_like(y) if has_drop else y
    if triton is not None and gate_up_2d.is_cuda:
        block_m, rows, num_warps = _swiglu_tile(width)
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
        _swiglu_philox_dropout_fwd_kernel[grid](
            gate_up_2d,
            y,
            y_drop,
            seed_t if has_drop else y.new_empty((1,), dtype=torch.int64),
            int(site_salt),
            float(dropout_p),
            float(1.0 / (1.0 - dropout_p)) if has_drop else 1.0,
            n_rows,
            width,
            gate_up_2d.stride(0),
            HAS_DROPOUT=has_drop,
            BLOCK_M=block_m,
            ROWS=rows,
            num_warps=num_warps,
        )
        return y, y_drop
    gate, up = gate_up_2d[:, :width], gate_up_2d[:, width:]
    y = (torch.nn.functional.silu(gate.float()) * up.float()).to(gate_up_2d.dtype)
    if has_drop:
        y_drop, _ = philox_dropout_reference(y, dropout_p, seed_t, site_salt)
    else:
        y_drop = y
    return y, y_drop


def _swiglu_philox_lora_bwd_chunked(
    gate_up_2d: torch.Tensor,
    dy_base_2d: torch.Tensor | None,
    dh: torch.Tensor | None,
    a_c: torch.Tensor,
    seed_t: torch.Tensor | None,
    site_salt: int,
    dropout_p: float,
    scaling: float,
    a_dtype: torch.dtype,
    *,
    need_dgu: bool,
    need_da: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused chunked SwiGLU backward + Philox LoRA ``dx`` add + ``dA`` accumulation without materializing full
    ``[T, I]`` ``dx_lora`` or ``y_drop`` tensors."""
    n_rows = gate_up_2d.shape[0]
    width = gate_up_2d.shape[1] // 2
    has_drop = dropout_p > 0.0 and seed_t is not None
    inv_keep = 1.0 / (1.0 - dropout_p) if has_drop else 1.0
    alpha = scaling * inv_keep

    d_gate_up = (
        torch.empty((n_rows, 2 * width), dtype=gate_up_2d.dtype, device=gate_up_2d.device) if need_dgu else None
    )
    da_acc = torch.zeros((a_c.shape[0], width), dtype=torch.float32, device=gate_up_2d.device) if need_da else None

    chunk_rows = min(n_rows, _SWIGLU_BWD_CHUNK_ROWS)
    if triton is not None and gate_up_2d.is_cuda:
        dx_lora_buf = (
            torch.empty((chunk_rows, width), dtype=gate_up_2d.dtype, device=gate_up_2d.device)
            if (need_dgu and dh is not None)
            else None
        )
        y_drop_buf = (
            torch.empty((chunk_rows, width), dtype=gate_up_2d.dtype, device=gate_up_2d.device) if need_da else None
        )
        dummy_i64 = gate_up_2d.new_empty((1,), dtype=torch.int64)
        dummy_f = gate_up_2d.new_empty((1,))
        block_m, rows, num_warps = _swiglu_tile(width)

        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            c = end - start
            gu_c = gate_up_2d[start:end]
            dxl_c = None
            if dx_lora_buf is not None:
                dxl_c = dx_lora_buf[:c]
                torch.mm(dh[start:end], a_c, out=dxl_c)
            yd_c = y_drop_buf[:c] if y_drop_buf is not None else None
            dgu_c = d_gate_up[start:end] if d_gate_up is not None else None
            dyb_c = dy_base_2d[start:end] if dy_base_2d is not None else None

            grid = (triton.cdiv(c, rows), triton.cdiv(width, block_m))
            _swiglu_philox_lora_bwd_kernel[grid](
                gu_c,
                dyb_c if dyb_c is not None else dummy_f,
                dxl_c if dxl_c is not None else dummy_f,
                dgu_c if dgu_c is not None else dummy_f,
                yd_c if yd_c is not None else dummy_f,
                seed_t if has_drop else dummy_i64,
                int(site_salt),
                float(dropout_p),
                float(inv_keep),
                float(alpha),
                c,
                start,
                width,
                gu_c.stride(0),
                dyb_c.stride(0) if dyb_c is not None else 0,
                dxl_c.stride(0) if dxl_c is not None else 0,
                dgu_c.stride(0) if dgu_c is not None else 0,
                HAS_DROPOUT=has_drop,
                HAS_DX_LORA=dxl_c is not None,
                WRITE_DGU=need_dgu,
                WRITE_Y_DROP=need_da,
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=num_warps,
            )
            if need_da and dh is not None:
                if chunk_rows == n_rows:
                    da = torch.mm(dh.t(), yd_c).to(a_dtype)
                    if scaling != 1.0:
                        da.mul_(scaling)
                    return d_gate_up, da
                da_acc.add_(torch.mm(dh[start:end].t(), yd_c))
        da = None
        if need_da:
            if scaling != 1.0:
                da_acc.mul_(scaling)
            da = da_acc.to(a_dtype)
        return d_gate_up, da

    # Exact CPU / non-Triton reference.
    gate = gate_up_2d[:, :width].float()
    up = gate_up_2d[:, width:].float()
    sig = torch.sigmoid(gate)
    act = gate * sig
    y = act * up
    if has_drop:
        y_drop_ref, keep = philox_dropout_reference(y.to(gate_up_2d.dtype), dropout_p, seed_t, site_salt)
    else:
        y_drop_ref, keep = y.to(gate_up_2d.dtype), None
    if need_dgu:
        dout = dy_base_2d.float()
        if dh is not None:
            dxl = torch.mm(dh, a_c).float()
            dout = dout + (torch.where(keep, dxl * alpha, 0.0) if keep is not None else dxl * alpha)
        dgate = dout * up * (sig * (1.0 + gate * (1.0 - sig)))
        dup = dout * act
        d_gate_up = torch.cat((dgate, dup), dim=-1).to(gate_up_2d.dtype)
    da = None
    if need_da and dh is not None:
        da = torch.mm(dh.t(), y_drop_ref).to(a_dtype)
        if scaling != 1.0:
            da.mul_(scaling)
    return d_gate_up, da


class _FusedSwiGLUDownLora(torch.autograd.Function):
    """Fused packed ``SwiGLU + Philox Dropout + down_proj (frozen base BF16/FP8 + LoRA)``.
    Saves ONLY ``gate_up [T, 2*I]`` and ``h_down [T, r]`` (+ 8B Philox seed) — eliminating saved ``y [T, I]``,
    ``y_drop [T, I]``, and ``mask [T, I]`` (``-59.9 KiB/tok/layer`` = ``-1.96 GB/layer`` at 32k)."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
        site_salt: int,
        fp8_w: FrozenFP8Weight | None,
    ) -> torch.Tensor:
        in_shape = gate_up.shape
        compute_dtype = fp8_w.orig_dtype if fp8_w is not None else base_w.dtype
        gu_2d = _prep_2d(gate_up, in_shape[-1], compute_dtype)

        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        seed_t = resolve_philox_seed(gu_2d.device) if dropout_p > 0.0 else None
        y_act, y_drop = _swiglu_philox_fwd(gu_2d, seed_t, site_salt, dropout_p)
        y_out = _base_mm_fwd(y_act, base_w, fp8_w)
        h = torch.mm(y_drop, a_c.t())
        del y_act, y_drop
        y_out.addmm_(h, b_c.t(), alpha=scaling, beta=1.0)

        ctx.save_for_backward(gu_2d, h, base_w, a_c, b_c, seed_t)
        ctx.fp8_w = fp8_w
        ctx.meta = (in_shape, scaling, dropout_p, site_salt, compute_dtype, gate_up.dtype, lora_a_w.dtype, lora_b_w.dtype)
        ctx.set_materialize_grads(False)
        return y_out.view(*in_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None, None, None
        need_dgu, _, need_da, need_db = ctx.needs_input_grad[:4]
        if not (need_dgu or need_da or need_db):
            return None, None, None, None, None, None, None, None

        gu_2d, h, base_w, a_c, b_c, seed_t = ctx.saved_tensors
        fp8_w = ctx.fp8_w
        in_shape, scaling, dropout_p, site_salt, compute_dtype, gu_dtype, a_dtype, b_dtype = ctx.meta

        dy_2d = _prep_2d(grad_out, base_w.shape[0], compute_dtype)
        dh = torch.mm(dy_2d, b_c) if (need_dgu or need_da) else None

        db = None
        if need_db:
            db = torch.mm(dy_2d.t(), h).to(b_dtype)
            if scaling != 1.0:
                db.mul_(scaling)

        dy_base = _base_mm_bwd(dy_2d, base_w, fp8_w) if need_dgu else None
        d_gu_2d, da = _swiglu_philox_lora_bwd_chunked(
            gu_2d,
            dy_base,
            dh,
            a_c,
            seed_t,
            site_salt,
            dropout_p,
            scaling,
            a_dtype,
            need_dgu=need_dgu,
            need_da=need_da,
        )
        d_gu = None
        if d_gu_2d is not None:
            if d_gu_2d.dtype != gu_dtype:
                d_gu_2d = d_gu_2d.to(gu_dtype)
            d_gu = d_gu_2d.view(in_shape)

        return d_gu, None, da, db, None, None, None, None


def try_fused_swiglu_down_lora(down_proj: nn.Module, gate_up: torch.Tensor) -> torch.Tensor | None:
    """Fused packed ``SwiGLU + Philox Dropout + down_proj`` when ``down_proj`` is an eligible fast-LoRA layer."""
    if not (
        gate_up.is_cuda
        and gate_up.dtype in _SUPPORTED_DTYPES
        and not hasattr(gate_up, "_local_tensor")
        and philox_lora_enabled()
    ):
        return None
    parts = _extract_fast_lora_parts(down_proj)
    if parts is None:
        return None
    base_w, lora_a_w, lora_b_w, scaling, dropout_p = parts
    fp8_w = getattr(down_proj, "_halo_fp8_w_base", None)
    if fp8_w is not None and isinstance(fp8_w, FrozenFP8Weight):
        if gate_up.dtype != fp8_w.orig_dtype:
            return None
    else:
        fp8_w = None
        if gate_up.dtype != base_w.dtype:
            return None
    salt = get_philox_site_salt(down_proj, 0)
    return _FusedSwiGLUDownLora.apply(gate_up, base_w, lora_a_w, lora_b_w, scaling, dropout_p, salt, fp8_w)


def swiglu_down_lora_fwd_no_grad(
    down_proj: nn.Module, gate_up: torch.Tensor, seed_t: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """No-grad forward for Level-1 Skip-down_proj SAC returning ``(y_down, h_down)``."""
    parts = _extract_fast_lora_parts(down_proj, allow_cpu=True)
    if parts is None:
        return None
    base_w, lora_a_w, lora_b_w, scaling, dropout_p = parts
    fp8_w = getattr(down_proj, "_halo_fp8_w_base", None)
    if not isinstance(fp8_w, FrozenFP8Weight):
        fp8_w = None
    in_shape = gate_up.shape
    compute_dtype = fp8_w.orig_dtype if fp8_w is not None else base_w.dtype
    gu_2d = _prep_2d(gate_up, in_shape[-1], compute_dtype)
    a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
    b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)
    salt = get_philox_site_salt(down_proj, 0)
    y_act, y_drop = _swiglu_philox_fwd(gu_2d, seed_t if dropout_p > 0.0 else None, salt, dropout_p)
    y_out = _base_mm_fwd(y_act, base_w, fp8_w)
    h = torch.mm(y_drop, a_c.t())
    del y_act, y_drop
    y_out.addmm_(h, b_c.t(), alpha=scaling, beta=1.0)
    return y_out.view(*in_shape[:-1], base_w.shape[0]), h


def swiglu_down_lora_bwd_stage1_no_recompute(
    down_proj: nn.Module,
    dy_down: torch.Tensor,
    h_down: torch.Tensor,
    *,
    need_dgu: bool,
    need_da: bool,
    need_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Level-1 Skip-down_proj backward Stage 1 (BEFORE prefix recompute): computes ``(dy_base, dh, dB_down)``
    immediately from saved ``h_down`` and incoming ``dy_down`` without touching ``gate_up``."""
    parts = _extract_fast_lora_parts(down_proj, allow_cpu=True)
    assert parts is not None
    base_w, lora_a_w, lora_b_w, scaling, _ = parts
    fp8_w = getattr(down_proj, "_halo_fp8_w_base", None)
    if not isinstance(fp8_w, FrozenFP8Weight):
        fp8_w = None
    compute_dtype = fp8_w.orig_dtype if fp8_w is not None else base_w.dtype
    b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)
    dy_2d = _prep_2d(dy_down, base_w.shape[0], compute_dtype)

    dh = torch.mm(dy_2d, b_c) if (need_dgu or need_da) else None
    db = None
    if need_db:
        db = torch.mm(dy_2d.t(), h_down).to(lora_b_w.dtype)
        if scaling != 1.0:
            db.mul_(scaling)
    dy_base = _base_mm_bwd(dy_2d, base_w, fp8_w) if need_dgu else None
    return dy_base, dh, db


def swiglu_down_lora_bwd_stage2_from_recomputed_gu(
    down_proj: nn.Module,
    gate_up: torch.Tensor,
    dy_base: torch.Tensor | None,
    dh: torch.Tensor | None,
    seed_t: torch.Tensor | None,
    *,
    need_dgu: bool,
    need_da: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Level-1 Skip-down_proj backward Stage 2 (AFTER prefix recompute): fuses SwiGLU bwd + Philox LoRA ``dx`` +
    ``dA_down`` directly from recomputed ``gate_up`` without EVER recomputing ``y_down = swiglu @ W_down^T``!"""
    parts = _extract_fast_lora_parts(down_proj, allow_cpu=True)
    assert parts is not None
    base_w, lora_a_w, _, scaling, dropout_p = parts
    fp8_w = getattr(down_proj, "_halo_fp8_w_base", None)
    if not isinstance(fp8_w, FrozenFP8Weight):
        fp8_w = None
    in_shape = gate_up.shape
    compute_dtype = fp8_w.orig_dtype if fp8_w is not None else base_w.dtype
    gu_2d = _prep_2d(gate_up, in_shape[-1], compute_dtype)
    a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
    salt = get_philox_site_salt(down_proj, 0)
    d_gu_2d, da = _swiglu_philox_lora_bwd_chunked(
        gu_2d,
        dy_base,
        dh,
        a_c,
        seed_t if dropout_p > 0.0 else None,
        salt,
        dropout_p,
        scaling,
        lora_a_w.dtype,
        need_dgu=need_dgu,
        need_da=need_da,
    )
    d_gu = d_gu_2d.to(gate_up.dtype).view(in_shape) if d_gu_2d is not None else None
    return d_gu, da


# ---------------------------------------------------------------------------
# 3. Horizontal Packed Weights + Zero-Cat QKVG & Gate+Up LoRA
# ---------------------------------------------------------------------------


def _get_fused_base_weight(cache_holder: nn.Module, attr: str, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Zero-VRAM packed base weight: concatenates frozen base weights once and re-views each parameter's ``.data``
    into the packed storage so total GPU weight memory does not grow."""
    key = tuple((id(w), w.data_ptr(), w._version, w.device) for w in weights)
    cached = getattr(cache_holder, attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_cat = torch.cat(weights, dim=0).contiguous()
    if all(isinstance(w, nn.Parameter) and not w.requires_grad and not hasattr(w, "_local_tensor") for w in weights):
        offset = 0
        for w in weights:
            n = w.shape[0]
            w.data = w_cat[offset : offset + n]
            offset += n
        key = tuple((id(w), w.data_ptr(), w._version, w.device) for w in weights)
    setattr(cache_holder, attr, (key, w_cat))
    return w_cat


def _slice_matches_dy_all(t2: torch.Tensor, dy_all: torch.Tensor, col_offset: int, width: int) -> bool:
    """True when ``t2`` is already a zero-copy view of ``dy_all[:, col_offset : col_offset + width]``."""
    return (
        t2.dtype == dy_all.dtype
        and t2.device == dy_all.device
        and t2.shape == (dy_all.shape[0], width)
        and t2.stride(1) == 1
        and t2.stride(0) == dy_all.stride(0)
        and t2.data_ptr() == dy_all.data_ptr() + col_offset * dy_all.element_size()
    )


class _FusedMuseQKVG(torch.autograd.Function):
    """Fused 4-way Muse Glimmer attention projection on shared ``x`` with Philox-compact dropout replay,
    zero-cat pre-allocated ``dy_all`` backward, and optional 128x128 FP8 frozen base GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_q: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        p_q: float,
        w_k: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        p_k: float,
        w_v: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
        p_v: float,
        w_g: torch.Tensor,
        salts: tuple[int, int, int],
        dy_all_slot: dict | None,
        fp8_w: FrozenFP8Weight | None,
    ):
        in_shape = x.shape
        compute_dtype = fp8_w.orig_dtype if fp8_w is not None else w_cat.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        aq_c = a_q if a_q.dtype == compute_dtype else a_q.to(compute_dtype)
        bq_c = b_q if b_q.dtype == compute_dtype else b_q.to(compute_dtype)
        ak_c = a_k if a_k.dtype == compute_dtype else a_k.to(compute_dtype)
        bk_c = b_k if b_k.dtype == compute_dtype else b_k.to(compute_dtype)
        av_c = a_v if a_v.dtype == compute_dtype else a_v.to(compute_dtype)
        bv_c = b_v if b_v.dtype == compute_dtype else b_v.to(compute_dtype)

        nq, nk, nv, ng = w_q.shape[0], w_k.shape[0], w_v.shape[0], w_g.shape[0]
        rq, rk, rv = aq_c.shape[0], ak_c.shape[0], av_c.shape[0]

        y_all = _base_mm_fwd(x_2d, w_cat, fp8_w)
        yq, yk, yv, yg = y_all.split((nq, nk, nv, ng), dim=-1)

        any_drop = (p_q > 0.0) or (p_k > 0.0) or (p_v > 0.0)
        use_philox = any_drop and philox_lora_enabled()
        seed_t = None

        if not any_drop:
            a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0)
            h_qkv = torch.mm(x_2d, a_qkv.t())
            hq, hk, hv = h_qkv.split((rq, rk, rv), dim=-1)
            xq, mq, xk, mk, xv, mv = x_2d, None, None, None, None, None
        elif use_philox:
            seed_t = resolve_philox_seed(x_2d.device)
            hq, hk, hv = _philox_lora_h_fwd_multi(
                x_2d,
                seed_t,
                [(aq_c, salts[0], p_q), (ak_c, salts[1], p_k), (av_c, salts[2], p_v)],
            )
            h_qkv = None
            xq, mq, xk, mk, xv, mv = x_2d, None, None, None, None, None
        else:
            xq, mq = torch.ops.aten.native_dropout(x_2d, p_q, True) if p_q > 0.0 else (x_2d, None)
            xk, mk = torch.ops.aten.native_dropout(x_2d, p_k, True) if p_k > 0.0 else (x_2d, None)
            xv, mv = torch.ops.aten.native_dropout(x_2d, p_v, True) if p_v > 0.0 else (x_2d, None)
            hq = torch.mm(xq, aq_c.t())
            hk = torch.mm(xk, ak_c.t())
            hv = torch.mm(xv, av_c.t())
            h_qkv = None

        yq.addmm_(hq, bq_c.t(), alpha=s_q, beta=1.0)
        yk.addmm_(hk, bk_c.t(), alpha=s_k, beta=1.0)
        yv.addmm_(hv, bv_c.t(), alpha=s_v, beta=1.0)

        if h_qkv is not None:
            ctx.save_for_backward(
                xq, None, None, None, None, None, h_qkv, None, None, seed_t, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g
            )
        elif use_philox:
            ctx.save_for_backward(
                xq, None, None, None, None, None, hq, hk, hv, seed_t, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g
            )
        else:
            ctx.save_for_backward(
                xq, xk, xv, mq, mk, mv, hq, hk, hv, None, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g
            )
        ctx.dy_all_slot = dy_all_slot
        ctx.fp8_w = fp8_w
        ctx.meta = (
            in_shape,
            s_q,
            p_q,
            s_k,
            p_k,
            s_v,
            p_v,
            rq,
            rk,
            rv,
            h_qkv is not None,
            use_philox,
            salts,
            compute_dtype,
            x.dtype,
            a_q.dtype,
            b_q.dtype,
            a_k.dtype,
            b_k.dtype,
            a_v.dtype,
            b_v.dtype,
        )
        ctx.set_materialize_grads(False)
        lead = in_shape[:-1]
        return yq.view(*lead, nq), yk.view(*lead, nk), yv.view(*lead, nv), yg.view(*lead, ng)

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
        dg: torch.Tensor | None,
    ):
        (
            xq,
            xk,
            xv,
            mq,
            mk,
            mv,
            h0,
            h1,
            h2,
            seed_t,
            w_cat,
            w_q,
            aq_c,
            bq_c,
            w_k,
            ak_c,
            bk_c,
            w_v,
            av_c,
            bv_c,
            w_g,
        ) = ctx.saved_tensors
        (
            in_shape,
            s_q,
            p_q,
            s_k,
            p_k,
            s_v,
            p_v,
            rq,
            rk,
            rv,
            stacked_h,
            use_philox,
            salts,
            compute_dtype,
            x_dtype,
            aq_dt,
            bq_dt,
            ak_dt,
            bk_dt,
            av_dt,
            bv_dt,
        ) = ctx.meta
        fp8_w = ctx.fp8_w
        slot = ctx.dy_all_slot
        dy_all_pre = slot.pop("buf", None) if slot is not None else None

        need_dx = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_ak, need_bk = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        need_av, need_bv = ctx.needs_input_grad[13], ctx.needs_input_grad[14]

        nq, nk, nv, ng = w_q.shape[0], w_k.shape[0], w_v.shape[0], w_g.shape[0]
        dq2 = _prep_2d(dq, nq, compute_dtype) if dq is not None else None
        dk2 = _prep_2d(dk, nk, compute_dtype) if dk is not None else None
        dv2 = _prep_2d(dv, nv, compute_dtype) if dv is not None else None
        dg2 = _prep_2d(dg, ng, compute_dtype) if dg is not None else None

        dhq = torch.mm(dq2, bq_c) if (dq2 is not None and (need_dx or need_aq)) else None
        dhk = torch.mm(dk2, bk_c) if (dk2 is not None and (need_dx or need_ak)) else None
        dhv = torch.mm(dv2, bv_c) if (dv2 is not None and (need_dx or need_av)) else None

        no_dropout = stacked_h
        all_lora_dh = (dhq is not None) and (dhk is not None) and (dhv is not None)
        uniform_scale = (s_q == s_k == s_v)
        dh_qkv = torch.cat((dhq, dhk, dhv), dim=-1) if (no_dropout and all_lora_dh and uniform_scale) else None

        dx = None
        if need_dx:
            if dq2 is not None and dk2 is not None and dv2 is not None and dg2 is not None:
                total_cols = nq + nk + nv + ng
                # Zero-cat path: dq/dk/dg were already written directly into dy_all_pre by qk_norm_rope & sigmoid_gate!
                if (
                    dy_all_pre is not None
                    and dy_all_pre.shape == (dq2.shape[0], total_cols)
                    and dy_all_pre.dtype == compute_dtype
                    and dy_all_pre.is_contiguous()
                ):
                    if not _slice_matches_dy_all(dq2, dy_all_pre, 0, nq):
                        dy_all_pre[:, 0:nq].copy_(dq2)
                    if not _slice_matches_dy_all(dk2, dy_all_pre, nq, nk):
                        dy_all_pre[:, nq : nq + nk].copy_(dk2)
                    if not _slice_matches_dy_all(dv2, dy_all_pre, nq + nk, nv):
                        dy_all_pre[:, nq + nk : nq + nk + nv].copy_(dv2)
                    if not _slice_matches_dy_all(dg2, dy_all_pre, nq + nk + nv, ng):
                        dy_all_pre[:, nq + nk + nv : total_cols].copy_(dg2)
                    dy_all = dy_all_pre
                else:
                    dy_all = torch.cat((dq2, dk2, dv2, dg2), dim=-1)
                dx_2d = _base_mm_bwd(dy_all, w_cat, fp8_w)
            else:
                if fp8_w is not None:
                    # Assemble zero-padded dy_all so single packed FP8 weight handles partial grads too.
                    ref_t = next((t for t in (dq2, dk2, dv2, dg2) if t is not None), None)
                    dx_2d = None
                    if ref_t is not None:
                        dy_all = torch.zeros((ref_t.shape[0], nq + nk + nv + ng), dtype=compute_dtype, device=ref_t.device)
                        if dq2 is not None:
                            dy_all[:, 0:nq].copy_(dq2)
                        if dk2 is not None:
                            dy_all[:, nq : nq + nk].copy_(dk2)
                        if dv2 is not None:
                            dy_all[:, nq + nk : nq + nk + nv].copy_(dv2)
                        if dg2 is not None:
                            dy_all[:, nq + nk + nv :].copy_(dg2)
                        dx_2d = _base_mm_bwd(dy_all, w_cat, fp8_w)
                else:
                    dx_2d = None
                    for dy_t, w_t in ((dq2, w_q), (dk2, w_k), (dv2, w_v), (dg2, w_g)):
                        if dy_t is None:
                            continue
                        dx_2d = torch.mm(dy_t, w_t) if dx_2d is None else dx_2d.addmm_(dy_t, w_t)

            if no_dropout:
                if dh_qkv is not None:
                    a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0)
                    if dx_2d is None:
                        dx_2d = torch.mm(dh_qkv, a_qkv)
                        if s_q != 1.0:
                            dx_2d.mul_(s_q)
                    else:
                        dx_2d.addmm_(dh_qkv, a_qkv, alpha=s_q, beta=1.0)
                else:
                    for dh_t, a_t, alpha in ((dhq, aq_c, s_q), (dhk, ak_c, s_k), (dhv, av_c, s_v)):
                        if dh_t is None:
                            continue
                        if dx_2d is None:
                            dx_2d = torch.mm(dh_t, a_t)
                            if alpha != 1.0:
                                dx_2d.mul_(alpha)
                        else:
                            dx_2d.addmm_(dh_t, a_t, alpha=alpha, beta=1.0)
            elif use_philox:
                projs = []
                for dh_t, a_t, salt_t, p_t, s_t in (
                    (dhq, aq_c, salts[0], p_q, s_q),
                    (dhk, ak_c, salts[1], p_k, s_k),
                    (dhv, av_c, salts[2], p_v, s_v),
                ):
                    if dh_t is not None:
                        projs.append((dh_t, a_t, salt_t, p_t, s_t))
                if projs:
                    if dx_2d is None:
                        dx_2d = torch.zeros((xq.shape[0], xq.shape[1]), dtype=compute_dtype, device=xq.device)
                    _philox_lora_dx_add_inplace_(dx_2d, seed_t, projs)
            else:
                if dx_2d is not None and all_lora_dh and mq is not None and mk is not None and mv is not None:
                    dx_q = torch.mm(dhq, aq_c)
                    dx_k = torch.mm(dhk, ak_c)
                    dx_v = torch.mm(dhv, av_c)
                    _fused_masked_add3_(
                        dx_2d, dx_q, mq, s_q / (1.0 - p_q), dx_k, mk, s_k / (1.0 - p_k), dx_v, mv, s_v / (1.0 - p_v)
                    )
                else:
                    for dh_t, a_t, m_t, s_t, p_t in (
                        (dhq, aq_c, mq, s_q, p_q),
                        (dhk, ak_c, mk, s_k, p_k),
                        (dhv, av_c, mv, s_v, p_v),
                    ):
                        if dh_t is None:
                            continue
                        if m_t is None:
                            if dx_2d is None:
                                dx_2d = torch.mm(dh_t, a_t)
                                if s_t != 1.0:
                                    dx_2d.mul_(s_t)
                            else:
                                dx_2d.addmm_(dh_t, a_t, alpha=s_t, beta=1.0)
                        else:
                            tmp = torch.mm(dh_t, a_t)
                            if dx_2d is None:
                                dx_2d = torch.zeros_like(tmp)
                            _fused_masked_add1_(dx_2d, tmp, m_t, s_t / (1.0 - p_t))
            if dx_2d is not None:
                dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if no_dropout and dh_qkv is not None and need_aq and need_ak and need_av:
            da_all = torch.mm(dh_qkv.t(), xq)
            daq_r, dak_r, dav_r = da_all.split((rq, rk, rv), dim=0)
            daq = daq_r.to(aq_dt).contiguous()
            dak = dak_r.to(ak_dt).contiguous()
            dav = dav_r.to(av_dt).contiguous()
            if s_q != 1.0:
                daq.mul_(s_q)
                dak.mul_(s_k)
                dav.mul_(s_v)
        elif use_philox:
            da_specs = []
            da_slots = []
            if need_aq and dhq is not None:
                da_specs.append((dhq, salts[0], p_q, s_q, aq_dt))
                da_slots.append("q")
            if need_ak and dhk is not None:
                da_specs.append((dhk, salts[1], p_k, s_k, ak_dt))
                da_slots.append("k")
            if need_av and dhv is not None:
                da_specs.append((dhv, salts[2], p_v, s_v, av_dt))
                da_slots.append("v")
            da_res = _philox_da_multi_chunked(xq, seed_t, da_specs)
            da_map = dict(zip(da_slots, da_res, strict=True))
            daq = da_map.get("q")
            dak = da_map.get("k")
            dav = da_map.get("v")
        else:
            xk_eff = xq if no_dropout else xk
            xv_eff = xq if no_dropout else xv
            daq = (torch.mm(dhq.t(), xq).to(aq_dt).mul_(s_q)) if (need_aq and dhq is not None) else None
            dak = (torch.mm(dhk.t(), xk_eff).to(ak_dt).mul_(s_k)) if (need_ak and dhk is not None) else None
            dav = (torch.mm(dhv.t(), xv_eff).to(av_dt).mul_(s_v)) if (need_av and dhv is not None) else None

        if stacked_h:
            hq, hk, hv = h0.split((rq, rk, rv), dim=-1)
        else:
            hq, hk, hv = h0, h1, h2
        dbq = (torch.mm(dq2.t(), hq).to(bq_dt).mul_(s_q)) if (need_bq and dq2 is not None) else None
        dbk = (torch.mm(dk2.t(), hk).to(bk_dt).mul_(s_k)) if (need_bk and dk2 is not None) else None
        dbv = (torch.mm(dv2.t(), hv).to(bv_dt).mul_(s_v)) if (need_bv and dv2 is not None) else None
        return (
            dx,
            None,
            None,
            daq,
            dbq,
            None,
            None,
            None,
            dak,
            dbk,
            None,
            None,
            None,
            dav,
            dbv,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedMuseGateUp(torch.autograd.Function):
    """Fused 2-way Muse Glimmer MLP ``[gate_proj | up_proj]`` projection with Philox-compact dropout replay and
    optional 128x128 FP8 frozen base GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_g: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        s_g: float,
        p_g: float,
        w_u: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        s_u: float,
        p_u: float,
        salts: tuple[int, int],
        fp8_w: FrozenFP8Weight | None,
    ) -> torch.Tensor:
        in_shape = x.shape
        compute_dtype = fp8_w.orig_dtype if fp8_w is not None else w_cat.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        ag_c = a_g if a_g.dtype == compute_dtype else a_g.to(compute_dtype)
        bg_c = b_g if b_g.dtype == compute_dtype else b_g.to(compute_dtype)
        au_c = a_u if a_u.dtype == compute_dtype else a_u.to(compute_dtype)
        bu_c = b_u if b_u.dtype == compute_dtype else b_u.to(compute_dtype)

        ng, nu = w_g.shape[0], w_u.shape[0]
        rg, ru = ag_c.shape[0], au_c.shape[0]

        y_gu = _base_mm_fwd(x_2d, w_cat, fp8_w)
        any_drop = (p_g > 0.0) or (p_u > 0.0)
        use_philox = any_drop and philox_lora_enabled()
        seed_t = None

        if not any_drop:
            a_gu = torch.cat((ag_c, au_c), dim=0)
            h_gu = torch.mm(x_2d, a_gu.t())
            hg, hu = h_gu.split((rg, ru), dim=-1)
            xg, mg, xu, mu = x_2d, None, None, None
        elif use_philox:
            seed_t = resolve_philox_seed(x_2d.device)
            hg, hu = _philox_lora_h_fwd_multi(
                x_2d,
                seed_t,
                [(ag_c, salts[0], p_g), (au_c, salts[1], p_u)],
            )
            h_gu = None
            xg, mg, xu, mu = x_2d, None, None, None
        else:
            xg, mg = torch.ops.aten.native_dropout(x_2d, p_g, True) if p_g > 0.0 else (x_2d, None)
            xu, mu = torch.ops.aten.native_dropout(x_2d, p_u, True) if p_u > 0.0 else (x_2d, None)
            hg = torch.mm(xg, ag_c.t())
            hu = torch.mm(xu, au_c.t())
            h_gu = None

        y_gu[:, :ng].addmm_(hg, bg_c.t(), alpha=s_g, beta=1.0)
        y_gu[:, ng:].addmm_(hu, bu_c.t(), alpha=s_u, beta=1.0)

        if h_gu is not None:
            ctx.save_for_backward(xg, None, None, None, h_gu, None, seed_t, w_cat, ag_c, bg_c, au_c, bu_c)
        elif use_philox:
            ctx.save_for_backward(xg, None, None, None, hg, hu, seed_t, w_cat, ag_c, bg_c, au_c, bu_c)
        else:
            ctx.save_for_backward(xg, xu, mg, mu, hg, hu, None, w_cat, ag_c, bg_c, au_c, bu_c)
        ctx.fp8_w = fp8_w
        ctx.meta = (
            in_shape,
            ng,
            nu,
            rg,
            ru,
            s_g,
            p_g,
            s_u,
            p_u,
            h_gu is not None,
            use_philox,
            salts,
            compute_dtype,
            x.dtype,
            a_g.dtype,
            b_g.dtype,
            a_u.dtype,
            b_u.dtype,
        )
        ctx.set_materialize_grads(False)
        return y_gu.view(*in_shape[:-1], ng + nu)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy_gu: torch.Tensor | None):
        if dy_gu is None:
            return None, None, None, None, None, None, None, None, None, None, None, None, None, None
        xg, xu, mg, mu, h0, h1, seed_t, w_cat, ag_c, bg_c, au_c, bu_c = ctx.saved_tensors
        (
            in_shape,
            ng,
            nu,
            rg,
            ru,
            s_g,
            p_g,
            s_u,
            p_u,
            stacked_h,
            use_philox,
            salts,
            compute_dtype,
            x_dtype,
            ag_dt,
            bg_dt,
            au_dt,
            bu_dt,
        ) = ctx.meta
        fp8_w = ctx.fp8_w
        need_dx = ctx.needs_input_grad[0]
        need_ag, need_bg = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_au, need_bu = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        if not (need_dx or need_ag or need_bg or need_au or need_bu):
            return None, None, None, None, None, None, None, None, None, None, None, None, None, None

        dy_2d = _prep_2d(dy_gu, ng + nu, compute_dtype)
        dy_g = dy_2d[:, :ng]
        dy_u = dy_2d[:, ng:]

        dh_g = torch.mm(dy_g, bg_c) if (need_dx or need_ag) else None
        dh_u = torch.mm(dy_u, bu_c) if (need_dx or need_au) else None

        no_dropout = stacked_h
        uniform_scale = (s_g == s_u)
        dh_gu = (
            torch.cat((dh_g, dh_u), dim=-1)
            if (no_dropout and dh_g is not None and dh_u is not None and uniform_scale)
            else None
        )

        dx = None
        if need_dx:
            dx_2d = _base_mm_bwd(dy_2d, w_cat, fp8_w)
            if no_dropout:
                if dh_gu is not None:
                    a_gu = torch.cat((ag_c, au_c), dim=0)
                    dx_2d.addmm_(dh_gu, a_gu, alpha=s_g, beta=1.0)
                else:
                    if dh_g is not None:
                        dx_2d.addmm_(dh_g, ag_c, alpha=s_g, beta=1.0)
                    if dh_u is not None:
                        dx_2d.addmm_(dh_u, au_c, alpha=s_u, beta=1.0)
            elif use_philox:
                projs = []
                if dh_g is not None:
                    projs.append((dh_g, ag_c, salts[0], p_g, s_g))
                if dh_u is not None:
                    projs.append((dh_u, au_c, salts[1], p_u, s_u))
                if projs:
                    _philox_lora_dx_add_inplace_(dx_2d, seed_t, projs)
            else:
                if dh_g is not None and dh_u is not None and mg is not None and mu is not None:
                    dx_g = torch.mm(dh_g, ag_c)
                    dx_u = torch.mm(dh_u, au_c)
                    _fused_masked_add2_(dx_2d, dx_g, mg, s_g / (1.0 - p_g), dx_u, mu, s_u / (1.0 - p_u))
                else:
                    if dh_g is not None:
                        if mg is None:
                            dx_2d.addmm_(dh_g, ag_c, alpha=s_g, beta=1.0)
                        else:
                            _fused_masked_add1_(dx_2d, torch.mm(dh_g, ag_c), mg, s_g / (1.0 - p_g))
                    if dh_u is not None:
                        if mu is None:
                            dx_2d.addmm_(dh_u, au_c, alpha=s_u, beta=1.0)
                        else:
                            _fused_masked_add1_(dx_2d, torch.mm(dh_u, au_c), mu, s_u / (1.0 - p_u))
            dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if no_dropout and dh_gu is not None and need_ag and need_au:
            da_gu = torch.mm(dh_gu.t(), xg)
            dag_r, dau_r = da_gu.split((rg, ru), dim=0)
            dag = dag_r.to(ag_dt).contiguous()
            dau = dau_r.to(au_dt).contiguous()
            if s_g != 1.0:
                dag.mul_(s_g)
                dau.mul_(s_u)
        elif use_philox:
            da_specs = []
            da_slots = []
            if need_ag and dh_g is not None:
                da_specs.append((dh_g, salts[0], p_g, s_g, ag_dt))
                da_slots.append("g")
            if need_au and dh_u is not None:
                da_specs.append((dh_u, salts[1], p_u, s_u, au_dt))
                da_slots.append("u")
            da_res = _philox_da_multi_chunked(xg, seed_t, da_specs)
            da_map = dict(zip(da_slots, da_res, strict=True))
            dag = da_map.get("g")
            dau = da_map.get("u")
        else:
            xu_eff = xg if no_dropout else xu
            dag = (torch.mm(dh_g.t(), xg).to(ag_dt).mul_(s_g)) if (need_ag and dh_g is not None) else None
            dau = (torch.mm(dh_u.t(), xu_eff).to(au_dt).mul_(s_u)) if (need_au and dh_u is not None) else None

        if stacked_h:
            hg, hu = h0.split((rg, ru), dim=-1)
        else:
            hg, hu = h0, h1
        dbg = (torch.mm(dy_g.t(), hg).to(bg_dt).mul_(s_g)) if need_bg else None
        dbu = (torch.mm(dy_u.t(), hu).to(bu_dt).mul_(s_u)) if need_bu else None
        return dx, None, None, dag, dbg, None, None, None, dau, dbu, None, None, None, None


def try_fused_muse_qkvg_lora(
    attn_mod: nn.Module, hidden_states: torch.Tensor, *, dy_all_slot: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Horizontally fuse ``q_proj``, ``k_proj``, ``v_proj`` (vanilla LoRA) and frozen ``gate_proj`` when eligible."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES or hasattr(hidden_states, "_local_tensor"):
        return None
    q_parts = _extract_fast_lora_parts(attn_mod.q_proj)
    k_parts = _extract_fast_lora_parts(attn_mod.k_proj)
    v_parts = _extract_fast_lora_parts(attn_mod.v_proj)
    gate_mod = attn_mod.gate_proj
    if q_parts is None or k_parts is None or v_parts is None or not _is_plain_frozen_linear(gate_mod):
        return None
    w_q, a_q, b_q, s_q, p_q = q_parts
    w_k, a_k, b_k, s_k, p_k = k_parts
    w_v, a_v, b_v, s_v, p_v = v_parts
    w_g = gate_mod.weight
    dt = hidden_states.dtype
    fp8_w = getattr(attn_mod, "_halo_fp8_w_qkvg", None)
    if isinstance(fp8_w, FrozenFP8Weight):
        if fp8_w.orig_dtype != dt:
            return None
        w_cat = fp8_w.data
    else:
        fp8_w = None
        if not (w_q.dtype == w_k.dtype == w_v.dtype == w_g.dtype == dt):
            return None
        w_cat = _get_fused_base_weight(attn_mod, "_halo_w_qkvg", (w_q, w_k, w_v, w_g))

    if dy_all_slot is not None:
        nq, nk, nv, ng = w_q.shape[0], w_k.shape[0], w_v.shape[0], w_g.shape[0]
        dy_all_slot["nq"] = nq
        dy_all_slot["nk"] = nk
        dy_all_slot["nv"] = nv
        dy_all_slot["ng"] = ng
        dy_all_slot["offset_g"] = nq + nk + nv
        dy_all_slot["total_cols"] = nq + nk + nv + ng
        dy_all_slot["dtype"] = dt
        dy_all_slot["buf"] = None

    salts = (
        get_philox_site_salt(attn_mod.q_proj, 0),
        get_philox_site_salt(attn_mod.k_proj, 1),
        get_philox_site_salt(attn_mod.v_proj, 2),
    )
    return _FusedMuseQKVG.apply(
        hidden_states,
        w_cat,
        w_q,
        a_q,
        b_q,
        s_q,
        p_q,
        w_k,
        a_k,
        b_k,
        s_k,
        p_k,
        w_v,
        a_v,
        b_v,
        s_v,
        p_v,
        w_g,
        salts,
        dy_all_slot,
        fp8_w,
    )


def try_fused_muse_gate_up_lora(mlp_mod: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Horizontally fuse ``gate_proj`` and ``up_proj`` (vanilla LoRA) into packed ``[..., 2*I]`` when eligible."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES or hasattr(hidden_states, "_local_tensor"):
        return None
    g_parts = _extract_fast_lora_parts(mlp_mod.gate_proj)
    u_parts = _extract_fast_lora_parts(mlp_mod.up_proj)
    if g_parts is None or u_parts is None:
        return None
    w_g, a_g, b_g, s_g, p_g = g_parts
    w_u, a_u, b_u, s_u, p_u = u_parts
    dt = hidden_states.dtype
    if w_g.shape[0] != w_u.shape[0]:
        return None
    fp8_w = getattr(mlp_mod, "_halo_fp8_w_gate_up", None)
    if isinstance(fp8_w, FrozenFP8Weight):
        if fp8_w.orig_dtype != dt:
            return None
        w_cat = fp8_w.data
    else:
        fp8_w = None
        if not (w_g.dtype == w_u.dtype == dt):
            return None
        w_cat = _get_fused_base_weight(mlp_mod, "_halo_w_gate_up", (w_g, w_u))

    salts = (
        get_philox_site_salt(mlp_mod.gate_proj, 0),
        get_philox_site_salt(mlp_mod.up_proj, 1),
    )
    return _FusedMuseGateUp.apply(
        hidden_states,
        w_cat,
        w_g,
        a_g,
        b_g,
        s_g,
        p_g,
        w_u,
        a_u,
        b_u,
        s_u,
        p_u,
        salts,
        fp8_w,
    )


def pack_muse_glimmer_lora_weights(model: nn.Module) -> int:
    """Pre-pack eligible Muse Glimmer attention (QKVG) and MLP (Gate+Up) frozen base weights into zero-copy views
    before step 1 so no transient packing allocation coincides with activation peak."""
    packed = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MuseGlimmerTextAttention":
            q_parts = _extract_fast_lora_parts(mod.q_proj)
            k_parts = _extract_fast_lora_parts(mod.k_proj)
            v_parts = _extract_fast_lora_parts(mod.v_proj)
            gate_mod = getattr(mod, "gate_proj", None)
            if (
                q_parts is not None
                and k_parts is not None
                and v_parts is not None
                and gate_mod is not None
                and _is_plain_frozen_linear(gate_mod)
            ):
                w_q, w_k, w_v, w_g = q_parts[0], k_parts[0], v_parts[0], gate_mod.weight
                if w_q.dtype == w_k.dtype == w_v.dtype == w_g.dtype and w_q.dtype in _SUPPORTED_DTYPES:
                    _get_fused_base_weight(mod, "_halo_w_qkvg", (w_q, w_k, w_v, w_g))
                    packed += 1
        elif cls_name == "MuseGlimmerTextMLP":
            g_parts = _extract_fast_lora_parts(mod.gate_proj)
            u_parts = _extract_fast_lora_parts(mod.up_proj)
            if g_parts is not None and u_parts is not None:
                w_g, w_u = g_parts[0], u_parts[0]
                if w_g.dtype == w_u.dtype and w_g.dtype in _SUPPORTED_DTYPES and w_g.shape[0] == w_u.shape[0]:
                    _get_fused_base_weight(mod, "_halo_w_gate_up", (w_g, w_u))
                    packed += 1
    if packed and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return packed
