"""Coalesced 16-bit interleave kernel for GPT-OSS ``[g0, u0, g1, u1, ...]`` expert tensors. Packs two contiguous 16-bit
inputs into one 32-bit coalesced store per pair, avoiding two strided-2 writes on HBM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 4096


@triton.jit(do_not_specialize=["n_elements"])
def _interleave_u16_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # Load as int16 (universal across Triton versions) and mask low 16 bits to avoid sign extension before packing.
    g = tl.load(gate_ptr + offs, mask=mask, other=0).to(tl.int32) & 0xFFFF
    u = tl.load(up_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.store(out_ptr + offs, g | (u << 16), mask=mask)


def interleave_u16_triton(gate: torch.Tensor, up: torch.Tensor, out: torch.Tensor) -> None:
    """Interleave contiguous 16-bit CUDA tensors ``gate`` and ``up`` directly into 4-byte-aligned ``out``."""
    n_elements = gate.numel()
    if n_elements == 0:
        return
    grid = (triton.cdiv(n_elements, _BLOCK_SIZE),)
    _interleave_u16_kernel[grid](
        gate.view(torch.int16).view(-1),
        up.view(torch.int16).view(-1),
        out.view(-1).view(torch.int32),
        n_elements,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=8,
    )
