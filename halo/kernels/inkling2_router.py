"""Fused Triton MoE sigmoid + bias + top-k + renormalize + scale router kernel for Inkling 2 / Inkling-2-Mini."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_MAX_EXPERTS = 256
_MAX_TOP_K = 16
_BWD_BLOCK_T = 64


@triton.jit(do_not_specialize=["n_rows", "num_experts", "scale", "eps"])
def _sigmoid_topk_renorm_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    raw_scores_ptr,
    inv_sum_ptr,
    n_rows,
    num_experts,
    scale,
    eps,
    HAS_BIAS: tl.constexpr,
    NORM_PROB: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < num_experts

    x = tl.load(logits_ptr + row * num_experts + e_offs, mask=e_mask, other=0.0).to(tl.float32)
    scores = tl.sigmoid(x)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
        sel = tl.where(e_mask, scores + bias, -float("inf"))
    else:
        sel = tl.where(e_mask, scores, -float("inf"))

    rem = sel
    sum_w = tl.zeros((), dtype=tl.float32)
    base_k = row * TOP_K
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(rem, axis=0)
        is_idx = e_offs == idx
        val = tl.sum(tl.where(is_idx, scores, 0.0), axis=0)
        rem = tl.where(is_idx, -float("inf"), rem)
        sum_w = sum_w + val
        tl.store(indices_ptr + base_k + k, idx.to(tl.int64))
        tl.store(raw_scores_ptr + base_k + k, val)

    inv_sum = 1.0 / (sum_w + eps) if NORM_PROB else 1.0
    tl.store(inv_sum_ptr + row, inv_sum)
    factor = scale * inv_sum
    for k in tl.static_range(TOP_K):
        val = tl.load(raw_scores_ptr + base_k + k)
        tl.store(weights_ptr + base_k + k, val * factor)


@triton.jit(do_not_specialize=["n_rows", "num_experts", "scale"])
def _sigmoid_topk_renorm_bwd_kernel(
    grad_w_ptr,
    indices_ptr,
    raw_scores_ptr,
    inv_sum_ptr,
    dlogits_ptr,
    n_rows,
    num_experts,
    scale,
    NORM_PROB: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    r_mask = rows < n_rows
    rows64 = rows.to(tl.int64)

    inv_sum = tl.load(inv_sum_ptr + rows64, mask=r_mask, other=0.0)
    factor = scale * inv_sum

    if NORM_PROB:
        dot = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            gw = tl.load(grad_w_ptr + rows64 * TOP_K + k, mask=r_mask, other=0.0).to(tl.float32)
            s = tl.load(raw_scores_ptr + rows64 * TOP_K + k, mask=r_mask, other=0.0)
            dot = dot + gw * (s * factor)
    else:
        dot = tl.zeros((BLOCK_T,), dtype=tl.float32)

    for k in tl.static_range(TOP_K):
        idx = tl.load(indices_ptr + rows64 * TOP_K + k, mask=r_mask, other=0).to(tl.int64)
        gw = tl.load(grad_w_ptr + rows64 * TOP_K + k, mask=r_mask, other=0.0).to(tl.float32)
        s = tl.load(raw_scores_ptr + rows64 * TOP_K + k, mask=r_mask, other=0.0)
        ds = (scale * gw - dot) * inv_sum if NORM_PROB else (scale * gw)
        dl = ds * s * (1.0 - s)
        tl.store(dlogits_ptr + rows64 * num_experts + idx, dl, mask=r_mask)


class _FusedSigmoidTopKRenorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_prob: bool,
        scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = logits.contiguous()
        b = bias.contiguous() if bias is not None else None
        n_rows, num_experts = x.shape
        device = x.device
        block_e = max(16, triton.next_power_of_2(num_experts))

        indices = torch.empty((n_rows, top_k), dtype=torch.int64, device=device)
        weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        raw_scores = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        inv_sum = torch.empty((n_rows,), dtype=torch.float32, device=device)
        dummy = torch.empty((1,), dtype=torch.float32, device=device)

        _sigmoid_topk_renorm_fwd_kernel[(n_rows,)](
            x,
            b if b is not None else dummy,
            indices,
            weights,
            raw_scores,
            inv_sum,
            n_rows,
            num_experts,
            float(scale),
            float(eps),
            HAS_BIAS=b is not None,
            NORM_PROB=norm_prob,
            TOP_K=top_k,
            BLOCK_E=block_e,
            num_warps=2 if block_e <= 128 else 4,
        )
        ctx.save_for_backward(indices, raw_scores, inv_sum)
        ctx.meta = (n_rows, num_experts, top_k, norm_prob, float(scale), x.dtype)
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_indices, grad_weights: torch.Tensor | None):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        indices, raw_scores, inv_sum = ctx.saved_tensors
        n_rows, num_experts, top_k, norm_prob, scale, logits_dtype = ctx.meta
        gw = grad_weights.contiguous()
        dlogits = torch.zeros((n_rows, num_experts), dtype=torch.float32, device=gw.device)
        _sigmoid_topk_renorm_bwd_kernel[(triton.cdiv(n_rows, _BWD_BLOCK_T),)](
            gw,
            indices,
            raw_scores,
            inv_sum,
            dlogits,
            n_rows,
            num_experts,
            scale,
            NORM_PROB=norm_prob,
            TOP_K=top_k,
            BLOCK_T=_BWD_BLOCK_T,
            num_warps=4,
        )
        return dlogits.to(logits_dtype), None, None, None, None, None


def can_use_fused_sigmoid_topk_renorm(logits: torch.Tensor, top_k: int) -> bool:
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.dtype == torch.float32
        and logits.shape[0] > 0
        and 1 <= top_k <= min(_MAX_TOP_K, logits.shape[1])
        and logits.shape[1] <= _MAX_EXPERTS
    )


@torch.compiler.disable
def fused_sigmoid_topk_renorm(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_prob: bool = True,
    scale: float = 1.0,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel ``sigmoid + selection bias + top-k + renormalize + scale`` routing with sparse backward."""
    return _FusedSigmoidTopKRenorm.apply(logits, bias, top_k, norm_prob, scale, eps)


def warm_inkling2_router_kernels(device: torch.device, specs: set[tuple[int, int, bool, bool]]) -> None:
    """Pre-compile router kernels at load time. Each spec is ``(num_experts, top_k, has_bias, norm_prob)``."""
    if device.type != "cuda":
        return
    for num_experts, top_k, has_bias, norm_prob in sorted(specs):
        if not (1 <= top_k <= min(_MAX_TOP_K, num_experts) and num_experts <= _MAX_EXPERTS):
            continue
        logits = torch.zeros((4, num_experts), dtype=torch.float32, device=device, requires_grad=True)
        bias = torch.zeros((num_experts,), dtype=torch.float32, device=device) if has_bias else None
        _, weights = fused_sigmoid_topk_renorm(logits, bias, top_k=top_k, norm_prob=norm_prob, scale=1.0)
        torch.autograd.grad(weights.sum(), logits)
