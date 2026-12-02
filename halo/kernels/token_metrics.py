"""Fused masked token-accuracy and online-softmax Shannon entropy over a logits plane.
Skips ignored positions (``ignore_index``) without reading their logits row, reads active rows in one pass over
arbitrary non-contiguous ``[B, S, V]`` slices without copying, and emits zero host syncs."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, at_least_fp32, logit_chunk_rows

# 16 KiB per fp32 load wave (4096 elements, 8 warps = 16 elements/thread): coalesced with zero register spill.
_BLOCK_V = 4096
_NUM_WARPS = 8
# Split 60-bit batch strides into two 30-bit i32 halves so large planes (>2**31 elements) never flip the kernel's
# Triton signature from i32 to i64 and recompile mid-run.
_STRIDE_SHIFT = 30
_STRIDE_LO_MASK = (1 << _STRIDE_SHIFT) - 1
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# Every shape/stride/label argument varies across steps and models; leaving them unspecialized keeps one compiled
# binary per logits dtype.
_RUNTIME_ARGS = (
    "seq_len",
    "vocab_size",
    "stride_lb_hi",
    "stride_lb_lo",
    "stride_ls",
    "stride_yb",
    "stride_ys",
    "ignore_index",
)


@triton.jit(
    do_not_specialize=list(_RUNTIME_ARGS),
    do_not_specialize_on_alignment=["logits_ptr", "labels_ptr"],
)
def _token_metrics_kernel(
    logits_ptr,
    labels_ptr,
    correct_ptr,
    entropy_ptr,
    active_ptr,
    seq_len,
    vocab_size,
    stride_lb_hi,
    stride_lb_lo,
    stride_ls,
    stride_yb,
    stride_ys,
    ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch_idx = row // seq_len
    seq_idx = row % seq_len
    label = tl.load(labels_ptr + batch_idx * stride_yb + seq_idx * stride_ys).to(tl.int64)
    if label == ignore_index:
        tl.store(correct_ptr + row, tl.zeros((), dtype=tl.int32))
        tl.store(entropy_ptr + row, tl.zeros((), dtype=tl.float32))
        tl.store(active_ptr + row, tl.zeros((), dtype=tl.int32))
    else:
        zero64 = tl.zeros((), dtype=tl.int64)
        stride_lb = ((zero64 + stride_lb_hi) << 30) | (zero64 + stride_lb_lo)
        row_ptr = logits_ptr + batch_idx * stride_lb + seq_idx * stride_ls
        m = tl.full((), -float("inf"), dtype=tl.float32)
        l_sum = tl.zeros((), dtype=tl.float32)
        e_sum = tl.zeros((), dtype=tl.float32)
        best_idx = tl.full((), -1, dtype=tl.int32)
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            col_mask = cols < vocab_size
            x = tl.load(row_ptr + cols, mask=col_mask, other=-float("inf")).to(tl.float32)
            blk_max = tl.max(x, axis=0)
            # First-index tie breaking matches torch.argmax: update only on a strictly greater max (or the first tile).
            take_blk = (blk_max > m) | (best_idx < 0)
            if take_blk:
                best_idx = tl.min(tl.where(col_mask & (x == blk_max), cols, vocab_size), axis=0).to(tl.int32)

            m_new = tl.maximum(m, blk_max)
            has_old = l_sum > 0.0
            delta_old = tl.where(has_old, m_new - m, 0.0)
            alpha = tl.where(has_old, tl.exp(-delta_old), 0.0)
            # Guard x == -inf so -inf - (-inf) never turns into NaN while genuine NaN logits still propagate.
            w = tl.where(col_mask, tl.where(x == -float("inf"), 0.0, tl.exp(x - m_new)), 0.0)
            # Shift-invariant entropy accumulator: e = sum exp(x - m) * (m - x) >= 0, so H = log(l) + e / l.
            e_term = tl.where(w > 0.0, w * (m_new - x), 0.0)
            e_scaled = tl.where(alpha > 0.0, (e_sum + l_sum * delta_old) * alpha, 0.0)
            e_sum = e_scaled + tl.sum(e_term, axis=0)
            l_sum = l_sum * alpha + tl.sum(w, axis=0)
            m = m_new

        is_correct = (best_idx.to(tl.int64) == label).to(tl.int32)
        entropy = tl.log(l_sum) + e_sum / l_sum
        tl.store(correct_ptr + row, is_correct)
        tl.store(entropy_ptr + row, entropy)
        tl.store(active_ptr + row, tl.full((), 1, dtype=tl.int32))


def _validate_inputs(logits: torch.Tensor, labels: torch.Tensor) -> tuple[int, int, int]:
    if logits.ndim not in (2, 3):
        raise ValueError(f"masked_token_metrics expects 2D or 3D logits, got shape {tuple(logits.shape)}.")
    if labels.shape != logits.shape[:-1]:
        raise ValueError(
            f"masked_token_metrics requires labels {tuple(labels.shape)} to match logits leading dims "
            f"{tuple(logits.shape[:-1])}."
        )
    if logits.ndim == 2:
        return 1, logits.shape[0], logits.shape[1]
    return logits.shape[0], logits.shape[1], logits.shape[2]


def masked_token_metrics_eager(
    logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = LABEL_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked fp32 PyTorch reference for CPU or unsupported dtypes: ``(correct_sum, entropy_sum, token_count)``.
    Issues no host sync and iterates over batch rows so non-contiguous ``[B, S-1, V]`` slices are not copied whole."""
    batch_size, seq_len, vocab_size = _validate_inputs(logits, labels)
    if batch_size * seq_len == 0 or vocab_size == 0:
        return (
            logits.new_zeros((), dtype=torch.int64),
            logits.new_zeros((), dtype=torch.float64),
            logits.new_zeros((), dtype=torch.int64),
        )
    mask = labels != ignore_index
    tokens = mask.sum(dtype=torch.int64)
    correct = ((logits.argmax(dim=-1) == labels) & mask).sum(dtype=torch.int64)
    chunk_rows = logit_chunk_rows(vocab_size)
    entropy_total = logits.new_zeros((), dtype=torch.float64)
    rows = ((logits, mask),) if logits.ndim == 2 else zip(logits, mask, strict=True)
    for row_logits, row_mask in rows:
        for chunk_logits, chunk_mask in zip(
            row_logits.split(chunk_rows, dim=0), row_mask.split(chunk_rows, dim=0), strict=True
        ):
            logps = F.log_softmax(at_least_fp32(chunk_logits), dim=-1)
            row_entropy = -(torch.exp(logps) * logps).sum(dim=-1)
            entropy_total = entropy_total + torch.where(chunk_mask, row_entropy, 0.0).sum(dtype=torch.float64)
    return correct, entropy_total, tokens


def _masked_token_metrics_triton(
    logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = LABEL_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len, vocab_size = _validate_inputs(logits, labels)
    n_rows = batch_size * seq_len
    if n_rows == 0 or vocab_size == 0:
        return (
            logits.new_zeros((), dtype=torch.int64),
            logits.new_zeros((), dtype=torch.float64),
            logits.new_zeros((), dtype=torch.int64),
        )
    if labels.dtype != torch.int64:
        labels = labels.to(torch.int64)
    if logits.ndim == 2:
        stride_lb, stride_ls = 0, logits.stride(0)
        stride_yb, stride_ys = 0, labels.stride(0)
    else:
        stride_lb, stride_ls = logits.stride(0), logits.stride(1)
        stride_yb, stride_ys = labels.stride(0), labels.stride(1)
    if (
        logits.stride(-1) != 1
        or stride_lb < 0
        or stride_lb >= (1 << 60)
        or stride_ls < 0
        or stride_ls >= (1 << 31)
        or stride_yb < 0
        or stride_ys < 0
        or stride_yb >= (1 << 31)
        or stride_ys >= (1 << 31)
    ):
        logits = logits.contiguous()
        labels = labels.contiguous()
        if logits.ndim == 2:
            stride_lb, stride_ls = 0, logits.stride(0)
            stride_yb, stride_ys = 0, labels.stride(0)
        else:
            stride_lb, stride_ls = logits.stride(0), logits.stride(1)
            stride_yb, stride_ys = labels.stride(0), labels.stride(1)

    correct = torch.empty((n_rows,), dtype=torch.int32, device=logits.device)
    entropy = torch.empty((n_rows,), dtype=torch.float32, device=logits.device)
    active = torch.empty((n_rows,), dtype=torch.int32, device=logits.device)
    _token_metrics_kernel[(n_rows,)](
        logits,
        labels,
        correct,
        entropy,
        active,
        seq_len,
        vocab_size,
        stride_lb >> _STRIDE_SHIFT,
        stride_lb & _STRIDE_LO_MASK,
        stride_ls,
        stride_yb,
        stride_ys,
        ignore_index,
        BLOCK_V=_BLOCK_V,
        num_warps=_NUM_WARPS,
    )
    return correct.sum(dtype=torch.int64), entropy.sum(dtype=torch.float64), active.sum(dtype=torch.int64)


def masked_token_metrics(
    logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int = LABEL_IGNORE_INDEX
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(correct_sum, entropy_sum, token_count)`` over positions with ``labels != ignore_index``, with zero host
    syncs. Runs the single-pass Triton kernel on CUDA for fp16/bf16/fp32, else the eager PyTorch reference."""
    if logits.is_cuda and labels.is_cuda and logits.dtype in _SUPPORTED_DTYPES:
        return _masked_token_metrics_triton(logits, labels, ignore_index=ignore_index)
    return masked_token_metrics_eager(logits, labels, ignore_index=ignore_index)


@torch.no_grad()
def warm_token_metrics_kernels(
    device: torch.device,
    dtypes: Iterable[torch.dtype] = (torch.float32, torch.bfloat16),
) -> None:
    """Pre-compile the token-metrics Triton kernel for each supported CUDA dtype in ``dtypes`` so no step compiles
    it mid-run. No-op off CUDA."""
    if device.type != "cuda":
        return
    labels = torch.zeros((1, 1), dtype=torch.int64, device=device)
    for dtype in dict.fromkeys(dtypes):
        if dtype not in _SUPPORTED_DTYPES:
            continue
        logits = torch.zeros((1, 1, 16), dtype=dtype, device=device)
        masked_token_metrics(logits, labels)
