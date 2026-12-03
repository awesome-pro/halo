"""Fused masked token-accuracy and online-softmax Shannon entropy over a logits plane.
Skips ignored positions without reading their logits row, reads active rows in one pass over arbitrary
non-contiguous ``[B, S, V]`` slices without copying, and emits zero host syncs."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, at_least_fp32, logit_chunk_rows

_BLOCK_V = 4096
_NUM_WARPS = 8
_STRIDE_SHIFT = 30
_STRIDE_LO_MASK = (1 << _STRIDE_SHIFT) - 1
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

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

if triton is not None:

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
                take_blk = (blk_max > m) | (best_idx < 0)
                if take_blk:
                    best_idx = tl.min(tl.where(col_mask & (x == blk_max), cols, vocab_size), axis=0).to(tl.int32)

                m_new = tl.maximum(m, blk_max)
                has_old = l_sum > 0.0
                delta_old = tl.where(has_old, m_new - m, 0.0)
                alpha = tl.where(has_old, tl.exp(-delta_old), 0.0)
                w = tl.where(col_mask, tl.where(x == -float("inf"), 0.0, tl.exp(x - m_new)), 0.0)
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
            f"masked_token_metrics expects labels shape {tuple(logits.shape[:-1])}, got {tuple(labels.shape)}."
        )
    if logits.ndim == 2:
        return 1, logits.shape[0], logits.shape[1]
    return logits.shape[0], logits.shape[1], logits.shape[2]


@torch.no_grad()
def masked_token_metrics_eager(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked fp32 PyTorch reference returning ``(correct_sum, entropy_sum, token_count)``."""
    batch, seq_len, vocab = _validate_inputs(logits, labels)
    device = logits.device
    n_rows = batch * seq_len
    if n_rows == 0 or vocab == 0:
        return (
            torch.zeros((), dtype=torch.int64, device=device),
            torch.zeros((), dtype=torch.float64, device=device),
            torch.zeros((), dtype=torch.int64, device=device),
        )
    flat_logits = logits.reshape(n_rows, vocab)
    flat_labels = labels.reshape(n_rows)
    chunk_rows = logit_chunk_rows(vocab)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    entropy = torch.zeros((), dtype=torch.float64, device=device)
    tokens = torch.zeros((), dtype=torch.int64, device=device)
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        y = flat_labels[start:end]
        mask = y != ignore_index
        tokens = tokens + mask.sum(dtype=torch.int64)
        x = at_least_fp32(flat_logits[start:end])
        preds = x.argmax(dim=-1)
        correct = correct + ((preds == y) & mask).sum(dtype=torch.int64)
        lse = torch.logsumexp(x, dim=-1)
        probs = F.softmax(x, dim=-1)
        row_ent = lse - (probs * x).sum(dim=-1)
        entropy = entropy + (row_ent * mask).sum(dtype=torch.float64)
    return correct, entropy, tokens


@torch.compiler.disable
@torch.no_grad()
def masked_token_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(correct_sum, entropy_sum, token_count)`` over active tokens without host syncs."""
    batch, seq_len, vocab = _validate_inputs(logits, labels)
    device = logits.device
    n_rows = batch * seq_len
    if n_rows == 0 or vocab == 0:
        return (
            torch.zeros((), dtype=torch.int64, device=device),
            torch.zeros((), dtype=torch.float64, device=device),
            torch.zeros((), dtype=torch.int64, device=device),
        )
    if (
        triton is None
        or not logits.is_cuda
        or not labels.is_cuda
        or hasattr(logits, "_local_tensor")
        or hasattr(labels, "_local_tensor")
        or logits.dtype not in _SUPPORTED_DTYPES
        or logits.stride(-1) != 1
    ):
        return masked_token_metrics_eager(logits, labels, ignore_index=ignore_index)

    logits_3d = logits.unsqueeze(0) if logits.ndim == 2 else logits
    labels_2d = labels.unsqueeze(0) if labels.ndim == 1 else labels
    stride_lb = logits_3d.stride(0)
    stride_ls = logits_3d.stride(1)
    stride_yb = labels_2d.stride(0)
    stride_ys = labels_2d.stride(1)

    correct_row = torch.empty((n_rows,), dtype=torch.int32, device=device)
    entropy_row = torch.empty((n_rows,), dtype=torch.float32, device=device)
    active_row = torch.empty((n_rows,), dtype=torch.int32, device=device)

    _token_metrics_kernel[(n_rows,)](
        logits_3d,
        labels_2d,
        correct_row,
        entropy_row,
        active_row,
        seq_len,
        vocab,
        stride_lb >> _STRIDE_SHIFT,
        stride_lb & _STRIDE_LO_MASK,
        stride_ls,
        stride_yb,
        stride_ys,
        ignore_index,
        BLOCK_V=_BLOCK_V,
        num_warps=_NUM_WARPS,
    )
    return (
        correct_row.sum(dtype=torch.int64),
        entropy_row.sum(dtype=torch.float64),
        active_row.sum(dtype=torch.int64),
    )


def warm_token_metrics_kernels(
    device: torch.device, dtypes: Iterable[torch.dtype] = (torch.bfloat16, torch.float32)
) -> None:
    """Pre-compile the token-metrics Triton binary for ``dtypes`` on ``device``."""
    if triton is None or device.type != "cuda":
        return
    labels = torch.zeros((1, 2), dtype=torch.int64, device=device)
    for dtype in dict.fromkeys(dtypes):
        if dtype not in _SUPPORTED_DTYPES:
            continue
        logits = torch.zeros((1, 2, 16), dtype=dtype, device=device)
        masked_token_metrics(logits, labels)
