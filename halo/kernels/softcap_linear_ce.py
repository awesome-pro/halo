"""Fused chunked scaled+softcapped linear cross-entropy with exact masked token accuracy and Shannon entropy.
Eliminates full ``[B, S, V]`` logit materialization and skips masked completion-only tokens outside CUDA graphs."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as _libdevice_tanh
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _libdevice_tanh = None

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.token_metrics import masked_token_metrics_eager

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DEFAULT_CHUNK_SIZE = 2048
_LARGE_CHUNK_SIZE = 4096
_COMPACT_MIN_ROWS = 256
_BLOCK_V = 4096
_NUM_WARPS = 8


def resolve_adaptive_chunk_size(
    chunk_size: int | None,
    n_rows: int,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> int:
    """Pick ``4096`` chunk size when VRAM headroom comfortably exceeds 4x the chunk logit buffer (and >= 6 GiB),
    falling back cleanly to ``2048`` when memory is tighter or inside CUDA Graph capture."""
    if chunk_size is not None:
        return max(1, int(chunk_size))
    if device.type == "cuda" and n_rows > _DEFAULT_CHUNK_SIZE and not torch.cuda.is_current_stream_capturing():
        try:
            total_mem = torch.cuda.get_device_properties(device).total_memory
            alloc = torch.cuda.memory_allocated(device)
            elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
            buf_large = _LARGE_CHUNK_SIZE * vocab_size * elem_bytes
            if (total_mem - alloc) >= max(4 * buf_large, 6 * 1024**3):
                return _LARGE_CHUNK_SIZE
        except Exception:
            pass
    return _DEFAULT_CHUNK_SIZE

_KERNEL_RUNTIME_ARGS = (
    "logit_scale",
    "softcap",
    "inv_eff_cap",
    "ignore_index",
)

if triton is not None:

    @triton.jit(do_not_specialize=list(_KERNEL_RUNTIME_ARGS))
    def _softcap_ce_metrics_kernel(
        logits_ptr,
        labels_ptr,
        loss_ptr,
        correct_ptr,
        entropy_ptr,
        active_ptr,
        vocab_size,
        stride_r,
        logit_scale,
        softcap,
        inv_eff_cap,
        ignore_index,
        HAS_SOFTCAP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Per-row fused scale + softcap + CE + exact first-index argmax + online-softmax Shannon entropy.
        Overwrites ``logits_ptr[row, :]`` in place with unscaled ``d_raw`` when ``COMPUTE_GRAD`` is True."""
        row = tl.program_id(0).to(tl.int64)
        label = tl.load(labels_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_r

        if label == ignore_index:
            tl.store(loss_ptr + row, tl.zeros((), dtype=tl.float32))
            tl.store(correct_ptr + row, tl.zeros((), dtype=tl.int32))
            tl.store(entropy_ptr + row, tl.zeros((), dtype=tl.float32))
            tl.store(active_ptr + row, tl.zeros((), dtype=tl.int32))
            if COMPUTE_GRAD:
                zero_tile = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
                for v_start in range(0, vocab_size, BLOCK_V):
                    cols = v_start + tl.arange(0, BLOCK_V)
                    tl.store(row_ptr + cols, zero_tile, mask=cols < vocab_size)
        else:
            valid_target = (label >= 0) & (label < vocab_size)
            raw_t = tl.load(row_ptr + tl.where(valid_target, label, 0), mask=valid_target, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                target_x = _libdevice_tanh(raw_t * inv_eff_cap) * softcap
            else:
                target_x = raw_t * logit_scale

            m = tl.full((), -float("inf"), dtype=tl.float32)
            l_sum = tl.zeros((), dtype=tl.float32)
            e_sum = tl.zeros((), dtype=tl.float32)
            best_idx = tl.full((), -1, dtype=tl.int32)

            for v_start in range(0, vocab_size, BLOCK_V):
                cols = v_start + tl.arange(0, BLOCK_V)
                col_mask = cols < vocab_size
                raw_v = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    x = tl.where(col_mask, _libdevice_tanh(raw_v * inv_eff_cap) * softcap, -float("inf"))
                else:
                    x = tl.where(col_mask, raw_v * logit_scale, -float("inf"))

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

            log_l = tl.log(l_sum)
            ce = (m + log_l) - target_x
            entropy = log_l + e_sum / l_sum
            is_correct = (best_idx.to(tl.int64) == label).to(tl.int32)

            tl.store(loss_ptr + row, ce)
            tl.store(correct_ptr + row, is_correct)
            tl.store(entropy_ptr + row, entropy)
            tl.store(active_ptr + row, tl.full((), 1, dtype=tl.int32))

            if COMPUTE_GRAD:
                inv_l = 1.0 / l_sum
                for v_start in range(0, vocab_size, BLOCK_V):
                    cols = v_start + tl.arange(0, BLOCK_V)
                    col_mask = cols < vocab_size
                    raw_v = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        t = _libdevice_tanh(raw_v * inv_eff_cap)
                        x = t * softcap
                        p = tl.where(col_mask, tl.exp(x - m) * inv_l, 0.0)
                        d_x = p - tl.where(cols.to(tl.int64) == label, 1.0, 0.0)
                        d_raw = d_x * (logit_scale * (1.0 - t * t))
                    else:
                        x = raw_v * logit_scale
                        p = tl.where(col_mask, tl.exp(x - m) * inv_l, 0.0)
                        d_x = p - tl.where(cols.to(tl.int64) == label, 1.0, 0.0)
                        d_raw = d_x * logit_scale
                    tl.store(row_ptr + cols, d_raw.to(logits_ptr.dtype.element_ty), mask=col_mask)


def _compute_inv_denom(
    token_count: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | None,
    device: torch.device,
) -> torch.Tensor:
    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom = num_items_in_batch.to(device=device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)
        return torch.where(denom > 0.0, 1.0 / denom.clamp(min=1.0), torch.zeros((), device=device, dtype=torch.float32))
    denom = token_count.to(torch.float32)
    return torch.where(
        token_count > 0, 1.0 / denom.clamp(min=1.0), torch.zeros((), device=device, dtype=torch.float32)
    )


def _run_chunked_triton(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets_1d: torch.Tensor,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | None,
    chunk_size: int | None,
    *,
    need_dh: bool,
    need_dw: bool,
    need_db: bool,
    precomputed_active_idx: torch.Tensor | None = None,
    d_h_out: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
]:
    n_rows, hidden_dim = hidden_2d.shape
    vocab_size, _ = weight.shape
    device = hidden_2d.device
    w_dtype = weight.dtype
    compute_grad = need_dh or need_dw or need_db
    scale_val = 1.0 if logit_scale is None else float(logit_scale)
    has_softcap = softcap is not None and softcap > 0.0
    cap_val = float(softcap) if has_softcap else 0.0
    inv_eff_cap = (scale_val / cap_val) if has_softcap else 0.0

    # Outside CUDA graph capture, compact away ignored rows (train_on_completions_only masks ~50% of tokens)
    # so we skip lm_head forward + backward GEMMs entirely for masked prompt positions.
    active_idx: torch.Tensor | None = None
    work_rows = n_rows
    if precomputed_active_idx is not None and not torch.cuda.is_current_stream_capturing():
        n_active = precomputed_active_idx.numel()
        if n_active == 0:
            zero_f = torch.zeros((), dtype=torch.float32, device=device)
            zero_i = torch.zeros((), dtype=torch.int64, device=device)
            zero_d = torch.zeros((), dtype=torch.float64, device=device)
            if need_dh:
                if d_h_out is not None:
                    d_h_out.zero_()
                    d_h_zero = d_h_out
                else:
                    d_h_zero = torch.zeros_like(hidden_2d)
            else:
                d_h_zero = None
            d_w_zero = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
            d_b_zero = torch.zeros_like(bias, dtype=torch.float32) if need_db else None
            return zero_f, zero_i, zero_d, zero_i, d_h_zero, d_w_zero, d_b_zero, zero_f
        if n_active < n_rows:
            active_idx = precomputed_active_idx
            work_rows = n_active
    elif n_rows >= _COMPACT_MIN_ROWS and not torch.cuda.is_current_stream_capturing():
        candidate = (targets_1d != ignore_index).nonzero(as_tuple=False).squeeze(-1)
        n_active = candidate.numel()
        if n_active == 0:
            zero_f = torch.zeros((), dtype=torch.float32, device=device)
            zero_i = torch.zeros((), dtype=torch.int64, device=device)
            zero_d = torch.zeros((), dtype=torch.float64, device=device)
            if need_dh:
                if d_h_out is not None:
                    d_h_out.zero_()
                    d_h_zero = d_h_out
                else:
                    d_h_zero = torch.zeros_like(hidden_2d)
            else:
                d_h_zero = None
            d_w_zero = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
            d_b_zero = torch.zeros_like(bias, dtype=torch.float32) if need_db else None
            return zero_f, zero_i, zero_d, zero_i, d_h_zero, d_w_zero, d_b_zero, zero_f
        if n_active < n_rows:
            active_idx = candidate
            work_rows = n_active

    if need_dh:
        if d_h_out is not None:
            d_h = d_h_out
            if active_idx is not None:
                d_h.zero_()
        else:
            d_h = torch.zeros_like(hidden_2d) if active_idx is not None else torch.empty_like(hidden_2d)
    else:
        d_h = None
    d_w = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
    d_b = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

    row_loss = torch.empty((work_rows,), dtype=torch.float32, device=device)
    row_correct = torch.empty((work_rows,), dtype=torch.int32, device=device)
    row_entropy = torch.empty((work_rows,), dtype=torch.float32, device=device)
    row_active = torch.empty((work_rows,), dtype=torch.int32, device=device)

    resolved_chunk = resolve_adaptive_chunk_size(chunk_size, work_rows, vocab_size, w_dtype, device)
    eff_chunk = min(max(1, resolved_chunk), work_rows)
    logits_buf = torch.empty((eff_chunk, vocab_size), dtype=w_dtype, device=device)
    dh_chunk_buf = (
        torch.empty((eff_chunk, hidden_dim), dtype=w_dtype, device=device)
        if (need_dh and active_idx is not None)
        else None
    )
    weight_t = weight.t()
    bias_w = bias.to(w_dtype) if (bias is not None and bias.dtype != w_dtype) else bias

    for start in range(0, work_rows, eff_chunk):
        end = min(start + eff_chunk, work_rows)
        c = end - start
        buf = logits_buf[:c]
        if active_idx is not None:
            idx_c = active_idx[start:end]
            h_c = hidden_2d.index_select(0, idx_c)
            y_c = targets_1d.index_select(0, idx_c)
        else:
            idx_c = None
            h_c = hidden_2d[start:end]
            y_c = targets_1d[start:end]
        h_w = h_c if h_c.dtype == w_dtype else h_c.to(w_dtype)

        if bias_w is not None:
            torch.addmm(bias_w, h_w, weight_t, out=buf)
        else:
            torch.mm(h_w, weight_t, out=buf)

        _softcap_ce_metrics_kernel[(c,)](
            buf,
            y_c,
            row_loss[start:end],
            row_correct[start:end],
            row_entropy[start:end],
            row_active[start:end],
            vocab_size,
            buf.stride(0),
            scale_val,
            cap_val,
            inv_eff_cap,
            ignore_index,
            HAS_SOFTCAP=has_softcap,
            COMPUTE_GRAD=compute_grad,
            BLOCK_V=_BLOCK_V,
            num_warps=_NUM_WARPS,
        )

        if need_dh:
            if idx_c is not None:
                dh_c = dh_chunk_buf[:c]
                torch.mm(buf, weight, out=dh_c)
                d_h.index_copy_(0, idx_c, dh_c if d_h.dtype == w_dtype else dh_c.to(d_h.dtype))
            elif d_h.dtype == w_dtype:
                torch.mm(buf, weight, out=d_h[start:end])
            else:
                d_h[start:end].copy_(torch.mm(buf, weight))
        if need_dw:
            d_w.add_(torch.mm(buf.t(), h_w).float())
        if need_db:
            d_b.add_(buf.float().sum(dim=0))

    del logits_buf, dh_chunk_buf

    loss_sum = row_loss.sum(dtype=torch.float32)
    correct_sum = row_correct.sum(dtype=torch.int64)
    entropy_sum = row_entropy.sum(dtype=torch.float64)
    token_count = row_active.sum(dtype=torch.int64)
    inv_denom = _compute_inv_denom(token_count, num_items_in_batch, device)
    loss = loss_sum * inv_denom
    return loss, correct_sum, entropy_sum, token_count, d_h, d_w, d_b, inv_denom


class _FusedSoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | None,
        chunk_size: int | None,
        precomputed_active_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = (bias is not None) and ctx.needs_input_grad[2]

        loss, correct_sum, entropy_sum, token_count, d_h, d_w, d_b, inv_denom = _run_chunked_triton(
            hidden_2d,
            weight,
            bias,
            targets_1d,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            chunk_size,
            need_dh=need_dh,
            need_dw=need_dw,
            need_db=need_db,
            precomputed_active_idx=precomputed_active_idx,
        )

        ctx.save_for_backward(
            d_h if d_h is not None else hidden_2d.new_empty(0),
            d_w if d_w is not None else weight.new_empty(0),
            d_b if d_b is not None else hidden_2d.new_empty(0),
            inv_denom,
        )
        ctx.flags = (need_dh, need_dw, need_db)
        ctx.dtypes = (weight.dtype, bias.dtype if bias is not None else weight.dtype)
        ctx.mark_non_differentiable(correct_sum, entropy_sum, token_count)
        ctx.set_materialize_grads(False)
        return loss, correct_sum, entropy_sum, token_count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, *_unused):
        if grad_loss is None:
            return None, None, None, None, None, None, None, None, None, None
        d_h, d_w, d_b, inv_denom = ctx.saved_tensors
        need_dh, need_dw, need_db = ctx.flags
        w_dtype, b_dtype = ctx.dtypes
        scale = grad_loss.float() * inv_denom
        grad_h = d_h.mul_(scale) if need_dh else None
        grad_w = (d_w * scale).to(w_dtype) if need_dw else None
        grad_b = (d_b * scale).to(b_dtype) if need_db else None
        return grad_h, grad_w, grad_b, None, None, None, None, None, None, None


def _shift_inputs(
    hidden_states: torch.Tensor, labels: torch.Tensor, shift: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if not shift:
        return hidden_states, labels
    if hidden_states.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            f"shift=True expects 3D hidden_states and 2D labels, got {tuple(hidden_states.shape)} and "
            f"{tuple(labels.shape)}."
        )
    offset = hidden_states.shape[1] - labels.shape[1]
    if offset < 0:
        raise ValueError(
            f"hidden_states seq_len ({hidden_states.shape[1]}) is shorter than labels ({labels.shape[1]})."
        )
    return hidden_states[:, offset:-1, :], labels[:, 1:]


def fused_softcap_linear_ce_eager(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | None = None,
    shift: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32 PyTorch reference returning ``(loss, correct_sum, entropy_sum, token_count)``."""
    h_eff, y_eff = _shift_inputs(hidden_states, labels, shift)
    n_rows = y_eff.numel()
    if n_rows == 0:
        zero_loss = (hidden_states.sum() * 0.0).float()
        return (
            zero_loss,
            hidden_states.new_zeros((), dtype=torch.int64),
            hidden_states.new_zeros((), dtype=torch.float64),
            hidden_states.new_zeros((), dtype=torch.int64),
        )
    h_w = h_eff if h_eff.dtype == weight.dtype else h_eff.to(weight.dtype)
    bias_w = bias.to(weight.dtype) if (bias is not None and bias.dtype != weight.dtype) else bias
    raw = F.linear(h_w, weight, bias_w).float()
    if logit_scale is not None:
        raw = raw * float(logit_scale)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(raw / float(softcap)) * float(softcap)
    else:
        logits = raw
    flat_logits = logits.reshape(n_rows, -1)
    flat_targets = y_eff.reshape(n_rows).to(torch.int64)
    loss_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=ignore_index, reduction="sum")
    with torch.no_grad():
        correct_sum, entropy_sum, token_count = masked_token_metrics_eager(
            flat_logits, flat_targets, ignore_index=ignore_index
        )
    inv_denom = _compute_inv_denom(token_count, num_items_in_batch, hidden_states.device)
    loss = loss_sum * inv_denom
    return loss, correct_sum, entropy_sum, token_count


@torch.compiler.disable
def fused_softcap_linear_ce(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | None = None,
    shift: bool = True,
    chunk_size: int | None = None,
    precomputed_active_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked ``lm_head`` GEMM + fp32 logit scale + softcap + CE + exact token accuracy and Shannon entropy."""
    if not (
        triton is not None
        and hidden_states.is_cuda
        and weight.is_cuda
        and labels.is_cuda
        and not hasattr(hidden_states, "_local_tensor")
        and not hasattr(weight, "_local_tensor")
        and not hasattr(labels, "_local_tensor")
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and (bias is None or (bias.is_cuda and not hasattr(bias, "_local_tensor") and bias.dtype in _SUPPORTED_DTYPES))
        and weight.ndim == 2
        and weight.shape[0] > 0
    ):
        return fused_softcap_linear_ce_eager(
            hidden_states,
            weight,
            labels,
            bias=bias,
            logit_scale=logit_scale,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            shift=shift,
        )

    h_eff, y_eff = _shift_inputs(hidden_states, labels, shift)
    n_rows = y_eff.numel()
    if n_rows == 0:
        zero_loss = (hidden_states.sum() * 0.0).float()
        return (
            zero_loss,
            hidden_states.new_zeros((), dtype=torch.int64),
            hidden_states.new_zeros((), dtype=torch.float64),
            hidden_states.new_zeros((), dtype=torch.int64),
        )

    hidden_2d = h_eff.reshape(n_rows, h_eff.shape[-1]).contiguous()
    targets_1d = y_eff.reshape(n_rows).to(torch.int64).contiguous()
    needs_grad = torch.is_grad_enabled() and (
        hidden_2d.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if needs_grad:
        return _FusedSoftcapLinearCE.apply(
            hidden_2d,
            weight,
            bias,
            targets_1d,
            logit_scale,
            softcap,
            ignore_index,
            num_items_in_batch,
            chunk_size,
            precomputed_active_idx,
        )
    loss, correct_sum, entropy_sum, token_count, *_ = _run_chunked_triton(
        hidden_2d,
        weight,
        bias,
        targets_1d,
        logit_scale,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        need_dh=False,
        need_dw=False,
        need_db=False,
        precomputed_active_idx=precomputed_active_idx,
    )
    return loss, correct_sum, entropy_sum, token_count


@torch.no_grad()
def fused_softcap_linear_ce_direct_bwd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    out_dh: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | None = None,
    shift: bool = True,
    chunk_size: int | None = None,
    precomputed_active_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy Split-CG head forward+backward: computes ``(loss, correct, entropy, tokens)`` with active-token
    compaction enabled and writes scaled ``d_hidden`` directly into ``out_dh`` (avoiding a 416 MB grad copy)."""
    if not (
        triton is not None
        and hidden_states.is_cuda
        and weight.is_cuda
        and labels.is_cuda
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and (bias is None or (bias.is_cuda and bias.dtype in _SUPPORTED_DTYPES))
        and weight.ndim == 2
        and weight.shape[0] > 0
    ):
        with torch.enable_grad():
            h_leaf = hidden_states.detach().requires_grad_(True)
            loss, correct, entropy, tokens = fused_softcap_linear_ce_eager(
                h_leaf,
                weight,
                labels,
                bias=bias,
                logit_scale=logit_scale,
                softcap=softcap,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
                shift=shift,
            )
            loss.backward()
            out_dh.copy_(h_leaf.grad)
        return loss.detach(), correct, entropy, tokens

    h_eff, y_eff = _shift_inputs(hidden_states, labels, shift)
    n_rows = y_eff.numel()
    if n_rows == 0:
        out_dh.zero_()
        return (
            hidden_states.new_zeros((), dtype=torch.float32),
            hidden_states.new_zeros((), dtype=torch.int64),
            hidden_states.new_zeros((), dtype=torch.float64),
            hidden_states.new_zeros((), dtype=torch.int64),
        )

    hidden_2d = h_eff.reshape(n_rows, h_eff.shape[-1]).contiguous()
    targets_1d = y_eff.reshape(n_rows).to(torch.int64).contiguous()
    need_dw = bool(weight.requires_grad)
    need_db = bias is not None and bool(bias.requires_grad)

    # For shift=True with batch==1, out_dh[:, :-1, :] is contiguous so we write directly into it!
    direct_dh_buf: torch.Tensor | None = None
    if not shift and out_dh.is_contiguous() and out_dh.dtype == hidden_2d.dtype:
        direct_dh_buf = out_dh.view(n_rows, hidden_2d.shape[-1])
    elif shift and out_dh.shape[0] == 1 and out_dh.is_contiguous() and out_dh.dtype == hidden_2d.dtype:
        offset = hidden_states.shape[1] - labels.shape[1]
        if offset > 0:
            out_dh[:, :offset, :].zero_()
        out_dh[:, -1:, :].zero_()
        direct_dh_buf = out_dh[:, offset:-1, :].view(n_rows, hidden_2d.shape[-1])

    loss, correct_sum, entropy_sum, token_count, d_h, d_w, d_b, inv_denom = _run_chunked_triton(
        hidden_2d,
        weight,
        bias,
        targets_1d,
        logit_scale,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        need_dh=True,
        need_dw=need_dw,
        need_db=need_db,
        precomputed_active_idx=precomputed_active_idx,
        d_h_out=direct_dh_buf,
    )
    if d_h is not None:
        d_h.mul_(inv_denom)
        if direct_dh_buf is None:
            if shift:
                offset = hidden_states.shape[1] - labels.shape[1]
                if offset > 0:
                    out_dh[:, :offset, :].zero_()
                out_dh[:, -1:, :].zero_()
                out_dh[:, offset:-1, :].copy_(d_h.view(h_eff.shape))
            else:
                out_dh.copy_(d_h.view(out_dh.shape))
    if need_dw and d_w is not None:
        gw = (d_w * inv_denom).to(weight.dtype)
        if weight.grad is None:
            weight.grad = gw
        else:
            weight.grad.add_(gw)
    if need_db and bias is not None and d_b is not None:
        gb = (d_b * inv_denom).to(bias.dtype)
        if bias.grad is None:
            bias.grad = gb
        else:
            bias.grad.add_(gb)
    return loss, correct_sum, entropy_sum, token_count


def warm_softcap_linear_ce_kernels(
    device: torch.device,
    dtypes: Iterable[torch.dtype] = (torch.bfloat16, torch.float32),
    *,
    logit_scale: float | None = None,
    softcaps: Iterable[float | None] = (20.0,),
) -> None:
    """Pre-compile the softcap linear-CE Triton binaries (training + eval) on ``device``."""
    if triton is None or device.type != "cuda":
        return
    targets = torch.zeros((1, 2), dtype=torch.int64, device=device)
    for dtype in dict.fromkeys(dtypes):
        if dtype not in _SUPPORTED_DTYPES:
            continue
        w = torch.zeros((16, 16), dtype=dtype, device=device)
        for softcap in dict.fromkeys(softcaps):
            h_train = torch.zeros((1, 2, 16), dtype=dtype, device=device, requires_grad=True)
            loss, *_ = fused_softcap_linear_ce(
                h_train, w, targets, logit_scale=logit_scale, softcap=softcap
            )
            torch.autograd.grad(loss, (h_train,))
            with torch.no_grad():
                fused_softcap_linear_ce(
                    h_train.detach(), w, targets, logit_scale=logit_scale, softcap=softcap
                )
