"""Atomic-free token permute/unpermute, fused per-expert down-bias reduction, and zero-copy wire padding for
grouped-GEMM MoE expert compute. Both directions reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop
``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 512
_BIAS_BWD_BLOCK_H = 256
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


if triton is not None:

    # ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
    @triton.jit(do_not_specialize=["n_src"])
    def _gather_reduce_kernel(
        src_ptr,
        weight_ptr,
        bias_ptr,
        eids_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        out_width,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        in_hidden = cols < hidden
        out_mask = cols < out_width if HAS_PAD else in_hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            valid = src_row < n_src
            vals = tl.load(src_ptr + src_row * hidden + cols, mask=in_hidden & valid, other=0.0).to(tl.float32)
            if HAS_BIAS:
                eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
                b = tl.load(bias_ptr + eid * hidden + cols, mask=in_hidden & valid, other=0.0).to(tl.float32)
                vals = (vals + b).to(src_ptr.dtype.element_ty).to(tl.float32)
            if HAS_WEIGHT:
                vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
            acc += vals
        if HAS_PAD:
            acc = tl.where(in_hidden, acc, 0.0)
        tl.store(out_ptr + row * out_width + cols, acc, mask=out_mask)

    @triton.jit(do_not_specialize=["n_sorted", "src_stride"])
    def _gather_rows_kernel(
        src_ptr,
        idx_ptr,
        out_ptr,
        n_sorted,
        hidden,
        src_stride,
        BLOCK_H: tl.constexpr,
    ):
        """Gather ``out[row, :hidden] = src[idx[row], :hidden]`` directly from a wire-padded source buffer."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        src_row = tl.load(idx_ptr + row).to(tl.int64)
        vals = tl.load(src_ptr + src_row * src_stride + cols, mask=mask, other=0.0)
        tl.store(out_ptr + row * hidden + cols, vals, mask=mask)

    # ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
    @triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
    def _weighted_unpermute_bwd_kernel(
        grad_out_ptr,
        expert_out_ptr,
        bias_ptr,
        eids_ptr,
        weight_ptr,
        token_idx_ptr,
        grad_expert_ptr,
        grad_weight_ptr,
        hidden,
        grad_out_stride,
        weight_grad,
        HAS_BIAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]],
        # grad_w[j] = <grad_out[tok[j]], expert_out[j] + bias[eid[j]]>.
        row = tl.program_id(0).to(tl.int64)
        token = tl.load(token_idx_ptr + row).to(tl.int64)
        weight = tl.load(weight_ptr + row).to(tl.float32)
        eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else tl.zeros((), dtype=tl.int64)
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
            if weight_grad:
                y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b = tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0).to(tl.float32)
                    y = (y + b).to(expert_out_ptr.dtype.element_ty).to(tl.float32)
                dot += grad * y
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))

    @triton.jit
    def _segmented_row_sum_split_kernel(
        src_ptr,
        offs_ptr,
        partial_ptr,
        hidden,
        stride_p_e,
        stride_p_s,
        NUM_SPLITS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Split-K parallel atomic-free per-expert column sum over ``offs``."""
        pid0 = tl.program_id(0).to(tl.int64)
        eid = pid0 // NUM_SPLITS
        split_id = pid0 % NUM_SPLITS
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        start = tl.where(eid == 0, 0, tl.load(offs_ptr + eid - 1, mask=eid > 0, other=0)).to(tl.int64)
        end = tl.load(offs_ptr + eid).to(tl.int64)
        seg_len = end - start
        per_split = (seg_len + NUM_SPLITS - 1) // NUM_SPLITS
        r0 = start + split_id * per_split
        r1 = tl.minimum(r0 + per_split, end)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for row in range(r0, r1):
            acc += tl.load(src_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(partial_ptr + eid * stride_p_e + split_id * stride_p_s + cols, acc, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "src_stride"])
    def _zero_pad_last_dim_kernel(
        src_ptr,
        out_ptr,
        n_rows,
        hidden,
        padded_width,
        src_stride,
        BLOCK_H: tl.constexpr,
    ):
        """Single-pass vectorized copy + trailing-zero pad ``[n_rows, hidden] -> [n_rows, padded_width]``."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        out_mask = cols < padded_width
        in_mask = cols < hidden
        vals = tl.load(src_ptr + row * src_stride + cols, mask=in_mask, other=0.0)
        tl.store(out_ptr + row * padded_width + cols, vals, mask=out_mask)


def triton_zero_pad_last_dim(t: torch.Tensor, padded_width: int) -> torch.Tensor:
    """Zero-pad the last dimension of ``t`` to ``padded_width`` in a single kernel launch on CUDA."""
    hidden = t.shape[-1]
    if padded_width == hidden:
        return t
    if padded_width < hidden:
        raise ValueError(f"padded_width ({padded_width}) must be >= hidden ({hidden})")
    out = t.new_empty((*t.shape[:-1], padded_width))
    n_rows = t.numel() // hidden if hidden > 0 else 0
    if n_rows == 0:
        return out
    if triton is not None and t.is_cuda and t.stride(-1) == 1:
        t2d = t.reshape(n_rows, hidden) if t.is_contiguous() else t.contiguous().reshape(n_rows, hidden)
        out2d = out.view(n_rows, padded_width)
        grid = (n_rows, triton.cdiv(padded_width, _BLOCK_H))
        _zero_pad_last_dim_kernel[grid](
            t2d,
            out2d,
            n_rows,
            hidden,
            padded_width,
            t2d.stride(0),
            BLOCK_H=_BLOCK_H,
        )
        return out
    out[..., :hidden].copy_(t)
    out[..., hidden:].zero_()
    return out


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    padded_width: int = 0,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * (src[j] + bias[eids[j]])`` over ``j = inv_map[r, k] < len(src)``; optional zero-pad to
    ``padded_width`` in the same kernel."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out_width = padded_width if padded_width > hidden else hidden
    has_pad = out_width > hidden
    out = torch.empty((n_out, out_width), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    has_bias = bias is not None
    if has_bias and eids is None:
        raise ValueError("bias requires sorted expert ids (eids)")
    grid = (n_out, triton.cdiv(out_width, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        bias.contiguous() if has_bias else src,
        eids.contiguous() if has_bias else inv_map,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        out_width,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=has_bias,
        HAS_PAD=has_pad,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    padded_width: int = 0,
) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if bias is not None:
        if eids is None:
            raise ValueError("bias requires sorted expert ids (eids)")
        src = src + bias.index_select(0, eids).to(src.dtype)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    out = torch.cat([src, pad], 0)[inv_map].sum(dim=1)
    if padded_width > out.shape[-1]:
        full = out.new_zeros((out.shape[0], padded_width))
        full[:, : out.shape[-1]] = out
        return full
    return out


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    eids: torch.Tensor | None = None,
    padded_width: int = 0,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally biased and weighted) through ``inv_map``."""
    if triton is not None and src.is_cuda:
        return _gather_reduce(src, inv_map, weight, bias=bias, eids=eids, padded_width=padded_width)
    return padded_gather_reduce(src, inv_map, weight, bias=bias, eids=eids, padded_width=padded_width)


def _segmented_row_sum(
    src: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    out_dtype: torch.dtype,
    eids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum rows of ``src [N_sorted, H]`` per expert segment defined by int32 ``offs [E]``."""
    n_rows, hidden = src.shape[0], src.shape[-1]
    if n_rows == 0:
        return torch.zeros((num_experts, hidden), device=src.device, dtype=out_dtype)
    if src.is_cuda and eids is not None and num_experts <= 64 and n_rows > 16384:
        onehot = (torch.arange(num_experts, device=eids.device).unsqueeze(1) == eids).to(src.dtype)
        return (onehot @ src).to(out_dtype)
    if triton is not None and src.is_cuda:
        src_c = src.contiguous()
        offs_c = offs.contiguous()
        num_splits = 32 if n_rows >= 2048 else 8
        block_h = 256
        partial = torch.empty((num_experts, num_splits, hidden), device=src.device, dtype=torch.float32)
        grid = (num_experts * num_splits, triton.cdiv(hidden, block_h))
        _segmented_row_sum_split_kernel[grid](
            src_c,
            offs_c,
            partial,
            hidden,
            partial.stride(0),
            partial.stride(1),
            NUM_SPLITS=num_splits,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return partial.sum(dim=1).to(out_dtype)
    out = torch.zeros((num_experts, hidden), device=src.device, dtype=torch.float32)
    starts = torch.cat([offs.new_zeros(1), offs[:-1]]).tolist()
    ends = offs.tolist()
    for eid, (s, e) in enumerate(zip(starts, ends, strict=True)):
        if e > s:
            out[eid] = src[s:e].float().sum(dim=0)
    return out.to(out_dtype)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx, :hidden]`` with an atomic-free gather-reduce backward over ``inv_map``.
    When ``tokens`` carries DeepEP wire padding (``hidden_dim < tokens.shape[-1]``), forward reads only ``:hidden_dim``
    and backward writes directly into a zero-padded ``tokens.shape[-1]`` buffer."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor, hidden_dim: int = 0):
        in_width = tokens.shape[-1]
        hidden = hidden_dim if (0 < hidden_dim < in_width) else in_width
        ctx.save_for_backward(inv_map)
        ctx.padded_width = in_width if hidden < in_width else 0
        if hidden == in_width:
            return tokens.index_select(0, sorted_token_idx)
        n_sorted = sorted_token_idx.shape[0]
        if triton is not None and tokens.is_cuda and tokens.stride(-1) == 1:
            out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
            if n_sorted > 0:
                grid = (n_sorted, triton.cdiv(hidden, _BLOCK_H))
                _gather_rows_kernel[grid](
                    tokens,
                    sorted_token_idx.contiguous(),
                    out,
                    n_sorted,
                    hidden,
                    tokens.stride(0),
                    BLOCK_H=_BLOCK_H,
                )
            return out
        return tokens[:, :hidden].index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map, padded_width=ctx.padded_width), None, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (expert_out[j] + bias[eid[j]])`` for ``j = inv_map[r, k]``. Numerically the eager
    ``(expert_out + bias) * w`` then padded gather-sum, without intermediate bf16 rounding. Optionally writes directly
    into a zero-padded ``padded_width`` buffer for zero-copy DeepEP combine."""

    @staticmethod
    def forward(
        ctx,
        expert_out,
        weights,
        sorted_token_idx,
        inv_map,
        down_bias: torch.Tensor | None = None,
        sorted_expert_ids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
        padded_width: int = 0,
    ):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        has_bias = down_bias is not None
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.bias_grad = has_bias and ctx.needs_input_grad[4]
        ctx.has_bias = has_bias
        ctx.hidden = expert_out.shape[-1]
        ctx.num_experts = down_bias.shape[0] if has_bias else 0
        ctx.bias_dtype = down_bias.dtype if has_bias else expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            weights,
            sorted_token_idx.contiguous(),
            down_bias.contiguous() if (has_bias and ctx.weight_grad) else None,
            sorted_expert_ids.contiguous() if (has_bias and (ctx.weight_grad or ctx.bias_grad)) else None,
            offs.contiguous() if ctx.bias_grad else None,
        )
        return gather_reduce_rows(
            expert_out,
            inv_map,
            weights,
            bias=down_bias,
            eids=sorted_expert_ids,
            padded_width=padded_width,
        )

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, down_bias, sorted_expert_ids, offs = ctx.saved_tensors
        hidden = ctx.hidden
        if grad_out.shape[-1] > hidden:
            grad_out_h = grad_out[..., :hidden]
        else:
            grad_out_h = grad_out
        if triton is None or not grad_out.is_cuda:
            gathered = grad_out_h.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            grad_weights = None
            if ctx.weight_grad:
                accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
                y = expert_out.to(accumulate)
                if ctx.has_bias:
                    y = y + down_bias.index_select(0, sorted_expert_ids).to(accumulate)
                grad_weights = (gathered.to(accumulate) * y).sum(-1).to(weights.dtype)
            grad_bias = (
                _segmented_row_sum(grad_expert, offs, ctx.num_experts, ctx.bias_dtype) if ctx.bias_grad else None
            )
            return grad_expert, grad_weights, None, None, grad_bias, None, None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted = sorted_token_idx.shape[0]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out_h.stride(-1) != 1:
            grad_out_h = grad_out_h.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        has_bias_in_bwd = ctx.has_bias and ctx.weight_grad
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out_h,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                down_bias if has_bias_in_bwd else grad_expert,
                sorted_expert_ids if has_bias_in_bwd else sorted_token_idx,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out_h.stride(0),
                int(ctx.weight_grad),
                HAS_BIAS=has_bias_in_bwd,
                BLOCK_H=_BLOCK_H,
            )
        grad_bias = (
            _segmented_row_sum(grad_expert, offs, ctx.num_experts, ctx.bias_dtype, eids=sorted_expert_ids)
            if ctx.bias_grad
            else None
        )
        return (
            grad_expert,
            grad_weights.to(weights.dtype) if ctx.weight_grad else None,
            None,
            None,
            grad_bias,
            None,
            None,
            None,
        )


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    num_experts: int = 0,
    bias_dtype: torch.dtype | None = None,
    padded_width: int = 0,
) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if padded_width > hidden:
        padded_tokens = torch.zeros((num_tokens, padded_width), device=device, dtype=dtype, requires_grad=True)
        p_perm = MoEGatherPermute.apply(padded_tokens, sorted_token_idx, inv_map, hidden)
        p_unperm = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, None, None, None, padded_width)
        torch.autograd.grad(p_perm.sum() + p_unperm.sum(), (padded_tokens, expert_out, weights))
        triton_zero_pad_last_dim(tokens.detach(), padded_width)
    if num_experts > 0:
        b_dtype = bias_dtype if bias_dtype is not None else dtype
        down_bias = torch.zeros((num_experts, hidden), device=device, dtype=b_dtype, requires_grad=True)
        eids = torch.zeros((n_sorted,), device=device, dtype=torch.long)
        offs = torch.full((num_experts,), n_sorted, device=device, dtype=torch.int32)
        b_unperm = MoEWeightedUnpermute.apply(
            expert_out, weights, sorted_token_idx, inv_map, down_bias, eids, offs, padded_width
        )
        torch.autograd.grad(b_unperm.sum(), (expert_out, weights, down_bias))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
