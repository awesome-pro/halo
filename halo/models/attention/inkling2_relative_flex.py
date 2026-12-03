"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row and forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.inkling2_attention import (
    CompactRelativeBias,
    fa4_available,
    near_relative_attention,
    split_fa4_full_relative_attention,
    warm_inkling2_attention_kernels,
)

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_FIRST_KEYS_ATTR = "_inkling2_first_keys"
_VALID_KEYS_ATTR = "_inkling2_valid_keys"
_RESTARTS_ATTR = "_inkling2_restarts"
_FAST_CUDA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _position_ids_restart(position_ids: torch.Tensor | None) -> bool:
    if position_ids is None:
        return False
    cached = getattr(position_ids, _RESTARTS_ATTR, None)
    if cached is None:
        cached = bool((position_ids[..., 1:] == 0).any())
        setattr(position_ids, _RESTARTS_ATTR, cached)
    return cached


def _cached_first_keys(
    position_ids: torch.Tensor, window: int | None, batch: int, length: int
) -> torch.Tensor:
    cache = getattr(position_ids, _FIRST_KEYS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _FIRST_KEYS_ATTR, cache)
    key = (window, batch, length)
    first = cache.get(key)
    if first is None:
        first = _first_keys(position_ids, window, batch, length).contiguous()
        cache[key] = first
    return first


def _cached_valid_keys(padding_mask: torch.Tensor) -> torch.Tensor:
    valid = getattr(padding_mask, _VALID_KEYS_ATTR, None)
    if valid is None:
        valid = padding_mask.bool().to(torch.int32).contiguous()
        setattr(padding_mask, _VALID_KEYS_ATTR, valid)
    return valid


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | CompactRelativeBias | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` either an unmaterialized
    :class:`CompactRelativeBias` or the compact ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``,
    ``attention_mask`` the 2D padding mask or None.

    On CUDA, runs the batched BSHD Blackwell Triton near-window kernel (with fused sinks and chunked rank-``d_rel``
    relative bias) directly for sliding/short layers, and splits full-attention unpadded single-document layers into
    near-window Triton + far-causal FA4 merged via exact online-LSE. Off CUDA and for padded/packed/fp32 full layers
    exceeding ``rel_extent``, falls back to compiled FlexAttention.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        if isinstance(position_bias, CompactRelativeBias):
            position_bias = (position_bias.rel_states @ position_bias.proj).transpose(1, 2)
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    is_compact = isinstance(position_bias, CompactRelativeBias)
    if is_compact:
        rel_states, rel_proj = position_bias
        extent = rel_proj.shape[-1]
        if rel_states.shape[:3] != (batch, length, query.shape[1]) or rel_proj.ndim != 2 or rel_states.shape[-1] != rel_proj.shape[0]:
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} received malformed CompactRelativeBias shapes "
                f"{tuple(rel_states.shape)} and {tuple(rel_proj.shape)}."
            )
    else:
        extent = position_bias.shape[-1]
        if position_bias.shape != (batch, query.shape[1], length, extent):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
                f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
            )
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")

    if query.device.type == "cuda" and query.dtype in _FAST_CUDA_DTYPES:
        has_restart = _position_ids_restart(position_ids)
        near_only = length <= extent or (sliding_window is not None and sliding_window <= extent)
        if near_only:
            first_key = None
            if has_restart or (sliding_window is not None and sliding_window < extent):
                pos = (
                    position_ids
                    if position_ids is not None
                    else torch.arange(length, device=query.device).unsqueeze(0)
                )
                first_key = _cached_first_keys(pos, sliding_window, batch, length)
            valid_key = _cached_valid_keys(attention_mask) if attention_mask is not None else None
            q_bshd = query.transpose(1, 2)
            k_bshd = key.transpose(1, 2)
            v_bshd = value.transpose(1, 2)
            sinks_bsh = sinks.squeeze(-1).transpose(1, 2)
            rel_arg = position_bias.rel_states if is_compact else position_bias
            proj_arg = position_bias.proj if is_compact else None
            with torch.autocast(query.device.type, enabled=False):
                out = near_relative_attention(
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    sinks_bsh,
                    rel_arg,
                    proj=proj_arg,
                    first_key=first_key,
                    valid_key=valid_key,
                    scaling=scaling,
                    extent=extent,
                    return_lse=False,
                )
            return out, None

        if (
            sliding_window is None
            and not has_restart
            and attention_mask is None
            and fa4_available()
            and query.dtype in (torch.bfloat16, torch.float16)
        ):
            q_bshd = query.transpose(1, 2)
            k_bshd = key.transpose(1, 2)
            v_bshd = value.transpose(1, 2)
            sinks_bsh = sinks.squeeze(-1).transpose(1, 2)
            rel_arg = position_bias.rel_states if is_compact else position_bias
            proj_arg = position_bias.proj if is_compact else None
            with torch.autocast(query.device.type, enabled=False):
                out = split_fa4_full_relative_attention(
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    sinks_bsh,
                    rel_arg,
                    proj=proj_arg,
                    scaling=scaling,
                    extent=extent,
                )
            return out, None

    if is_compact:
        position_bias = (position_bias.rel_states @ position_bias.proj).transpose(1, 2)
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for row, block_mask in enumerate(block_masks):
            out, aux = _compiled_flex(
                query[row : row + 1],
                key[row : row + 1],
                value[row : row + 1],
                score_mod=_relative_score_mod(position_bias[row : row + 1]),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out = torch.cat(outputs)[:, :, :length]
    lse = torch.cat(normalizers)[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _cuda_warmup_specs(
    model: torch.nn.Module, dtype: torch.dtype
) -> set[tuple[torch.dtype, int, int, int, int, int, float, bool]]:
    specs: set[tuple[torch.dtype, int, int, int, int, int, float, bool]] = set()
    for module in model.modules():
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX:
            d_rel = int(module.relative_position_bias.proj.shape[0])
            specs.add(
                (
                    dtype,
                    module.num_heads,
                    module.num_key_value_heads,
                    module.head_dim,
                    d_rel,
                    module.rel_extent,
                    module.scaling,
                    module.sliding_window is None,
                )
            )
    return specs


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the attention kernels for each attention signature of ``model`` so no rank compiles mid-run. On CUDA,
    warms the Blackwell Triton near-window, online-LSE merge, and FA4 kernels; off CUDA, warms the FlexAttention graph.
    Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if device.type == "cuda":
        specs = _cuda_warmup_specs(model, dtype)
        warm_inkling2_attention_kernels(device, specs)
        logger.info(
            f"Compiled the {INKLING2_RELATIVE_FLEX} CUDA attention kernels of {len(specs)} signature(s)"
        )
        return
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                position_bias=zeros(1, seq, call.heads, call.extent).transpose(1, 2),
                sinks=zeros(1, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
