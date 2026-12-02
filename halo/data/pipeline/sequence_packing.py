"""Vectorized Arrow/NumPy Best-Fit-Decreasing sequence packing with exact TRL ``_pack_bfd`` parity."""

from collections import defaultdict, deque
from typing import Literal

import numpy as np
import pyarrow as pa
from trl.data_utils import _check_if_columns_can_be_packed, _pack_bfd, _SegmentTree

# Arbitrary-precision int bitmasks stay in L1 cache up to 64k tokens; larger budgets use TRL's segment tree.
_BITMASK_MAX_SEQ_LENGTH = 65_536


def _is_fast_gather_column(column: pa.Array) -> bool:
    """Whether ``column`` is a null-free list of fixed-width primitives that NumPy can slice-copy directly."""
    if column.null_count or column.values.null_count:
        return False
    value_type = column.type.value_type
    return pa.types.is_integer(value_type) or pa.types.is_floating(value_type) or pa.types.is_boolean(value_type)


def _fragment_spans(
    offsets: np.ndarray,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"],
) -> tuple[np.ndarray, np.ndarray]:
    """``(starts, lengths)`` in the flat child buffer for every non-empty fragment, without copying token values."""
    raw_lengths = np.diff(offsets)
    non_empty = raw_lengths > 0
    kept_starts = offsets[:-1][non_empty]
    kept_lengths = raw_lengths[non_empty]
    if on_seq_length_overflow == "truncate":
        return kept_starts, np.minimum(kept_lengths, seq_length).astype(np.int64, copy=False)
    if on_seq_length_overflow == "split":
        if len(kept_lengths) == 0:
            return np.empty(0, dtype=offsets.dtype), np.empty(0, dtype=np.int64)
        num_frags = ((kept_lengths + seq_length - 1) // seq_length).astype(np.int64)
        total_frags = int(num_frags.sum())
        cum_frags = np.cumsum(num_frags)
        local_idx = np.arange(total_frags, dtype=np.int64) - np.repeat(cum_frags - num_frags, num_frags)
        frag_starts = np.repeat(kept_starts, num_frags) + local_idx * seq_length
        frag_lengths = np.full(total_frags, seq_length, dtype=np.int64)
        rem = kept_lengths % seq_length
        frag_lengths[cum_frags - 1] = np.where(rem == 0, seq_length, rem)
        return frag_starts, frag_lengths
    raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")


def _bin_fragments_bitmask(sorted_lens: list[int], sorted_ids: list[int], seq_length: int) -> list[list[int]]:
    """Greedy BFD binning via an integer bitmask of occupied remaining spaces (O(1) lowest-set-bit lookup)."""
    avail = 1 << seq_length
    space_to_bin: dict[int, deque[list[int]]] = defaultdict(deque)
    bins: list[list[int]] = []

    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        shifted = avail >> length
        space = length + (shifted & -shifted).bit_length() - 1
        if space < seq_length:
            queue = space_to_bin[space]
            target = queue.popleft()
            if not queue:
                avail &= ~(1 << space)
            target[0] += length
            target.append(idx)
        else:
            target = [length, idx]
            bins.append(target)

        rem_space = space - length
        if rem_space > 0:
            rem_queue = space_to_bin[rem_space]
            if not rem_queue:
                avail |= 1 << rem_space
            rem_queue.append(target)
    return bins


def _bin_fragments_tree(sorted_lens: list[int], sorted_ids: list[int], seq_length: int) -> list[list[int]]:
    """Greedy BFD binning via TRL's segment tree for budgets beyond :data:`_BITMASK_MAX_SEQ_LENGTH`."""
    tree = _SegmentTree(seq_length)
    tree.add(seq_length)
    space_to_bin: dict[int, deque[list[int]]] = defaultdict(deque)
    bins: list[list[int]] = []

    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        space = tree.search(length)
        if space < seq_length:
            queue = space_to_bin[space]
            target = queue.popleft()
            if not queue:
                tree.remove(space)
            target[0] += length
            target.append(idx)
        else:
            target = [length, idx]
            bins.append(target)

        rem_space = space - length
        if rem_space > 0:
            rem_queue = space_to_bin[rem_space]
            if not rem_queue:
                tree.add(rem_space)
            rem_queue.append(target)
    return bins


def pack_bfd_table(
    examples: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.Table:
    """Pack list columns of ``examples`` with Best-Fit-Decreasing, matching TRL's ``_pack_bfd`` bit for bit.

    Eliminates intermediate Arrow copies for empty filtering, truncation/splitting and gather by computing fragment
    spans on offsets and copying each column's child buffer once into a preallocated flat array. Falls back to TRL's
    ``_pack_bfd`` on nullable or non-primitive list columns.
    """
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    if examples.num_columns == 0:
        raise AssertionError("Packing requires at least one column.")

    combined = examples.combine_chunks()
    columns = [
        column.chunks[0] if column.num_chunks else pa.array([], type=column.type) for column in combined.columns
    ]
    _check_if_columns_can_be_packed(columns)
    if not all(_is_fast_gather_column(column) for column in columns):
        return _pack_bfd(examples, seq_length=seq_length, on_seq_length_overflow=on_seq_length_overflow)

    first = columns[0]
    len_pa_type = pa.int64() if pa.types.is_large_list(first.type) else pa.int32()
    first_offsets = first.offsets.to_numpy(zero_copy_only=False)
    frag_starts, frag_lengths = _fragment_spans(first_offsets, seq_length, on_seq_length_overflow)

    if len(frag_lengths) == 0:
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_seq = pa.array([], type=pa.list_(len_pa_type))
        return pa.Table.from_arrays([*empty_cols, empty_seq], names=[*examples.column_names, "seq_lengths"])

    # Stable descending sort preserves source order on equal-length ties, matching Arrow's struct sort in TRL.
    order = np.argsort(-frag_lengths, kind="stable")
    sorted_lens = frag_lengths[order].tolist()
    sorted_ids = order.tolist()
    bin_fn = _bin_fragments_bitmask if seq_length <= _BITMASK_MAX_SEQ_LENGTH else _bin_fragments_tree
    bins = bin_fn(sorted_lens, sorted_ids, seq_length)

    n_bins = len(bins)
    out_bin_offsets = np.empty(n_bins + 1, dtype=np.int64)
    out_seq_offsets = np.empty(n_bins + 1, dtype=np.int32)
    out_bin_offsets[0] = 0
    out_seq_offsets[0] = 0
    perm: list[int] = []
    perm_extend = perm.extend
    tok_pos = 0
    seq_pos = 0
    for i, target in enumerate(bins):
        tok_pos += target[0]
        out_bin_offsets[i + 1] = tok_pos
        seq_pos += len(target) - 1
        out_seq_offsets[i + 1] = seq_pos
        perm_extend(target[1:])

    perm_arr = np.asarray(perm, dtype=np.int64)
    ordered_starts = frag_starts[perm_arr].tolist()
    ordered_lens_np = frag_lengths[perm_arr]
    ordered_lens = ordered_lens_np.tolist()

    seq_lengths_arr = pa.ListArray.from_arrays(
        pa.array(out_seq_offsets, type=pa.int32()),
        pa.array(ordered_lens_np.astype(len_pa_type.to_pandas_dtype(), copy=False), type=len_pa_type),
    )

    out_columns: list[pa.Array] = []
    for col in columns:
        vals = col.values.to_numpy(zero_copy_only=False)
        out_vals = np.empty(tok_pos, dtype=vals.dtype)
        dst = 0
        for start, length in zip(ordered_starts, ordered_lens, strict=True):
            out_vals[dst : dst + length] = vals[start : start + length]
            dst += length
        off_dtype = col.offsets.type.to_pandas_dtype()
        out_col = type(col).from_arrays(
            pa.array(out_bin_offsets.astype(off_dtype, copy=False), type=col.offsets.type),
            pa.array(out_vals, type=col.type.value_type),
        )
        out_columns.append(out_col)

    return pa.Table.from_arrays([*out_columns, seq_lengths_arr], names=[*examples.column_names, "seq_lengths"])
