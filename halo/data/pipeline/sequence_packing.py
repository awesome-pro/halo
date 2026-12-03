"""Vectorized Arrow/NumPy Best-Fit-Decreasing sequence packing with exact TRL ``_pack_bfd`` parity."""

import ctypes
from collections import defaultdict, deque
from typing import Literal

import numpy as np
import pyarrow as pa
from trl.data_utils import _check_if_columns_can_be_packed, _pack_bfd, _SegmentTree

from halo.data.pipeline._native_data import effective_native_threads, get_native_lib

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


def _is_native_gather_column(column: pa.Array) -> bool:
    """Whether ``column`` is a null-free list of byte-addressable fixed-width primitives for C99 ``memcpy``."""
    if column.null_count or column.values.null_count:
        return False
    value_type = column.type.value_type
    return pa.types.is_integer(value_type) or pa.types.is_floating(value_type)


def pack_bfd_batches_native(
    table: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
    batch_rows: int = 1000,
    num_proc: int | None = None,
) -> pa.Table | None:
    """Pack ``table`` in ``batch_rows``-sized batches across C99 threads, matching TRL's ``_pack_bfd`` bit for bit.

    Returns ``None`` when the native kernel is unavailable or the table uses nullable/non-primitive/mismatched-offset
    columns, allowing the caller to fall back cleanly to Python/TRL.
    """
    lib = get_native_lib()
    if lib is None or seq_length <= 0 or seq_length > _BITMASK_MAX_SEQ_LENGTH or table.num_columns == 0:
        return None
    if on_seq_length_overflow not in ("truncate", "split"):
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")

    combined = table.combine_chunks()
    columns = [
        column.chunks[0] if column.num_chunks else pa.array([], type=column.type) for column in combined.columns
    ]
    _check_if_columns_can_be_packed(columns)
    if not all(_is_native_gather_column(col) for col in columns):
        return None

    first = columns[0]
    for col in columns[1:]:
        if not col.offsets.equals(first.offsets):
            return None

    len_pa_type = pa.int64() if pa.types.is_large_list(first.type) else pa.int32()
    n_rows = len(first)
    if n_rows == 0:
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_seq = pa.array([], type=pa.list_(len_pa_type))
        return pa.Table.from_arrays([*empty_cols, empty_seq], names=[*table.column_names, "seq_lengths"])

    first_offs_buf = first.buffers()[1]
    if first_offs_buf is None:
        return None
    first_is_i64 = 1 if pa.types.is_large_list(first.type) else 0
    n_threads = effective_native_threads(num_proc)

    total_bins = ctypes.c_int32(0)
    total_frags = ctypes.c_int32(0)
    total_toks = ctypes.c_int64(0)
    handle = lib.halo_bfd_plan(
        first_offs_buf.address,
        first_is_i64,
        first.offset,
        n_rows,
        batch_rows,
        seq_length,
        1 if on_seq_length_overflow == "split" else 0,
        n_threads,
        ctypes.byref(total_bins),
        ctypes.byref(total_frags),
        ctypes.byref(total_toks),
    )
    if not handle:
        return None

    try:
        nbins = total_bins.value
        nfrags = total_frags.value
        ntoks = total_toks.value
        if nbins == 0:
            lib.halo_bfd_materialize(handle, 0, None, None, None, None, None, None, None, 0, 0, 0, 0, 1)
            handle = None
            empty_cols = [pa.array([], type=col.type) for col in columns]
            empty_seq = pa.array([], type=pa.list_(len_pa_type))
            return pa.Table.from_arrays([*empty_cols, empty_seq], names=[*table.column_names, "seq_lengths"])

        # Guard against 32-bit ListArray offset overflow on multi-billion-token batches.
        if ntoks > 0x7FFF_FFFF and any(not pa.types.is_large_list(col.type) for col in columns):
            lib.halo_bfd_materialize(handle, 0, None, None, None, None, None, None, None, 0, 0, 0, 0, 1)
            handle = None
            return None

        num_cols = len(columns)
        c_src_vals = (ctypes.c_size_t * num_cols)()
        c_dst_vals = (ctypes.c_size_t * num_cols)()
        c_dst_offs = (ctypes.c_size_t * num_cols)()
        c_elem_sizes = (ctypes.c_int32 * num_cols)()
        c_offs_i64 = (ctypes.c_int32 * num_cols)()

        out_off_bufs: list[pa.Buffer] = []
        out_val_bufs: list[pa.Buffer] = []
        for idx, col in enumerate(columns):
            val_type = col.type.value_type
            elem_size = val_type.bit_width // 8
            is_large = pa.types.is_large_list(col.type)
            val_buf = col.values.buffers()[1]
            if val_buf is None:
                lib.halo_bfd_materialize(handle, 0, None, None, None, None, None, None, None, 0, 0, 0, 0, 1)
                handle = None
                return None
            dst_off_buf = pa.allocate_buffer((nbins + 1) * (8 if is_large else 4))
            dst_val_buf = pa.allocate_buffer(max(1, ntoks) * elem_size)
            out_off_bufs.append(dst_off_buf)
            out_val_bufs.append(dst_val_buf)
            c_src_vals[idx] = val_buf.address + col.values.offset * elem_size
            c_dst_vals[idx] = dst_val_buf.address
            c_dst_offs[idx] = dst_off_buf.address
            c_elem_sizes[idx] = elem_size
            c_offs_i64[idx] = 1 if is_large else 0

        seq_lens_is_i64 = 1 if pa.types.is_int64(len_pa_type) else 0
        seq_offs_buf = pa.allocate_buffer((nbins + 1) * 4)
        seq_lens_buf = pa.allocate_buffer(max(1, nfrags) * (8 if seq_lens_is_i64 else 4))

        lib.halo_bfd_materialize(
            handle,
            num_cols,
            c_src_vals,
            c_dst_vals,
            c_dst_offs,
            c_elem_sizes,
            c_offs_i64,
            seq_offs_buf.address,
            seq_lens_buf.address,
            seq_lens_is_i64,
            nbins,
            nfrags,
            ntoks,
            n_threads,
        )
        handle = None

        out_columns: list[pa.Array] = []
        for col, dst_off_buf, dst_val_buf in zip(columns, out_off_bufs, out_val_bufs, strict=True):
            off_arr = pa.Array.from_buffers(col.offsets.type, nbins + 1, [None, dst_off_buf])
            val_arr = pa.Array.from_buffers(col.type.value_type, ntoks, [None, dst_val_buf])
            out_columns.append(type(col).from_arrays(off_arr, val_arr))

        seq_lengths_arr = pa.ListArray.from_arrays(
            pa.Array.from_buffers(pa.int32(), nbins + 1, [None, seq_offs_buf]),
            pa.Array.from_buffers(len_pa_type, nfrags, [None, seq_lens_buf]),
        )
        return pa.Table.from_arrays([*out_columns, seq_lengths_arr], names=[*table.column_names, "seq_lengths"])
    finally:
        if handle:
            lib.halo_bfd_materialize(handle, 0, None, None, None, None, None, None, None, 0, 0, 0, 0, 1)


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

    if examples.num_rows >= 64 and seq_length <= _BITMASK_MAX_SEQ_LENGTH:
        native_packed = pack_bfd_batches_native(
            examples, seq_length, on_seq_length_overflow, batch_rows=examples.num_rows, num_proc=1
        )
        if native_packed is not None:
            return native_packed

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
