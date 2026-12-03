#!/usr/bin/env python
"""Bit-exact parity tests for :func:`halo.data.pipeline.sequence_packing.pack_bfd_table` against TRL's ``_pack_bfd``."""

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline.sequence_packing import _BITMASK_MAX_SEQ_LENGTH, pack_bfd_table


def _random_table(
    seed: int,
    num_rows: int,
    seq_length: int,
    *,
    value_type: pa.DataType,
    list_type_fn,
    extra_column: bool = True,
) -> pa.Table:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(0, int(seq_length * 1.6), size=num_rows)
    if num_rows >= 40:
        lengths[:8] = 0
        lengths[8:16] = seq_length
        lengths[16:24] = 1
        lengths[24:32] = seq_length * 2 + 3
        lengths[32:40] = seq_length // 2
    input_ids = [rng.integers(0, 50_000, size=int(length)).tolist() for length in lengths]
    arrays = {"input_ids": pa.array(input_ids, type=list_type_fn(value_type))}
    if extra_column:
        labels = [rng.integers(-100, 50_000, size=int(length)).tolist() for length in lengths]
        arrays["labels"] = pa.array(labels, type=list_type_fn(value_type))
    return pa.table(arrays)


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("value_type", [pa.int32(), pa.int64()], ids=["int32", "int64"])
@pytest.mark.parametrize("list_type_fn", [pa.list_, pa.large_list], ids=["list", "large_list"])
@pytest.mark.parametrize("seq_length", [16, 64, 512])
def test_pack_bfd_table_matches_trl_bit_for_bit(overflow, value_type, list_type_fn, seq_length):
    """Randomized lengths, exact fits, ties, empty rows, overflow and multi-column tables match TRL identically."""
    table = _random_table(42, 400, seq_length, value_type=value_type, list_type_fn=list_type_fn)

    ref = _pack_bfd(table, seq_length=seq_length, on_seq_length_overflow=overflow)
    got = pack_bfd_table(table, seq_length=seq_length, on_seq_length_overflow=overflow)

    assert got.schema.equals(ref.schema), f"schema mismatch:\n{got.schema}\nvs\n{ref.schema}"
    assert got.equals(ref), f"packed rows diverge from TRL ({overflow}, {value_type}, {seq_length})"


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_table_handles_sliced_and_chunked_tables(overflow):
    """Non-zero Arrow slice offsets and multi-chunk tables must match TRL without offset drift."""
    part_a = _random_table(1, 180, 64, value_type=pa.int32(), list_type_fn=pa.list_)
    part_b = _random_table(2, 180, 64, value_type=pa.int32(), list_type_fn=pa.list_)
    chunked = pa.concat_tables([part_a, part_b])
    sliced = chunked.slice(73, 210)

    for candidate in (chunked, sliced, part_a.slice(19, 120)):
        ref = _pack_bfd(candidate, seq_length=64, on_seq_length_overflow=overflow)
        got = pack_bfd_table(candidate, seq_length=64, on_seq_length_overflow=overflow)
        assert got.schema.equals(ref.schema)
        assert got.equals(ref)


def test_pack_bfd_table_segment_tree_fallback_matches_trl():
    """Budgets above the bitmask threshold route through the segment-tree binner and match TRL bit for bit."""
    seq_length = _BITMASK_MAX_SEQ_LENGTH + 32
    rng = np.random.default_rng(7)
    lengths = [seq_length, seq_length // 2, seq_length // 2, 128, seq_length + 50, 128, 30_000, 35_000]
    ids = [rng.integers(0, 1000, size=length).tolist() for length in lengths]
    table = pa.table({"input_ids": pa.array(ids, type=pa.list_(pa.int32()))})

    for overflow in ("truncate", "split"):
        ref = _pack_bfd(table, seq_length=seq_length, on_seq_length_overflow=overflow)
        got = pack_bfd_table(table, seq_length=seq_length, on_seq_length_overflow=overflow)
        assert got.schema.equals(ref.schema)
        assert got.equals(ref)


def test_pack_bfd_table_handles_empty_and_all_empty_tables():
    """Zero-row and all-empty-sequence batches return a validly typed empty table."""
    for list_fn, expected_len_type in ((pa.list_, pa.int32()), (pa.large_list, pa.int64())):
        all_empty = pa.table({"input_ids": pa.array([[], [], []], type=list_fn(pa.int32()))})
        zero_rows = pa.table({"input_ids": pa.array([], type=list_fn(pa.int32()))})
        for table in (all_empty, zero_rows):
            for overflow in ("truncate", "split"):
                packed = pack_bfd_table(table, seq_length=32, on_seq_length_overflow=overflow)
                assert packed.num_rows == 0
                assert packed.schema.field("input_ids").type == list_fn(pa.int32())
                assert packed.schema.field("seq_lengths").type == pa.list_(expected_len_type)


def test_pack_bfd_table_falls_back_cleanly_on_non_primitive_and_nullable_columns():
    """Non-primitive (string) or nullable list columns delegate cleanly to TRL's ``_pack_bfd``."""
    string_table = pa.table({"tokens": pa.array([["a", "b", "c"], ["d"], ["e", "f"]], type=pa.list_(pa.string()))})
    ref = _pack_bfd(string_table, seq_length=4, on_seq_length_overflow="truncate")
    got = pack_bfd_table(string_table, seq_length=4, on_seq_length_overflow="truncate")
    assert got.equals(ref)

    nullable_table = pa.table({"input_ids": pa.array([[1, None, 2], [3, 4]], type=pa.list_(pa.int32()))})
    ref_null = _pack_bfd(nullable_table, seq_length=4, on_seq_length_overflow="truncate")
    got_null = pack_bfd_table(nullable_table, seq_length=4, on_seq_length_overflow="truncate")
    assert got_null.equals(ref_null)


def test_pack_bfd_table_rejects_invalid_overflow_mode():
    table = pa.table({"input_ids": pa.array([[1, 2, 3]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="on_seq_length_overflow"):
        pack_bfd_table(table, seq_length=4, on_seq_length_overflow="drop")


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_batches_native_matches_trl_across_multiple_batches(overflow):
    """Multi-batch parallel C99 BFD packing matches TRL's per-batch ``_pack_bfd`` bit for bit."""
    from halo.data.pipeline.sequence_packing import pack_bfd_batches_native

    table = _random_table(99, 2503, 64, value_type=pa.int32(), list_type_fn=pa.list_)
    got = pack_bfd_batches_native(table, seq_length=64, on_seq_length_overflow=overflow, batch_rows=1000, num_proc=4)
    if got is None:
        pytest.skip("C99 native acceleration unavailable")
    ref = pa.concat_tables(
        [_pack_bfd(table.slice(s, 1000), seq_length=64, on_seq_length_overflow=overflow) for s in range(0, 2503, 1000)]
    )
    assert got.schema.equals(ref.schema)
    assert got.equals(ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
