#!/usr/bin/env python
"""Bit-exact parity and edge-case tests for batched raw-text tokenization (:mod:`halo.data.pipeline.fast_text_encoding`)."""

import hashlib
import multiprocessing as mp
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline._native_data import get_native_lib
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.fast_text_encoding import (
    _encode_fork_parallel,
    _output_schema,
    _raw_text_backend,
    _read_unmodified_tokenizer_json_bytes,
    _try_build_regex_cache_spec,
    encode_text_dataset_to_cache,
    lower_unicode_regex_to_ascii,
)
from halo.data.pipeline.map_cache_key import _fast_stamped_tokenizer_sig
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import _stamp_local_tokenizer_json
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import _read_parquet_fast
from tests.common.tiny_models import word_level_tokenizer

# Exact pre-tokenizer regexes of the Mistral/Nemotron, GPT-OSS/Inkling2, and Qwen3 families.
_MISTRAL_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_O200K_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN3_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_TRICKY_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "",
    None,
    "   leading   and   trailing   spaces   \n\n\r\n\t  1234567890",
    "don't I'm we're they've he'll she'd CAN'T IT'S 'starting NASA's HTTPServer",
    "!!a ?A 12345 a/b/c... --- (foo) [bar] <tag> x < y",
    "Mixed ASCII and Unicode: don’t “quote” — em-dash café naïve e\u0301 🚀🔥\nNext pure ASCII line.",
    "Embedded special <s> token and [INST] bracketed [/INST] marker </s> end.",
    "Multiple   spaces before\nnewline\nand after\nNext word with — unicode — again.",
    "ALLCAPS Word MixedCASE a1b2c3 99.9% $100 @user #tag",
    "a" * 120,
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _build_byte_level_bpe_tokenizer(
    pattern: str,
    *,
    ignore_merges: bool = True,
    nfc: bool = False,
) -> PreTrainedTokenizerFast:
    """In-process ByteLevel + Split(Regex) BPE tokenizer matching real family pipelines offline."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4}
    for ch in alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    merges: list[tuple[str, str]] = []
    # Add representative multi-byte merges so BPE actually exercises both single-token vocab hits and multi-token merges.
    for left, right in (
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "the"),
        ("i", "n"),
        ("Ġ", "in"),
        ("o", "n"),
        ("a", "n"),
        ("an", "d"),
        ("Ġ", "and"),
        ("e", "r"),
        ("r", "e"),
        ("o", "u"),
        ("Ġ", "a"),
        ("a", "a"),
        ("aa", "aa"),
    ):
        merged = left + right
        if left in vocab and right in vocab and merged not in vocab:
            vocab[merged] = len(vocab)
            merges.append((left, right))

    backend = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    if nfc:
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    backend.add_special_tokens(
        [
            AddedToken("<s>", special=True),
            AddedToken("</s>", special=True),
            AddedToken("[INST]", special=True),
            AddedToken("[/INST]", special=True),
        ]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
    )


def _reference_tokenize(
    texts: list,
    tokenizer,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
) -> dict[str, list[list[int]]]:
    """Reference single-row baseline using :func:`build_text_row_processor` + :func:`is_valid_example`."""
    row_fn = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=max_length,
        text_field="text",
        append_eos=append_eos,
        truncate=truncate,
    )
    ids: list[list[int]] = []
    masks: list[list[int]] = []
    for text in texts:
        row = row_fn({"text": text})
        if is_valid_example(row):
            ids.append(row["input_ids"])
            masks.append(row["attention_mask"])
    if include_attention_mask:
        return {"input_ids": ids, "attention_mask": masks}
    return {"input_ids": ids}


class _SlowWhitespaceTokenizer:
    """Minimal slow/custom tokenizer whose ``__call__`` accepts only a single ``str``."""

    name_or_path = "fake/slow"
    vocab_size = 1000
    eos_token_id = 7
    is_fast = False

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=False, truncation=False, **kwargs):
        assert isinstance(text, str), "slow tokenizer expects single string input"
        ids = [10 + (sum(ord(ch) for ch in w) % 97) for w in text.split()]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@pytest.mark.parametrize(
    ("pattern", "ignore_merges", "nfc"),
    [
        (_MISTRAL_REGEX, True, False),
        (_O200K_REGEX, True, False),
        (_QWEN3_REGEX, False, True),
    ],
    ids=["mistral-nemotron", "gpt-oss-inkling2", "qwen3-nfc"],
)
@pytest.mark.parametrize("pack_sequences", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
def test_regex_fast_path_matches_single_row_baseline_bit_for_bit(
    pattern, ignore_merges, nfc, pack_sequences, append_eos
):
    """The verified ASCII + non-ASCII island fast path activates on all three family regexes and matches bit for bit."""
    tokenizer = _build_byte_level_bpe_tokenizer(pattern, ignore_merges=ignore_merges, nfc=nfc)
    assert _try_build_regex_cache_spec(tokenizer) is not None, "anti-vacuity: regex fast path must activate"

    dataset = Dataset.from_dict({"text": _TRICKY_TEXTS, "id": [str(i) for i in range(len(_TRICKY_TEXTS))]})
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        max_length=24,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=1,
    )

    got = tokenize_dataset(dataset, tokenizer, config)
    expected = _reference_tokenize(
        _TRICKY_TEXTS,
        tokenizer,
        max_length=24,
        append_eos=append_eos,
        truncate=not pack_sequences,
        include_attention_mask=not pack_sequences,
    )

    assert sorted(got.column_names) == sorted(expected)
    assert ("attention_mask" in got.column_names) is (not pack_sequences)
    assert got[:] == expected


def test_non_regex_fast_tokenizer_and_slow_tokenizer_match_baseline():
    """Fast tokenizers without Split(Regex)+ByteLevel and slow single-string tokenizers both match bit for bit."""
    word_tok = word_level_tokenizer(["hello", "world", "foo", "bar"])
    assert _try_build_regex_cache_spec(word_tok) is None, (
        "WordLevel tokenizer must fall back to Rust encode_batch_fast"
    )

    texts = ["hello world", "", "foo bar hello world foo", None, "bar"]
    dataset = Dataset.from_dict({"text": texts})

    for tok in (word_tok, _SlowWhitespaceTokenizer()):
        for pack_sequences in (True, False):
            config = PreprocessingConfig(
                model_name_or_path="fake/model",
                mode="text",
                max_length=4,
                pack_sequences=pack_sequences,
                num_proc=1,
            )
            got = tokenize_dataset(dataset, tok, config)
            expected = _reference_tokenize(
                texts,
                tok,
                max_length=4,
                append_eos=True,
                truncate=not pack_sequences,
                include_attention_mask=not pack_sequences,
            )
            assert got[:] == expected


def test_dataset_with_indices_view_tokenizes_selected_rows_only():
    """Sliced/split datasets carry ``_indices``; tokenization must read only the view's rows in order."""
    tokenizer = _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX)
    full = Dataset.from_dict({"text": [f"Document number {i} — café {i}" for i in range(40)]})
    selected = full.select([35, 2, 19, 0, 27])
    assert selected._indices is not None

    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, pack_sequences=True)
    got = tokenize_dataset(selected, tokenizer, config)
    expected = _reference_tokenize(
        selected["text"],
        tokenizer,
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
    )
    assert got[:] == expected


def test_missing_text_field_and_all_empty_rows_raise_loud():
    """Both missing ``text_field`` and all-empty rows raise the exact empty-split diagnostic."""
    tokenizer = _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX)
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=32, num_proc=1)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"other": ["hello", "world"]}), tokenizer, config)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None, ""]}), tokenizer, config)


def test_fork_parallel_path_matches_single_process_and_reloads_manifest(tmp_path):
    """Dynamic work-stealing fork workers produce identical ordered rows and reload from their shard manifest."""
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("fork start method unavailable")

    tokenizer = _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX)
    texts = [
        _TRICKY_TEXTS[i % len(_TRICKY_TEXTS)] if i % 7 != 0 else f"Row {i}: don’t stop — keep going {i * 3}."
        for i in range(3600)
    ]
    dataset = Dataset.from_dict({"text": texts})
    spec = _try_build_regex_cache_spec(tokenizer)
    assert spec is not None
    backend = tokenizer.backend_tokenizer
    schema = _output_schema(include_attention_mask=False)

    cache_file = str(tmp_path / "fork_cache.arrow")
    with _raw_text_backend(backend, split_special_tokens=False):
        parallel = _encode_fork_parallel(
            col=dataset.data.column("text"),
            indices=None,
            n_rows=len(dataset),
            tokenizer=tokenizer,
            backend=backend,
            regex_spec=spec,
            cap=None,
            eos_id=tokenizer.eos_token_id,
            include_attention_mask=False,
            schema=schema,
            cache_file_name=cache_file,
            num_proc=2,
        )
    single_cache = str(tmp_path / "single_cache.arrow")
    single = encode_text_dataset_to_cache(
        dataset,
        tokenizer,
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        cache_file_name=single_cache,
        load_from_cache_file=False,
        num_proc=1,
    )
    assert parallel[:] == single[:]

    # Reloading through cache hit reads the published shard manifest without recomputing.
    assert os.path.isfile(f"{cache_file}.shards.json")
    reloaded = encode_text_dataset_to_cache(
        dataset,
        tokenizer,
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        cache_file_name=cache_file,
        load_from_cache_file=True,
        num_proc=1,
    )
    assert reloaded[:] == single[:]

    # Multi-shard ConcatenationTable flows cleanly through coordinated_pack with identical packed rows.
    packed_parallel = coordinated_pack(parallel, seq_length=64, strategy="bfd", num_proc=1)
    packed_single = coordinated_pack(single, seq_length=64, strategy="bfd", num_proc=1)
    assert packed_parallel[:] == packed_single[:]


def test_encode_preserves_backend_tokenizer_serialized_state(tmp_path):
    """Tokenization must not leave ``truncation``/``padding`` mutated on ``backend_tokenizer`` (preserves tokenizer_sha256)."""
    tokenizer = _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX)
    tokenizer.backend_tokenizer.enable_truncation(max_length=128)
    tokenizer.backend_tokenizer.enable_padding(pad_id=tokenizer.eos_token_id, pad_token="<eos>")
    before = tokenizer.backend_tokenizer.to_str()

    dataset = Dataset.from_dict({"text": ["Hello world!", "Second row with café."]})
    encode_text_dataset_to_cache(
        dataset,
        tokenizer,
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        cache_file_name=str(tmp_path / "preserve_state.arrow"),
        load_from_cache_file=False,
        num_proc=1,
    )
    assert tokenizer.backend_tokenizer.to_str() == before


def test_lower_unicode_regex_returns_none_for_unsupported_unicode_class():
    """An unknown Unicode property must decline lowering cleanly instead of producing a wrong ASCII pattern."""
    assert lower_unicode_regex_to_ascii(r"\p{Han}+") is None
    assert lower_unicode_regex_to_ascii(_MISTRAL_REGEX) is not None
    assert lower_unicode_regex_to_ascii(_O200K_REGEX) is not None
    assert lower_unicode_regex_to_ascii(_QWEN3_REGEX) is not None


@pytest.mark.parametrize(
    ("pattern", "ignore_merges", "nfc"),
    [
        (_MISTRAL_REGEX, True, False),
        (_O200K_REGEX, True, False),
        (_QWEN3_REGEX, False, True),
    ],
    ids=["mistral-nemotron", "gpt-oss-inkling2", "qwen3-nfc"],
)
def test_native_bpe_matches_python_fallback_bit_for_bit(pattern, ignore_merges, nfc, monkeypatch, tmp_path):
    """When native C99 acceleration is available, it produces bit-identical IDs to the Python fallback."""
    if get_native_lib() is None:
        pytest.skip("C99 native acceleration unavailable")

    tokenizer = _build_byte_level_bpe_tokenizer(pattern, ignore_merges=ignore_merges, nfc=nfc)
    texts = [
        *_TRICKY_TEXTS,
        "don’t “hello” — world – café Éclair Übung niño €100 £50 ©2026 ® · 90° • x² ↑ ±1",
        "a\u00a0b   !  \t!  foo.\n/bar  foo.\n/\n  日本語テスト  " + "a" * 100,
    ]
    dataset = Dataset.from_dict({"text": texts})

    for pack_sequences in (True, False):
        cfg = PreprocessingConfig(
            model_name_or_path="fake/model",
            mode="text",
            max_length=32,
            append_eos=True,
            pack_sequences=pack_sequences,
            num_proc=2,
        )
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"native_{pack_sequences}"))
        got_native = tokenize_dataset(dataset, tokenizer, cfg)
        expected = _reference_tokenize(
            texts,
            tokenizer,
            max_length=32,
            append_eos=True,
            truncate=not pack_sequences,
            include_attention_mask=not pack_sequences,
        )
        assert got_native[:] == expected


def test_native_parquet_reader_matches_pyarrow_and_falls_back_on_nulls(tmp_path):
    """Parallel C99 Snappy Parquet decoding matches ``pq.read_table`` bit for bit and falls back on nulls/ints."""
    texts = [f"Doc {i}: don’t “quote” — café {i * 7} " + ("abc " * (i % 17)) for i in range(2500)]
    ids = [f"id-{i:05d}" for i in range(2500)]
    tbl = pa.table({"id": pa.array(ids, type=pa.string()), "text": pa.array(texts, type=pa.string())})
    pq_path = str(tmp_path / "sample.parquet")
    pq.write_table(tbl, pq_path, compression="SNAPPY", use_dictionary=True)

    got, fp = _read_parquet_fast(pq_path)
    assert got.equals(pq.read_table(pq_path))
    if fp is not None:
        assert len(fp) == 32

    # Nullable column with actual nulls must fall back cleanly and match PyArrow.
    null_tbl = pa.table({"text": pa.array(["hello", None, "world"], type=pa.string())})
    null_path = str(tmp_path / "nulls.parquet")
    pq.write_table(null_tbl, null_path, compression="SNAPPY")
    got_null, _ = _read_parquet_fast(null_path)
    assert got_null.equals(pq.read_table(null_path))


def _save_and_stamp_tokenizer(tmp_path, name: str, tokenizer: PreTrainedTokenizerFast) -> PreTrainedTokenizerFast:
    model_dir = tmp_path / name
    model_dir.mkdir()
    tj_path = model_dir / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(tj_path))
    digest = hashlib.md5(tj_path.read_bytes()).hexdigest()[:16]
    _stamp_local_tokenizer_json(tokenizer, str(model_dir), [digest])
    assert _read_unmodified_tokenizer_json_bytes(tokenizer, tokenizer.backend_tokenizer) is not None
    assert _fast_stamped_tokenizer_sig(tokenizer, tokenizer.backend_tokenizer) == digest
    return tokenizer


def test_unmodified_tokenizer_json_shortcut_rejects_same_size_in_memory_mutations(tmp_path):
    """Same-count in-memory mutations must invalidate the on-disk ``tokenizer.json`` shortcut and preserve parity."""
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Hello <s> world [INST] café e\u0301 [/INST] </s>",
        "aaaa and the quick test 12345",
    ]
    dataset = Dataset.from_dict({"text": sample_texts})

    # 1. Replacing normalizer (same vocab & added-token counts)
    tok = _save_and_stamp_tokenizer(tmp_path, "norm", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    tok.backend_tokenizer.normalizer = normalizers.Lowercase()
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None
    cfg = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, pack_sequences=True)
    assert tokenize_dataset(dataset, tok, cfg)[:] == _reference_tokenize(
        sample_texts, tok, max_length=64, append_eos=True, truncate=False, include_attention_mask=False
    )

    # 2. Replacing pre_tokenizer (same vocab & added-token counts)
    tok = _save_and_stamp_tokenizer(tmp_path, "pre", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN3_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None
    assert tokenize_dataset(dataset, tok, cfg)[:] == _reference_tokenize(
        sample_texts, tok, max_length=64, append_eos=True, truncate=False, include_attention_mask=False
    )

    # 3. Replacing post_processor or decoder (same counts)
    tok = _save_and_stamp_tokenizer(tmp_path, "post_dec", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    tok.backend_tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None

    tok = _save_and_stamp_tokenizer(tmp_path, "dec", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    tok.backend_tokenizer.decoder = decoders.ByteLevel()
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None

    # 4. Enabling truncation / padding invalidates the raw file shortcut (while map_cache_key still ignores call state)
    tok = _save_and_stamp_tokenizer(tmp_path, "trunc_pad", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    tok.backend_tokenizer.enable_truncation(max_length=16)
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is not None
    tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.enable_padding(pad_id=tok.eos_token_id, pad_token="</s>")
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is not None

    # 5. Overwriting an existing added token's flags without changing len(get_added_tokens_decoder())
    tok = _save_and_stamp_tokenizer(tmp_path, "added_flags", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    n_added_before = len(tok.backend_tokenizer.get_added_tokens_decoder())
    tok.backend_tokenizer.add_tokens([AddedToken("<s>", special=False, lstrip=True, rstrip=True)])
    assert len(tok.backend_tokenizer.get_added_tokens_decoder()) == n_added_before
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None
    assert tokenize_dataset(dataset, tok, cfg)[:] == _reference_tokenize(
        sample_texts, tok, max_length=64, append_eos=True, truncate=False, include_attention_mask=False
    )

    # 6. Replacing backend.model with a same-size BPE having different merges (identical vocab size & added count!)
    tok = _save_and_stamp_tokenizer(tmp_path, "same_size_bpe", _build_byte_level_bpe_tokenizer(_MISTRAL_REGEX))
    base_vocab = tok.backend_tokenizer.get_vocab(with_added_tokens=False)
    tok.backend_tokenizer.model = BPE(vocab=base_vocab, merges=[], ignore_merges=False)
    assert tok.backend_tokenizer.get_vocab_size(with_added_tokens=False) == len(base_vocab)
    assert _read_unmodified_tokenizer_json_bytes(tok, tok.backend_tokenizer) is None
    assert _fast_stamped_tokenizer_sig(tok, tok.backend_tokenizer) is None
    assert tokenize_dataset(dataset, tok, cfg)[:] == _reference_tokenize(
        sample_texts, tok, max_length=64, append_eos=True, truncate=False, include_attention_mask=False
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
