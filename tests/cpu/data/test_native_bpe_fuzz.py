#!/usr/bin/env python
"""Seeded differential Unicode fuzz tests comparing the C99 ByteLevel-BPE encoder against HuggingFace ``tokenizers``."""

import glob
import os
import random

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE, Unigram
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline._native_data import (
    PATTERN_MISTRAL,
    PATTERN_O200K,
    PATTERN_QWEN3,
    build_safe_bmp_cls_table,
    get_native_lib,
)
from halo.data.pipeline.fast_text_encoding import (
    _encode_arrow_chunk_native,
    _output_schema,
    _raw_text_backend,
    _try_build_native_bpe_model,
    encode_text_dataset_to_cache,
)

# Exact HF Split regexes matching Mistral/Nemotron, o200k/GPT-OSS/Inkling-2, and Qwen3.
_FAMILY_REGEXES = (
    (
        "mistral-nemotron",
        PATTERN_MISTRAL,
        (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
            r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
    ),
    (
        "o200k-gptoss-inkling2",
        PATTERN_O200K,
        (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
            r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
    ),
    (
        "qwen3",
        PATTERN_QWEN3,
        (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
            r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
    ),
)

_UNICODE_ATOMS = (
    *list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
    *list(" \t\r\n\v\f'\"!@#$%^&*()_+-=[]{}|;:,./<>?~`\\"),
    "'s",
    "'t",
    "'re",
    "'ve",
    "'m",
    "'ll",
    "'d",
    "'S",
    "'T",
    "'RE",
    "'VE",
    "'M",
    "'LL",
    "'D",
    "\r\n",
    "\n\r",
    "   ",
    "\t\t",
    "///",
    "\n/",
    "\r\n/",
    # Latin, Greek, Cyrillic, European punctuation/symbols in the verified BMP table
    "é",
    "É",
    "ü",
    "ß",
    "ñ",
    "Ω",
    "λ",
    "Д",
    "я",
    "—",
    "–",
    "‘",
    "’",
    "“",
    "”",
    "€",
    "£",
    "°",
    "²",
    "ﬁ",
    "№",
    "±",
    "↑",
    # Non-ASCII whitespace, zero-width, control chars, and combining diacritical marks
    "\u00a0",
    "\u200b",
    "\u200d",
    "\u2028",
    "\u2029",
    "\u0085",
    "\ufeff",
    "\u0301",
    "\u0308",
    "\u0300",
    "\u0327",
    "e\u0301",
    "s\u0301",
    "a\u0301\u0308",
    "\x00",
    "\x01",
    "\x07",
    "\x1b",
    "\x7f",
    # CJK, CJK Extension B (astral U+20000+), RTL/Indic, emoji, skin tones, ZWJ & flag sequences
    "日本語",
    "中文",
    "한국어",
    "العربية",
    "हिन्दी",
    "𠀀",
    "𠀁",
    "𠮷",
    "🚀",
    "🔥",
    "👨‍👩‍👧‍👦",
    "🇺🇸",
    "🇯🇵",
    "🏳️‍🌈",
    "👍🏽",
)


def _build_synthetic_bpe_tokenizer(
    pattern: str,
    *,
    ignore_merges: bool,
    nfc: bool,
    extra_added_tokens: tuple[AddedToken, ...] = (),
) -> PreTrainedTokenizerFast:
    """Build an offline ByteLevel-BPE fast tokenizer exercising repeated, overlapping, and multi-byte merges."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4}
    for ch in alphabet:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    merges: list[tuple[str, str]] = []
    for left, right in (
        ("a", "a"),
        ("aa", "a"),
        ("aa", "aa"),
        ("aaaa", "a"),
        ("Ġ", "a"),
        ("Ġa", "a"),
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "the"),
        ("a", "n"),
        ("an", "d"),
        ("Ġ", "and"),
        ("i", "n"),
        ("Ġ", "in"),
        ("'", "s"),
        ("'", "t"),
        ("r", "e"),
        ("'", "re"),
        ("0", "0"),
        ("00", "0"),
        ("!", "!"),
        ("!!", "!"),
        ("Ġ", "!"),
        ("Ġ", "Ġ"),
        ("ĠĠ", "ĠĠ"),
        ("Ã", "©"),  # UTF-8 bytes of 'é' in ByteLevel alphabet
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
    if extra_added_tokens:
        backend.add_tokens(list(extra_added_tokens))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
    )


def _generate_adversarial_corpus(seed: int, n_random: int, added_contents: list[str]) -> list[str]:
    """Deterministic corpus covering Unicode edge cases, long runs, contractions, control chars, and added tokens."""
    rng = random.Random(seed)
    texts: list[str] = [
        "",
        " ",
        "\n",
        "\r\n",
        "\t",
        "\x00",
        "don't I'm we're they've he'll she'd CAN'T IT'S WE'RE THEY'VE HE'LL SHE'D 'starting 's't're",
        "s\u0301 's\u0301 don't\u0301 CAN'T\u0301 e\u0301\u0308 a\u0301 b\u0301",
        "👨‍👩‍👧‍👦🇺🇸🏳️‍🌈👍🏽𠀀𠀁𠮷日本語中文한국어العربيةहिन्दी",
        "a 👨‍👩‍👧‍👦 b\nc 🇺🇸 d\r\ne 𠀀 f",
        " " * 140 + "word",
        " " * 140 + "\n",
        " " * 140,
        "\t" * 120 + "x",
        "0" * 160,
        "9" * 130 + "a" * 130,
        "a" * 200,
        " " + "a" * 200,
        "!" * 150 + "\r\n/" * 25,
        "\r\n\r\n\n\r\t \v\f" * 15,
        "a\u00a0b\u200bc\u200dd\u2028e\u2029f\u0085g\ufeffh",
        " \x00 \x01 a\x00b !\x00/ \r\x00\n \x1b[31mred\x1b[0m \x7f",
        "foo.\n/bar  foo.\n/\n  !//\r\n/baz",
    ]
    for tok in added_contents[:12]:
        texts.append(f"before{tok}after")
        texts.append(f"a {tok} 👨‍👩‍👧‍👦\n{tok}e\u0301 {tok}")
    for _ in range(n_random):
        length = rng.randint(1, 48)
        texts.append("".join(rng.choices(_UNICODE_ATOMS, k=length)))
    return texts


@pytest.mark.parametrize(
    ("family_name", "expected_pat_id", "pattern"), _FAMILY_REGEXES, ids=[f[0] for f in _FAMILY_REGEXES]
)
@pytest.mark.parametrize("ignore_merges", [True, False], ids=["ignore_merges", "apply_merges"])
@pytest.mark.parametrize("nfc", [False, True], ids=["no_nfc", "nfc"])
def test_native_bpe_differential_unicode_fuzz(family_name, expected_pat_id, pattern, ignore_merges, nfc):
    """Seeded differential fuzz against HuggingFace ``tokenizers`` across all 3 regex families and BPE modes."""
    if get_native_lib() is None:
        pytest.skip("C99 native acceleration unavailable")

    # Include >4 trigger bytes, 1-byte, 2-byte, multi-byte, non-ASCII, and flagged added tokens.
    extra_added = (
        AddedToken("@", special=False),
        AddedToken("<|", special=True),
        AddedToken("<|endoftext|>", special=True),
        AddedToken("§tok§", special=False),
        AddedToken("🚀tok", special=False),
        AddedToken("SPECIAL_WORD", single_word=True, lstrip=True, rstrip=True, special=False),
    )
    tokenizer = _build_synthetic_bpe_tokenizer(
        pattern, ignore_merges=ignore_merges, nfc=nfc, extra_added_tokens=extra_added
    )
    model = _try_build_native_bpe_model(tokenizer)
    assert model is not None, f"anti-vacuity: native C99 BPE must activate for {family_name}"
    assert model.pattern_id == expected_pat_id
    assert model.enable_bmp is (not nfc)

    backend = tokenizer.backend_tokenizer
    added_contents = [tok.content for tok in backend.get_added_tokens_decoder().values()]
    texts = _generate_adversarial_corpus(seed=20261203 + expected_pat_id, n_random=350, added_contents=added_contents)
    # Mix None/empty rows to exercise validity-bitmap and inline empty-row filtering alongside non-empty rows.
    mixed_texts: list[str | None] = []
    for idx, txt in enumerate(texts):
        if idx % 29 == 0:
            mixed_texts.append(None)
        mixed_texts.append(txt)

    schema = _output_schema(include_attention_mask=False)
    for arr in (
        pa.array(mixed_texts, type=pa.string()),
        pa.array(mixed_texts, type=pa.large_string()),
        pa.array(["prefix_pad_0", "prefix_pad_1", *mixed_texts], type=pa.string()).slice(2),
    ):
        for cap, eos_id in ((None, None), (16, tokenizer.eos_token_id), (1, None)):
            with _raw_text_backend(backend, split_special_tokens=False):
                expected: list[list[int]] = []
                non_empty = [t for t in mixed_texts if isinstance(t, str) and t]
                encs = backend.encode_batch_fast(non_empty, add_special_tokens=False)
                for enc in encs:
                    ids = enc.ids[:cap] if cap is not None else list(enc.ids)
                    if eos_id is not None:
                        ids.append(eos_id)
                    if ids:
                        expected.append(ids)

                batch, kept = _encode_arrow_chunk_native(
                    arr,
                    indices_arr=None,
                    model=model,
                    backend=backend,
                    cap=cap,
                    eos_id=eos_id,
                    include_attention_mask=False,
                    schema=schema,
                    num_threads=4,
                )
            actual = batch.column(0).to_pylist() if batch is not None else []
            assert kept == len(expected)
            assert actual == expected


@pytest.mark.parametrize(
    ("family_name", "expected_pat_id", "pattern"), _FAMILY_REGEXES, ids=[f[0] for f in _FAMILY_REGEXES]
)
def test_native_bpe_all_mapped_bmp_codepoints_match_rust(family_name, expected_pat_id, pattern):
    """Every single codepoint mapped in ``build_safe_bmp_cls_table()`` matches Rust ``tokenizers`` in 8 contexts."""
    if get_native_lib() is None:
        pytest.skip("C99 native acceleration unavailable")

    tokenizer = _build_synthetic_bpe_tokenizer(pattern, ignore_merges=True, nfc=False)
    model = _try_build_native_bpe_model(tokenizer)
    assert model is not None and model.enable_bmp
    assert model.pattern_id == expected_pat_id

    bmp_tbl = build_safe_bmp_cls_table()
    mapped_cps = [cp for cp in range(65536) if bmp_tbl[cp] != 0]
    assert len(mapped_cps) > 2500

    texts: list[str] = []
    for i in range(0, len(mapped_cps), 24):
        chunk = mapped_cps[i : i + 24]
        texts.append(
            " ".join(
                f"a{chr(c)}b A{chr(c)}B !{chr(c)}! 1{chr(c)}2 \n{chr(c)} {chr(c)}'s {chr(c)}/\n{chr(c)}" for c in chunk
            )
        )
        texts.append("".join(chr(c) for c in chunk))

    backend = tokenizer.backend_tokenizer
    arr = pa.array(texts, type=pa.string())
    schema = _output_schema(include_attention_mask=False)
    with _raw_text_backend(backend, split_special_tokens=False):
        expected = [enc.ids for enc in backend.encode_batch_fast(texts, add_special_tokens=False)]
        batch, _ = _encode_arrow_chunk_native(
            arr,
            indices_arr=None,
            model=model,
            backend=backend,
            cap=None,
            eos_id=None,
            include_attention_mask=False,
            schema=schema,
            num_threads=4,
        )
    assert batch is not None
    assert batch.column(0).to_pylist() == expected


def test_non_bytelevel_fast_tokenizer_gemma_style_falls_back_bit_identically(tmp_path):
    """Non-ByteLevel fast tokenizers (such as Gemma 4 / SentencePiece-Unigram) decline C99 and match bit for bit."""
    vocab = [
        ("<unk>", 0.0),
        ("▁", -1.0),
        ("a", -1.0),
        ("b", -1.0),
        ("c", -1.0),
        ("▁the", -0.5),
        ("e", -1.0),
        ("h", -1.0),
        ("t", -1.0),
        ("!", -1.0),
        ("\n", -1.0),
    ]
    backend = Tokenizer(Unigram(vocab, unk_id=0))
    backend.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="!")
    assert _try_build_native_bpe_model(tokenizer) is None

    texts = ["the abc!", "", None, "a\nb c", "café 🚀 𠀀 👨‍👩‍👧‍👦"]
    ds = Dataset.from_dict({"text": texts})
    got = encode_text_dataset_to_cache(
        ds,
        tokenizer,
        max_length=32,
        append_eos=True,
        truncate=True,
        include_attention_mask=True,
        cache_file_name=str(tmp_path / "unigram.arrow"),
        load_from_cache_file=False,
        num_proc=1,
    )
    expected_ids: list[list[int]] = []
    for t in texts:
        if isinstance(t, str) and t:
            ids = tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"][:31]
            ids.append(tokenizer.eos_token_id)
            expected_ids.append(ids)
    assert got["input_ids"] == expected_ids
    assert got["attention_mask"] == [[1] * len(row) for row in expected_ids]


def test_native_bpe_indices_view_and_cached_real_tokenizers():
    """Verify non-monotonic ``indices_arr`` gather and opportunistically fuzz any locally cached Hub tokenizers."""
    if get_native_lib() is None:
        pytest.skip("C99 native acceleration unavailable")

    # 1. Non-monotonic indices_arr on synthetic Mistral tokenizer
    tokenizer = _build_synthetic_bpe_tokenizer(_FAMILY_REGEXES[0][2], ignore_merges=True, nfc=False)
    model = _try_build_native_bpe_model(tokenizer)
    assert model is not None
    corpus = _generate_adversarial_corpus(seed=99, n_random=80, added_contents=["<s>", "</s>", "[INST]"])
    arr = pa.array(corpus, type=pa.string())
    rng = random.Random(123)
    idxs = [rng.randrange(len(corpus)) for _ in range(120)]
    indices_arr = np.asarray(idxs, dtype=np.int64)
    schema = _output_schema(include_attention_mask=False)
    backend = tokenizer.backend_tokenizer
    with _raw_text_backend(backend, split_special_tokens=False):
        selected_nonempty = [corpus[i] for i in idxs if corpus[i]]
        expected = [enc.ids for enc in backend.encode_batch_fast(selected_nonempty, add_special_tokens=False)]
        batch, _ = _encode_arrow_chunk_native(
            arr,
            indices_arr=indices_arr,
            model=model,
            backend=backend,
            cap=None,
            eos_id=None,
            include_attention_mask=False,
            schema=schema,
            num_threads=4,
        )
    assert batch is not None
    assert batch.column(0).to_pylist() == expected

    # 2. Opportunistically fuzz any locally cached real Hub ByteLevel-BPE tokenizers (offline, no downloads).
    hf_hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    model_globs = (
        "models--mistralai--Mistral-Small-4-119B-2603",
        "models--openai--gpt-oss-20b",
        "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "models--thinkingmachines--Inkling-2-Mini",
        "models--Qwen--Qwen3-4B",
    )
    for repo_dir in model_globs:
        matches = glob.glob(os.path.join(hf_hub, repo_dir, "snapshots", "*", "tokenizer.json"))
        if not matches:
            continue
        real_backend = Tokenizer.from_file(matches[0])
        real_tok = PreTrainedTokenizerFast(tokenizer_object=real_backend)
        real_model = _try_build_native_bpe_model(real_tok)
        assert real_model is not None, f"Native BPE failed to activate on cached {repo_dir}"
        added = [tok.content for tok in real_backend.get_added_tokens_decoder().values()]
        real_corpus = [t for t in _generate_adversarial_corpus(seed=777, n_random=120, added_contents=added) if t]
        real_arr = pa.array(real_corpus, type=pa.string())
        with _raw_text_backend(real_backend, split_special_tokens=False):
            exp = [enc.ids for enc in real_backend.encode_batch_fast(real_corpus, add_special_tokens=False)]
            got_batch, _ = _encode_arrow_chunk_native(
                real_arr,
                indices_arr=None,
                model=real_model,
                backend=real_backend,
                cap=None,
                eos_id=None,
                include_attention_mask=False,
                schema=schema,
                num_threads=4,
            )
        assert got_batch is not None
        assert got_batch.column(0).to_pylist() == exp, f"Divergence on cached real tokenizer {repo_dir}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
