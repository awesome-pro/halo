"""Batched raw-text tokenization directly to int32 Arrow IPC streams with inline empty-row rejection."""

import contextlib
import ctypes
import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import struct
import sys
import weakref
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, concatenate_datasets
from transformers import PreTrainedTokenizerBase

from halo.data.pipeline._native_data import (
    PATTERN_MISTRAL,
    PATTERN_O200K,
    PATTERN_QWEN3,
    NativeBpeModel,
    build_native_bpe_model,
    effective_native_threads,
    get_native_lib,
)
from halo.data.pipeline.map_cache_key import tokenizer_backend_structural_signature
from halo.env import env_pinned
from halo.hardware import available_host_ram_bytes
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

logger = logging.getLogger(__name__)

# Documents encoded per Arrow RecordBatch and per sub-slice in workers.
_ENCODE_BATCH_ROWS = 1536
# Cap total sharded IPC files opened simultaneously by concatenate_datasets to stay well under ulimit -n.
_MAX_FORK_SHARDS = 128
# Below this row count, in-process execution beats process-pool startup.
_MIN_PARALLEL_ROWS = 2048
# Flush a RecordBatch before approaching int32 ListArray offset limits (2^31 - 1).
_MAX_BATCH_TOKENS = 500_000_000
# Bounds on per-worker piece/island caches so multi-billion-token corpora stay in fixed RAM.
_MAX_PIECE_CACHE_ENTRIES = 500_000
_MAX_ISLAND_CACHE_ENTRIES = 100_000

_PACK_I32 = struct.Struct("<i").pack
_IPC_WRITE_OPTIONS = pa.ipc.IpcWriteOptions(use_threads=False)
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]+")

# Unicode character classes with exact ASCII equivalents in HF tokenizers Split regexes.
_ASCII_CLASS_IN_BRACKETS = {
    r"\p{L}": "A-Za-z",
    r"\p{Lu}": "A-Z",
    r"\p{Ll}": "a-z",
    r"\p{Lt}": "",
    r"\p{Lm}": "",
    r"\p{Lo}": "",
    r"\p{M}": "",
    r"\p{N}": "0-9",
}
_ASCII_CLASS_OUTSIDE = {
    r"\p{L}": "[A-Za-z]",
    r"\p{Lu}": "[A-Z]",
    r"\p{Ll}": "[a-z]",
    r"\p{N}": "[0-9]",
}

# Known duplicated prefix in Mistral / Nemotron / o200k regexes factored to avoid all-caps backtracking.
_FACTORED_PREFIX_REWRITES = (
    (
        r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*",
        r" [a-z]+|[^\r\nA-Za-z0-9]?(?:[a-z]+|[A-Z]+[a-z]*)",
    ),
    (
        r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\nA-Za-z0-9]?(?:[a-z]+|[A-Z]+[a-z]*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    ),
)

# Max text bytes processed per native C99 super-batch so int32 Arrow ListArray offsets never approach 2^31 - 1.
_MAX_NATIVE_SUPERBATCH_BYTES = 1_000_000_000
# Cap for returning ephemeral scratch Arrow tables directly in memory when dataset caching is disabled.
_MAX_IN_MEMORY_SCRATCH_BYTES = 2 << 30

# Exact HF Split regexes supported by the zero-backtracking C99 ByteLevel-BPE pre-tokenizer.
_NATIVE_REGEX_FAMILY_MAP: dict[str, int] = {
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): PATTERN_MISTRAL,
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): PATTERN_O200K,
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ): PATTERN_QWEN3,
}

# Extended verification probes covering ASCII, contractions, punctuation, BMP non-ASCII, and non-BMP islands.
_NATIVE_VERIFICATION_PROBES = (
    "".join(chr(c) for c in range(128)),
    "The quick brown fox jumps over the lazy dog. 1234567890!",
    "a   b  123   \n  \r\n\t  \nNext line  \n\nTrailing   ",
    "don't I'm we're they've he'll she'd CAN'T IT'S 'starting NASA's HTTPServer",
    "!!a ?A 12345 a/b/c... --- (foo) [bar] <tag> x < y",
    "don’t “hello” — world – café Éclair Übung niño €100 £50 ©2026 ® · 90° • x² ↑ ±1",
    "café naïve résumé e\u0301 don’t “hello” — world\nNext line 🚀🔥",
    "prefix\u2019suffix mixed\nASCII line after newline\nand another — dash here",
    "a\u00a0b   !  \t!  foo.\n/bar  foo.\n/\n  日本語テスト  " + "a" * 100,
)

# Self-test corpus run once per tokenizer to guarantee zero divergence before enabling the ASCII fast path.
_VERIFICATION_PROBES = (
    "".join(chr(c) for c in range(128)),
    "The quick brown fox jumps over the lazy dog. 1234567890!",
    "a   b  123   \n  \r\n\t  \nNext line  \n\nTrailing   ",
    "don't I'm we're they've he'll she'd CAN'T IT'S 'starting NASA's HTTPServer",
    "!!a ?A 12345 a/b/c... --- (foo) [bar] <tag> x < y",
    "café naïve résumé e\u0301 don’t “hello” — world\nNext line 🚀🔥",
    "prefix\u2019suffix mixed\nASCII line after newline\nand another — dash here",
)


def _build_byte_level_ascii_translation() -> dict[int, int]:
    """ByteLevel unicode codepoint -> ASCII byte for bytes 0..127; bytes 128..255 stay non-ASCII."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), 256))
    mapped = list(printable)
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            mapped.append(256 + extra)
            extra += 1
    b2u = dict(zip(printable, mapped, strict=True))
    return {b2u[byte]: byte for byte in range(128)}


_BYTE_LEVEL_ASCII_TRANS = _build_byte_level_ascii_translation()

# Fork-inherited read-only job state (set strictly during the fork Pool call and cleared on exit).
_fork_state: dict[str, Any] | None = None
# Per-worker warm caches keyed by worker PID so dynamic chunks reuse cached pieces without cross-fork leakage.
_worker_caches: dict[int, tuple[dict[str, bytes], dict[str, bytes]]] = {}


def lower_unicode_regex_to_ascii(pattern: str) -> str | None:
    """Lower a HuggingFace ``Split`` Unicode regex to an exact ``re.ASCII`` regex, or ``None`` if unsupported."""
    out: list[str] = []
    i, n = 0, len(pattern)
    in_bracket = False
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            if pattern[i : i + 2] == r"\p":
                end = pattern.find("}", i + 2)
                if end == -1:
                    return None
                token = pattern[i : end + 1]
                mapping = _ASCII_CLASS_IN_BRACKETS if in_bracket else _ASCII_CLASS_OUTSIDE
                if token not in mapping:
                    return None
                out.append(mapping[token])
                i = end + 1
                continue
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if ch == "[" and not in_bracket:
            in_bracket = True
            out.append(ch)
            if i + 1 < n and pattern[i + 1] == "^":
                out.append("^")
                i += 1
            if i + 1 < n and pattern[i + 1] == "]":
                out.append("]")
                i += 1
            i += 1
            continue
        if ch == "]" and in_bracket:
            in_bracket = False
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    ascii_pat = "".join(out)
    if "[]" in ascii_pat:
        return None
    for old_prefix, new_prefix in _FACTORED_PREFIX_REWRITES:
        if ascii_pat.startswith(old_prefix):
            ascii_pat = new_prefix + ascii_pat[len(old_prefix) :]
            break
    try:
        re.compile(ascii_pat, re.ASCII)
    except re.error:
        return None
    return ascii_pat


def _is_ascii_letter(ch: str) -> bool:
    code = ord(ch)
    return (65 <= code <= 90) or (97 <= code <= 122)


def _find_left_boundary(text: str, start: int, floor: int) -> int:
    """Rightmost hard boundary ``k`` in ``[floor, start)`` at ``[A-Za-z] [A-Za-z]`` or ``\\n[A-Za-z]``."""
    pos = start - 1
    while pos > floor:
        sp = text.rfind(" ", floor + 1, pos)
        nl = text.rfind("\n", floor, pos)
        cand = sp if sp > nl else nl
        if cand < 0:
            return floor
        if cand == sp:
            if cand + 1 < start and _is_ascii_letter(text[cand - 1]) and _is_ascii_letter(text[cand + 1]):
                return cand
            pos = cand
        else:
            if cand + 1 < start and _is_ascii_letter(text[cand + 1]):
                return cand + 1
            pos = cand
    return floor


def _find_right_boundary(text: str, end: int, limit: int) -> int:
    """Leftmost hard boundary ``k`` in ``[end, limit]`` at ``[A-Za-z] [A-Za-z]`` or ``\\n[A-Za-z]``."""
    pos = end
    while pos < limit:
        sp = text.find(" ", pos, limit - 1)
        nl = text.find("\n", pos, limit - 1)
        if sp < 0 and nl < 0:
            return limit
        if sp >= 0 and (nl < 0 or sp < nl):
            if sp > 0 and _is_ascii_letter(text[sp - 1]) and _is_ascii_letter(text[sp + 1]):
                return sp
            pos = sp + 1
        else:
            if _is_ascii_letter(text[nl + 1]):
                return nl + 1
            pos = nl + 1
    return limit


def _split_non_ascii_islands(text: str) -> list[tuple[bool, str]]:
    """Partition ``text`` into alternating ``(is_ascii, segment)`` slices at regex-safe hard boundaries."""
    islands: list[tuple[int, int]] = []
    n = len(text)
    for match in _NON_ASCII_RE.finditer(text):
        start, end = match.start(), match.end()
        if islands and start <= islands[-1][1]:
            if end <= islands[-1][1]:
                continue
            islands[-1] = (islands[-1][0], _find_right_boundary(text, end, n))
            continue
        prev_end = islands[-1][1] if islands else 0
        left = _find_left_boundary(text, start, prev_end)
        right = _find_right_boundary(text, end, n)
        if islands and left <= islands[-1][1]:
            islands[-1] = (islands[-1][0], max(islands[-1][1], right))
        else:
            islands.append((left, right))

    segments: list[tuple[bool, str]] = []
    pos = 0
    for left, right in islands:
        if left > pos:
            segments.append((True, text[pos:left]))
        segments.append((False, text[left:right]))
        pos = right
    if pos < n:
        segments.append((True, text[pos:]))
    return segments


def _build_added_token_filters(
    added_contents: list[str],
) -> tuple[tuple[str, ...] | None, re.Pattern[str] | None, re.Pattern[str] | None]:
    """Build a three-stage exact substring filter (1-char trigger -> 2-char prefix class -> full regex)."""
    if not added_contents:
        return None, None, None
    first_chars = tuple(sorted({s[0] for s in added_contents}))
    by_first: dict[str, set[str]] = defaultdict(set)
    singles: list[str] = []
    for content in added_contents:
        if len(content) == 1:
            singles.append(re.escape(content))
        else:
            by_first[content[0]].add(content[1])
    prefix_parts = list(singles)
    for c0, c1s in sorted(by_first.items()):
        cls = "".join(re.escape(c) for c in sorted(c1s))
        prefix_parts.append(f"{re.escape(c0)}[{cls}]")
    prefix_re = re.compile("|".join(prefix_parts))
    exact_re = re.compile("|".join(re.escape(s) for s in sorted(added_contents, key=len, reverse=True)))
    # Use the 1-char C memchr pre-filter only when the trigger set is tiny (e.g., '<' and '[').
    trigger_chars = first_chars if len(first_chars) <= 4 else None
    return trigger_chars, prefix_re, exact_re


@contextlib.contextmanager
def _raw_text_backend(backend: Any | None, split_special_tokens: bool) -> Iterator[None]:
    """Temporarily configure a Rust ``tokenizers.Tokenizer`` for raw-text encoding without mutating caller state."""
    if backend is None:
        yield
        return
    orig_truncation = backend.truncation
    orig_padding = backend.padding
    orig_encode_special = backend.encode_special_tokens
    if orig_truncation is not None:
        backend.no_truncation()
    if orig_padding is not None:
        backend.no_padding()
    if orig_encode_special != split_special_tokens:
        backend.encode_special_tokens = split_special_tokens
    try:
        yield
    finally:
        if orig_truncation is not None:
            backend.enable_truncation(**orig_truncation)
        if orig_padding is not None:
            backend.enable_padding(**orig_padding)
        if backend.encode_special_tokens != orig_encode_special:
            backend.encode_special_tokens = orig_encode_special


def _preseed_ascii_vocab(backend: Any) -> dict[str, bytes]:
    """Pre-populate ASCII single-token ByteLevel pieces when the BPE model sets ``ignore_merges=True``."""
    if not getattr(backend.model, "ignore_merges", False):
        return {}
    piece_bytes: dict[str, bytes] = {}
    for token_str, token_id in backend.get_vocab(with_added_tokens=False).items():
        decoded = token_str.translate(_BYTE_LEVEL_ASCII_TRANS)
        if decoded.isascii():
            piece_bytes[decoded] = _PACK_I32(token_id)
    return piece_bytes


@dataclass(frozen=True)
class _RegexCacheSpec:
    """Immutable components shared across workers via CoW for the verified ASCII + island regex fast path."""

    ascii_regex: re.Pattern[str]
    trigger_chars: tuple[str, ...] | None
    prefix_re: re.Pattern[str] | None
    exact_added_re: re.Pattern[str] | None
    base_piece_bytes: dict[str, bytes]


def _encode_regex_cached(
    texts: list[str],
    backend: Any,
    spec: _RegexCacheSpec,
    piece_bytes: dict[str, bytes],
    island_bytes: dict[str, bytes],
) -> list[bytes]:
    """Encode ``texts`` to raw little-endian ``int32`` byte buffers (without EOS or truncation)."""
    findall = spec.ascii_regex.findall
    trigger_chars = spec.trigger_chars
    prefix_re = spec.prefix_re
    exact_added_re = spec.exact_added_re
    get_p = piece_bytes.__getitem__
    get_i = island_bytes.__getitem__

    out: list[bytes] = [b""] * len(texts)
    miss_ascii_docs: list[tuple[int, list[str]]] = []
    miss_mixed_docs: list[tuple[int, list[tuple[bool | None, Any]]]] = []
    fallback_docs: list[tuple[int, str]] = []
    ascii_missing: set[str] = set()
    island_missing: set[str] = set()

    for i, text in enumerate(texts):
        if (
            exact_added_re is not None
            and (trigger_chars is None or any(ch in text for ch in trigger_chars))
            and prefix_re is not None
            and prefix_re.search(text) is not None
            and exact_added_re.search(text) is not None
        ):
            fallback_docs.append((i, text))
            continue
        if text.isascii():
            pieces = findall(text)
            try:
                out[i] = b"".join(map(get_p, pieces))
            except KeyError:
                miss_ascii_docs.append((i, pieces))
                for piece in pieces:
                    if piece not in piece_bytes:
                        ascii_missing.add(piece)
        else:
            segments = _split_non_ascii_islands(text)
            parts: list[tuple[bool | None, Any]] = []
            has_miss = False
            for is_ascii, seg in segments:
                if is_ascii:
                    pieces = findall(seg)
                    if not has_miss:
                        try:
                            parts.append((True, b"".join(map(get_p, pieces))))
                        except KeyError:
                            has_miss = True
                            parts.append((False, pieces))
                            for piece in pieces:
                                if piece not in piece_bytes:
                                    ascii_missing.add(piece)
                    else:
                        parts.append((False, pieces))
                        for piece in pieces:
                            if piece not in piece_bytes:
                                ascii_missing.add(piece)
                else:
                    cached = island_bytes.get(seg)
                    if cached is not None:
                        parts.append((True, cached))
                    else:
                        has_miss = True
                        island_missing.add(seg)
                        parts.append((None, seg))
            if not has_miss:
                out[i] = b"".join(payload for _, payload in parts)
            else:
                miss_mixed_docs.append((i, parts))

    local_pieces: dict[str, bytes] | None = None
    if ascii_missing:
        missing_list = list(ascii_missing)
        encoded = backend.encode_batch_fast(missing_list, add_special_tokens=False)
        can_cache = len(piece_bytes) < _MAX_PIECE_CACHE_ENTRIES
        target = piece_bytes if can_cache else {}
        if not can_cache:
            local_pieces = target
        for piece, enc in zip(missing_list, encoded, strict=True):
            target[piece] = np.asarray(enc.ids, dtype="<i4").tobytes()

    local_islands: dict[str, bytes] | None = None
    if island_missing:
        missing_islands = list(island_missing)
        encoded = backend.encode_batch_fast(missing_islands, add_special_tokens=False)
        can_cache = len(island_bytes) < _MAX_ISLAND_CACHE_ENTRIES
        target_i = island_bytes if can_cache else {}
        if not can_cache:
            local_islands = target_i
        for seg, enc in zip(missing_islands, encoded, strict=True):
            target_i[seg] = np.asarray(enc.ids, dtype="<i4").tobytes()

    lookup_p = (
        (lambda p: piece_bytes[p] if p in piece_bytes else local_pieces[p]) if local_pieces is not None else get_p
    )
    lookup_i = (
        (lambda s: island_bytes[s] if s in island_bytes else local_islands[s]) if local_islands is not None else get_i
    )

    for i, pieces in miss_ascii_docs:
        out[i] = b"".join(map(lookup_p, pieces))
    for i, parts in miss_mixed_docs:
        out[i] = b"".join(
            payload if kind is True else (b"".join(map(lookup_p, payload)) if kind is False else lookup_i(payload))
            for kind, payload in parts
        )
    if fallback_docs:
        fb_encoded = backend.encode_batch_fast([text for _, text in fallback_docs], add_special_tokens=False)
        for (i, _), enc in zip(fallback_docs, fb_encoded, strict=True):
            out[i] = np.asarray(enc.ids, dtype="<i4").tobytes()
    return out


def _try_build_regex_cache_spec(tokenizer: PreTrainedTokenizerBase) -> _RegexCacheSpec | None:
    """Inspect a fast tokenizer's Rust pipeline and return a verified :class:`_RegexCacheSpec`, or ``None``."""
    # Never bypass GigatokenTokenizerProxy, which spoofs __class__ and forwards attribute reads to _wrapped.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return None
    if not getattr(tokenizer, "is_fast", False):
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or getattr(tokenizer, "split_special_tokens", False):
        return None

    try:
        norm_state = json.loads(backend.normalizer.__getstate__()) if backend.normalizer is not None else None
        pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    except Exception:
        return None

    if norm_state is not None and norm_state.get("type") != "NFC":
        return None
    if not isinstance(pre_state, dict) or pre_state.get("type") != "Sequence":
        return None
    pretokenizers = pre_state.get("pretokenizers")
    if not isinstance(pretokenizers, list) or len(pretokenizers) != 2:
        return None
    split_spec, byte_spec = pretokenizers
    if (
        split_spec.get("type") != "Split"
        or split_spec.get("behavior") != "Isolated"
        or split_spec.get("invert", False)
        or not isinstance(split_spec.get("pattern"), dict)
        or "Regex" not in split_spec["pattern"]
    ):
        return None
    if (
        byte_spec.get("type") != "ByteLevel"
        or byte_spec.get("add_prefix_space", False)
        or byte_spec.get("use_regex", False)
    ):
        return None

    ascii_pat = lower_unicode_regex_to_ascii(split_spec["pattern"]["Regex"])
    if ascii_pat is None:
        return None
    ascii_regex = re.compile(ascii_pat, re.ASCII)

    added_contents = [tok.content for tok in backend.get_added_tokens_decoder().values()]
    if any(not content for content in added_contents):
        return None
    trigger_chars, prefix_re, exact_added_re = _build_added_token_filters(added_contents)
    base_piece_bytes = _preseed_ascii_vocab(backend)
    spec = _RegexCacheSpec(
        ascii_regex=ascii_regex,
        trigger_chars=trigger_chars,
        prefix_re=prefix_re,
        exact_added_re=exact_added_re,
        base_piece_bytes=base_piece_bytes,
    )

    # Probe against the Rust backend itself under TOKENIZERS_PARALLELISM=false so rayon stays uninitialized pre-fork.
    probes = list(_VERIFICATION_PROBES)
    if added_contents:
        probes.append(" ".join(f"before{tok}after" for tok in added_contents[:8]))
    with env_pinned("TOKENIZERS_PARALLELISM", "false"), _raw_text_backend(backend, split_special_tokens=False):
        expected = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        probe_pieces = dict(base_piece_bytes)
        probe_islands: dict[str, bytes] = {}
        raw_bytes = _encode_regex_cached(probes, backend, spec, probe_pieces, probe_islands)
        actual = [np.frombuffer(buf, dtype="<i4").tolist() for buf in raw_bytes]
    if actual != expected:
        logger.debug("ASCII regex fast path probe diverged for %s; falling back to Rust encode_batch_fast.", tokenizer)
        return None
    return spec


def _can_keep_scratch_in_memory(estimated_bytes: int) -> bool:
    """True inside ``scratch_dataset_maps`` (caching disabled) when the output fits comfortably in host RAM."""
    if datasets.is_caching_enabled():
        return False
    if estimated_bytes > _MAX_IN_MEMORY_SCRATCH_BYTES:
        return False
    available_ram = available_host_ram_bytes()
    return available_ram is None or estimated_bytes * 8 <= available_ram


def _read_unmodified_tokenizer_json_bytes(tokenizer: PreTrainedTokenizerBase, backend: Any) -> bytes | None:
    """Read local ``tokenizer.json`` bytes directly when stamped unmodified, avoiding Rust->JSON re-serialization."""
    info = getattr(tokenizer, "_halo_tokenizer_json_path", None)
    if info is None:
        return None
    try:
        tj_path, expected_size, expected_mtime, expected_backend_ref, expected_sig = info
        if isinstance(expected_backend_ref, weakref.ReferenceType) and expected_backend_ref() is not backend:
            return None
        st = os.stat(tj_path)
        if (
            st.st_size == expected_size
            and st.st_mtime_ns == expected_mtime
            and tokenizer_backend_structural_signature(backend, include_call_state=True) == expected_sig
        ):
            with open(tj_path, "rb") as fh:
                return fh.read()
    except Exception:
        return None
    return None


def _encode_batch_parallel_threads(backend: Any, texts: list[str], num_threads: int) -> list[Any]:
    """Encode a list of texts across GIL-releasing Rust ``encode_batch_fast`` calls without initializing rayon."""
    n = len(texts)
    if n < 256 or num_threads <= 1:
        return backend.encode_batch_fast(texts, add_special_tokens=False)
    workers = min(num_threads, 8, max(1, n // 128))
    if workers <= 1:
        return backend.encode_batch_fast(texts, add_special_tokens=False)
    slices = [texts[(n * i) // workers : (n * (i + 1)) // workers] for i in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(lambda batch: backend.encode_batch_fast(batch, add_special_tokens=False), slices))
    out: list[Any] = []
    for part in parts:
        out.extend(part)
    return out


def _encode_arrow_chunk_native(
    arr: pa.Array,
    *,
    indices_arr: np.ndarray | None,
    model: NativeBpeModel,
    backend: Any,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
    num_threads: int,
) -> tuple[pa.RecordBatch | None, int]:
    """Encode one Arrow ``StringArray``/``LargeStringArray`` chunk via the C99 BPE kernel into an Arrow RecordBatch."""
    n_rows = len(indices_arr) if indices_arr is not None else len(arr)
    if n_rows == 0:
        return None, 0

    is_large = pa.types.is_large_string(arr.type)
    bufs = arr.buffers()
    validity_ptr = bufs[0].address if bufs[0] is not None else None
    offs_ptr = bufs[1].address if bufs[1] is not None else None
    data_ptr = bufs[2].address if (len(bufs) > 2 and bufs[2] is not None) else None
    if offs_ptr is None:
        return None, 0

    n_fb = ctypes.c_int32(0)
    n_isl = ctypes.c_int32(0)
    lib = model.lib
    handle = lib.halo_bpe_encode_start(
        model.handle,
        data_ptr,
        offs_ptr,
        validity_ptr,
        arr.offset,
        1 if is_large else 0,
        indices_arr.ctypes.data if indices_arr is not None else None,
        n_rows,
        cap if cap is not None else -1,
        eos_id if eos_id is not None else -1,
        num_threads,
        ctypes.byref(n_fb),
        ctypes.byref(n_isl),
    )
    if not handle:
        raise RuntimeError("Native C99 BPE encoder failed to start")

    try:
        fb_count = n_fb.value
        isl_count = n_isl.value
        fb_ids_arr: np.ndarray | None = None
        fb_offs_arr: np.ndarray | None = None
        isl_ids_arr: np.ndarray | None = None
        isl_offs_arr: np.ndarray | None = None

        if fb_count > 0 or isl_count > 0:
            fb_rows = np.empty(max(1, fb_count), dtype=np.int32)
            isl_starts = np.empty(max(1, isl_count), dtype=np.int64)
            isl_ends = np.empty(max(1, isl_count), dtype=np.int64)
            lib.halo_bpe_encode_get_patches(
                handle,
                fb_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                isl_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                isl_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )

            data_mv = memoryview(bufs[2]) if (len(bufs) > 2 and bufs[2] is not None) else memoryview(b"")

            if fb_count > 0:
                fb_texts: list[str] = []
                for idx in fb_rows[:fb_count]:
                    src_idx = int(indices_arr[idx]) if indices_arr is not None else int(idx)
                    fb_texts.append(arr[src_idx].as_py())
                fb_encs = backend.encode_batch_fast(fb_texts, add_special_tokens=False)
                fb_lens = [len(e.ids) for e in fb_encs]
                fb_offs_arr = np.empty(fb_count + 1, dtype=np.int32)
                fb_offs_arr[0] = 0
                np.cumsum(fb_lens, dtype=np.int32, out=fb_offs_arr[1:])
                total_fb_toks = int(fb_offs_arr[-1])
                fb_ids_arr = np.empty(max(1, total_fb_toks), dtype=np.int32)
                pos = 0
                for e, ln in zip(fb_encs, fb_lens, strict=True):
                    if ln:
                        fb_ids_arr[pos : pos + ln] = e.ids
                        pos += ln

            if isl_count > 0:
                # Deduplicate island substrings before calling Rust encode_batch_fast.
                uniq_map: dict[str, int] = {}
                uniq_texts: list[str] = []
                isl_to_uniq = np.empty(isl_count, dtype=np.int32)
                for k in range(isl_count):
                    s = bytes(data_mv[int(isl_starts[k]) : int(isl_ends[k])]).decode("utf-8")
                    uid = uniq_map.get(s)
                    if uid is None:
                        uid = len(uniq_texts)
                        uniq_map[s] = uid
                        uniq_texts.append(s)
                    isl_to_uniq[k] = uid
                u_encs = _encode_batch_parallel_threads(backend, uniq_texts, num_threads)
                u_ids = [np.asarray(e.ids, dtype=np.int32) for e in u_encs]
                u_lens = np.array([len(a) for a in u_ids], dtype=np.int32)
                isl_lens = u_lens[isl_to_uniq]
                isl_offs_arr = np.empty(isl_count + 1, dtype=np.int32)
                isl_offs_arr[0] = 0
                np.cumsum(isl_lens, dtype=np.int32, out=isl_offs_arr[1:])
                total_isl_toks = int(isl_offs_arr[-1])
                isl_ids_arr = np.empty(max(1, total_isl_toks), dtype=np.int32)
                pos = 0
                for uid, ln in zip(isl_to_uniq.tolist(), isl_lens.tolist(), strict=True):
                    if ln:
                        isl_ids_arr[pos : pos + ln] = u_ids[uid]
                        pos += ln

        total_kept = ctypes.c_int32(0)
        total_toks = ctypes.c_int64(0)
        rc = lib.halo_bpe_encode_plan_patches(
            handle,
            fb_offs_arr.ctypes.data if fb_offs_arr is not None else None,
            isl_offs_arr.ctypes.data if isl_offs_arr is not None else None,
            ctypes.byref(total_kept),
            ctypes.byref(total_toks),
        )
        if rc != 0:
            raise RuntimeError("Native C99 BPE patch planning failed")

        kept = total_kept.value
        ntoks = total_toks.value
        if kept == 0:
            lib.halo_bpe_encode_materialize_fused(handle, None, None, None, None, None, None, 0, 0, 1)
            handle = None
            return None, 0
        if ntoks > 0x7FFF_FFFF:
            lib.halo_bpe_encode_materialize_fused(handle, None, None, None, None, None, None, 0, 0, 1)
            handle = None
            raise OverflowError("Native BPE chunk exceeded int32 ListArray offset limit")

        offs_buf = pa.allocate_buffer((kept + 1) * 4)
        ids_buf = pa.allocate_buffer(max(1, ntoks) * 4)
        lib.halo_bpe_encode_materialize_fused(
            handle,
            fb_ids_arr.ctypes.data if fb_ids_arr is not None else None,
            fb_offs_arr.ctypes.data if fb_offs_arr is not None else None,
            isl_ids_arr.ctypes.data if isl_ids_arr is not None else None,
            isl_offs_arr.ctypes.data if isl_offs_arr is not None else None,
            offs_buf.address,
            ids_buf.address,
            kept,
            ntoks,
            num_threads,
        )
        handle = None

        offs_arr = pa.Array.from_buffers(pa.int32(), kept + 1, [None, offs_buf])
        flat_ids = pa.Array.from_buffers(pa.int32(), ntoks, [None, ids_buf])
        ids_list_arr = pa.ListArray.from_arrays(offs_arr, flat_ids)
        if include_attention_mask:
            mask_arr = pa.ListArray.from_arrays(offs_arr, pa.array(np.ones(ntoks, dtype=np.int8), type=pa.int8()))
            return pa.RecordBatch.from_arrays([ids_list_arr, mask_arr], schema=schema), kept
        return pa.RecordBatch.from_arrays([ids_list_arr], schema=schema), kept
    finally:
        if handle:
            lib.halo_bpe_encode_materialize_fused(handle, None, None, None, None, None, None, 0, 0, 1)


def _try_build_native_bpe_model(tokenizer: PreTrainedTokenizerBase) -> NativeBpeModel | None:
    """Build and probe-verify a C99 :class:`NativeBpeModel` for ByteLevel-BPE fast tokenizers, or ``None``."""
    if get_native_lib() is None:
        return None
    if type(tokenizer) is GigatokenTokenizerProxy:
        return None
    if not getattr(tokenizer, "is_fast", False):
        return None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or getattr(tokenizer, "split_special_tokens", False):
        return None
    try:
        norm_state = json.loads(backend.normalizer.__getstate__()) if backend.normalizer is not None else None
        pre_state = json.loads(backend.pre_tokenizer.__getstate__()) if backend.pre_tokenizer is not None else None
    except Exception:
        return None

    if norm_state is not None and norm_state.get("type") != "NFC":
        return None
    bpe_model = getattr(backend, "model", None)
    if type(bpe_model).__name__ != "BPE":
        return None
    if getattr(bpe_model, "dropout", None) is not None:
        return None
    if getattr(bpe_model, "continuing_subword_prefix", None) or getattr(bpe_model, "end_of_word_suffix", None):
        return None
    if not isinstance(pre_state, dict) or pre_state.get("type") != "Sequence":
        return None
    pretokenizers = pre_state.get("pretokenizers")
    if not isinstance(pretokenizers, list) or len(pretokenizers) != 2:
        return None
    split_spec, byte_spec = pretokenizers
    if (
        split_spec.get("type") != "Split"
        or split_spec.get("behavior") != "Isolated"
        or split_spec.get("invert", False)
        or not isinstance(split_spec.get("pattern"), dict)
        or "Regex" not in split_spec["pattern"]
    ):
        return None
    if (
        byte_spec.get("type") != "ByteLevel"
        or byte_spec.get("add_prefix_space", False)
        or byte_spec.get("use_regex", False)
    ):
        return None

    pattern_id = _NATIVE_REGEX_FAMILY_MAP.get(split_spec["pattern"]["Regex"])
    if pattern_id is None:
        return None

    added_contents = [tok.content for tok in backend.get_added_tokens_decoder().values()]
    if any(not content for content in added_contents):
        return None

    json_bytes = _read_unmodified_tokenizer_json_bytes(tokenizer, backend)
    if json_bytes is None:
        json_bytes = backend.to_str().encode("utf-8")

    ignore_merges = bool(getattr(backend.model, "ignore_merges", False))
    probes = list(_NATIVE_VERIFICATION_PROBES)
    if added_contents:
        probes.append(" ".join(f"before{tok}after" for tok in added_contents[:8]))
    probe_arr = pa.array(probes, type=pa.string())
    probe_schema = _output_schema(include_attention_mask=False)

    with env_pinned("TOKENIZERS_PARALLELISM", "false"), _raw_text_backend(backend, split_special_tokens=False):
        expected = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        # With NFC normalizer, keep BMP non-ASCII routed via Rust islands so composed/decomposed forms match NFC.
        bmp_modes = (True, False) if norm_state is None else (False,)
        for enable_bmp in bmp_modes:
            model = build_native_bpe_model(
                json_bytes,
                ignore_merges=ignore_merges,
                pattern_id=pattern_id,
                enable_bmp=enable_bmp,
                added_contents=added_contents,
            )
            if model is None:
                return None
            batch, _ = _encode_arrow_chunk_native(
                probe_arr,
                indices_arr=None,
                model=model,
                backend=backend,
                cap=None,
                eos_id=None,
                include_attention_mask=False,
                schema=probe_schema,
                num_threads=1,
            )
            actual = batch.column(0).to_pylist() if batch is not None else []
            if actual == expected:
                return model
            logger.debug("Native BPE probe diverged (enable_bmp=%s) for %s.", enable_bmp, tokenizer)
    return None


def _encode_native_dataset(
    *,
    col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    model: NativeBpeModel,
    backend: Any,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
    cache_file_name: str,
    num_proc: int | None,
) -> Dataset:
    """Encode an entire Arrow text column via the C99 multi-threaded BPE engine."""
    n_threads = effective_native_threads(num_proc)
    batches: list[pa.RecordBatch] = []

    if indices is not None:
        if col.num_chunks == 1 and indices.num_chunks == 1:
            idx_np = np.ascontiguousarray(indices.chunk(0).to_numpy(zero_copy_only=False), dtype=np.int64)
            arr = col.chunk(0)
            # Slice into super-batches of rows if needed to bound int32 offsets.
            step = 250_000
            for start in range(0, len(idx_np), step):
                batch, kept = _encode_arrow_chunk_native(
                    arr,
                    indices_arr=idx_np[start : start + step],
                    model=model,
                    backend=backend,
                    cap=cap,
                    eos_id=eos_id,
                    include_attention_mask=include_attention_mask,
                    schema=schema,
                    num_threads=n_threads,
                )
                if kept > 0 and batch is not None:
                    batches.append(batch)
        else:
            taken = pc.take(col, indices)
            for chunk in taken.chunks:
                batch, kept = _encode_arrow_chunk_native(
                    chunk,
                    indices_arr=None,
                    model=model,
                    backend=backend,
                    cap=cap,
                    eos_id=eos_id,
                    include_attention_mask=include_attention_mask,
                    schema=schema,
                    num_threads=n_threads,
                )
                if kept > 0 and batch is not None:
                    batches.append(batch)
    else:
        for chunk in col.chunks:
            chunk_len = len(chunk)
            if chunk_len == 0:
                continue
            data_buf = chunk.buffers()[2] if len(chunk.buffers()) > 2 else None
            chunk_bytes = data_buf.size if data_buf is not None else 0
            if chunk_bytes <= _MAX_NATIVE_SUPERBATCH_BYTES:
                batch, kept = _encode_arrow_chunk_native(
                    chunk,
                    indices_arr=None,
                    model=model,
                    backend=backend,
                    cap=cap,
                    eos_id=eos_id,
                    include_attention_mask=include_attention_mask,
                    schema=schema,
                    num_threads=n_threads,
                )
                if kept > 0 and batch is not None:
                    batches.append(batch)
            else:
                n_slices = max(2, (chunk_bytes + _MAX_NATIVE_SUPERBATCH_BYTES - 1) // _MAX_NATIVE_SUPERBATCH_BYTES)
                step = max(1, (chunk_len + n_slices - 1) // n_slices)
                for start in range(0, chunk_len, step):
                    sub = chunk.slice(start, min(step, chunk_len - start))
                    batch, kept = _encode_arrow_chunk_native(
                        sub,
                        indices_arr=None,
                        model=model,
                        backend=backend,
                        cap=cap,
                        eos_id=eos_id,
                        include_attention_mask=include_attention_mask,
                        schema=schema,
                        num_threads=n_threads,
                    )
                    if kept > 0 and batch is not None:
                        batches.append(batch)

    table = (
        pa.Table.from_batches(batches, schema=schema)
        if batches
        else pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)
    )
    if _can_keep_scratch_in_memory(table.nbytes):
        fp = hashlib.md5(os.path.basename(cache_file_name).encode()).hexdigest()[:16]
        return Dataset(table, fingerprint=fp)

    tmp_path = f"{cache_file_name}.tmp-{os.getpid()}"
    _write_batches_to_ipc(tmp_path, schema, batches)
    os.replace(tmp_path, cache_file_name)
    return Dataset.from_file(cache_file_name)


def _output_schema(include_attention_mask: bool) -> pa.Schema:
    fields = [pa.field("input_ids", pa.list_(pa.int32()))]
    if include_attention_mask:
        fields.append(pa.field("attention_mask", pa.list_(pa.int8())))
    return pa.schema(fields)


def _bytes_list_to_batches(
    doc_bytes_list: list[bytes],
    *,
    cap_bytes: int | None,
    eos_bytes: bytes | None,
    include_attention_mask: bool,
    schema: pa.Schema,
) -> tuple[list[pa.RecordBatch], int]:
    """Finalize raw ``<i4`` doc buffers with optional truncation, EOS append and empty-row drop into Arrow batches."""
    batches: list[pa.RecordBatch] = []
    kept_chunks: list[bytes] = []
    kept_lengths: list[int] = []
    batch_tokens = 0
    total_kept = 0

    def flush() -> None:
        nonlocal batch_tokens
        if not kept_chunks:
            return
        offsets = np.empty(len(kept_lengths) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(kept_lengths, dtype=np.int32, out=offsets[1:])
        offsets_arr = pa.array(offsets, type=pa.int32())
        buf = b"".join(kept_chunks)
        flat_ids = pa.array(np.frombuffer(buf, dtype="<i4"), type=pa.int32())
        ids_arr = pa.ListArray.from_arrays(offsets_arr, flat_ids)
        if include_attention_mask:
            mask_arr = pa.ListArray.from_arrays(
                offsets_arr, pa.array(np.ones(batch_tokens, dtype=np.int8), type=pa.int8())
            )
            batches.append(pa.RecordBatch.from_arrays([ids_arr, mask_arr], schema=schema))
        else:
            batches.append(pa.RecordBatch.from_arrays([ids_arr], schema=schema))
        kept_chunks.clear()
        kept_lengths.clear()
        batch_tokens = 0

    for buf in doc_bytes_list:
        if cap_bytes is not None and len(buf) > cap_bytes:
            buf = buf[:cap_bytes]
        if eos_bytes is not None:
            buf = buf + eos_bytes
        n_toks = len(buf) >> 2
        if n_toks == 0:
            continue
        if batch_tokens + n_toks > _MAX_BATCH_TOKENS and kept_chunks:
            flush()
        kept_chunks.append(buf)
        kept_lengths.append(n_toks)
        batch_tokens += n_toks
        total_kept += 1

    flush()
    return batches, total_kept


def _lists_to_batches(
    ids_list: list[list[int]],
    *,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
) -> tuple[list[pa.RecordBatch], int]:
    """Finalize Python ``list[int]`` sequences with truncation, EOS append and empty-row drop into Arrow batches."""
    batches: list[pa.RecordBatch] = []
    flat: list[int] = []
    lengths: list[int] = []
    total_kept = 0

    def flush() -> None:
        if not lengths:
            return
        offsets = np.empty(len(lengths) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, dtype=np.int32, out=offsets[1:])
        offsets_arr = pa.array(offsets, type=pa.int32())
        ids_arr = pa.ListArray.from_arrays(offsets_arr, pa.array(flat, type=pa.int32()))
        if include_attention_mask:
            mask_arr = pa.ListArray.from_arrays(
                offsets_arr, pa.array(np.ones(len(flat), dtype=np.int8), type=pa.int8())
            )
            batches.append(pa.RecordBatch.from_arrays([ids_arr, mask_arr], schema=schema))
        else:
            batches.append(pa.RecordBatch.from_arrays([ids_arr], schema=schema))
        flat.clear()
        lengths.clear()

    for ids in ids_list:
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        n_toks = len(ids) + (1 if eos_id is not None else 0)
        if n_toks == 0:
            continue
        if len(flat) + n_toks > _MAX_BATCH_TOKENS and lengths:
            flush()
        flat.extend(ids)
        if eos_id is not None:
            flat.append(eos_id)
        lengths.append(n_toks)
        total_kept += 1

    flush()
    return batches, total_kept


def _read_text_slice(col: pa.ChunkedArray, indices: pa.ChunkedArray | None, start: int, length: int) -> list[Any]:
    """Read ``[start, start + length)`` of ``col``, applying ``indices`` when the dataset is a view/split."""
    if indices is None:
        return col.slice(start, length).to_pylist()
    return pc.take(col, indices.slice(start, length)).to_pylist()


def _encode_texts_to_batches(
    raw_texts: list[Any],
    *,
    tokenizer: PreTrainedTokenizerBase,
    backend: Any | None,
    regex_spec: _RegexCacheSpec | None,
    piece_bytes: dict[str, bytes] | None,
    island_bytes: dict[str, bytes] | None,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
) -> tuple[list[pa.RecordBatch], int]:
    """Encode one slice of raw rows (filtering non-string/empty rows inline) into typed Arrow RecordBatches."""
    valid = [text for text in raw_texts if isinstance(text, str) and text]
    if not valid:
        return [], 0

    if regex_spec is not None and backend is not None and piece_bytes is not None and island_bytes is not None:
        doc_bytes = _encode_regex_cached(valid, backend, regex_spec, piece_bytes, island_bytes)
        return _bytes_list_to_batches(
            doc_bytes,
            cap_bytes=cap * 4 if cap is not None else None,
            eos_bytes=_PACK_I32(eos_id) if eos_id is not None else None,
            include_attention_mask=include_attention_mask,
            schema=schema,
        )

    if backend is not None:
        encodings = backend.encode_batch_fast(valid, add_special_tokens=False)
        ids_list = [enc.ids for enc in encodings]
    else:
        # Slow, custom or GigatokenTokenizerProxy tokenizers: preserve the exact single-string __call__ contract.
        ids_list = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in valid]

    return _lists_to_batches(
        ids_list,
        cap=cap,
        eos_id=eos_id,
        include_attention_mask=include_attention_mask,
        schema=schema,
    )


def _write_batches_to_ipc(path: str, schema: pa.Schema, batches: list[pa.RecordBatch]) -> None:
    """Write ``batches`` as a standard Arrow IPC stream file readable by ``Dataset.from_file``."""
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, schema, options=_IPC_WRITE_OPTIONS) as writer:
        for batch in batches:
            writer.write_batch(batch)


def _fork_chunk_worker(job: tuple[int, int, int, str]) -> tuple[int, str, int]:
    """Worker body for dynamic work-stealing chunks over CoW-shared ``_fork_state``."""
    chunk_idx, start, end, out_path = job
    state = _fork_state
    assert state is not None

    # Enforce single-threaded Rust execution per forked worker.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    regex_spec: _RegexCacheSpec | None = state["regex_spec"]
    piece_bytes: dict[str, bytes] | None = None
    island_bytes: dict[str, bytes] | None = None
    if regex_spec is not None:
        pid = os.getpid()
        cached = _worker_caches.get(pid)
        if cached is None:
            cached = (dict(regex_spec.base_piece_bytes), {})
            _worker_caches[pid] = cached
        piece_bytes, island_bytes = cached

    total_kept = 0
    schema = state["schema"]
    sink: pa.OSFile | None = None
    writer: pa.RecordBatchStreamWriter | None = None
    try:
        for sub_start in range(start, end, _ENCODE_BATCH_ROWS):
            sub_len = min(_ENCODE_BATCH_ROWS, end - sub_start)
            raw_texts = _read_text_slice(state["col"], state["indices"], sub_start, sub_len)
            batches, kept = _encode_texts_to_batches(
                raw_texts,
                tokenizer=state["tokenizer"],
                backend=state["backend"],
                regex_spec=regex_spec,
                piece_bytes=piece_bytes,
                island_bytes=island_bytes,
                cap=state["cap"],
                eos_id=state["eos_id"],
                include_attention_mask=state["include_attention_mask"],
                schema=schema,
            )
            if kept > 0:
                if writer is None:
                    sink = pa.OSFile(out_path, "wb")
                    writer = pa.ipc.new_stream(sink, schema, options=_IPC_WRITE_OPTIONS)
                for batch in batches:
                    writer.write_batch(batch)
                total_kept += kept
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()
    return chunk_idx, out_path, total_kept


def _manifest_path(cache_file_name: str) -> str:
    return f"{cache_file_name}.shards.json"


def _load_cached_dataset(cache_file_name: str, schema: pa.Schema) -> Dataset | None:
    """Reload a completed single-file or sharded cache output, or ``None`` on a cache miss."""
    if os.path.isfile(cache_file_name):
        return Dataset.from_file(cache_file_name)
    manifest = _manifest_path(cache_file_name)
    if not os.path.isfile(manifest):
        return None
    with open(manifest, encoding="utf-8") as handle:
        shard_names = json.load(handle)
    if not shard_names:
        return Dataset(pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema))
    parent = os.path.dirname(cache_file_name)
    return concatenate_datasets([Dataset.from_file(os.path.join(parent, name)) for name in shard_names])


def _cuda_has_active_allocations() -> bool:
    """True only when a live CUDA context holds allocated GPU memory; import-time CUDA probes stay fork-safe."""
    return torch.cuda.is_initialized() and torch.cuda.memory_allocated() > 0


def _can_use_fork_pool(num_proc: int | None, n_rows: int) -> bool:
    """Use Linux CoW fork pooling when no live GPU allocations exist and the split is large enough."""
    return (
        num_proc is not None
        and num_proc > 1
        and n_rows >= _MIN_PARALLEL_ROWS
        and sys.platform == "linux"
        and "fork" in mp.get_all_start_methods()
        and not _cuda_has_active_allocations()
    )


def _encode_single_process(
    *,
    col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    n_rows: int,
    tokenizer: PreTrainedTokenizerBase,
    backend: Any | None,
    regex_spec: _RegexCacheSpec | None,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
    cache_file_name: str,
) -> Dataset:
    piece_bytes = dict(regex_spec.base_piece_bytes) if regex_spec is not None else None
    island_bytes: dict[str, bytes] | None = {} if regex_spec is not None else None
    tmp_path = f"{cache_file_name}.tmp-{os.getpid()}"
    with pa.OSFile(tmp_path, "wb") as sink, pa.ipc.new_stream(sink, schema, options=_IPC_WRITE_OPTIONS) as writer:
        for start in range(0, n_rows, _ENCODE_BATCH_ROWS):
            blen = min(_ENCODE_BATCH_ROWS, n_rows - start)
            raw_texts = _read_text_slice(col, indices, start, blen)
            batches, _ = _encode_texts_to_batches(
                raw_texts,
                tokenizer=tokenizer,
                backend=backend,
                regex_spec=regex_spec,
                piece_bytes=piece_bytes,
                island_bytes=island_bytes,
                cap=cap,
                eos_id=eos_id,
                include_attention_mask=include_attention_mask,
                schema=schema,
            )
            for batch in batches:
                writer.write_batch(batch)
    os.replace(tmp_path, cache_file_name)
    return Dataset.from_file(cache_file_name)


def _encode_fork_parallel(
    *,
    col: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    n_rows: int,
    tokenizer: PreTrainedTokenizerBase,
    backend: Any | None,
    regex_spec: _RegexCacheSpec | None,
    cap: int | None,
    eos_id: int | None,
    include_attention_mask: bool,
    schema: pa.Schema,
    cache_file_name: str,
    num_proc: int,
) -> Dataset:
    """Fork CoW workers with dynamic chunk scheduling and atomic shard-manifest publication."""
    global _fork_state
    parent_dir = os.path.dirname(cache_file_name)
    stem = os.path.basename(cache_file_name).removesuffix(".arrow")
    workers = min(num_proc, max(1, (n_rows + _ENCODE_BATCH_ROWS - 1) // _ENCODE_BATCH_ROWS))
    max_chunks = min(workers * 6, _MAX_FORK_SHARDS)
    chunk_rows = max(_ENCODE_BATCH_ROWS, (n_rows + max_chunks - 1) // max_chunks)
    jobs = [
        (
            chunk_idx,
            start,
            min(start + chunk_rows, n_rows),
            os.path.join(parent_dir, f"{stem}_chunk_{chunk_idx:05d}.arrow"),
        )
        for chunk_idx, start in enumerate(range(0, n_rows, chunk_rows))
    ]
    _fork_state = {
        "col": col,
        "indices": indices,
        "tokenizer": tokenizer,
        "backend": backend,
        "regex_spec": regex_spec,
        "cap": cap,
        "eos_id": eos_id,
        "include_attention_mask": include_attention_mask,
        "schema": schema,
    }
    try:
        with mp.get_context("fork").Pool(workers) as pool:
            results = list(pool.imap_unordered(_fork_chunk_worker, jobs, chunksize=1))
    finally:
        _fork_state = None

    results.sort(key=lambda item: item[0])
    kept_paths = [path for _, path, kept in results if kept > 0]
    if not kept_paths:
        tmp_path = f"{cache_file_name}.tmp-{os.getpid()}"
        _write_batches_to_ipc(tmp_path, schema, [])
        os.replace(tmp_path, cache_file_name)
        return Dataset.from_file(cache_file_name)

    manifest = _manifest_path(cache_file_name)
    tmp_manifest = f"{manifest}.tmp-{os.getpid()}"
    with open(tmp_manifest, "w", encoding="utf-8") as handle:
        json.dump([os.path.basename(path) for path in kept_paths], handle)
    os.replace(tmp_manifest, manifest)
    return concatenate_datasets([Dataset.from_file(path) for path in kept_paths])


def encode_text_dataset_to_cache(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    *,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    include_attention_mask: bool = True,
    cache_file_name: str,
    load_from_cache_file: bool = True,
    num_proc: int | None = None,
) -> Dataset:
    """Tokenize a raw-text ``Dataset`` to ``int32`` Arrow IPC files, dropping empty/invalid rows inline.

    Matches :func:`~halo.data.pipeline.text_rows.build_text_row_processor` followed by
    :func:`~halo.data.pipeline.rejected_rows.is_valid_example` bit for bit. Designed to run as the operation body of
    :func:`~halo.data.pipeline.coordinated_map.coordinated_dataset_operation`.
    """
    schema = _output_schema(include_attention_mask)
    if load_from_cache_file:
        cached = _load_cached_dataset(cache_file_name, schema)
        if cached is not None:
            return cached

    n_rows = len(dataset)
    if n_rows == 0 or text_field not in dataset.column_names:
        tmp_path = f"{cache_file_name}.tmp-{os.getpid()}"
        _write_batches_to_ipc(tmp_path, schema, [])
        os.replace(tmp_path, cache_file_name)
        return Dataset.from_file(cache_file_name)

    eos_id = tokenizer.eos_token_id if append_eos else None
    add_eos = eos_id is not None
    cap = max(0, max_length - 1 if add_eos else max_length) if truncate else None

    use_fast_backend = (
        type(tokenizer) is not GigatokenTokenizerProxy
        and getattr(tokenizer, "is_fast", False)
        and getattr(tokenizer, "backend_tokenizer", None) is not None
    )
    backend = tokenizer.backend_tokenizer if use_fast_backend else None
    split_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))

    col = dataset.data.column(text_field)
    indices = dataset._indices.column(0) if dataset._indices is not None else None

    if use_fast_backend and (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        native_model = _try_build_native_bpe_model(tokenizer)
        if native_model is not None:
            logger.info(
                "Encoding %d text rows via native C99 ByteLevel-BPE (pattern=%d, bmp=%s, threads=%d).",
                n_rows,
                native_model.pattern_id,
                native_model.enable_bmp,
                effective_native_threads(num_proc),
            )
            with env_pinned("TOKENIZERS_PARALLELISM", "false"), _raw_text_backend(backend, split_special_tokens):
                return _encode_native_dataset(
                    col=col,
                    indices=indices,
                    model=native_model,
                    backend=backend,
                    cap=cap,
                    eos_id=eos_id,
                    include_attention_mask=include_attention_mask,
                    schema=schema,
                    cache_file_name=cache_file_name,
                    num_proc=num_proc,
                )

    regex_spec = _try_build_regex_cache_spec(tokenizer) if use_fast_backend else None
    fallback_mode = (
        "regex-cached Rust"
        if regex_spec is not None
        else ("batched Rust" if backend is not None else "Python __call__")
    )
    logger.info("Encoding %d text rows via %s fallback.", n_rows, fallback_mode)

    with env_pinned("TOKENIZERS_PARALLELISM", "false"), _raw_text_backend(backend, split_special_tokens):
        if _can_use_fork_pool(num_proc, n_rows):
            return _encode_fork_parallel(
                col=col,
                indices=indices,
                n_rows=n_rows,
                tokenizer=tokenizer,
                backend=backend,
                regex_spec=regex_spec,
                cap=cap,
                eos_id=eos_id,
                include_attention_mask=include_attention_mask,
                schema=schema,
                cache_file_name=cache_file_name,
                num_proc=num_proc,
            )
        return _encode_single_process(
            col=col,
            indices=indices,
            n_rows=n_rows,
            tokenizer=tokenizer,
            backend=backend,
            regex_spec=regex_spec,
            cap=cap,
            eos_id=eos_id,
            include_attention_mask=include_attention_mask,
            schema=schema,
            cache_file_name=cache_file_name,
        )
