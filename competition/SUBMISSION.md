# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Replaced single-row raw-text tokenization and its follow-up `coordinated_filter` pass with a batched raw-text encoder in `halo/data/pipeline/fast_text_encoding.py` wired into `halo/data/preprocessed/tokenization.py`. It writes `int32` Arrow IPC streams directly, drops empty/invalid rows inline, skips allocating `attention_mask` when packing sequences, and uses Linux CoW fork work-stealing over a verified ASCII-regex + non-ASCII-island byte cache (falling back automatically to batched Rust `encode_batch_fast` or single-string `__call__`). Replaced TRL's Python-list BFD packer in `halo/data/pipeline/coordinated_map.py` with a vectorized Arrow/NumPy bitmask BFD packer (`halo/data/pipeline/sequence_packing.py`) that runs in-process on typical dataset sizes to avoid pool startup overhead. Also eliminated the redundant Python JSON round-trip in `halo/data/pipeline/map_cache_key.py` for Rust tokenizers and loaded modest local parquet files straight into Arrow in `halo/data/sources/loading.py`. All changes preserve bit-identical SHA-256 outputs (`input_ids` and `seq_lengths`).

## Result

Measured via `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3` inside the stock Halo 1.3.0 image (16 pinned CPUs, cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side):

- **`mistral-small-4-data-processing-cpu16` (whole sample):** `3,347.2` → **`9,222.5` rows/s** (**`2.755×`**, `+175.5%`; `inputs ok`, `batch_digests ok` on all 3 repeats).
- On the pure tokenization row (`mistral-small-4-tokenization-cpu16`, same commit, 3 interleaved repeats), throughput increases from `3,985,058.9` → **`14,675,036.0` text-tokens/s** (**`3.683×`**, `+268.3%`; `inputs ok`, `batch_digests ok`).

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16 usable CPU cores (measured on a B300 host node; CPU-only, ~1 minute per `measure` launch).

## What it builds on

Nothing.

## Limits

The verified ASCII + non-ASCII island regex cache activates for ByteLevel BPE fast tokenizers without normalizers beyond NFC; other fast tokenizers (such as Gemma 4) automatically fall back to batched Rust `encode_batch_fast` to `int32` Arrow, and slow or custom tokenizers fall back to single-string `__call__`. Chat and VLM tokenization paths are unchanged. Linux CoW fork pooling activates only when CUDA is uninitialized.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
