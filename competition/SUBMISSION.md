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

Added runtime-compiled multi-threaded C99 acceleration kernels (`halo/data/pipeline/_native_data.py`, compiled fresh per process in an isolated temporary directory unlinked immediately after `dlopen`, with zero persistent disk cache and automatic Python/PyArrow fallback) targeting every bottleneck in Halo's CPU raw-text data preparation pipeline:

- **16-thread ByteLevel-BPE tokenizer (`halo/data/pipeline/fast_text_encoding.py`, `halo/data/preprocessed/tokenization.py`):** Reads Arrow `StringArray` buffers directly (zero Python string allocation), runs a probe-verified zero-backtracking C99 pre-tokenizer supporting Mistral/Nemotron, o200k (GPT-OSS / Inkling 2), and Qwen3 patterns plus a verified 2,927-codepoint BMP Unicode table, looks up tokens in a shared L3-resident flat open-addressed vocab/BPE-merge hash table, routes rare added-token documents and exotic non-ASCII islands cleanly through GIL-releasing Rust `encode_batch_fast` at hard regex boundaries, and fuses patch splicing directly into preallocated `int32` Arrow buffers (returning ephemeral `scratch_dataset_maps` tables directly in memory when dataset caching is disabled and host RAM permits).
- **16-thread Snappy Parquet loader (`halo/data/sources/loading.py`):** Decodes flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` Parquet data pages in parallel across threads directly into Arrow buffers and computes a parallel 128-bit content fingerprint (eliminating PyArrow's single-row-group serial Snappy decode and `datasets`' single-threaded in-memory table fingerprint pass), with transparent fallback to `pyarrow.parquet.read_table`.
- **16-thread bitmask BFD sequence packer (`halo/data/pipeline/sequence_packing.py`, `halo/data/pipeline/coordinated_map.py`):** Packs 1,000-row batches in parallel using linear-time stable counting sort, a 2-level 64-bit occupancy bitmask, and direct Arrow buffer `memcpy`, matching TRL's `_pack_bfd` bit for bit.
- **Fast local tokenizer loading & cache-key hashing (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/map_cache_key.py`):** Loads local `TokenizersBackend` checkpoints directly via `tokenizer_file` (avoiding `PreTrainedTokenizerBase`'s redundant 17 MB Python `json.load` and `deepcopy`), overlaps tokenizer loading with Parquet loading and parallel C99 compilation, and stamps unmodified local tokenizers to avoid redundant 17 MB Rust-to-JSON serialization in cache-key hashing.

## Result

Measured via `python scripts/benchmarks/reference/compare.py run <row> --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` inside the stock Halo 1.3.0 image (16 pinned CPUs, cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side, commit `68ae6a4cab8e`):

- **`mistral-small-4-data-processing-cpu16` (whole sample):** `2,996.6` → **`32,840.7` rows/s** (**`10.9593×`**, `+995.93%`; `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` on all 3 repeats; median launch-to-exit `50.2s → 20.6s`, warm-up/median `0.93`, CPU-sec/CPU `0.75 → 0.23`).
- **`mistral-small-4-tokenization-cpu16` (whole sample):** `2,692,616.4` → **`48,428,039.1` text-tokens/s** (**`17.9855×`**, `+1698.55%`; `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` on all 3 repeats; median launch-to-exit `60.9s → 24.8s`, warm-up/median `1.08`, CPU-sec/CPU `0.74 → 0.36`).

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16 usable CPU cores (CPU-only; measured on a 16-vCPU Linux host in the stock Halo 1.3.0 image, ~1 minute per `measure` launch).

## What it builds on

Nothing.

## Limits

The C99 kernels compile on Linux when `gcc`/`cc` is available (in an isolated temp directory deleted immediately after `dlopen`, with automatic pure-Python/PyArrow fallback otherwise). The C99 ByteLevel-BPE scanner activates for probe-verified Mistral/Nemotron, o200k (GPT-OSS / Inkling 2), and Qwen3 ByteLevel-BPE fast tokenizers without normalizers beyond NFC; other fast tokenizers (such as Gemma 4) automatically fall back to batched Rust `encode_batch_fast` to `int32` Arrow, and slow or custom tokenizers fall back to single-string `__call__`. The parallel Parquet reader activates for flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` string/binary columns and falls back transparently to `pyarrow.parquet.read_table` otherwise. Chat and VLM tokenization paths are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
