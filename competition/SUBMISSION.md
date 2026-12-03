# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

Halo's raw-text preparation path (`load_dataset_from_source` → `tokenize_dataset` → `coordinated_pack`) is CPU-bound across Parquet decoding, HuggingFace `datasets.map` Python overhead, single-threaded BFD bin-packing, and repeated 17 MB `tokenizer.json` JSON parsing/serialization. Because online training launches share these exact modules (`halo/data/sources/loading.py`, `halo/data/pipeline/`), accelerating them directly reduces launch-to-first-train-step wall-clock time on multi-GPU nodes as well as offline dataset baking.

All C99 code lives in a single self-contained module (`halo/data/pipeline/_native_data.py`) so it requires zero external build steps, zero packaging/lockfile changes, and zero persistent disk cache. On first use on Linux, it splits four focused kernels into 5 independent C99 translation units, compiles them concurrently with `gcc`/`cc` in `< 0.5 s` inside an isolated temporary directory, `dlopen`s the shared library, unlinks the temp directory immediately, and emits one `INFO` line recording native activation or fallback. If `gcc`/`cc` is absent, `HALO_DISABLE_NATIVE_DATA=1` is set, or an input falls outside the verified subset, every caller falls back cleanly to Python/PyArrow/Rust.

- **16-thread ByteLevel-BPE tokenizer (`halo/data/pipeline/fast_text_encoding.py`, `halo/data/preprocessed/tokenization.py`):** Reads Arrow `StringArray`/`LargeStringArray` buffers directly (zero Python string allocation), runs a probe-verified zero-backtracking C99 pre-tokenizer for Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 regexes with a verified BMP Unicode table, encodes via a shared L3-resident open-addressed vocab/merge hash table, routes added-token rows and exotic non-ASCII islands cleanly through GIL-releasing Rust `encode_batch_fast` at hard regex boundaries, and fuses patch splicing straight into preallocated `int32` Arrow buffers (keeping ephemeral `scratch_dataset_maps` tables in memory when caching is disabled and RAM permits).
- **16-thread Snappy Parquet loader (`halo/data/sources/loading.py`):** Decodes flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` Parquet data pages across threads directly into Arrow buffers alongside a parallel 128-bit content fingerprint, falling back transparently to `pyarrow.parquet.read_table` for nullable or non-string columns.
- **16-thread bitmask BFD sequence packer (`halo/data/pipeline/sequence_packing.py`, `halo/data/pipeline/coordinated_map.py`):** Packs 1,000-row batches in parallel using linear-time stable counting sort, a 2-level 64-bit occupancy bitmask, and direct Arrow buffer `memcpy`, matching TRL's `_pack_bfd` bit for bit.
- **Fast local tokenizer loading & mutation-guarded hashing (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/map_cache_key.py`):** Loads unmodified local `TokenizersBackend` checkpoints directly via `tokenizer_file`, overlaps tokenizer load with dataset read and C99 compilation, and guards on-disk `tokenizer.json` reuse against both file changes and same-size in-memory backend mutations (normalizer, pre-tokenizer, post-processor, decoder, model, added-token flags, truncation/padding), falling back to `backend.to_str()` whenever anything changes.

## Result

Measured via `python scripts/benchmarks/reference/compare.py run <row> --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` in the stock Halo 1.3.0 image (16 pinned CPUs, cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side, commit `68ae6a4cab8e`). Both active-clock throughput and full process launch-to-exit wall time are reported below:

- **Main declared row — `mistral-small-4-data-processing-cpu16` (whole sample):**
  - Active clock: `2,996.6` → **`32,840.7` rows/s** (**`10.9593×`**, `+995.93%`; `33.37 s → 3.05 s`).
  - Whole launch-to-exit: **`50.2 s → 20.6 s` (`2.44×`)**, saving `29.6 s` of the `30.3 s` active-clock reduction (head warm-up `21.1 s`, warm-up/median `0.93`; CPU-sec/CPU `0.75 → 0.23`).
  - Checks: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` on all 3 repeats.
- **Supporting modularity evidence — `mistral-small-4-tokenization-cpu16` (whole sample) & 6-family parity:**
  - Active clock: `2,692,616.4` → **`48,428,039.1` text-tokens/s** (**`17.9855×`**, `+1698.55%`; `38.86 s → 2.16 s`).
  - Whole launch-to-exit: **`60.9 s → 24.8 s` (`2.46×`)**, saving `36.1 s` of the `36.7 s` active-clock reduction (warm-up/median `1.08`, CPU-sec/CPU `0.74 → 0.36`; all 4 checks pass on all 3 repeats).
  - Bit-identical SHA-256 `batch_digests` verified across 6 model families: Mistral Small 4, GPT-OSS-20B, Nemotron-3.5, Inkling-2-Mini, Qwen3-8B, and Gemma-4-26B.

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only (`run.hardware: ""`); requires 16 usable CPU cores (~1 minute per `measure` launch).

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Limits

The C99 kernels compile on Linux when `gcc`/`cc` is available (`< 0.5 s` cold compile in a temp directory removed immediately after `dlopen`; `HALO_DISABLE_NATIVE_DATA=1` forces the Python/PyArrow/Rust fallback). The C99 ByteLevel-BPE scanner activates only for probe-verified Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 ByteLevel-BPE fast tokenizers without normalizers beyond NFC; other fast tokenizers (such as Gemma 4) fall back to batched Rust `encode_batch_fast` into `int32` Arrow, and slow/custom tokenizers fall back to single-string `__call__`. The parallel Parquet reader handles flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` string/binary columns and delegates all other schemas/encodings to `pyarrow.parquet.read_table`. Chat and VLM tokenization paths are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
