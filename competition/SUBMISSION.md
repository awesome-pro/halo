# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603` (pinned HF rev `a11f36bebf70`, Apache-2.0)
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

Measured via `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` inside stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on a B200 node's 16 pinned CPUs (cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side, commit `dae4b455651e`, `gcc 13.3.0` C99 compile `446–473 ms` with zero fallback). Both active-clock throughput and full process launch-to-exit wall time are reported below:

- **Main declared row — `mistral-small-4-data-processing-cpu16` (whole sample, stock `blackwell-1.3.0`):**
  - Active clock: `3,593.2` → **`43,103.4` rows/s** (**`11.9957×`**, `+1099.57%`; `27.83 s → 2.32 s`).
  - Whole launch-to-exit: **`40.3 s → 14.7 s` (`2.74×`)**, saving `25.6 s` vs `25.5 s` active-clock reduction (head warm-up `14.6 s`, warm-up/median `0.99`; total CPU-seconds `352.9 s → 9.25 s`, `38.1×` reduction; CPU-sec/CPU `0.79 → 0.25`).
  - Checks: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` on all 3 repeats (`kit_modified: false`, `verdict.pass: true`).
- **Supporting modularity evidence — `mistral-small-4-tokenization-cpu16` (exact same commit `dae4b455651e`, stock `blackwell-1.3.0`, run on Modal 16 pinned CPUs, distinct from the primary Nebius B200 node host; `noise_margin = 19.03%`) & 6-family parity:**
  - Active clock: `4,608,600.1` → **`52,902,049.5` text-tokens/s** (**`11.4790×`**, `+1047.90%`; `22.71 s → 1.98 s`).
  - Whole launch-to-exit: **`41.4 s → 19.6 s` (`2.11×`)**, saving `21.8 s` vs `20.73 s` active-clock reduction (warm-up/median `1.135`, CPU-seconds `248.6 s → 9.50 s` = `26.2×` reduction; all 4 checks pass on all 3 repeats, `kit_modified: false`).
  - Bit-identical SHA-256 `batch_digests` verified across 6 model families (Mistral Small 4, GPT-OSS-20B, Nemotron-3.5, Inkling-2-Mini, Qwen3-8B, Gemma-4-26B), plus `1,416/1,416` Linux x86_64 C99 differential fuzz checks across 4 real tokenizers and 14 adversarial Parquet/Unicode/control-byte datasets, `624` native C99 BFD checks, `142/142` targeted data-pipeline pytests, `17/17` Unicode fuzz suites, and `111/111` repository convention tests (`4,145` subtests).

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only row executed on a B200 node (`run.hardware: "B200"`, per `README.md`); requires 16 usable CPU cores (~3 min cold incl. FineWeb-Edu sample download/prep; ~1 min warm per `measure` launch).

## What it builds on & third-party materials

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`). Reference materials: `mistralai/Mistral-Small-4-119B-2603` (pinned HF rev `a11f36bebf70`, Apache-2.0) and `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By 1.0).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **Nebius Cloud (B200 Node · CPU-only)** | 16 pinned CPUs (CPUs 0–15, zero GPU compute) inside stock `halo:blackwell-1.3.0` (`gcc 13.3.0`) | 8 cold launches (~4.5 min wall) | Official primary `mistral-small-4-data-processing-cpu16` 3-repeat run (`dae4b455651e` vs `db5cca3f2f52`). |
| **Modal (16 CPUs · CPU-only)** | 16 pinned CPUs (zero GPU compute) inside stock `halo:blackwell-1.3.0` (`gcc 13.3.0`) | 8 cold launches (~6 min wall) + differential fuzzing (~5 min) | Supporting `mistral-small-4-tokenization-cpu16` run on exact commit `dae4b455651e`, `1,416/1,416` C99 differential fuzzing (`624` BFD checks), and `142/142` targeted data-pipeline pytests. |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Development & verification | C99 authoring, 6-family SHA-256 parity, `17/17` Unicode fuzz suites, and `111/111` repo convention tests (`4,145` subtests). |
| **Hugging Face Hub / Spaces** | Hub downloads & static Space | Reference pulls & writeup hosting | Tokenizer/dataset downloads (`mistralai/Mistral-Small-4-119B-2603` rev `a11f36bebf70`, Apache-2.0; `HuggingFaceFW/fineweb-edu` `sample-10BT`, ODC-By 1.0) and public writeup hosting. |

## Limits

The C99 kernels compile on Linux when `gcc`/`cc` is available (`< 0.5 s` cold compile in a temp directory removed immediately after `dlopen`; `HALO_DISABLE_NATIVE_DATA=1` forces the Python/PyArrow/Rust fallback). Under `docker run --read-only --tmpfs /tmp` without `:exec`, `/tmp` mounts `noexec`, so `ctypes.CDLL` in `tempfile.TemporaryDirectory()` catches `OSError` and falls back safely to Python/PyArrow/Rust (`HALO_DISABLE_NATIVE_DATA=1` equivalent) without crashing, unless `TMPDIR` points to an executable directory. The C99 ByteLevel-BPE scanner activates only for probe-verified Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 ByteLevel-BPE fast tokenizers without normalizers beyond NFC; other fast tokenizers (such as Gemma 4) fall back to batched Rust `encode_batch_fast` into `int32` Arrow, and slow/custom tokenizers fall back to single-string `__call__`. The parallel Parquet reader handles flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` string/binary columns and delegates all other schemas/encodings to `pyarrow.parquet.read_table`. Chat and VLM tokenization paths are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
