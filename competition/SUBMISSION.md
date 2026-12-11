# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603` (pinned HF rev `a11f36bebf709121056b1dbcc943d1c6afbe494d`, Apache-2.0; Hub default has since moved, so keep this revision)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

Halo's raw-text prep pipeline (`load_dataset_from_source` → `tokenize_dataset` → `coordinated_pack`) is CPU-bound on Parquet decoding, repeated 17 MB `tokenizer.json` parsing and serialization, HuggingFace `datasets.map` Python overhead, and single-threaded BFD packing. Online training jobs reuse `halo/data/sources/loading.py` and `halo/data/pipeline/`, so speeding them up cuts both offline dataset baking and time to first training step. Commit `7b47f83a72fa` (`+5,914/-22` across 8 files in `halo/` vs `db5cca3f2f52`; `+62/-2` over `dae4b455`) moves the four hot stages to runtime-compiled C99 kernels in `halo/data/pipeline/_native_data.py`.

Keeping all C99 source in one module avoids external build steps, lockfile edits, and persistent disk caches. On first Linux call, it emits 5 independent C99 translation units into a temporary directory, compiles them concurrently with `gcc`/`cc` in `< 0.5 s` (`374 ms` on Modal `blackwell-1.3.0`; `446–473 ms` on Nebius `blackwell-1.3.0`), loads the `.so` via `_load_shared_library()` (safe under `noexec /tmp`; see Limits), removes the temp directory right after `dlopen`, and logs one `INFO` line noting native or fallback mode. Callers fall back to Python/PyArrow/Rust when `gcc`/`cc` is missing, `HALO_DISABLE_NATIVE_DATA=1` is set, or every load path fails.

- 16-thread ByteLevel-BPE tokenizer (`halo/data/pipeline/fast_text_encoding.py`, `halo/data/preprocessed/tokenization.py`): scans Arrow `StringArray`/`LargeStringArray` buffers without Python string allocations, runs a probe-verified zero-backtracking pre-tokenizer for Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 with a verified BMP Unicode table, and encodes through a shared L3-resident open-addressed vocab/merge table. Added-token rows and exotic non-ASCII islands route to GIL-releasing Rust `encode_batch_fast` at hard regex boundaries. Patch splicing writes straight into preallocated `int32` Arrow buffers, and ephemeral `scratch_dataset_maps` tables stay in memory when caching is off and RAM permits.
- 16-thread Snappy Parquet loader (`halo/data/sources/loading.py`): decodes flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` pages across threads directly into Arrow buffers while computing a parallel 128-bit content fingerprint; nullable or non-string columns go to `pyarrow.parquet.read_table`.
- 16-thread bitmask BFD sequence packer (`halo/data/pipeline/sequence_packing.py`, `halo/data/pipeline/coordinated_map.py`): packs 1,000-row batches in parallel with linear-time stable counting sort, a 2-level 64-bit occupancy bitmask, and direct Arrow buffer `memcpy`, matching TRL's `_pack_bfd` bit for bit.
- Local tokenizer loading and guarded cache keys (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/map_cache_key.py`): reads unmodified local `TokenizersBackend` checkpoints directly via `tokenizer_file`, overlaps that read with dataset loading and C99 compilation, and checks `tokenizer.json` reuse against file edits and same-size in-memory mutations (normalizer, pre-tokenizer, post-processor, decoder, model, added-token flags, truncation/padding), reverting to `backend.to_str()` if anything differs.

## Result

Both CPU-only reference rows (16 pinned CPUs, zero GPU compute) ran on commit `7b47f83a72fa701fa03a7f27ab9983a5d1500bdf` and the same dedicated 16-vCPU NVIDIA Brev `1× NVIDIA H200 SXM` node inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Per Discord FAQ blocks 152–153, `run.hardware` stays `""` for CPU-only rows (with `run.gpus: 1` and the host GPU type `H200` noted per `README.md:185`). Each row used `compare.py run ... --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` (cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side). Under the FAQ scoring rules, judges map a row speedup `s` to end-to-end training gain via `1 / (1 - p + p / s)` using the base SFT phase share `p`, and CPU-only entries that do not change the training loop are capped at `85/100` points.

| Row (`7b47f83a72fa`, Brev `1× H200` CPU-only) | Active rate | Gain (margin) | Active clock | Launch → exit | Total CPU-s (per core/s) | Warm-up / med | Wall |
|---|---|---:|---:|---:|---:|---:|---:|
| `mistral-small-4-data-processing-cpu16` (primary) | `2,137.8 → 35,335.7` rows/s (peak `35,625.2`) | **`16.5293×`** (`+1,552.93%`, `5.65%`) | `46.78 → 2.83 s` | `62.6 → 18.0 s` (`3.48×`, saves `44.6 s` vs `43.95 s` active) | `458.6 → 11.36 s` (`40.4×`, `0.61 → 0.25`) | `1.00` (`17.9 s`) | `397.0 s` |
| `mistral-small-4-tokenization-cpu16` (supporting) | `2,777,472.8 → 63,902,913.5` tok/s (peak `65.67M`) | **`23.0076×`** (`+2,200.76%`, `10.94%`) | `37.68 → 1.64 s` | `53.1 → 16.4 s` (`3.24×`, saves `36.7 s` vs `36.04 s` active) | `434.1 → 10.82 s` (`40.1×`, `0.72 → 0.41`) | `0.98` (`16.5 s`) | `288.4 s` |

All 3 repeats of both rows pass `4/4` harness checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) with `kit_modified: false` and `verdict.pass: true`.

Relative speedup shifts with base single-thread clock and filesystem speed:
- Nebius Cloud B200 node (`dae4b455`, `halo:blackwell-1.3.0`, faster base single-thread clock, `259.3 s` wall): data processing `3,593.2 → 43,103.4 rows/s` (`11.9957×`, `noise_margin = 1.23%`, launch `40.3 → 14.7 s`, active `27.83 → 2.32 s`, CPU-s `352.9 → 9.25 s`, `head_cpu_share = 0.250`).
- Modal 16-CPU gVisor container (`7b47f83a`, `halo:blackwell-1.3.0`): tokenization `4.85M → 51.83M text-tokens/s` (`10.6762×`, `noise_margin = 12.39%`, `head_cpu_share = 0.287`); data processing `4,395.4 → 19,798.1 rows/s` (`4.5043×`, `noise_margin = 47.32%`, `head_cpu_share = 0.144`) due to gVisor virtual-FS write throttling.

Verification on `7b47f83a` (Modal 16-CPU `blackwell-1.3.0`) passed `20/20` env convention tests (`132` subtests), `137/137` data-pipeline pytests, and `noexec /tmp` simulations for both `os.memfd_create` (`/proc/self/fd/3`) and the alternate-mount fallback (`0` leftover files, `374 ms` cold `gcc` compile). Earlier testing on `dae4b455` (identical C99 source) verified bit-identical SHA-256 `batch_digests` across 6 families (Mistral Small 4, GPT-OSS-20B, Nemotron-3.5, Inkling-2-Mini, Qwen3-8B, Gemma-4-26B), `1,416/1,416` x86_64 C99 differential fuzz checks across 4 real tokenizers and 14 adversarial Parquet/Unicode/control-byte datasets, `624` native BFD checks, `17/17` Unicode fuzz suites, and `111/111` repository convention tests (`4,145` subtests).

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Requires 16 usable CPU cores and pinned tokenizer revision `a11f36bebf709121056b1dbcc943d1c6afbe494d` (selected by `rows.yaml`). Expect ~3 min cold including FineWeb-Edu download and prep (~1 min warm per `measure` launch).

## What it builds on & third-party materials

Builds only on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`). Third-party inputs: `mistralai/Mistral-Small-4-119B-2603` (rev `a11f36bebf709121056b1dbcc943d1c6afbe494d`, Apache-2.0) and `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By 1.0).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **NVIDIA Brev (`1× H200 SXM`, CPU-only)** | 16 pinned CPUs (0–15, zero GPU compute), `halo:hopper-1.3.0` | 8 cold DP (`397.0 s`) + 8 cold TOK (`288.4 s`) | Primary `data-processing` (`16.5293×`) and supporting `tokenization` (`23.0076×`) runs on `7b47f83a72fa`. |
| **Nebius Cloud (B200 node, CPU-only)** | 16 pinned CPUs (0–15, zero GPU compute), `halo:blackwell-1.3.0` (`gcc 13.3.0`) | 8 cold launches (`259.3 s`) | Earlier cross-host DP run on `dae4b455` (`11.9957×`, `43,103.4 rows/s`). |
| **Modal (16 CPUs, CPU-only)** | 16 pinned CPUs (gVisor, zero GPU compute), `halo:blackwell-1.3.0` (`gcc 13.3.0`) | Gate 1 + cross-host (`386.0 s` DP, `287.6 s` TOK) + fuzzing (~5 min) | `7b47f83a` unit/env/`noexec /tmp` suite, gVisor cross-check, and prior `dae4b455` C99 diff fuzzing. |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Dev & verification | Kernel authoring, 6-family SHA-256 parity, Unicode fuzz suites, and repo convention tests. |
| **Hugging Face Hub / Spaces** | Hub downloads & static Space | Reference pulls & hosting | Tokenizer/dataset pulls and public writeup hosting. |

## Limits

Native kernels require Linux with `gcc`/`cc` on `PATH`; `HALO_DISABLE_NATIVE_DATA=1` disables them. To handle read-only containers and `noexec /tmp` (`docker run --read-only --tmpfs /tmp` without `:exec`), `_load_shared_library()` in `halo/data/pipeline/_native_data.py` tries: (1) direct `ctypes.CDLL(so_path)`, (2) anonymous in-memory `os.memfd_create` via `/proc/self/fd/<fd>`, and (3) a self-deleting `TemporaryDirectory` on `HALO_DATA_ROOT`, `HF_HOME`, `XDG_CACHE_HOME`, `~`, or `/dev/shm`, unlinked immediately with no persistent cache. Alternate-mount candidates are deduplicated by `st_dev`, so an executable bind mount sharing a device ID with a rejected directory can be skipped. Falling back to Python/PyArrow/Rust preserves bit-exact parity without the C99 speedup.

Relative speedup depends on base single-thread clock and filesystem write throughput (`16.5293×` on Brev, `11.9957×` on Nebius, `4.5043×` on gVisor-throttled Modal). The C99 ByteLevel-BPE scanner runs only on probe-verified Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 fast tokenizers whose normalizer is no stronger than NFC; other fast tokenizers (such as Gemma 4) use batched Rust `encode_batch_fast` into `int32` Arrow, and slow or custom tokenizers use single-string `__call__`. The parallel Parquet reader handles flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` string/binary columns and sends all other schemas or encodings to `pyarrow.parquet.read_table`. Chat and VLM tokenization paths are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
