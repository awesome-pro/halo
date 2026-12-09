# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603` (pinned HF rev `a11f36bebf709121056b1dbcc943d1c6afbe494d`, Apache-2.0 — Hub default has since moved; retain pinned rev)
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

Halo's raw-text preparation path (`load_dataset_from_source` → `tokenize_dataset` → `coordinated_pack`) is CPU-bound across Parquet decoding, HuggingFace `datasets.map` Python overhead, single-threaded BFD bin-packing, and repeated 17 MB `tokenizer.json` JSON parsing/serialization. Because online training launches share these exact modules (`halo/data/sources/loading.py`, `halo/data/pipeline/`), accelerating them directly reduces launch-to-first-train-step wall-clock time on multi-GPU nodes as well as offline dataset baking (`7b47f83a72fa`, `halo/` diff `+5,914/-22` across 8 files vs `db5cca3f2f52`; `+62/-2` over `dae4b455`).

All C99 code lives in a single self-contained module (`halo/data/pipeline/_native_data.py`) so it requires zero external build steps, zero packaging/lockfile changes, and zero persistent disk cache. On first use on Linux, it splits four focused kernels into 5 independent C99 translation units, compiles them concurrently with `gcc`/`cc` in `< 0.5 s` (`374 ms` cold compile on Modal `blackwell-1.3.0`; `446–473 ms` on Nebius `blackwell-1.3.0`) inside an isolated temporary directory, loads the shared object via `_load_shared_library()` (added in `7b47f83a` to survive `noexec /tmp` under `docker run --read-only --tmpfs /tmp` without `:exec`: (1) direct `ctypes.CDLL(so_path)` fast path; (2) anonymous in-memory `os.memfd_create` → `/proc/self/fd/<fd>`; (3) self-deleting `TemporaryDirectory` on an alternate writable mount — `HALO_DATA_ROOT`, `HF_HOME`, `XDG_CACHE_HOME`, `~`, `/dev/shm` — unlinked immediately with zero persistent cache), removes the temp directory right after `dlopen`, and emits one `INFO` line recording native activation or fallback. Only if `gcc`/`cc` is absent, `HALO_DISABLE_NATIVE_DATA=1` is set, or all executable load paths fail does every caller fall back cleanly to Python/PyArrow/Rust.

- **16-thread ByteLevel-BPE tokenizer (`halo/data/pipeline/fast_text_encoding.py`, `halo/data/preprocessed/tokenization.py`):** Reads Arrow `StringArray`/`LargeStringArray` buffers directly (zero Python string allocation), runs a probe-verified zero-backtracking C99 pre-tokenizer for Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 regexes with a verified BMP Unicode table, encodes via a shared L3-resident open-addressed vocab/merge hash table, routes added-token rows and exotic non-ASCII islands cleanly through GIL-releasing Rust `encode_batch_fast` at hard regex boundaries, and fuses patch splicing straight into preallocated `int32` Arrow buffers (keeping ephemeral `scratch_dataset_maps` tables in memory when caching is disabled and RAM permits).
- **16-thread Snappy Parquet loader (`halo/data/sources/loading.py`):** Decodes flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` Parquet data pages across threads directly into Arrow buffers alongside a parallel 128-bit content fingerprint, falling back transparently to `pyarrow.parquet.read_table` for nullable or non-string columns.
- **16-thread bitmask BFD sequence packer (`halo/data/pipeline/sequence_packing.py`, `halo/data/pipeline/coordinated_map.py`):** Packs 1,000-row batches in parallel using linear-time stable counting sort, a 2-level 64-bit occupancy bitmask, and direct Arrow buffer `memcpy`, matching TRL's `_pack_bfd` bit for bit.
- **Fast local tokenizer loading & mutation-guarded hashing (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/map_cache_key.py`):** Loads unmodified local `TokenizersBackend` checkpoints directly via `tokenizer_file`, overlaps tokenizer load with dataset read and C99 compilation, and guards on-disk `tokenizer.json` reuse against both file changes and same-size in-memory backend mutations (normalizer, pre-tokenizer, post-processor, decoder, model, added-token flags, truncation/padding), falling back to `backend.to_str()` whenever anything changes.

## Result

**BOTH** reference rows were measured **CPU-only (16 pinned CPUs, zero GPU compute)** on the **exact same commit (`7b47f83a72fa701fa03a7f27ab9983a5d1500bdf`)** and **exact same dedicated 16-vCPU NVIDIA Brev `1× NVIDIA H200 SXM` node** (`run.hardware: ""` left empty for CPU-only rows per the live Discord FAQ, keeping `run.gpus: 1` per `README.md`) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` via `compare.py run ... --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` (cold whole-sample runs, 1 warm-up + 3 interleaved repeats per side). Per live competition scoring rules (Discord FAQ), judges convert a category row speedup `s` into an end-to-end training-run gain via `1 / (1 - p + p / s)` using the phase share `p` measured on the base SFT run, and CPU-only entries that do not modify the GPU training step loop are capped at `85 / 100` points:

- **Main declared row — `mistral-small-4-data-processing-cpu16` (`wall_seconds = 397.0 s`, `noise_margin = 5.65%`):**
  - Active clock: `2,137.8` → **`35,335.7` rows/s** (**`16.5293×`**, `+1,552.93%`; peak repeat `35,625.2 rows/s`; `46.78 s → 2.83 s`).
  - Whole launch-to-exit: **`62.6 s → 18.0 s` (`3.48×`)**, saving `44.6 s` vs `43.95 s` active-clock reduction (head warm-up `17.9 s`, warm-up/median `1.00`; total CPU-seconds `458.6 s → 11.36 s`, `40.4×` reduction; CPU-sec/core/s `0.61 → 0.25`).
  - Checks: `inputs ok`, `batch_digests ok`, `cold_launches ok`, `whole_launch ok` on all 3 repeats (`4/4` checks PASS, `kit_modified: false`, `verdict.pass: true`).
- **Supporting modularity evidence — `mistral-small-4-tokenization-cpu16` (`wall_seconds = 288.4 s`, `noise_margin = 10.94%`, exact same commit `7b47f83a72fa` & H200 node):**
  - Active clock: `2,777,472.8` → **`63,902,913.5` text-tokens/s** (**`23.0076×`**, `+2,200.76%`; peak repeat `65.67M tok/s`; `37.68 s → 1.64 s`).
  - Whole launch-to-exit: **`53.1 s → 16.4 s` (`3.24×`)**, saving `36.7 s` vs `36.04 s` active-clock reduction (head warm-up `16.5 s`, warm-up/median `0.98`; total CPU-seconds `434.1 s → 10.82 s`, `40.1×` reduction; CPU-sec/core/s `0.72 → 0.41`).
  - Checks: `4/4` checks PASS on all 3 repeats (`kit_modified: false`, `verdict.pass: true`).
- **Candid cross-host comparison:** Relative speedup scales with host base single-thread clock and storage layer:
  - **Nebius Cloud B200 node** (earlier `dae4b455`, `halo:blackwell-1.3.0`, faster base single-thread clock, `259.3 s` wall): DP `3,593.2 → 43,103.4 rows/s` (**`11.9957×`**, `noise_margin = 1.23%`, launch→exit `40.3 s → 14.7 s`, active `27.83 s → 2.32 s`, CPU-s `352.9 s → 9.25 s`, `head_cpu_share = 0.250`).
  - **Modal 16-CPU gVisor container** (exact `7b47f83a`, `halo:blackwell-1.3.0`): tokenization `4.85M → 51.83M text-tokens/s` (**`10.6762×`**, `noise_margin = 12.39%`, `head_cpu_share = 0.287`); DP `4,395.4 → 19,798.1 rows/s` (**`4.5043×`**, `noise_margin = 47.32%`, `head_cpu_share = 0.144`) under gVisor virtual-FS write throttling.
- **Gate 1 verification on `7b47f83a` & 6-family parity:**
  - On exact `7b47f83a` (`blackwell-1.3.0`, Modal 16-CPU): `20/20` env convention tests (`132` subtests) PASS; `137/137` targeted data-pipeline pytests PASS; real `noexec /tmp` simulation PASS for both `os.memfd_create` (`/proc/self/fd/3`) and alternate-mount fallback (with immediate unlink, `0` leftovers); cold `gcc` compile `374 ms`.
  - Earlier `dae4b455` (100% unchanged C99 kernel source): bit-identical SHA-256 `batch_digests` across 6 model families (Mistral Small 4, GPT-OSS-20B, Nemotron-3.5, Inkling-2-Mini, Qwen3-8B, Gemma-4-26B), `1,416/1,416` Linux x86_64 C99 differential fuzz checks across 4 real tokenizers and 14 adversarial Parquet/Unicode/control-byte datasets, `624` native C99 BFD checks, `17/17` Unicode fuzz suites, and `111/111` repository convention tests (`4,145` subtests).

Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16.json`, `competition/artifacts/mistral-small-4-tokenization-cpu16.json`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only row measured on 16 pinned CPUs of a dedicated `1× NVIDIA H200 SXM` node (`run.hardware: ""` per the live Discord FAQ for CPU-only rows; `README.md:185` notes the host machine GPU type `H200`); requires 16 usable CPU cores and pinned tokenizer rev `a11f36bebf709121056b1dbcc943d1c6afbe494d` (selected automatically by `rows.yaml`; the Hub default revision has since moved). Expect ~3 min cold incl. FineWeb-Edu sample download/prep (~1 min warm per `measure` launch).

## What it builds on & third-party materials

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`). Reference materials: `mistralai/Mistral-Small-4-119B-2603` (pinned HF rev `a11f36bebf709121056b1dbcc943d1c6afbe494d`, Apache-2.0) and `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By 1.0).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **NVIDIA Brev (`1× H200 SXM` Node · CPU-only)** | Dedicated 16 pinned CPUs (CPUs 0–15, zero GPU compute) inside stock `halo:hopper-1.3.0` | 8 cold launches DP (`397.0 s` wall) + 8 cold launches TOK (`288.4 s` wall) | Official primary `mistral-small-4-data-processing-cpu16` (`16.5293×`) and supporting `mistral-small-4-tokenization-cpu16` (`23.0076×`) runs on exact commit `7b47f83a72fa`. |
| **Nebius Cloud (B200 Node · CPU-only)** | 16 pinned CPUs (CPUs 0–15, zero GPU compute) inside stock `halo:blackwell-1.3.0` (`gcc 13.3.0`) | 8 cold launches (`259.3 s` wall) | Earlier cross-host DP sweep on `dae4b455` (`11.9957×`, `43,103.4 rows/s`, faster base single-thread clock). |
| **Modal (16 CPUs · CPU-only)** | 16 pinned CPUs (gVisor container, zero GPU compute) inside stock `halo:blackwell-1.3.0` (`gcc 13.3.0`) | Gate 1 suite + cross-host checks (`386.0 s` DP, `287.6 s` TOK) + prior fuzzing (~5 min) | Gate 1 on `7b47f83a` (`20/20` env tests, `137/137` pytests, `noexec /tmp` sim, `374 ms` cold `gcc`), cross-host sanity check (`10.676×` TOK / `4.504×` DP under gVisor FS throttling), and prior `dae4b455` `1,416/1,416` C99 diff fuzzing (`624` BFD checks). |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Development & verification | C99 authoring, 6-family SHA-256 parity, `17/17` Unicode fuzz suites, and `111/111` repo convention tests (`4,145` subtests). |
| **Hugging Face Hub / Spaces** | Hub downloads & static Space | Reference pulls & writeup hosting | Tokenizer/dataset downloads (`mistralai/Mistral-Small-4-119B-2603` rev `a11f36bebf70`, Apache-2.0; `HuggingFaceFW/fineweb-edu` `sample-10BT`, ODC-By 1.0) and public writeup hosting. |

## Limits

The C99 kernels compile on Linux when `gcc`/`cc` is available (`< 0.5 s` cold compile in an isolated temp directory removed immediately after `dlopen`; `HALO_DISABLE_NATIVE_DATA=1` forces the Python/PyArrow/Rust fallback). Read-only container / `noexec /tmp` environments (`docker run --read-only --tmpfs /tmp` without `:exec`) are handled in `7b47f83a` by `_load_shared_library()` (`halo/data/pipeline/_native_data.py`): direct `ctypes.CDLL(so_path)` → anonymous in-memory `os.memfd_create` (`/proc/self/fd/<fd>`) → self-deleting `TemporaryDirectory` on an alternate writable mount (`HALO_DATA_ROOT`, `HF_HOME`, `XDG_CACHE_HOME`, `~`, `/dev/shm`; deduplicated by filesystem device ID `st_dev`, which can skip an executable bind mount or second writable directory sharing `st_dev` with an already-rejected path), unlinked immediately (zero persistent cache). Every stage falls back safely to Python/PyArrow/Rust only if `gcc`/`cc` is absent, `HALO_DISABLE_NATIVE_DATA=1` is set, or all executable load paths fail (note: full Python fallback preserves bit-exact parity while losing the C99 speedup). Observed relative speedup varies across hosts with base single-thread CPU clock and filesystem write throughput (`16.5293×` DP on Brev H200 node vs `11.9957×` on Nebius B200 node vs `4.5043×` on gVisor-throttled Modal virtual FS). The C99 ByteLevel-BPE scanner activates only for probe-verified Mistral/Nemotron, o200k (GPT-OSS / Inkling-2), and Qwen3 fast tokenizers without normalizers beyond NFC; other fast tokenizers (such as Gemma 4) fall back to batched Rust `encode_batch_fast` into `int32` Arrow, and slow/custom tokenizers fall back to single-string `__call__`. The parallel Parquet reader handles flat non-null `UNCOMPRESSED`/`SNAPPY` `BYTE_ARRAY` string/binary columns and delegates all other schemas/encodings to `pyarrow.parquet.read_table`. Chat and VLM tokenization paths are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @awesome-pro, 2026-12-02
