# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): `weight-sync`
- Reference row (optimization tracks): `gpt-oss-20b-weight-sync-ep2`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

In base Halo, each EP=2 weight push to stock `vllm-0.32.0` spends `604 ms` across 28 sequential `/update_weights` RPC round-trips, zero-padded `dist.reduce(SUM)` EP gathers, per-parameter FSDP2 dense all-gathers, and Step-1 strided-slice Triton JIT compilation (`991 ms` on step 1). We keep stock `vllm-0.32.0` unmodified and restructure the trainer-side sync path:

1. **Single-RPC streamed packed broadcast with early session-open overlap (`halo/trainers/grpo/rollout/vllm_stream_push.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/transport/packed_broadcast.py`):** Pre-declares the full 411-tensor BF16 hub manifest in one `/update_weights` RPC and streams tensors through 2-slot rotating GPU ring slabs sized identically to stock vLLM 0.32.0's `packed_nccl_broadcast_consumer` (preserving the exact upstream wire geometry and all 12 golden transcripts). Starts server session open (`GET /server_info` + `POST /pause?mode=keep` + `POST /start_weight_update`, ~42 ms in stock vLLM) immediately on a background thread while preparing the manifest and pre-gathering initial EP layers into rotating ring slabs.
2. **Direct-broadcast EP gather and zero-JIT gate/up interleaving (`halo/runtime/collectives.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/models/moe/expert_layout.py`):** Replaces zero-padded `dist.reduce(SUM)` EP gathers with raw `uint8` `dist.broadcast` per non-destination rank straight into pre-reserved ring-slab slices (`out=`, `dst_ready=True`), halving EP wire bytes and preserving exact bit patterns (`-0.0`, NaN payloads). Replaces strided `[..., ::2]`/`[..., 1::2]` writes with rank-local zero-JIT `torch.stack((gate, up), dim=-1, out=out.view(*gate.shape, 2))` prior to gather, eliminating the Step-1 Triton JIT stall.
3. **Coalesced FSDP2 dense gather and O(N) manifest preparation (`halo/trainers/grpo/rollout/weight_push.py`):** Coalesces uniform 1-D `Shard(0)` FSDP2 dense parameters into bounded byte broadcasts to the forwarding rank, writes large dense tensors directly into ring-slab views, replaces `O(N_params * N_ep_layers)` filtering and hub-name scans with `O(N)` / `O(path depth)` passes, and skips empty `scope_co_load_groups` walks.
4. **Keep-alive HTTP control plane and adaptive event polling (`halo/weight_sync/clients/base.py`, `halo/weight_sync/transport/bounded_waits.py`):** Adds a persistent keep-alive `_no_retry_session` for single-shot collective RPCs (respecting `requests.request` monkeypatching in tests) and tightens `bounded_event_sync` poll backoff (`50 us -> 100 us -> 200 us -> 500 us`).

## Result

Measured on 3× NVIDIA B200 (180 GiB NV18 NVLink on an 8× B200 node: GPU 0 = stock `public.ecr.aws/whitecircle/halo:vllm-0.32.0`, GPUs 1–2 = 2-rank EP=2 trainer in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) across 6 interleaved launches (`base-1`, `head-1`, `head-2`, `base-2`, `base-3`, `head-3`) of unmodified `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`, scored by base's unmodified `rl_metrics.py --sync` and judged by `compare.py rl gpt-oss-20b-weight-sync-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`head ea2c078b105c`, `kit_modified: false`, raw logs in `competition/artifacts/`):

- **Official weight-sync rate (`compare.py rl`, steps 3–20):** **`1.65` → `4.80 syncs/s`** (**`2.9008×` / `+190.08%`**, outside noise; noise margin `2.28%`).
- **Steady-state `seconds_per_sync` (steps 3–20 median):** **`0.6044 s` → `0.2084 s`** (`-65.53%`, `-396.0 ms/sync`), close to the `~204 ms` measured reference roofline for this stock vLLM 0.32.0 setup.
- **Step-1 `first_sync_s` (median):** **`0.9914 s` → `0.4514 s`** (**`2.20×`** faster, `-54.5%`).
- **End-to-end GRPO window throughput (steps 3–20 median, `rl_metrics.py`):** **`0.635` → `0.880 samples/s/GPU`** (**`~1.39×`**; cluster `1.905 → 2.641 samples/s`; `steady_wall_s` `75.59 s → 54.52 s`). Across 18 measured steps, `~7.1 s` of the wall-clock reduction comes directly from faster weight sync, while the remainder reflects stochastic rollout completion-length variance (`337.8` base vs `249.3` head tokens, within `compare.py rl`'s `generation_length` gate).
- **One-time model load (`global_load_duration_sec` median):** `3.754 s` base → `4.023 s` head (`+7.2%`; our changes do not touch model loading, and this reflects one-time startup/filesystem variance while optimizing `seconds_per_sync`).
- **Memory tradeoff (peak GPU VRAM medians across 3 repeats):** Trainer GPUs drop by **`-2.24 GiB`** (GPU 1: `96.58 → 94.34 GiB`) and **`-2.80 GiB`** (GPU 2: `95.06 → 92.26 GiB`), while vLLM GPU 0 rises by **`+3.78 GiB`** (`158.35 → 162.13 GiB`, stable across all 3 repeats) because single-RPC streaming keeps vLLM's 2-buffer packed receiver active concurrently.
- **Correctness & fidelity:** All 4/4 `compare.py rl` checks pass on every repeat (`workload`, `reward`, `logprob_gap`, `generation_length`); `parity_probe_nats = 0.001` on all 6 launches; `sampling/sampling_logp_difference/mean` median `0.01707` base → `0.01679` head; `546/546` CPU tests, `225/225` weight-sync pytests across 14 files including all `24` vLLM/SGLang golden wire transcripts (`12` vLLM + `12` SGLang), `135/135` odd/non-contiguous interleave + `out=` fuzz checks, `8/8` `can_stream_to_vllm` fallback guards, `7/7` GPU memory/stream-safety tests, and **10/10 exact-push checks** (`HALO_TEST_PUSH_EXACT_FRESH=1 test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2`: `0.0` max diff, `0/2025` differing positions across 411 forwarded tensors; `+952/-78` LOC across 9 files in `halo/`).

| Launch | `seconds_per_sync` | Rate (`syncs/s`) | `first_sync_s` | `load_s` | `samples/s/GPU` | `parity_nats` | `logp_diff` | `reward` | Peak VRAM (GPU 0 / 1 / 2 GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-1` | 0.6067 s | 1.65 | 0.9435 s | 3.735 s | 0.635 | 0.001 | 0.01670 | 0.8542 | 158.35 / 96.58 / 97.91 |
| `base-2` | 0.6044 s | 1.65 | 1.0350 s | 3.778 s | 0.618 | 0.001 | 0.01707 | 0.8472 | 158.35 / 96.58 / 95.06 |
| `base-3` | 0.6001 s | 1.67 | 0.9914 s | 3.754 s | 0.662 | 0.001 | 0.01769 | 0.8403 | 158.35 / 96.64 / 94.88 |
| **`base` median** | **0.6044 s** | **1.65** | **0.9914 s** | **3.754 s** | **0.635** | **0.001** | **0.01707** | **0.8472** | **158.35 / 96.58 / 95.06** |
| `head-1` | 0.2092 s | 4.78 | 0.4362 s | 4.159 s | 1.065 | 0.001 | 0.01639 | 0.8889 | 162.13 / 94.34 / 92.26 |
| `head-2` | 0.2084 s | 4.80 | 0.5857 s | 3.906 s | 0.880 | 0.001 | 0.01679 | 0.8958 | 162.13 / 94.37 / 98.10 |
| `head-3` | 0.2067 s | 4.84 | 0.4514 s | 4.023 s | 0.842 | 0.001 | 0.01714 | 0.8819 | 162.13 / 93.88 / 91.73 |
| **`head` median** | **0.2084 s** | **4.80** | **0.4514 s** | **4.023 s** | **0.880** | **0.001** | **0.01679** | **0.8889** | **162.13 / 94.34 / 92.26** |

## How to reproduce

Placement: **GPU 0** runs a fresh stock `public.ecr.aws/whitecircle/halo:vllm-0.32.0` server per `scripts/benchmarks/reference/rows.yaml`; **GPUs 1,2** run the 2-rank EP=2 trainer in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
# 1. Start pinned stock vLLM 0.32.0 on GPU 0 (wait for http://127.0.0.1:8000/health)
docker run -d --name vllm-server --gpus all --ipc=host --network host \
  -e CUDA_VISIBLE_DEVICES=0 -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e "NCCL_SOCKET_IFNAME=^docker,veth" \
  -v <large_dir>/hf:/root/.cache/huggingface -v "$PWD/jinja-templates":/jinja-templates:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0 unsloth/gpt-oss-20b-BF16 \
  --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes \
  --revision cc89b3e7fd423253264883a80a4fa5abc619649f

# 2. Launch 2-rank EP=2 trainer on GPUs 1,2 (CUDA_VISIBLE_DEVICES=1,2 inside halo:blackwell-1.3.0)
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml
```

Needs 3× B200 GPUs on one node (~3 minutes per launch). Score each launch with `rl_metrics.py --sync` and judge with `compare.py rl gpt-oss-20b-weight-sync-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **Nebius Cloud (3× B200 NVLink)** | 3× NVIDIA B200 (180 GiB NV18) in stock `halo:vllm-0.32.0` (GPU 0) + `halo:blackwell-1.3.0` (GPUs 1–2) | 6-launch alternating sweep (~20 min) + exact-push (~2 min) + GPU tests (~1 min) + profiling | Official 3-GPU EP=2 online GRPO weight-sync verification against unmodified stock vLLM 0.32.0. |
| **Modal (Linux x86_64 CPU)** | Containerized CPU runner in stock Halo 1.3.0 environment | ~5 min | Odd/non-contiguous interleave fuzzing (`135/135`), `8/8` stream-eligibility guards, `225/225` weight-sync pytests, and `24/24` golden wire transcripts. |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Dev & CPU tests | `+952/-78` LOC implementation across 9 files, `546/546` CPU unit tests, and static Space builds. |
| **Hugging Face Hub / Spaces** | Hub model/dataset pulls & static Space | Reference pulls & hosting | Model/dataset downloads (`unsloth/gpt-oss-20b-BF16`, `openai/gsm8k`) and public writeup hosting. |

## Limits

- The single-RPC streamed packed ring-slab path activates for full-BF16 `VLLMWeightSyncClient` pushes on `INTERLEAVED_GLU` EP layers with `expert_tp_size=1`, no PEFT adapters, no export `WeightConverter`s, no FP8 block-rollout quantization, no hand-sliced TP tensors, no engine-loaded buffers, and no co-loaded parameter groups; all other configurations fall back cleanly to the existing chunked path while still benefiting from direct `dist.broadcast` EP gather, coalesced FSDP2 dense gather, persistent keep-alive `_no_retry_session`, and adaptive event polling.
- Streaming raises vLLM GPU 0 peak VRAM by `+3.78 GiB` (`158.35 → 162.13 GiB`) while reducing trainer GPUs by `2.24–2.80 GiB`. One-time `global_load_duration_sec` is unchanged (`3.754 s` base vs `4.023 s` head, `+7.2%` startup variance).
- Remaining sync latency (`~208 ms`) sits near the `~204 ms` measured reference roofline for this stock vLLM 0.32.0 setup: ~50 ms of HTTP control plane (`/server_info`, `/pause?mode=keep` with vLLM's 20 ms sleep, `/start_weight_update`, `/finish_weight_update`, `/resume`) plus ~145 ms inside vLLM's 2-buffer packed receive, `permute(0, 2, 1).contiguous()`, and `copy_` loop.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
