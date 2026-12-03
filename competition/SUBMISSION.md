# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): `weight-sync`
- Reference row (optimization tracks): `gpt-oss-20b-weight-sync-ep2`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

1. **Single-RPC streamed packed broadcast with early session-open overlap (`halo/trainers/grpo/rollout/vllm_stream_push.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/transport/packed_broadcast.py`).** Replaced the 28-chunk sequential `/update_weights` round-trip with a single pre-declared 411-tensor BF16 hub manifest streamed through 2-slot rotating GPU ring slabs sized identically to stock vLLM 0.32.0's `packed_nccl_broadcast_consumer` (preserving the exact upstream wire geometry and all 12 golden transcripts). Starts the server session-open sequence (`GET /server_info` + `POST /pause?mode=keep` + `POST /start_weight_update`, ~42 ms in stock vLLM) immediately in a background thread before manifest construction, and pre-gathers initial EP layers into rotating ring slabs while `/pause` runs so GPU-to-GPU transfers burst immediately once `/update_weights` opens.
2. **Zero-copy direct-broadcast EP gather and zero-JIT gate/up interleaving (`halo/runtime/collectives.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/models/moe/expert_layout.py`).** Replaced zero-padded `dist.reduce(SUM)` EP gathers (which transmitted full `[E, ...]` zero-padded buffers from every rank) with raw `uint8` `dist.broadcast` per non-destination rank directly into pre-reserved ring-slab slices (`out=`, `dst_ready=True`), halving EP wire volume and preserving all bit patterns (`-0.0`, NaN payloads). Replaced strided `[..., ::2]`/`[..., 1::2]` writes with rank-local zero-JIT `torch.stack((gate, up), dim=-1, out=out.view(*gate.shape, 2))` before the gather, avoiding both the 850 ms Step-1 Triton JIT stall and redundant full-bank copies.
3. **Coalesced FSDP2 dense gather and O(N) manifest preparation (`halo/trainers/grpo/rollout/weight_push.py`).** Coalesced uniform 1-D `Shard(0)` FSDP2 dense parameters into bounded byte broadcasts to the forwarding rank instead of per-parameter all-gathers, wrote large dense tensors (`embed_tokens`, `lm_head`) directly into ring-slab views, replaced the `O(N_params * N_ep_layers)` dense filter and hub-name scan with `O(N)` / `O(path depth)` single-pass lookups, and skipped empty `scope_co_load_groups` module walks.
4. **Keep-alive HTTP control plane and adaptive event polling (`halo/weight_sync/clients/base.py`, `halo/weight_sync/transport/bounded_waits.py`).** Added a persistent keep-alive `_no_retry_session` for single-shot collective RPCs (while respecting `requests.request` monkeypatching in tests) and tightened `bounded_event_sync` poll backoff (`50 us -> 100 us -> 200 us -> 500 us`) to trim tail synchronization latency.

## Result

Measured on 3× NVIDIA B200 (180 GiB NV18 NVLink on an 8× B200 node: GPU 0 = stock `public.ecr.aws/whitecircle/halo:vllm-0.32.0`, GPUs 1–2 = 2-rank EP=2 trainer in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) over 6 clean interleaved launches (`base-1`, `head-1`, `head-2`, `base-2`, `base-3`, `head-3`) of unmodified `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`, scored by base's unmodified `rl_metrics.py --sync` and judged by `compare.py rl gpt-oss-20b-weight-sync-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`kit_modified: false`, full raw artifacts in `competition/artifacts/`):

- **Official headline rate (`compare.py rl`, steps 3–20):** **`1.65` → `4.80 syncs/s`** (**`2.9008×` / `+190.08%`**, outside noise; noise margin `2.28%`).
- **Median steady-state `seconds_per_sync` (steps 3–20):** **`0.6044 s` → `0.2084 s`** (**`-65.53%`**, `-396.0 ms/sync`, reaching ~98% of stock vLLM 0.32.0's measured ~204 ms control+wire roofline).
- **Step-1 `first_sync_s`:** **`0.9914 s` → `0.4514 s`** (**`2.20×` faster**, `-54.5%`), with `global_load_duration_sec` median `3.754 s` base / `4.023 s` head.
- **Correctness & fidelity:** All 4/4 `compare.py rl` checks pass on every repeat (`workload`, `reward`, `logprob_gap`, `generation_length`); `parity_probe_nats = 0.001` on all 6 launches; `sampling/sampling_logp_difference/mean` median `0.01707` base → `0.01679` head; `HALO_TEST_PUSH_EXACT_FRESH=1 test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2` passes **10/10 checks** (`0.0` max diff, `0/2025` differing positions on unchanged and restored pushes across all 411 forwarded tensors).
- **Peak GPU VRAM (medians across 3 repeats):** Trainer GPU 1 (rank 0) **`96.58 → 94.34 GiB` (`-2.24 GiB`)**, Trainer GPU 2 (rank 1) **`95.06 → 92.26 GiB` (`-2.80 GiB`)**, vLLM GPU 0 `158.35 → 162.13 GiB` (stable across all repeats, 18 GiB headroom).

| Launch | Steady `seconds_per_sync` | Rate (`syncs/s`) | Step-1 `first_sync_s` | `load_seconds` | `parity_probe_nats` | `sampling_logp_diff` | `reward` | Peak VRAM (GPU 0 / 1 / 2 GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-1` | 0.6067 s | 1.65 | 0.9435 s | 3.735 s | 0.001 | 0.01670 | 0.8542 | 158.35 / 96.58 / 97.91 |
| `base-2` | 0.6044 s | 1.65 | 1.0350 s | 3.778 s | 0.001 | 0.01707 | 0.8472 | 158.35 / 96.58 / 95.06 |
| `base-3` | 0.6001 s | 1.67 | 0.9914 s | 3.754 s | 0.001 | 0.01769 | 0.8403 | 158.35 / 96.64 / 94.88 |
| **`base` median** | **0.6044 s** | **1.65** | **0.9914 s** | **3.754 s** | **0.001** | **0.01707** | **0.8472** | **158.35 / 96.58 / 95.06** |
| `head-1` | 0.2092 s | 4.78 | 0.4362 s | 4.159 s | 0.001 | 0.01639 | 0.8889 | 162.13 / 94.34 / 92.26 |
| `head-2` | 0.2084 s | 4.80 | 0.5857 s | 3.906 s | 0.001 | 0.01679 | 0.8958 | 162.13 / 94.37 / 98.10 |
| `head-3` | 0.2067 s | 4.84 | 0.4514 s | 4.023 s | 0.001 | 0.01714 | 0.8819 | 162.13 / 93.88 / 91.73 |
| **`head` median** | **0.2084 s** | **4.80** | **0.4514 s** | **4.023 s** | **0.001** | **0.01679** | **0.8889** | **162.13 / 94.34 / 92.26** |

## How to reproduce

Start a fresh stock `halo:vllm-0.32.0` server on GPU 0 per `scripts/benchmarks/reference/rows.yaml` (`gpt-oss-20b-weight-sync-ep2`, `--revision cc89b3e7fd423253264883a80a4fa5abc619649f --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --gpu-memory-utilization 0.85`), then run on GPUs 1–2 inside `halo:blackwell-1.3.0`:

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml
```

Needs 3× B200 GPUs on one node (~3 minutes per launch; full 6-launch alternating sweep + `test_weight_push_exact.py` takes ~25 minutes). Score each launch with `rl_metrics.py --sync` and judge with `compare.py rl gpt-oss-20b-weight-sync-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Limits

- The single-RPC streamed packed ring-slab path activates for full-BF16 `VLLMWeightSyncClient` pushes on `INTERLEAVED_GLU` EP layers with `expert_tp_size=1`, no PEFT adapters, no export `WeightConverter`s, no FP8 block-rollout quantization, no hand-sliced TP tensors, no engine-loaded buffers, and no co-loaded parameter groups; all other configurations fall back cleanly to the existing chunked path.
- Non-streamed paths still benefit from the direct `dist.broadcast` EP gather, coalesced FSDP2 dense gather, persistent keep-alive `_no_retry_session`, and adaptive event polling.
- Remaining sync time (~208 ms) is dominated by stock vLLM 0.32.0's fixed control plane (~42 ms for `/server_info`, `/pause?mode=keep` including vLLM's 20 ms sleep, and `/start_weight_update`, plus ~8 ms for `/finish_weight_update` and `/resume`) and vLLM's 2-buffer packed receive + `permute(0, 2, 1).contiguous()` + `copy_` loop (~145 ms).

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
