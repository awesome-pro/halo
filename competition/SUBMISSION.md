# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b` (pinned HF rev `6cee5e81ee83917806bbde320786a8fb61efebee`, Apache-2.0)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gpt-oss-20b-sft-ep2`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

Profiling `gpt-oss-20b-sft-ep2` on 2× NVIDIA B200 shows ~78.3% of each `16k×1` step (`469 / 599 ms`) sits in the SM100 hardware compute/NVLink floor (CUTLASS `grouped_mm`, FA4, DeepEP, cuBLAS, AdamW, FSDP), leaving ~22% software overhead across fragmented MoE bias/GLU/permute kernels, DeepEP wire-padding copies, BHSD↔BSHD attention transposes, full-vocab logits materialization, and 48 per-layer router gradient all-reduces. We eliminate these bottlenecks in **100% pure BF16** (zero quantization, exact register-level BF16 rounding parity) while preserving our **2.9008×** EP=2 online-GRPO weight-sync stack in the same branch (`+4,370/-372 LOC` across 30 files in `halo/`):

1. **Packed `[gate | up]` grouped GEMM + split-K / hybrid fused bias-SwiGLU (`halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/kernels/fused_glu.py`, `halo/models/moe/expert_layout.py`):** Merges separate `gate_proj_gmm`/`up_proj_gmm` and biases into block-contiguous `gate_up_proj_packed [E,H,2M]` / `gate_up_proj_packed_bias [E,2M]` (cutting 435 → 387 parameter tensors with identical total scalar parameter count), replacing two grouped GEMMs with one 2× wider N-tile `grouped_mm`. Pairs it with a BF16-rounding-exact `_FusedPackedBiasGLU` Triton kernel using 32-way split-K parallel backward (`<=16k` rows; `15.2×` faster than serial-expert loops) and row-parallel + Tensor-Core `onehot @ dgu` (`>16k` rows, skew-immune under `load_max > 5×`).
2. **Fused `down_proj_bias` + zero-copy DeepEP wire padding (`halo/kernels/moe_permute.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/distributed/expert_parallel/deepep/backends.py`, `dispatcher.py`):** Fuses `down_proj_bias` (preserving exact BF16 register rounding) and DeepEP `2880→3072` wire zero-padding directly into `MoEGatherPermute` and `MoEWeightedUnpermute` (`_BLOCK_H=512`), eliminating 48 extra pad/copy/bias kernel launches per step.
3. **Direct BSHD RoPE/FA4, neutralized-sink skip, fused router/aux-loss, and active-token chunked linear-CE (`halo/models/families/gpt_oss.py`, `halo/kernels/gpt_oss_ops.py`, `halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/trainers/sft.py`):** Replaces BHSD↔BSHD attention transposes with an 8-head/CTA native-BF16 BSHD RoPE kernel + direct BSHD FlashAttention-4 skipping neutralized sinks (`reset_sinks: true`); keeps Halo's faster native `F.rms_norm`; fuses top-k softmax routing + single-pass aux-loss; and replaces full-vocab logits materialization with active-token compacted chunked linear-CE + fused accuracy/entropy metrics (cutting **12.1–12.2 GiB** peak VRAM at every max-batch point).
4. **Coalesced router/norm gradient sync (`halo/distributed/expert_parallel/moe_layer/grad_sync.py`, `halo/trainers/parallelism/grad_clipping.py`, `grad_sync.py`):** Replaces 48 tiny in-backward per-layer router `all_reduce` calls with one post-backward bucketed collective and coalesces FSDP + EP norm-squared scalar reductions.
5. **Preserved 2.9008× EP=2 online-GRPO weight sync (`halo/trainers/grpo/rollout/vllm_stream_push.py`, `weight_push.py`, `halo/weight_sync/`):** Single-RPC streamed packed broadcast into 2-slot rotating GPU ring slabs, direct `uint8 dist.broadcast` EP gathers with zero-JIT `interleave_packed_gate_up(..., out=)`, coalesced FSDP2 dense gathers, keep-alive HTTP, and early vLLM session overlap. The live 3× B200 `1.65 → 4.80 syncs/s` (`2.9008×`) sweep and `10/10` exact-push against unmodified `vllm-0.32.0` (`competition/artifacts/gpt-oss-20b-weight-sync-ep2.json`) were captured on ancestor commit **`ea2c078b105c`**; head `9af7565e` subsequently introduced `gate_up_proj_packed` with `interleave_packed_gate_up` re-interleaving in `gather.py`/`vllm_stream_push.py` (unit-tested on `9af7565e`, not re-run live on 3× B200 after `ea2c078b105c`).

## Result

Measured on 2× NVIDIA B200 (180 GiB, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) via unmodified `compare.py run gpt-oss-20b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` (`head 9af7565e113e`, `kit_modified: false`, `points_complete: true`, `competition/artifacts/gpt-oss-20b-sft-ep2.json`):

- **Official geomean throughput (9/9 fitting points, 9/9 outside noise):** **`18,848.9 → 20,991.9 tok/s/GPU`** (**`1.1137×` / `+11.37%`**, up to **`1.1803×`** at `1k×1` and **`32,609.3 tok/s/GPU`** at `1k×16`).
- **Peak VRAM savings:** **`-12.1` to `-12.2 GiB`** across every max-batch point (`138.8 → 126.7 GiB` at `1k×16`, `2k×8`, `4k×4`; `139.0 → 127.0 GiB` at `8k×2` [`139.02 → 126.95 GiB = -12.07 GiB`]; **`138.9 → 126.7 GiB`** at `16k×1` [`138.91 → 126.74 GiB`]; `-3.0 GiB` at `8k×1`; `+1.0 GiB` at `4k×1`).
- **Pure-BF16 numerical fidelity:** **63/63 checks PASS** across all 9 fitting points (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`); max `step1_loss` |Δ| **`0.038%`**, max `loss_mean` |Δ| **`0.162%`** (`<=0.047%` at `seq >= 2k`); `70/70` Linux container unit tests PASS on `9af7565e`.
- **Preserved secondary receipt (`gpt-oss-20b-weight-sync-ep2`, 3× B200, ancestor commit `ea2c078b105c`):** **`1.65 → 4.80 syncs/s`** (**`2.9008×` / `+190.08%`**, `604.4 → 208.4 ms/sync`, `10/10` exact-push `0.0` max diff across 411 tensors) — captured on ancestor **`ea2c078b105c`** before `9af7565e` introduced `gate_up_proj_packed` with `interleave_packed_gate_up` re-interleaving in `gather.py`/`vllm_stream_push.py` (not re-run live on 3× B200 after `ea2c078b105c`).

| Point | Base (`tok/s/GPU`) | Head (`tok/s/GPU`) | Speedup | Peak VRAM (Base → Head GiB) | Step-1 \|Δ\| / Mean \|Δ\| | Checks (7/7) |
|---|---:|---:|---:|---:|---:|---|
| `1024×1` | 4,712.4 | 5,562.0 | **1.1803×** | 81.9 → 81.8 (-0.1) | 0.025% / 0.162% | PASS |
| `1024×16` | 29,205.9 | 32,609.3 | **1.1165×** | 138.8 → 126.7 (**-12.1**) | 0.020% / 0.112% | PASS |
| `2048×1` | 9,485.4 | 11,037.4 | **1.1636×** | 81.9 → 81.8 (-0.1) | 0.015% / 0.014% | PASS |
| `2048×8` | 28,870.3 | 31,967.4 | **1.1073×** | 138.8 → 126.7 (**-12.1**) | 0.024% / 0.013% | PASS |
| `4096×1` | 17,765.2 | 19,497.9 | **1.0975×** | 81.9 → 82.9 (+1.0) | 0.033% / 0.031% | PASS |
| `4096×4` | 28,314.2 | 31,120.3 | **1.0991×** | 138.8 → 126.7 (**-12.1**) | 0.038% / 0.002% | PASS |
| `8192×1` | 23,686.9 | 25,769.4 | **1.0879×** | 100.6 → 97.6 (-3.0) | 0.010% / 0.047% | PASS |
| `8192×2` | 27,058.6 | 29,380.3 | **1.0858×** | 139.0 → 127.0 (**-12.1**) | 0.005% / 0.019% | PASS |
| `16384×1` | 24,715.0 | 26,923.6 | **1.0894×** | 138.9 → 126.7 (**-12.2**) | 0.033% / 0.017% | PASS |
| `32768×1` | OOM | OOM | — | — | — | OOM both |
| **Geomean (9/9)** | **18,848.9** | **20,991.9** | **1.1137×** | **-12.2 GiB max-batch** | **max 0.038% / 0.162%** | **63/63 PASS** |

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 2× NVIDIA B200 (180 GiB):

```bash
# Single-point reproduction (~10 min cold incl. ~40 GB model download & data build; ~2 min warm on 2x B200)
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1

# Full official 12-point --repeats 3 verification (~1h 41m / 6,085.5 s on 2x B200)
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep2 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

## What it builds on & third-party materials

- **Base runtime & prior art:** Builds on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`). The chunked linear cross-entropy design follows **Liger Kernel FLCE** prior art (adapted with active-token compaction and inline masked accuracy/entropy).
- **Cross-track shared utilities:** Shares `halo/kernels/softcap_linear_ce.py` and `halo/kernels/token_metrics.py` with our sibling `opt-inkling` and `opt-meta` optimization branches.
- **Pinned third-party models & datasets:**
  - Primary SFT: `openai/gpt-oss-20b` (`rev 6cee5e81ee83917806bbde320786a8fb61efebee`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).
  - Secondary weight sync (`ea2c078b105c`): `unsloth/gpt-oss-20b-BF16` (`rev cc89b3e7fd42`, Apache-2.0) and `openai/gsm8k` (`main@train`, MIT).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **Modal (Personal `2× B200`)** | 2× NVIDIA B200 (180 GiB) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` | ~2.7 hrs total (profiling, BF16 parity bisects, `70/70` container tests, and `6,085.5 s` / ~1h 41m full 12-point `--repeats 3` official `gpt-oss-20b-sft-ep2` sweep) | Primary official SFT step-time benchmark (`9af7565e113e`), CUDA roofline profiling, and parity verification. |
| **Nebius Cloud (`3× B200 NVLink`)** | 3× NVIDIA B200 (180 GiB NV18) in `halo:vllm-0.32.0` + `halo:blackwell-1.3.0` | ~25 min (6-launch alternating sweep, `10/10` exact-push, `7/7` GPU tests) | Secondary official EP=2 online-GRPO weight-sync benchmark (`2.9008×`) captured on ancestor commit **`ea2c078b105c`** (not re-run live after `9af7565e` added `gate_up_proj_packed` re-interleaving). |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Dev & audit | Kernel/systems engineering (`+4,370/-372` LOC in `halo/`), static Space generation, and compliance auditing. |
| **Hugging Face Hub / Spaces** | Hub model/dataset pulls & static Space | Reference pulls & hosting | Model/dataset downloads (`openai/gpt-oss-20b` rev `6cee5e81ee83917806bbde320786a8fb61efebee`, `HuggingFaceH4/ultrachat_200k` `train_sft`, `unsloth/gpt-oss-20b-BF16` rev `cc89b3e7fd42`, `openai/gsm8k` `main@train`) and writeup hosting. |

## Limits

- Pure-BF16 SFT step-time speedup on B200 is bounded by the ~78.3% SM100 Tensor Core / FA4 / DeepEP NVLink floor; `torch._scaled_grouped_mm` is unsupported on SM100 in NGC 26.03 and DeepGEMM FP8 benchmarked at `0.77×–1.09×` on `gpt-oss-20b` shapes due to host sync and 128-row padding, so we intentionally kept 100% pure BF16.
- `32k×1` (with `gradient_checkpointing: false`) still OOMs on both base and head on 2× B200 180 GiB despite `-12.2 GiB` peak VRAM savings at `16k×1`; `4k×1` uses `+1.0 GiB` (`81.9 → 82.9 GiB`) for packed `gate_up` workspace.
- On the preserved weight-sync path, the live 3× B200 `2.9008×` sweep and `10/10` exact-push were captured on ancestor **`ea2c078b105c`** (not re-run live on 3× B200 after `9af7565e` added `gate_up_proj_packed` + `interleave_packed_gate_up` re-interleaving in `gather.py`/`vllm_stream_push.py`, verified via container unit tests on `9af7565e`). Single-RPC streaming activates for full-BF16 `VLLMWeightSyncClient` pushes on `INTERLEAVED_GLU` EP layers (`expert_tp_size=1`, no PEFT/FP8/converter transforms) and adds `+3.78 GiB` on vLLM GPU 0 while saving `2.24–2.80 GiB` on trainer ranks.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
