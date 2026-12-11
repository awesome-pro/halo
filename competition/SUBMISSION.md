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

On 2× NVIDIA B200, 78.3% of each `16k×1` step (`469 / 599 ms`) is the SM100 compute and NVLink floor (`165 ms` CUTLASS `grouped_mm`, `118 ms` FA4, `76 ms` DeepEP, `71 ms` cuBLAS, `28 ms` AdamW, `11 ms` FSDP). Commit `9af7565e113e` (`+4,370/-372` across 30 files in `halo/` vs `db5cca3f2f52`) cuts the remaining ~22% (`130 ms`) in pure BF16 (no quantization, exact BF16 register rounding):

1. Packed `[gate | up]` grouped GEMM and fused bias-SwiGLU (`halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/kernels/fused_glu.py`, `halo/models/moe/expert_layout.py`): merges 24 layers' `gate_proj_gmm`/`up_proj_gmm` and biases into contiguous `gate_up_proj_packed [E,H,2M]` and `gate_up_proj_packed_bias [E,2M]` (435 → 387 tensors, same scalar count) for one 2× wider N-tile `grouped_mm`. `_FusedPackedBiasGLU` uses 32-way split-K backward for `<=16k` rows (`15.2×` over serial expert loops) and row-parallel + Tensor-Core `onehot @ dgu` for `>16k` rows (`load_max > 5×`).
2. Fused `down_proj_bias` and zero-copy DeepEP padding (`halo/kernels/moe_permute.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/distributed/expert_parallel/deepep/backends.py`, `dispatcher.py`): folds `down_proj_bias` and `2880→3072` zero-padding into `MoEGatherPermute` / `MoEWeightedUnpermute` (`_BLOCK_H=512`), saving 48 kernel launches/step.
3. Direct BSHD RoPE/FA4, fused routing, and chunked linear-CE (`halo/models/families/gpt_oss.py`, `halo/kernels/gpt_oss_ops.py`, `halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/trainers/sft.py`): removes BHSD↔BSHD transposes via 8-head/CTA native-BF16 BSHD RoPE and direct BSHD FA4 skipping neutralized sinks (`reset_sinks: true`); keeps native `F.rms_norm`; fuses top-k softmax + single-pass aux-loss; and replaces full-vocab logits with active-token compacted chunked linear-CE + fused accuracy/entropy metrics (`-12.1` to `-12.2 GiB` peak VRAM at max batch).
4. Coalesced grad reductions (`halo/distributed/expert_parallel/moe_layer/grad_sync.py`, `halo/trainers/parallelism/grad_clipping.py`, `grad_sync.py`): buckets the 48 per-layer router `all_reduce` calls post-backward and coalesces FSDP + EP norm-squared reductions.
5. Streamed EP=2 weight-sync path (`halo/trainers/grpo/rollout/vllm_stream_push.py`, `weight_push.py`, `halo/weight_sync/`): single-RPC broadcast over 2-slot rotating GPU ring slabs, direct `uint8 dist.broadcast` EP gathers with zero-JIT `interleave_packed_gate_up(..., out=)`, coalesced FSDP2 dense gathers, keep-alive HTTP, and background vLLM session open.

## Result

Measured on 2× NVIDIA B200 (180 GiB, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) via `compare.py run gpt-oss-20b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` (`head 9af7565e113e`, `6,085.5 s` / ~1h 41m, `kit_modified: false`, `points_complete: true`, `competition/artifacts/gpt-oss-20b-sft-ep2.json`). All 9 fitting points are outside noise (**`1.1137×`**, `+11.37%` pure-BF16 geomean) and pass `63/63` checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`); max `loss_mean` |Δ| is `<=0.047%` at `seq >= 2k`, and raw max-batch VRAM is `139.02 → 126.95 GiB` (`-12.07 GiB`) at `8k×2` and `138.91 → 126.74 GiB` at `16k×1`.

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

On exact `9af7565e`, `70/70` Linux container unit tests pass, along with `5/5` bit-identical packed weight-sync CPU contract tests (`ap-hO9dnfjtIji7eaxKQAGKY3`): `interleave_packed_gate_up` (including `out=`), `to_hub_expert_tensors`, `EPGatherMixin._prepare_interleaved_local` (`ep_size=1,2`, rank `0,1`, with `out_targets`), `build_vllm_manifest` (`ep_size=1,2`), and the non-retaining fallback (`out_targets=None`).

Historical reference only (not declared in `submission.yaml` `artifacts:`): on ancestor commit `ea2c078b105c`, the 3× B200 `gpt-oss-20b-weight-sync-ep2` pilot against unmodified `vllm-0.32.0` (`competition/artifacts/gpt-oss-20b-weight-sync-ep2.json`) measured `1.65 → 4.80 syncs/s` (`2.9008×`, `+190.08%`, median `0.6044 → 0.2084 s`, `10/10` exact-push `0.0` max diff across 411 tensors). Head `9af7565e` later added `gate_up_proj_packed` with `interleave_packed_gate_up` re-interleaving in `gather.py` and `vllm_stream_push.py`; this path is covered by the `5/5` CPU contract tests above and was **not re-run live on 3× B200 after `ea2c078b105c`**.

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 2× NVIDIA B200 (180 GiB):

```bash
# Single-point check (~10 min cold incl. ~40 GB model download & data build; ~2 min warm on 2x B200)
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1

# Full 12-point --repeats 3 run (~1h 41m / 6,085.5 s on 2x B200)
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep2 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

## What it builds on & third-party materials

Builds on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`). The chunked linear cross-entropy follows Liger Kernel FLCE prior art, adapted with active-token compaction and inline masked accuracy/entropy; `halo/kernels/softcap_linear_ce.py` and `halo/kernels/token_metrics.py` are shared with sibling `opt-inkling` and `opt-meta` branches.

- Primary SFT: `openai/gpt-oss-20b` (`rev 6cee5e81ee83917806bbde320786a8fb61efebee`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).
- Historical weight-sync pilot (`ea2c078b105c`): `unsloth/gpt-oss-20b-BF16` (`rev cc89b3e7fd42`, Apache-2.0) and `openai/gsm8k` (`main@train`, MIT).

## Platforms used

| Platform | Hardware & Container | Duration / Usage | Role |
|---|---|---|---|
| **Modal (Personal `2× B200`)** | 2× NVIDIA B200 (180 GiB), `halo:blackwell-1.3.0` | ~2.7 hrs total (incl. `6,085.5 s` full 12-point `--repeats 3` SFT run) | Primary SFT sweep (`9af7565e113e`), CUDA profiling, parity bisects, and `70/70` container tests. |
| **Modal (Linux x86_64 CPU)** | Containerized CPU runner, `halo:blackwell-1.3.0` | ~1 min (`ap-hO9dnfjtIji7eaxKQAGKY3`) | `5/5` packed weight-sync CPU contract tests on `9af7565e`. |
| **Nebius Cloud (`3× B200 NVLink`)** | 3× NVIDIA B200 (180 GiB NV18), `halo:vllm-0.32.0` + `halo:blackwell-1.3.0` | ~25 min (6-launch sweep, `10/10` exact-push, `7/7` GPU tests) | Historical ancestor `ea2c078b105c` weight-sync pilot (`2.9008×`; archived, not re-run live after `ea2c078b105c`). |
| **Local Workstation (macOS)** | Local CPU only (0 cloud GPU hours) | Dev & audit | Kernel edits, static Space build, and compliance checks. |
| **Hugging Face Hub / Spaces** | Hub pulls & static Space | Reference pulls & hosting | Model/dataset downloads and public writeup hosting. |

## Limits

- On B200, pure-BF16 SFT gain is bounded by the ~78.3% SM100 Tensor Core, FA4, and DeepEP NVLink floor. Because `torch._scaled_grouped_mm` is unsupported on SM100 in NGC 26.03 and DeepGEMM FP8 ran `0.77×–1.09×` on `gpt-oss-20b` shapes (host syncs and 128-row padding), we stayed in pure BF16.
- `32k×1` (`gradient_checkpointing: false`) still OOMs on both base and head on 2× B200 180 GiB despite `-12.2 GiB` peak VRAM at `16k×1`. At `4k×1`, packed `gate_up` workspace adds `+1.0 GiB` (`81.9 → 82.9 GiB`).
- The weight-sync pilot (`ea2c078b105c`, `2.9008×`) was not re-run live on 3× B200 after `9af7565e` packed `gate_up_proj_packed`. Single-RPC streaming activates only for full-BF16 `VLLMWeightSyncClient` pushes on `INTERLEAVED_GLU` EP layers (`expert_tp_size=1`, no PEFT, FP8, or converter transforms), raising peak VRAM by `+3.78 GiB` on vLLM GPU 0 while lowering trainer ranks by `2.24–2.80 GiB`.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
