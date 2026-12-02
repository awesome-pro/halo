# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

1. **Fused softcapped SwiGLU Triton kernel (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`).** Extended `GluCombine` with `GluCombine.softcapped_silu(gate_softcap, up_softcap)` implementing Inkling 2's exact softcapped SwiGLU (`softcap(gate) * sigmoid(gate) * softcap(up)` computed in fp32) over the packed `[N, 2M]` layout (`GluCombine.packed`) in one forward and one analytical backward Triton launch. Wired into `EPInkling2MoELayer` (and inherited by `EPInkling2LoopMoELayer`) with behavioral probe verification and EP warm-up compilation, eliminating intermediate fp32 expert-GLU tensors and `chunk`/`cat` copies on both Inkling-2-Mini and Inkling-2-Small.
2. **Fused masked SFT token-metrics Triton kernel (`halo/kernels/token_metrics.py`, `halo/trainers/sft.py`).** Added a single-pass Triton kernel in `DistributedSFTTrainer._record_loss_metrics` that skips `ignore_index` (`-100`) rows without reading their logits, computes exact first-index `argmax` accuracy and shift-invariant online-softmax Shannon entropy in one HBM read over active rows, handles arbitrary non-contiguous `[B, S-1, V]` slices without copying, preserves zero host syncs, and pre-warms ahead of training with one compiled binary per logits dtype.
3. **Fused Triton attention residual (`halo/kernels/attention_residual.py`, `halo/models/families/inkling2.py`).** Replaced the eager `torch.cat` + `UnweightedRMSNorm` + two fp32 `bmm`s in `BlockAttentionResidual` and `MessageAttentionResidual` with a single-pass Triton forward and analytical backward that reads `block_states` (including sliced `previous_block_states`), `partial_block_states`, and `queries` in place without staging `[N, K, H]` in fp32, loops dynamically over `K_b` so every layer shares one binary, and skips the deterministic query-gradient reduction whenever `queries.requires_grad` is `False` (LoRA SFT).
4. **Fused Triton Inkling 2 norms, L2 clips, output gating and message gates (`halo/kernels/inkling2_norms.py`, `halo/models/families/inkling2.py`).** Patched `Inkling2*RMSNorm` and `Inkling2*UnweightedRMSNorm` onto `F.rms_norm`, fused `L2Clip`, `ScaledL2Clip`, `LogScaledL2Clip` (skipping `scale` gradient reduction when frozen) and `GatedOutputProjection` sigmoid gating into Triton forward+backward kernels, fused `Inkling2LoopMessageGate`'s dual RMSNorm+concat and tanh blend while keeping all projections PEFT/FSDP2-safe, and registered load-time kernel warm-up (`warm_inkling2_kernels`).

## Result

Measured on 1× NVIDIA B300 (288 GiB) inside `halo:blackwell` via `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` (full raw artifact in `competition/artifacts/inkling2-mini-sft-lora-1gpu.json`):

- **Geometric mean throughput across all 11 unique points (12 required row entries):** **`3,280.7` → `5,019.8 tokens/s/GPU` (`1.5301×` / `+53.01%`)**, with **11/11 points outside noise** and **all 7/7 checks passing on every repeat** (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) and `240/240` exact optimizer updates.
- **Peak speedup:** **`1.722×`** at `seq 8k, batch 1` (`3,941.6 → 6,788.7 tok/s/GPU`), **`1.696×`** at `seq 8k, batch 6` (`3,930.4 → 6,664.6`), **`1.689×`** at `seq 4k, batch 12` (`3,905.1 → 6,596.9`).
- **Peak VRAM savings:** Up to **`-44.0 GiB` (`-17.0%`)** lower peak allocated memory (`258.9 → 214.9 GiB` at `4k×12`, `8k×6`, `16k×3`; `189.0 → 159.7 GiB` at `1k×32`, `2k×16`, `32k×1`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Peak GiB (Base → Head) |
|---|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1,343.1 | 1,528.3 | 1.138× | 53.6 → 52.7 |
| `seq 1k, batch 32` | 3,385.2 | 5,253.4 | 1.552× | 189.0 → 159.7 |
| `seq 2k, batch 1` | 2,583.3 | 3,025.8 | 1.171× | 58.0 → 56.1 |
| `seq 2k, batch 16` | 3,831.2 | 6,395.5 | 1.669× | 189.0 → 159.7 |
| `seq 4k, batch 1` | 3,904.4 | 6,090.3 | 1.560× | 66.7 → 63.0 |
| `seq 4k, batch 12` | 3,905.1 | 6,596.9 | 1.689× | 258.9 → 214.9 |
| `seq 8k, batch 1` | 3,941.6 | 6,788.7 | 1.722× | 84.2 → 76.8 |
| `seq 8k, batch 6` | 3,930.4 | 6,664.6 | 1.696× | 258.9 → 214.9 |
| `seq 16k, batch 1` | 3,714.2 | 6,097.8 | 1.642× | 119.1 → 104.4 |
| `seq 16k, batch 3` | 3,704.1 | 6,041.0 | 1.631× | 258.9 → 214.9 |
| `seq 32k, batch 1` | 3,240.7 | 4,902.0 | 1.513× | 189.0 → 159.7 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× B300 GPU on one node (~2 minutes per point; full 12-point `compare.py run` sweep with 3 repeats takes ~4.5 hours).

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Limits

- The fused softcapped SwiGLU kernel runs on CUDA when `HALO_FUSED_GLU` is enabled (CPU and `HALO_FUSED_GLU=0` fall back to `softcapped_silu_mul_eager`).
- The fused token-metrics kernel runs on CUDA for `fp16`/`bf16`/`fp32` SFT runs that materialize logits (skipped when Liger's `skip_logits` path is active).
- The fused attention-residual, L2-clip, output-gate and message-gate kernels run on CUDA for `fp16`/`bf16`/`fp32` (`L2Clip` falls back to eager for `head_dim > 256`); CPU and `fp64` fall back to the exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
