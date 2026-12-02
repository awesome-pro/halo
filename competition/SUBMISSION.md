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

## Result

Pending GPU measurement on target hardware via `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1 GPU on one node; hardware and runtime will be recorded once measured.

## What it builds on

Nothing beyond Halo at `base_commit` (`e4048dd7cbbfbc71dacf58281fa0f9063675af9f`).

## Limits

- The fused softcapped SwiGLU kernel runs on CUDA when `HALO_FUSED_GLU` is enabled (CPU and `HALO_FUSED_GLU=0` fall back to `softcapped_silu_mul_eager`).
- The fused token-metrics kernel runs on CUDA for `fp16`/`bf16`/`fp32` SFT runs that materialize logits (skipped when Liger's `skip_logits` path is active).
- GPU benchmarks have not yet been executed on target hardware.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
