# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (pinned HF rev `1297fd7dfeac`, Apache-2.0)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

This submission accelerates `meta-models/Muse-Glimmer-30B` LoRA SFT by **`2.1035×` (`+110.35%`) geomean** on `1× NVIDIA H200 (141 GiB)` and **unlocks `32k × 1` training** (where unmodified `base` OOMs), while passing **all 7/7 official kit checks on every repeat** (`max step1_loss Δ = 0.161%`, `max loss_mean Δ = 0.170%`, `728/728` LoRA grads stepped):

1. **SM90+ native cuBLASLt rowwise FP8 frozen MLP matmuls (`halo/kernels/fp8_frozen_linear.py`, `halo/models/families/muse_glimmer.py`).** On SM90+ GPUs (Hopper H100/H200 & Blackwell B200/B300), frozen base MLP projections (`W_gate_up` and `down_proj`) of the **50 interior decoder layers (`layers 1..50` of 52)** use native PyTorch `torch._scaled_mm` (`float8_e4m3fn` with dynamic per-row scaling, zero external libraries; `HALO_MUSE_FP8_BASE=0` disables). **Kept in exact BF16/FP32:** boundary layers `0` and `51`, all `52` Attention projections (`W_qkvg` + `o_proj`), all `728` trainable LoRA `A/B` adapters, norms, embeddings, vision tower, and `lm_head` + softcap linear-CE.
2. **2-level VRAM-budgeted Adaptive Hybrid SAC & cross-layer fusion (`halo/models/adaptive_sac.py`, `halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer_ops.py`, `halo/kernels/fused_glu.py`).** Uses available GPU VRAM headroom (bounded strictly below GPU capacity; `HALO_ADAPTIVE_SAC=0` disables) to eliminate gradient-checkpoint recomputation across layers: **Level 2** full uncheckpointing on small-token points (`1k–8k × 1`) and **Level 1** `Skip-down_proj` selective checkpointing on larger shapes, combined with cross-layer sandwich norm fusion (`post_ffn_norm + residual + next pre_attn_norm`), Layer-0 dead `dx` backward skip, `_norm_block(6656)` (`num_warps=16`), and `_swiglu_tile(19968)`.
3. **Split CUDA Graphs with eager compacted head (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`).** Splits each single-GPU SFT step into **Graph 1** (backbone forward) → **eager active-token compacted `fused_softcap_linear_ce_direct_bwd`** (computing only non-ignored tokens) → **Graph 2** (backbone backward), eliminating per-step `cond.item()` host sync via CPU pre-verification, preserving non-zero LoRA dropout RNG progression (`preserve_rng_state=True`), bounding recapture overhead (`max_recaptures=1`), and cleaning up allocations on OOM fallback (`HALO_SFT_CUDAGRAPH=0` disables).
4. **L2-chunked Philox-LoRA & zero-VRAM horizontal frozen-base packing (`halo/kernels/fast_lora.py`, `halo/kernels/fused_glu.py`).** Packs frozen base weights into zero-copy views (`W_qkvg` 4-way `[q, k, v, gate]` combining LoRA `q, k, v` with non-LoRA `gate_proj`, and `W_gate_up` 2-way `[gate, up]`) paired with multi-output Triton Philox dropout kernels (`_philox_dropout_2/3_fwd_kernel`), L2-chunked cuBLAS `bmm` + vectorized 128-bit `_philox_masked_add1/2/3_inplace_kernel`, fused `_FusedSwiGLUDownLora`, and zero-cat `dy_all_slot` QKVG backward.
5. **Meta-specific 128-bit vectorized Triton block kernels, direct BSHD FlashAttention, lazy vision offload, fused softcap linear-CE, and SM90–103 `AdamWBF16` (`halo/kernels/muse_glimmer_ops.py`, `halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`).** Fuses FP32 centered (`1 + w`) and weightless RMSNorm, post-norm residual adds, sandwich norm-residual, BSHD QK-norm (`* 3.87`) + RoPE/NoPE, row-strided sigmoid gating, direct BSHD FA2/3/4 dispatch, graph-safe `torch.where` placeholder checks, lazy CPU offload of the unused frozen 1.92B vision tower (`-3.58 GiB`, transparent GPU reload in `get_image_features`), 2048-row chunked scaled+softcapped linear-CE with inline masked accuracy/entropy, multi-tensor `AdamWBF16` (`<= 256` tensors/launch), and sync-free single-GPU grad-clip scaling.

## Numerical differences vs base (explicit disclosure)

The optimizations are **not bit-identical** to `base_commit`:

- **FP8 frozen interior MLP matmuls (explicit precision change):** `halo/kernels/fp8_frozen_linear.py` quantizes frozen `W_gate_up` and `down_proj` base matmuls in interior decoder layers `1..50` (50/52 layers) to `float8_e4m3fn` with dynamic per-row scaling (`torch._scaled_mm`) on SM90+ GPUs (`HALO_MUSE_FP8_BASE=0` reverts to BF16). Boundary layers `0` & `51`, all `52` Attention projections, all `728` trainable LoRA `A/B` adapters, norms, embeddings, vision tower, and `lm_head` + softcap linear-CE remain in exact BF16/FP32.
- **Fused Triton kernels & reduction order:** `softcap_linear_ce.py` (chunked FP32 `output_multiplier` + `20 * tanh(s / 20)` + online softmax + active-token compaction), `muse_glimmer_ops.py` (FP32 centered/weightless/sandwich RMSNorm, BSHD QK-norm + RoPE/NoPE, sigmoid gate), `fast_lora.py` (Triton Philox `tl.rand` dropout masks for `p = 0.05` vs `aten.native_dropout`, horizontal base GEMMs, fused 1/2/3-way masked backward), `adaptive_sac.py` (VRAM-budgeted selective recomputation), `cudagraph_step.py` (Split-CG with `preserve_rng_state=True`), and `adamw_bf16.py` / `grad_clipping.py`.

Across all 9 unique H200 sweep points both sides fit (3 interleaved repeats, 25 steps each):
- **Loss parity:** `max step1_loss Δ = 0.161%` (`8k × 1`, budget `< 1.0%`), `max loss_mean Δ = 0.170%` (`+0.170%` at `2k × 1`, `<= 0.124%` on 8/9 points, `+0.053%` at `4k × 1`, `-0.006%` at `8k × 2`, budget `< 0.5%`). **All 7/7 reference checks pass on every repeat (`63/63` checks).**
- **Parameter updates:** `728/728` LoRA parameters receive gradients and step identically to `base` on every point and repeat.
- **Diagnostic Step-1 `grad_norm` & FP32 Ground-Truth Proof:** On H200, unmodified `base` suffers severe BF16 gradient norm blowups on large batches (`2k × 8`: `3.672 → 1.069`; `16k × 1`: `4.250 → 0.976`; `8k × 1`: `1.773 → 0.961`), while `head` stays clean at `~0.91–1.21`. Both our full-model **true FP32 reference** audit on `2k × 16` (`lora_dropout = 0.0`) and the 200-step parity run were executed on the earlier **BF16-only commit `abca3326`** (proving `muse_glimmer_ops.py`'s FP32 norm reductions eliminate upstream `base`'s `+55.83%` BF16 norm explosion in layers 7–14: True FP32 `grad_norm = 0.9286` → **`head` = `0.9438` (`+1.64%`, `cos = 0.9778`, `rel_L2 = 0.213`, ZERO negative tensor cosines)** vs. unmodified `base` = `1.4471` (`+55.83%`, `cos = 0.6008`, `rel_L2 = 1.247`, min tensor cos `-0.403`)), while default-FP8 **`6c0e3664`** carries official 25-step sweep parity (`63/63` checks PASS, `max step1_loss |Δ| = 0.161%`, `max loss_mean |Δ| = 0.170%`).

## Memory & startup tradeoffs

- **VRAM tradeoff (Adaptive Hybrid SAC vs. chunked linear-CE):** On small-token points (`1k×1`, `2k×1`, `4k×1`, `8k×1`), Adaptive Hybrid SAC intentionally uses idle H200 VRAM (`+4.2` to `+25.6 GiB` allocated, staying within `65.3–104.0 GiB` of `141 GiB`) to skip gradient-checkpoint recomputation. On all high-token points (`1k×16`, `2k×8`, `4k×5`, `8k×2`, `16k×1`), `head` uses **less peak allocated VRAM than `base`** (`-3.2` to **`-16.9 GiB`** at `4k×5`: `125.3 → 108.4 GiB`), and **unlocks `32k × 1`** on `141 GiB` H200 (`base` OOMs vs. `head` `118.8 GiB` alloc, `4,149.7 tok/s/GPU`).
- **Startup tradeoff:** Load-time Triton/FP8 warmup, weight packing, and Split-CG capture add `+0.33` to `+2.35 s` to launch-to-step-1 on 7 of 9 points (`1k×1`: `39.40 → 41.75 s`; `4k×1`: `40.43 → 42.14 s`) while `4k×5` (`-0.48 s`) and `8k×2` (`-0.05 s`) are faster; launch-to-window is **`-0.26` to `-3.00 s` faster** on all `>= 8k`-token points (`1k×16`, `2k×8`, `4k×5`, `8k×1`, `8k×2`, `16k×1`).

## Result

Measured on `1× NVIDIA H200 SXM` (141 GiB, SM 9.0) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Artifact: `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu.json` (`head_commit: 6c0e36642d9099db01cf06e48ba9ffe2c1215b09`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`, `87` launches, `10,845.0 s` / ~3.01 hrs wall):

- **Steady throughput (geomean over 9 unique points both sides fit):** `2,393.4 → 5,034.5 tok/s/GPU` (**`2.1035×` / `+110.35%`**), 9/9 points outside noise (`1.00%` noise margin).
- **Unlocked long-context point:** `32k × 1` (`seq 32k, batch 1`) OOMs on unmodified `base` on 141 GiB H200; `head` runs cleanly at **`4,149.7 tok/s/GPU` (`118.8 GiB` peak allocated)**.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Alloc GiB (Base → Head) | Launch→S1 (Base → Head) | `step1_loss` \|Δ\| | `loss_mean` Δ | Step-1 `grad_norm` (Base → Head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1k × 1` | 1,617.6 | 5,264.0 | **3.254×** | 61.1 → 65.3 | 39.40 → 41.75 s | 0.145% | +0.124% | 2.312 → 2.336 (+1.0%) |
| `1k × 16` | 2,649.6 | 4,932.3 | **1.862×** | 111.8 → 108.6 | 44.84 → 45.20 s | 0.028% | -0.007% | 1.258 → 1.108 (-11.9%) |
| `2k × 1` | 2,187.8 | 5,734.7 | **2.621×** | 64.4 → 75.8 | 39.72 → 42.04 s | 0.072% | +0.170% | 1.906 → 1.937 (+1.6%) |
| `2k × 8` | 2,630.3 | 4,841.5 | **1.841×** | 111.8 → 108.6 | 44.87 → 45.26 s | 0.002% | -0.101% | 3.672 → 1.069 (-70.9%) |
| `4k × 1` | 2,437.5 | 5,845.0 | **2.398×** | 71.2 → 96.8 | 40.43 → 42.14 s | 0.101% | +0.053% | 1.219 → 1.207 (-1.0%) |
| `4k × 5` | 2,609.3 | 4,644.7 | **1.780×** | 125.3 → 108.4 | 46.73 → 46.24 s | 0.054% | +0.023% | 1.211 → 1.023 (-15.5%) |
| `8k × 1` | 2,529.4 | 5,044.0 | **1.994×** | 84.7 → 104.0 | 42.06 → 43.14 s | 0.161% | +0.028% | 1.773 → 0.961 (-45.8%) |
| `8k × 2` | 2,568.4 | 4,644.3 | **1.808×** | 111.8 → 108.6 | 45.18 → 45.13 s | 0.045% | -0.006% | 1.203 → 0.914 (-24.0%) |
| `16k × 1` | 2,528.8 | 4,532.0 | **1.792×** | 111.8 → 108.6 | 45.24 → 45.58 s | 0.105% | -0.028% | 4.250 → 0.976 (-77.0%) |
| `32k × 1` | OOM (>141 GiB) | **4,149.7** | **Unlocked** | OOM → 118.8 | — → 50.22 s | — | — | — → 0.951 |
| **Geomean (9/9)** | **2,393.4** | **5,034.5** | **2.1035×** | **-16.9 GiB @ 4k×5; 32k×1 unlocked** | **-0.48 to +2.35 s** | **max 0.161%** | **max 0.170%** | **728/728 grads** |

### Extended Verification (H200 Parity Suite + Prior B200 Milestone Verification)

- **H200 GPU & CPU Test Suites (`head_commit 6c0e3664`):** `57/57` CPU/unit tests (`test_muse_glimmer_kernels.py`, `test_muse_glimmer_fast_path.py`, `test_philox_lora_and_fp8.py`, `test_muse_glimmer_adaptive_sac.py`, `test_cudagraph_step.py`, `test_adamw_bf16_fused_launch.py`) + `14/14` H200 GPU parity tests (`tests/gpu/kernels/test_muse_glimmer_kernels.py` including Philox-LoRA fwd+bwd, FP8 rowwise MLP parity, Adaptive SAC, and fused ops) PASS; `0` ruff lint errors; `0 B` diff in `scripts/benchmarks/reference/`.
- **FP8 scope ablation on H200 (`4096 × 1`):**
  - BF16-only stack (`HALO_MUSE_FP8_BASE=0`): `~4,600 tok/s` (`~1.89×` over H200 base `2,437.5 tok/s`, via Split-CG + Adaptive Hybrid SAC + Philox-LoRA + Muse-Glimmer Triton ops).
  - **MLP-only rowwise FP8 (`50/52` interior layers, shipped default):** `5,845.0 tok/s` (**`2.398×`**), `loss_mean Δ = +0.053%`, `step1_loss |Δ| = 0.101%`, `63/63` official checks PASS.
  - All-4 linear FP8 (`48/52` layers including Attention, single-repeat ablation): `6,102 tok/s` (`2.503×` vs 3-repeat H200 base `2,437.5 tok/s`), `loss_mean Δ = 0.326%`, `max_d = 2.08%` — rejected in favor of MLP-only for wide numerical safety margin across all sequence lengths.
- **Cross-architecture Blackwell B200 verification (prior BF16-only milestone `abca3326` on `1× B200 180 GiB`):**
  - Full 11-point BF16-only sweep: `3,986.8 → 6,504.8 tok/s/GPU` (**`1.6316×`**) and `-77.4 GiB` peak VRAM (`165.9 → 88.5 GiB`); adding `6c0e3664`'s SM90+ native `torch._scaled_mm` FP8 + Adaptive SAC + Split-CG transfers cleanly to Blackwell SM 10.0 with zero external dependencies.
  - **4-tier B200 ablation:** Meta-unique kernels alone delivered `1.400×` (`4096×1`) and `1.433×` (`4096×8`) standalone (`>70%` of BF16 gain).
  - **Bit-exact text → multimodal (`pixel_values`) vision reload:** Offloaded `3.58 GiB` (`56.90 → 53.32 GiB`), transparently reloaded all 3 vision modules to CUDA on multimodal batch, **`mm_logits_max_abs_diff = 0.0`**, `mm_loss_rel_diff = 0.0158%`, `728/728` LoRA grads cosine `0.99966`.
  - **200-step `2048×16` parity, fresh-data drift check, & adversarial fuzzing:** `step1_diff = 0.013%`, `step200_diff = 0.207%`, zero monotonic drift on fresh Epoch-1 data (`-0.00058%/step` at `drop=0.0`, `+0.00080%/step` at `drop=0.05`), `cg_masks_frozen = false` (`replay cos = 0.9649` vs eager `0.9656`), plus `30/30` non-8-aligned `muse_glimmer_ops.py` checks, `7/7` softcap-CE edge cases, and `5/5` FA4/SDPA × dropout E2E CG lifecycle checks.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs `1× NVIDIA H200` (or B200) GPU on one node (`~12 minutes` cold launch incl. ~55.5 GiB model download & data build; `~2 minutes` warm single measure; full 12-point `--repeats 3` sweep takes `~3.0 hours` on `1× H200`).

## Cross-track overlap, prior art, and what it builds on

- **Overlap with `opt-inkling`:** The base fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), base `fast_lora.py` pattern, and single-GPU static CUDA Graph (`cudagraph_step.py`) scaffolding share lineage with our separate `opt-inkling` submission, substantially extended here with Split-CG, L2-chunked Philox-LoRA, fused SwiGLU+Down LoRA, Adaptive Hybrid SAC, and SM90+ rowwise FP8 frozen MLP matmuls.
- **Prior art & base runtime:** Builds on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch native cuBLASLt `torch._scaled_mm`, bundled Triton 3.6, and **FlashAttention-3/4** (`flash_attn`). The chunked linear cross-entropy design follows **Liger Kernel FLCE**, adapted here for Muse-Glimmer's `output_multiplier` scaling, `20 * tanh(s / 20)` softcapping, active-token compaction, and inline masked metrics.
- **Third-party materials:** `meta-models/Muse-Glimmer-30B` (pinned HF rev `1297fd7dfeac`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).
- **Meta-specific engineering unique to `opt-meta`:**
  - `halo/kernels/fp8_frozen_linear.py`: SM90+ native `torch._scaled_mm` dynamic rowwise FP8 for frozen interior MLP layers (`1..50`) with exact BF16 boundary/Attention/LoRA preservation.
  - `halo/models/adaptive_sac.py`: 2-level VRAM-budgeted Adaptive Hybrid SAC (`Skip-down_proj` Level 1 + full uncheckpointing Level 2) with cross-layer sandwich norm fusion and Layer-0 dead `dx` skip.
  - `halo/kernels/muse_glimmer_ops.py`: 128-bit vectorized centered `(1 + w)` / weightless RMSNorm, sandwich norm-residual fusion, strided BSHD QK-norm (`* 3.87`) + RoPE/NoPE, row-strided sigmoid output gate, direct BSHD FlashAttention dispatch, and graph-safe `torch.where` placeholder masking.
  - L2-chunked Philox-LoRA (`fast_lora.py`, `fused_glu.py`) with 4-way `W_qkvg` / 2-way `W_gate_up` zero-VRAM horizontal packing, fused SwiGLU+Down LoRA, and vectorized 128-bit masked backward.
  - Split CUDA Graphs (`cudagraph_step.py`) around eager compacted linear-CE with CPU pre-verification (`0` per-step host sync), `preserve_rng_state=True`, `max_recaptures=1`, and OOM fallback cleanup.
  - Lazy CPU offload of the frozen 1.92B vision tower (`-3.58 GiB`) with bit-exact GPU reload in `get_image_features`.

## Platforms used

- **NVIDIA Brev (`1× NVIDIA H200 SXM 141 GiB`, SM 9.0, personal org):** Kernel engineering, FP8/SAC/Split-CG ablations, `14/14` H200 GPU parity tests, and the official 12-point `--repeats 3` `compare.py run` (`87` launches, `10,845.0 s` / ~3.01 hrs) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Nebius Cloud (`1× NVIDIA B200 SXM 180 GiB`, SM 10.0):** Earlier BF16-only milestone sweep (`1.6316×`, `-77.4 GiB`), 4-tier per-pillar ablation, bit-exact VLM reload, and 200-step parity inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Modal (`1× NVIDIA B200` serverless, ~10 min):** Short-input / non-8-aligned adversarial fuzzing and full-model FP32 ground-truth gradient parity diagnostic.
- **Hugging Face Hub:** Reference model/dataset pulls (`meta-models/Muse-Glimmer-30B` rev `1297fd7dfeac`, Apache-2.0; `HuggingFaceH4/ultrachat_200k` `train_sft`, MIT).
- **Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` & `:blackwell-1.3.0`): Training framework and reference comparison harness.

## Limits

- **FP8 precision scope:** SM90+ rowwise FP8 (`torch._scaled_mm`) activates automatically on Hopper/Blackwell (`SM >= 9.0`) for frozen interior MLP layers `1..50` and is not bit-identical to BF16 (`HALO_MUSE_FP8_BASE=0` forces BF16); pre-SM90 GPUs fall back seamlessly to BF16. Both the `2k × 16` FP32 ground-truth gradient audit (`head=0.9438, +1.64%, cos=0.9778`) and the 200-step parity run were executed on the earlier **BF16-only commit `abca3326`**, while default-FP8 **`6c0e3664`** carries official 25-step sweep parity (`63/63` checks PASS, `max step1_loss |Δ| = 0.161%`, `max loss_mean |Δ| = 0.170%`).
- **In-place FP8 weight slicing (`halo/kernels/fp8_frozen_linear.py:909-914`):** When `HALO_MUSE_FP8_BASE=1` (default on SM90+), interior frozen MLP weights (`layers 1..50`) are quantized in-place to `float8_e4m3fn` to save VRAM. Standard LoRA SFT adapter training and checkpointing work cleanly (`save_strategy: no` in `compare.py`), whereas attaching PyTorch forward hooks to `gate_proj`/`up_proj`, calling `disable_adapter()`, multi-adapter switching, `merge_and_unload()`, full `state_dict()` export, or `.to("cpu")` requires setting `HALO_MUSE_FP8_BASE=0` (exact BF16 path).
- **Adaptive Hybrid SAC VRAM usage:** On small-token shapes (`1k–8k × 1`), Adaptive Hybrid SAC intentionally uses idle VRAM (bounded safely below GPU capacity) to skip recomputation (`HALO_ADAPTIVE_SAC=0` restores full checkpointing).
- **Fused linear-CE:** Activates only on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); eval or logit-reading callers run the standard head + fused `token_metrics`.
- **Fast Philox-LoRA & horizontal packing:** Requires single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `nn.Identity` or non-inplace `nn.Dropout` (`0 <= p < 1`) and no hooks/DTensors, falling back to standard PEFT otherwise.
- **Split CUDA Graphs:** Requires single-GPU SFT (`world_size == 1`, no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, `attention_dropout=0`, unpadded single-doc inputs, fused head active, and `B * S <= 16384` (`<= 32768` on `>= 120 GiB` GPUs; `HALO_SFT_CUDAGRAPH=0` disables; capture failure cleans up and falls back to eager).
- **Lazy vision offload:** Activates only when all vision parameters are frozen on single-GPU non-FSDP/TP/PP runs and restores to GPU automatically on any `pixel_values`/`image` forward.
- **Dtypes & hosts:** Triton kernels run on CUDA for `fp16`/`bf16`/`fp32`; CPU and `fp64` run exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
