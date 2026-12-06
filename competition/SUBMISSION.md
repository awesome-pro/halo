# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

This submission reduces compute, memory-bandwidth, and Python launch overhead in `meta-models/Muse-Glimmer-30B` LoRA SFT while preserving the architecture, non-reentrant gradient checkpointing (`use_reentrant: false`), LoRA dropout (`p = 0.05`), and optimizer update semantics:

1. **Meta-specific 128-bit vectorized Triton block kernels & direct BSHD FlashAttention (`halo/kernels/muse_glimmer_ops.py`, `halo/models/families/muse_glimmer.py`).** Fuses FP32 centered (`1 + w`) and weightless RMSNorm, post-norm residual add, sandwich `post_attention_layernorm + residual + pre_feedforward_layernorm`, BSHD QK-norm (`* 3.87`) + RoPE/NoPE (removing 4D BHSD transposes), and row-strided sigmoid output gating (`attn * sigmoid(gate)`). Dispatches FlashAttention-2/3/4 directly on BSHD tensors for unpadded single-document rows and replaces host-syncing `.any()` multimodal placeholder checks with graph-safe `torch.where`.
2. **Dropout-aware `addmm_` LoRA + horizontal frozen-base packing (`halo/kernels/fast_lora.py`, `halo/models/families/muse_glimmer.py`).** Pre-packs frozen base projections into zero-copy views (`W_qkvg` 4-way `[q, k, v, gate]` combining LoRA `q, k, v` with non-LoRA `gate_proj`, and `W_gate_up` 2-way MLP `[gate, up]`) to run one wide cuBLAS GEMM per block forward and backward. Preserves exact per-projection `aten.native_dropout` (`p = 0.05`) using `addmm_` epilogues, packed `GluCombine.silu().packed()` SwiGLU, and fused 1/2/3-way Triton in-place masked backward accumulation (row-chunked on large `down_proj` activations to bound VRAM).
3. **Lazy CPU offload of the unused frozen 1.92B vision tower (`halo/models/families/muse_glimmer.py`, `halo/model_loading/model_preparation.py`).** Moves frozen `vision_tower`/`vision_adapter`/`vision_projection` weights to CPU on single-GPU text SFT (`-3.58 GiB` VRAM), transparently restoring them to GPU inside `get_image_features` whenever a multimodal batch arrives.
4. **Fused chunked scaled+softcapped linear-CE head + inline masked token metrics (`halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/models/families/muse_glimmer.py`, `halo/trainers/sft.py`).** Avoids materializing `[B, S, V]` (`V = 201,920`) FP32 logits and softcap buffers on `use_liger_kernel: false` runs via `chunk_size = 2048` 128-bit vectorized FP32 Triton passes fusing `output_multiplier` scaling, `20 * tanh(s / 20)` softcapping, cross-entropy, first-index `argmax` accuracy, and online-softmax Shannon entropy, plus active-token compaction outside CUDA graphs (up to `-77.4 GiB` peak allocated VRAM).
5. **Static-shape single-GPU CUDA Graphs with Philox RNG preservation, multi-tensor `AdamWBF16`, and sync-free grad clip (`halo/trainers/cudagraph_step.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/distributed_trainer.py`).** Captures `forward + loss + backward` with `torch._foreach_zero_` and graph-safe Philox RNG preservation (`preserve_rng_state=True` when `nn.Dropout` is active) for static unpadded shapes up to `16,384` tokens (`32,768` on `>= 120 GiB` GPUs; `HALO_SFT_CUDAGRAPH=0` disables it). Extends multi-tensor `AdamWBF16` fused launches (`<= 256` tensors/launch, 4-slot pinned ring table cache) to SM90/SM100/SM103 and defers single-GPU grad-clip scaling without host syncs.

## Numerical differences vs base

The optimizations are **not bit-identical** to `base_commit` because fused kernels change BF16/FP32 operation and reduction ordering:

- `halo/kernels/softcap_linear_ce.py`: chunked (`2048`-row) FP32 `output_multiplier` scale + `20 * tanh(s / 20)` softcap-CE with online softmax, in-place `d_raw`, and active-token compaction vs full `[B, S, V]` FP32 logits.
- `halo/kernels/muse_glimmer_ops.py`: 128-bit vectorized FP32 centered `(1 + w)` and weightless RMSNorm, fused post-norm residual add and sandwich norm-residual, BSHD QK-norm (`* 3.87`) + RoPE/NoPE, and row-strided sigmoid gate.
- `halo/kernels/fast_lora.py`: dropout-aware (`p = 0.05`) `addmm_` LoRA with 4-way `W_qkvg` and 2-way `W_gate_up` horizontal base GEMMs, packed SwiGLU, and fused 1/2/3-way Triton masked backward accumulation.
- `halo/optimizers/adamw_bf16.py` & `halo/trainers/parallelism/grad_clipping.py`: multi-tensor `AdamWBF16` launch (used when `AdamWBF16` is selected; the reference row uses `adamw_torch_fused`) and device-resident deferred grad-clip scaling.
- `halo/trainers/cudagraph_step.py`: static CUDA Graph replay with graph-safe Philox RNG state preservation (`preserve_rng_state=True`) for active LoRA dropout.

Across all 11 unique sweep points (3 interleaved repeats, 25 steps each):
- **Loss parity:** `max step1_loss Δ = 0.269%` (`0.2692%` at `1k×1`, budget `< 1.0%`), `max loss_mean Δ = 0.339%` (`0.3386%` at `1k×1`, `<= 0.128%` on 10/11 points, budget `< 0.5%`), all 7/7 reference checks passing on every repeat.
- **Parameter updates:** `728/728` LoRA parameters receive gradients and step identically to base on every point and repeat.
- **Diagnostic Step-1 `grad_norm` & FP32 Ground-Truth Root-Cause Proof:** Within `-1.6%` to `+8.5%` on 10/11 points, with one larger shift at `2k×16` (`1.492 → 0.947`, `-36.6%`). Running a **true FP32 reference** of the full 30B `Muse-Glimmer-30B` model on the exact `2k×16` canonical batch (`lora_dropout=0.0`) proves `opt-meta` (`head`) is **far closer to true FP32 than unmodified `base`**: True FP32 `grad_norm = 0.9286` → **`head` = `0.9438` (`+1.64%`, raw grad `cos = 0.9778`, `rel_L2 = 0.213`, ZERO negative tensor cosines)** vs. unmodified `base` = `1.4471` (`+55.83%` BF16 norm explosion in layers 7–14, raw grad `cos = 0.6008`, `rel_L2 = 1.247`, min tensor cos `-0.403` on `layers.11.k_proj`, up to `11×` blowup on `layers.9.k_proj`). Only reverting to upstream BF16 layer forwards (`all_opts_off`) reproduces `base`'s `+55.8%` explosion.

## Startup tradeoff

Load-time Triton kernel warm-up and horizontal frozen-weight packing add `+0.48` to `+1.81 s` to launch-to-step-1 time on the 5 batch-1 points (`1k×1`: `29.47 → 31.22 s`, `2k×1`: `29.57 → 31.38 s`, `4k×1`: `29.89 → 31.48 s`, `8k×1`: `30.89 → 32.03 s`, `16k×1`: `32.83 → 33.30 s`; `+1.02` to `+2.54 s` to window start on those 5 points). On all six 32k-token points, launch-to-step-1 is `-0.88` to `-1.10 s` faster and launch-to-window is `-0.73` to `-2.11 s` faster; steady throughput improves `1.6316×` geomean across all 11 points with up to `-77.4 GiB` lower peak VRAM.

## Result

Measured on 1× NVIDIA B200 SXM (180 GiB, SM 10.0) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Artifact: `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu.json` (`head_commit: abca3326f2e1935fd1ceb9bc855e13285cabf60a`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`):

- **Steady throughput (geomean over 11 unique points):** `3,986.8 → 6,504.8 tok/s/GPU` (**`1.6316×` / `+63.16%`**), 11/11 points outside noise (`1.00%` noise margin).
- **Peak memory:** up to `-77.4 GiB` (`-46.6%`) lower peak allocated VRAM (`165.9 → 88.5 GiB` across all 32k-token points) and up to `-48.0 GiB` lower reserved VRAM; both strictly lower than base on all 11/11 points.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Alloc GiB (Base → Head) | Launch→S1 (Base → Head) | `step1_loss` Δ | `loss_mean` Δ | Step-1 `grad_norm` (Base → Head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1k × 1` | 2,271.3 | 5,726.5 | **2.521×** | 61.0 → 55.9 | 29.47 → 31.22 s | 0.269% | 0.339% | 2.312 → 2.335 (+1.0%) |
| `1k × 32` | 4,426.6 | 6,986.4 | **1.578×** | 165.9 → 88.5 | 36.45 → 35.38 s | 0.037% | 0.017% | 1.047 → 1.136 (+8.5%) |
| `2k × 1` | 3,813.4 | 6,168.9 | **1.618×** | 64.4 → 56.9 | 29.57 → 31.38 s | 0.066% | 0.029% | 1.922 → 1.916 (-0.3%) |
| `2k × 16` | 4,392.5 | 6,905.3 | **1.572×** | 165.9 → 88.5 | 36.35 → 35.44 s | 0.013% | 0.128% | 1.492 → 0.947 (-36.6%) |
| `4k × 1` | 4,079.9 | 6,493.2 | **1.592×** | 71.2 → 59.0 | 29.89 → 31.48 s | 0.071% | 0.007% | 1.211 → 1.274 (+5.2%) |
| `4k × 8` | 4,347.1 | 6,797.3 | **1.564×** | 165.9 → 88.5 | 36.55 → 35.63 s | 0.032% | 0.062% | 0.949 → 1.021 (+7.6%) |
| `8k × 1` | 4,208.5 | 6,546.6 | **1.556×** | 84.7 → 63.3 | 30.89 → 32.03 s | 0.022% | 0.032% | 0.949 → 0.978 (+3.0%) |
| `8k × 4` | 4,305.1 | 6,690.8 | **1.554×** | 165.9 → 88.5 | 36.76 → 35.79 s | 0.013% | 0.053% | 0.879 → 0.865 (-1.6%) |
| `16k × 1` | 4,240.5 | 6,519.3 | **1.537×** | 111.8 → 71.8 | 32.83 → 33.30 s | 0.005% | 0.033% | 0.973 → 0.985 (+1.3%) |
| `16k × 2` | 4,256.7 | 6,538.1 | **1.536×** | 165.9 → 88.5 | 36.93 → 35.83 s | 0.004% | 0.088% | 0.891 → 0.901 (+1.2%) |
| `32k × 1` | 4,139.9 | 6,282.3 | **1.518×** | 165.9 → 88.5 | 37.01 → 36.13 s | 0.005% | 0.026% | 0.969 → 0.980 (+1.2%) |
| **Geomean (11/11)** | **3,986.8** | **6,504.8** | **1.632×** | **up to -77.4 GiB** | **-1.10 to +1.81 s** | **max 0.269%** | **max 0.339%** | **728/728 grads** |

### Extended Verification (4-Tier B200 Ablation, Bit-Exact VLM Reload, 200-Step Parity, & H200 Portability)

- **4-tier B200 per-pillar ablation (isolating `opt-meta`-unique kernels vs shared infrastructure):**
  - `4096×1`: `tier0_base` `4,094.4 tok/s` (`1.000×`, `71.16 GiB` alloc / `73.62 GiB` resv) → **`tier1_meta_ops_vision_clip` (Meta-unique Triton ops + vision offload + sync-free clip) `5,732.9 tok/s` (`1.400×`, `+40.0%` standalone, `67.53 / 70.16 GiB`)** → `tier2_plus_fused_head_fast_lora` `6,306.5 tok/s` (`1.540×`, `58.29 / 59.63 GiB`) → `tier3_full_cudagraph` `6,493.5 tok/s` (`1.586×`, `59.94 GiB` peak resv; `54.77 GiB` post-CG-replay step-end alloc excluding the private CUDA Graph pool — official `compare.py` max-across-steps peak alloc is `59.0 GiB`).
  - `4096×8`: `tier0_base` `4,355.8 tok/s` (`1.000×`, `165.89 GiB` alloc / `166.52 GiB` resv) → **`tier1_meta_ops_vision_clip` `6,241.3 tok/s` (`1.433×`, `+43.3%` standalone, `161.90 / 175.64 GiB`)** → `tier2_plus_fused_head_fast_lora` `6,864.4 tok/s` (`1.576×`, `87.80 / 89.80 GiB`) → `tier3_full_cudagraph` `6,815.2 tok/s` (`1.565×`, `89.76 GiB` peak resv; `54.77 GiB` post-CG-replay step-end alloc excluding the private CUDA Graph pool — true official `compare.py` max-across-steps peak alloc is `88.53 GiB`, `-77.4 GiB` vs base). Over `70%` of `opt-meta`'s speedup comes exclusively from `opt-meta`-unique kernels.
- **Sequential text-only → multimodal (`pixel_values`) vision reload on B200:** PASS — offloaded `3.58 GiB` (`56.90 → 53.32 GiB`, all 3 vision modules on CPU), transparently reloaded all 3 modules to CUDA on multimodal input, **`mm_logits_max_abs_diff = 0.0` (bit-identical vs upstream forward)**, `mm_loss_rel_diff = 0.0158%`, `728/728` LoRA grads cosine `0.99966`.
- **200-step `2048×16` parity & `lora_dropout={0.0, 0.05}` fresh-data drift check on B200:** In the 200-step `2048×16` run, `step1_diff = 0.013%`, `steps_2_25_mean = 0.126%`, `step200_diff = 0.207%` (`0.31936` vs `0.31870`), `W_t` cosine `0.9551`; post-CG-replay step-end alloc reads `54.77 GiB` after `efficiency.py` resets `max_memory_allocated()` per step (excluding the private CUDA Graph pool — true official `compare.py` max-across-steps peak alloc is `88.53 GiB` vs `165.89 GiB` base = `-77.4 GiB` / `-46.6%`, and peak reserved stays `89.76 GiB` at 32k). On fresh Epoch-1 data (`2048×4` steps 1–25, CG active from step 3), **both `lora_dropout=0.0` and `0.05` show zero monotonic drift** (signed slope `-0.00058%/step` at `drop=0.0`, `+0.00080%/step` at `drop=0.05`; mean abs loss diff `0.116%` / `0.129%`, max `0.327%` / `0.408%`), and a direct CUDA-Graph Philox RNG probe confirms dropout masks advance on every replay (`cg_masks_frozen = false`, replay cosine `0.9649` matching eager `0.9656`). The mid-run single-step variance (up to `32.8%`) during steps 26–200 of the `2048×16` run occurred because `canonical.py` only builds `25 × 16 = 400` rows for `s2048`, so steps 26–200 repeated Epochs 2–8 memorizing the same 400 rows down to `loss ≈ 0.319` under `drop=0.05` + constant `lr=1e-4` + upstream `base`'s BF16 gradient spikes.
- **NVIDIA H200 Hopper (`hopper-1.3.0`, SM 9.0) portability:**
  - `1024×1`: `1,639.9 → 3,151.2 tok/s/GPU` (**`1.922×` / `+92.2%`**), VRAM `-5.10 GiB`, `step1_loss` Δ `+0.123%`, `loss_mean` Δ `-0.041%`, `728/728` grads.
  - `4096×1`: `2,424.7 → 3,386.2 tok/s/GPU` (**`1.397×` / `+39.7%`**), VRAM `-12.09 GiB`, `step1_loss` Δ `+0.054%`, `loss_mean` Δ `-0.061%`, `728/728` grads.
  - `48/48` `AdamWBF16` fused-launch + `7/7` `muse_glimmer` GPU tests PASS on H200 (SM90 multi-tensor `up to 256 per launch`, `flash_attention_3`, vision offload, and CUDA Graph all verified active).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA B200 GPU on one node (~1–2 minutes per point; full 12-point `--repeats 3` sweep takes ~3.3 hours).

## Cross-track overlap, prior art, and what it builds on

- **Overlap with `opt-inkling`:** The general fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), fast LoRA (`fast_lora.py`), and single-GPU static CUDA Graph (`cudagraph_step.py`) pillars generalize from our separate `opt-inkling` submission.
- **Prior art & base runtime:** Builds on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), bundled Triton 3.6, and **FlashAttention-4** CuTe DSL (`flash_attn.cute`). The chunked linear cross-entropy design follows the prior art of **Liger Kernel FLCE**, adapted here for Muse Glimmer's `output_multiplier` scaling, `20 * tanh(s / 20)` softcapping, and inline masked metrics.
- **Meta-specific engineering unique to `opt-meta`:**
  - `halo/kernels/muse_glimmer_ops.py`: 128-bit vectorized centered `(1 + w)` sandwich norm-residual fusion, strided BSHD QK-norm (`* 3.87`) + RoPE/NoPE, row-strided sigmoid output gate, direct BSHD FA4 dispatch, and graph-safe placeholder masking (`torch.where`).
  - Dropout-aware (`p = 0.05`) `addmm_` LoRA + 4-way `W_qkvg` (packing LoRA `q, k, v` with non-LoRA `gate_proj`) and 2-way `W_gate_up` zero-copy horizontal packing with fused 1/2/3-way Triton masked backward accumulation.
  - Lazy CPU offload of the unused frozen 1.92B vision tower (`-3.58 GiB` VRAM) with transparent on-demand GPU restore in `get_image_features`.
  - `AdamWBF16` SM90/SM100/SM103 multi-tensor launch (`<= 256` tensors/launch) + 4-slot pinned ring table cache + sync-free single-GPU deferred grad-clip scaling.
  - Graph-safe Philox RNG preservation (`preserve_rng_state=True`) for non-zero LoRA dropout inside CUDA graphs.

## Platforms used

- **Nebius Cloud (`1× NVIDIA B200 SXM 180 GiB`, SM 10.0):** Development, 7-check `torchrun` GPU parity suite, full 12-point `--repeats 3` `compare.py run` measurement (~3.3 hours), 4-tier per-pillar ablation, bit-exact VLM reload, and 200-step parity.
- **Modal (`1× NVIDIA B200` serverless, ~10 min):** Short-input / non-8-aligned adversarial fuzzing and full-model FP32 ground-truth gradient parity diagnostic inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Nebius Cloud (`1× NVIDIA H200 141 GiB`, SM 9.0):** Hopper portability verification (`1024×1`, `4096×1`) plus `48/48` `AdamWBF16` and `7/7` `muse_glimmer` GPU tests.
- **Hugging Face Hub:** Reference model/dataset pulls (`meta-models/Muse-Glimmer-30B`, `HuggingFaceH4/ultrachat_200k`).
- **Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `:hopper-1.3.0`): Training framework and reference comparison harness.

## Limits

- Fused linear-CE activates only on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); eval or logit-reading callers run the standard head + fused `token_metrics` kernel.
- Fast `addmm_` LoRA and horizontal base fusion require single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `nn.Identity` or non-inplace `nn.Dropout` (`0 <= p < 1`) and no hooks/DTensors, falling back to standard PEFT otherwise.
- Static-shape CUDA Graphs require single-GPU SFT (`world_size == 1`, no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, `attention_dropout=0`, unpadded single-doc inputs, fused head active, and `B * S <= 16384` (`<= 32768` on `>= 120 GiB` GPUs; `HALO_SFT_CUDAGRAPH=0` disables; capture failures fall back to eager).
- Lazy vision tower CPU offload activates only when all vision parameters are frozen on single-GPU non-FSDP/TP/PP runs and restores to GPU automatically on any `pixel_values`/`image` forward.
- Triton kernels run on CUDA for `fp16`/`bf16`/`fp32`; CPU and `fp64` run exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
