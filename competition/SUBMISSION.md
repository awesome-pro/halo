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

This submission builds an end-to-end fused Triton, horizontal LoRA, lazy vision-offload, and static CUDA Graph optimization stack for `meta-models/Muse-Glimmer-30B` LoRA SFT without altering training math, gradient checkpointing (`use_reentrant: false`), LoRA dropout (`p = 0.05`), or optimizer updates:

1. **Fused chunked scaled+softcapped linear-CE head + inline masked token metrics (`halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/models/families/muse_glimmer.py`, `halo/trainers/sft.py`).** Eliminates full `[B, S, V]` (`V = 201,920`) FP32 logit and softcap materialization on `use_liger_kernel: false` SFT runs by chunking `lm_head` (`chunk_size = 2048`), running a 128-bit vectorized Triton kernel that fuses `output_multiplier` scaling, `20 * tanh(s / 20)` softcapping, cross-entropy, exact first-index `argmax` accuracy, and online-softmax Shannon entropy in FP32, overwriting the chunk buffer in place with `d_raw`, and compacting away masked completion-only tokens outside CUDA graphs. Slashes peak allocated VRAM by up to **-77.4 GiB (-46.7%)** (`165.9 → 88.5 GiB` at 32k tokens/step).
2. **128-bit vectorized Triton Muse Glimmer block kernels & direct BSHD FlashAttention (`halo/kernels/muse_glimmer_ops.py`, `halo/models/families/muse_glimmer.py`).** Fuses FP32 centered (`1 + w`) and weightless RMSNorm, post-norm residual addition, sandwich `post_attention_layernorm + residual + pre_feedforward_layernorm`, BSHD QK-norm + `qk_scale_factor` + RoPE/NoPE (eliminating 4D BHSD transposes), and row-strided sigmoid output gating (`attn * sigmoid(gate)`). Dispatches directly to FlashAttention-2/3/4 on BSHD tensors for unpadded/single-document rows and replaces host-syncing `.any()` multimodal placeholder checks with graph-safe `torch.where`.
3. **Dropout-aware `addmm_` LoRA + zero-VRAM horizontal frozen-base fusion (`halo/kernels/fast_lora.py`, `halo/models/families/muse_glimmer.py`).** Pre-packs frozen base weights into zero-copy views (`W_qkvg` 4-way attention `[q, k, v, gate]` and `W_gate_up` 2-way MLP `[gate, up]`) so each attention and MLP block executes a single wide cuBLAS base GEMM forward and backward instead of 4 and 2 separate GEMMs. Supports both zero dropout and exact per-projection `aten.native_dropout` (`p = 0.05`) using cuBLAS `addmm_` epilogues (eliminating separate scaling `mul` + residual `add` kernels), packed `GluCombine.silu().packed()` SwiGLU, and fused 1/2/3-way Triton in-place masked backward accumulation (row-chunked on large `down_proj` activations to cap peak VRAM).
4. **Lazy CPU offload of the unused frozen 1.92B vision tower (`halo/models/families/muse_glimmer.py`, `halo/model_loading/model_preparation.py`).** Offloads frozen `vision_tower`/`vision_adapter`/`vision_projection` weights to CPU on single-GPU text SFT (**-3.58 GiB VRAM**), with transparent on-demand GPU restoration inside `get_image_features` whenever a multimodal batch arrives.
5. **Static-shape single-GPU SFT CUDA Graphs, SM90/SM100/SM103 multi-tensor `AdamWBF16`, and sync-free grad clipping (`halo/trainers/cudagraph_step.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/sft.py`, `halo/trainers/distributed_trainer.py`).** Captures and replays `forward + loss + backward` with `torch._foreach_zero_` and PyTorch graph-safe Philox RNG preservation (`preserve_rng_state=True` when `nn.Dropout` is active, `preserve_rng_state=False` when zero-dropout) for static unpadded shapes up to `16,384` tokens (`32,768` on `>= 120 GiB` GPUs; `HALO_SFT_CUDAGRAPH=0` disables it). Extends multi-tensor `AdamWBF16` fused launches (`<= 256` tensors/launch, 4-slot pinned ring table cache) to Blackwell SM100/SM103 and defers single-GPU grad-norm clip scaling to GPU without host syncs.

## Result

Measured on 1× NVIDIA B200 SXM (180 GiB, SM 10.0) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` via:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Full unmodified `compare.py` artifact in `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu.json` (`head_commit: abca3326f2e1935fd1ceb9bc855e13285cabf60a`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`):

- **Geometric mean throughput across all 11 unique points (12 required row entries):** **`3,986.8` → `6,504.8 tokens/s/GPU` (`1.6316×` / `+63.16%`)**, with **11/11 points outside noise** (`1.00%` noise margin on every point), **all 7/7 checks passing on every repeat** (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and **`728/728` exact LoRA optimizer updates matching base** on every point.
- **Peak speedup & peak throughput:** **`2.521×` (`+152.1%`)** at `seq 1k, batch 1` (`2,271.3 → 5,726.5 tok/s/GPU`), **`1.578×` (`+57.8%`)** at `seq 1k, batch 32` (**`6,986.4 tok/s/GPU`**), and **`1.518×` (`+51.8%`)** at `seq 32k, batch 1` (`4,139.9 → 6,282.3 tok/s/GPU`).
- **Peak VRAM savings:** Up to **`-77.4 GiB` (`-46.7%`)** lower peak allocated memory (`165.9 → 88.5 GiB` across all 32k-token points) and up to **`-48.0 GiB`** lower peak reserved memory (`172.0 → 124.0 GiB`). Peak allocated **and** peak reserved VRAM are strictly lower than base on all 11/11 points.
- **Numerical parity:** Maximum `step1_loss` relative diff across all 11 points is **`0.269%`** (budget `< 1.0%`); maximum `loss_mean` relative diff (steps 2–25) is **`0.339%`** (budget `< 0.5%`; `<= 0.128%` on 10 of 11 points, down to `0.007%` at `4k×1`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Alloc GiB (Base → Head, Δ) | Resv GiB (Base → Head) | `step1_loss` Δ | `loss_mean` Δ | Grads Stepped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | 2,271.3 | 5,726.5 | **2.521×** (+152.1%) | 61.0 → 55.9 (-5.1) | 61.9 → 57.4 | 0.269% | 0.339% | 728/728 |
| `seq 1k, batch 32` | 4,426.6 | 6,986.4 | **1.578×** (+57.8%) | 165.9 → 88.5 (-77.4) | 166.5 → 124.1 | 0.037% | 0.017% | 728/728 |
| `seq 2k, batch 1` | 3,813.4 | 6,168.9 | **1.618×** (+61.8%) | 64.4 → 56.9 (-7.4) | 65.8 → 59.8 | 0.066% | 0.029% | 728/728 |
| `seq 2k, batch 16` | 4,392.5 | 6,905.3 | **1.572×** (+57.2%) | 165.9 → 88.5 (-77.4) | 166.5 → 124.1 | 0.013% | 0.128% | 728/728 |
| `seq 4k, batch 1` | 4,079.9 | 6,493.2 | **1.592×** (+59.2%) | 71.2 → 59.0 (-12.1) | 73.6 → 64.0 | 0.071% | 0.007% | 728/728 |
| `seq 4k, batch 8` | 4,347.1 | 6,797.3 | **1.564×** (+56.4%) | 165.9 → 88.5 (-77.4) | 166.5 → 124.1 | 0.032% | 0.062% | 728/728 |
| `seq 8k, batch 1` | 4,208.5 | 6,546.6 | **1.556×** (+55.6%) | 84.7 → 63.3 (-21.4) | 88.7 → 72.7 | 0.022% | 0.032% | 728/728 |
| `seq 8k, batch 4` | 4,305.1 | 6,690.8 | **1.554×** (+55.4%) | 165.9 → 88.5 (-77.4) | 172.0 → 124.0 | 0.013% | 0.053% | 728/728 |
| `seq 16k, batch 1` | 4,240.5 | 6,519.3 | **1.537×** (+53.7%) | 111.8 → 71.8 (-40.0) | 119.4 → 89.8 | 0.005% | 0.033% | 728/728 |
| `seq 16k, batch 2` | 4,256.7 | 6,538.1 | **1.536×** (+53.6%) | 165.9 → 88.5 (-77.4) | 166.5 → 124.1 | 0.004% | 0.088% | 728/728 |
| `seq 32k, batch 1` | 4,139.9 | 6,282.3 | **1.518×** (+51.8%) | 165.9 → 88.5 (-77.4) | 166.7 → 124.1 | 0.005% | 0.026% | 728/728 |
| **Geomean (11/11)** | **3,986.8** | **6,504.8** | **1.632× (+63.2%)** | **up to -77.4 GiB** | **all < base** | **max 0.269%** | **max 0.339%** | **728/728** |

Verified with the full CPU + repo convention test suite (891 items / 4,167 subtests passing, including `test_muse_glimmer_kernels.py`, `test_muse_glimmer_fast_path.py`, `test_muse_glimmer_support.py`, `test_cudagraph_step.py`, `test_adamw_bf16_fused_launch.py`, `test_sft_trl_loss_inputs.py`, `test_import_layering.py`, `test_mutable_module_state_names.py`, and `test_test_conventions.py`) and the registered 7-check `torchrun` B200 GPU parity suite (`tests/gpu/kernels/test_muse_glimmer_kernels.py`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA B200 GPU on one node (~1–2 minutes per point; full 12-point `compare.py run` sweep with 3 repeats takes ~3.3 hours).

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and the container's bundled FlashAttention-4 CuTe DSL (`flash_attn.cute`) and Triton 3.6.

## Limits

- The fused chunked scaled+softcap linear-CE head activates on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); eval or callers requesting materialized logits run the standard head + fused `token_metrics` kernel.
- Fast `addmm_` LoRA and horizontal base fusion activate for single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `nn.Identity` or non-inplace `nn.Dropout` (`0 <= p < 1`) and no hooks/DTensors, falling back seamlessly to standard PEFT otherwise.
- Static-shape CUDA Graph capture activates on single-GPU SFT with `gradient_accumulation_steps=1`, `attention_dropout=0`, unpadded single-document inputs, fused head active, and `B * S <= 16384` (`<= 32768` on `>= 120 GiB` GPUs; disable via `HALO_SFT_CUDAGRAPH=0`; capture errors fall back cleanly to eager).
- Lazy vision tower CPU offload activates only when all vision parameters are frozen on single-GPU non-FSDP/TP/PP runs and restores automatically to GPU on any `pixel_values`/`image` forward.
- All Triton kernels run on CUDA for `fp16`/`bf16`/`fp32`; CPU and `fp64` fall back to exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
