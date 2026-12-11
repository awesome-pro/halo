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

Commit `04b6c3b032bc` (`15` files in `halo/`, `+9,064/-147` vs `db5cca3f2f52`) brings `meta-models/Muse-Glimmer-30B` LoRA SFT to **`2.0886×` (`+108.86%`) geomean** throughput on `1× NVIDIA H200 SXM (141 GiB)`, and **`32k × 1` now fits** where unmodified `base` OOMs. All `63/63` official kit checks pass (`max step1_loss |Δ| = 0.161%`, `max loss_mean |Δ| = 0.152%`, `728/728` LoRA grads stepped).

1. **SM90+ rowwise FP8 frozen MLP matmuls and fallback guards** (`halo/kernels/fp8_frozen_linear.py`, `halo/models/families/muse_glimmer.py`). On SM90+ GPUs (Hopper H100/H200 and Blackwell B200/B300), frozen base MLP projections (`W_gate_up` and `down_proj`) in the 50 interior decoder layers (`layers 1..50` of 52) run native PyTorch cuBLASLt `torch._scaled_mm` (`float8_e4m3fn`, dynamic per-row scaling, no external libraries; set `HALO_MUSE_FP8_BASE=0` for pure BF16). Boundary layers `0` and `51`, all `52` Attention projections (`W_qkvg` and `o_proj`), all `728` trainable LoRA `A/B` adapters, norms, embeddings, the vision tower, and `lm_head` + softcap linear-CE stay in BF16/FP32. Commit `04b6c3b0` (`+148/-15` over `6c0e3664`) attaches `dequantize_fp8_slice` and `_install_fp8_fallback_guards` to the in-place quantized frozen `nn.Linear` modules. Keeping `type(base) is nn.Linear` and `_forward_hooks` empty leaves the fused FP8 and Split CUDA Graph path untouched while supporting eager fallback (forward/pre-forward hooks on `gate_proj`/`up_proj`/`down_proj`, `disable_adapter()`, multi-adapter, `lora_dropout.p == 1`, non-SiLU activation, `.to("cpu")`), scaled BF16 `state_dict()` export, and PEFT `merge()` / `merge_and_unload()` (which restores scaled `bfloat16` in place and clears `_halo_fp8_w_*`).
2. **2-level VRAM-budgeted Adaptive Hybrid SAC and cross-layer fusion** (`halo/models/adaptive_sac.py`, `halo/models/families/muse_glimmer.py`, `halo/kernels/muse_glimmer_ops.py`, `halo/kernels/fused_glu.py`). Adaptive SAC spends spare VRAM below device capacity (`HALO_ADAPTIVE_SAC=0` disables) to cut activation recomputation: Level 2 disables checkpointing on small-token points (`1k–8k × 1`), and Level 1 applies `Skip-down_proj` selective checkpointing on larger shapes. It pairs with cross-layer sandwich norm fusion (`post_ffn_norm + residual + next pre_attn_norm`), a Layer-0 dead `dx` backward skip, `_norm_block(6656)` (`num_warps=16`), and `_swiglu_tile(19968)`.
3. **Split CUDA Graphs around an eager compacted head** (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`). Each single-GPU step splits into Graph 1 (backbone forward), eager active-token compacted `fused_softcap_linear_ce_direct_bwd` (skipping ignored prompt tokens), and Graph 2 (backbone backward). CPU pre-verification removes the per-step `cond.item()` host sync, `preserve_rng_state=True` keeps LoRA dropout RNG advancing, `max_recaptures=1` caps recapture cost, and OOM fallback releases captured allocations (`HALO_SFT_CUDAGRAPH=0` disables).
4. **L2-chunked Philox-LoRA and zero-VRAM frozen-base packing** (`halo/kernels/fast_lora.py`, `halo/kernels/fused_glu.py`). Frozen base weights are packed into zero-copy views: 4-way `W_qkvg` (`[q, k, v, gate]`, grouping LoRA `q, k, v` with non-LoRA `gate_proj`) and 2-way `W_gate_up` (`[gate, up]`). These pair with multi-output Triton Philox dropout (`_philox_dropout_2/3_fwd_kernel`), L2-chunked cuBLAS `bmm`, vectorized 128-bit `_philox_masked_add1/2/3_inplace_kernel`, fused `_FusedSwiGLUDownLora`, and zero-cat `dy_all_slot` QKVG backward.
5. **Muse-Glimmer 128-bit Triton block kernels, vision offload, softcap linear-CE, and `AdamWBF16`** (`halo/kernels/muse_glimmer_ops.py`, `halo/kernels/softcap_linear_ce.py`, `halo/kernels/token_metrics.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`). Fuses FP32 centered (`1 + w`) and weightless RMSNorm, post-norm residual adds, sandwich norm-residual, BSHD QK-norm (`* 3.87`) + RoPE/NoPE, row-strided sigmoid gating, direct BSHD FA2/3/4 dispatch, and graph-safe `torch.where` placeholder checks. Offloads the unused frozen 1.92B vision tower to CPU on demand (`-3.58 GiB`, reloaded to GPU in `get_image_features`), chunks scaled+softcapped linear-CE into 2048-row tiles (`output_multiplier`, `20 * tanh(s / 20)`) with inline masked accuracy and entropy, uses multi-tensor SM90–103 `AdamWBF16` (`<= 256` tensors/launch), and removes host syncs from single-GPU grad-clip scaling.

## Numerical differences vs base (explicit disclosure)

Outputs are **not bit-identical** to `base_commit` for two reasons. First, on SM90+ GPUs, `halo/kernels/fp8_frozen_linear.py` quantizes frozen `W_gate_up` and `down_proj` base matmuls in interior layers `1..50` (50/52) to `float8_e4m3fn` with dynamic per-row scaling (`torch._scaled_mm`; `HALO_MUSE_FP8_BASE=0` restores pure BF16). Boundary layers `0` and `51`, all Attention projections, all `728` LoRA `A/B` adapters, norms, embeddings, the vision tower, and `lm_head` + softcap linear-CE remain in BF16/FP32. Second, kernel fusion changes reduction order and RNG mask generation: chunked FP32 softcap-CE with online softmax and active-token compaction (`softcap_linear_ce.py`), FP32 centered/weightless/sandwich RMSNorm and attention prep (`muse_glimmer_ops.py`), Triton Philox `tl.rand` dropout masks at `p = 0.05` instead of `aten.native_dropout` (`fast_lora.py`), selective checkpointing (`adaptive_sac.py`), Split-CG with `preserve_rng_state=True` (`cudagraph_step.py`), and `adamw_bf16.py` / `grad_clipping.py`.

Across all 9 unique H200 sweep points both sides fit (3 interleaved repeats, 25 steps each), all **63/63** reference checks pass and all `728/728` LoRA parameters step identically to `base`. Worst `step1_loss |Δ|` is `0.161%` at `8k × 1` (budget `< 1.0%`), and worst `loss_mean |Δ|` is `0.152%` (`+0.152%` at `4k × 1`, `<= 0.129%` on 8/9 points, `<= 0.094%` on 6/9, `-0.020%` at `16k × 1`, `-0.029%` at `1k × 1`; budget `< 0.5%`).

On larger H200 batches, unmodified `base` hits BF16 Step-1 `grad_norm` spikes (`2k × 8`: `3.688 → 1.073`; `16k × 1`: `4.250 → 0.973`; `8k × 1`: `1.773 → 0.961`), while `head` stays between `0.915` and `1.207` across all `>= 4k`-token and max-batch shapes. A full-model true FP32 reference check on `2k × 16` (`lora_dropout = 0.0`) ran on the earlier **BF16-only commit `abca3326`** and traced upstream `base`'s `+55.83%` spike to BF16 norm reductions in layers 7–14: true FP32 `grad_norm = 0.9286`, `head = 0.9438` (`+1.64%`, `cos = 0.9778`, `rel_L2 = 0.213`, zero negative tensor cosines), and unmodified `base = 1.4471` (`+55.83%`, `cos = 0.6008`, `rel_L2 = 1.247`, min tensor cos `-0.403`). The 200-step parity run also targeted `abca3326`; default-FP8 `04b6c3b032bc` carries the 25-step official sweep parity (`63/63` PASS).

## Memory & startup tradeoffs

On small-token shapes (`1k×1`, `2k×1`, `4k×1`, `8k×1`), Adaptive Hybrid SAC uses spare H200 VRAM (`+4.2` to `+25.6 GiB` allocated, staying within `65.3–104.0 GiB` of `141 GiB`) to avoid recomputation. On every high-token point (`1k×16`, `2k×8`, `4k×5`, `8k×2`, `16k×1`), `head` uses less peak allocated VRAM than `base`: `-3.2` GiB up to **`-16.9 GiB`** at `4k×5` (`125.3 → 108.4 GiB`). At `32k × 1`, `base` OOMs while `head` fits at `118.8 GiB` allocated (`4,105.4 tok/s/GPU`).

Load-time Triton/FP8 warmup, weight packing, and Split-CG capture add `+0.05` to `+2.48 s` to launch-to-step-1 on 8 of 9 points (`1k×1`: `38.14 → 40.63 s`; `4k×1`: `39.31 → 41.03 s`), while `4k×5` drops by `0.39 s` (`45.71 → 45.33 s`). Launch-to-window is `-0.14` to `-2.99 s` faster on all `>= 8k`-token points.

## Result

Measured on `1× NVIDIA H200 SXM` (141 GiB, SM 9.0) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`HF_HOME=/dev/shm/hf`):

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Receipt: `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu.json` (`head_commit: 04b6c3b032bcf384af7c3d981194a8efeece4873`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`, `87` launches, `10,825.0 s` / ~3.01 hrs wall).

Geomean steady throughput across the 9 base-fitting points rises from `2,397.9` to `5,008.2 tok/s/GPU` (**`2.0886×` / `+108.86%`**), with `9/9` outside noise (`1.00%` noise margin on 8/9 points; `1.05%` on `1k × 1`). Pre-guard commit `6c0e3664` measured `2,393.4 → 5,034.5 tok/s/GPU` (`2.1035×`); the `-0.52%` head delta on `04b6c3b0` falls within `~0.5%` H200 clock jitter.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Alloc GiB (Base → Head, Δ) | Launch→S1 (Base → Head, Δ) | Launch→Win (Base → Head, Δ) | `step1_loss` \|Δ\| | `loss_mean` Δ | Step-1 `grad_norm` (Base → Head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1k × 1` | 1,677.9 | 5,254.3 | **3.131×** | 61.1 → 65.3 (+4.2) | 38.14 → 40.63 s (+2.48) | 40.50 → 43.44 s (+2.94) | 0.145% | -0.029% | 2.312 → 2.340 (+1.2%) |
| `1k × 16` | 2,639.1 | 4,906.1 | **1.859×** | 111.8 → 108.6 (-3.2) | 43.90 → 44.02 s (+0.12) | 68.75 → 66.30 s (-2.44) | 0.028% | +0.033% | 1.258 → 1.107 (-12.0%) |
| `2k × 1` | 2,196.4 | 5,710.0 | **2.600×** | 64.4 → 75.8 (+11.4) | 38.62 → 40.76 s (+2.14) | 42.26 → 44.35 s (+2.10) | 0.072% | +0.111% | 1.906 → 1.937 (+1.6%) |
| `2k × 8` | 2,616.3 | 4,824.8 | **1.844×** | 111.8 → 108.6 (-3.2) | 43.63 → 43.93 s (+0.30) | 68.62 → 66.58 s (-2.03) | 0.002% | -0.129% | 3.688 → 1.073 (-70.9%) |
| `4k × 1` | 2,435.9 | 5,796.3 | **2.380×** | 71.2 → 96.8 (+25.6) | 39.31 → 41.03 s (+1.72) | 45.94 → 46.78 s (+0.84) | 0.101% | +0.152% | 1.219 → 1.207 (-1.0%) |
| `4k × 5` | 2,597.1 | 4,615.2 | **1.777×** | 125.3 → 108.4 (-16.9) | 45.71 → 45.33 s (-0.39) | 77.32 → 74.33 s (-2.99) | 0.054% | -0.042% | 1.219 → 1.024 (-16.0%) |
| `8k × 1` | 2,523.1 | 5,021.4 | **1.990×** | 84.7 → 104.0 (+19.2) | 40.90 → 42.17 s (+1.27) | 53.83 → 53.69 s (-0.14) | 0.161% | +0.035% | 1.773 → 0.961 (-45.8%) |
| `8k × 2` | 2,560.9 | 4,627.4 | **1.807×** | 111.8 → 108.6 (-3.2) | 44.13 → 44.18 s (+0.05) | 69.69 → 67.62 s (-2.06) | 0.045% | +0.094% | 1.211 → 0.915 (-24.5%) |
| `16k × 1` | 2,519.5 | 4,490.2 | **1.782×** | 111.8 → 108.6 (-3.2) | 44.21 → 44.34 s (+0.13) | 70.30 → 68.49 s (-1.81) | 0.105% | -0.020% | 4.250 → 0.973 (-77.1%) |
| `32k × 1` | OOM (>141 GiB) | **4,105.4** | **Fits** | OOM → 118.8 | — → 48.87 s | — → 99.89 s | — | — | — → 0.951 |
| **Geomean (9/9)** | **2,397.9** | **5,008.2** | **2.0886×** | **-16.9 GiB @ 4k×5; 32k×1 fits** | **-0.39 to +2.48 s** | **-2.99 to +2.94 s** | **max 0.161%** | **max 0.152%** | **728/728 grads** |

*(All `Δ` values are computed from raw unrounded JSON floats before display rounding.)*

### Extended Verification

Gate 1 tests on exact `04b6c3b032bc` (H200, `hopper-1.3.0`) all pass, with `0 B` diff in `scripts/benchmarks/reference/`:

- `20/20` env convention tests (`146` subtests).
- `7/7` FP8 fallback guard tests: fused hot path (`rel=0.0620`), forward hook (`rel=0.0513`), `disable_adapter()` (`rel=0.0446`), eager non-SiLU finite, `state_dict()` scaled BF16, `.to("cpu")` (`rel=0.0446`), and `merge_and_unload()` (`rel=0.0447`).
- `207/207` Muse/Philox/FP8/SAC CPU tests (with `CUDA_VISIBLE_DEVICES=""` for `image_rows` and `support`).
- Immediate ancestor `6c0e3664` also passed `14/14` H200 GPU parity tests in `tests/gpu/kernels/test_muse_glimmer_kernels.py`.

On the H200 `4096 × 1` FP8 scope ablation, pure BF16 (`HALO_MUSE_FP8_BASE=0`) ran `~4,600 tok/s` (`~1.89×` vs `2,435.9 tok/s`). Shipped MLP-only rowwise FP8 (`50/52` interior layers on `04b6c3b0`) hits `5,796.3 tok/s` (`2.380×`, `loss_mean Δ = +0.152%`, `step1_loss |Δ| = 0.101%`). Quantizing all 4 linears including Attention (`48/52` layers, earlier single-repeat ablation vs `6c0e3664`'s 3-repeat H200 base `2,437.5 tok/s`) reached `6,102 tok/s` (`2.503×`) but pushed `loss_mean Δ` to `0.326%` (`max_d = 2.08%`), so we kept Attention in BF16 for headroom.

On `1× B200 (180 GiB)`, the earlier BF16-only milestone (`abca3326`) passed an 11-point sweep at `3,986.8 → 6,504.8 tok/s/GPU` (`1.6316×`) with `-77.4 GiB` peak VRAM (`165.9 → 88.5 GiB`). Because `04b6c3b0` relies only on native `torch._scaled_mm`, the FP8 path targets SM 10.0 as well with no extra dependencies. Additional `abca3326` checks on B200:

- 4-tier ablation: Meta-unique kernels delivered `1.400×` (`4096×1`) and `1.433×` (`4096×8`) standalone (`>70%` of the BF16 gain).
- Text-to-multimodal (`pixel_values`) reload: offloaded `3.58 GiB` (`56.90 → 53.32 GiB`), reloaded all 3 vision modules to CUDA on a multimodal batch, with `mm_logits_max_abs_diff = 0.0`, `mm_loss_rel_diff = 0.0158%`, and `728/728` LoRA grads cosine `0.99966`.
- 200-step `2048×16` parity and drift: `step1_diff = 0.013%`, `step200_diff = 0.207%`, fresh Epoch-1 slope `-0.00058%/step` (`drop=0.0`) and `+0.00080%/step` (`drop=0.05`), and `cg_masks_frozen = false` (replay cosine `0.9649` vs eager `0.9656`).
- Adversarial fuzzing: `30/30` non-8-aligned `muse_glimmer_ops.py` checks, `7/7` softcap-CE edge cases, and `5/5` FA4/SDPA × dropout E2E CG lifecycle checks.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H200` (or B200) on one node: ~12 minutes cold launch including ~55.5 GiB model download and data build, ~2 minutes warm single measure, and `10,825.0 s` (~3.01 hours) for the full 12-point `--repeats 3` sweep on `1× H200`.

## Cross-track overlap, prior art, and what it builds on

The base fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), base `fast_lora.py` pattern, and single-GPU static CUDA Graph (`cudagraph_step.py`) scaffolding are shared with our separate `opt-inkling` submission. On `opt-meta`, those components are extended with Split-CG, L2-chunked Philox-LoRA, fused SwiGLU+Down LoRA, Adaptive Hybrid SAC (`halo/models/adaptive_sac.py`), SM90+ rowwise FP8 frozen MLP matmuls with fallback guards (`halo/kernels/fp8_frozen_linear.py`), the `muse_glimmer_ops.py` 128-bit Triton block kernels, and lazy vision-tower CPU offload.

Base runtime and prior art: Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch native cuBLASLt `torch._scaled_mm`, bundled Triton 3.6, and FlashAttention-3/4 (`flash_attn`). Chunked linear cross-entropy follows Liger Kernel FLCE, adapted for Muse-Glimmer's `output_multiplier`, `20 * tanh(s / 20)` softcapping, active-token compaction, and inline masked metrics.

Third-party materials: `meta-models/Muse-Glimmer-30B` (pinned HF rev `1297fd7dfeac`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).

## Platforms used

- **NVIDIA Brev** (`1× NVIDIA H200 SXM 141 GiB`, SM 9.0, `halo:hopper-1.3.0`, `HF_HOME=/dev/shm/hf`): Kernel work, FP8/SAC/Split-CG ablations, Gate 1 suites on `04b6c3b0` (`20/20` env conventions / `146` subtests, `7/7` FP8 guard tests, `207/207` CPU tests), `14/14` GPU parity tests on `6c0e3664`, and the official 12-point `--repeats 3` sweep on `04b6c3b032bc` (`87` launches, `10,825.0 s` / ~3.01 hrs).
- **Nebius Cloud** (`1× NVIDIA B200 SXM 180 GiB`, SM 10.0, `halo:blackwell-1.3.0`): Earlier BF16-only milestone sweep (`1.6316×`, `-77.4 GiB`), 4-tier ablation, vision reload check, and 200-step parity on `abca3326`.
- **Modal** (`1× NVIDIA B200` serverless, ~10 min): Short-input and non-8-aligned fuzzing plus the full-model FP32 gradient parity check on `abca3326`.
- **Hugging Face Hub & Halo `1.3.0`:** Model and dataset pulls (`meta-models/Muse-Glimmer-30B` rev `1297fd7dfeac`, Apache-2.0; `HuggingFaceH4/ultrachat_200k` `train_sft`, MIT) and containers `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `:blackwell-1.3.0`.

## Limits

SM90+ rowwise FP8 (`torch._scaled_mm`) enables automatically on `SM >= 9.0` for frozen interior MLP layers `1..50` and is not bit-identical to BF16. Set `HALO_MUSE_FP8_BASE=0` for exact pure BF16; pre-SM90 GPUs fall back to BF16 automatically. The `2k × 16` FP32 gradient audit and 200-step parity run were executed on the earlier BF16-only commit `abca3326`, whereas default-FP8 `04b6c3b032bc` carries the 25-step official sweep parity (`63/63` checks PASS, `max step1_loss |Δ| = 0.161%`, `max loss_mean |Δ| = 0.152%`).

The in-place FP8 fallback guards (`dequantize_fp8_slice` and `_install_fp8_fallback_guards` in `halo/kernels/fp8_frozen_linear.py`, keyed on live `float8_e4m3fn` dtype) handle hooks, `disable_adapter()`, multi-adapter switching, `lora_dropout.p == 1`, non-SiLU activation, `.to("cpu")`, scaled BF16 `state_dict()` export, and PEFT `merge()` / `merge_and_unload()`. Because weights are dequantized from `float8_e4m3fn`, those outputs carry FP8 quantization rounding; pass `HALO_MUSE_FP8_BASE=0` if you need unquantized original BF16 weights. Tested paths cover the benchmarked text path, forward hook, `disable_adapter()`, non-SiLU eager, `.to("cpu")`, scaled BF16 `state_dict()`, and `merge_and_unload()`. Arbitrary explicit `.to(dtype)` conversions and full exported-model round-trip reload were not separately tested.

Other activation guards and fallbacks:

- Adaptive Hybrid SAC uses spare VRAM on small-token shapes (`1k–8k × 1`) within a capacity margin (`HALO_ADAPTIVE_SAC=0` restores full checkpointing).
- Fused linear-CE runs only on loss-only SFT forwards (`skip_logits=True`, no Liger, label smoother, or custom loss); eval or logit-reading callers use the standard head with fused `token_metrics`.
- Fast Philox-LoRA and horizontal packing require single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `nn.Identity` or non-inplace `nn.Dropout` (`0 <= p < 1`) and no hooks or DTensors, falling back to standard PEFT otherwise.
- Split CUDA Graphs require `world_size == 1` (no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, `attention_dropout=0`, unpadded single-doc inputs, fused head active, and `B * S <= 16384` (`<= 32768` on `>= 120 GiB` GPUs). Set `HALO_SFT_CUDAGRAPH=0` to disable; capture failures free buffers and fall back to eager.
- Lazy vision offload engages only when all vision parameters are frozen on single-GPU non-FSDP/TP/PP runs, reloading to GPU on any `pixel_values`/`image` forward.
- Triton kernels run on CUDA `fp16`/`bf16`/`fp32`; CPU and `fp64` run eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-03
