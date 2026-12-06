# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

This submission targets the main compute, memory-bandwidth, and Python launch-overhead bottlenecks in Inkling 2 / Inkling-2-Mini LoRA SFT while keeping the model architecture, training objective, gradient checkpointing (`use_reentrant: true`), and optimizer updates unchanged:

1. **Fused chunked softcapped linear-CE head + checkpointed `message_input` (`halo/kernels/softcap_linear_ce.py`, `halo/models/families/inkling2.py`, `halo/trainers/sft.py`).** Avoids materializing `[B, S, V]` (`V = 200,064`) FP32 logits and softcap `tanh` buffers by chunking `lm_head` (`chunk_size = 2048`), computing `tanh(x / c) * c`, cross-entropy, first-index `argmax` accuracy, and online-softmax Shannon entropy in a single FP32 Triton pass, and writing `d_raw` back into the chunk buffer for immediate `d_h = d_raw @ W`. Checkpointing `message_input` projections across the looped trunk further reduces activation memory (up to `-178.8 GiB` peak allocated VRAM at `4k×12`).
2. **Triton BSHD near-1024 + Split-FA4 Inkling 2 attention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`).** Replaces the per-row FlexAttention loop and materialized `[B, H, S, 1024]` relative bias with a batched BSHD Triton near-window (`0 <= q - k < 1024`) kernel using reversed-distance indexing (`k - q + extent - 1`) for unit-stride loads, chunked compact relative bias (`rel_states @ proj.flip(-1)`), and fused per-query sinks. On unpadded full-attention layers (`S > 1024`), zero-bias far causal keys (`k <= q - 1024`) are offloaded to FlashAttention-4 (`flash_attn.cute.flash_attn_func(..., causal=True, return_lse=True)`) and merged via online LSE with analytical `dlse` backward.
3. **Fused convolutions, MessageGate, `addmm` LoRA + horizontal base fusion, and MoE router (`halo/kernels/inkling2_convs.py`, `halo/kernels/fast_lora.py`, `halo/kernels/inkling2_router.py`, `halo/kernels/inkling2_norms.py`, `halo/distributed/expert_parallel/families/inkling2.py`).** Fuses `ShortConv`/`DynamicShortConv`, uses `addmm` for vanilla LoRA with 4-way (`q, gate, rel, sink`) and 6-way (`q, gate, rel, sink, k, v`) zero-copy horizontal frozen-base GEMMs, fuses the MoE router (`sigmoid + bias + top-k + renormalize + scale`) with sparse backward, and warms up Triton/FA4 kernels at load time.
4. **Fused SwiGLU, attention residuals, norms/clips/gates, and masked token metrics (`halo/kernels/fused_glu.py`, `halo/kernels/attention_residual.py`, `halo/kernels/inkling2_norms.py`, `halo/kernels/token_metrics.py`).** Adds packed softcapped SwiGLU, zero-cat `BlockAttentionResidual`/`MessageAttentionResidual` skipping frozen query reductions in LoRA SFT, `F.rms_norm` for RMSNorm layers, unified Triton `L2Clip`/`ScaledL2Clip`/`LogScaledL2Clip`, fused `GatedOutputProjection` sigmoid gate, fused `Inkling2LoopMessageGate`, and single-pass masked token metrics when logits are materialized.
5. **Static-shape single-GPU SFT CUDA Graph capture (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`, `halo/trainers/distributed_trainer.py`).** Captures and replays `forward + loss + backward` on repeated unpadded single-document shapes with `B * S <= 16384` (strictly gated on `world_size == 1`, `gradient_accumulation_steps == 1`, zero dropout, and fused head active; `HALO_SFT_CUDAGRAPH=0` disables it), removing host dispatch overhead on small and medium batches (`1k×1`: `4.222×`).

## Numerical differences vs base

The optimizations are **not bit-identical** to `base_commit` because fused kernels alter BF16/FP32 operation and reduction ordering:

- `halo/kernels/softcap_linear_ce.py`: chunked (`2048`-row) FP32 softcap-CE with online softmax and in-place `d_raw` backward vs full materialized `[B, S, V]` FP32 logits.
- `halo/kernels/inkling2_attention.py`: Triton BSHD near-1024 relative-bias FlashAttention + Split-FA4 far causal attention merged via online LSE, vs compiled FlexAttention.
- `halo/kernels/inkling2_norms.py`, `inkling2_convs.py`, `fused_glu.py`, `attention_residual.py`, `inkling2_router.py`: fused Triton BF16/FP32 reductions for norms/L2-clips/gates, causal short convs, packed softcapped SwiGLU, zero-cat FP32 attention residuals, and fused sigmoid+top-k routing.
- `halo/kernels/fast_lora.py`: `addmm` LoRA and 4-way/6-way horizontal frozen-base GEMMs removing PEFT's per-layer FP32 activation casts and intermediate adds.
- `halo/trainers/cudagraph_step.py`: static CUDA Graph replay with `preserve_rng_state=False` (gated on all dropout probabilities strictly `0.0`).

Across all 11 unique sweep points (3 interleaved repeats, 25 steps each):
- **Loss parity:** `max step1_loss Δ = 0.2381%` (at `1k×1`, budget `< 1.0%`), `max loss_mean Δ = 0.1187%` (at `1k×1`, budget `< 0.5%`), all 7/7 reference checks passing on every repeat.
- **Parameter updates:** `240/240` LoRA parameters receive gradients and step identically to base on every repeat and point.
- **Diagnostic Step-1 `grad_norm` & FP32 Ground-Truth Root-Cause Proof:** Within `0.0%–3.3%` of base on 9 of 11 points, with two single-step shifts: `-25.1%` at `1k×1` (`0.7890 → 0.5909`) and `+21.2%` at `2k×16` (`0.2139 → 0.2594`). Running a **true FP32 reference** (`103.8 GiB`) of the full `Inkling-2-Mini` model on the exact `1k×1` canonical batch proves `opt-inkling` (`head`) is **closer to true FP32 than unmodified `base` on every projection type**: True FP32 `grad_norm = 0.5314` → **`head` = `0.5909` (`+11.18%`, raw grad `cos = 0.7860`, `rel_L2 = 0.699`, AdamW `ΔW_1 cos = 0.5969`)** vs. unmodified `base` BF16 Flex = `0.7890` (`+48.45%`, raw grad `cos = 0.6087`, `rel_L2 = 1.182`, `ΔW_1 cos = 0.4959`). Merely switching unmodified `base` from Flex to Eager in BF16 (zero patches) ALREADY shifts `grad_norm` `-32.3%` (`0.789 → 0.534`, `raw_grad_cos = 0.5966`) due to single-row 48-effective-layer discrete top-8 MoE routing sensitivity. On `2048×4` (averaging 8× more tokens), Step-1 raw grad cosine is **`0.9738`** (`gn` `+3.09%`), Step-1 AdamW `sign(g)` amplification drops `ΔW_1` to `0.776` before climbing to **`0.967` (step 10) / `0.961` (step 25)** (`W_25 cos = 0.99945`, 25-step mean loss diff **`0.0732%`**), and CUDA Graph capture at step 3 (`1024×1`) is **bit-exact vs. eager `head` (`ΔW_5 cos = 1.000000`, `0.0000%` loss diff)**.

## Result

Measured on 1× NVIDIA B300 SXM6 (270 GiB) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Artifact: `competition/artifacts/inkling2-mini-sft-lora-1gpu.json` (`head_commit: 4c7f70519765f56bcfbed4876cbe38f0c10584a9`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`):

- **Steady throughput (geomean over 11 unique points):** `3,299.1 → 10,618.4 tok/s/GPU` (**`3.2186×` / `+221.86%`**), 11/11 points outside noise.
- **Startup / end-to-end window:** launch-to-window improves **`1.50×`** geomean (`1.11×–1.89×` across all 11 points); launch-to-step-1 improves `1.21×` geomean (`-3.4` to `-12.3 s` faster on all 11/11 points).
- **Peak memory:** up to `-178.8 GiB` (`-69.1%`) lower peak allocated VRAM (`258.9 → 80.1 GiB` at `4k×12`); both allocated and reserved VRAM are strictly lower than base on all 11/11 points.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Alloc GiB (Base → Head) | Launch→Win (Base → Head) | `step1_loss` Δ | `loss_mean` Δ | Step-1 `grad_norm` (Base → Head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1k × 1` | 1,382.8 | 5,838.2 | **4.222×** | 53.6 → 49.9 | 41.4 → 37.2 s | 0.2381% | 0.1187% | 0.789 → 0.591 (-25.1%) |
| `1k × 32` | 3,385.9 | 13,141.1 | **3.881×** | 189.0 → 69.2 | 85.8 → 46.9 s | 0.0881% | 0.0268% | 0.243 → 0.243 (-0.2%) |
| `2k × 1` | 2,709.3 | 8,221.6 | **3.035×** | 58.0 → 50.6 | 42.1 → 37.9 s | 0.0949% | 0.0033% | 0.425 → 0.411 (-3.3%) |
| `2k × 16` | 3,821.5 | 12,429.3 | **3.252×** | 189.0 → 69.7 | 81.3 → 48.0 s | 0.0372% | 0.0754% | 0.214 → 0.259 (+21.2%) |
| `4k × 1` | 3,895.4 | 10,111.0 | **2.596×** | 66.7 → 51.8 | 43.5 → 37.9 s | 0.1259% | 0.0115% | 0.264 → 0.256 (-2.9%) |
| `4k × 12` | 3,897.7 | 12,126.3 | **3.111×** | 258.9 → 80.1 | 101.8 → 55.2 s | 0.0053% | 0.0344% | 0.203 → 0.202 (-0.5%) |
| `8k × 1` | 3,934.8 | 11,039.5 | **2.806×** | 84.2 → 54.3 | 47.9 → 39.7 s | 0.1088% | 0.0070% | 0.196 → 0.196 (+0.0%) |
| `8k × 6` | 3,922.0 | 11,899.8 | **3.034×** | 258.9 → 80.2 | 101.0 → 55.3 s | 0.0333% | 0.0058% | 0.216 → 0.213 (-1.6%) |
| `16k × 1` | 3,707.6 | 11,501.5 | **3.102×** | 119.1 → 59.4 | 59.3 → 43.3 s | 0.1809% | 0.0097% | 0.208 → 0.209 (+0.7%) |
| `16k × 3` | 3,697.6 | 11,697.7 | **3.164×** | 258.9 → 80.2 | 104.1 → 55.0 s | 0.0350% | 0.0168% | 0.241 → 0.237 (-1.9%) |
| `32k × 1` | 3,235.6 | 11,388.5 | **3.520×** | 189.0 → 69.6 | 88.3 → 48.5 s | 0.0602% | 0.0127% | 0.238 → 0.242 (+1.7%) |
| **Geomean (11/11)** | **3,299.1** | **10,618.4** | **3.219×** | **up to -178.8 GiB** | **1.50× faster** | **max 0.2381%** | **max 0.1187%** | **240/240 grads** |

### Extended Verification (200-Step Parity, Packed Edge Case, & H200 Hopper Portability)

- **200-step loss & 240-LoRA weight parity on 1× B200 (crossing CUDA Graph capture at step 3, identical batches):**
  - `2048×8` (largest 2k batch fitting `base` on 180 GiB B200 — `base` OOMs at `2048×16` while `head` runs cleanly at `69.68 GiB` / `11,830 tok/s`, saving `>110 GiB` VRAM): mean loss Δ across all 200 steps = **`0.088%`** (`median 0.075%`, `max 0.332%`, step-200 `0.149%`), `W_t` global cosine **`0.9913`** at step 200 (`ΔW_t` cosine `0.938` at step 10 → `0.849` at step 200). *VRAM accounting note:* post-CG-replay step-end static allocated reads `49.24 GiB` after `efficiency.py` resets `max_memory_allocated()` each step (excluding the private CUDA Graph pool); true official `compare.py` 16k-token peak allocated is **`59.4 GiB`** vs `119.1 GiB` base (**`-59.7 GiB` / `-50.1%`**), and peak 48k-token savings is **`-178.8 GiB`** (`258.9 → 80.1 GiB` at `4096×12`).
  - `1024×1`: mean loss Δ across all 200 steps = **`0.336%`** (`median 0.219%`, step-200 `0.248%`), `W_t` global cosine **`0.9901`** at step 200.
- **GPU multi-doc packed `cu_seq_lens` fallback:** PASS — CUDA Graph stayed disabled across all 5 packed steps past the step-3 capture threshold, `240/240` finite LoRA grads on every step, and `doc_b_max_abs_diff(A1 vs A2) = 0.0` (exact document isolation).
- **NVIDIA H200 Hopper (`hopper-1.3.0`, SM 9.0) portability:**
  - `1024×1`: `1,148.4 → 3,595.0 tok/s/GPU` (**`3.131×` / `+213.1%`**), VRAM `-3.59 GiB`, `step1_loss` Δ `+0.116%`, `loss_mean` Δ `+0.030%`, `240/240` grads, CUDA Graph active.
  - `4096×1`: `2,679.6 → 5,449.6 tok/s/GPU` (**`2.034×` / `+103.4%`**), VRAM `-14.64 GiB`, `step1_loss` Δ `-0.068%`, `loss_mean` Δ `-0.008%`, `240/240` grads, CUDA Graph active (40 sliding layers on Triton `near_relative_attention`; 8 full layers fell back cleanly to FlexAttention where FA4 is absent).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA B300 GPU on one node (~1–2 minutes per point; full 12-point `--repeats 3` sweep takes ~4.1 hours).

## What it builds on (prior art & modularity)

- **Base runtime & prior art:** Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), bundled Triton 3.6, and **FlashAttention-4** CuTe DSL (`flash_attn.cute`, used for the far-causal branch of Split-FA4). The chunked linear cross-entropy design follows the prior art of **Liger Kernel FLCE**, extended here to fuse Inkling 2's logit softcapping and inline masked token accuracy/entropy without materializing logits.
- **Cross-family modularity:** The general fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), `addmm` / horizontally packed LoRA (`fast_lora.py`), and single-GPU static CUDA Graph (`cudagraph_step.py`) utilities transfer directly to our separate dense 30B `opt-meta` submission (`meta-models/Muse-Glimmer-30B`, `1.6316×` geomean on 1× B200).

## Platforms used

- **Modal (`partner_tracks: [modal]`, `1× NVIDIA B200` serverless):** Used `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with a persistent `modal.Volume("halo-inkling-cache", version=2)` caching `HF_HOME`, `TRITON_CACHE_DIR`, and `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` (~2.5 GPU-hours across ~15 runs, ~$16 Modal compute) for iterative M1–M4 kernel development, all 9 GPU kernel unit test suites, side-by-side B200 base vs v1 vs v2 benchmarks, short-input fuzzing, and full-model FP32 ground-truth gradient parity. Portable verification harness: `competition/modal_verify_inkling.py`.
- **Nebius Cloud (`1× NVIDIA B300 SXM6 270 GiB`):** Official 12-point `--repeats 3` `compare.py run` benchmark verification (~4.08 hours) and GPU kernel/parity test suites.
- **Nebius Cloud (`1× NVIDIA B200 180 GiB` & `1× NVIDIA H200 141 GiB`):** Extended 200-step parity, `2048×16` fit check, multi-doc packed isolation, and H200 Hopper portability (`hopper-1.3.0`, ~30 min total).
- **Hugging Face Hub:** Reference model/dataset pulls (`thinkingmachines/Inkling-2-Mini`, `HuggingFaceH4/ultrachat_200k`).
- **Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `:hopper-1.3.0`): Training framework and reference comparison harness.

## Limits

- Fused linear-CE activates only on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); eval or logit-reading callers run the standard head + fused `token_metrics` kernel.
- Split-FA4 activates for unpadded single-document full-attention layers (`seq_len > 1024`) when `flash_attn.cute` is available (Blackwell SM100/SM103); padded, packed multi-doc, or Hopper runs fall back to the Triton near-window kernel or FlexAttention.
- Fast `addmm` LoRA and horizontal base fusion require single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `dropout=0` and no hooks/DTensors, falling back to standard PEFT otherwise.
- Static-shape CUDA Graphs require single-GPU SFT (`world_size == 1`, no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, zero dropout, unpadded single-doc inputs, fused head active, and `B * S <= 16384` (`HALO_SFT_CUDAGRAPH=0` disables; capture failures fall back to eager).
- Triton kernels run on CUDA for `fp16`/`bf16`/`fp32` (`L2Clip` falls back to eager for `head_dim > 256`; softcapped SwiGLU respects `HALO_FUSED_GLU`); CPU and `fp64` run exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
