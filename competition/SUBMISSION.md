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

This submission builds an end-to-end Blackwell Triton, Split-FA4, fused-head, fused-LoRA, and static CUDA Graph stack tailored for Inkling 2 / Inkling-2-Mini SFT without altering any training semantics, model architecture, or optimizer updates:

1. **Fused chunked softcapped linear-CE head + checkpointed `message_input` (`halo/kernels/softcap_linear_ce.py`, `halo/models/families/inkling2.py`, `halo/trainers/sft.py`).** Eliminates the materialized `[B, S, V]` (`V = 200,064`) fp32 logits, softcap `tanh` save, and separate token-metrics pass by chunking `lm_head` (`chunk_size = 2048`), running a single-pass Triton kernel for softcap (`tanh(x / c) * c`) + cross-entropy + exact first-index `argmax` accuracy + shift-invariant online-softmax Shannon entropy, and overwriting the chunk buffer in place with `d_raw` for immediate `d_h = d_raw @ W`. Checkpoints `message_input` projections across the looped trunk, slashing peak allocated VRAM by up to **-178.8 GiB (-69.1%)** (`258.9 → 80.1 GiB` at `4k×12`).
2. **Blackwell Triton BSHD near-1024 + Split-FA4 Inkling 2 attention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`).** Replaces the per-row FlexAttention loop and dense `[B, H, S, 1024]` relative-bias materialization with:
   - Batched `B * H` BSHD Triton near-window (`0 <= q - k < 1024`) FlashAttention with reversed-distance indexing (`dist_rev = (k - q) + (extent - 1)`) for unit `+1` contiguity along `k` (128-bit vectorized loads/stores on SM100/SM103), chunked compact relative bias (`rel_states @ proj.flip(-1)` computed per chunk and freed immediately), and fused per-query attention sinks.
   - Split-FA4 full attention for unpadded full-attention layers (`S > 1024`), offloading zero-bias far causal keys (`k <= q - 1024`) to Blackwell CuTe DSL FA4 (`flash_attn.cute.flash_attn_func(..., causal=True, return_lse=True)`) and merging with exact online-LSE forward + analytical backward feeding `dlse` into both branches.
3. **Fused Inkling 2 convolutions, MessageGate, `addmm` LoRA + horizontal base fusion, and MoE router (`halo/kernels/inkling2_convs.py`, `halo/kernels/fast_lora.py`, `halo/kernels/inkling2_router.py`, `halo/kernels/inkling2_norms.py`, `halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`).**
   - Fused Triton depthwise causal short convolutions and dynamic gated short convolutions (`ShortConv`, `DynamicShortConv`).
   - Fast vanilla LoRA `addmm` path eliminating PEFT's per-layer fp32 activation upcast/residual copies plus 4-way (`q, gate, rel, sink`) and 6-way (`q, gate, rel, sink, k, v`) horizontal frozen-base GEMM fusion sharing a single read of `hidden_states` (aliasing original frozen parameter storage to avoid duplicating weights).
   - Single-kernel fused MoE router (`sigmoid + bias + top-k + renormalize + scale`) with sparse backward, plus load-time warm-up of all Triton/FA4 kernels.
4. **Fused Triton SwiGLU, attention residuals, norms/clips/gates, and masked SFT token metrics (`halo/kernels/fused_glu.py`, `halo/kernels/attention_residual.py`, `halo/kernels/inkling2_norms.py`, `halo/kernels/token_metrics.py`).**
   - Packed softcapped SwiGLU (`GluCombine.softcapped_silu`) in `EPInkling2MoELayer` / `EPInkling2LoopMoELayer`.
   - Zero-cat `BlockAttentionResidual` and `MessageAttentionResidual` skipping frozen query-gradient reductions in LoRA SFT.
   - `F.rms_norm` for `Inkling2*RMSNorm`/`UnweightedRMSNorm`, unified `L2Clip`/`ScaledL2Clip`/`LogScaledL2Clip`, fused `GatedOutputProjection` sigmoid gate, fused `Inkling2LoopMessageGate` dual RMSNorm+concat and tanh blend, and single-pass masked SFT token metrics when logits are materialized.
5. **Static-shape single-GPU SFT CUDA Graph capture (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`, `halo/trainers/distributed_trainer.py`).** Captures and replays `forward + loss + backward` on repeated static shapes with `B * S <= 16384` (strictly gated on single-GPU, `grad_accum=1`, zero dropout, unpadded single-doc inputs, and fused head active; `HALO_SFT_CUDAGRAPH=0` disables it), eliminating the ~300–670 ms Python dispatch floor on small/medium batches (`1k×1`: **4.222×** speedup) while keeping gradient checkpointing, loss/metrics, gradient clipping, and exact `240/240` optimizer steps intact.

## Result

Measured on 1× NVIDIA B300 SXM6 (270 GiB) inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` via:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Full unmodified `compare.py` artifact in `competition/artifacts/inkling2-mini-sft-lora-1gpu.json` (`head_commit: 4c7f70519765f56bcfbed4876cbe38f0c10584a9`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`):

- **Geometric mean throughput across all 11 unique points (12 required row entries):** **`3,299.1` → `10,618.4 tokens/s/GPU` (`3.2186×` / `+221.86%`)**, with **11/11 points outside noise**, **all 7/7 checks passing on every repeat** (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and **`240/240` exact LoRA optimizer updates matching base** on every point.
- **Peak speedup & peak throughput:** **`4.222×` (`+322.2%`)** at `seq 1k, batch 1` (`1,382.8 → 5,838.2 tok/s/GPU`), **`3.881×` (`+288.1%`)** at `seq 1k, batch 32` (**`13,141.1 tok/s/GPU`**), and **`3.520×` (`+252.0%`)** at `seq 32k, batch 1` (`3,235.6 → 11,388.5 tok/s/GPU`).
- **Peak VRAM savings:** Up to **`-178.8 GiB` (`-69.1%`)** lower peak allocated memory (`258.9 → 80.1 GiB` at `4k×12`, `258.9 → 80.2 GiB` at `8k×6` and `16k×3`; `189.0 → 69.2–69.7 GiB` at `1k×32`, `2k×16`, `32k×1`). Peak allocated **and** peak reserved VRAM are strictly lower than base on all 11/11 points.
- **Numerical parity:** Maximum `step1_loss` relative diff across all 11 points is **`0.238%`** (budget `< 1.0%`); maximum `loss_mean` relative diff (steps 2–25) is **`0.119%`** (budget `< 0.5%`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Alloc GiB (Base → Head, Δ) | Resv GiB (Base → Head) | `step1_loss` Δ | `loss_mean` Δ | Grads Stepped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | 1,382.8 | 5,838.2 | **4.222×** (+322.2%) | 53.6 → 49.9 (-3.6) | 54.4 → 51.2 | 0.238% | 0.119% | 240/240 |
| `seq 1k, batch 32` | 3,385.9 | 13,141.1 | **3.881×** (+288.1%) | 189.0 → 69.2 (-119.8) | 202.9 → 70.4 | 0.088% | 0.027% | 240/240 |
| `seq 2k, batch 1` | 2,709.3 | 8,221.6 | **3.035×** (+203.5%) | 58.0 → 50.6 (-7.3) | 58.9 → 52.9 | 0.095% | 0.003% | 240/240 |
| `seq 2k, batch 16` | 3,821.5 | 12,429.3 | **3.252×** (+225.2%) | 189.0 → 69.7 (-119.4) | 202.7 → 70.6 | 0.037% | 0.075% | 240/240 |
| `seq 4k, batch 1` | 3,895.4 | 10,111.0 | **2.596×** (+159.6%) | 66.7 → 51.8 (-14.9) | 68.5 → 54.9 | 0.126% | 0.012% | 240/240 |
| `seq 4k, batch 12` | 3,897.7 | 12,126.3 | **3.111×** (+211.1%) | 258.9 → 80.1 (-178.8) | 261.3 → 81.1 | 0.005% | 0.034% | 240/240 |
| `seq 8k, batch 1` | 3,934.8 | 11,039.5 | **2.806×** (+180.6%) | 84.2 → 54.3 (-29.8) | 87.7 → 60.4 | 0.109% | 0.007% | 240/240 |
| `seq 8k, batch 6` | 3,922.0 | 11,899.8 | **3.034×** (+203.4%) | 258.9 → 80.2 (-178.7) | 261.4 → 81.2 | 0.033% | 0.006% | 240/240 |
| `seq 16k, batch 1` | 3,707.6 | 11,501.5 | **3.102×** (+210.2%) | 119.1 → 59.4 (-59.7) | 126.0 → 70.6 | 0.181% | 0.010% | 240/240 |
| `seq 16k, batch 3` | 3,697.6 | 11,697.7 | **3.164×** (+216.4%) | 258.9 → 80.2 (-178.7) | 261.3 → 81.2 | 0.035% | 0.017% | 240/240 |
| `seq 32k, batch 1` | 3,235.6 | 11,388.5 | **3.520×** (+252.0%) | 189.0 → 69.6 (-119.4) | 202.9 → 70.6 | 0.060% | 0.013% | 240/240 |
| **Geomean (11/11)** | **3,299.1** | **10,618.4** | **3.219× (+221.9%)** | **up to -178.8 GiB** | **all < base** | **max 0.238%** | **max 0.119%** | **240/240** |

Also verified on 1× NVIDIA B300 with **118 CPU unit tests** (including `TRITON_INTERPRET=1` and CUDA Graph eligibility tests) and **7 GPU kernel/parity test suites** (`test_attention_residual.py`, `test_fused_glu.py`, `test_inkling2_attention.py`, `test_inkling2_m3_kernels.py`, `test_inkling2_norms.py`, `test_softcap_linear_ce.py`, `test_token_metrics.py`), all passing.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× B300 GPU on one node (~1–2 minutes per point; full 12-point `compare.py run` sweep with 3 repeats takes ~4.1 hours).

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and the container's bundled FlashAttention-4 CuTe DSL (`flash_attn.cute`) and Triton 3.6.

## Limits

- The fused chunked linear-CE head activates on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); eval or callers requesting materialized logits run the standard head + fused `token_metrics` kernel.
- Split-FA4 full attention activates for unpadded single-document full-attention layers (`seq_len > 1024`) when `flash_attn.cute` is available (Blackwell SM100/SM103); padded/packed/Hopper runs fall back cleanly to the Triton near-window or FlexAttention path.
- Fast `addmm` LoRA and horizontal base fusion activate for single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `dropout=0` and no hooks/DTensors, falling back seamlessly to standard PEFT otherwise.
- Static-shape CUDA Graph capture activates on single-GPU SFT with `gradient_accumulation_steps=1`, zero dropout, unpadded single-document inputs, fused head active, and `B * S <= 16384` (disable via `HALO_SFT_CUDAGRAPH=0`; capture errors fall back cleanly to eager).
- All Triton kernels run on CUDA for `fp16`/`bf16`/`fp32` (`L2Clip` falls back to eager for `head_dim > 256`; softcapped SwiGLU respects `HALO_FUSED_GLU`); CPU and `fp64` fall back to exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
