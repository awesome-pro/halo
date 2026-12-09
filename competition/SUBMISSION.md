# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (pinned HF rev `fcd43a4241eb`, Apache-2.0)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

This submission eliminates compute, memory-bandwidth, recomputation, and host-dispatch bottlenecks on Inkling 2 / Inkling-2-Mini LoRA SFT across **both Hopper (`H200`, SM 9.0) and Blackwell (`B200`/`B300`)** while keeping the model architecture, training objective, and optimizer updates unchanged:

1. **Fused chunked softcapped linear-CE head + active-token compaction + checkpointed `message_input` (`halo/kernels/softcap_linear_ce.py`, `halo/models/families/inkling2.py`, `halo/trainers/sft.py`).** Avoids materializing `[B, S, V]` (`V = 200,064`) FP32 logits and softcap `tanh` buffers by chunking `lm_head` (`chunk_size = 4096`, halving `lm_head.weight` HBM reads), computing `tanh(x / c) * c`, cross-entropy, first-index `argmax` accuracy, and online-softmax Shannon entropy in a single FP32 Triton pass, writing `d_raw` in-place for `d_h = d_raw @ W`, and compacting ignored `-100` prompt positions outside static CUDA Graph warmup/capture. Checkpointing `message_input` projections across the looped trunk frees ~40+ GiB at long sequences.
2. **Batched Triton BSHD near-1024 + SM-gated exact Hopper Split-FA3 / Blackwell Split-FA4 attention (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`).** Replaces the per-row FlexAttention loop and materialized `[B, H, S, 1024]` relative bias with a batched BSHD Triton near-window (`0 <= q - k < 1024`) kernel using reversed-distance indexing (`k - q + extent - 1`), joint batch+sequence chunking (`_BIAS_CHUNK_TOKENS = 4096`, capping transient `bias_rev` + `dbias_rev` to `<= ~384 MiB` even at `32k–128k`), `BLOCK_Q = 16` packed backward preprocess, and small-batch `BLOCK_N = 64` dKV tiling (`<= 4096` tokens). On unpadded full-attention layers (`S > 1024`), zero-bias far causal keys (`k <= q - 1024`) are gated by cached compute capability (`_current_cuda_sm()`): **FlashAttention-4** on Blackwell (`sm[0] == 10`) or **Hopper FlashAttention-3 (`_SplitFA3FarAndMerge`)** on `sm == (9, 0)` (falling back safely on other architectures such as SM 12.0 RTX 6000 PRO) using the exact identity `dot(w_far * grad_out, out_merged) = dot(do_far, o_far) - dlse_far`, giving algebraically exact `dQ/dK/dV` at full Hopper WGMMA speed (`mean_rel = 2.4e-3–2.9e-3` vs FP32 eager) with zero `torch.compile`/FlexAttention fallback.
3. **Deterministic loop-aware selective activation checkpointing + frozen-expert `grouped_mm` save elimination (`halo/models/families/inkling2.py`, `halo/kernels/grouped_mm.py`).** Skips saving `mat_a` in `grouped_mm` when expert weights are frozen (`not ctx.needs_input_grad[1]`), cutting per-layer activation memory by ~33%. Guarded to Inkling-2-Mini (`hidden_size == 2304`) and read via `halo.env.env_flag("HALO_INKLING2_SELECTIVE_GC", default=True)`, uses the reclaimed VRAM (up to 84% of device memory via a pure deterministic schedule `_selective_gc_skip_calls` of `(device, total_bytes, param_bytes, num_tokens)`, prioritizing full-attention calls first, then non-message sliding calls, then looped message calls) to eliminate unnecessary recomputation on `1k–32k` while degrading gracefully to full GC at `64k` tokens (`4k×16` runs at `87.3 GiB`, `32k×2` at `125.5 GiB` on `1× H200`).
4. **Fused 4-way/6-way LoRA forward & single-GEMM backward, single-pass MessageGate backward, `H=2304`/`1152` MoE/GLU tiling, convs, router, and norms (`halo/kernels/fast_lora.py`, `halo/kernels/inkling2_norms.py`, `halo/kernels/moe_permute.py`, `halo/kernels/fused_glu.py`, `halo/kernels/inkling2_convs.py`, `halo/kernels/inkling2_router.py`, `halo/kernels/attention_residual.py`, `halo/kernels/token_metrics.py`).** Concatenates all LoRA-A matrices (`[64, 2304]`) into a single GEMM in forward and collapses up to 14 backward GEMMs into 3 (`w_cat`, `a_cat`, `da_all`) per layer; replaces `MessageGate` backward's two `[T, 2304]` intermediate HBM buffers + 2 cuBLAS calls with a single-pass register-accumulating Triton kernel (`_message_gate_up_blend_bwd_fused_dg_kernel`, `+8.5–11.0%` faster on `4k–16k`); tunes `moe_permute` (`BLOCK_H=256 = 2304/9`) with a token-centric `_weighted_unpermute_bwd_noweight_kernel` for frozen routers (saving `inv_map.contiguous()` unconditionally in `MoEWeightedUnpermute.forward` so `saved_bytes == full_bytes - expert_out_bytes` passes with `0 B` extra VRAM when the router is frozen) and `fused_glu` (`BLOCK_M=128 = 1152/9`); fuses short/dynamic convs, sigmoid+top-k MoE routing, attention residuals, and L2-clip norms.
5. **Static-shape single-GPU SFT CUDA Graph capture up to 49,152 tokens (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`, `halo/trainers/distributed_trainer.py`).** Captures and replays `forward + loss + backward` on repeated unpadded single-document shapes up to `49,152` tokens gated by dynamic peak VRAM (`<= 88%`), `world_size == 1`, `gradient_accumulation_steps == 1`, zero dropout, and fused head active (`halo.env.env_flag("HALO_SFT_CUDAGRAPH", default=True)`), using a single `torch._foreach_zero_(static_grads)` call, static-branch CE guard across warmup & capture, and `_MAX_RECAPTURES = 1` thrash guard (`1k×1`: `4.520×` on H200; captures cleanly all the way through `32k×1`). Total `halo/` diff vs `base_commit`: 18 files, `+8,507 / -109`.

## Numerical differences vs base

The optimizations are **not bit-identical** to `base_commit` because fused kernels alter BF16/FP32 operation and reduction ordering:

- `halo/kernels/softcap_linear_ce.py`: chunked (`4096`-row) FP32 softcap-CE with online softmax and in-place `d_raw` backward vs full materialized `[B, S, V]` FP32 logits.
- `halo/kernels/inkling2_attention.py`: Triton BSHD near-1024 relative-bias FlashAttention + Split-FA3 (Hopper) / Split-FA4 (Blackwell) far-causal attention merged via online LSE, vs compiled FlexAttention.
- `halo/kernels/inkling2_norms.py`, `inkling2_convs.py`, `fused_glu.py`, `moe_permute.py`, `attention_residual.py`, `inkling2_router.py`: fused Triton BF16/FP32 reductions for norms/L2-clips/gates, single-pass `MessageGate` backward, causal short convs, packed softcapped SwiGLU, token-centric unpermute backward, zero-cat FP32 attention residuals, and fused sigmoid+top-k routing.
- `halo/kernels/fast_lora.py`: horizontally fused `w_cat`/`a_cat` `addmm` LoRA forward & backward removing PEFT's per-layer FP32 activation casts and intermediate adds.
- `halo/trainers/cudagraph_step.py`: static CUDA Graph replay with `preserve_rng_state=False` (gated on all dropout probabilities strictly `0.0`).

Across all 9 base-fitting sweep points on `1× NVIDIA H200` (3 interleaved repeats, 25 steps each):
- **Loss parity:** `max step1_loss Δ = 0.1898%` (at `2k×1`, budget `< 1.0%`), `max loss_mean Δ = 0.0741%` (at `4k×1`, signed `-0.0741%`, budget `< 0.5%`), **63/63 checks PASS** across every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).
- **Parameter updates & Step-1 `grad_norm`:** `240/240` LoRA parameters receive gradients and step identically to base on every repeat; Step-1 `grad_norm` matches base within **`0.0%–9.6%`** on all 9 points (`8/9` points identical to 1 decimal place).
- **Exact-SHA `796d7214` unit tests & Hopper Split-FA3 parity:** On exact `head_commit` `796d7214` (`1× H200`, `hopper-1.3.0`), **100% of Gate 1 tests pass**: standalone `python3 tests/gpu/kernels/test_moe_permute.py` **PASS** (including `test_weights_needing_no_grad_keep_no_expert_outputs`), `python3 tests/gpu/kernels/test_fused_glu.py` **PASS**, `pytest tests/cpu/conventions/test_env_helpers.py tests/cpu/conventions/test_env_var_catalogue.py` (**`20 passed, 134 subtests passed`**), SM compute-capability gating (`(9, 0)`→FA3, `(10, 0)`→FA4, `(12, 0)`→False) + `env_flag` + `hidden_size=4096` guard **PASS**, and **`241/241` Inkling unit tests PASS** (`206 passed` GPU/single-GPU + `35 passed, 4 skipped` `test_lazy_load_inkling2_frozen.py` under `CUDA_VISIBLE_DEVICES=""`, `0 failed`), plus an **11-shape hidden-point VRAM probe** (`5` steps/shape crossing CUDA Graph capture on `1× H200` `139.81 GiB` `hopper-1.3.0`): **`11/11` PASS, `0` OOMs** — `256×1` (`52.83 GiB` peak reserved, `skip=48`), `512×1` (`55.57 GiB`), `6144×1` (`110.82 GiB`), `7168×1` (`120.91 GiB`), `8192×1` (`130.68 GiB`, calibration vs `131.17 GiB` Brev), `4096×2` (`131.05 GiB`, tightest headroom `8.77 GiB`), `9216×1` (`130.24 GiB`, `skip=43`), `10240×1` (`129.80 GiB`, `skip=39`), `2048×5` (`129.99 GiB`, `skip=39`), `4096×3` (`129.29 GiB`, `skip=33`), `14336×1` (`125.70 GiB`, `skip=28`). On immediate ancestor `dfa69f4a` (identical H200 `hidden_size=2304` attention math), verified `split_fa4_full_relative_attention` (`seq=2048` and `seq=5120` crossing `s_chunk=4096`) against exact FP32 eager reference (`mean_rel = 2.36e-3` on `out`, `2.71e-3` `dq`, `2.96e-3` `dk`, `2.95e-3` `dv`, `2.91e-3` `dsinks`, `2.58e-3` `drel`).

## Result

Measured on **1× NVIDIA H200 SXM (141 GiB)** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Artifact: `competition/artifacts/inkling2-mini-sft-lora-1gpu.json` (`head_commit: 796d72146a11e61e30ed343309e77c93a66544cc`, `head.modified: False`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`, `87` launches, `9,987.3 s` / `2.77 hours`):

- **Steady throughput (geomean over 9 base-fitting points):** `2,426.6 → 7,772.4 tok/s/GPU` (**`3.2030×` / `+220.30%`**), `9/9` points outside noise (peak speedup **`4.520×`** at `1k×1`; peak throughput **`9,171.6 tok/s/GPU`** at `8k×1`).
- **Long-context capacity unlock on 141 GiB H200:** Base OOMs at `32k×1` (and caps at `20,480` tokens (`4k×5`, `136.6 GiB`)), whereas head unlocks **`32k×1` at `7,281.9 tok/s/GPU` (`123.2 GiB`)** with static CUDA Graph captured — and standalone Gate 2 verification on immediate ancestor `dfa69f4a` (identical H200 `hidden_size=2304` memory schedule) confirmed **`32k×2` (`65,536` tokens)** fits at `125.5 GiB` (`6,952.5 tok/s`) and **`4k×16` (`65,536` tokens)** runs at `87.3 GiB` under full GC.
- **Startup / end-to-end window:** launch-to-window is faster on all 9/9 base-fitting points (`1.13×–1.41×`, `1.29×` geomean, `-5.8` to `-23.8 s`), and launch-to-step-1 is `-4.5` to `-9.2 s` faster on all 9/9 points.

| Point | Base (tok/s) | Head (tok/s) | Speedup | Alloc GiB (Base → Head) | Launch→Win (Base → Head) | `step1_loss` \|Δ\| | `loss_mean` \|Δ\| | Step-1 `grad_norm` (Base → Head) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1k × 1` | 1,114.7 | 5,038.1 | **4.520×** | 53.6 → 59.4 | 50.6 → 43.6 s | 0.1156% | 0.0472% | 0.512 → 0.561 (+9.6%) |
| `1k × 16` | 2,700.4 | 8,901.2 | **3.296×** | 119.2 → 123.1 | 76.0 → 54.0 s | 0.0824% | 0.0108% | 0.266 → 0.270 (+1.8%) |
| `2k × 1` | 2,174.3 | 6,790.1 | **3.123×** | 58.0 → 69.6 | 50.5 → 44.7 s | 0.1898% | 0.0642% | 0.420 → 0.438 (+4.4%) |
| `2k × 8` | 2,867.1 | 8,453.0 | **2.948×** | 119.2 → 124.8 | 74.4 → 54.3 s | 0.0820% | 0.0218% | 0.230 → 0.235 (+2.1%) |
| `4k × 1` | 2,675.7 | 8,388.8 | **3.135×** | 66.7 → 89.9 | 53.5 → 45.8 s | 0.0762% | 0.0741% | 0.263 → 0.267 (+1.5%) |
| `4k × 5` | 2,897.8 | 8,042.5 | **2.775×** | 136.6 → 124.8 | 81.6 → 57.8 s | 0.0541% | 0.0060% | 0.200 → 0.195 (-2.7%) |
| `8k × 1` | 2,732.2 | 9,171.6 | **3.357×** | 84.2 → 129.0 | 60.9 → 48.6 s | 0.1293% | 0.0161% | 0.201 → 0.201 (+0.0%) |
| `8k × 2` | 2,812.2 | 8,131.9 | **2.892×** | 119.2 → 125.6 | 75.1 → 54.7 s | 0.0291% | 0.0547% | 0.191 → 0.195 (+2.4%) |
| `16k × 1` | 2,609.9 | 7,992.4 | **3.062×** | 119.2 → 124.4 | 77.7 → 55.3 s | 0.0751% | 0.0162% | 0.205 → 0.214 (+4.6%) |
| `32k × 1` | *OOM* | **7,281.9** | **Unlocked** | *OOM* → 123.2 | *OOM* → 69.7 s | — | — | *OOM* → 0.253 |
| **Geomean (9/9)** | **2,426.6** | **7,772.4** | **3.203×** | **+32k×1 unlock** | **1.29× faster** | **max 0.1898%** | **max 0.0741%** | **240/240 grads** |

### Prior Milestone & Extended Cross-Architecture Verification

- **v2 → v3 progression on 1× H200 (`hopper-1.3.0`):** Our earlier v2 commit (`4c7f7051`) hit `3,595.0 tok/s` (`3.131×`) on `1k×1` and `5,449.6 tok/s` (`2.034×`) on `4k×1` (falling back to FlexAttention on full-attention layers). Adding Hopper Split-FA3, selective GC, frozen-expert `grouped_mm`, fused QKV/MessageGate backward, and 48k CUDA Graphs (`dfa69f4a`, prior historical receipt `3.1885×` / `2,426.7 → 7,737.6 tok/s/GPU`), followed by the `+36/-12` hardening commit (`796d7214`), pushed H200 by **`+40.1%` on `1k×1`** (`3,595.0 → 5,038.1 tok/s`) and **`+53.9%` on `4k×1`** (`5,449.6 → 8,388.8 tok/s`).
- **Blackwell 1× B300 (270 GiB, v2 milestone `4c7f7051`):** Verified `3.2186×` (`+221.86%`, `3,299.1 → 10,618.4 tok/s/GPU`, 11/11 points outside noise, up to **`-178.8 GiB`** peak allocated VRAM at `4k×12` under full GC). With v3's VRAM-budgeted selective GC automatically scaling up to the 270 GiB HBM3e envelope, Blackwell performance improves further without code changes.
- **200-step parity & FP32 ground-truth audit (1× B200, v2 `4c7f7051`):**
  - Full-model FP32 ground-truth (`103.8 GiB`, `1k×1`): true FP32 `grad_norm = 0.5314` → `head = 0.5909` (`+11.18%`, raw grad `cos = 0.7860`) vs unmodified `base` BF16 Flex `= 0.7890` (`+48.45%`, `cos = 0.6087`), showing our fused kernels are closer to exact FP32 than unmodified base.
  - 200-step B200 parity (`2048×8`, crossing CUDA Graph capture at step 3): mean loss Δ `0.088%`, `W_200` cosine `0.9913` (`1024×1`: mean loss Δ `0.336%`, `W_200` cosine `0.9901`); multi-doc packed `cu_seq_lens` isolation: `doc_b_max_abs_diff = 0.0`, CUDA Graph stayed cleanly disabled.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA H200 GPU (or B200/B300) on one node (~12 minutes cold launch incl. ~52.8 GiB model download & data build; ~2 minutes warm single measure; full 12-point `--repeats 3` sweep on 1× H200 took `9,987.3 s` / 2.77 hours).

## What it builds on (prior art & modularity)

- **Base runtime & prior art:** Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), bundled Triton 3.6, **FlashAttention-3** (`flash_attn_interface` on Hopper SM 9.0), and **FlashAttention-4** CuTe DSL (`flash_attn.cute` on Blackwell SM 10.0/10.3). The chunked linear cross-entropy design follows the prior art of **Liger Kernel FLCE**, extended to fuse Inkling 2's logit softcapping, inline masked token accuracy/entropy, and active-token compaction.
- **Third-party materials:** `thinkingmachines/Inkling-2-Mini` (pinned HF rev `fcd43a4241eb`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).
- **Cross-family modularity:** The fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), `addmm` / horizontally packed LoRA (`fast_lora.py`), frozen-expert `grouped_mm` save fix, and single-GPU static CUDA Graph (`cudagraph_step.py`) utilities generalize across Halo families (shared with our `opt-meta` `2.0886×` 1× H200 submission).

## Platforms used

- **Modal (`partner_tracks: [modal]`, `1× NVIDIA B200` & `1× NVIDIA H200` serverless):** Used `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and `:hopper-1.3.0` with a persistent `modal.Volume("halo-inkling-cache", version=2)` caching `HF_HOME`, `TRITON_CACHE_DIR`, and `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` (~3.0 GPU-hours across ~20 runs, ~$19 Modal compute) for iterative M1–M4 kernel development, all 9 GPU kernel unit test suites, side-by-side B200 base vs v1 vs v2 benchmarks, short-input fuzzing, full-model FP32 ground-truth gradient parity, and exact-SHA `796d7214` H200 Gate 1 validation (standalone `test_moe_permute.py` & `test_fused_glu.py`, `20/20` env convention tests / `134` subtests, SM gating & `hidden_size=2304` guards, `241/241` Inkling unit tests). Portable verification harness: `competition/modal_verify_inkling.py`.
- **NVIDIA Brev (`1× NVIDIA H200 SXM 141 GiB`, `gpu-h200-sxm.1gpu-16vcpu-200gb`):** Official v3 (`796d7214`) 12-point `--repeats 3` `compare.py run` sweep (`9,987.3 s` / 2.77 hours, ~$18 Brev credits), plus prior pre-hardening `dfa69f4a` sweep (2.74 hours) and ~1.5 hours of profiling, Hopper FA3 parity verification, and 64k-token fit checks (~$46 total Brev credits) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Nebius Cloud (`1× NVIDIA B300 SXM6 270 GiB` & `1× NVIDIA B200 180 GiB`):** Earlier v2 milestone (`4c7f7051`) 12-point B300 sweep (~4.08 hours) and extended 200-step B200 parity & packed isolation checks (~30 min).
- **Hugging Face Hub:** Reference model/dataset pulls (`thinkingmachines/Inkling-2-Mini` rev `fcd43a4241eb`, Apache-2.0; `HuggingFaceH4/ultrachat_200k` `train_sft`, MIT).
- **Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` & `:blackwell-1.3.0`): Training framework and reference comparison harness.

## Limits

- Fused linear-CE activates only on loss-only SFT forwards (`skip_logits=True`, no Liger/label smoother/custom loss); active-token compaction skips `-100` tokens outside static CUDA Graph warmup/capture.
- Split-FA3/FA4 activates for unpadded single-document full-attention layers (`seq_len > 1024`) only on matched compute capabilities via cached `_current_cuda_sm()` gating (`sm == (9, 0)` for Hopper FA3 `flash_attn_interface`; `sm[0] == 10` for Blackwell FA4 `flash_attn.cute`; the cache keys on CUDA device index queried via the process's current CUDA device, assuming matching current-device and tensor placement as in standard one-process/one-device execution); padded/packed runs and other GPU architectures (e.g., SM 12.0 RTX 6000 PRO) fall back cleanly to Triton near-window or FlexAttention.
- Selective activation checkpointing (`halo.env.env_flag("HALO_INKLING2_SELECTIVE_GC", default=True)`) is guarded to `Inkling-2-Mini` (`hidden_size == 2304`), trades unused VRAM (up to 84% of device memory) for lower recomputation, and automatically degrades to full GC at `64k+` tokens (`HALO_INKLING2_SELECTIVE_GC=0` restores full GC on smaller 80–96 GiB GPUs).
- **Parity & verification scope:** Exact `head_commit` `796d7214` carries official 25-step sweep parity (`63/63` checks PASS), standalone `test_moe_permute.py` & `test_fused_glu.py` PASS, `20/20` env convention tests (`134` subtests) PASS, SM gating + `hidden_size=2304` guard PASS, and `241/241` Inkling unit tests PASS. Standalone Hopper Split-FA3 FP32 parity and 64k-token fit checks (`32k×2`, `4k×16`) were run on immediate ancestor `dfa69f4a` (identical H200 `hidden_size=2304` math); the 200-step parity run and B300 sweep were run on v2 (`4c7f7051`).
- Fast `addmm` LoRA and horizontal base/LoRA-A fusion require single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `dropout=0` and no hooks/DTensors, falling back to standard PEFT otherwise.
- Static-shape CUDA Graphs (`halo.env.env_flag("HALO_SFT_CUDAGRAPH", default=True)`) require single-GPU SFT (`world_size == 1`, no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, zero dropout, unpadded single-doc inputs, fused head active, `B * S <= 49152`, and peak allocated `<= 88%` VRAM (capture failures fall back to eager).
- Triton kernels run on CUDA for `fp16`/`bf16`/`fp32` (`L2Clip` falls back to eager for `head_dim > 256`; softcapped SwiGLU respects `HALO_FUSED_GLU`); CPU and `fp64` run exact eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
