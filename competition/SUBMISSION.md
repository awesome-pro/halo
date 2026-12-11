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

This submission targets the main compute, memory-bandwidth, recomputation, and launch-overhead costs in Inkling-2-Mini LoRA SFT on both Hopper (`H200`, SM 9.0) and Blackwell (`B200`/`B300`). The model architecture, loss objective, and optimizer updates stay the same. Total `halo/` diff vs `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) is 18 files, `+8,507 / -109`, including a `+36 / -12` hardening pass in `796d7214` (unconditional `inv_map.contiguous()` in `MoEWeightedUnpermute.forward`, cached SM gating, `halo.env.env_flag`, and the `hidden_size == 2304` guard for selective checkpointing).

1. **Fused chunked softcapped linear-CE and checkpointed `message_input`** (`halo/kernels/softcap_linear_ce.py`, `halo/models/families/inkling2.py`, `halo/trainers/sft.py`). Instead of materializing `[B, S, V]` (`V = 201,024`) FP32 logits and `tanh` buffers, `lm_head` runs in `4096`-row tiles, halving `lm_head.weight` HBM reads. A single FP32 Triton pass computes `tanh(x / c) * c`, cross-entropy, first-index `argmax` accuracy, and online-softmax Shannon entropy, writing `d_raw` in place for `d_h = d_raw @ W`. Outside static CUDA Graph warmup and capture, ignored `-100` prompt positions are compacted out before the head. Checkpointing `message_input` projections across the looped trunk saves ~40+ GiB at long sequences.
2. **Batched Triton near-1024 attention with SM-gated Split-FA3 / Split-FA4** (`halo/kernels/inkling2_attention.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/families/inkling2.py`). The per-row FlexAttention loop and materialized `[B, H, S, 1024]` relative bias are replaced by a batched BSHD Triton near-window kernel (`0 <= q - k < 1024`) with reversed-distance indexing (`k - q + extent - 1`). Joint batch-and-sequence chunking (`_BIAS_CHUNK_TOKENS = 4096`) caps transient `bias_rev` and `dbias_rev` buffers to `<= ~384 MiB` even at `32k–128k`. Backward uses a packed `BLOCK_Q = 16` preprocess pass and `BLOCK_N = 64` dKV tiling for `<= 4096` tokens. On unpadded full-attention layers (`S > 1024`), zero-bias far causal keys (`k <= q - 1024`) dispatch via cached `_current_cuda_sm()` gating: FlashAttention-4 on Blackwell (`sm[0] == 10`) or Hopper FlashAttention-3 (`_SplitFA3FarAndMerge`) on `sm == (9, 0)`, falling back on other GPUs such as SM 12.0 RTX 6000 PRO. On Hopper, passing scaled outputs gives `dot(w_far * grad_out, out_merged) = dot(do_far, o_far) - dlse_far`, producing exact `dQ/dK/dV` at Hopper WGMMA speed without FlexAttention or `torch.compile`.
3. **Selective activation checkpointing and frozen-expert `grouped_mm`** (`halo/models/families/inkling2.py`, `halo/kernels/grouped_mm.py`). When expert weights are frozen (`not ctx.needs_input_grad[1]`), `grouped_mm` skips saving `mat_a`, cutting per-layer activation memory by ~33%. On Inkling-2-Mini (`hidden_size == 2304`), `halo.env.env_flag("HALO_INKLING2_SELECTIVE_GC", default=True)` spends the spare VRAM up to 84% of device memory using a deterministic schedule (`_selective_gc_skip_calls` keyed on `(device, total_bytes, param_bytes, num_tokens)`). It skips checkpointing on full-attention calls first, then non-message sliding calls, then looped message calls across `1k–32k`, and falls back to full GC at `64k` tokens.
4. **Fused LoRA, single-pass `MessageGate` backward, and `H=2304`/`1152` sublayers** (`halo/kernels/fast_lora.py`, `halo/kernels/inkling2_norms.py`, `halo/kernels/moe_permute.py`, `halo/kernels/fused_glu.py`, `halo/kernels/inkling2_convs.py`, `halo/kernels/inkling2_router.py`, `halo/kernels/attention_residual.py`, `halo/kernels/token_metrics.py`). Forward concatenates 4-way/6-way LoRA-A matrices (`[64, 2304]`) into one GEMM, and backward folds up to 14 GEMMs into 3 (`w_cat`, `a_cat`, `da_all`) per layer. `_message_gate_up_blend_bwd_fused_dg_kernel` replaces two `[T, 2304]` HBM buffers and 2 cuBLAS calls in `MessageGate` backward with a single register-accumulating Triton pass (`+8.5–11.0%` faster on `4k–16k`). `moe_permute` uses `BLOCK_H=256 = 2304/9` and a token-centric `_weighted_unpermute_bwd_noweight_kernel` for frozen routers; saving `inv_map.contiguous()` unconditionally in `MoEWeightedUnpermute.forward` keeps `saved_bytes == full_bytes - expert_out_bytes` with `0 B` extra VRAM. `fused_glu` uses `BLOCK_M=128 = 1152/9`, paired with fused short/dynamic convs, sigmoid+top-k routing, attention residuals, and L2-clip norms.
5. **Static single-GPU SFT CUDA Graphs up to 49,152 tokens** (`halo/trainers/cudagraph_step.py`, `halo/trainers/sft.py`, `halo/trainers/distributed_trainer.py`). Controlled by `halo.env.env_flag("HALO_SFT_CUDAGRAPH", default=True)`, this captures and replays `forward + loss + backward` on repeated unpadded single-document shapes through `32k×1`. It uses a single `torch._foreach_zero_(static_grads)` reset, a static-branch CE guard during warmup and capture, and `_MAX_RECAPTURES = 1` to avoid recapture thrashing.

## Numerical differences vs base

Outputs are **not bit-identical** to `base_commit` because fused kernels change BF16/FP32 operation and reduction ordering:

- `halo/kernels/softcap_linear_ce.py`: `4096`-row FP32 softcap-CE with online softmax and in-place `d_raw` backward instead of full `[B, S, V]` FP32 logits.
- `halo/kernels/inkling2_attention.py`: Triton BSHD near-1024 relative-bias FlashAttention plus Split-FA3 (Hopper) or Split-FA4 (Blackwell) far-causal attention merged via online LSE, instead of compiled FlexAttention.
- `halo/kernels/inkling2_norms.py`, `inkling2_convs.py`, `fused_glu.py`, `moe_permute.py`, `attention_residual.py`, `inkling2_router.py`: fused Triton BF16/FP32 reductions for norms, L2-clips, gates, single-pass `MessageGate` backward, causal short convs, packed softcapped SwiGLU, token-centric unpermute backward, zero-cat FP32 attention residuals, and sigmoid+top-k routing.
- `halo/kernels/fast_lora.py`: horizontally fused `w_cat`/`a_cat` `addmm` LoRA forward and backward, skipping PEFT's per-layer FP32 activation casts and intermediate adds.
- `halo/trainers/cudagraph_step.py`: static CUDA Graph replay with `preserve_rng_state=False`, gated on all dropout probabilities being `0.0`.

Across all 9 base-fitting sweep points on `1× NVIDIA H200` (3 interleaved repeats, 25 steps each), all **63/63** checks pass (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`). Worst-case `step1_loss` Δ is `0.1898%` at `2k×1` (budget `< 1.0%`), and worst-case `loss_mean` Δ is `0.0741%` signed `-0.0741%` at `4k×1` (budget `< 0.5%`). All `240/240` LoRA parameters receive gradients and step identically to base on every repeat. Step-1 `grad_norm` stays within `0.0%–9.6%` of base across all 9 points, with `8/9` identical to 1 decimal place.

## Result

Measured on **1× NVIDIA H200 SXM (141 GiB)** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3
```

Receipt: `competition/artifacts/inkling2-mini-sft-lora-1gpu.json` (`head_commit: 796d72146a11e61e30ed343309e77c93a66544cc`, `head.modified: False`, `kit_modified: False`, `points_complete: True`, `verdict.pass: True`, `87` launches, `9,987.3 s` / `2.77 hours`).

Across the 9 points that fit on base, steady throughput rises from `2,426.6` to `7,772.4 tok/s/GPU` (**`3.2030×` / `+220.30%`** geomean), with `9/9` points outside noise. Peak speedup is **`4.520×`** at `1k×1`, and peak throughput is **`9,171.6 tok/s/GPU`** at `8k×1`. On 141 GiB H200, base OOMs at `32k×1` and caps at `20,480` tokens (`4k×5`, `136.6 GiB`). Head fits **`32k×1` at `7,281.9 tok/s/GPU` (`123.2 GiB`)** with a captured static CUDA Graph. Startup is faster on all 9 base-fitting points: launch-to-window improves `1.13×–1.41×` (`1.29×` geomean, `-5.8` to `-23.8 s`), and launch-to-step-1 drops by `4.5` to `9.2 s`.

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
| `32k × 1` | *OOM* | **7,281.9** | **Fits** | *OOM* → 123.2 | *OOM* → 69.7 s | — | — | *OOM* → 0.253 |
| **Geomean (9/9)** | **2,426.6** | **7,772.4** | **3.203×** | **32k×1 fits** | **1.29× faster** | **max 0.1898%** | **max 0.0741%** | **240/240 grads** |

### Exact-SHA `796d7214` Verification & Prior Milestones

Gate 1 tests on exact `head_commit` `796d7214` (`1× H200`, `hopper-1.3.0`) all pass with zero failures:

- Standalone `python3 tests/gpu/kernels/test_moe_permute.py` (including `test_weights_needing_no_grad_keep_no_expert_outputs`) and `python3 tests/gpu/kernels/test_fused_glu.py`.
- `pytest tests/cpu/conventions/test_env_helpers.py tests/cpu/conventions/test_env_var_catalogue.py`: `20` passed, `134` subtests passed.
- Direct checks on SM compute-capability gating (`(9, 0)`→FA3, `(10, 0)`→FA4, `(12, 0)`→False), `env_flag`, and the `hidden_size=4096` guard.
- `241/241` Inkling unit tests (`206` passed on GPU/single-GPU, plus `35` passed and `4` skipped in `test_lazy_load_inkling2_frozen.py` under `CUDA_VISIBLE_DEVICES=""`, `0` failed).

An 11-shape hidden-point VRAM probe on exact `796d7214` (`1× H200`, `139.81 GiB`, `hopper-1.3.0`, 5 steps/shape crossing CUDA Graph capture) passed `11/11` with `0` OOMs. Peak reserved memory: `256×1` `52.83 GiB` (`skip=48`), `512×1` `55.57 GiB`, `6144×1` `110.82 GiB`, `7168×1` `120.91 GiB`, `8192×1` `130.68 GiB` (calibrated vs `131.17 GiB` on Brev), `4096×2` `131.05 GiB` (tightest headroom, `8.77 GiB`), `9216×1` `130.24 GiB` (`skip=43`), `10240×1` `129.80 GiB` (`skip=39`), `2048×5` `129.99 GiB` (`skip=39`), `4096×3` `129.29 GiB` (`skip=33`), and `14336×1` `125.70 GiB` (`skip=28`).

Checks run on earlier ancestor commits (same H200 `hidden_size=2304` forward/backward math on `dfa69f4a`, earlier Blackwell v2 stack on `4c7f7051`):

- **Immediate ancestor `dfa69f4a`:** Measured `3.1885×` (`2,426.7 → 7,737.6 tok/s/GPU`) on `1× H200`. Verified `32k×2` (`65,536` tokens) fits at `125.5 GiB` (`6,952.5 tok/s`) and `4k×16` (`65,536` tokens) runs at `87.3 GiB` under full GC. Checked `split_fa4_full_relative_attention` (`seq=2048` and `seq=5120` crossing `s_chunk=4096`) against FP32 eager (`mean_rel = 2.36e-3` on `out`, `2.71e-3` `dq`, `2.96e-3` `dk`, `2.95e-3` `dv`, `2.91e-3` `dsinks`, `2.58e-3` `drel`).
- **v2 milestone `4c7f7051`:** On `1× H200`, v2 fell back to FlexAttention on full-attention layers and ran `3,595.0 tok/s` (`3.131×`) at `1k×1` and `5,449.6 tok/s` (`2.034×`) at `4k×1`. Adding Split-FA3, selective GC, frozen-expert `grouped_mm`, fused backward kernels, and 48k CUDA Graphs lifted v3 (`796d7214`) by **`+40.1%` at `1k×1`** and **`+53.9%` at `4k×1`**. On `1× B300` (270 GiB), v2 reached `3.2186×` (`+221.86%`, `3,299.1 → 10,618.4 tok/s/GPU`, 11/11 outside noise, up to **`-178.8 GiB`** allocated VRAM at `4k×12` under full GC). On `1× B200`, a full-model FP32 ground-truth run (`103.8 GiB`, `1k×1`) gave `grad_norm = 0.5314` for FP32, `0.5909` for head (`+11.18%`, raw grad `cos = 0.7860`), and `0.7890` for unmodified base BF16 Flex (`+48.45%`, `cos = 0.6087`). A 200-step B200 parity run (`2048×8`, crossing CUDA Graph capture at step 3) stayed at `0.088%` mean loss Δ with `W_200` cosine `0.9913` (`1024×1`: `0.336%`, `W_200` cosine `0.9901`). Multi-doc packed `cu_seq_lens` isolation checked `doc_b_max_abs_diff = 0.0` with CUDA Graphs disabled.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires `1× NVIDIA H200` (or B200/B300) on one node: ~12 minutes cold launch including ~52.8 GiB model download and data build, ~2 minutes warm single measure, and `9,987.3 s` (2.77 hours) for the full 12-point `--repeats 3` sweep on `1× H200`.

## What it builds on (prior art & modularity)

This track builds on Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), bundled Triton 3.6, FlashAttention-3 (`flash_attn_interface` on Hopper SM 9.0), and FlashAttention-4 CuTe DSL (`flash_attn.cute` on Blackwell SM 10.0/10.3). The chunked linear cross-entropy follows Liger Kernel FLCE, extended with Inkling 2's logit softcapping, inline masked token accuracy/entropy, and active-token compaction.

Third-party materials: `thinkingmachines/Inkling-2-Mini` (pinned HF rev `fcd43a4241eb`, Apache-2.0) and `HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT).

The fused linear-CE (`softcap_linear_ce.py`, `token_metrics.py`), `addmm` / horizontally packed LoRA (`fast_lora.py`), frozen-expert `grouped_mm` save skip, and single-GPU static CUDA Graph (`cudagraph_step.py`) modules are shared with our `opt-meta` (`2.0886×` on `1× H200`) submission.

## Platforms used

- **Modal** (`partner_tracks: [modal]`, serverless `1× NVIDIA B200` on `halo:blackwell-1.3.0` and `1× NVIDIA H200` on `halo:hopper-1.3.0`): Persistent `modal.Volume("halo-inkling-cache", version=2)` cached `HF_HOME`, `TRITON_CACHE_DIR`, and `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`. Used ~3.0 GPU-hours across ~20 runs (~$19 Modal compute) for iterative M1–M4 kernel work, all 9 GPU kernel unit test suites, B200 base vs v1 vs v2 benchmarks, short-input fuzzing, FP32 ground-truth gradient parity, and exact-SHA `796d7214` H200 Gate 1 and 11-shape VRAM checks above. Harness: `competition/modal_verify_inkling.py`.
- **NVIDIA Brev** (`1× NVIDIA H200 SXM 141 GiB`, `gpu-h200-sxm.1gpu-16vcpu-200gb`, `halo:hopper-1.3.0`): Official v3 (`796d7214`) 12-point `--repeats 3` sweep (`9,987.3 s` / 2.77 hours, ~$18), prior `dfa69f4a` sweep (2.74 hours), and ~1.5 hours of profiling, Split-FA3 parity, and 64k fit checks (~$46 total Brev credits).
- **Nebius Cloud** (`1× NVIDIA B300 SXM6 270 GiB` and `1× NVIDIA B200 180 GiB`): Earlier v2 (`4c7f7051`) 12-point B300 sweep (~4.08 hours) and 200-step B200 parity plus packed isolation checks (~30 min).
- **Hugging Face Hub & Halo `1.3.0`:** Model and dataset pulls (`thinkingmachines/Inkling-2-Mini` rev `fcd43a4241eb`, Apache-2.0; `HuggingFaceH4/ultrachat_200k` `train_sft`, MIT) and containers `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `:blackwell-1.3.0`.

## Limits

- Fused linear-CE runs only on loss-only SFT forwards (`skip_logits=True`, no Liger, label smoother, or custom loss). Active-token compaction skips `-100` rows only outside static CUDA Graph warmup and capture.
- Split-FA3/FA4 runs only on unpadded single-document full-attention layers (`seq_len > 1024`) when cached `_current_cuda_sm()` matches `sm == (9, 0)` (Hopper FA3 `flash_attn_interface`) or `sm[0] == 10` (Blackwell FA4 `flash_attn.cute`). The cache indexes by the process's current CUDA device, assuming standard one-process, one-device tensor placement. Padded or packed batches and other architectures (such as SM 12.0 RTX 6000 PRO) fall back to Triton near-window or FlexAttention.
- Selective activation checkpointing (`halo.env.env_flag("HALO_INKLING2_SELECTIVE_GC", default=True)`) is guarded to `hidden_size == 2304`, uses up to 84% of device VRAM to skip recomputation, and drops back to full GC at `64k+` tokens. Set `HALO_INKLING2_SELECTIVE_GC=0` for full GC on smaller 80–96 GiB GPUs.
- Verification scope splits across commits: exact `796d7214` carries the 25-step sweep (`63/63` checks), Gate 1 unit tests (`241/241` Inkling, `20/20` env conventions), and the 11-shape H200 VRAM probe. Standalone Split-FA3 FP32 parity and 64k-token fit (`32k×2`, `4k×16`) ran on immediate ancestor `dfa69f4a`, and the 200-step parity and B300 sweep ran on v2 (`4c7f7051`).
- Fast `addmm` LoRA and horizontal base/LoRA-A fusion require single-active-adapter vanilla PEFT `LoraLinear` over frozen bias-free `nn.Linear` with `dropout=0` and no hooks or DTensors; other cases fall back to PEFT.
- Static CUDA Graphs (`halo.env.env_flag("HALO_SFT_CUDAGRAPH", default=True)`) require `world_size == 1` (no FSDP/EP/CP/TP/PP), `gradient_accumulation_steps=1`, zero dropout, unpadded single-doc inputs, fused head active, `B * S <= 49152`, and peak allocated VRAM `<= 88%`. Capture failures fall back to eager.
- Triton kernels target CUDA `fp16`/`bf16`/`fp32`. `L2Clip` falls back to eager for `head_dim > 256`, softcapped SwiGLU respects `HALO_FUSED_GLU`, and CPU/`fp64` run eager references.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
