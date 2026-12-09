# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` -> `abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo` (`arm_b_r3`, merged BF16 with live attention sinks)
- Dataset: `abhinandanbuilds/ft-gpt-oss-harmony-verify` (640 deterministic zero-contamination tasks across 4 splits)
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

We built a self-contained Halo 1.3.0 post-training, deterministic benchmark, and unified evaluation pipeline under `projects/ft_gpt_oss/` (zero edits to Halo core on clean `db5cca3f2f529557a50dc9c76d116469dfbbdb32`) to solve `gpt-oss-20b`'s overthinking and effort-calibration tax using Iterative Group-Relative Concise Offline GRPO. Under realistic serving budgets (`2,048` and `4,096` tokens), stock `unsloth/gpt-oss-20b-BF16` drops to `53.83%` at `low`, burns `1,114.1` analysis tokens with `24.3%` mid-thought truncation at `medium` (`62.50%`), and collapses to `13.67%` (`high@2048`) and `29.83%` (`high@4096`), while standard Accuracy-Only RL (`Arm A R2`) lifts accuracy (`70.00%`) but barely reduces reasoning bloat (`1,013.9` tokens, `19.2%` truncation).

1. **Zero-Contamination Deterministic Benchmark (`domains.py`, `verifier.py`, `build_dataset.py`):** Procedurally generated **640 locally verifiable tasks** (zero external API keys, `640/640` reference pass, `0/640` dummy pass, `0%` prompt overlap across all 4 splits, `0%` family overlap into `fresh_unseen` and `ood_retention`): `train` (`320`, 12 families across `sql_analytics`, `json_policy`, `py_algo`, `or_constraints`), `dev` (`120`, disjoint instances), `fresh_unseen` (`80`, 6 completely unseen schemas/families: `fresh_supply_chain`, `fresh_clinical`, `fresh_insurance`, `fresh_lru_ttl`, `fresh_circuit_breaker`, `fresh_shift_rostering`), and eval-only `ood_retention` (`120`, unseen multi-step math & Python code-tracing).
2. **Exact Harmony + Live-Sink Iterative Offline GRPO (`rollout_and_eval.py`, `configs/offline_grpo_gptoss.yaml`, `run_iterative_pipeline.sh`):** Collects `G=8` on-policy rollouts per prompt via `halo:vllm-0.32.0` using Halo's exact `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` template (`reasoning_effort_field: reasoning_effort`), parses `analysis` and `final` channels into exact `{"role": "assistant", "thinking": ..., "content": ...}` pairs, and trains via stock `scripts/training/grpo/offline.py` (`attn_implementation: flash_attention_4`, `reset_sinks: false`, grouped MoE + attention LoRA `r=32, alpha=64` with `merge_expert_lora_on_save: true`).
3. **Strict Accuracy-Dominant Conciseness Reward & Stability Calibration:** Failing rollouts strictly receive `0.0` (never rewarding short wrong answers); passing rollouts score in `[0.65, 1.00]` via `0.65 + 0.35 * (0.60 * rel_conciseness + 0.40 * exp(-max(0, L - 260) / 650))`. Every passing rollout strictly dominates every failure by at least `+0.65`, while all-pass groups still provide safe conciseness signal (`264–286/320` active groups vs `127–172/320` for Accuracy-Only `Arm A`). An initial Round-1 run with token-sum `loss_type: dr_grpo` (`lr=2.5e-5, kl_beta=0.02`) suffered negative-gradient collapse (`KL=0.62` nats, `positive/logps_mean -0.50`) because 2,048-token truncated failures outweighed 400-token passing solutions 5:1; switching to per-completion-mean `loss_type: grpo`, `lr=6e-6 -> 1e-5`, `kl_beta=0.05 -> 0.03`, and `best_completion_emphasis=1.5` locked KL cleanly within `0.011–0.016` nats across all three rounds (`train_loss`: `-0.0713 -> -0.0758 -> -0.0788`).

## Result

### Unified Single-Load `halo:vllm-0.32.0` Evaluation (`14,400` Verified Rollouts, Modal 1x B200, Seeds 42/43/44, `B=10,000` Paired Bootstrap)

Two distinct effects are separated explicitly below: **(a) token compression & truncation removal**, which is large and statistically significant across every split and token budget (`p = 0.0001` everywhere), and **(b) accuracy lift**, which is large under 2K/4K serving caps (`+13.00 pp` at 2K, `+9.17 pp` at 4K) where `Base` truncates heavily, and converges toward parity-at-half-the-tokens at 8K (`+4.33 pp` combined200 `p = 0.0978` n.s.; `fresh80` `80.00%` Base vs `74.58%` Arm B R3 `p = 0.2147` n.s., using `2.83x` fewer tokens).

| Model & Effort | `combined200` Acc [95% CI] | `combined200` `analysis` Tok (Med) | `combined200` Trunc | `dev120` Acc | `fresh80` Acc (`analysis` Tok) | `ood120` Acc (`analysis` Tok) |
|---|---:|---:|---:|---:|---:|---:|
| **`Base (low)`** | `53.83%` [48.17, 59.33] | `363.9` (`242.0`) | `14.0%` | `55.28%` | `51.67%` (`354.9`) | `97.78%` (`311.2`) |
| **`Base (medium)`** | `62.50%` [56.67, 68.33] | `1,114.1` (`981.5`) | `24.3%` | `60.00%` | `66.25%` (`1,250.1`) | `99.17%` (`578.4`) |
| **`Base (high@2048)`** | `13.67%` [9.50, 18.00] | `1,917.7` (`2,045.0`) | `86.3%` | `22.50%` | `0.42%` (`2,044.0`) | `72.22%` (`1,257.6`) |
| **`Base (high@4096)`** | `29.83%` [24.50, 35.17] | `3,488.3` (`4,093.0`) | `69.3%` | `39.44%` | `15.42%` (`3,943.8`) | `99.44%` (`1,396.7`) |
| **`Arm A R2 (med)`** *(Acc-Only)* | `70.00%` [64.33, 75.50] | `1,013.9` (`890.0`) | `19.2%` | `70.00%` | `70.00%` (`1,137.9`) | `100.00%` (`554.9`) |
| **`Arm B R2 (med)`** *(Matched 2-Rd)* | `72.00%` [66.67, 77.17] | `707.9` (`516.0`) | `13.2%` | `73.33%` | `70.00%` (`788.4`) | `99.44%` (`450.2`) |
| **`Arm B R3 (med)`** *(Shipped)* | **`75.50%`** [70.33, 80.50] | **`594.2`** (`387.5`) | **`9.2%`** | **`77.50%`** | **`72.50%`** (**`626.8`**) | **`99.44%`** (**`410.8`**) |
| **`Arm B R3 (low)`** *(Ultra-Fast)* | **`69.00%`** [63.50, 74.33] | **`248.1`** (`108.0`) | **`0.3%`** | **`76.11%`** | `58.33%` (`260.7`) | `95.83%` (`273.5`) |
| **`Arm B R3 (high@2048)`** *(High @ 2K)* | `25.50%` [20.50, 30.67] | `1,771.8` (`2,045.0`) | `73.7%` | `38.33%` | `6.25%` (`2,006.4`) | `93.61%` (`1,032.9`) |

- **Headline vs Base (`Arm B R3 (med)` vs `Base (med)`):** `combined200` **`+13.00 pp`** (`62.50% -> 75.50%`, `p = 0.0001`), **`-46.7%`** mean analysis tokens (`1,114.1 -> 594.2`, median **`-60.5%`**, `p = 0.0001`), **`-15.17 pp`** truncation (`24.3% -> 9.2%`, `p = 0.0001`); `dev120` **`+17.50 pp`** (`60.00% -> 77.50%`, `p = 0.0001`, `-44.1%` tok); unseen `fresh80` **`+6.25 pp`** (`66.25% -> 72.50%`, `p = 0.2252`), **`-49.9%`** tokens (`1,250.1 -> 626.8`, `p = 0.0001`), **`-20.00 pp`** truncation (`27.1% -> 7.1%`, `p = 0.0001`); unseen `ood120` **`99.44%`** (`358/360`, `+0.28 pp`, `p = 1.0000`) with **`-29.0%`** zero-shot OOD token reduction (`578.4 -> 410.8`, `p = 0.0001`, `0.0%` trunc).
- **Direct Causal Isolation vs Matched Accuracy-Only (`Arm A R2`):** At matched 2 rounds, `Arm B R2` matches/exceeds `Arm A R2` (`72.00%` vs `70.00%`, `p = 0.3124`) while slashing tokens **`-30.2%`** (`p = 0.0001`) and truncation **`-6.00 pp`** (`p = 0.0001`), maintaining `fresh80` parity (`70.00%`) at **`-30.7%`** tokens (`p = 0.0001`) and cutting `ood120` tokens **`-18.9%`** (`p = 0.0001`). At Round 3, `Arm B R3 (med)` beats `Arm A R2` by **`+5.50 pp`** (`p = 0.0129`) at **`-41.4%`** tokens (`p = 0.0001`) and **`-10.00 pp`** truncation (`p = 0.0001`).
- **Zero-Shot Effort-Low Frontier Dominance:** `Arm B R3 (low)` vs `Base (medium)` on `combined200` achieves `69.00%` vs `62.50%` (`+6.50 pp`, accuracy **`p = 0.0742` n.s.**) using **`4.49x` fewer analysis tokens** (`248.1` vs `1,114.1`, `-77.7%`, token **`p = 0.0001`**) and `0.3%` truncation.

### Relaxed Token-Budget Frontier (`medium` at `2,048` vs `4,096` vs `8,192`, `budget_sweep_4k8k_report.json`)

To test whether the `+13.00 pp` gain at `2,048` tokens was purely a cap artifact, we evaluated both `Base (medium)` and `Arm B R3 (medium)` at **`4,096`** and **`8,192`** tokens (`max_model_len = 10,240`, seeds `42/43/44`, `3,840` additional verified rollouts):

| Token Budget (`effort=medium`) | `Base` `combined200` Acc / Tok (Trunc) | `Arm B R3` `combined200` Acc / Tok (Trunc) | `combined200` Acc Δ (`p`) | `combined200` Tok Δ (`p`) | `fresh80` Acc Δ (`p`) / Tok Δ (`p`) |
|---|---|---|---|---|---|
| **`2,048` tokens** | `62.50%` / `1,114.1` (`24.3%`) | **`75.50%`** / **`594.2`** (`9.2%`) | **`+13.00 pp`** (`p = 0.0001`) | **`-46.7%` (`1.87x`)** (`p = 0.0001`) | `+6.25 pp` (`p=0.225`) / **`-49.9%`** (`p=0.0001`) |
| **`4,096` tokens** | `70.00%` / `1,412.0` (`15.0%`) | **`79.17%`** / **`729.0`** (`4.0%`) | **`+9.17 pp`** (`p = 0.0006`) | **`-48.4%` (`1.94x`)** (`p = 0.0001`) | `+2.92 pp` (`p=0.529`) / **`-53.9%`** (`p=0.0001`) |
| **`8,192` tokens** | `76.83%` / `1,796.7` (`6.7%`) | **`81.17%`** / **`805.1`** (**`1.0%`**) | `+4.33 pp` (`p = 0.0978` n.s.) | **`-55.2%` (`2.23x`)** (`p = 0.0001`) | `-5.42 pp` (`p=0.215` n.s.) / **`-64.7%` (`2.83x`)** (`p=0.0001`) |

Key takeaway: even at `4,096` tokens `Arm B R3` still beats `Base` by `+9.17 pp` (`p = 0.0006`) at nearly half the tokens (`-48.4%`). At `8,192` tokens, `Base` recovers accuracy (`76.83%` combined200, `80.00%` fresh80) only by burning `1,796.7` mean tokens (`2,007.3` on fresh80, still `6.7%` truncated), whereas `Arm B R3@8192` reaches `81.17%` (`dev120` `85.56%`, `+10.83 pp`, `p = 0.0006`; `ood120` `99.17%`) at `2.23x` fewer tokens (`2.83x` fewer on unseen `fresh80` with `0.0%` truncation). Cross-budget comparison: **`Arm B R3@2048` (`75.50%`, `594.2` tok) beats `Base@4096` (`70.00%`, `1,412.0` tok) by `+5.50 pp` at `2.38x` fewer tokens, and `Arm B R3@4096` (`79.17%`, `729.0` tok) beats `Base@8192` (`76.83%`, `1,796.7` tok) at `2.46x` fewer tokens.**

### Per-Domain Adaptive Token Allocation (`combined200`, `medium`)

| Domain | `Base (med)` Acc / Tok (Trunc) | `Arm A R2 (med)` Acc / Tok (Trunc) | `Arm B R3 (med)` Acc / Tok (Trunc) | Delta vs `Base (med)` |
|---|---|---|---|---|
| **`py_algo`** | `76.67%` / `775.5` (`11.3%`) | `84.00%` / `558.4` (`2.7%`) | **`88.67%`** / **`149.2`** (**`0.0%`**) | **`+12.00 pp`**, **`-80.8%` tok (`5.2x`)** |
| **`sql_analytics`** | `61.33%` / `936.4` (`8.0%`) | `79.33%` / `849.7` (`3.3%`) | **`84.67%`** / **`289.5`** (**`0.0%`**) | **`+23.33 pp`**, **`-69.1%` tok (`3.2x`)** |
| **`or_constraints`** | `31.33%` / `1,763.9` (`66.7%`) | `32.67%` / `1,724.6` (`65.3%`) | **`54.67%`** / **`1,367.9`** (**`36.0%`**) | **`+23.33 pp`**, **`-22.5%` tok**, `-30.67 pp` trunc |
| **`json_policy`** | `80.67%` / `980.4` (`11.3%`) | **`84.00%`** / `922.8` (`5.3%`) | `74.00%` / `570.3` (`0.7%`) | `-6.67 pp`, `-41.8%` tok, `-10.67 pp` trunc |

### 4-Pillar Hard General Capability Retention (`n = 170`, Greedy `medium @ 2048`, Zero-Shot)

Evaluated in stock `halo:vllm-0.32.0` (`projects/ft_gpt_oss/eval_general_capability_hard.py` + `gencap_hard_suite.py`; artifact `competition/artifacts/general_cap_hard_170.json`) across all four general-capability pillars — **Math**, **General Knowledge**, **Tool Use**, and **Instruction Following** (`McNemar` exact two-sided test for accuracy; `B = 10,000` paired sign-flip permutation test for analysis tokens):

| General Capability Pillar | `Base (med)` Pass (`Trunc`) | `Arm B R3 (med)` Pass (`Trunc`) | Acc Delta (`McNemar p`) | `analysis` Tok (`Base -> Arm B R3`) |
|---|---:|---:|---:|---:|
| **Hard Multi-Step Math** (`n = 50`) | `49/50` (`98.0%`, `1` tr) | **`50/50`** (**`100.0%`**, `0` tr) | **`+2.00 pp`** (`p = 1.0000`) | `237.3 -> 132.5` (**`-44.2%`**, `p = 0.0001`) |
| **Graduate STEM/CS Knowledge** (`n = 40`) | `39/40` (`97.5%`, `0` tr) | **`39/40`** (**`97.5%`**, `0` tr) | **`0.00 pp`** (`0` flips, `p = 1.0000`) | `164.6 -> 96.0` (**`-41.6%`**, `p = 0.0001`) |
| **8-Tool Enterprise Calling** (`n = 40`) | `34/40` (`85.0%`, `2` tr) | **`34/40`** (**`85.0%`**, `0` tr) | **`0.00 pp`** (`p = 1.0000`) | `170.1 -> 64.6` (**`-62.0%` / `2.63x`**, `p = 0.0001`) |
| **Stacked 3-5 Constraint IFEval** (`n = 40`) | `33/40` (`82.5%`, `5` tr) | `29/40` (`72.5%`, `3` tr) | `-10.00 pp` (`p = 0.1250` n.s.) | `576.0 -> 399.2` (**`-30.7%`**, `p = 0.0002`) |
| **Overall 4-Pillar Total** (`n = 170`) | `155/170` (`91.18%`, `8` tr) | **`152/170`** (`89.41%`, **`3` tr**) | **`-1.76 pp`** (`p = 0.5488` n.s.) | `284.1 -> 170.7` (**`-39.9%`**, `p = 0.0001`) |

Zero-shot conciseness transfers across all four general pillars (`-39.9%` mean / `-40.7%` median analysis tokens, `-62.5%` fewer truncations) with exact parity or improvement on Math (`50/50`), General Knowledge (`39/40`, zero item flips), and 8-Tool Calling (`34/40`, `2.63x` fewer tokens, zero truncations).

## How to reproduce

```bash
# 1. Self-verify all 640 zero-contamination tasks (640/640 ref pass, 0% overlap, bwrap Python isolation, CPU ~5s)
FT_GPT_OSS_ISOLATION=bwrap python3 projects/ft_gpt_oss/build_dataset.py

# 2. Reproduce full 3-round Iterative Offline GRPO with two-container handoff (~45 min on 1x B200; matches submission.yaml)
#    (halo:vllm-0.32.0 for data/rollouts with bwrap isolation, halo:blackwell-1.3.0 for Offline GRPO; append --dry-run to inspect)
OUT_ROOT=checkpoints/ft-gpt-oss ROLL_ROOT=rollouts/ft-gpt-oss FT_GPT_OSS_ISOLATION=bwrap \
VLLM_IMAGE_EXEC="docker run --rm --gpus all -v $PWD:/workspace -w /workspace -e FT_GPT_OSS_ISOLATION=bwrap public.ecr.aws/whitecircle/halo:vllm-0.32.0" \
TRAIN_IMAGE_EXEC="docker run --rm --gpus all --ipc=host -v $PWD:/workspace -w /workspace public.ecr.aws/whitecircle/halo:blackwell-1.3.0" \
bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round all --phase all

# 3. Reproduce unified 3-seed evaluation on 1x B200 inside public.ecr.aws/whitecircle/halo:vllm-0.32.0 (~4 min, zero API keys)
#    (Override --model / --seeds for base vs. checkpoint comparisons, --eval-data /path/to/fresh.jsonl for judge splits,
#     or --efforts medium@4096,medium@8192 --max-model-len 10240 to reproduce the 4K/8K frontier sweep.)
FT_GPT_OSS_ISOLATION=bwrap python3 projects/ft_gpt_oss/run_unified_eval.py \
  --model abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo \
  --tag arm_b_r3 --efforts medium,low --seeds 42,43,44 --max-model-len 6144 --out-dir eval_out

# 4. Reproduce the 170-item 4-pillar Hard General Capability evaluation inside halo:vllm-0.32.0
python3 projects/ft_gpt_oss/eval_general_capability_hard.py \
  --harmony-jinja jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --effort medium --max-tokens 2048 --out general_cap_hard_170.json
```

Needs `1x NVIDIA B200` (`180 GiB (192 GB)`, `~45` minutes for the full 3-round Iterative Offline GRPO training pipeline across `halo:vllm-0.32.0` and `halo:blackwell-1.3.0`; `~4` minutes for unified 3-seed evaluation inside `halo:vllm-0.32.0`). In environments without host `docker`, run `bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round {1|2|3} --phase {data|rollout|train}` directly inside each respective container over a shared volume (at train time the script copies `configs/offline_grpo_gptoss.yaml` and overrides `dataset`, `output_dir`, `model_name_or_path`, `learning_rate`, and `kl_beta` per round). On restricted Docker hosts needing user namespaces for `bwrap`, pass `--security-opt apparmor=unconfined` (or set `FT_GPT_OSS_ISOLATION=auto` for the secret-stripped subprocess fallback).

## Platforms used

- **Modal (`modal`):** Orchestrated the entire iterative post-training and evaluation pipeline via [`projects/ft_gpt_oss/modal_orchestrator.py`](https://github.com/awesome-pro/halo/blob/ft-gpt-oss/projects/ft_gpt_oss/modal_orchestrator.py) and [`projects/ft_gpt_oss/run_iterative_pipeline.sh`](https://github.com/awesome-pro/halo/blob/ft-gpt-oss/projects/ft_gpt_oss/run_iterative_pipeline.sh) on a single serverless NVIDIA B200 (`180 GiB (192 GB)`) sharing one persistent Modal Volume (`halo-ft-gpt-oss-vol`) across two official stock Halo images — `modal.Sandbox` running `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (`25k–35k` tok/s with `bwrap` isolation across `12,800` scored arm-round training rollouts [`5 × 2,560`: Arm A R1/R2 + Arm B R1/R2/R3, from `4 × 2,560 = 10,240` unique vLLM passes since R1 Base is dual-scored via `--arm both`; `3 × 2,560 = 7,680` for shipped Arm B R1–R3], `14,400` verified evaluation rollouts [`10,560` across 2K + `high@4096` and `3,840` across the 4K/8K budget sweep], and `340` 4-pillar Hard GenCap items) and `modal.Function` running `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` for Halo Offline GRPO with FlashAttention-4 and live frozen attention sinks — completing the full multi-arm research program end-to-end in `~3.0` B200 GPU-hours (`~$19` total Modal spend).
- **Hugging Face Hub:** Hosting merged BF16 checkpoint (`abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo`) and deterministic benchmark dataset (`abhinandanbuilds/ft-gpt-oss-harmony-verify`).

## What it builds on

- White Circle Halo Offline GRPO and GPT-OSS Cookbook (`agent-docs/models/gpt-oss.md`, `agent-docs/training-methods/grpo/offline.md`) on stock Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `unsloth/gpt-oss-20b-BF16` with zero Halo core edits.

## Third-party materials

| Material / Component | Identifier / Version | Role | License |
|---|---|---|---|
| Base model | `unsloth/gpt-oss-20b-BF16` | Base model weights | Apache-2.0 |
| Framework & images | `whitecircle/halo` `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), `halo:blackwell-1.3.0`, `halo:vllm-0.32.0` | Unmodified Offline GRPO training & vLLM serving | Halo License (Apache-2.0 + White Circle Supplemental Terms) |
| Procedural benchmark & verifiers | `HarmonyBench-Verify` (`abhinandanbuilds/ft-gpt-oss-harmony-verify`, `projects/ft_gpt_oss/{domains,verifier,build_dataset}.py`) | 640 deterministic tasks & local verifiers (zero external LLM teachers) | Apache-2.0 |
| 170-item Hard GenCap evaluator | `projects/ft_gpt_oss/eval_general_capability_hard.py` + `projects/ft_gpt_oss/gencap_hard_suite.py` | Zero-shot 4-pillar general capability check (`embedded_hard_math_50` offline math + 40 stacked IFEval-style + 40 STEM/CS MCQA + 40 8-tool calling, adapted from our shared `ft-gemma` suite; exact 170 task IDs matching `general_cap_hard_170.json`) | Apache-2.0 |

## Limits

1. Multi-step `Decimal` rounding (`json_policy`) drops `-6.67 pp` from Base (`80.67% -> 74.00%`) under 3-round conciseness pressure (`-41.8%` tokens, `11.3% -> 0.7%` truncation), whereas `Arm A R2` reaches `84.00%` at `922.8` tokens — showing mental decimal arithmetic benefits from explicit scratchpad tokens or a calculator tool.
2. **Budget-cap sensitivity & `fresh80` accuracy uncertainty:** Analysis-token compression is consistent across every budget and split (`-46.7%` at 2K, `-48.4%` at 4K, `-55.2%` at 8K on `combined200`; `-49.9% / -53.9% / -64.7%` on `fresh80`; all `p = 0.0001`), whereas accuracy gains depend on the serving cap. At 2K (`+13.00 pp`, `p = 0.0001`) and 4K (`+9.17 pp`, `p = 0.0006`), `Arm B R3` beats `Base` significantly because `Base` truncates heavily (`24.3% / 15.0%`); at 8K, `Base` recovers to `76.83%` `combined200` (`80.00%` on unseen `fresh80` vs `74.58%`, `-5.42 pp`, `p = 0.2147` n.s.) by spending `1,796.7` mean tokens (`2,007.3` on `fresh80`). On `fresh80` alone (`n=80`), accuracy differences are statistically non-significant across all three budgets (`+6.25 pp` `p=0.2252` at 2K, `+2.92 pp` `p=0.5286` at 4K, `-5.42 pp` `p=0.2147` at 8K) — so on unseen schemas the confirmed effect is `2.0x–2.8x` token compression with truncation elimination (`7.5% -> 0.0%` at 8K).
3. At `effort=low`, `Arm B R3` trades `-3.33 pp` on `ood120` (`99.17% -> 95.83%`, `p = 0.0031`) for `-52.7%` tokens; the primary shipped operating point `Arm B R3 (medium)` keeps `99.44%` OOD accuracy (`358/360`) with `-29.0%` fewer OOD tokens.
4. On our 170-item 4-pillar Hard General Capability check, `Arm B R3` matches or beats Base on Math (`50/50` vs `49/50`), General Knowledge (`39/40` vs `39/40`), and 8-Tool Calling (`34/40` vs `34/40`) at `-41.6%` to `-62.0%` fewer tokens, with a non-significant 4-item dip confined to character/word-counting stacked IFEval (`33/40 -> 29/40`, McNemar exact `p = 0.1250`; overall `155/170 -> 152/170`, `p = 0.5488`).
5. Training used iterative offline rounds on a single B200 rather than multi-node async online GRPO.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-04
