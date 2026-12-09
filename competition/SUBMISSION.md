# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (base weights & tokenizer; default HF `main` revision as of `2026-12-04`, unpinned at train time — see [How to reproduce](#how-to-reproduce)) -> `abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo` (`arm_b_r3`, merged BF16 with live attention sinks)
- Dataset: `abhinandanbuilds/ft-gpt-oss-harmony-verify` (640 deterministic zero-contamination prompt splits + unified 2K eval report; iterative offline-GRPO completions are dynamically rolled out during training — see [How to reproduce](#how-to-reproduce))
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gpt-oss`

## What changed and why

We built a self-contained Halo 1.3.0 post-training, deterministic benchmark, and unified evaluation pipeline under `projects/ft_gpt_oss/` (zero edits to Halo core on clean `db5cca3f2f529557a50dc9c76d116469dfbbdb32`) to solve `gpt-oss-20b`'s overthinking and effort-calibration tax using Iterative Group-Relative Concise Offline GRPO. Under realistic serving budgets (`2,048` and `4,096` max output tokens), stock `unsloth/gpt-oss-20b-BF16` drops to `53.83%` at `low`, burns `1,114.1` Harmony `analysis` tokens (`1,285.9` total output tokens) with `24.3%` mid-thought truncation at `medium` (`62.50%`), and collapses to `13.67%` (`high@2048`) and `29.83%` (`high@4096`), while standard Accuracy-Only RL (`Arm A R2`, 2 rounds) lifts accuracy (`70.00%`) but barely reduces reasoning bloat (`1,013.9` Harmony `analysis` tokens / `1,200.0` total output tokens, `19.2%` truncation).

1. **Zero-Contamination Deterministic Benchmark (`domains.py`, `verifier.py`, `build_dataset.py`):** Procedurally generated **640 locally verifiable tasks** (zero external API keys, `640/640` reference pass, `0/640` dummy pass, `0%` prompt overlap across all 4 splits, `0%` family overlap into `fresh_unseen` and `ood_retention`): `train` (`320`, 12 families across `sql_analytics`, `json_policy`, `py_algo`, `or_constraints`), `dev` (`120`, disjoint instances), `fresh_unseen` (`80`, 6 completely unseen schemas/families: `fresh_supply_chain`, `fresh_clinical`, `fresh_insurance`, `fresh_lru_ttl`, `fresh_circuit_breaker`, `fresh_shift_rostering`), and eval-only `ood_retention` (`120`, unseen multi-step math & Python code-tracing).
2. **Exact Harmony + Live-Sink Iterative Offline GRPO (`rollout_and_eval.py`, `configs/offline_grpo_gptoss.yaml`, `run_iterative_pipeline.sh`):** Collects `G=8` on-policy rollouts per prompt via `halo:vllm-0.32.0` using Halo's exact `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` template (`reasoning_effort_field: reasoning_effort`), parses `analysis` and `final` channels into exact `{"role": "assistant", "thinking": ..., "content": ...}` pairs, and trains via stock `scripts/training/grpo/offline.py` (`attn_implementation: flash_attention_4`, `reset_sinks: false`, grouped MoE + attention LoRA `r=32, alpha=64` with `merge_expert_lora_on_save: true`).
3. **Strict Accuracy-Dominant Conciseness Reward & Stability Calibration:** Failing rollouts strictly receive `0.0` (never rewarding short wrong answers); passing rollouts score in `[0.65, 1.00]` via `0.65 + 0.35 * (0.60 * rel_conciseness + 0.40 * exp(-max(0, L - 260) / 650))`. Every passing rollout strictly dominates every failure by at least `+0.65`, while all-pass groups still provide safe conciseness signal (`264–286/320` active groups vs `127–172/320` for Accuracy-Only `Arm A`). An initial Round-1 run with token-sum `loss_type: dr_grpo` (`lr=2.5e-5, kl_beta=0.02`) suffered negative-gradient collapse (`KL=0.62` nats, `positive/logps_mean -0.50`) because 2,048-token truncated failures outweighed 400-token passing solutions 5:1; switching to per-completion-mean `loss_type: grpo`, `lr=6e-6 -> 1e-5`, `kl_beta=0.05 -> 0.03`, and `best_completion_emphasis=1.5` locked KL cleanly within `0.011–0.016` nats across all three rounds (`train_loss`: `-0.0713 -> -0.0758 -> -0.0788`).

## Result

### Unified Single-Load `halo:vllm-0.32.0` Evaluation (`14,400` Verified Rollouts, Modal 1x B200, Seeds 42/43/44, `B=10,000` Paired Bootstrap)

Two distinct effects are separated explicitly below: **(a) token compression & truncation removal**, which is large and statistically significant across every split and token budget (`p = 0.0001` everywhere for Harmony `analysis` tokens; `combined200` `analysis` `-46.7%` / `total output` `-38.7%` at 2K, `-48.4%` / `-42.3%` at 4K, `-55.2%` / `-49.7%` at 8K), and **(b) accuracy lift**, which is large under 2K/4K serving caps (`+13.00 pp` at 2K, `+9.17 pp` at 4K) where `Base` truncates heavily, and converges toward parity at 8K (`+4.33 pp` `combined200` `p = 0.0978` n.s.). On unseen `fresh80` alone (`n = 80`), accuracy differences are statistically non-significant at all three caps (`+6.25 pp`, `p = 0.2252` n.s. at 2K; `+2.92 pp`, `p = 0.5286` n.s. at 4K; `-5.42 pp`, `p = 0.2147` n.s. at 8K: `80.00%` Base vs `74.58%` Arm B R3 using `-64.7%` [`2.83x`] fewer Harmony `analysis` tokens and `-58.3%` [`2.40x`] fewer total output tokens).

> **Token-channel definition (`projects/ft_gpt_oss/harmony_parse.py`):** **`analysis` tokens** count the parsed Harmony `<|channel|>analysis` body (`add_special_tokens=False`); **`total output` tokens** count the full vLLM generated completion (`len(token_ids)`, i.e. `analysis` + `final` + Harmony channel/control tokens). Paired permutation `p`-values are reported on Harmony `analysis` tokens (`B = 10,000`); companion mean `total output` tokens come directly from `competition/artifacts/{base,arm_a_r2,arm_b_r2,arm_b_r3}__summary.json`, `budget_sweep_4k8k_report.json`, and `general_cap_hard_170.json`.

| Model & Effort | `combined200` Acc [95% CI] | `combined200` `analysis` (Med) / `total` Tok | `combined200` Trunc | `dev120` Acc | `fresh80` Acc (`analysis` / `total` Tok) | `ood120` Acc (`analysis` / `total` Tok) |
|---|---:|---:|---:|---:|---:|---:|
| **`Base (low)`** | `53.83%` [48.17, 59.33] | `363.9` (`242.0`) / `553.6` | `14.0%` | `55.28%` | `51.67%` (`354.9` / `558.0`) | `97.78%` (`311.2` / `329.1`) |
| **`Base (medium)`** | `62.50%` [56.67, 68.33] | `1,114.1` (`981.5`) / `1,285.9` | `24.3%` | `60.00%` | `66.25%` (`1,250.1` / `1,433.5`) | `99.17%` (`578.4` / `594.6`) |
| **`Base (high@2048)`** | `13.67%` [9.50, 18.00] | `1,917.7` (`2,045.0`) / `1,937.6` | `86.3%` | `22.50%` | `0.42%` (`2,044.0` / `2,047.4`) | `72.22%` (`1,257.6` / `1,270.2`) |
| **`Base (high@4096)`** | `29.83%` [24.50, 35.17] | `3,488.3` (`4,093.0`) / `3,526.7` | `69.3%` | `39.44%` | `15.42%` (`3,943.8` / `3,959.0`) | `99.44%` (`1,396.7` / `1,412.5`) |
| **`Arm A R2 (med)`** *(Acc-Only, 2-Rd)* | `70.00%` [64.33, 75.50] | `1,013.9` (`890.0`) / `1,200.0` | `19.2%` | `70.00%` | `70.00%` (`1,137.9` / `1,336.1`) | `100.00%` (`554.9` / `570.1`) |
| **`Arm B R2 (med)`** *(Matched 2-Rd)* | `72.00%` [66.67, 77.17] | `707.9` (`516.0`) / `900.7` | `13.2%` | `73.33%` | `70.00%` (`788.4` / `995.5`) | `99.44%` (`450.2` / `466.1`) |
| **`Arm B R3 (med)`** *(Shipped, 3-Rd)* | **`75.50%`** [70.33, 80.50] | **`594.2`** (`387.5`) / **`788.7`** | **`9.2%`** | **`77.50%`** | **`72.50%`** (**`626.8`** / `840.4`) | **`99.44%`** (**`410.8`** / `426.4`) |
| **`Arm B R3 (low)`** *(Ultra-Fast)* | **`69.00%`** [63.50, 74.33] | **`248.1`** (`108.0`) / **`441.3`** | **`0.3%`** | **`76.11%`** | `58.33%` (`260.7` / `471.7`) | `95.83%` (`273.5` / `289.3`) |
| **`Arm B R3 (high@2048)`** *(High @ 2K)* | `25.50%` [20.50, 30.67] | `1,771.8` (`2,045.0`) / `1,823.0` | `73.7%` | `38.33%` | `6.25%` (`2,006.4` / `2,017.9`) | `93.61%` (`1,032.9` / `1,058.7`) |

- **Headline vs Base (`Arm B R3 (med)` vs `Base (med)`, 2K cap):** `combined200` **`+13.00 pp`** (`62.50% -> 75.50%`, `375/600 -> 453/600`, `p = 0.0001`), **`-46.7%`** mean Harmony `analysis` tokens (`1,114.1 -> 594.2`, median **`-60.5%`**, `p = 0.0001`) and **`-38.7%`** total output tokens (`1,285.9 -> 788.7`), **`-15.17 pp`** truncation (`24.3% -> 9.2%`, `p = 0.0001`); `dev120` **`+17.50 pp`** (`60.00% -> 77.50%`, `216/360 -> 279/360`, `p = 0.0001`, `-44.1%` `analysis` `1,023.3 -> 572.5` / `-36.5%` total output `1,187.6 -> 754.2`); unseen `fresh80` **`+6.25 pp`** (`66.25% -> 72.50%`, `159/240 -> 174/240`, `p = 0.2252` n.s.), **`-49.9%`** Harmony `analysis` tokens (`1,250.1 -> 626.8`, `p = 0.0001`) and **`-41.4%`** total output tokens (`1,433.5 -> 840.4`), **`-20.00 pp`** truncation (`27.1% -> 7.1%`, `p = 0.0001`); unseen `ood120` **`99.44%`** (`358/360` vs `357/360`, `+0.28 pp`, `p = 1.0000`) with **`-29.0%`** zero-shot OOD Harmony `analysis` tokens (`578.4 -> 410.8`, `p = 0.0001`) and **`-28.3%`** total output tokens (`594.6 -> 426.4`, `0.0%` trunc).
- **Direct Causal Isolation vs Accuracy-Only `Arm A R2` (2-round matched vs 3-round shipped kept distinct):**
  - *Matched 2-round (`Arm B R2` vs `Arm A R2`, `medium`):* `combined200` `72.00%` vs `70.00%` (`+2.00 pp`, `p = 0.3124` n.s.) while cutting Harmony `analysis` tokens **`-30.2%`** (`1,013.9 -> 707.9`, `p = 0.0001`), total output tokens **`-24.9%`** (`1,200.0 -> 900.7`), and truncation **`-6.00 pp`** (`p = 0.0001`); `fresh80` parity (`70.00%` vs `70.00%`) at **`-30.7%`** `analysis` (`1,137.9 -> 788.4`, `p = 0.0001`) / **`-25.5%`** total output (`1,336.1 -> 995.5`); `ood120` **`-18.9%`** `analysis` (`p = 0.0001`) / **`-18.2%`** total output.
  - *Full 3-round (`Arm B R3` vs 2-round `Arm A R2`, `medium`, +1 iteration):* `combined200` `75.50%` vs `70.00%` (**`+5.50 pp`**, `p = 0.0129`) at **`-41.4%`** Harmony `analysis` tokens (`1,013.9 -> 594.2`, `p = 0.0001`), **`-34.3%`** total output tokens (`1,200.0 -> 788.7`), and **`-10.00 pp`** truncation (`p = 0.0001`).
- **Zero-Shot Effort-Low Frontier Dominance:** `Arm B R3 (low)` vs `Base (medium)` on `combined200` achieves `69.00%` vs `62.50%` (`+6.50 pp`, accuracy **`p = 0.0742` n.s.**) using **`4.49x` fewer Harmony `analysis` tokens** (`1,114.1 -> 248.1`, `-77.7%`, `analysis` `p = 0.0001`) and **`2.91x` fewer total output tokens** (`1,285.9 -> 441.3`, `-65.7%`), at `0.3%` truncation.

### Relaxed Token-Budget Frontier (`medium` at `2,048` vs `4,096` vs `8,192`, `budget_sweep_4k8k_report.json`)

To test whether the `+13.00 pp` gain at `2,048` tokens was purely a cap artifact, we evaluated both `Base (medium)` and `Arm B R3 (medium)` at **`4,096`** and **`8,192`** max output tokens (`max_model_len = 10,240`, seeds `42/43/44`, `3,840` additional verified rollouts):

| Max Output Budget (`effort=medium`) | `Base` `combined200` Acc / `analysis` (`total`) Tok (Trunc) | `Arm B R3` `combined200` Acc / `analysis` (`total`) Tok (Trunc) | `combined200` Acc Δ (`p`) | `combined200` `analysis` (`p`) / `total` Tok Δ | `fresh80` Acc Δ (`p`) / `analysis` (`total`) Tok Δ |
|---|---|---|---|---|---|
| **`2,048` tokens** | `62.50%` / `1,114.1` (`1,285.9`) (`24.3%`) | **`75.50%`** / **`594.2`** (`788.7`) (`9.2%`) | **`+13.00 pp`** (`p = 0.0001`) | **`-46.7%` (`1.87x`)** (`p = 0.0001`) / `-38.7%` (`1.63x`) | `+6.25 pp` (`p=0.2252` n.s.) / **`-49.9%`** (`-41.4%`) |
| **`4,096` tokens** | `70.00%` / `1,412.0` (`1,602.4`) (`15.0%`) | **`79.17%`** / **`729.0`** (`924.8`) (`4.0%`) | **`+9.17 pp`** (`p = 0.0006`) | **`-48.4%` (`1.94x`)** (`p = 0.0001`) / `-42.3%` (`1.73x`) | `+2.92 pp` (`p=0.5286` n.s.) / **`-53.9%`** (`-47.1%`) |
| **`8,192` tokens** | `76.83%` / `1,796.7` (`1,993.3`) (`6.7%`) | **`81.17%`** / **`805.1`** (`1,002.2`) (**`1.0%`**) | `+4.33 pp` (`p = 0.0978` n.s.) | **`-55.2%` (`2.23x`)** (`p = 0.0001`) / `-49.7%` (`1.99x`) | `-5.42 pp` (`p=0.2147` n.s.) / **`-64.7%`** (`-58.3%`) |

Key takeaway: even at `4,096` max output tokens `Arm B R3` still beats `Base` by `+9.17 pp` (`p = 0.0006`; `fresh80` `70.42% -> 73.33%`, `p = 0.5286` n.s.) while cutting Harmony `analysis` tokens **`-48.4%`** (`1,412.0 -> 729.0`, `p = 0.0001`) and total output tokens **`-42.3%`** (`1,602.4 -> 924.8`). At `8,192` max output tokens, `Base` recovers accuracy (`76.83%` `combined200`, `80.00%` `fresh80`) by spending `1,796.7` mean Harmony `analysis` / `1,993.3` total output tokens (`2,007.3` `analysis` / `2,215.6` total on `fresh80`, still `6.7%` truncated on `combined200`), whereas `Arm B R3@8192` reaches `81.17%` (`+4.33 pp`, `p = 0.0978` n.s.; `dev120` `85.56%`, `+10.83 pp`, `p = 0.0006`; `ood120` `99.17%`) at **`-55.2%` (`2.23x` fewer) Harmony `analysis` tokens / `-49.7%` (`1.99x` fewer) total output tokens** — and on unseen `fresh80`, `74.58%` (`-5.42 pp`, `p = 0.2147` n.s.) at **`-64.7%` (`2.83x` fewer) Harmony `analysis` tokens (`2,007.3 -> 709.0`, `p = 0.0001`) / `-58.3%` (`2.40x` fewer) total output tokens (`2,215.6 -> 923.6`)** with `0.0%` truncation. Cross-budget comparison (`combined200`): **`Arm B R3@2048` (`75.50%`, `594.2` `analysis` / `788.7` total tok) beats `Base@4096` (`70.00%`, `1,412.0` `analysis` / `1,602.4` total tok) by `+5.50 pp` at `2.38x` fewer Harmony `analysis` (`2.03x` fewer total output) tokens, and `Arm B R3@4096` (`79.17%`, `729.0` `analysis` / `924.8` total tok) beats `Base@8192` (`76.83%`, `1,796.7` `analysis` / `1,993.3` total tok) by `+2.33 pp` at `2.46x` fewer Harmony `analysis` (`2.16x` fewer total output) tokens.**

### Per-Domain Adaptive Token Allocation (`combined200`, `medium @ 2048`)

| Domain | `Base (med)` Acc / `analysis` (`total`) Tok (Trunc) | `Arm A R2 (med)` Acc / `analysis` (`total`) Tok (Trunc) | `Arm B R3 (med)` Acc / `analysis` (`total`) Tok (Trunc) | Delta vs `Base (med)` |
|---|---|---|---|---|
| **`py_algo`** | `76.67%` / `775.5` (`1,122.3`) (`11.3%`) | `84.00%` / `558.4` (`940.7`) (`2.7%`) | **`88.67%`** / **`149.2`** (`546.5`) (**`0.0%`**) | **`+12.00 pp`**, **`-80.8%` `analysis` (`5.20x`)** / `-51.3%` `total` |
| **`sql_analytics`** | `61.33%` / `936.4` (`1,192.1`) (`8.0%`) | `79.33%` / `849.7` (`1,122.8`) (`3.3%`) | **`84.67%`** / **`289.5`** (`557.8`) (**`0.0%`**) | **`+23.33 pp`**, **`-69.1%` `analysis` (`3.23x`)** / `-53.2%` `total` |
| **`or_constraints`** | `31.33%` / `1,763.9` (`1,782.6`) (`66.7%`) | `32.67%` / `1,724.6` (`1,743.9`) (`65.3%`) | **`54.67%`** / **`1,367.9`** (`1,406.5`) (**`36.0%`**) | **`+23.33 pp`**, **`-22.5%` `analysis`** / `-21.1%` `total`, `-30.67 pp` trunc |
| **`json_policy`** | `80.67%` / `980.4` (`1,046.7`) (`11.3%`) | **`84.00%`** / `922.8` (`992.5`) (`5.3%`) | `74.00%` / `570.3` (`644.0`) (`0.7%`) | `-6.67 pp`, `-41.8%` `analysis` / `-38.5%` `total`, `-10.67 pp` trunc |

### 4-Pillar Hard General Capability Retention (`n = 170`, Greedy `medium @ 2048`, Zero-Shot)

Evaluated in stock `halo:vllm-0.32.0` (`projects/ft_gpt_oss/eval_general_capability_hard.py` + `gencap_hard_suite.py`; artifact `competition/artifacts/general_cap_hard_170.json`) across all four general-capability pillars — **Math**, **General Knowledge**, **Tool Use**, and **Instruction Following** (`McNemar` exact two-sided test for accuracy; `B = 10,000` paired sign-flip permutation test for Harmony `analysis` tokens; `total output` means computed across per-item `samples[*].total_tokens` in the same JSON):

| General Capability Pillar | `Base (med)` Pass (`Trunc`) | `Arm B R3 (med)` Pass (`Trunc`) | Acc Delta (`McNemar p`) | Harmony `analysis` Tok (`Base -> Arm B R3`) | Total Output Tok (`Base -> Arm B R3`) |
|---|---:|---:|---:|---:|---:|
| **Hard Multi-Step Math** (`n = 50`) | `49/50` (`98.0%`, `1` tr) | **`50/50`** (**`100.0%`**, `0` tr) | **`+2.00 pp`** (`p = 1.0000`) | `237.3 -> 132.5` (**`-44.2%`**, `p = 0.0001`) | `254.7 -> 148.6` (`-41.6%`) |
| **Graduate STEM/CS Knowledge** (`n = 40`) | `39/40` (`97.5%`, `0` tr) | **`39/40`** (**`97.5%`**, `0` tr) | **`0.00 pp`** (`0` flips, `p = 1.0000`) | `164.6 -> 96.0` (**`-41.6%`**, `p = 0.0001`) | `261.0 -> 187.0` (`-28.3%`) |
| **8-Tool Enterprise Calling** (`n = 40`) | `34/40` (`85.0%`, `2` tr) | **`34/40`** (**`85.0%`**, `0` tr) | **`0.00 pp`** (`p = 1.0000`) | `170.1 -> 64.6` (**`-62.0%` / `2.63x`**, `p = 0.0001`) | `228.7 -> 124.8` (`-45.4%`) |
| **Stacked 3-5 Constraint IFEval** (`n = 40`) | `33/40` (`82.5%`, `5` tr) | `29/40` (`72.5%`, `3` tr) | `-10.00 pp` (`p = 0.1250` n.s.) | `576.0 -> 399.2` (**`-30.7%`**, `p = 0.0002`) | `620.0 -> 442.6` (`-28.6%`) |
| **Overall 4-Pillar Total** (`n = 170`) | `155/170` (`91.18%`, `8` tr) | **`152/170`** (`89.41%`, **`3` tr**) | **`-1.76 pp`** (`p = 0.5488` n.s.) | `284.1 -> 170.7` (**`-39.9%`**, `p = 0.0001`) | `336.0 -> 221.2` (`-34.2%`) |

Zero-shot conciseness transfers across all four general pillars (**`-39.9%`** mean / `-40.7%` median Harmony `analysis` tokens, **`-34.2%`** mean total output tokens [`336.0 -> 221.2`, median `232.5 -> 161.0`], `-62.5%` fewer truncations) with exact parity or improvement on Math (`50/50`), General Knowledge (`39/40`, zero item flips), and 8-Tool Calling (`34/40`, `2.63x` fewer `analysis` / `1.83x` fewer total output tokens, zero truncations).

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
#    run_unified_eval.py constructs an IN-PROCESS vllm.LLM engine (no separate `vllm serve` server required)
#    and MUST be invoked inside halo:vllm-0.32.0 with FT_GPT_OSS_ISOLATION=bwrap.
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

**Hardware & runtime:** Needs `1x NVIDIA B200` (`180 GiB / 192 GB`, `~45` minutes for the full 3-round Iterative Offline GRPO training pipeline across `halo:vllm-0.32.0` and `halo:blackwell-1.3.0`; `~4` minutes for unified 3-seed evaluation inside `halo:vllm-0.32.0`). On restricted Docker hosts needing user namespaces for `bwrap`, pass `--security-opt apparmor=unconfined` (or set `FT_GPT_OSS_ISOLATION=auto` for the secret-stripped subprocess fallback).

**No-Docker per-phase container handoff:** When host `docker` / Docker-in-Docker is unavailable (e.g., Slurm, Kubernetes, Modal, or separate containers sharing a mounted filesystem `$VOL`), leave `VLLM_IMAGE_EXEC` and `TRAIN_IMAGE_EXEC` unset and execute each phase inside its matching image with identical `OUT_ROOT` and `ROLL_ROOT`:

```bash
# Once (CPU or inside public.ecr.aws/whitecircle/halo:vllm-0.32.0):
FT_GPT_OSS_ISOLATION=bwrap bash projects/ft_gpt_oss/run_iterative_pipeline.sh --phase data

# Repeat for r = 1, 2, 3 over shared filesystem $VOL:
# (a) Inside public.ecr.aws/whitecircle/halo:vllm-0.32.0 (in-process vllm.LLM + bwrap rollout & scoring; seeds 101 / 202 / 303):
OUT_ROOT="$VOL/checkpoints" ROLL_ROOT="$VOL/rollouts" FT_GPT_OSS_ISOLATION=bwrap \
  bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round "$r" --phase rollout

# (b) Inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 (Offline GRPO training + auto-merge via merge_expert_lora_on_save: true):
OUT_ROOT="$VOL/checkpoints" ROLL_ROOT="$VOL/rollouts" \
  bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round "$r" --phase train
```

Note that `run_iterative_pipeline.sh` has `--phase {data|rollout|train|all}` (no separate `--phase merge` flag): grouped MoE + attention LoRA weights are merged automatically into a standalone BF16 HF checkpoint (`$OUT_ROOT/arm_b_r${r}/checkpoint-*`) during `--phase train` because `projects/ft_gpt_oss/configs/offline_grpo_gptoss.yaml` sets `merge_expert_lora_on_save: true`. At train time the script copies that base YAML to `$OUT_ROOT/configs/arm_b_r${r}.yaml` and overrides `model_name_or_path`, `learning_rate` (`6.0e-6`, `1.0e-5`, `1.0e-5`), `kl_beta` (`0.05`, `0.03`, `0.03`), `dataset`, and `output_dir`.

**Dataset vs. rolling-round offline-GRPO training files:** The HF dataset repo (`abhinandanbuilds/ft-gpt-oss-harmony-verify`) publishes the deterministic **prompt splits** (`data/{train,dev,fresh_unseen,ood_retention,pilot}.jsonl`) and the unified 2K eval artifact (`eval/bootstrap_95ci_report.json`). The 3 iterative offline-GRPO rounds train on **scored on-policy completions** dynamically generated from `data/train.jsonl` (`320 × G=8 = 2,560` rollouts/round, `temperature=0.6`, `top_p=0.95`, `max_tokens=2048`, `effort=medium`, R1 seed `101` with `--arm both`, R2 seed `202` with `--arm arm_b`, R3 seed `303` with `--arm arm_b`) and written to `$ROLL_ROOT/{round1_base,round2_arm_b,round3_arm_b}/offline_grpo_arm_b.jsonl`. Those intermediate rolling-round completion JSONLs were ephemeral on the Modal Volume and are **not** stored locally or uploaded to HF Hub (so no per-round JSONL SHA-256 hashes are reported); the `--phase rollout` commands above reconstruct them directly from `train.jsonl` (`sha256=d85dd2d44996d3dcb0d992003053e8bf0ba9e46f4c225be4cd89a27baad27ad4`) and those fixed seeds.

**Base model & tokenizer revision:** Both base model weights and tokenizer were loaded from `unsloth/gpt-oss-20b-BF16` at its default HF Hub `main` revision as of `2026-12-04`; no immutable commit SHA was pinned or logged in `configs/offline_grpo_gptoss.yaml` or the runtime artifacts at training time. To pin a specific revision during reproduction, pre-download it locally (`hf download unsloth/gpt-oss-20b-BF16 --revision <commit_sha> --local-dir /path/to/gpt-oss-20b-bf16`) and pass `BASE_MODEL=/path/to/gpt-oss-20b-bf16` to `run_iterative_pipeline.sh` (and `--model /path/to/gpt-oss-20b-bf16` to `run_unified_eval.py`; Halo's `offline.py` also honors YAML `model_revision: <commit_sha>`).

## Platforms used

- **Modal (`modal`):** Orchestrated the entire iterative post-training and evaluation pipeline via [`projects/ft_gpt_oss/modal_orchestrator.py`](https://github.com/awesome-pro/halo/blob/ft-gpt-oss/projects/ft_gpt_oss/modal_orchestrator.py) and [`projects/ft_gpt_oss/run_iterative_pipeline.sh`](https://github.com/awesome-pro/halo/blob/ft-gpt-oss/projects/ft_gpt_oss/run_iterative_pipeline.sh) on a single serverless NVIDIA B200 (`180 GiB (192 GB)`) sharing one persistent Modal Volume (`halo-ft-gpt-oss-vol`) across two official stock Halo images — `modal.Sandbox` running `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (`25k–35k` tok/s with `bwrap` isolation across `12,800` scored arm-round training rollouts [`5 × 2,560`: Arm A R1/R2 + Arm B R1/R2/R3, from `4 × 2,560 = 10,240` unique vLLM passes since R1 Base is dual-scored via `--arm both`; `3 × 2,560 = 7,680` for shipped Arm B R1–R3], `14,400` verified evaluation rollouts [`10,560` across 2K + `high@4096` and `3,840` across the 4K/8K budget sweep], and `340` 4-pillar Hard GenCap items) and `modal.Function` running `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` for Halo Offline GRPO with FlashAttention-4 and live frozen attention sinks — completing the full multi-arm research program end-to-end in `~3.0` B200 GPU-hours (`~$19` total Modal spend).
- **Hugging Face Hub:** Hosting merged BF16 checkpoint (`abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo`) and deterministic benchmark dataset (`abhinandanbuilds/ft-gpt-oss-harmony-verify`).

## What it builds on

- White Circle Halo Offline GRPO and GPT-OSS Cookbook (`agent-docs/models/gpt-oss.md`, `agent-docs/training-methods/grpo/offline.md`) on stock Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `unsloth/gpt-oss-20b-BF16` with zero Halo core edits.

## Third-party materials

| Material / Component | Identifier / Version | Role | License |
|---|---|---|---|
| Base model & tokenizer | `unsloth/gpt-oss-20b-BF16` (default HF `main` revision as of `2026-12-04`; commit SHA unpinned/unlogged at train time) | Base model weights & tokenizer | Apache-2.0 |
| Framework & images | `whitecircle/halo` `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), `halo:blackwell-1.3.0`, `halo:vllm-0.32.0` | Unmodified Offline GRPO training & vLLM serving | Halo License (Apache-2.0 + White Circle Supplemental Terms) |
| Procedural benchmark & verifiers | `HarmonyBench-Verify` (`abhinandanbuilds/ft-gpt-oss-harmony-verify`, `projects/ft_gpt_oss/{domains,verifier,build_dataset}.py`) | 640 deterministic tasks & local verifiers (zero external LLM teachers) | Apache-2.0 |
| 170-item Hard GenCap evaluator | `projects/ft_gpt_oss/eval_general_capability_hard.py` + `projects/ft_gpt_oss/gencap_hard_suite.py` | Zero-shot 4-pillar general capability check (`embedded_hard_math_50` offline math + 40 stacked IFEval-style + 40 STEM/CS MCQA + 40 8-tool calling, adapted from our shared `ft-gemma` suite; exact 170 task IDs matching `general_cap_hard_170.json`) | Apache-2.0 |

## Limits

1. Multi-step `Decimal` rounding (`json_policy`) drops `-6.67 pp` from Base (`80.67% -> 74.00%`) under 3-round conciseness pressure (`-41.8%` Harmony `analysis` tokens / `-38.5%` total output tokens, `11.3% -> 0.7%` truncation), whereas `Arm A R2` reaches `84.00%` at `922.8` `analysis` / `992.5` total output tokens — showing mental decimal arithmetic benefits from explicit scratchpad tokens or a calculator tool.
2. **Budget-cap sensitivity & `fresh80` accuracy uncertainty:** Token compression is consistent across every budget and split (Harmony `analysis` tokens: `-46.7%` at 2K, `-48.4%` at 4K, `-55.2%` at 8K on `combined200`; `-49.9% / -53.9% / -64.7%` on `fresh80`, all `p = 0.0001`; matching total output tokens: `-38.7% / -42.3% / -49.7%` on `combined200` and `-41.4% / -47.1% / -58.3%` on `fresh80`), whereas accuracy gains depend on the serving cap. At 2K (`+13.00 pp`, `p = 0.0001`) and 4K (`+9.17 pp`, `p = 0.0006`), `Arm B R3` beats `Base` significantly because `Base` truncates heavily (`24.3% / 15.0%`); at 8K, `Base` recovers to `76.83%` `combined200` (`80.00%` on unseen `fresh80` vs `74.58%`, `-5.42 pp`, `p = 0.2147` n.s.) by spending `1,796.7` mean `analysis` / `1,993.3` total output tokens (`2,007.3` `analysis` / `2,215.6` total on `fresh80`). On `fresh80` alone (`n=80`), accuracy differences are statistically non-significant across all three budgets (`+6.25 pp` `p=0.2252` at 2K, `+2.92 pp` `p=0.5286` at 4K, `-5.42 pp` `p=0.2147` at 8K) — so on unseen schemas the confirmed effect is `2.0x–2.8x` Harmony `analysis` compression (`1.7x–2.4x` total output compression) with truncation elimination (`7.5% -> 0.0%` at 8K).
3. At `effort=low`, `Arm B R3` trades `-3.33 pp` on `ood120` (`99.17% -> 95.83%`, `p = 0.0031`) for `-52.7%` Harmony `analysis` (`-51.3%` total output) tokens; the primary shipped operating point `Arm B R3 (medium)` keeps `99.44%` OOD accuracy (`358/360`) with `-29.0%` fewer OOD Harmony `analysis` (`-28.3%` total output) tokens.
4. On our 170-item 4-pillar Hard General Capability check, `Arm B R3` matches or beats Base on Math (`50/50` vs `49/50`), General Knowledge (`39/40` vs `39/40`), and 8-Tool Calling (`34/40` vs `34/40`) at `-41.6%` to `-62.0%` fewer Harmony `analysis` tokens (`-28.3%` to `-45.4%` total output tokens), with a non-significant 4-item dip confined to character/word-counting stacked IFEval (`33/40 -> 29/40`, McNemar exact `p = 0.1250`; overall `155/170 -> 152/170`, `p = 0.5488`; `-39.9%` `analysis` / `-34.2%` total output tokens overall).
5. Training used iterative offline rounds on a single B200 rather than multi-node async online GRPO.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-04
