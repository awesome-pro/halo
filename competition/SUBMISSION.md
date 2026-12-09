# Submission — Curing Budget-Cap Overthinking in `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` via Calibrated SFT + Verifiable Offline GRPO

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) -> `abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr` (`Arm C-R1`, merged BF16, 13 shards)
- Dataset: `abhinandanbuilds/ft-nemotron-budget-rlvr-dataset` (`rev 36a84cc2b2016b47bafec015b50446cab710b0ad`; 100% deterministic local Python generators & verifiers, zero external teacher APIs)
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`0` edits to `halo/` or `scripts/`)

## Summary

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, hybrid 23 Mamba-2 + 23 MoE + 6 Attention layers, 31.6B total / ~3B active) is designed for high-throughput reasoning, yet suffers from a severe **serving-budget overthinking collapse** under practical `2K–6K` token ceilings:
- Disabling thinking (`enable_thinking=False @ 2K`) collapses accuracy to **`5.09%`** on our 72-task suite (`1.39%` on disjoint-vocabulary `mamba_lcr_48`) — chain-of-thought is strictly necessary.
- Explicit conciseness prompting (`enable_thinking=True` + `<=800`-token cap instruction @ `4K`, Gate 1B `n=48` pilot: 24 `mamba_lcr` + 24 `systems_code`) is ignored (**`14.58%` [`7/48`] pass**, **`85.42%` [`41/48`] truncated**).
- Default thinking truncates **`100.0% / 98.6% / 69.4%`** at `2K / 4K / 6K` (**`0.0% / 1.4% / 30.1%` pass**), and even **`14,500` tokens** truncates **`83.3%`** (`20/24`) of our held-out `systems_code_24` slice (`13,358` mean tokens) — whereas whenever Base finishes in pilot thinking probes it scores **`98.8%` (`80/81`)**.

We target this serving-budget failure directly in **stock White Circle Halo `1.3.0`** on **`1× NVIDIA B200`** by adapting **all three hybrid block kinds** (`q/k/v/o_proj` Attention + `in_proj/out_proj` Mamba-2 + `128 × 23` routed MoE `up_proj/down_proj` via Halo's native grouped expert-LoRA `r=32, alpha=64`, folded via `merge_expert_lora_on_save: true` into a stock BF16 checkpoint):
1. **Stage-1 Calibrated Structured-CoT SFT (`Arm B2`, `1.5` epochs, `lr=4.5e-5`, `300` procedurally verified traces, `checkpoint-23`):** breaks the infinite `<think>` spiral without over-compressing deep algorithmic CoT, lifting `6K` accuracy `+24.5 pp` (`30.1% → 54.6%`) and unlocking **`67/140` non-degenerate RLVR groups** (`29.6%` pass on `mamba_lcr` vs Base's `1.5%`). *(Note: `sft_train_300.jsonl` and `sft_train_300_cal.jsonl` contain identical 300-row data; `Arm B` vs. `Arm B2` differ strictly in schedule: `3.0 ep / lr=1e-4` vs. `1.5 ep / lr=4.5e-5`.)*
2. **Stage-2 Verifiable Offline GRPO (`Arm C-R1`, `dapo`, `kl_beta=0.05` `ReferenceMode.ADAPTERS_OFF`, `2` epochs, `lr=4e-5`, `840` on-policy `Arm B2` rollouts [`58` LCR + `67` code + `15` math, `seed_offset=2000`, `sha256=5ff3363f...`]):** optimizes an anti-hackable length-disciplined verifiable reward (`0.0` for any wrong or truncated rollout; `1.0` for passing within target budget decaying smoothly to `0.65` at `4,096` tokens).

**Honest scope of gains:** Our accuracy improvements under `2K–6K` serving budgets come primarily from curing Base's truncation wall (`69.4% → 28.2%` @ 6K, `56.9% → 4.2%` on `mamba_lcr_48`, `15.0% → 5.6%` on 340-item GenCap @ 2K). Among non-truncated completions, Base stays slightly higher or comparable (`100.0%` vs `92.0%` on `mamba_lcr_48` @ 6K; `97.58%` vs `96.57%` on 340-item GenCap @ 2K) — proving the method improves **serving-budget reasoning efficiency & finish reliability**, not unbounded base knowledge.

## 5-Arm Causal Ablation (`vLLM 0.32.0`, 1× B200, 3 Seeds × 72 Tasks = 216 Paired Trials / Budget)

| Arm | Held-Out `72` @ `2K` | Held-Out `72` @ `4K` | `mamba_lcr_48` @ `4K` | Held-Out `72` @ `6K` | `mamba_lcr_48` @ `6K` (Non-Trunc) | Held-Out `systems_code_24` @ `6K` | Mean Tok @ `6K` | 340-Item Capability Suite (`@ 2K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`no-think @ 2K`) | `5.09%` | — | `1.39%` *(2K)* | — | — | `12.50%` *(2K)* | `497` *(2K)* | — |
| Base (`thinking`) | `0.00%` | `1.39%` | `0.69%` | `30.09%` | `43.06%` (`100.0%` nt) | `4.17%` | `5,860` | `83.24%` (`97.6%` nt, `913` tok, `15.0%` tr) |
| **Arm A** (Pure GRPO from Base) | `0.00%` | `2.78%` | `2.08%` | `28.70%` | `38.19%` (`98.2%` nt) | `9.72%` | `5,849` | `82.94%` (`914` tok, `14.4%` tr) |
| **Arm B** (3-ep Aggressive SFT) | **`55.09%`** | **`54.63%`** | **`79.17%`** | `54.17%` | `78.47%` (`78.5%` nt) | `5.56%` | `539` | *(over-compressed CoT ablation)* |
| **Arm B2** (1.5-ep Calibrated SFT) | `0.46%` | `30.09%` | `41.67%` | `54.63%` | `75.00%` (`96.4%` nt) | `13.89%` | `4,915` | `88.82%` (`96.5%` nt, `763` tok, `7.9%` tr) |
| **Arm C-R1 (Shipped: B2 + Offline GRPO)** | `4.17%` | `42.59%` | `61.81%` | **`63.43%`** | **`88.19%`** (`92.0%` nt) | `13.89%` *(n.s.)* | **`4,431`** | **`91.47%`** (`96.6%` nt, `664` tok, `5.6%` tr) |

*2K budget note:* At the tight `2,048`-token ceiling, `Base` (`0.00%`, `100.0%` trunc), `Arm A` (`0.00%`, `100.0%` trunc), `Arm B2` (`0.46%`, `99.1%` trunc), and `Arm C-R1` (`4.17%`, `95.8%` trunc) all remain heavily budget-constrained, while over-compressed `Arm B` hits `55.09%` (`1.39%` trunc; `Arm C-R1` vs `Arm B` `-50.93 pp`, `p = 5.12e-13` @ 2K; `-12.04 pp`, `p = 0.0095` @ 4K). At `6K`, `Arm C-R1` overtakes `Arm B` (`+9.26 pp`, `p = 0.0362`).

### Exact Task-Level Paired Statistics ([stats_report.json](artifacts/stats_report.json) & [trials/](artifacts/trials/))
All primary `p`-values below are **exact two-sided task-level paired sign-flip permutation `p`-values (`p_task_exact`)** treating each unique task as one independent cluster (avoiding correlated multi-seed inflation), alongside 10,000-resample task-cluster bootstrap 95% CIs:
- **`Arm C-R1` vs Base @ `6K` (`n=72` tasks):** **`+33.33 pp`** (`30.09% → 63.43%`, CI `[+25.0, +42.1]`, tasks `+38/-1`, **`p = 5.09e-11`**); disjoint-vocab `mamba_lcr_48` **`+45.14 pp`** (`43.06% → 88.19%`, tasks `+34/-1`, **`p = 7.57e-10`**, `incident=97.9%`, `ledger=87.5%`, `policy=79.2%`, `4.2%` trunc, `1.54×` fewer tok `5,762 → 3,744`); previously evaluated held-out `systems_code_24` `+9.72 pp` (`4.17% → 13.89%`, tasks `+4/-0`, **suggestive task-level `p = 0.125` n.s. at `n=24`**).
- **`Arm C-R1` vs Base @ `4K` (`n=72` tasks):** **`+41.20 pp`** (`1.39% → 42.59%`, CI `[+32.4, +50.0]`, tasks `+44/-1`, **`p = 7.39e-13`**); `mamba_lcr_48` **`+61.11 pp`** (`0.69% → 61.81%`, tasks `+43/-0` zero task regressions, **`p = 2.27e-13`**).
- **Causal RLVR Isolation (`Arm C-R1` vs Stage-1 `Arm B2`):** **`+12.50 pp`** @ `4K` (`p = 0.00230`; `+20.14 pp` on `mamba_lcr_48`, `p = 0.00078`) and **`+8.80 pp`** @ `6K` (`p = 0.0166`; `+13.19 pp` on `mamba_lcr_48`, `p = 0.0125`).
- **Causal Warm-Start Proof (`Arm C-R1` vs `Arm A` Pure GRPO):** **`+39.81 pp`** @ `4K` (`p = 7.96e-13`) and **`+34.72 pp`** @ `6K` (`p = 3.09e-11`), linked to Base yielding only `16/90` (`17.8%`) non-degenerate groups vs `67/140` (`47.9%`) after calibrated SFT.
- **SFT Over-Compression Tradeoff (`Arm C-R1` vs `Arm B` Aggressive 3-ep SFT):** `Arm B` compresses `mamba_lcr_48` to `339` tokens (`338.6` mean, `79.2%` @ 4K) — outperforming `Arm C-R1` at `2K` (`55.09%` vs `4.17%`) and `4K` (`Arm C-R1` vs `Arm B` `-12.04 pp`, `p = 0.0095`) — but collapses coding `<think>` to `median 328.5` chars at `6K` / `321.5` at `4K` (`min 111`, `max 3,589`; `5.56%` on `systems_code_24`). `Arm C-R1` beats `Arm B` at `6K` by **`+9.26 pp`** (`63.43%` vs `54.17%`, task-level **`p = 0.0362`**).

## 340-Item Frozen Capability Suite (`@ 2,048` Tokens, Greedy — 100% Zero-Shot)

| Capability Pillar (committed `projects/ft_nemotron/data/gencap_340.jsonl`) | Base (`Nemotron-3.5`) | Arm A | Arm B2 | **Arm C-R1 (Shipped)** | Paired Gain vs Base (Task-Level Exact `p`) | Token Compression |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K (`100`)** | `89.0%` (`670` tok) | `90.0%` | `92.0%` | **`97.0%`** (`483` tok) | **`+8.00 pp`** (`+8/-0`, `p=0.0078`) | **`1.39×`** (`-27.9%`) |
| **MMLU (`100`, 19 subjects)** | `76.0%` (`765` tok) | `78.0%` | `83.0%` | **`83.0%`** (`609` tok) | **`+7.00 pp`** (`+8/-1`, `p=0.0391`) | **`1.26×`** (`-20.3%`) |
| **HumanEval (`80`, isolated exec)** | `82.5%` (`1,200` tok) | `83.8%` | `85.0%` | **`91.25%`** (`711` tok) | **`+8.75 pp`** (`+8/-1`, `p=0.0391`) | **`1.69×`** (`-40.8%`) |
| **Custom IFEval-Style (`60`)** | `86.7%` (`1,183` tok) | `78.3%` | `98.3%` | **`96.67%`** (`992` tok) | `+10.00 pp` (`+8/-2`, `p=0.109` n.s.) | **`1.19×`** (`-16.2%`) |
| **Overall Suite (`340`)** | **`83.24%`** (`97.6%` nt, `15.0%` tr) | `82.94%` | `88.82%` | **`91.47%`** (`96.6%` nt, `5.6%` tr) | **`+8.24 pp`** (`+32/-4`, **`p=1.94e-06`**) | **`1.38×`** (`913→664` tok) |

*Scope note:* The 340-item capability suite consists of HumanEval (`80`) + custom IFEval-style programmatic constraints (`60`) + GSM8K (`100`) + MMLU (`100`), and does not include a separate tool-calling pillar.

## Reproducibility

```bash
# 1. Verify all 11 deterministic local test suites (oracles, 0% overlap, frozen gencap SHA-256, task-level stats)
python3 -m pytest -v projects/ft_nemotron/tests/

# 2. Dry-run or execute the two-container Halo 1.3.0 retrain pipeline on 1x B200 (~45 min)
#    (USE_ARCHIVED_ROLLOUTS=1 fetches SHA-verified archived Arm B2 rollouts; set =0 to regenerate fresh with seed_offset=2000)
bash projects/ft_nemotron/run_pipeline.sh --dry-run
OUT_ROOT=checkpoints/ft-nemotron DATA_ROOT=data/ft-nemotron bash projects/ft_nemotron/run_pipeline.sh

# 3. Clean-checkout judge evaluation (auto-launches vLLM with measured flags or honors VLLM_SERVER_URL)
#    Defaults to fail-closed --isolation bwrap (errors out if bwrap is unavailable; pass --isolation auto|none only explicitly)
bash projects/ft_nemotron/run_eval.sh \
  --model abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr \
  --arm arm_c_r1 --budgets 2048,4096,6144 --seeds 101,202,303 \
  --isolation bwrap --eval-jsonl projects/ft_nemotron/data/eval_72_tasks.jsonl --out-dir eval_out

#    Single-seed smoke run or fresh judge-supplied replacement suite:
bash projects/ft_nemotron/run_eval.sh \
  --model abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr \
  --arm judge_fresh --budgets 6144 --seeds 101 \
  --isolation bwrap --eval-jsonl /path/to/fresh_tasks.jsonl --out-dir eval_fresh --skip-gencap

# 4. Recompute every task-level p-value and 95% CI directly from committed per-trial logs
python3 -m projects.ft_nemotron.stats_eval \
  --eval-dir competition/artifacts/trials --gencap-dir competition/artifacts/trials \
  --shipped-arm arm_c_r1 --out /tmp/recomputed_stats.json
```

### Frozen 72-Task Suite & Custom `--eval-jsonl` Schema

The committed headline evaluation artifact [`projects/ft_nemotron/data/eval_72_tasks.jsonl`](../projects/ft_nemotron/data/eval_72_tasks.jsonl) (`72` unique tasks, `965,092` bytes, SHA-256 `c2fc1462544d581ed5cb76684755093f3e4a79413494288de3f5e9deb8ea4656`) is a verbatim export of `build_mamba_lcr_eval_48(seed=9001)` (`48` disjoint-vocabulary `mamba_lcr` tasks) + `build_systems_code_pilot_24()` (`24` held-out `systems_code` tasks), verified to match all `72` unique `task_id`s in `competition/artifacts/trials/*.jsonl`. When `--eval-jsonl` points to this frozen file, `eval_suite.py` verifies its SHA-256 before calling vLLM; when omitted, `eval_suite.py` builds the identical 72 tasks in memory; when pointed at any external JSONL, judges can evaluate arbitrary brand-new unseen tasks (and single-seed runs via `--seeds 101`). Both `isolation_requested` and the resolved `isolation_backend` (`bwrap` vs `rlimit_subprocess`, or `in_process_json` for `mamba_lcr` per-trial rows) are written to `{arm}__summary.json` and each `{arm}__b{budget}.jsonl` trial line.

| `track` | `lang` | Required JSONL fields | Optional metadata fields (ignored at inference) |
| :--- | :---: | :--- | :--- |
| `mamba_lcr` | *(none)* | `task_id` (unique `str`), `track`, `family` (`str`), `prompt` (OpenAI chat messages `list`), `expected` (`dict`) | `oracle_output`, `sft_assistant` |
| `systems_code` | `python` | `task_id`, `track`, `family`, `prompt`, `lang`, `test_code` (`str` defining `run_tests(sol) -> {ok, passed, total, error}`) | `oracle_output` |
| `systems_code` | `sql` | `task_id`, `track`, `family`, `prompt`, `lang`, `setup_sql` (`str`), `oracle_sql` (`str`) | `oracle_output` |

## Platforms used

- **White Circle Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `public.ecr.aws/whitecircle/halo:vllm-0.32.0`): stock unmodified SFT and Offline GRPO trainers (`ADAPTERS_OFF` k3 KL, FA4, `causal_conv1d`, native grouped MoE expert-LoRA, `merge_expert_lora_on_save: true`).
- **Modal** ([projects/ft_nemotron/modal_orchestrator.py](../projects/ft_nemotron/modal_orchestrator.py)): serverless `1× NVIDIA B200` (180 GiB) Sandboxes + persistent `halo-ft-nemotron-vol` volume across all training, rollout collection, and 3-seed / capability evaluations (`~2.2 B200 GPU-hours`, `~$14` total personal spend).
- **Hugging Face Hub**: private dataset (`abhinandanbuilds/ft-nemotron-budget-rlvr-dataset`) and model (`abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr`).

## What it builds on

Built on stock White Circle Halo `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) with zero edits to `halo/` or `scripts/`, following Halo's Nemotron-H and Offline GRPO cookbooks (`agent-docs/models/nemotron-h.md`, `agent-docs/training-methods/grpo/offline.md`).

## Third-party materials

| Material / Component | Identifier / Version | Role | License |
|---|---|---|---|
| Base model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) | Base model weights | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) |
| Framework & images | `whitecircle/halo` `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), `halo:blackwell-1.3.0`, `halo:vllm-0.32.0` | Unmodified SFT / Offline GRPO training & vLLM serving | Halo License (Apache-2.0 + White Circle Supplemental Terms) |
| GSM8K subset | `openai/gsm8k` (`100` frozen items in `gencap_340.jsonl`) | Zero-shot math evaluation only | MIT |
| MMLU subset | `cais/mmlu` (`100` frozen items across 19 subjects in `gencap_340.jsonl`) | Zero-shot general knowledge evaluation only | MIT |
| HumanEval subset | `openai/openai_humaneval` (`80` frozen items in `gencap_340.jsonl`) | Zero-shot coding evaluation only | MIT |
| Original code, splits & custom IFEval-style items | `projects/ft_nemotron/`, `abhinandanbuilds/ft-nemotron-budget-rlvr-dataset` (incl. `60` custom IFEval-style items) | Deterministic generators, verifiers, rollouts & eval harness | Apache-2.0 |

## Limitations

1. **Serving-budget efficiency vs. unbounded capability:** Accuracy gains at `2K/4K/6K` come primarily from eliminating truncation; among completions that finish within budget, Base stays slightly higher or comparable (`100.0%` vs `92.0%` on `mamba_lcr_48` @ 6K; `97.58%` vs `96.57%` on 340-item GenCap @ 2K), and unbounded `12K–16K` comparisons were not run.
2. **Benchmark & sample-size boundaries:** `mamba_lcr_48` uses disjoint-vocabulary entities on the same 3 reconciliation templates as training; `systems_code_24` is a previously evaluated held-out coding slice (shared with Gate 1 diagnostics, never trained on — distinct from genuinely fresh judge-supplied tasks, which can be dropped into `run_eval.sh` via `--eval-jsonl`) whose `+9.72 pp` lift at `6K` is suggestive (`task-level p = 0.125` n.s.) with `76.4%` truncation still open after 1 RL round. Our 340-item capability suite consists of HumanEval (`80`) + custom IFEval-style programmatic constraints (`60`) + GSM8K (`100`) + MMLU (`100`), and does not include a separate tool-calling pillar.
3. **SFT over-compression tradeoff:** Aggressive 3-epoch short-CoT SFT (`Arm B`) scores higher on `mamba_lcr_48` at `2K/4K` (`79.2%` vs `61.8%` @ 4K) by forcing 339-token traces, at the cost of collapsing `systems_code_24` to `5.56%`; `Arm C-R1` beats `Arm B` at `6K` (`+9.26 pp`, `p = 0.0362`).
4. **Offline vs. online RL:** Halo `1.3.0` refuses online/async GRPO weight sync on `nemotron_h` (`weight_sync_refusal`), so all RLVR runs used Halo's official Offline GRPO pipeline (1 round before hitting personal Modal spend cap).

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-07
