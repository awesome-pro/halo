# Submission: Curing Budget-Cap Overthinking in `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` via Calibrated SFT + Verifiable Offline GRPO

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) -> `abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr` (`Arm C-R1`, merged BF16, 13 shards, `~59 GiB` / `63.16 GB`)
- Dataset: `abhinandanbuilds/ft-nemotron-budget-rlvr-dataset` (`rev 36a84cc2b2016b47bafec015b50446cab710b0ad`; local deterministic Python generators and verifiers, zero external teacher APIs)
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`0` edits to `halo/` or `scripts/`)

## Summary

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, hybrid 23 Mamba-2 + 23 MoE + 6 Attention layers, 31.6B total / ~3B active) stalls under `2K–6K` output ceilings from rambling inside `<think>`:
- Turning thinking off (`enable_thinking=False @ 2K`) drops accuracy to **`5.09%`** on our 72-task suite (`1.39%` on disjoint-vocabulary `mamba_lcr_48`), so chain-of-thought is required.
- Prompting for conciseness (`enable_thinking=True` + `<=800`-token cap @ `4K`, Gate 1B `n=48` pilot) is ignored: **`14.58%` (`7/48`) pass**, **`85.42%` (`41/48`) truncated**.
- Default thinking truncates **`100.0% / 98.6% / 69.4%`** at `2K / 4K / 6K` (`0.0% / 1.4% / 30.1%` pass). Even at `14,500` tokens, **`83.3%`** (`20/24`) of `systems_code_24` still truncates (`13,358` mean tokens). Yet whenever Base finishes in pilot probes, it scores **`98.8%` (`80/81`)**.

Using stock **White Circle Halo `1.3.0`** on **`1× NVIDIA B200`**, we adapt all three hybrid block kinds simultaneously: Attention (`q/k/v/o_proj`), Mamba-2 (`in_proj/out_proj`), and `128 × 23` routed MoE experts (`up_proj/down_proj` via grouped expert-LoRA `r=32, alpha=64`), folded via `merge_expert_lora_on_save: true` into a `~59 GiB` (`63.16 GB`) BF16 checkpoint:
1. **Stage-1 Calibrated Structured-CoT SFT (`Arm B2`, `1.5` epochs, `lr=4.5e-5`, `300` verified traces, `checkpoint-23`):** Breaks the `<think>` spiral without collapsing coding reasoning, raising `6K` pass@1 from `30.09%` to `54.63%` and lifting non-degenerate RLVR groups from `16/90` to **`67/140`** (`mamba_lcr` pass `1.5% → 29.6%`). *(`sft_train_300.jsonl` and `sft_train_300_cal.jsonl` have identical 300 rows; `Arm B` vs. `Arm B2` differ only in schedule: `3.0 ep / lr=1e-4` vs. `1.5 ep / lr=4.5e-5`.)*
2. **Stage-2 Verifiable Offline GRPO (`Arm C-R1`, `dapo`, `kl_beta=0.05` `ReferenceMode.ADAPTERS_OFF`, `2` epochs, `lr=4e-5`, `840` on-policy `Arm B2` rollouts [`58` LCR + `67` code + `15` math, `seed_offset=2000`, `sha256=5ff3363f...`]):** Uses a length-disciplined verifiable reward (`0.0` for wrong or truncated outputs; `1.0` for passes within target budget, decaying smoothly to `0.65` at `4,096` tokens).

**Scope of gains:** These are fixed-budget serving gains from cutting `<think>` truncations (`69.4% → 28.2%` @ 6K, `56.9% → 4.2%` on `mamba_lcr_48`, `15.0% → 5.6%` on 340-item GenCap @ 2K), not an increase in the unbounded reasoning ceiling. Among non-truncated completions, Base stays slightly higher or comparable (`100.0%` vs `92.0%` on `mamba_lcr_48` @ 6K; `97.58%` vs `96.57%` on 340-item GenCap @ 2K).

## 5-Arm Causal Ablation (`vLLM 0.32.0`, 1× B200, 3 Seeds × 72 Tasks = 216 Paired Trials / Budget)

| Arm | Held-Out `72` @ `2K` | Held-Out `72` @ `4K` | `mamba_lcr_48` @ `4K` | Held-Out `72` @ `6K` | `mamba_lcr_48` @ `6K` (Non-Trunc) | Held-Out `systems_code_24` @ `6K` | Mean Tok @ `6K` | 340-Item Capability Suite (`@ 2K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`no-think @ 2K`) | `5.09%` | — | `1.39%` *(2K)* | — | — | `12.50%` *(2K)* | `497` *(2K)* | — |
| Base (`thinking`) | `0.00%` | `1.39%` | `0.69%` | `30.09%` | `43.06%` (`100.0%` nt) | `4.17%` | `5,860` | `83.24%` (`97.6%` nt, `913` tok, `15.0%` tr) |
| **Arm A** (Pure GRPO from Base) | `0.00%` | `2.78%` | `2.08%` | `28.70%` | `38.19%` (`98.2%` nt) | `9.72%` | `5,849` | `82.94%` (`914` tok, `14.4%` tr) |
| **Arm B** (3-ep Aggressive SFT) | **`55.09%`** | **`54.63%`** | **`79.17%`** | `54.17%` | `78.47%` (`78.5%` nt) | `5.56%` | `539` | *(over-compressed CoT ablation)* |
| **Arm B2** (1.5-ep Calibrated SFT) | `0.46%` | `30.09%` | `41.67%` | `54.63%` | `75.00%` (`96.4%` nt) | `13.89%` | `4,915` | `88.82%` (`96.5%` nt, `763` tok, `7.9%` tr) |
| **Arm C-R1 (Shipped: B2 + Offline GRPO)** | `4.17%` | `42.59%` | `61.81%` | **`63.43%`** | **`88.19%`** (`92.0%` nt) | `13.89%` *(n.s.)* | **`4,431`** | **`91.47%`** (`96.6%` nt, `664` tok, `5.6%` tr) |

At `2K`, only over-compressed `Arm B` finishes reliably (`55.09%`, `1.39%` trunc vs `Arm C-R1` `4.17%`, `95.8%` trunc; `-50.93 pp`, `p = 5.12e-13`).

### Exact Task-Level Paired Statistics ([stats_report.json](artifacts/stats_report.json) & [trials/](artifacts/trials/))
Primary `p`-values are **exact two-sided task-level paired sign-flip permutation tests (`p_task_exact`)** clustered by unique task, with 10,000-resample task-cluster bootstrap 95% CIs:
- **`Arm C-R1` vs Base @ `6K` (`n=72`):** **`+33.33 pp`** (`30.09% → 63.43%`, CI `[+25.0, +42.1]`, `+38/-1` tasks, **`p = 5.09e-11`**). `mamba_lcr_48`: **`+45.14 pp`** (`43.06% → 88.19%`, `+34/-1`, **`p = 7.57e-10`**, `incident=97.9%`, `ledger=87.5%`, `policy=79.2%`, `4.2%` trunc, `1.54×` fewer tok `5,762 → 3,744`). Held-out `systems_code_24`: `+9.72 pp` (`4.17% → 13.89%`, `+4/-0`, `p = 0.125` n.s. at `n=24`).
- **`Arm C-R1` vs Base @ `4K` (`n=72`):** **`+41.20 pp`** (`1.39% → 42.59%`, CI `[+32.4, +50.0]`, `+44/-1` tasks, **`p = 7.39e-13`**); `mamba_lcr_48` **`+61.11 pp`** (`+43/-0`, **`p = 2.27e-13`**).
- **RLVR gain over Stage-1 SFT (`Arm C-R1` vs `Arm B2`):** **`+12.50 pp`** @ `4K` (`p = 0.00230`; `mamba_lcr_48` `+20.14 pp`, `p = 0.00078`) and **`+8.80 pp`** @ `6K` (`p = 0.0166`; `mamba_lcr_48` `+13.19 pp`, `p = 0.0125`).
- **Warm-start effect (`Arm C-R1` vs `Arm A` pure GRPO):** **`+39.81 pp`** @ `4K` (`p = 7.96e-13`) and **`+34.72 pp`** @ `6K` (`p = 3.09e-11`), because Base produces only `16/90` (`17.8%`) non-degenerate groups vs `67/140` (`47.9%`) after `Arm B2`.
- **Over-compression tradeoff (`Arm C-R1` vs `Arm B` 3-ep SFT):** `Arm B` beats `Arm C-R1` at `4K` (`54.6%` vs `42.59%`, `-12.04 pp`, `p = 0.0095`) by shrinking `mamba_lcr_48` to `338.6` mean tokens, but cuts coding `<think>` to median `328.5` chars @ `6K` (`321.5` @ `4K`, min `111`, max `3,589`), dropping `systems_code_24` to `5.6%`. At `6K`, `Arm C-R1` leads `Arm B` by **`+9.26 pp`** (`p = 0.0362`; `systems_code_24` `13.9%` vs `5.6%`).

## 340-Item Frozen Capability Suite (`@ 2,048` Tokens, Greedy, Zero-Shot)

| Capability Pillar (`projects/ft_nemotron/data/gencap_340.jsonl`) | Base (`Nemotron-3.5`) | Arm A | Arm B2 | **Arm C-R1 (Shipped)** | Paired Gain vs Base (Exact `p`) | Token Compression |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K (`100`)** | `89.0%` (`670` tok) | `90.0%` | `92.0%` | **`97.0%`** (`483` tok) | **`+8.00 pp`** (`+8/-0`, `p=0.0078`) | **`1.39×`** (`-27.9%`) |
| **MMLU (`100`, 19 subjects)** | `76.0%` (`765` tok) | `78.0%` | `83.0%` | **`83.0%`** (`609` tok) | **`+7.00 pp`** (`+8/-1`, `p=0.0391`) | **`1.26×`** (`-20.3%`) |
| **HumanEval (`80`, isolated exec)** | `82.5%` (`1,200` tok) | `83.8%` | `85.0%` | **`91.25%`** (`711` tok) | **`+8.75 pp`** (`+8/-1`, `p=0.0391`) | **`1.69×`** (`-40.8%`) |
| **Custom IFEval-Style (`60`)** | `86.7%` (`1,183` tok) | `78.3%` | `98.3%` | **`96.67%`** (`992` tok) | `+10.00 pp` (`+8/-2`, `p=0.109` n.s.) | **`1.19×`** (`-16.2%`) |
| **Overall Suite (`340`)** | **`83.24%`** (`97.58%` nt, `15.0%` tr) | `82.94%` | `88.82%` | **`91.47%`** (`96.57%` nt, `5.6%` tr) | **`+8.24 pp`** (`+32/-4`, **`p=1.94e-06`**) | **`1.38×`** (`913→664` tok, `-62.7%` tr) |

This suite covers HumanEval (`80`), custom IFEval-style constraints (`60`), GSM8K (`100`), and MMLU (`100`); there is no separate tool-calling pillar.

## Reproducibility

Measured vLLM serving flags: `--dtype bfloat16 --max-model-len 16384 --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`.

```bash
# 1. Verify all 11 deterministic local test suites (oracles, 0% overlap, gencap SHA-256, stats)
python3 -m pytest -v projects/ft_nemotron/tests/

# 2. Dry-run or execute the two-container Halo 1.3.0 retrain pipeline on 1x B200 (~45 min)
#    (USE_ARCHIVED_ROLLOUTS=1 uses SHA-verified archived Arm B2 rollouts; =0 regenerates with seed_offset=2000)
bash projects/ft_nemotron/run_pipeline.sh --dry-run
OUT_ROOT=checkpoints/ft-nemotron DATA_ROOT=data/ft-nemotron bash projects/ft_nemotron/run_pipeline.sh

# 3. Clean-checkout judge evaluation (auto-launches vLLM with measured flags or uses VLLM_SERVER_URL)
#    Defaults to fail-closed --isolation bwrap (pass --isolation auto|none only explicitly)
bash projects/ft_nemotron/run_eval.sh \
  --model abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr \
  --arm arm_c_r1 --budgets 2048,4096,6144 --seeds 101,202,303 \
  --isolation bwrap --eval-jsonl projects/ft_nemotron/data/eval_72_tasks.jsonl --out-dir eval_out

#    Single-seed smoke run or fresh judge-supplied replacement suite:
bash projects/ft_nemotron/run_eval.sh \
  --model abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr \
  --arm judge_fresh --budgets 6144 --seeds 101 \
  --isolation bwrap --eval-jsonl /path/to/fresh_tasks.jsonl --out-dir eval_fresh --skip-gencap

# 4. Recompute every task-level p-value and 95% CI from committed per-trial logs
python3 -m projects.ft_nemotron.stats_eval \
  --eval-dir competition/artifacts/trials --gencap-dir competition/artifacts/trials \
  --shipped-arm arm_c_r1 --out /tmp/recomputed_stats.json
```

### Frozen 72-Task Suite & Custom `--eval-jsonl` Schema

[`projects/ft_nemotron/data/eval_72_tasks.jsonl`](../projects/ft_nemotron/data/eval_72_tasks.jsonl) (`72` lines, `965,092` bytes, SHA-256 `c2fc1462544d581ed5cb76684755093f3e4a79413494288de3f5e9deb8ea4656`) exports `build_mamba_lcr_eval_48(seed=9001)` (`48` tasks) + `build_systems_code_pilot_24()` (`24` held-out tasks) verbatim, matching all `72` `task_id`s in `competition/artifacts/trials/*.jsonl`. When pointed at this file, `eval_suite.py` verifies its SHA-256 before calling vLLM; when omitted, it builds the same 72 tasks in memory; when pointed at an external JSONL, it evaluates new tasks directly. `eval_suite.py` and `run_eval.sh` default to fail-closed `--isolation bwrap` (recording `isolation_requested` and `isolation_backend` in summary and per-trial JSONL rows: `bwrap`, `rlimit_subprocess`, or `in_process_json` for `mamba_lcr`).

| `track` | `lang` | Required JSONL fields | Optional metadata fields (ignored at inference) |
| :--- | :---: | :--- | :--- |
| `mamba_lcr` | *(none)* | `task_id` (unique `str`), `track`, `family` (`str`), `prompt` (OpenAI chat messages `list`), `expected` (`dict`) | `oracle_output`, `sft_assistant` |
| `systems_code` | `python` | `task_id`, `track`, `family`, `prompt`, `lang`, `test_code` (`str` defining `run_tests(sol) -> {ok, passed, total, error}`) | `oracle_output` |
| `systems_code` | `sql` | `task_id`, `track`, `family`, `prompt`, `lang`, `setup_sql` (`str`), `oracle_sql` (`str`) | `oracle_output` |

## Platforms used

- **White Circle Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and `public.ecr.aws/whitecircle/halo:vllm-0.32.0`): unmodified SFT and Offline GRPO trainers (`ADAPTERS_OFF` k3 KL, FA4, `causal_conv1d`, grouped MoE expert-LoRA, `merge_expert_lora_on_save: true`).
- **Modal** ([projects/ft_nemotron/modal_orchestrator.py](../projects/ft_nemotron/modal_orchestrator.py)): serverless `1× NVIDIA B200` (180 GiB) Sandboxes sharing `halo-ft-nemotron-vol` across all training, rollout collection, and evaluation (`~2.2 B200 GPU-hours`, `~$14` personal spend).
- **Hugging Face Hub**: model (`abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr`) and dataset (`abhinandanbuilds/ft-nemotron-budget-rlvr-dataset`).

## What it builds on

Stock White Circle Halo `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) with zero edits to `halo/` or `scripts/`, following `agent-docs/models/nemotron-h.md` and `agent-docs/training-methods/grpo/offline.md`.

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

1. **Fixed-budget vs. unbounded capability:** Gains at `2K/4K/6K` come from cutting truncations, not raising the unbounded ceiling (non-truncated Base is `100.0%` vs `92.0%` on `mamba_lcr_48` @ 6K and `97.58%` vs `96.57%` on 340-item GenCap @ 2K). Unbounded `12K–16K` comparisons were not run.
2. **Benchmark boundaries:** `mamba_lcr_48` uses unseen-entity vocabularies on the same 3 templates seen in training. `systems_code_24` is a held-out coding slice shared with Gate 1 diagnostics (never trained on, though distinct from fresh judge-supplied tasks passed via `--eval-jsonl`); its `+9.72 pp` lift at `6K` is non-significant (`p = 0.125`, `n=24`), with `76.4%` truncation remaining after 1 RL round. The 340-item capability suite has no separate tool-calling pillar.
3. **4K vs. 6K SFT tradeoff:** Aggressive 3-epoch SFT (`Arm B`) beats `Arm C-R1` at `2K/4K` (`54.6%` vs `42.59%` overall at `4K`) by forcing short traces, at the cost of `systems_code_24` (`5.6%` vs `13.9%`). `Arm C-R1` leads at `6K` (`+9.26 pp`, `p = 0.0362`).
4. **Offline single-round RL:** Halo `1.3.0` refuses online/async GRPO weight sync on `nemotron_h` (`weight_sync_refusal`), so training used Offline GRPO (1 round within our personal Modal spend cap).

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-07
