# Submission — Curing the Lightning Overthinking Paradox in `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` via Calibrated SFT + Verifiable Offline GRPO

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) -> `abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr` (`Arm C-R1`, merged BF16, 13 shards)
- Dataset: `abhinandanbuilds/ft-nemotron-budget-rlvr-dataset` (100% deterministic local Python generators & verifiers, zero API keys)
- Best-use tracks: `modal`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`0` edits to `halo/` or `scripts/`)

## Summary

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, hybrid 23 Mamba-2 + 23 MoE + 6 Attention layers, 31.6B total / ~3B active) is marketed for high-throughput low-latency reasoning, yet suffers from a severe **Overthinking Paradox** under practical `2K–6K` serving budgets:
- Disabling thinking (`enable_thinking=False @ 2K`) collapses accuracy to **`5.1%`** on our 72-task unseen suite (`1.4%` on disjoint-vocab long-context `mamba_lcr_48`) — chain-of-thought is strictly necessary.
- Explicit conciseness prompting (`enable_thinking=True` + 800-token cap instruction @ `4K`) fails completely (**`14.6%` pass**, **`85.4%` truncated**).
- Default thinking truncates **`100.0% / 98.6% / 69.4%`** at `2K / 4K / 6K` (**`0.0% / 1.4% / 30.1%` pass**), and even **`14,500` tokens** still truncates **`83.3%`** (`20/24`) of hard `systems_code_24` (`13,358` mean tokens) — despite achieving **`98.8%` (`80/81`) accuracy** whenever it finishes before hitting the ceiling.

We solve this cleanly in **White Circle Halo `1.3.0`** on **`1× NVIDIA B200`** with a zero-external-teacher two-stage recipe adapting **all three hybrid block kinds** (`q/k/v/o_proj` Attention + `in_proj/out_proj` Mamba-2 + `128 × 23` routed MoE `up_proj/down_proj` via Halo's native grouped expert-LoRA `r=32, alpha=64`, folded via `merge_expert_lora_on_save: true` into a stock `~59 GiB` BF16 checkpoint):
1. **Stage-1 Calibrated Structured-CoT SFT (`Arm B2`, `1.5` epochs, `lr=4.5e-5`, `300` procedurally verified traces):** breaks the infinite `<think>` spiral without over-compressing deep algorithmic CoT, lifting `6K` accuracy `+24.5 pp` (`30.1% → 54.6%`) and unlocking **`67` non-degenerate RLVR groups** (`29.6%` pass on `mamba_lcr` vs Base's `1.5%`).
2. **Stage-2 Verifiable Offline GRPO (`Arm C-R1`, `dapo`, `kl_beta=0.05` `ReferenceMode.ADAPTERS_OFF`, `2` epochs, `lr=4e-5`, `840` live on-policy rollouts):** optimizes an anti-hackable length-disciplined verifiable reward (`0.0` for any wrong or truncated rollout; `1.0` for passing within target budget decaying smoothly to `0.65` at `4,096` tokens).

## 5-Arm Causal Ablation (`vLLM 0.32.0`, 1× B200, 3 Seeds × 72 Unseen Tasks = 216 Paired Trials / Budget)

| Arm | Unseen `72` @ `4K` | `mamba_lcr_48` @ `4K` | Unseen `72` @ `6K` | `mamba_lcr_48` @ `6K` | Zero-Shot `systems_code_24` @ `6K` | Mean Tok @ `6K` | 4-Pillar GenCap (`340` @ `2K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`no-think @ 2K`) | `5.09%` *(2K)* | `1.39%` *(2K)* | — | — | `12.50%` *(2K)* | `497` *(2K)* | — |
| Base (`thinking`) | `1.39%` | `0.69%` | `30.09%` | `43.06%` | `4.17%` | `5,860` | `83.24%` (`913` tok, `15.0%` tr) |
| **Arm A** (Pure GRPO from Base) | `2.78%` | `2.08%` | `28.70%` | `38.19%` | `9.72%` | `5,849` | `82.94%` (`914` tok, `14.4%` tr) |
| **Arm B** (3-ep Aggressive SFT) | `54.63%` | `79.17%` | `54.17%` | `78.47%` | `5.56%` | `539` | *(over-compressed CoT ablation)* |
| **Arm B2** (1.5-ep Calibrated SFT) | `30.09%` | `41.67%` | `54.63%` | `75.00%` | `13.89%` | `4,915` | `88.82%` (`763` tok, `7.9%` tr) |
| **Arm C-R1 (Shipped: B2 + Offline GRPO)** | **`42.59%`** | **`61.81%`** | **`63.43%`** | **`88.19%`** | **`13.89%`** | **`4,431`** | **`91.47%`** (`664` tok, `5.6%` tr) |

### Exact Paired Statistics ([stats_report.json](artifacts/stats_report.json), Two-Sided Exact McNemar & 10,000-Resample Cluster Bootstrap 95% CI)
- **`Arm C-R1` vs Base @ `6K`:** **`+33.33 pp`** (`30.09% → 63.43%`, CI `[+25.0, +42.1]`, `b=77 / c=5`, **`p = 1.21e-17`**); unseen `mamba_lcr_48` **`+45.14 pp`** (`43.06% → 88.19%`, `p = 2.44e-16`, `incident=97.9%`, `ledger=87.5%`, `policy=79.2%`, `4.2%` trunc); zero-shot `systems_code_24` **`+9.72 pp`** (`4.17% → 13.89%`, `3.33×` Base, `b=8 / c=1`, **`p = 0.0391`**).
- **`Arm C-R1` vs Base @ `4K`:** **`+41.20 pp`** (`1.39% → 42.59%`, CI `[+32.4, +50.0]`, `b=91 / c=2`, **`p = 8.83e-25`**); unseen `mamba_lcr_48` **`+61.11 pp`** (`0.69% → 61.81%`, `b=88 / c=0` zero regressions, **`p = 6.46e-27`**).
- **Causal RLVR Isolation (`Arm C-R1` vs Stage-1 `Arm B2` alone):** **`+12.50 pp`** @ `4K` (`p = 0.00155`; `+20.14 pp` on `mamba_lcr_48`, `p = 0.00052`) and **`+8.80 pp`** @ `6K` (`p = 0.0054`; `+13.19 pp` on `mamba_lcr_48`, `p = 0.00256`).
- **Causal Warm-Start Proof (`Arm C-R1` vs `Arm A` Pure GRPO):** **`+39.81 pp`** @ `4K` (`p = 6.62e-24`) and **`+34.72 pp`** @ `6K` (`p = 2.43e-17`), directly linked to Base yielding only `16/90` (`17.8%`) non-degenerate groups vs `67/140` (`47.9%`, `53.6%` of LCR+Code) after calibrated SFT.
- **SFT Over-Compression Tradeoff (`Arm C-R1` vs `Arm B` Aggressive 3-ep SFT):** `Arm B` compresses in-domain `mamba_lcr` to `338` tokens (`79.2%` @ 4K) but collapses coding `<think>` to `111–350` chars (`5.6%` on `systems_code_24`). `Arm C-R1` beats `Arm B` at `6K` by **`+9.26 pp`** (`63.43% vs 54.17%`, **`p = 0.0045`**) across BOTH tracks.

## 4-Pillar Frozen Public General Capabilities (`340` Items @ `2,048` Tokens — 100% Zero-Shot)

| Public Pillar | Base (`Nemotron-3.5`) | Arm A | Arm B2 | **Arm C-R1 (Shipped)** | Paired Gain vs Base | Token Compression |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K (`100`)** | `89.0%` (`670` tok) | `90.0%` | `92.0%` | **`97.0%`** (`483` tok) | **`+8.00 pp`** (`b=8/c=0`, `p=0.0078`) | **`1.39×`** (`-27.9%`) |
| **MMLU (`100`, 19 subjects)** | `76.0%` (`765` tok) | `78.0%` | `83.0%` | **`83.0%`** (`609` tok) | **`+7.00 pp`** (`b=8/c=1`, `p=0.0391`) | **`1.26×`** (`-20.3%`) |
| **HumanEval (`80`, live exec)** | `82.5%` (`1,200` tok) | `83.8%` | `85.0%` | **`91.25%`** (`711` tok) | **`+8.75 pp`** (`b=8/c=1`, `p=0.0391`) | **`1.69×`** (`-40.8%`) |
| **IFEval (`60`, programmatic)** | `86.7%` (`1,183` tok) | `78.3%` | `98.3%` | **`96.67%`** (`992` tok) | **`+10.00 pp`** (`b=8/c=2`, `p=0.109`) | **`1.19×`** (`-16.2%`) |
| **Overall GenCap (`340`)** | **`83.24%`** (`15.0%` tr) | `82.94%` | `88.82%` | **`91.47%`** (`5.6%` tr) | **`+8.24 pp`** (`b=32/c=4`, **`p=1.94e-06`**) | **`1.38×`** (`913→664` tok) |

## Reproducibility

```bash
# 1. Verify all 9 deterministic local test suites (48/48 Gate 1 + 48/48 unseen LCR + 12/12 code_train + 0% overlap)
PYTHONPATH=. pytest -v projects/ft_nemotron/tests/

# 2. Dry-run or execute the full two-container Halo 1.3.0 pipeline on 1x B200 (~45 min)
bash projects/ft_nemotron/run_pipeline.sh --dry-run
bash projects/ft_nemotron/run_pipeline.sh
```

## Platforms used

- **White Circle Halo `1.3.0`** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `public.ecr.aws/whitecircle/halo:vllm-0.32.0`): stock unmodified SFT and Offline GRPO trainers (`ADAPTERS_OFF` k3 KL, FA4, `causal_conv1d`, native grouped MoE expert-LoRA, `merge_expert_lora_on_save: true`).
- **Modal** ([projects/ft_nemotron/modal_orchestrator.py](../projects/ft_nemotron/modal_orchestrator.py)): serverless `1× NVIDIA B200` (180 GiB) Sandboxes + persistent `halo-ft-nemotron-vol` volume across all training, rollout collection, and 3-seed / GenCap evaluations (`~2.2 B200 GPU-hours`, `~$14` total spend).
- **Hugging Face Hub**: private dataset (`abhinandanbuilds/ft-nemotron-budget-rlvr-dataset`) and model (`abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr`).

## Limitations

1. **Zero-shot `systems_code_24` open frontier:** While `Arm C-R1` triples Base at `6K` (`4.17% → 13.89%`, `p=0.0391`) and boosts live-execution `HumanEval` `+8.75 pp` (`82.5% → 91.25%`) in `41%` fewer tokens, `76.4%` of our extreme hand-crafted RFC/SciCode/SQL tasks still truncate at `6K` after one Offline GRPO round (Base truncates `83.3%` even at `14.5K`). Multi-round progressive annealing (`R2/R3`) is the natural next step.
2. **SFT over-compression tradeoff:** Aggressive 3-epoch short-CoT SFT (`Arm B`) scores higher on in-domain `mamba_lcr_48` at `2K/4K` (`79.2%` vs `61.8%` @ 4K) at the cost of collapsing zero-shot `systems_code_24` to `5.6%`; `Arm C-R1` strictly dominates `Arm B` at `6K` (`+9.26 pp`, `p=0.0045`) and achieves `91.47%` on public 4-pillar GenCap.
3. **Offline vs online RL:** Halo `1.3.0` refuses online/async GRPO weight sync on `nemotron_h` (`weight_sync_refusal`), so all RLVR runs used Halo's official Offline GRPO pipeline.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-07
