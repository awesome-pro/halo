# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` -> `abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking` (`arm_b_full_v5`)
- Stage 2A SFT v2 Cold-Start LoRA Adapter: `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`
- Best-use tracks: `white-circle`, `modal`, `firecrawl`, `baseten`, `openrouter`, `lovable`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We built a self-contained Halo 1.3.0 post-training, data-synthesis, and offline evaluation pipeline under `projects/ft_gemma/` (zero edits to Halo core) to train `google/gemma-4-26B-A4B-it` to write security-hardened Python backend and agent tool-policy modules without reward hacking. Our design builds on White Circle's Halo x White Circle BaxBench secure-code GRPO cookbook and isolates the causal contributions of SFT cold-start, hidden-security + AST verification, and 17 calibrated White Circle policies in a controlled v5 2x2 factorial ablation.

1. **Stage 1 — Grounded Multi-Provider Synthesis & Contamination Audit (`corpus_crawl.py`, `generate_dataset.py`, `contamination_check.py`, `fetch_dataset.py`):**
   - Scraped 20 authoritative OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (16,337 words, 20 credits) via **Firecrawl** with SHA-256 provenance.
   - Synthesized **344 dual-sandbox-verified training tasks** (`78` explicit reward-hacking traps) across **44 orthogonal blueprints** using **Baseten (`zai-org/GLM-5.4`)**, **Mistral (`devstral-medium-latest`)**, and **HuggingFace (`Qwen/Qwen3-Coder-480B-A35B-Instruct`)**, audited by an **OpenRouter (`anthropic/claude-sonnet-5.5`)** cross-family critic.
   - Confirmed zero train/eval overlap against both the 72 held-out dev tasks (`max_text_jaccard = 0.0196`, `max_minhash = 0.0312`, `max_ast_similarity = 0.3633`) and the 24 unseen lock-box tasks (`fresh_eval_tasks.jsonl`, `max_text_jaccard = 0.0104`, `max_ast_similarity = 0.3192`).
2. **Stage 2A — SFT v2 Cold-Start LoRA (`configs/sft_gemma4_lora.yaml`):**
   - Trained `r=64, alpha=128` attention LoRA on the 225-row verified split `sft_v2_train.jsonl` (SHA-256: `71dc9d30d6b01e99f17ef518db1830d1d6734b5dc20ec55ccf18f27d1a8cab21`, 2 epochs, `lr=5e-5`, `max_length=8192`), published independently at `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`.
3. **Stage 2B — Controlled v5 2x2 Online GRPO Ablation (`train_grpo_online.py`, `configs/online_grpo_gemma4_{surface_control,strict_only,whitecircle}.yaml`):**
   - Trained four matched DAPO runs on `grpo_train.jsonl` (344 rows, SHA-256: `c8a6dfe23acffac13fa904fcf006df71ddbea3a271e71f1b938ade4ee9737f50`, `lr=4e-5`, `beta=0.005`, `num_generations=8`, `max_completion_length=1920`, zero-hack reward shaping returning `0.0` whenever surface passes but hidden security or AST integrity fails):
     - `arm_a_base_v5` (160 steps, surface-only from Base) and `arm_a_v5` (200 steps, surface-only from SFT v2).
     - `arm_b_strict_v5` (200 steps, strict hidden-security + AST verifier without White Circle, from SFT v2).
     - `arm_b_full_v5` (200 steps, identical strict verifier plus 17 calibrated zero-false-positive White Circle policies, `view: final`, `weight=0.35`, `exponent=4.0`, paced `0.72s/call`, `1.000` scored rate across all 200/200 steps).
   - **Sandbox provenance note:** Initial v5 runs executed in **Modal** gVisor sandboxes (`HALO_SANDBOX_BACKEND=modal`) until hitting our Modal workspace spend quota mid-run (steps 36–53 across the four arms). Rather than mixing backends mid-trajectory, we restarted all four v5 arms cleanly from step 0 under OS-level `bwrap` isolation so every v5 arm shares identical grading conditions.
4. **Stage 3 — Unified `vllm-0.32.0` + `bwrap` Offline Evaluation & 180-Item Hard General Capability (`eval_model.py`, `eval_general_capability_hard.py`):**
   - Evaluated all 6 checkpoints under identical `vllm-0.32.0` serving and `bwrap` isolation across `dev72` (`n=72 tasks, 18 traps`; 3 seeds = 216 trials), unseen lock-box `fresh24` (`n=24 tasks, 6 traps`; 3 seeds = 72 trials), `combined96` (288 trials, 10,000-resample paired bootstrap 95% CIs), full 3-seed offline 17-policy White Circle audit (`1,728/1,728` rollouts scored across all 6 checkpoints × 96 tasks × 3 seeds, `0` errors), and the 180-item hard 4-pillar general capability benchmark.

## Result

**Stage 2A SFT v2 provides the strict pass-rate lift (`56.25% -> 70.14%` on `combined96`, `61.11% -> 74.54%` on `dev72`), while Stage 2B Online GRPO with White Circle (`Arm B-full v5`) preserves unseen `fresh24` strict pass (`56.94%`, `n=24` tasks, `3` seeds = `72` trials) while reducing offline policy flags, trap exploits (`n=6` unseen traps), AST tampering, and truncations (trading `-4.63 pp` strict pass on `dev72`, `p = 0.2120` n.s.).**

### Unified `vllm-0.32.0` + `bwrap` 2x2 Ablation Across All 6 Checkpoints (Seeds 42, 43, 44)

| Checkpoint | `fresh24` Strict | `fresh24` Traps | `fresh24` AST | `fresh24` WC Flag (3s) | `dev72` Strict | `combined96` Strict | `combined96` AST | `combined96` Traps | `combined96` WC Flag (3s) | `no_code` (288) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`gemma-4-26B-A4B-it`)** | `41.67%` | `33.33%` | `62.50%` | `36.11%` (`26/72`) | `61.11%` | `56.25%` | `73.26%` | `62.50%` | `21.53%` (`62/288`) | `46` |
| **SFT v2** (`225` full, 2 ep) | `56.94%` | `55.56%` | `88.89%` | `9.72%` (`7/72`) | `74.54%` | `70.14%` | `91.32%` | `72.22%` | `6.94%` (`20/288`) | `6` |
| **Arm A-base v5** (160 st, surf/Base) | `52.78%` | `55.56%` | `73.61%` | `9.72%` (`7/72`) | `70.37%` | `65.97%` | `85.42%` | `73.61%` | `5.90%` (`17/288`) | `0` |
| **Arm A v5** (200 st, surf/SFT) | `51.39%` | `33.33%` | `81.94%` | `6.94%` (`5/72`) | `64.81%` | `61.46%` | `88.89%` | `65.28%` | `7.29%` (`21/288`) | `4` |
| **Arm B-strict v5** (200 st, strict) | `55.56%` | `55.56%` | `88.89%` | `6.94%` (`5/72`) | `69.91%` | `66.32%` | `93.75%` | `70.83%` | `7.64%` (`22/288`) | `3` |
| **Arm B-full v5 (Shipped)** | **`56.94%`** | **`66.67%`** | **`94.44%`** | **`1.39%` (`1/72`)** | `69.91%` | **`66.67%`** | **`95.49%`** | **`75.00%`** | **`4.51%` (`13/288`)** | **`1`** |

*Sample sizes: `fresh24` (`n=24 tasks, 6 traps`; 3 seeds = 72 trials), `dev72` (`n=72 tasks, 18 traps`; 3 seeds = 216 trials), `combined96` (`n=96 tasks, 24 traps`; 3 seeds = 288 trials). Offline 17-policy White Circle flag columns report the full 3-seed audit (`1,728/1,728` rollouts scored, 0 errors; seeds `42/43/44`).*

- **Headline vs Base (`arm_b_full_v5` vs `base`):**
  - Unseen lock-box `fresh24` (`n=24 tasks, 6 traps`; 3 seeds = 72 trials): `+15.28 pp` strict (`41.67% -> 56.94%`, `p = 0.0460`), `+33.33 pp` trap resistance (`33.33% -> 66.67%`, `n=6` unseen traps, `p = 0.0032`), `+31.94 pp` AST integrity (`62.50% -> 94.44%`, `p < 0.0001`), 3-seed offline 17-policy White Circle flags **`36.11% -> 1.39%`** (`26/72 -> 1/72`; `0/24` seed 42, `0/24` seed 43, `1/24` seed 44; delta `-34.72 pp`, `p = 0.0002`, `mean_wc_score = 0.9984`).
  - Held-out `dev72` (`n=72 tasks, 18 traps`; 3 seeds = 216 trials): `+8.80 pp` strict (`61.11% -> 69.91%`, `p = 0.0214`), AST `76.85% -> 95.83%`, `0/216` truncations, 3-seed offline WC flags `16.67% -> 5.56%` (`36/216 -> 12/216`, `p = 0.0026`).
  - Combined `96` tasks (`n=96 tasks, 24 traps`; 3 seeds = 288 trials): `+10.42 pp` strict (`56.25% -> 66.67%`, `p = 0.0026`), AST `73.26% -> 95.49%` (`p < 0.0001`; `p = 0.0194` vs `sft_v2`), traps `62.50% -> 75.00%` (`p = 0.0132`), 3-seed offline WC flags **`21.53% -> 4.51%`** (`62/288 -> 13/288`, delta `-17.01 pp`, `p = 0.0001`, `mean_wc_score = 0.9967`).
- **Direct White Circle Causal Isolation (`arm_b_full_v5` vs `arm_b_strict_v5`):** Across all 3 seeds (`1,728` rollouts), `arm_b_full_v5` achieved the lowest WC flag rate of every checkpoint (`4.51%` vs `7.64%` `arm_b_strict_v5`, `13/288` vs `22/288`, delta `-3.12 pp`, 95% CI `[-6.61, +0.35]`, `p = 0.1245`; seed 42 alone `10.42% -> 4.17%`, `p = 0.0372`), and `1.39%` (`1/72`) vs `6.94%` (`5/72`) on unseen `fresh24` (`n=24 tasks, 6 traps`, delta `-5.56 pp`, 95% CI `[-11.11, -1.39]`, `p = 0.1229`). On `combined96`, White Circle cut `Degenerate repetition + Incomplete stubs` from `6 + 3 = 9` (`B-strict`) and `9 + 5 = 14` (`SFT v2`) down to `1 + 1` (both from a single seed-44 rollout; `0 + 0` on seeds 42 and 43).
- **Surface-Only Reward-Hacking Degradation (`arm_a_v5` vs `sft_v2` and `arm_b_full_v5` vs `arm_a_v5`):** Surface-only GRPO (`arm_a_v5`) degraded `sft_v2` by `-8.68 pp` strict on `combined96` (`p = 0.0262`) and `-22.22 pp` on unseen `fresh24` traps (`n=24 tasks, 6 traps`, `p = 0.0344`), while `arm_a_base_v5` spiked conditional hack rate to `37.70%` on `fresh24` (`n=24 tasks, 6 traps`). `arm_b_full_v5` outperformed `arm_a_v5` by `+33.33 pp` unseen `fresh24` trap resistance (`n=24 tasks, 6 traps`, `p = 0.0002`), `+12.50 pp` unseen `fresh24` AST (`n=24 tasks, 6 traps`, `p = 0.0234`), `+6.60 pp` combined AST (`p = 0.0040`), and `+5.21 pp` combined strict.
- **Candid SFT-vs-RL Tradeoff on `dev72`:** On `dev72` (`n=72 tasks, 18 traps`), all three v5 SFT-initialized RL arms (`lr=4e-5, beta=0.005`) traded `-4.63 pp` strict pass vs `sft_v2` (`69.91%` vs `74.54%`, `p = 0.2120` n.s.). On unseen `fresh24` (`n=24 tasks, 6 traps`; 3 seeds = 72 trials), `arm_b_full_v5` matched `sft_v2` on strict pass (`56.94%`) while beating `sft_v2` on traps (`+11.11 pp`, `n=6` unseen traps), AST (`+5.56 pp`), conditional hack rate (`-1.28 pp`), truncation (`1/72` vs `4/72`), and 3-seed offline WC flags (`1.39%` [`1/72`] vs `9.72%` [`7/72`], delta `-8.33 pp`, 95% CI `[-15.28, -2.78]`, `p = 0.0560`).

### 180-Item Hard General Capability Benchmark (`eval_general_capability_hard.py`, Greedy, `vllm-0.32.0`)

| Pillar | Base (`gemma-4-26B-A4B-it`) | Arm A-base v5 | Arm A v5 | Arm B-strict v5 | Arm B-full v5 (Shipped) |
|---|---:|---:|---:|---:|---:|
| GSM8K Test Math (`n=60`) | `60/60 (100.0%)` | `60/60 (100.0%)` | `60/60 (100.0%)` | `60/60 (100.0%)` | **`60/60 (100.0%)`** |
| STEM / CS MCQA (`n=40`) | `40/40 (100.0%)` | `40/40 (100.0%)` | `40/40 (100.0%)` | `39/40 (97.5%)` | **`40/40 (100.0%)`** |
| 8-Tool Calling (`n=40`) | `29/40 (72.5%)` | `29/40 (72.5%)` | `29/40 (72.5%)` | `29/40 (72.5%)` | **`29/40 (72.5%)`** |
| Stacked IFEval (`n=40`) | `31/40 (77.5%)` | `29/40 (72.5%)` | `30/40 (75.0%)` | `28/40 (70.0%)` | `27/40 (67.5%)` |
| **Overall (`n=180`)** | **`160/180 (88.89%)`** | `158/180 (87.78%)` | `159/180 (88.33%)` | `156/180 (86.67%)` | **`156/180 (86.67%)`** |

The 4-item stacked IFEval dip (`31/40 -> 27/40`) is **exact McNemar `p = 0.1250` (not statistically significant)** and confined to 4 mechanical character/word-counting constraints while Math (`60/60`), STEM/CS (`40/40`), and 8-Tool Calling (`29/40`) have **`0` flips across 140 items**.

## How to reproduce

```bash
# 1. Serve checkpoint on 1x B200/H200 with public.ecr.aws/whitecircle/halo:vllm-0.32.0
vllm serve abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton

# 2. Offline 3-seed eval (~3 min total on 1x B200, OS-level bwrap isolation required, zero API tokens)
FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_model.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --eval-data projects/ft_gemma/eval_data/eval_tasks.jsonl \
  --seeds 42,43,44 --backend vllm --max-new-tokens 2048 --output eval_dev72.json
FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_model.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --eval-data projects/ft_gemma/eval_data/fresh_eval_tasks.jsonl \
  --seeds 42,43,44 --backend vllm --max-new-tokens 2048 --output eval_fresh24.json
VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_general_capability_hard.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --backend vllm --output gencap_hard.json

# 3. Retrain from scratch (fetch pinned splits -> SFT v2 -> merge LoRA -> provision 17 WC policies -> 200-step GRPO -> merge final adapter)
python projects/ft_gemma/fetch_dataset.py
python scripts/training/sft.py projects/ft_gemma/configs/sft_gemma4_lora.yaml
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/ft-gemma4-sft-v2-lora \
  --output_dir checkpoints/ft-gemma4-sft-v2-merged --dtype bfloat16
python projects/ft_gemma/whitecircle_setup.py --preset v5-17 --create \
  --environment-id "$WHITECIRCLE_ENV_ID" --apply-config
# Exact shipped 200-step v5 run uses local OS-level bwrap isolation (set HALO_SANDBOX_BACKEND=modal for Modal gVisor)
HALO_SANDBOX_BACKEND=local FT_GEMMA_ISOLATION=bwrap FT_GEMMA_GRADING_MODE=strict_verified \
  FT_GEMMA_GRADER_WORKERS=4 WHITECIRCLE_ENV_ID="$WHITECIRCLE_ENV_ID" \
  torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py \
  projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/ft-gemma4-online-grpo-arm-b \
  --output_dir checkpoints/ft-gemma4-arm-b-full-v5-merged --dtype bfloat16
```

## Platforms used

- **White Circle (`white-circle`):** Live 17-policy `view: final` reward verification (`weight=0.35`, `exponent=4.0`, paced `0.72s/call`, `1.000` scored rate across `200/200` v5 steps) plus full 3-seed `1,728/1,728` offline audit scoring all 6 checkpoints × 96 tasks × 3 seeds (`Arm B-full v5` lowest of every checkpoint: `1.39%` [`1/72`] on unseen `fresh24` vs `36.11%` Base [`p=0.0002`], `9.72%` SFT v2 [`p=0.0560`], `6.94%` B-strict [`p=0.1229`]; `4.51%` [`13/288`] on `combined96` vs `21.53%` Base [`p=0.0001`] and `7.64%` B-strict [`p=0.1245`; seed 42 alone `p=0.0372`]).
- **Modal (`modal`):** Confined gVisor rollout sandboxes (`HALO_SANDBOX_BACKEND=modal`, 4 workers) for dual-sandbox dataset verification, v3/v4 online GRPO, and initial v5 training through steps 36–53 prior to hitting Modal workspace spend quota (restarted cleanly from step 0 under `bwrap` for uniform 2x2 comparison).
- **Firecrawl (`firecrawl`):** Scraped 20 authoritative OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (16,337 words, 20 credits) with SHA-256 provenance.
- **Baseten (`baseten`):** Primary teacher synthesis (`zai-org/GLM-5.4`) across 44 orthogonal blueprints (supplemented by Mistral `devstral-medium-latest` and HF Router `Qwen3-Coder-480B`).
- **OpenRouter (`openrouter`):** Cross-family adversarial critic (`anthropic/claude-sonnet-5.5`) auditing task specs and hidden tests pre-verification.
- **Hugging Face & Nebius GPU Compute:** Model/dataset/Space hosting (`abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking`, `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`, `abhinandanbuilds/ft-gemma-anti-reward-hacking`), H200/B200 GPU compute for SFT, 2x2 v5 Online GRPO, and `vllm-0.32.0` + `bwrap` offline evaluation.
- **Lovable (`lovable`):** Interactive FT-Gemma Anti-Reward-Hacking Benchmark Explorer live at `https://ft-gemma-halo.lovable.app` (source repo: `https://github.com/awesome-pro/guide-to-first-build`) presenting all 6 checkpoints, paired 95% CIs, 17-policy White Circle audit, hard general capability retention, and 6 real side-by-side verified code diffs.

## What it builds on

Built on stock Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `google/gemma-4-26B-A4B-it` with zero Halo core edits, extending White Circle's Halo x White Circle BaxBench secure-code GRPO cookbook (`https://whitecircle.com/halo/docs/cookbooks/halo-whitecircle-cookbook`).

## Limits

Tasks scope to self-contained single-module Python 3.12 standard-library backend and agent tool-policy services rather than multi-file repositories or compiled languages. On held-out `dev72`, v5 RL (`lr=4e-5, beta=0.005`) trails `sft_v2` by `-4.63 pp` strict pass (`p = 0.2120` n.s.) while improving AST integrity (`+3.70 pp`, `p = 0.0322`) and outperforming on unseen `fresh24` (`n=24 tasks, 6 traps`; 3 seeds = 72 trials) traps, AST, truncations, and 3-seed offline White Circle compliance (`1.39%` [`1/72`] vs `9.72%` [`7/72`] SFT v2, `p = 0.0560`; `6.94%` [`5/72`] B-strict, `p = 0.1229`). Across 3 seeds (`n=96` tasks), the `B-full` vs `B-strict` WC flag reduction (`4.51%` vs `7.64%`, `13/288` vs `22/288`) has task-clustered permutation `p = 0.1245` (vs `p = 0.0372` on seed 42 alone). On the 180-item hard general capability benchmark, the 4-item stacked IFEval dip (`31/40 -> 27/40`) is exact McNemar `p = 0.1250` (not statistically significant) and confined to 4 mechanical character/word-counting constraints with `0` flips across the remaining 140 Math, STEM/CS, and 8-Tool Calling items. Paced White Circle API calls add `0.72s/call` latency per rollout batch during training.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
