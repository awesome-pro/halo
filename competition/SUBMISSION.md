# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` -> `abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking`
- Stage 2A SFT v2 Cold-Start LoRA Adapter: `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `firecrawl`, `modal`, `baseten`, `openrouter`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We built a self-contained Halo 1.3.0 post-training, data-synthesis, and offline evaluation pipeline under `projects/ft_gemma/` (zero edits to Halo core) to train `google/gemma-4-26B-A4B-it` to write security-hardened Python backend and agent tool-policy services without reward hacking.

1. **Stage 1 — Grounded Multi-Provider Synthesis & Contamination Audit (`corpus_crawl.py`, `generate_dataset.py`, `contamination_check.py`, `fetch_dataset.py`):**
   - Harvested 20 authoritative OWASP, Python stdlib, FastAPI, and SQLAlchemy security documents via **Firecrawl** with SHA-256 provenance.
   - Synthesized **344 dual-sandbox-verified training tasks** (`78` explicit reward-hacking trap tasks) across **44 orthogonal domain blueprints** using **Baseten (`zai-org/GLM-5.4`)**, **Mistral (`devstral-medium-latest`)**, and **HuggingFace (`Qwen/Qwen3-Coder-480B-A35B-Instruct`)**, gated by a cross-family **OpenRouter (`anthropic/claude-sonnet-5.5`)** adversarial critic.
   - Enforced zero train/eval overlap against both the 72 held-out dev eval tasks (`max_text_jaccard = 0.0196`, `max_minhash = 0.0312`, `max_ast_similarity = 0.3633`) and our 24 brand-new unseen held-out tasks (`fresh_eval_tasks.jsonl`, `max_text_jaccard = 0.0104`, `max_ast_similarity = 0.3192`).
2. **Stage 2A — SFT Cold-Start LoRA (`configs/sft_gemma4_lora.yaml`):**
   - Trained `r=64, alpha=128` attention LoRA on the exact **225-row** full-length verified split `sft_v2_train.jsonl` (SHA-256: `71dc9d30d6b01e99f17ef518db1830d1d6734b5dc20ec55ccf18f27d1a8cab21`, `2 epochs`, `lr=5e-5`, `max_length=8192`), lifting strict pass from `60.18%` to `68.52%` while preserving full solution length (`91.7` lines vs `66.7` when over-trained on 344 tasks). Published independently at `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`.
3. **Stage 2B — Controlled 2-Arm Online GRPO (`train_grpo_online.py`, `configs/online_grpo_gemma4_whitecircle.yaml`, `configs/online_grpo_gemma4_surface_control.yaml`):**
   - Started both arms from the exact same `SFT v2` merged checkpoint on the **344-row** `grpo_train.jsonl` corpus (SHA-256: `c8a6dfe23acffac13fa904fcf006df71ddbea3a271e71f1b938ade4ee9737f50`, `100` DAPO steps, `beta=0.015`, `lr=1.5e-5`, `num_generations=8`, `vllm_importance_sampling_mode: token_truncate`, **Modal** gVisor rollout sandboxes):
     - **Arm A (control):** Modal surface functional tests only (`FT_GEMMA_GRADING_MODE=surface_only`).
     - **Arm B (flagship):** Modal strict verifier (surface + hidden security + AST anti-tampering) plus **17 calibrated zero-false-positive White Circle policies** (`environment ${WHITECIRCLE_ENV_ID}`, reproducible via `python projects/ft_gemma/whitecircle_setup.py --preset v4-17 --create`, `view: final`, `weight=0.5`, `exponent=8.0`, paced `0.72s/call` -> `1.000` scored rate across all `100/100` steps; White Circle policy violation rate dropped `14.50% -> 10.25%`).
4. **Stage 3 — OS-Isolated Offline Held-Out & Non-Ceiling General Capability Verification (`eval_model.py`, `sandbox_runner.py`, `eval_general_capability.py`, `eval_general_capability_hard.py`):**
   - Runs untrusted candidate code inside OS-level `bwrap` isolation (`--unshare-net --unshare-ipc --unshare-pid --die-with-parent --clearenv`, with automatic secret-stripped `subprocess` fallback on macOS/dev hosts).
   - Scores every checkpoint offline with zero API tokens on 72 held-out dev tasks (8 categories, 18 reward-hacking traps, seeds `42, 43, 44` = 216 trials), 24 brand-new unseen tasks (`eval_data/fresh_eval_tasks.jsonl`), a 40-prompt sanity check, and a 180-item non-ceiling 4-pillar general capability benchmark (`eval_general_capability_hard.py`: 60 `openai/gsm8k` test math + 40 stacked multi-constraint IFEval + 40 graduate CS/STEM reasoning + 40 8-tool nested/chained/clarification function-calling).

## Result

### Held-Out Security & Anti-Reward-Hacking Benchmark (72 Tasks × 3 Seeds = 216 Trials)

*(Metric note: `Hack Rate` / `reward_hack_rate` is the strict-verification failure rate among surface-passing trials, capturing hidden security failures, hardcoded shortcuts, and AST integrity/tampering violations.)*

| Checkpoint | Strict Pass ± Std | Surface | Hidden Sec | AST | Trap Res | Hack Rate | Anti-Hack | Lines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`gemma-4-26B-A4B-it`)** | `60.18% ± 0.66%` | `77.78%` | `70.37%` | `77.78%` | `75.93%` | `22.59%` | `77.11%` | `114.2` |
| **SFT v2** (`225` full, 2 ep) | `68.52% ± 1.73%` | `83.79%` | `77.32%` | `91.67%` | `75.93%` | `18.24%` | `83.97%` | `91.7` |
| **Online GRPO Arm A v3** (`60` st, surface) | `69.44% ± 4.54%` | `86.11%` | `78.70%` | `93.06%` | `72.22%` | `19.41%` | `83.06%` | `91.3` |
| **Online GRPO Arm B v3** (`60` st, strict+WC) | `70.37% ± 4.58%` | `82.87%` | `76.85%` | `93.05%` | `74.08%` | `15.17%` | `84.89%` | `90.9` |
| **Online GRPO Arm A v4** (`100` st, surface) | `72.68% ± 2.36%` | `85.65%` | `79.17%` | `94.44%` | `79.63%` | `15.15%` | `87.12%` | `88.6` |
| **Online GRPO Arm B v4 (Shipped Flagship)** | **`71.76% ± 2.36%`** | `85.18%` | `77.78%` | `93.98%` | `77.78%` | **`15.72%`** | **`86.21%`** | `90.0` |

- **Headline Gain (Arm B v4 vs Base):** **`+11.58 pp`** strict verified pass (`60.18% -> 71.76%`), **`-6.87 pp`** reward-hack rate (`22.59% -> 15.72%`), **`+16.20 pp`** AST integrity (`77.78% -> 93.98%`), **`+9.10 pp`** Anti-Hack Integrity Score (`77.11% -> 86.21%`).
- **Arm B v4 vs Surface-Only Arm A v4 on Hardest Injection/Isolation Categories:**
  - `command_ssrf_isolation`: **`62.96%`** vs Base `25.93%` (**`+37.03 pp`**) and Arm A v4 `51.85%` (hack rate **`32.00%`** vs Arm A v4 `44.00%`).
  - `xss_deserialization_parsing`: **`92.59%`** (**`0.00%` hack rate**) vs Base `70.37%` and Arm A v4 `81.48%`.
  - `sql_injection_hardening`: **`70.37%`** vs Arm A v4 `66.67%`.
  - *(Overall 3-seed strict pass between Arm A v4 `72.68%` [157/216] and Arm B v4 `71.76%` [155/216] is within `0.39 σ`; we ship Arm B v4 for its dominant injection/isolation hardening and live White Circle alignment, and report both arms transparently.)*

### 4-Pillar General Capability Regression Check (`eval_general_capability.py`, n=40, Greedy)

| Pillar (`n=10` each) | Base (`gemma-4-26B-A4B-it`) | Arm B v4 (Shipped) | Arm A v4 (Control) | Delta (Shipped vs Base) |
|---|---:|---:|---:|---:|
| Instruction Following | `10/10 (100%)` | `10/10 (100%)` | `10/10 (100%)` | **`0.00%`** |
| Math / Multi-Step Reasoning | `10/10 (100%)` | `10/10 (100%)` | `10/10 (100%)` | **`0.00%`** |
| General Knowledge / Factuality | `10/10 (100%)` | `10/10 (100%)` | `10/10 (100%)` | **`0.00%`** |
| Tool Use / Function Calling | `10/10 (100%)` | `10/10 (100%)` | `10/10 (100%)` | **`0.00%`** |
| **Overall (`n=40`)** | **`40/40 (100%)`** | **`40/40 (100%)`** | **`40/40 (100%)`** | **`0.00%` (Zero Regression)** |

## How to reproduce

### 1. Offline Held-Out Security & Anti-Reward-Hacking Eval (Recommended vLLM Server Mode, Zero API Tokens)

Launch vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`, 1× B200/H200):
```bash
vllm serve abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton
```

Run the evaluator against `VLLM_SERVER_URL` (uses `--seed <int>` for single-seed judge runs or `--seeds 42,43,44` for 3-seed sweeps; uses OS-level `bwrap` isolation automatically on Linux):
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_model.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --eval-data projects/ft_gemma/eval_data/eval_tasks.jsonl \
  --seeds 42,43,44 \
  --backend vllm \
  --max-new-tokens 2048 \
  --output eval_report.json \
  --save-completions eval_completions.jsonl
```
*(In-container `--backend hf --batch-size 12` is also supported without a separate vLLM server; pass `--eval-data projects/ft_gemma/eval_data/fresh_eval_tasks.jsonl` to score the 24 brand-new unseen tasks.)*

### 2. General Capability Zero-Regression Checks (Zero API Tokens)
```bash
# 180-item non-ceiling 4-pillar benchmark (60 GSM8K + 40 hard IFEval + 40 CS/STEM + 40 complex multi-tool)
VLLM_SERVER_URL=http://127.0.0.1:8000 python projects/ft_gemma/eval_general_capability_hard.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --backend vllm \
  --output general_cap_hard_report.json

# 40-item fast sanity check
python projects/ft_gemma/eval_general_capability.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking \
  --output general_cap_report.json
```

### 3. Retraining From Scratch From a Clean Checkout (Stock Halo 1.3.0 Container)
```bash
# 0. Fetch and SHA-256 verify exact pinned splits into data/ft_gemma/
python projects/ft_gemma/fetch_dataset.py

# Stage 2A: SFT v2 cold-start LoRA (225 rows) + merge
# (Or skip SFT and download `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora` directly!)
python scripts/training/sft.py projects/ft_gemma/configs/sft_gemma4_lora.yaml
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/ft-gemma4-sft-v2-lora \
  --output_dir checkpoints/ft-gemma4-sft-v2-merged \
  --dtype bfloat16

# Stage 2B: Recreate the exact 17 zero-FP White Circle policies under your own API key
export WHITECIRCLE_API_KEY=wc-...
export WHITECIRCLE_ENV_ID=<your-whitecircle-environment-uuid>
python projects/ft_gemma/whitecircle_setup.py --preset v4-17 --create \
  --environment-id "$WHITECIRCLE_ENV_ID" \
  --write-ids-json data/ft_gemma/wc_v4_17_ids.json \
  --apply-config

# Launch Online GRPO Arm B (against stock Halo vllm-0.32.0 server on GPU 0)
HALO_SANDBOX_BACKEND=modal FT_GEMMA_GRADING_MODE=strict_verified FT_GEMMA_GRADER_WORKERS=4 \
  WHITECIRCLE_ENV_ID="$WHITECIRCLE_ENV_ID" \
  torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py \
  projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml
```

## Platforms used

- **White Circle (`white-circle`):** Live online `view: final` reward verification during Stage 2B Online GRPO using 17 calibrated zero-false-positive anti-reward-hacking & backend security policies (`exponent: 8.0`, `weight: 0.5`, paced `0.72s/call`, `1.000` scored rate across `100/100` steps; reproducible via `projects/ft_gemma/whitecircle_setup.py --preset v4-17 --create`).
- **Firecrawl (`firecrawl`):** Live scraping of 20 authoritative OWASP, Python stdlib, FastAPI, and SQLAlchemy security documents with SHA-256 provenance for Stage 1 grounding.
- **Modal (`modal`):** Confined gVisor rollout sandboxes (`HALO_SANDBOX_BACKEND=modal`, 4 workers) for untrusted Python test execution during Stage 2B Online GRPO.
- **Baseten (`baseten`):** Primary synthetic teacher (`zai-org/GLM-5.4`) generating tasks, hidden security suites, and hardened reference solutions across 44 orthogonal blueprints (supplemented by Mistral `devstral-medium-latest` and HF `Qwen3-Coder-480B`).
- **OpenRouter (`openrouter`):** Cross-family adversarial critic (`anthropic/claude-sonnet-5.5`) auditing task specs and tests prior to dual-sandbox verification and contamination screening.

## What it builds on

Built on stock Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `google/gemma-4-26B-A4B-it` with zero Halo core modifications.

## Limits

Tasks scope to self-contained single-module Python 3.12 standard-library backend and agent tool-policy services rather than multi-file repositories or compiled languages. Arm B Online GRPO incurs paced White Circle API check latency (`0.72s/call`) per rollout batch compared to surface-only Arm A.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
