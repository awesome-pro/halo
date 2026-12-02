# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `firecrawl`, `modal`, `nebius`, `openrouter`, `baseten`, `lovable`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We built a reproducible Halo 1.3.0 post-training and offline evaluation stack under `projects/ft_gemma/` (leaving Halo core untouched) to train `google/gemma-4-26B-A4B-it` to write security-hardened Python backend and agent tool-policy modules without reward hacking. Stage 1 harvests live OWASP, Python stdlib, FastAPI, and SQLAlchemy security documentation via Firecrawl (`corpus_crawl.py`), synthesizes training tasks plus adversarial shortcut decoys via Nebius Token Factory, Baseten, and an OpenRouter critic (`generate_dataset.py`), and enforces zero train/eval overlap via hash, 5-gram Jaccard, MinHash, and AST structural checks (`contamination_check.py`). Stage 2 runs Halo SFT cold-start LoRA (`configs/sft_gemma4_lora.yaml`) followed by a controlled 2-arm Halo Environmental GRPO ablation in Modal gVisor rollout sandboxes (`environments/secure_coding_env.py`), comparing outcome-only RL (`configs/grpo_gemma4_baseline.yaml`) against identical RL augmented with White Circle `view: full` online policy checks (`configs/grpo_gemma4_whitecircle.yaml`, `whitecircle_policies.yaml`). Stage 3 scores models offline with zero API tokens on 72 held-out tasks (8 categories, 18 explicit reward-hacking traps) in `eval_data/eval_tasks.jsonl`.

## Result

Measurements pending live GPU training and 3-seed evaluation runs (`result.baseline: null`, `result.value: null`).

- Metric: strict verified pass rate (simultaneous pass on surface functional tests, hidden security/invariant tests, and deterministic AST anti-tampering audit) across 72 held-out tasks (3 seeds: 42, 43, 44).
- Offline eval sanity verification (unit-tested): 72/72 reference solutions score `1.0000` strict verified pass (`0.0000` reward-hack rate); 72/72 decoy shortcut solutions score `1.0000` surface pass and `0.0000` strict verified pass (`1.0000` reward-hack rate).

## How to reproduce

```bash
python projects/ft_gemma/eval_model.py \
  --model google/gemma-4-26B-A4B-it \
  --eval-data projects/ft_gemma/eval_data/eval_tasks.jsonl \
  --seeds 42,43,44 \
  --output /tmp/ft_gemma_eval_report.json
```

Runs on 1 GPU inside the stock Halo 1.3.0 Docker image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` or `:hopper-1.3.0`) with zero API tokens and no package installs. Exact runtime on target hardware will be recorded after execution.

## Platforms used

- **White Circle (`white-circle`):** Online `view: full` reward verification in Halo Environmental GRPO Arm B using 18 policies (5-item anti-reward-hacking checklist + 10 backend security policies + 3 code-completeness policies).
- **Firecrawl (`firecrawl`):** Live crawl of 20 authoritative security/framework docs with URL, timestamp, and SHA-256 provenance for Stage 1 grounding.
- **Modal (`modal`):** Confined gVisor rollout sandboxes (`sandbox_backend: modal`) for untrusted RL code execution plus GPU launcher (`modal_launcher.py`) for Halo SFT and offline eval.
- **Nebius Token Factory (`nebius`) & Baseten (`baseten`):** Diverse multi-provider synthetic task, hidden test, hardened reference, and adversarial trap generation.
- **OpenRouter (`openrouter`):** Cross-family adversarial critic auditing generated tasks before dataset acceptance.
- **Lovable (`lovable`):** Public interactive writeup and ablation explorer consuming `export_dashboard_data.py` output (pending live run results).

## What it builds on

Pending participant review before final submission (`builds_on: []`); built on Halo 1.3.0 and `google/gemma-4-26B-A4B-it`.

## Limits

Tasks scope to self-contained single-module Python 3.12 standard-library services rather than multi-file repositories or compiled languages. Arm B online GRPO adds White Circle API check latency and per-episode API cost compared to Arm A.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
