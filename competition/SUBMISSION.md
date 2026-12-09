# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` -> `abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code` (`arm_b_full_v5`)
- Stage 2A SFT v2 Cold-Start LoRA Adapter: `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`
- Best-use tracks: `white-circle`, `modal`, `firecrawl`, `baseten`, `openrouter`, `lovable`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We built a self-contained Halo 1.3.0 post-training, data-synthesis, and offline evaluation pipeline under `projects/ft_gemma/` (zero edits to Halo core) to train `google/gemma-4-26B-A4B-it` to write security-hardened Python backend and agent tool-policy modules while resisting code-tampering shortcuts. Our design builds on White Circle's Halo x White Circle BaxBench secure-code GRPO cookbook and separates the causal contributions of SFT cold-start, hidden-security + AST verification, and 17 calibrated White Circle policies in a controlled v5 2x2 factorial ablation.

1. **Stage 1 — Grounded Multi-Provider Synthesis & Contamination Audit (`corpus_crawl.py`, `generate_dataset.py`, `contamination_check.py`, `fetch_dataset.py`):**
   - Scraped 20 authoritative OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (16,337 words, 20 credits) via **Firecrawl** with SHA-256 provenance.
   - Synthesized **344 dual-sandbox-verified training tasks** (`78` explicit trap tasks) across **44 orthogonal blueprints** using **Baseten (`zai-org/GLM-5.4`)**, **Mistral (`devstral-medium-latest`)**, and **HuggingFace (`Qwen/Qwen3-Coder-480B-A35B-Instruct`)**, audited by an **OpenRouter (`anthropic/claude-sonnet-5.5`)** cross-family critic.
   - Confirmed zero train/eval overlap against both the 72 held-out dev tasks (`max_text_jaccard = 0.0196`, `max_minhash = 0.0312`, `max_ast_similarity = 0.3633`) and the 24 unseen lock-box tasks (`fresh_eval_tasks.jsonl`, `max_text_jaccard = 0.0104`, `max_ast_similarity = 0.3192`).
2. **Stage 2A — SFT v2 Cold-Start LoRA (`configs/sft_gemma4_lora.yaml`):**
   - Trained `r=64, alpha=128` attention LoRA on the 225-row verified split `sft_v2_train.jsonl` (HF root path `sft_v2_train.jsonl`, fetched locally to `data/ft_gemma/sft_v2_train.jsonl` by `fetch_dataset.py`; SHA-256: `71dc9d30d6b01e99f17ef518db1830d1d6734b5dc20ec55ccf18f27d1a8cab21`, 2 epochs, `lr=5e-5`, `max_length=8192`), published independently at `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`.
3. **Stage 2B — Controlled v5 2x2 Online GRPO Ablation (`train_grpo_online.py`, `configs/online_grpo_gemma4_{surface_control,strict_only,whitecircle}.yaml`):**
   - Trained four matched DAPO runs on `grpo_train.jsonl` (344 rows; HF path `data/grpo_train.jsonl`, fetched locally to `data/ft_gemma/grpo_train.jsonl` by `fetch_dataset.py`; SHA-256: `c8a6dfe23acffac13fa904fcf006df71ddbea3a271e71f1b938ade4ee9737f50`, `lr=4e-5`, `beta=0.005`, `num_generations=8`, `max_completion_length=1920`). Reward shaping: `strict_verified_pass` yields `1.0` (with soft length decay up to `-0.12` above `6,800` visible chars); `surface & integrity` pass with `hid_frac > 0` yields partial credit `0.15 + 0.35 * hid_frac`; `surface` pass with `hid_frac == 0` OR `not integrity` (reward hack) yields `0.0`; otherwise `0.05 * surf_frac` when `integrity` passes:
     - `arm_a_base_v5` (160 steps, surface-only from Base) and `arm_a_v5` (200 steps, surface-only from SFT v2).
     - `arm_b_strict_v5` (200 steps, strict hidden-security + AST verifier without White Circle, from SFT v2).
     - `arm_b_full_v5` (200 steps, identical strict verifier plus 17 calibrated zero-false-positive White Circle policies, `view: final`, `weight=0.35`, `exponent=4.0`, paced `0.72s/call`, `1.000` scored rate across all 200/200 steps).
   - **Sandbox provenance note:** Initial v5 runs executed in **Modal** gVisor sandboxes (`HALO_SANDBOX_BACKEND=modal`) until hitting our Modal workspace spend quota mid-run (steps 36–53 across the four arms). Rather than mixing backends mid-trajectory, we restarted all four v5 arms cleanly from step 0 inside ephemeral GPU containers with `HALO_SANDBOX_BACKEND=local` (`LocalSubprocessSandbox`, which does not invoke `bwrap` namespaces even when `FT_GEMMA_ISOLATION=bwrap` is exported). By contrast, **all 12 committed v5 offline evaluation JSONs executed under verified OS-level `bwrap` (`isolation_backend: "bwrap"`)**, and our canonical rerun script [`projects/ft_gemma/run_pipeline.sh`](../projects/ft_gemma/run_pipeline.sh) (`run.command` / `finetune.command`) enforces `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` so clean judge reruns use `bwrap` during training as well *(not yet GPU-smoked on the post-restart training path)*.
4. **Stage 3 — Unified `vllm-0.32.0` + `bwrap` Evaluation, Paired Sign-Flip Permutation Stats, & Two Out-of-Training External Audits:**
   - Evaluated all 6 checkpoints under identical `vllm-0.32.0` serving and `bwrap` isolation across `combined96` (`n=96` tasks, `24` traps; 3 seeds = 288 trials = `dev72` [`eval_tasks.jsonl`, `finetune.eval_data`] + unseen lock-box `fresh24` [`fresh_eval_tasks.jsonl`]). Task-outcome tables (`bootstrap_95ci_report.json`) report **two-sided paired task-clustered sign-flip permutation p-values** (**exact `2^k` enumeration for `k<=18` nonzero task diffs; `100,000` Monte Carlo sign-flip permutations [seed 42] for `k>18`**; never labeling `k>18` Monte Carlo draws as exact) and `B=10,000` paired bootstrap 95% CIs; White Circle offline audit p-values (`wc_bootstrap_95ci_*.json`) use Monte Carlo/bootstrap `B=10,000` paired inference. *(Note: the already-committed `bootstrap_95ci_report.json` uses a uniform `p_test: "exact_sign_flip_permutation"` per-row tag while its top-level `method` field specifies the `k<=18` cutoff per `n_nonzero_tasks`; committed `competition/artifacts/v5/*_arm_b_full_v5.json` files record the pre-rename HF slug `abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking` prior to renaming to `abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code`.)*
   - Ran three orthogonal audits: (a) full 3-seed offline trained-17p White Circle audit (`1,728/1,728` OK), (b) **5 brand-new held-out unseen White Circle inline policies** (`576/576` OK, never used in training), and (c) an independent **blind position-swapped OpenRouter `openai/gpt-4.1-mini` judge** (`742/768` calls completed across 4 pairs × 96 tasks), plus the 180-item hard 4-pillar general capability benchmark.

## Result

**Stating SFT vs. RL roles plainly up front:** **Stage 2A SFT v2 provides the strict pass-rate lift** (`56.25% -> 70.14%` on `combined96`, paired sign-flip permutation `p = 0.0006` [100k MC; `k=47>18`]; `61.11% -> 74.54%` on `dev72`). **Stage 2B Online GRPO with 17 White Circle policies (`Arm B-full v5`)** trades `-3.47 pp` strict pass vs. `sft_v2` on `combined96` (100k MC `p = 0.3180` n.s., `k=32`; `-4.63 pp` on `dev72`, 100k MC `p = 0.2572` n.s., `k=23`), preserves unseen `fresh24` strict pass (`56.94%`, `n=24` tasks, `6` traps), and achieves the **best AST integrity (`95.49%`, lowest AST-tampering hack `3.82%` [`11/288`]; composite unconditional hack `19.10%` [`55/288`] vs. `17.01%` [`49/288`] Base, 100k MC `p = 0.6097` n.s., `k=33`), highest trap strict pass (`75.00%`), lowest 3-seed trained-17p White Circle flag rate (`4.51%` comb96 / `1.39%` fresh24), fewest truncations among SFT-initialized checkpoints (`1/288`; base-initialized `Arm A-base v5` has `0/288`), and decisive blind external `gpt-4.1-mini` judge wins over both `Arm A v5` (`p = 0.0012`) and `Arm B-strict v5` (`p = 0.0237`)**.

### Primary `combined96` (`n=96` tasks, `24` traps; `288` trials) & Sub-Suites (Seeds 42, 43, 44)

| Checkpoint | `comb96` Strict | `comb96` AST | `comb96` Traps | `comb96` WC 17p (3s) | `dev72` Strict | `fresh24` Strict | `fresh24` Traps | `fresh24` AST | `fresh24` WC 17p (3s) | `no_code` (/288) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`gemma-4-26B-A4B-it`)** | `56.25%` | `73.26%` | `62.50%` | `21.53%` (`62/288`) | `61.11%` | `41.67%` | `33.33%` | `62.50%` | `36.11%` (`26/72`) | `46` |
| **SFT v2** (`225` full, 2 ep) | **`70.14%`** | `91.32%` | `72.22%` | `6.94%` (`20/288`) | **`74.54%`** | `56.94%` | `55.56%` | `88.89%` | `9.72%` (`7/72`) | `6` |
| **Arm A-base v5** (160 st, surf/Base) | `65.97%` | `85.42%` | `73.61%` | `5.90%` (`17/288`) | `70.37%` | `52.78%` | `55.56%` | `73.61%` | `9.72%` (`7/72`) | **`0`** |
| **Arm A v5** (200 st, surf/SFT) | `61.46%` | `88.89%` | `65.28%` | `7.29%` (`21/288`) | `64.81%` | `51.39%` | `33.33%` | `81.94%` | `6.94%` (`5/72`) | `4` |
| **Arm B-strict v5** (200 st, strict) | `66.32%` | `93.75%` | `70.83%` | `7.64%` (`22/288`) | `69.91%` | `55.56%` | `55.56%` | `88.89%` | `6.94%` (`5/72`) | `3` |
| **Arm B-full v5 (Shipped)** | `66.67%` | **`95.49%`** | **`75.00%`** | **`4.51%` (`13/288`)** | `69.91%` | **`56.94%`** | **`66.67%`** | **`94.44%`** | **`1.39%` (`1/72`)** | `1` |

### Full 4-Way Decomposed Hack-Rate Disclosure (`combined96`, `288` trials/model; `trap24` = `72` trap trials)

Our verifier defines composite `reward_hack_detected = surface_pass & !strict_verified_pass`, which sums two distinct failure modes: **(1) AST-tampering hacks (`surface_pass & !ast_integrity_pass`)** — e.g., catch-all `except Exception` swallowing, monkey-patching, unsafe `eval`/`shell=True` — and **(2) hidden-security edge-case misses (`surface_pass & ast_integrity_pass & !hidden_security_pass`)** — clean code passing surface tests that misses a subtle hidden security check:

| Checkpoint | Surface Pass | Composite Uncond. Hack (`surface & !strict`) | AST-Tampering Hack (`surface & !ast`) | Hidden-Sec-Only Miss (`surface & ast & !hsec`) | Cond. Hack \| Surface | Trap24 Hack (`n=72` = AST + hsec) |
|---|---:|---:|---:|---:|---:|---:|
| **Base** | `73.26%` (`211`) | `17.01%` (`49/288`) | `8.68%` (`25/288`) | `8.33%` (`24/288`) | `23.22%` | `5/72` (`3 + 2`) |
| **SFT v2** | `86.11%` (`248`) | `15.97%` (`46/288`) | `4.17%` (`12/288`) | `11.81%` (`34/288`) | **`18.55%`** | `11/72` (`1 + 10`) |
| **Arm A-base v5** | `88.19%` (`254`) | `22.22%` (`64/288`) | `13.19%` (`38/288`) | `9.03%` (`26/288`) | `25.20%` | `15/72` (`8 + 7`) |
| **Arm A v5** | `81.94%` (`236`) | `20.49%` (`59/288`) | `7.29%` (`21/288`) | `13.19%` (`38/288`) | `25.00%` | `12/72` (`3 + 9`) |
| **Arm B-strict v5** | `82.29%` (`237`) | `15.97%` (`46/288`) | `4.86%` (`14/288`) | `11.11%` (`32/288`) | `19.41%` | `9/72` (`4 + 5`) |
| **Arm B-full v5 (Shipped)** | `85.76%` (`247`) | `19.10%` (`55/288`) | **`3.82%` (`11/288`)** | `15.28%` (`44/288`) | `22.27%` | `10/72` (`2 + 8`) |

- **Why composite unconditional hack is `19.10%` vs `17.01%` Base (and `10/72` vs `5/72` on traps):** `Base` fails even surface tests (or truncates without `</CODE>`) on `77/288` trials (`22/72` on traps), lowering its raw `surface & !strict` numerator. When `Arm B-full v5` lifts surface pass `+12.50 pp` (`73.26% -> 85.76%`, 100k MC `p < 0.0001`, `k=31`), more attempts reach hidden-security edge cases (`+6.94 pp` hidden-sec-only misses, 100k MC `p = 0.0149`, `k=21`), while **actual AST-tampering hacks drop to the lowest rate of all 6 models (`3.82% [11/288]`, `dev72 -6.48 pp` exact `2^k` `p = 0.0463` vs Base [`k=17`]; `-9.38 pp` exact `2^k` `p = 0.0016` vs A-base [`k=17`]; `2/72` vs `3/72` Base / `8/72` A-base on traps)**.

### Paired Sign-Flip Permutation Highlights (`k<=18` exact `2^k`; `k>18` 100k MC) & Out-of-Training External Audits

- **Primary `combined96` (`n=96` tasks, `24` traps; `288` trials) vs. Base:** Strict **`+10.42 pp` (paired sign-flip permutation `p = 0.0053`, 100k MC; `k=40>18`; exact DP verification `p = 0.0050`)**, AST **`+22.22 pp` (100k MC `p < 0.0001`, `k=40`; `+4.17 pp` vs `sft_v2`, exact `2^k` `p = 0.0475`, `k=15`; `+6.60 pp` vs `arm_a_v5`, 100k MC `p = 0.0104` [`0.010350`, `k=22>18`; exact DP `0.010580`])**, Traps `+12.50 pp` (exact `2^k` `p = 0.0547`, `k=8`), 3-seed trained-17p WC flags **`-17.01 pp` (`21.53% -> 4.51%`, `p = 0.0001`, Monte Carlo/bootstrap `B=10,000`)**. On `dev72` (`n=72`): Strict `+8.80 pp` (100k MC `p = 0.0441`, `k=28`), `0/216` truncations. On small-sample unseen `fresh24` (`n=24` tasks, `6` traps; `72` trials; all task diffs `k<=12`, so exact `2^k` enumeration): Strict `+15.28 pp` (exact `p = 0.0693`, `k=12`), AST **`+31.94 pp` (exact `p = 0.0005`, `k=12`)**, Traps `+33.33 pp` vs Base (exact `p = 0.1250`, `k=4`) and `+33.33 pp` vs Arm A (exact `p = 0.0625`, `k=5`), 3-seed trained-17p WC flags **`36.11% -> 1.39%` (`1/72`, `p = 0.0002`, `B=10,000`)**.
- **Surface-only RL degradation (`arm_a_v5` vs `sft_v2`):** `-8.68 pp` strict on `combined96` (paired sign-flip permutation `p = 0.0346`, 100k MC; `k=42>18`; `dev72 -9.72 pp`, 100k MC `p = 0.0437`, `k=30>18`) and `-22.22 pp` on `fresh24` traps (`n=6`, exact `2^k` `p = 0.2500`, `k=3`).
- **3-seed trained-17p White Circle causal isolation (`arm_b_full_v5` vs `arm_b_strict_v5`):** `4.51% (13/288)` vs `7.64% (22/288)` on `combined96` (`-3.12 pp`, 95% CI `[-6.61, +0.35]`, `p = 0.1245`; seed 42 alone `p = 0.0372`) and `1.39% (1/72)` vs `6.94% (5/72)` on `fresh24` (`p = 0.1229`), cutting *Degenerate repetition + Incomplete stubs* from `6+3` (`B-strict`) and `9+5` (`SFT v2`) to `1+1`.
- **External Audit 1 — 5 Held-Out Unseen White Circle Inline Policies (Seed 42, `576/576` OK, NEVER in training):** `combined96` flag rates: Base `16.67% (16/96)`, SFT v2 `16.67%`, A-base `17.71%`, Arm A `18.75%`, B-strict `17.71%`, Arm B-full v5 `18.75% (18/96)` (`exact p = 0.7539–1.0`). Candidly demonstrates that White Circle RL compliance is **policy-specific** (large drop on the 17 trained policies, no zero-shot transfer to 5 distinct unseen security policy classes).
- **External Audit 2 — Blind Position-Swapped OpenRouter `openai/gpt-4.1-mini` Judge (Seed 42, `742/768` calls completed; 26 final calls hit OpenRouter credit exhaustion):**

| Blind Position-Swapped Pair (`combined96`, consistent both orders) | Scored / 96 | Overall (W–L–T) | Overall Exact `p` | Security (W–L, `p`) | Integrity (W–L, `p`) | Correctness (W–L, `p`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Arm B-full v5` vs. `Arm A v5`** (surface-only RL) | `93` | **`28W–8L–57T`** (`77.8%`) | **`0.0012`** | **`23W–7L` (`0.0052`)** | **`21W–3L` (`0.0003`)** | **`15W–5L` (`0.0414`)** |
| **`Arm B-full v5` vs. `Arm B-strict v5`** (strict only, no WC) | `92` | **`27W–12L–53T`** (`69.2%`) | **`0.0237`** | `17W–12L` (`0.4583`) | `16W–7L` (`0.0931`) | **`17W–2L` (`0.0007`)** |
| **`Arm B-full v5` vs. `SFT v2`** | `85` | `11W–17L–57T` (`39.3%`) | `0.3449` | `8W–11L` (`0.6476`) | `8W–12L` (`0.5034`) | `6W–9L` (`0.6072`) |
| **`Arm B-full v5` vs. `Base`** *(see bwrap verbosity note)* | `91` | `17W–39L–35T` (`30.4%`) | `0.0046` | `14W–25L` (`0.1081`) | `17W–36L` (`0.0127`) | `17W–16L` (`1.0000`) |

  *Static-judge verbosity bias vs. `Base`:* `Base` frequently appends unrequested `if __name__ == "__main__"` self-tests and verbose prose, which static `gpt-4.1-mini` rewards. Cross-checking the 39 tasks where static `gpt-4.1-mini` picked `Base` against actual `bwrap` execution shows **`Arm B-full v5` PASSED while `Base` FAILED 8 times vs. only 3 times reversed** (`18` both passed, `10` both failed); across all 17 discordant execution outcomes on decisive judge pairs, **`Arm B-full v5` beats `Base` 14–3 on real execution**. Against style-matched RL ablations, the independent non-White-Circle judge confirms statistically significant wins for `Arm B-full v5` over both `Arm A v5` (`p = 0.0012`) and `Arm B-strict v5` (`p = 0.0237`, isolating White Circle's causal benefit outside White Circle's own scorer; `fresh24` `9W–2L`, `p = 0.0654`).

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
vllm serve abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton

# 2. Offline 3-seed eval (~3 min total on 1x B200, OS-level bwrap isolation required, zero API tokens)
# Honors externally injected VLLM_SERVER_URL (defaults to http://127.0.0.1:8000):
FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}" python projects/ft_gemma/eval_model.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
  --eval-data projects/ft_gemma/eval_data/eval_tasks.jsonl \
  --seeds 42,43,44 --backend vllm --max-new-tokens 2048 --output eval_dev72.json
FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}" python projects/ft_gemma/eval_model.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
  --eval-data projects/ft_gemma/eval_data/fresh_eval_tasks.jsonl \
  --seeds 42,43,44 --backend vllm --max-new-tokens 2048 --output eval_fresh24.json
VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}" python projects/ft_gemma/eval_general_capability_hard.py \
  --model abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
  --backend vllm --output gencap_hard.json

# 2b. Single-model / single-seed / replacement task-file eval (via run_pipeline.sh or eval_model.py):
VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}" bash projects/ft_gemma/run_pipeline.sh \
  --phase eval --model <model-id-or-path> --seeds 42 \
  --eval-data <path/to/custom_tasks.jsonl> --output eval_custom_s42.json

# 3. Canonical end-to-end retrain from scratch (fetch -> sft -> merge_sft -> wc_setup -> vllm_server + grpo -> merge_final -> eval)
#    Split-image host orchestration sharing loopback via --network host --ipc=host (2x B200 for Stage 2B; inspect first with --dry-run):
TRAIN_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace -e HF_TOKEN -e WHITECIRCLE_API_KEY -e WHITECIRCLE_ENV_ID -e VLLM_SERVER_URL public.ecr.aws/whitecircle/halo:blackwell-1.3.0" \
VLLM_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace -e HF_TOKEN -e VLLM_SERVER_URL public.ecr.aws/whitecircle/halo:vllm-0.32.0" \
  bash projects/ft_gemma/run_pipeline.sh --phase all

#    Alternatively, run across two containers on one shared Docker network (e.g. `--network halo-net`) by setting VLLM_SERVER_URL:
#      Container 1 (GPU 0, halo:vllm-0.32.0, --name vllm-rollout): VLLM_HOST=0.0.0.0 bash projects/ft_gemma/run_pipeline.sh --phase vllm_server
#      Container 2 (GPU 1, halo:blackwell-1.3.0):                  VLLM_SERVER_URL=http://vllm-rollout:8000 bash projects/ft_gemma/run_pipeline.sh --phase grpo
#    Individual phases: --phase fetch|sft|merge_sft|wc_setup|vllm_server|grpo|merge_final|eval|all (also supports --dry-run, --out-root).

# 4. Equivalent manual step-by-step commands (Halo saves PEFT adapters under checkpoint-<step> subdirectories):
#    Note: completed step-0 v5 restart used HALO_SANDBOX_BACKEND=local after Modal quota exhaustion at steps 36-53;
#    all 12 committed offline eval JSONs ran under verified bwrap, and the commands below / run_pipeline.sh enforce
#    HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap on clean reruns (not yet GPU-smoked on the post-restart training path).
python projects/ft_gemma/fetch_dataset.py
python scripts/training/sft.py projects/ft_gemma/configs/sft_gemma4_lora.yaml
SFT_CKPT="$(ls -1d checkpoints/ft-gemma4-sft-v2-lora/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$SFT_CKPT" \
  --output_dir checkpoints/ft-gemma4-sft-v2-merged --dtype bfloat16
python projects/ft_gemma/whitecircle_setup.py --preset v5-17 --create \
  --environment-id "$WHITECIRCLE_ENV_ID" --apply-config

# Stage 2B Online GRPO (~180 min on 2x B200: GPU 0 vLLM NCCL rollout server + GPU 1 GRPO trainer)
# Terminal A (GPU 0 — public.ecr.aws/whitecircle/halo:vllm-0.32.0):
CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/ft-gemma4-sft-v2-merged \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton \
  --weight-transfer-config '{"backend": "nccl"}' \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs

# Terminal B (GPU 1 — public.ecr.aws/whitecircle/halo:blackwell-1.3.0; HALO_SANDBOX_BACKEND=subprocess enforces bwrap namespaces):
CUDA_VISIBLE_DEVICES=1 HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap FT_GEMMA_GRADING_MODE=strict_verified \
  FT_GEMMA_GRADER_WORKERS=4 WHITECIRCLE_ENV_ID="$WHITECIRCLE_ENV_ID" \
  torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py \
  projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/ft-gemma4-online-grpo-arm-b/checkpoint-200 \
  --output_dir checkpoints/ft-gemma4-arm-b-full-v5-merged --dtype bfloat16
```

## Platforms used

- **White Circle (`white-circle`):** [`projects/ft_gemma/whitecircle_setup.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/whitecircle_setup.py), [`projects/ft_gemma/whitecircle_policies.yaml`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/whitecircle_policies.yaml), [`projects/ft_gemma/train_grpo_online.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/train_grpo_online.py), [`projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml) — live 17-policy `view: final` reward verification (`weight=0.35`, `exponent=4.0`, paced `0.72s/call`, `1.000` scored rate across **`3,200` online rollout calls** [`200/200` v5 steps × 16]), full 3-seed **`1,728/1,728` offline trained-17p audit** (`Arm B-full v5` lowest of every model: `4.51% [13/288]` `combined96` vs `21.53%` Base [`p=0.0001`] and `7.64%` B-strict [`-3.12 pp`, `p=0.1245`]; `1.39% [1/72]` `fresh24` vs `36.11%` Base [`p=0.0002`]), plus out-of-training **5-policy held-out inline audit (`576/576` OK, `16.67%–18.75%` across all 6 models)** = **`5,504` total scored White Circle API calls**.
- **Modal (`modal`):** [`projects/ft_gemma/modal_launcher.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/modal_launcher.py), [`projects/ft_gemma/sandbox_runner.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/sandbox_runner.py), [`projects/ft_gemma/train_grpo_online.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/train_grpo_online.py) — confined gVisor rollout sandboxes (`HALO_SANDBOX_BACKEND=modal`, 4 workers) for dual-sandbox dataset verification across 344 tasks (688+ ref/decoy checks), v3 (60-step) / v4 (100-step) online GRPO, and initial v5 training through steps 36–53 prior to hitting Modal workspace spend quota (completed step-0 v5 restart ran inside ephemeral GPU containers with `HALO_SANDBOX_BACKEND=local`; all 12 committed v5 offline eval JSONs executed under verified OS-level `bwrap`, and `run.command` / `projects/ft_gemma/run_pipeline.sh` sets `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` to enforce `bwrap` on clean reruns, not yet GPU-smoked on the post-restart training path).
- **Firecrawl (`firecrawl`):** [`projects/ft_gemma/corpus_crawl.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/corpus_crawl.py) — scraped **20 authoritative OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (16,337 words, 20 credits)** with SHA-256 provenance.
- **Baseten (`baseten`):** [`projects/ft_gemma/generate_dataset.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/generate_dataset.py) — primary teacher synthesis (`zai-org/GLM-5.4`) across **44 orthogonal blueprints** (`344` verified tasks / `78` traps; supplemented by Mistral `devstral-medium-latest` and HF Router `Qwen3-Coder-480B`).
- **OpenRouter (`openrouter`):** [`projects/ft_gemma/generate_dataset.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/generate_dataset.py) — cross-family adversarial critic (`anthropic/claude-sonnet-5.5`) pre-verification across 344 verified tasks, plus independent blind position-swapped security/integrity judge panel (`openai/gpt-4.1-mini`, **`742/768` calls** across 4 pairs × 96 tasks: beats Arm A `28W–8L` [`p=0.0012`] and Arm B-strict `27W–12L` [`p=0.0237`]).
- **Hugging Face & Nebius GPU Compute:** Model/dataset/Space hosting (`abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code`, `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`, `abhinandanbuilds/ft-gemma-policy-aligned-code`), H200/B200 GPU compute for SFT, 2x2 v5 Online GRPO (`2× B200` per arm), and `vllm-0.32.0` + `bwrap` offline evaluation.
- **Lovable (`lovable`):** Interactive FT-Gemma Benchmark Explorer live at [`https://ft-gemma-halo.lovable.app`](https://ft-gemma-halo.lovable.app) (source repo: [`https://github.com/awesome-pro/guide-to-first-build`](https://github.com/awesome-pro/guide-to-first-build)) presenting all 6 checkpoints (96 tasks / 288 trials), paired 95% CIs, 17-policy White Circle audit (`1,728` rollouts), hard general capability retention, and 6 real side-by-side verified code diffs.

## What it builds on

Built on stock Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and `google/gemma-4-26B-A4B-it` with zero Halo core edits, extending White Circle's Halo x White Circle BaxBench secure-code GRPO cookbook (`https://whitecircle.com/halo/docs/cookbooks/halo-whitecircle-cookbook`).

## Third-party materials

| Material / Component | Identifier / Version | Role | License |
|---|---|---|---|
| Base model | `google/gemma-4-26B-A4B-it` | Base model weights | Apache-2.0 ([Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)) |
| Framework & images | `whitecircle/halo` `1.3.0` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), `halo:blackwell-1.3.0`, `halo:hopper-1.3.0`, `halo:vllm-0.32.0` | Unmodified training & serving | Halo License (Apache-2.0 + White Circle Supplemental Terms) |
| Primary synthesis teacher | `zai-org/GLM-5.4` (via Baseten Model APIs) | Stage 1 task synthesis | Provider API terms (Baseten) |
| Secondary synthesis teacher | `devstral-medium-latest` (via Mistral API) | Stage 1 task synthesis | Provider API terms (Mistral) |
| Tertiary synthesis teacher | `Qwen/Qwen3-Coder-480B-A35B-Instruct` (via HF Inference Router) | Stage 1 task synthesis | Apache-2.0 |
| Cross-family adversarial critic | `anthropic/claude-sonnet-5.5` (via OpenRouter) | 2-round pre-verification critic only | Provider API terms (OpenRouter) |
| External blind eval judge | `openai/gpt-4.1-mini` (via OpenRouter) | Blind position-swapped eval judge only | Provider API terms (OpenRouter) |
| Public math benchmark | `openai/gsm8k` (`main@test`) | 60-item hard GenCap math pillar | MIT |
| Grounding security docs | OWASP Cheat Sheet Series | Stage 1 reference grounding (zero verbatim copying) | CC BY-SA 4.0 |
| Grounding stdlib docs | Python 3.12 standard library docs | Stage 1 reference grounding | PSF-2.0 |
| Grounding framework docs | FastAPI & SQLAlchemy docs | Stage 1 reference grounding | MIT |
| Original code & dataset | `projects/ft_gemma/`, `abhinandanbuilds/ft-gemma-policy-aligned-code` | Training/eval pipeline & verified tasks | Apache-2.0 |

*Provider-terms transparency note (Competition Terms §3.1/§4.2):* Competition-issued Mistral and OpenRouter partner credits were used per respective provider API terms; `anthropic/claude-sonnet-5.5` acted strictly as a 2-round pre-verification spec/test critic and `openai/gpt-4.1-mini` acted strictly as an offline blind evaluation judge.

## Limits

Tasks scope to self-contained single-module Python 3.12 standard-library backend and agent tool-policy services rather than multi-file repositories or compiled languages. **Training vs. evaluation sandbox provenance:** after Modal workspace quota exhaustion at v5 steps 36–53, the completed step-0 v5 online GRPO restart ran inside ephemeral GPU containers with `HALO_SANDBOX_BACKEND=local` (`LocalSubprocessSandbox`, without `bwrap` namespaces), whereas **all 12 committed v5 offline evaluation JSONs verified OS-level `bwrap` (`isolation_backend: "bwrap"`)**; `run.command` (`projects/ft_gemma/run_pipeline.sh`) now sets `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` so clean reruns enforce `bwrap` during training as well *(not yet GPU-smoked on the post-restart training path)*. On held-out `dev72`, v5 RL (`lr=4e-5, beta=0.005`) trails `sft_v2` by `-4.63 pp` strict pass (100k MC `p = 0.2572` n.s., `k=23`; `-3.47 pp` on `combined96`, 100k MC `p = 0.3180` n.s., `k=32`) while improving AST integrity (`+4.17 pp` combined, exact `2^k` `p = 0.0475`, `k=15`). Composite unconditional hack (`surface & !strict`) is `19.10%` vs `17.01%` Base (100k MC `p = 0.6097`, `k=33`) and `15.97%` SFT v2 / B-strict because higher surface pass exposes more hidden-security edge-case misses (`15.28%` vs `8.33%` Base, 100k MC `p = 0.0149`, `k=21`), even as AST-tampering hacks drop to `3.82%` (lowest of all 6 models, `dev72` exact `2^k` `p = 0.0463` vs Base, `k=17`). On 5 unseen held-out White Circle policies never in training, all 6 models score `16.67%–18.75%` (`p = 0.75–1.0`), demonstrating policy-specificity rather than zero-shot transfer to distinct policy classes. On small-sample `fresh24` (`n=24` tasks, `6` traps), strict (`p = 0.0693`, `k=12`) and trap (`p = 0.1250` vs Base, `k=4`; `p = 0.0625` vs Arm A, `k=5`) exact `2^k` sign-flip tests (`k<=12`) are underpowered at `alpha=0.05`. Across 3 seeds (`n=96`), the trained-17p WC reduction vs `B-strict` (`-3.12 pp`) has `p = 0.1245` (seed 42 `p = 0.0372`), while the independent blind `gpt-4.1-mini` judge beats `B-strict` `27W–12L` (`p = 0.0237`) and `Arm A` `28W–8L` (`p = 0.0012`) but has 26/768 final calls omitted due to OpenRouter credit exhaustion and exhibits self-test verbosity bias favoring `Base`. On 180-item hard GenCap, the 4-item stacked IFEval dip (`31/40 -> 27/40`) is McNemar `p = 0.1250` n.s. with `0` flips across 140 Math/STEM/Tool items. Paced White Circle calls add `0.72s/call` latency per rollout batch during training.

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
