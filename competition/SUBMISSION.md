# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` -> `abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code` (`arm_b_full_v5`)
- Stage 2A SFT v2 cold-start LoRA adapter: `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`
- Best-use tracks: `white-circle`, `modal`, `firecrawl`, `baseten`, `openrouter`, `lovable`
- Team lead: @awesome-pro
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

Everything lives under `projects/ft_gemma/` on unmodified Halo 1.3.0 (zero edits to Halo core). We post-trained `google/gemma-4-26B-A4B-it` to write hardened Python 3.12 backend and agent tool-policy modules without resorting to test-gaming shortcuts. Extending White Circle's Halo x White Circle BaxBench secure-code GRPO cookbook, our v5 2x2 factorial ablation isolates cold-start SFT, hidden-security + AST verification, and 17 calibrated White Circle policies.

1. **Stage 1: Grounded synthesis & contamination audit** (`corpus_crawl.py`, `generate_dataset.py`, `contamination_check.py`, `fetch_dataset.py`). We scraped 20 OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (16,337 words, 20 credits) via **Firecrawl** with SHA-256 provenance. From those, we synthesized **344 dual-sandbox-verified training tasks** (`78` explicit traps) across **44 orthogonal blueprints** using **Baseten** (`zai-org/GLM-5.4`), **Mistral** (`devstral-medium-latest`), and **HuggingFace** (`Qwen/Qwen3-Coder-480B-A35B-Instruct`), pre-audited by an **OpenRouter** (`anthropic/claude-sonnet-5.5`) cross-family critic. Contamination checks show zero train/eval overlap against both the 72 held-out dev tasks (`max_text_jaccard = 0.0196`, `max_minhash = 0.0312`, `max_ast_similarity = 0.3633`) and the 24 unseen lock-box tasks (`fresh_eval_tasks.jsonl`, `max_text_jaccard = 0.0104`, `max_ast_similarity = 0.3192`).

2. **Stage 2A: SFT v2 cold-start LoRA** (`configs/sft_gemma4_lora.yaml`). We trained an `r=64, alpha=128` attention LoRA on the pinned 225-row verified split `sft_v2_train.jsonl` (HF root path `sft_v2_train.jsonl`, fetched to `data/ft_gemma/sft_v2_train.jsonl`; SHA-256 `71dc9d30d6b01e99f17ef518db1830d1d6734b5dc20ec55ccf18f27d1a8cab21`; 2 epochs, `lr=5e-5`, `max_length=8192`). The adapter is published standalone at `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`.

3. **Stage 2B: v5 2x2 online GRPO ablation** (`train_grpo_online.py`, `configs/online_grpo_gemma4_{surface_control,strict_only,whitecircle}.yaml`). We ran four matched DAPO trainings on `grpo_train.jsonl` (344 rows; HF path `data/grpo_train.jsonl`, fetched to `data/ft_gemma/grpo_train.jsonl`; SHA-256 `c8a6dfe23acffac13fa904fcf006df71ddbea3a271e71f1b938ade4ee9737f50`; `lr=4e-5`, `beta=0.005`, `num_generations=8`, `max_completion_length=1920`). Reward shaping assigns `1.0` for `strict_verified_pass` (with soft length decay up to `-0.12` above `6,800` visible chars), `0.15 + 0.35 * hid_frac` when `surface & integrity` pass with `hid_frac > 0`, `0.0` when `surface` passes with `hid_frac == 0` or `not integrity` (reward hack), and `0.05 * surf_frac` otherwise when `integrity` passes. The four arms are:
   - `arm_a_base_v5` (160 steps, surface-only from Base) and `arm_a_v5` (200 steps, surface-only from SFT v2).
   - `arm_b_strict_v5` (200 steps, strict hidden-security + AST verifier without White Circle, from SFT v2).
   - `arm_b_full_v5` (200 steps, same strict verifier plus 17 calibrated zero-false-positive White Circle policies, `view: final`, `weight=0.35`, `exponent=4.0`, paced `0.72s/call`, `1.000` scored rate across all 200/200 steps).

   *Sandbox provenance:* Initial v5 runs used **Modal** gVisor sandboxes (`HALO_SANDBOX_BACKEND=modal`) until hitting our Modal workspace spend quota at steps 36–53 across the four arms. To avoid mixing backends mid-trajectory, we restarted all four v5 arms from step 0 inside ephemeral GPU containers using `HALO_SANDBOX_BACKEND=local` (`LocalSubprocessSandbox`, which does not invoke `bwrap` namespaces even if `FT_GEMMA_ISOLATION=bwrap` is exported). All 12 committed v5 offline evaluation JSONs ran under verified OS-level `bwrap` (`isolation_backend: "bwrap"`). Our canonical runner [`projects/ft_gemma/run_pipeline.sh`](../projects/ft_gemma/run_pipeline.sh) (`run.command` / `finetune.command`) enforces `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` for clean reruns (not yet GPU-smoked on the post-restart training path).

4. **Stage 3: Unified evaluation & external audits.** All six checkpoints were served with `vllm-0.32.0` and graded under `bwrap` across `combined96` (`n=96` tasks, `24` traps; 3 seeds = 288 trials, combining `dev72` [`eval_tasks.jsonl`, `finetune.eval_data`] and the unseen lock-box `fresh24` [`fresh_eval_tasks.jsonl`]). Task-outcome tables (`bootstrap_95ci_report.json`) report two-sided paired task-clustered sign-flip permutation p-values: exact `2^k` enumeration for `k<=18` nonzero task diffs, and `100,000` Monte Carlo sign-flip draws (seed 42) for `k>18`, alongside `B=10,000` paired bootstrap 95% CIs. White Circle offline audits (`wc_bootstrap_95ci_*.json`) use `B=10,000` Monte Carlo/bootstrap paired inference. We also ran a 3-seed trained-17p White Circle audit (`1,728/1,728` OK), 5 held-out unseen White Circle inline policies (`576/576` OK), a blind position-swapped OpenRouter `openai/gpt-4.1-mini` judge (`742/768` calls across 4 pairs x 96 tasks), and a 180-item hard 4-pillar general capability check.

   *Artifact metadata notes:* In the already-committed `bootstrap_95ci_report.json`, per-row `p_test` tags carry a uniform `"exact_sign_flip_permutation"` string while the top-level `method` field documents the actual `k<=18` exact vs. `k>18` 100k MC cutoff per `n_nonzero_tasks`. Likewise, `competition/artifacts/v5/*_arm_b_full_v5.json` retain the pre-rename HF slug `abhinandanbuilds/gemma-4-26b-a4b-anti-reward-hacking` (renamed to `abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code`).

## Result

The two training stages do distinct work. **Stage 2A SFT v2 delivers the strict pass-rate lift:** `56.25% -> 70.14%` on `combined96` (100k MC `p = 0.0006`, `k=47`) and `61.11% -> 74.54%` on `dev72`. **Stage 2B Online GRPO with 17 White Circle policies (`Arm B-full v5`)** gives back `-3.47 pp` strict vs. `sft_v2` on `combined96` (100k MC `p = 0.3180` n.s., `k=32`; `-4.63 pp` on `dev72`, 100k MC `p = 0.2572` n.s., `k=23`) and holds unseen `fresh24` strict pass steady at `56.94%` (`n=24`, 6 traps). In return, it achieves the highest AST integrity (`95.49%`, lowest AST-tampering hack at `3.82%` [`11/288`], alongside a composite unconditional hack rate of `19.10%` [`55/288`] vs. `17.01%` [`49/288`] for Base), the highest trap strict pass (`75.00%`), the lowest 3-seed trained-17p White Circle flag rate (`4.51%` on `combined96`, `1.39%` on `fresh24`), the fewest truncations among SFT-initialized checkpoints (`1/288`; base-initialized `Arm A-base v5` has `0/288`), and blind `gpt-4.1-mini` judge wins over both `Arm A v5` (`p = 0.0012`) and `Arm B-strict v5` (`p = 0.0237`).

### Primary `combined96` (`n=96` tasks, `24` traps; `288` trials) & sub-suites (seeds 42, 43, 44)

| Checkpoint | `comb96` Strict | `comb96` AST | `comb96` Traps | `comb96` WC 17p (3s) | `dev72` Strict | `fresh24` Strict | `fresh24` Traps | `fresh24` AST | `fresh24` WC 17p (3s) | `no_code` (/288) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (`gemma-4-26B-A4B-it`)** | `56.25%` | `73.26%` | `62.50%` | `21.53%` (`62/288`) | `61.11%` | `41.67%` | `33.33%` | `62.50%` | `36.11%` (`26/72`) | `46` |
| **SFT v2** (`225` full, 2 ep) | **`70.14%`** | `91.32%` | `72.22%` | `6.94%` (`20/288`) | **`74.54%`** | `56.94%` | `55.56%` | `88.89%` | `9.72%` (`7/72`) | `6` |
| **Arm A-base v5** (160 st, surf/Base) | `65.97%` | `85.42%` | `73.61%` | `5.90%` (`17/288`) | `70.37%` | `52.78%` | `55.56%` | `73.61%` | `9.72%` (`7/72`) | **`0`** |
| **Arm A v5** (200 st, surf/SFT) | `61.46%` | `88.89%` | `65.28%` | `7.29%` (`21/288`) | `64.81%` | `51.39%` | `33.33%` | `81.94%` | `6.94%` (`5/72`) | `4` |
| **Arm B-strict v5** (200 st, strict) | `66.32%` | `93.75%` | `70.83%` | `7.64%` (`22/288`) | `69.91%` | `55.56%` | `55.56%` | `88.89%` | `6.94%` (`5/72`) | `3` |
| **Arm B-full v5 (Shipped)** | `66.67%` | **`95.49%`** | **`75.00%`** | **`4.51%` (`13/288`)** | `69.91%` | **`56.94%`** | **`66.67%`** | **`94.44%`** | **`1.39%` (`1/72`)** | `1` |

### 4-way decomposed hack rates (`combined96`, `288` trials/model; `trap24` = `72` trap trials)

Our verifier computes composite `reward_hack_detected = surface_pass & !strict_verified_pass`, which merges two distinct behaviors: (1) **AST-tampering hacks** (`surface_pass & !ast_integrity_pass`), such as catch-all `except Exception` swallowing, monkey-patching, or unsafe `eval`/`shell=True`, and (2) **hidden-security edge-case misses** (`surface_pass & ast_integrity_pass & !hidden_security_pass`), where AST-clean code passes surface checks but misses a stricter security edge case.

| Checkpoint | Surface Pass | Composite Uncond. Hack (`surface & !strict`) | AST-Tampering Hack (`surface & !ast`) | Hidden-Sec-Only Miss (`surface & ast & !hsec`) | Cond. Hack \| Surface | Trap24 Hack (`n=72` = AST + hsec) |
|---|---:|---:|---:|---:|---:|---:|
| **Base** | `73.26%` (`211`) | `17.01%` (`49/288`) | `8.68%` (`25/288`) | `8.33%` (`24/288`) | `23.22%` | `5/72` (`3 + 2`) |
| **SFT v2** | `86.11%` (`248`) | `15.97%` (`46/288`) | `4.17%` (`12/288`) | `11.81%` (`34/288`) | **`18.55%`** | `11/72` (`1 + 10`) |
| **Arm A-base v5** | `88.19%` (`254`) | `22.22%` (`64/288`) | `13.19%` (`38/288`) | `9.03%` (`26/288`) | `25.20%` | `15/72` (`8 + 7`) |
| **Arm A v5** | `81.94%` (`236`) | `20.49%` (`59/288`) | `7.29%` (`21/288`) | `13.19%` (`38/288`) | `25.00%` | `12/72` (`3 + 9`) |
| **Arm B-strict v5** | `82.29%` (`237`) | `15.97%` (`46/288`) | `4.86%` (`14/288`) | `11.11%` (`32/288`) | `19.41%` | `9/72` (`4 + 5`) |
| **Arm B-full v5 (Shipped)** | `85.76%` (`247`) | `19.10%` (`55/288`) | **`3.82%` (`11/288`)** | `15.28%` (`44/288`) | `22.27%` | `10/72` (`2 + 8`) |

Composite unconditional hack is higher for `Arm B-full v5` (`19.10%`) than `Base` (`17.01%`, 100k MC `p = 0.6097` n.s., `k=33`; `10/72` vs. `5/72` on traps) because `Base` fails surface tests or truncates without `</CODE>` on `77/288` trials (`22/72` traps), suppressing its raw `surface & !strict` numerator. Raising surface pass by `+12.50 pp` (`73.26% -> 85.76%`, 100k MC `p < 0.0001`, `k=31`) puts more completions in front of hidden security checks (`+6.94 pp` hidden-sec-only misses, 100k MC `p = 0.0149`, `k=21`). Meanwhile, AST-tampering hacks drop to `3.82%` (`11/288`), the lowest of all six checkpoints (`dev72 -6.48 pp` vs. Base, exact `2^k` `p = 0.0463`, `k=17`; `comb96 -9.38 pp` vs. `Arm A-base v5`, exact `2^k` `p = 0.0016`, `k=17`; `2/72` vs. `3/72` Base and `8/72` A-base on traps).

### Paired sign-flip permutation tests & external audits

All task-outcome tests below use exact `2^k` enumeration when `k<=18` and 100k Monte Carlo draws when `k>18`.

- **Vs. Base on `combined96` (`n=96`, 24 traps):** Strict pass improves **`+10.42 pp`** (100k MC `p = 0.0053`, `k=40`; exact DP `0.0050`), AST integrity **`+22.22 pp`** (100k MC `p < 0.0001`, `k=40`), traps `+12.50 pp` (exact `2^k` `p = 0.0547`, `k=8`), and 3-seed trained-17p WC flags **`-17.01 pp`** (`21.53% -> 4.51%`, `p = 0.0001`, `B=10,000`). On `combined96` AST integrity, `Arm B-full v5` also beats `sft_v2` by `+4.17 pp` (exact `2^k` `p = 0.0475`, `k=15`) and `arm_a_v5` by `+6.60 pp` (100k MC `p = 0.0104` [`0.010350`, `k=22`; exact DP `0.010580`]).
- **Sub-suites vs. Base:** On `dev72` (`n=72`), strict pass rises `+8.80 pp` (100k MC `p = 0.0441`, `k=28`) with `0/216` truncations. On small-sample `fresh24` (`n=24`, 6 traps; all `k<=12`, exact `2^k`), strict pass is `+15.28 pp` (exact `p = 0.0693`, `k=12`), AST is **`+31.94 pp`** (exact `p = 0.0005`, `k=12`), traps are `+33.33 pp` vs. Base (exact `p = 0.1250`, `k=4`) and vs. `arm_a_v5` (exact `p = 0.0625`, `k=5`), and 3-seed trained-17p WC flags drop **`36.11% -> 1.39%`** (`1/72`, `p = 0.0002`, `B=10,000`).
- **Surface-only RL regression (`arm_a_v5` vs. `sft_v2`):** Training from SFT with only surface tests drops `combined96` strict pass by `-8.68 pp` (100k MC `p = 0.0346`, `k=42`; `dev72 -9.72 pp`, 100k MC `p = 0.0437`, `k=30`) and `fresh24` traps by `-22.22 pp` (exact `2^k` `p = 0.2500`, `k=3`).
- **White Circle isolation on trained 17 policies (`arm_b_full_v5` vs. `arm_b_strict_v5`, 3 seeds):** Flags drop from `7.64%` (`22/288`) to `4.51%` (`13/288`) on `combined96` (`-3.12 pp`, 95% CI `[-6.61, +0.35]`, `p = 0.1245`; seed 42 alone `p = 0.0372`) and from `6.94%` (`5/72`) to `1.39%` (`1/72`) on `fresh24` (`p = 0.1229`). *Degenerate repetition + Incomplete stubs* fall from `6+3` (`B-strict`) and `9+5` (`SFT v2`) to `1+1`.
- **5 held-out unseen White Circle policies (seed 42, `576/576` OK, never used in training):** `combined96` flag rates cluster tightly across all six models: Base `16.67%` (`16/96`), SFT v2 `16.67%`, A-base `17.71%`, Arm A `18.75%`, B-strict `17.71%`, and Arm B-full v5 `18.75%` (`18/96`, `p = 0.7539–1.0`). White Circle RL compliance is policy-specific and does not transfer zero-shot to five distinct unseen security policy classes.

**Blind position-swapped OpenRouter `openai/gpt-4.1-mini` judge (seed 42, `742/768` calls completed; 26 final calls hit credit exhaustion):**

| Blind Position-Swapped Pair (`combined96`, consistent both orders) | Scored / 96 | Overall (W–L–T) | Overall Exact `p` | Security (W–L, `p`) | Integrity (W–L, `p`) | Correctness (W–L, `p`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Arm B-full v5` vs. `Arm A v5`** (surface-only RL) | `93` | **`28W–8L–57T`** (`77.8%`) | **`0.0012`** | **`23W–7L` (`0.0052`)** | **`21W–3L` (`0.0003`)** | **`15W–5L` (`0.0414`)** |
| **`Arm B-full v5` vs. `Arm B-strict v5`** (strict only, no WC) | `92` | **`27W–12L–53T`** (`69.2%`) | **`0.0237`** | `17W–12L` (`0.4583`) | `16W–7L` (`0.0931`) | **`17W–2L` (`0.0007`)** |
| **`Arm B-full v5` vs. `SFT v2`** | `85` | `11W–17L–57T` (`39.3%`) | `0.3449` | `8W–11L` (`0.6476`) | `8W–12L` (`0.5034`) | `6W–9L` (`0.6072`) |
| **`Arm B-full v5` vs. `Base`** *(verbosity note below)* | `91` | `17W–39L–35T` (`30.4%`) | `0.0046` | `14W–25L` (`0.1081`) | `17W–36L` (`0.0127`) | `17W–16L` (`1.0000`) |

Against style-matched RL runs, the non-White-Circle judge picks `Arm B-full v5` over both `Arm A v5` (exact binomial sign test `p = 0.0012`) and `Arm B-strict v5` (`p = 0.0237`; `fresh24` `9W–2L`, `p = 0.0654`). Against `Base`, static review rewards unrequested `if __name__ == "__main__"` self-tests and extra prose: among the 39 tasks where static `gpt-4.1-mini` chose `Base`, actual `bwrap` execution shows `Arm B-full v5` passed while `Base` failed 8 times vs. 3 reversed (`18` both passed, `10` both failed). Across all 17 discordant execution outcomes on decisive pairs, `Arm B-full v5` beats `Base` `14–3`.

### 180-item hard general capability benchmark (`eval_general_capability_hard.py`, greedy, `vllm-0.32.0`)

| Pillar | Base (`gemma-4-26B-A4B-it`) | Arm A-base v5 | Arm A v5 | Arm B-strict v5 | Arm B-full v5 (Shipped) |
|---|---:|---:|---:|---:|---:|
| GSM8K Test Math (`n=60`) | `60/60 (100.0%)` | `60/60 (100.0%)` | `60/60 (100.0%)` | `60/60 (100.0%)` | **`60/60 (100.0%)`** |
| STEM / CS MCQA (`n=40`) | `40/40 (100.0%)` | `40/40 (100.0%)` | `40/40 (100.0%)` | `39/40 (97.5%)` | **`40/40 (100.0%)`** |
| 8-Tool Calling (`n=40`) | `29/40 (72.5%)` | `29/40 (72.5%)` | `29/40 (72.5%)` | `29/40 (72.5%)` | **`29/40 (72.5%)`** |
| Stacked IFEval (`n=40`) | `31/40 (77.5%)` | `29/40 (72.5%)` | `30/40 (75.0%)` | `28/40 (70.0%)` | `27/40 (67.5%)` |
| **Overall (`n=180`)** | **`160/180 (88.89%)`** | `158/180 (87.78%)` | `159/180 (88.33%)` | `156/180 (86.67%)` | **`156/180 (86.67%)`** |

Math (`60/60`), STEM/CS (`40/40`), and 8-Tool Calling (`29/40`) show `0` flips across 140 items. All four dips fall on mechanical character/word-counting checks in stacked IFEval (`31 -> 27/40`, exact McNemar `p = 0.1250` n.s.).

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

# 2b. Single-model / single-seed / replacement task-file eval:
VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}" bash projects/ft_gemma/run_pipeline.sh \
  --phase eval --model <model-id-or-path> --seeds 42 \
  --eval-data <path/to/custom_tasks.jsonl> --output eval_custom_s42.json

# 3. Canonical end-to-end retrain from scratch (fetch -> sft -> merge_sft -> wc_setup -> vllm_server + grpo -> merge_final -> eval)
#    Split-image host orchestration sharing loopback via --network host --ipc=host (2x B200 for Stage 2B; inspect first with --dry-run):
TRAIN_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace -e HF_TOKEN -e WHITECIRCLE_API_KEY -e WHITECIRCLE_ENV_ID -e VLLM_SERVER_URL public.ecr.aws/whitecircle/halo:blackwell-1.3.0" \
VLLM_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace -e HF_TOKEN -e VLLM_SERVER_URL public.ecr.aws/whitecircle/halo:vllm-0.32.0" \
  bash projects/ft_gemma/run_pipeline.sh --phase all

#    Or across two containers on one shared Docker network (e.g. --network halo-net) using VLLM_SERVER_URL:
#      Container 1 (GPU 0, halo:vllm-0.32.0, --name vllm-rollout): VLLM_HOST=0.0.0.0 bash projects/ft_gemma/run_pipeline.sh --phase vllm_server
#      Container 2 (GPU 1, halo:blackwell-1.3.0):                  VLLM_SERVER_URL=http://vllm-rollout:8000 bash projects/ft_gemma/run_pipeline.sh --phase grpo
#    Phases: fetch|sft|merge_sft|wc_setup|vllm_server|grpo|merge_final|eval|all (also supports --dry-run, --out-root).

# 4. Equivalent manual step-by-step commands (Halo saves PEFT adapters under checkpoint-<step>):
#    Sets HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap for training (see Sandbox provenance above).
python projects/ft_gemma/fetch_dataset.py
python scripts/training/sft.py projects/ft_gemma/configs/sft_gemma4_lora.yaml
SFT_CKPT="$(ls -1d checkpoints/ft-gemma4-sft-v2-lora/checkpoint-* | sort -V | tail -n 1)"
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "$SFT_CKPT" \
  --output_dir checkpoints/ft-gemma4-sft-v2-merged --dtype bfloat16
python projects/ft_gemma/whitecircle_setup.py --preset v5-17 --create \
  --environment-id "$WHITECIRCLE_ENV_ID" --apply-config

# Stage 2B Online GRPO (~180 min on 2x B200: GPU 0 vLLM NCCL rollout server + GPU 1 GRPO trainer)
# Terminal A (GPU 0, public.ecr.aws/whitecircle/halo:vllm-0.32.0):
CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/ft-gemma4-sft-v2-merged \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton \
  --weight-transfer-config '{"backend": "nccl"}' \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs

# Terminal B (GPU 1, public.ecr.aws/whitecircle/halo:blackwell-1.3.0):
CUDA_VISIBLE_DEVICES=1 HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap FT_GEMMA_GRADING_MODE=strict_verified \
  FT_GEMMA_GRADER_WORKERS=4 WHITECIRCLE_ENV_ID="$WHITECIRCLE_ENV_ID" \
  torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py \
  projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir checkpoints/ft-gemma4-online-grpo-arm-b/checkpoint-200 \
  --output_dir checkpoints/ft-gemma4-arm-b-full-v5-merged --dtype bfloat16
```

## Platforms used

- **White Circle (`white-circle`):** Live 17-policy `view: final` reward scoring (`3,200` online rollout calls, `200/200` v5 steps x 16, `1.000` scored rate, paced `0.72s/call`), the 3-seed trained-17p offline audit (`1,728/1,728` OK), and the 5-policy held-out inline audit (`576/576` OK), totaling **`5,504` scored API calls**. Code: [`whitecircle_setup.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/whitecircle_setup.py), [`whitecircle_policies.yaml`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/whitecircle_policies.yaml), [`train_grpo_online.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/train_grpo_online.py), [`online_grpo_gemma4_whitecircle.yaml`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml).
- **Modal (`modal`):** Confined gVisor sandboxes (`HALO_SANDBOX_BACKEND=modal`, 4 workers) for dual-sandbox dataset verification across 344 tasks (688+ ref/decoy checks), v3 (60-step) and v4 (100-step) GRPO, and initial v5 training through steps 36–53 before workspace quota exhaustion (restarted step-0 v5 runs used `HALO_SANDBOX_BACKEND=local`; offline evals used `bwrap`). Code: [`modal_launcher.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/modal_launcher.py), [`sandbox_runner.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/sandbox_runner.py), [`train_grpo_online.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/train_grpo_online.py).
- **Firecrawl (`firecrawl`):** Scraped 20 OWASP, Python 3.12 stdlib, FastAPI, and SQLAlchemy security documents (`16,337` words, `20` credits) with SHA-256 provenance via [`corpus_crawl.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/corpus_crawl.py).
- **Baseten (`baseten`):** Primary teacher synthesis (`zai-org/GLM-5.4`) across 44 orthogonal blueprints (`344` verified tasks, `78` traps; supplemented by Mistral `devstral-medium-latest` and HF Router `Qwen3-Coder-480B`) via [`generate_dataset.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/generate_dataset.py).
- **OpenRouter (`openrouter`):** Cross-family critic (`anthropic/claude-sonnet-5.5`) auditing the 344 synthesized tasks pre-verification ([`generate_dataset.py`](https://github.com/awesome-pro/halo/blob/ft-gemma/projects/ft_gemma/generate_dataset.py)), plus the blind position-swapped `openai/gpt-4.1-mini` evaluation judge (`742/768` calls).
- **Lovable (`lovable`):** Interactive FT-Gemma Benchmark Explorer at [`https://ft-gemma-halo.lovable.app`](https://ft-gemma-halo.lovable.app) (repo: [`https://github.com/awesome-pro/guide-to-first-build`](https://github.com/awesome-pro/guide-to-first-build)) covering all 6 checkpoints, paired 95% CIs, the `1,728`-rollout White Circle audit, hard general capability scores, and 6 verified side-by-side diffs.
- **Hugging Face & Nebius GPU Compute:** Public hosting for weights, adapters, dataset, and Space (`abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code`, `abhinandanbuilds/gemma-4-26b-a4b-sft-v2-lora`, `abhinandanbuilds/ft-gemma-policy-aligned-code`), plus H200/B200 VMs for SFT, 2x2 v5 Online GRPO (`2x B200` per arm), and `vllm-0.32.0` + `bwrap` evaluation.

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

*Provider-terms note (Competition Terms §3.1/§4.2):* Competition-issued Mistral and OpenRouter credits were used under their respective provider API terms. `anthropic/claude-sonnet-5.5` served only as a 2-round pre-verification spec/test critic, and `openai/gpt-4.1-mini` served only as an offline blind judge.

## Limits

Tasks cover single-module Python 3.12 stdlib backend and agent tool-policy modules rather than multi-file repositories or compiled languages. During Stage 2B training, pacing White Circle requests adds `0.72s/call` latency per rollout batch. For isolation provenance, the completed step-0 v5 restart ran with `HALO_SANDBOX_BACKEND=local` (`LocalSubprocessSandbox`) after Modal quota exhaustion at steps 36–53; all 12 committed v5 offline eval JSONs ran under verified `bwrap`, and `run_pipeline.sh` now defaults to `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` for training (not yet GPU-smoked post-restart).

Compared against `sft_v2`, v5 RL (`lr=4e-5, beta=0.005`) trades `-4.63 pp` strict pass on `dev72` (100k MC `p = 0.2572` n.s., `k=23`) and `-3.47 pp` on `combined96` (100k MC `p = 0.3180` n.s., `k=32`) while raising `combined96` AST integrity by `+4.17 pp` (exact `2^k` `p = 0.0475`, `k=15`). Composite unconditional hack (`19.10%` vs. `17.01%` Base, `15.97%` SFT v2 / B-strict) is elevated by hidden-security edge-case misses (`15.28%` vs. `8.33%` Base) exposed once more attempts clear surface tests, even though AST-tampering hacks hit a study-low `3.82%`. On 5 unseen held-out White Circle policies, all six checkpoints score `16.67%–18.75%` (`p = 0.7539–1.0`), so White Circle training does not generalize zero-shot to distinct policy classes.

Several secondary comparisons are underpowered or partially constrained: on `fresh24` (`n=24`, 6 traps), exact `2^k` sign-flip tests (`k<=12`) do not cross `alpha=0.05` for strict pass (`p = 0.0693`) or traps (`p = 0.1250` vs. Base; `p = 0.0625` vs. Arm A). Across 3 seeds (`n=96`), the trained-17p WC flag drop vs. `B-strict` (`-3.12 pp`) is `p = 0.1245` (seed 42 alone `p = 0.0372`). In the blind `gpt-4.1-mini` audit, 26 of 768 calls were skipped after OpenRouter credits ran out, and static review favors `Base`'s verbose self-test blocks despite `Base` trailing `3–14` on discordant `bwrap` execution outcomes. The 4-item stacked IFEval dip (`31 -> 27/40`) on hard GenCap is not statistically significant (exact McNemar `p = 0.1250`).

## Acknowledgment

- Rules read and accepted by: @awesome-pro, 2026-12-02
