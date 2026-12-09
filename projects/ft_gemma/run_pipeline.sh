#!/usr/bin/env bash
# Canonical end-to-end reproducible runner for Halo Competition track `ft-gemma`
# (`google/gemma-4-26B-A4B-it` -> `abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code`, Arm B-full v5).
#
# Container contract (2x NVIDIA B200 for Stage 2B Online GRPO; 1x B200 for SFT / merge / offline eval):
#   - TRAIN_IMAGE_EXEC : public.ecr.aws/whitecircle/halo:blackwell-1.3.0 (or :hopper-1.3.0)
#                        Used for: fetch, sft, merge_sft, wc_setup, grpo, merge_final
#   - VLLM_IMAGE_EXEC  : public.ecr.aws/whitecircle/halo:vllm-0.32.0
#                        Used for: vllm_server, eval (and temporary eval serving during --phase all)
#   - When unset (default ""), commands run directly in the current environment/container.
#
# Split-image Docker usage (Option A — shared host-loopback namespace for 127.0.0.1:8000 + NCCL weight sync):
#   export HF_TOKEN=...
#   export WHITECIRCLE_API_KEY=...
#   export WHITECIRCLE_ENV_ID=<your-whitecircle-environment-uuid>
#   TRAIN_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace \
#     -e HF_TOKEN -e WHITECIRCLE_API_KEY -e WHITECIRCLE_ENV_ID -e VLLM_SERVER_URL \
#     public.ecr.aws/whitecircle/halo:blackwell-1.3.0" \
#   VLLM_IMAGE_EXEC="docker run --rm --gpus all --network host --ipc=host -v $PWD:/workspace -w /workspace \
#     -e HF_TOKEN -e VLLM_SERVER_URL \
#     public.ecr.aws/whitecircle/halo:vllm-0.32.0" \
#     bash projects/ft_gemma/run_pipeline.sh --phase all
#
# Split-image Docker usage (Option B — two containers on a shared Docker network with external VLLM_SERVER_URL):
#   # Container 1 (GPU 0, halo:vllm-0.32.0, on e.g. `--network halo-net --name vllm-rollout`):
#   VLLM_HOST=0.0.0.0 VLLM_PORT=8000 bash projects/ft_gemma/run_pipeline.sh --phase vllm_server
#   # Container 2 (GPU 1, halo:blackwell-1.3.0, on `--network halo-net`):
#   VLLM_SERVER_URL=http://vllm-rollout:8000 bash projects/ft_gemma/run_pipeline.sh --phase grpo
#
# Standalone single-model / single-seed / replacement-task-file offline evaluation (against any running vLLM server):
#   VLLM_SERVER_URL=http://127.0.0.1:8000 bash projects/ft_gemma/run_pipeline.sh \
#     --phase eval \
#     --model abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code \
#     --seeds 42 \
#     --eval-data path/to/custom_tasks.jsonl \
#     --output eval_custom_s42.json
#
# Note on container user namespaces: `FT_GEMMA_ISOLATION=bwrap` enforces OS-level bubblewrap isolation
# (`--unshare-net --unshare-ipc --unshare-pid --clearenv`), so the runtime running `grpo` / `eval` must permit `bwrap`.
#
# SANDBOX PROVENANCE DISCLOSURE:
#   The completed step-0 v5 online GRPO training restart ran inside ephemeral GPU containers with
#   `HALO_SANDBOX_BACKEND=local` (`LocalSubprocessSandbox`, which does not invoke `bwrap` namespaces) after
#   hitting Modal workspace spend quota at steps 36-53. By contrast, all 12 committed v5 offline evaluation
#   JSONs under `competition/artifacts/v5/` executed under verified OS-level `bwrap` (`isolation_backend: "bwrap"`).
#   This canonical rerun script enforces `HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap` during
#   Stage 2B GRPO training as well (not yet GPU-smoked on the post-restart training path; set
#   `HALO_SANDBOX_BACKEND=modal` only if re-running with Modal gVisor sandboxes enabled).

set -euo pipefail

TRAIN_IMAGE_EXEC="${TRAIN_IMAGE_EXEC:-}"
VLLM_IMAGE_EXEC="${VLLM_IMAGE_EXEC:-}"
DATA_DIR="${DATA_DIR:-data/ft_gemma}"
OUT_ROOT="${OUT_ROOT:-checkpoints}"
SFT_CONFIG="${SFT_CONFIG:-projects/ft_gemma/configs/sft_gemma4_lora.yaml}"
GRPO_CONFIG="${GRPO_CONFIG:-projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml}"
DEFAULT_EVAL_MODEL="abhinandanbuilds/gemma-4-26b-a4b-policy-aligned-code"
DEFAULT_DEV_EVAL_DATA="projects/ft_gemma/eval_data/eval_tasks.jsonl"
DEFAULT_FRESH_EVAL_DATA="projects/ft_gemma/eval_data/fresh_eval_tasks.jsonl"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://${VLLM_HOST}:${VLLM_PORT}}"
VLLM_WAIT_SECONDS="${VLLM_WAIT_SECONDS:-600}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
PYTHON_BIN="${PYTHON_BIN:-python}"

PHASE="all"
DRY_RUN=0
MODEL=""
SEEDS="42,43,44"
EVAL_DATA=""
OUTPUT=""

MANAGED_VLLM_PID=""
MANAGED_VLLM_CONTAINER=""

usage() {
  cat <<'EOF'
Usage: bash projects/ft_gemma/run_pipeline.sh [OPTIONS]

Phases (--phase):
  fetch        Fetch and SHA-256 verify pinned sft_v2_train.jsonl (225) + data/grpo_train.jsonl (344) + eval splits
  sft          Run Stage 2A SFT LoRA (projects/ft_gemma/configs/sft_gemma4_lora.yaml)
  merge_sft    Merge latest Stage 2A SFT LoRA checkpoint-* into <out-root>/ft-gemma4-sft-v2-merged (bfloat16)
  wc_setup     Provision the 17 zero-FP v5-17 White Circle policies and apply UUIDs to GRPO config
  vllm_server  Launch GPU 0 vLLM NCCL rollout server serving <out-root>/ft-gemma4-sft-v2-merged (foreground)
  grpo         Run GPU 1 200-step Stage 2B Online GRPO (HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap)
  merge_final  Merge Stage 2B checkpoint-200 LoRA adapter into <out-root>/ft-gemma4-arm-b-full-v5-merged (bfloat16)
  eval         Run offline vLLM + bwrap evaluation against VLLM_SERVER_URL (default http://127.0.0.1:8000)
  all          Run fetch -> sft -> merge_sft -> wc_setup -> (vllm_server + grpo) -> merge_final -> eval (default)

Options:
  --phase <name>       One of: fetch, sft, merge_sft, wc_setup, vllm_server, grpo, merge_final, eval, all
  --dry-run            Print exact resolved commands without executing them or checking live endpoints
  --model <id|path>    Model ID or local path for eval (default: final merged dir in `all`, shipped HF ID in `eval`)
  --seeds <csv|int>    Single seed or comma-separated seeds for eval (default: 42,43,44)
  --seed <int>         Alias for single-seed --seeds <int>
  --eval-data <path>   Replacement JSONL path (or HF dataset ID) for single-suite eval (default: dev72 + fresh24)
  --output <path>      Output JSON path (with --eval-data, default: eval_report.json) or directory (default: .)
  --out-root <dir>     Root directory for checkpoints (default: checkpoints)
  -h, --help           Show this help text and exit

Environment variables:
  TRAIN_IMAGE_EXEC     Optional wrapper prefix for training container (e.g. `docker run ... halo:blackwell-1.3.0`)
  VLLM_IMAGE_EXEC      Optional wrapper prefix for vLLM container (e.g. `docker run ... halo:vllm-0.32.0`)
  VLLM_SERVER_URL      Rollout/eval vLLM base URL (default: http://127.0.0.1:8000)
  VLLM_HOST            Bind host when launching vllm serve for rollouts (default: 127.0.0.1)
  VLLM_PORT            Bind port when launching vllm serve (default: 8000)
  VLLM_WAIT_SECONDS    Seconds to wait for vLLM /health during `--phase all` (default: 600)
  WHITECIRCLE_ENV_ID   Required for `wc_setup`, `grpo`, and `all` (unless --dry-run)
  WHITECIRCLE_API_KEY  Required by White Circle API at runtime (never printed by this script)
  DATA_DIR             Destination dir for fetch_dataset.py (default: data/ft_gemma)
  MAX_NEW_TOKENS       Eval generation cap passed to eval_model.py (default: 2048)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      [[ $# -ge 2 ]] || { echo "ERROR: --phase requires a value" >&2; exit 2; }
      PHASE="$2"
      shift 2
      ;;
    --phase=*)
      PHASE="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "ERROR: --model requires a value" >&2; exit 2; }
      MODEL="$2"
      shift 2
      ;;
    --model=*)
      MODEL="${1#*=}"
      shift
      ;;
    --seeds|--seed)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
      SEEDS="$2"
      shift 2
      ;;
    --seeds=*|--seed=*)
      SEEDS="${1#*=}"
      shift
      ;;
    --eval-data)
      [[ $# -ge 2 ]] || { echo "ERROR: --eval-data requires a value" >&2; exit 2; }
      EVAL_DATA="$2"
      shift 2
      ;;
    --eval-data=*)
      EVAL_DATA="${1#*=}"
      shift
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "ERROR: --output requires a value" >&2; exit 2; }
      OUTPUT="$2"
      shift 2
      ;;
    --output=*)
      OUTPUT="${1#*=}"
      shift
      ;;
    --out-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --out-root requires a value" >&2; exit 2; }
      OUT_ROOT="$2"
      shift 2
      ;;
    --out-root=*)
      OUT_ROOT="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$PHASE" in
  fetch|sft|merge_sft|wc_setup|vllm_server|grpo|merge_final|eval|all) ;;
  *)
    echo "ERROR: Invalid --phase '$PHASE'. Expected one of: fetch|sft|merge_sft|wc_setup|vllm_server|grpo|merge_final|eval|all" >&2
    exit 2
    ;;
esac

SFT_LORA_DIR="${OUT_ROOT}/ft-gemma4-sft-v2-lora"
SFT_MERGED_DIR="${OUT_ROOT}/ft-gemma4-sft-v2-merged"
GRPO_OUT_DIR="${OUT_ROOT}/ft-gemma4-online-grpo-arm-b"
FINAL_MERGED_DIR="${OUT_ROOT}/ft-gemma4-arm-b-full-v5-merged"

if [[ -n "$MODEL" ]]; then
  EVAL_MODEL="$MODEL"
elif [[ "$PHASE" == "all" ]]; then
  EVAL_MODEL="$FINAL_MERGED_DIR"
else
  EVAL_MODEL="$DEFAULT_EVAL_MODEL"
fi

normalize_base_url() {
  local url="${1%/}"
  url="${url%/v1/chat/completions}"
  url="${url%/v1}"
  printf '%s' "${url%/}"
}

VLLM_BASE_URL="$(normalize_base_url "$VLLM_SERVER_URL")"
VLLM_HEALTH_URL="${VLLM_BASE_URL}/health"

sq() {
  local s="$1"
  local esc
  esc="$(printf '%s\n' "$s" | sed "s/'/'\\\\''/g")"
  printf "'%s'" "$esc"
}

q() {
  local s="$1"
  if [[ "$s" =~ ^[A-Za-z0-9_./:@,=+-]+$ ]]; then
    printf '%s' "$s"
  else
    sq "$s"
  fi
}

format_wrapped_cmd() {
  local prefix="$1"
  local inner="$2"
  if [[ -n "$prefix" ]]; then
    printf '%s bash -lc %s' "$prefix" "$(sq "$inner")"
  else
    printf '%s' "$inner"
  fi
}

run_cmd() {
  local label="$1"
  local prefix="$2"
  local inner="$3"
  local full
  full="$(format_wrapped_cmd "$prefix" "$inner")"
  echo "[ft-gemma] ${label}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  DRY-RUN: ${full}"
  else
    eval "$full"
  fi
}

require_whitecircle_env() {
  local for_phase="$1"
  if [[ -z "${WHITECIRCLE_ENV_ID:-}" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[ft-gemma] NOTE: WHITECIRCLE_ENV_ID is unset (allowed under --dry-run; required for real '${for_phase}' runs)."
    else
      echo "ERROR: WHITECIRCLE_ENV_ID must be exported before running --phase ${for_phase}." >&2
      echo "  export WHITECIRCLE_API_KEY=<your-key>" >&2
      echo "  export WHITECIRCLE_ENV_ID=<your-whitecircle-environment-uuid>" >&2
      exit 1
    fi
  fi
}

stop_managed_vllm() {
  if [[ -n "$MANAGED_VLLM_CONTAINER" ]]; then
    echo "[ft-gemma] Stopping managed vLLM container (${MANAGED_VLLM_CONTAINER})"
    docker rm -f "$MANAGED_VLLM_CONTAINER" >/dev/null 2>&1 || true
    MANAGED_VLLM_CONTAINER=""
  fi
  if [[ -n "$MANAGED_VLLM_PID" ]]; then
    echo "[ft-gemma] Stopping managed vLLM server (pid=${MANAGED_VLLM_PID})"
    pkill -TERM -P "$MANAGED_VLLM_PID" 2>/dev/null || true
    kill -TERM "$MANAGED_VLLM_PID" 2>/dev/null || true
    wait "$MANAGED_VLLM_PID" 2>/dev/null || true
    MANAGED_VLLM_PID=""
  fi
}

trap stop_managed_vllm EXIT INT TERM

vllm_is_healthy() {
  curl -sf --max-time 3 "$VLLM_HEALTH_URL" >/dev/null 2>&1
}

start_managed_vllm() {
  local label="$1"
  local inner="$2"
  local tag="$3"
  local prefix="$VLLM_IMAGE_EXEC"
  local cname=""

  if [[ -n "$prefix" && "$prefix" == docker\ run\ * && "$prefix" != *"--name"* ]]; then
    cname="ft-gemma-vllm-${tag}-$$"
    prefix="${prefix/docker run /docker run --name ${cname} }"
  fi

  local full
  full="$(format_wrapped_cmd "$prefix" "$inner")"
  echo "[ft-gemma] ${label}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  DRY-RUN (if ${VLLM_HEALTH_URL} is not already healthy, launch in background & stop via EXIT trap):"
    echo "    ${full} &"
    echo "    wait for ${VLLM_HEALTH_URL} (timeout=${VLLM_WAIT_SECONDS}s)"
    return 0
  fi

  if vllm_is_healthy; then
    echo "[ft-gemma] Reusing already-healthy vLLM endpoint at ${VLLM_BASE_URL} (phase tag=${tag}; ensure it serves the expected model)."
    return 0
  fi

  MANAGED_VLLM_CONTAINER="$cname"
  eval "$full" &
  MANAGED_VLLM_PID="$!"

  local elapsed=0
  local interval=3
  echo "[ft-gemma] Waiting for vLLM server health at ${VLLM_HEALTH_URL} (timeout=${VLLM_WAIT_SECONDS}s)..."
  until vllm_is_healthy; do
    if ! kill -0 "$MANAGED_VLLM_PID" 2>/dev/null; then
      echo "ERROR: Managed vLLM server exited unexpectedly before becoming healthy." >&2
      stop_managed_vllm
      exit 1
    fi
    if (( elapsed >= VLLM_WAIT_SECONDS )); then
      echo "ERROR: Timed out after ${VLLM_WAIT_SECONDS}s waiting for ${VLLM_HEALTH_URL}." >&2
      stop_managed_vllm
      exit 1
    fi
    sleep "$interval"
    elapsed=$((elapsed + interval))
  done
  echo "[ft-gemma] vLLM server is healthy at ${VLLM_BASE_URL} (${elapsed}s)."
}

build_rollout_vllm_inner() {
  printf "CUDA_VISIBLE_DEVICES=0 vllm serve %s --host %s --port %s --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton --weight-transfer-config '{\"backend\": \"nccl\"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs" \
    "$(q "$SFT_MERGED_DIR")" "$(q "$VLLM_HOST")" "$(q "$VLLM_PORT")"
}

build_eval_vllm_inner() {
  printf "CUDA_VISIBLE_DEVICES=0 vllm serve %s --host 0.0.0.0 --port %s --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype bfloat16 --moe-backend triton" \
    "$(q "$EVAL_MODEL")" "$(q "$VLLM_PORT")"
}

phase_fetch() {
  local inner="${PYTHON_BIN} projects/ft_gemma/fetch_dataset.py"
  if [[ "$DATA_DIR" != "data/ft_gemma" ]]; then
    inner+=" --output-dir $(q "$DATA_DIR")"
  fi
  run_cmd "Phase fetch: download & SHA-256 verify sft_v2_train.jsonl (225), data/grpo_train.jsonl (344), and eval splits" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_sft() {
  local inner="${PYTHON_BIN} scripts/training/sft.py $(q "$SFT_CONFIG")"
  if [[ "$OUT_ROOT" != "checkpoints" ]]; then
    inner+=" --output_dir $(q "$SFT_LORA_DIR")"
  fi
  run_cmd "Phase sft: Stage 2A SFT v2 cold-start LoRA (r=64, alpha=128, 2 epochs, lr=5e-5)" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_merge_sft() {
  local inner
  inner="SFT_CKPT=\"\$(ls -1d $(q "$SFT_LORA_DIR")/checkpoint-* 2>/dev/null | sort -V | tail -n 1)\" && test -n \"\$SFT_CKPT\" || { echo 'ERROR: No checkpoint-* directory found under ${SFT_LORA_DIR}' >&2; exit 1; }; ${PYTHON_BIN} scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$SFT_CKPT\" --output_dir $(q "$SFT_MERGED_DIR") --dtype bfloat16"
  run_cmd "Phase merge_sft: merge latest Stage 2A SFT LoRA adapter into ${SFT_MERGED_DIR}" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_wc_setup() {
  require_whitecircle_env "wc_setup"
  local inner
  inner="${PYTHON_BIN} projects/ft_gemma/whitecircle_setup.py --preset v5-17 --create --environment-id \"\$WHITECIRCLE_ENV_ID\" --apply-config"
  if [[ "$GRPO_CONFIG" != "projects/ft_gemma/configs/online_grpo_gemma4_whitecircle.yaml" ]]; then
    inner+=" --target-config $(q "$GRPO_CONFIG")"
  fi
  run_cmd "Phase wc_setup: provision 17 zero-FP White Circle policies (preset v5-17) and update GRPO config" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_vllm_server() {
  local inner
  inner="$(build_rollout_vllm_inner)"
  run_cmd "Phase vllm_server: launch GPU 0 vLLM NCCL rollout server for ${SFT_MERGED_DIR}" \
    "$VLLM_IMAGE_EXEC" "$inner"
}

phase_grpo() {
  require_whitecircle_env "grpo"
  # Completed step-0 v5 restart used HALO_SANDBOX_BACKEND=local after Modal quota exhaustion at steps 36-53;
  # canonical reruns enforce HALO_SANDBOX_BACKEND=subprocess + FT_GEMMA_ISOLATION=bwrap (not yet GPU-smoked).
  local inner
  inner="CUDA_VISIBLE_DEVICES=1 HALO_SANDBOX_BACKEND=subprocess FT_GEMMA_ISOLATION=bwrap FT_GEMMA_GRADING_MODE=strict_verified FT_GEMMA_GRADER_WORKERS=4 WHITECIRCLE_ENV_ID=\"\$WHITECIRCLE_ENV_ID\" torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py $(q "$GRPO_CONFIG")"
  if [[ "$OUT_ROOT" != "checkpoints" ]]; then
    inner+=" --model_name_or_path $(q "$SFT_MERGED_DIR") --output_dir $(q "$GRPO_OUT_DIR")"
  fi
  if [[ "$VLLM_BASE_URL" != "http://127.0.0.1:8000" ]]; then
    inner+=" --vllm_server_base_url $(q "$VLLM_BASE_URL")"
  fi
  run_cmd "Phase grpo: Stage 2B 200-step Online GRPO with strict verifier + 17 White Circle policies (bwrap isolation)" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_merge_final() {
  local inner
  inner="${PYTHON_BIN} scripts/after_training/merge_peft_adapters.py --adapter_dir $(q "${GRPO_OUT_DIR}/checkpoint-200") --output_dir $(q "$FINAL_MERGED_DIR") --dtype bfloat16"
  run_cmd "Phase merge_final: merge Stage 2B checkpoint-200 LoRA adapter into ${FINAL_MERGED_DIR}" \
    "$TRAIN_IMAGE_EXEC" "$inner"
}

phase_eval() {
  if [[ -n "$EVAL_DATA" ]]; then
    local out_file="${OUTPUT:-eval_report.json}"
    local inner
    inner="FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL=$(q "$VLLM_SERVER_URL") ${PYTHON_BIN} projects/ft_gemma/eval_model.py --model $(q "$EVAL_MODEL") --eval-data $(q "$EVAL_DATA") --seeds $(q "$SEEDS") --backend vllm --max-new-tokens $(q "$MAX_NEW_TOKENS") --output $(q "$out_file")"
    run_cmd "Phase eval: single-suite bwrap evaluation (${EVAL_MODEL}, seeds=${SEEDS}, data=${EVAL_DATA})" \
      "$VLLM_IMAGE_EXEC" "$inner"
    return 0
  fi

  local dev_out="eval_dev72.json"
  local fresh_out="eval_fresh24.json"
  if [[ -n "$OUTPUT" ]]; then
    if [[ "$OUTPUT" == *.json ]]; then
      echo "ERROR: --output ending in .json requires --eval-data <path>. Omit .json to pass an output directory for dev72 + fresh24." >&2
      exit 2
    fi
    dev_out="${OUTPUT%/}/eval_dev72.json"
    fresh_out="${OUTPUT%/}/eval_fresh24.json"
  fi

  local inner_dev inner_fresh
  inner_dev="FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL=$(q "$VLLM_SERVER_URL") ${PYTHON_BIN} projects/ft_gemma/eval_model.py --model $(q "$EVAL_MODEL") --eval-data $(q "$DEFAULT_DEV_EVAL_DATA") --seeds $(q "$SEEDS") --backend vllm --max-new-tokens $(q "$MAX_NEW_TOKENS") --output $(q "$dev_out")"
  inner_fresh="FT_GEMMA_ISOLATION=bwrap VLLM_SERVER_URL=$(q "$VLLM_SERVER_URL") ${PYTHON_BIN} projects/ft_gemma/eval_model.py --model $(q "$EVAL_MODEL") --eval-data $(q "$DEFAULT_FRESH_EVAL_DATA") --seeds $(q "$SEEDS") --backend vllm --max-new-tokens $(q "$MAX_NEW_TOKENS") --output $(q "$fresh_out")"

  run_cmd "Phase eval (1/2): dev72 bwrap evaluation (${EVAL_MODEL}, seeds=${SEEDS})" \
    "$VLLM_IMAGE_EXEC" "$inner_dev"
  run_cmd "Phase eval (2/2): fresh24 bwrap evaluation (${EVAL_MODEL}, seeds=${SEEDS})" \
    "$VLLM_IMAGE_EXEC" "$inner_fresh"
}

echo "[ft-gemma] phase=${PHASE} dry_run=${DRY_RUN} out_root=${OUT_ROOT} vllm_server_url=${VLLM_SERVER_URL} isolation=bwrap"

case "$PHASE" in
  fetch)       phase_fetch ;;
  sft)         phase_sft ;;
  merge_sft)   phase_merge_sft ;;
  wc_setup)    phase_wc_setup ;;
  vllm_server) phase_vllm_server ;;
  grpo)        phase_grpo ;;
  merge_final) phase_merge_final ;;
  eval)        phase_eval ;;
  all)
    phase_fetch
    phase_sft
    phase_merge_sft
    phase_wc_setup
    start_managed_vllm "Phase vllm_server: ensure GPU 0 vLLM NCCL rollout server is healthy for ${SFT_MERGED_DIR}" \
      "$(build_rollout_vllm_inner)" "rollout"
    phase_grpo
    stop_managed_vllm
    phase_merge_final
    start_managed_vllm "Phase eval server: ensure vLLM endpoint is healthy for ${EVAL_MODEL}" \
      "$(build_eval_vllm_inner)" "eval"
    phase_eval
    stop_managed_vllm
    ;;
esac

echo "[ft-gemma] Done (phase=${PHASE})."
