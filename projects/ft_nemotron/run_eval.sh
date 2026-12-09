#!/usr/bin/env bash
set -euo pipefail

# Self-contained judge evaluation entry point for ft-nemotron inside public.ecr.aws/whitecircle/halo:vllm-0.32.0.
#
# Modes:
#   1. If VLLM_SERVER_URL is set (judge-managed vLLM server), evaluates directly against $VLLM_SERVER_URL.
#   2. Otherwise starts local `vllm serve "$MODEL"` with the exact measured Nemotron-3.5 flags, waits for
#      /health, runs both the frozen 72-task multi-seed/multi-budget suite (committed at
#      projects/ft_nemotron/data/eval_72_tasks.jsonl; override via --eval-jsonl for fresh tasks) and the
#      frozen 340-item 4-pillar capability suite (committed at projects/ft_nemotron/data/gencap_340.jsonl),
#      failing closed on bubblewrap isolation (--isolation bwrap) by default, and shuts down vLLM.
#
# Usage:
#   bash projects/ft_nemotron/run_eval.sh \
#     --model abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr \
#     --arm arm_c_r1 --seeds 101,202,303 --budgets 2048,4096,6144 \
#     --isolation bwrap --eval-jsonl projects/ft_nemotron/data/eval_72_tasks.jsonl --out-dir eval_out [--dry-run]

MODEL="abhinandanbuilds/nemotron-3.5-lightning-budget-rlvr"
MODEL_REV=""
ARM="arm_c_r1"
SEEDS="101,202,303"
BUDGETS="2048,4096,6144"
OUT_DIR="eval_out"
ISOLATION="${FT_NEMOTRON_ISOLATION:-bwrap}"
EVAL_JSONL="projects/ft_nemotron/data/eval_72_tasks.jsonl"
GENCAP_JSONL="projects/ft_nemotron/data/gencap_340.jsonl"
SKIP_GENCAP=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) MODEL_REV="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --budgets) BUDGETS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --isolation) ISOLATION="$2"; shift 2 ;;
    --eval-jsonl) EVAL_JSONL="$2"; shift 2 ;;
    --items-jsonl) GENCAP_JSONL="$2"; shift 2 ;;
    --skip-gencap) SKIP_GENCAP=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SERVED_NAME="${VLLM_SERVED_MODEL_NAME:-$MODEL}"
REV_FLAG=""
if [ -n "$MODEL_REV" ]; then
  REV_FLAG="--revision $MODEL_REV"
fi

VLLM_LAUNCH_CMD="vllm serve \"$MODEL\" $REV_FLAG --served-model-name \"$SERVED_NAME\" --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3"
BASE_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000/v1}"
EVAL_CMD="python3 -m projects.ft_nemotron.eval_suite --arm \"$ARM\" --out-dir \"$OUT_DIR\" --base-url \"$BASE_URL\" --model \"$SERVED_NAME\" --budgets \"$BUDGETS\" --seeds \"$SEEDS\" --eval-jsonl \"$EVAL_JSONL\" --isolation \"$ISOLATION\""
GENCAP_CMD="python3 -m projects.ft_nemotron.gencap_eval --arm \"$ARM\" --out-dir \"$OUT_DIR\" --base-url \"$BASE_URL\" --model \"$SERVED_NAME\" --max-tokens 2048 --items-jsonl \"$GENCAP_JSONL\" --isolation \"$ISOLATION\""

if [ "$DRY_RUN" -eq 1 ]; then
  if [ -z "${VLLM_SERVER_URL:-}" ]; then
    echo "DRY-RUN vLLM launch: $VLLM_LAUNCH_CMD"
  else
    echo "DRY-RUN using external VLLM_SERVER_URL=$VLLM_SERVER_URL"
  fi
  echo "DRY-RUN eval_suite:  $EVAL_CMD"
  if [ "$SKIP_GENCAP" -eq 0 ]; then
    echo "DRY-RUN gencap_eval: $GENCAP_CMD"
  fi
  exit 0
fi

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ]; then
    pkill -9 -P "$VLLM_PID" 2>/dev/null || true
    kill -9 "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [ -z "${VLLM_SERVER_URL:-}" ]; then
  mkdir -p "$OUT_DIR"
  echo "[run_eval] Starting vLLM: $VLLM_LAUNCH_CMD"
  eval "$VLLM_LAUNCH_CMD" > "$OUT_DIR/vllm_${ARM}.log" 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 240); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[run_eval] ERROR: vLLM exited prematurely; last 60 log lines:" >&2
      tail -n 60 "$OUT_DIR/vllm_${ARM}.log" >&2 || true
      exit 1
    fi
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[run_eval] vLLM ready in $((i * 2))s"
      break
    fi
    sleep 2
  done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[run_eval] ERROR: vLLM health check timed out after 480s" >&2
    exit 1
  fi
fi

eval "$EVAL_CMD"
if [ "$SKIP_GENCAP" -eq 0 ]; then
  eval "$GENCAP_CMD"
fi
