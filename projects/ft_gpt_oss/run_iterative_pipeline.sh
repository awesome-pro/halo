#!/usr/bin/env bash
# Reproducible 3-round Iterative Offline GRPO (Harmony Adaptive Concise Reasoning) pipeline for gpt-oss-20b.
#
# Container boundary (1x B200, 192 GiB):
#   - Rollout & eval phases (`rollout_and_eval.py`, `run_unified_eval.py`) require:
#       public.ecr.aws/whitecircle/halo:vllm-0.32.0
#   - Offline GRPO training (`torchrun scripts/training/grpo/offline.py`) requires:
#       public.ecr.aws/whitecircle/halo:blackwell-1.3.0
#   - Both containers share a single persistent volume mounted at identical paths for OUT_ROOT & ROLL_ROOT.
#
# Supports:
#   1. Explicit per-container invocation via `--round {1|2|3|all} --phase {data|rollout|train|all}`
#   2. Single-command host orchestration across both containers via `VLLM_IMAGE_EXEC` and `TRAIN_IMAGE_EXEC`
#   3. Unified environment execution (default `--round all --phase all` with empty exec prefixes)
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-checkpoints/ft-gpt-oss}"
ROLL_ROOT="${ROLL_ROOT:-rollouts/ft-gpt-oss}"
BASE_MODEL="${BASE_MODEL:-unsloth/gpt-oss-20b-BF16}"
CFG="${CFG:-projects/ft_gpt_oss/configs/offline_grpo_gptoss.yaml}"
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}"
TRAIN_IMAGE="${TRAIN_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}"
VLLM_IMAGE_EXEC="${VLLM_IMAGE_EXEC:-}"
TRAIN_IMAGE_EXEC="${TRAIN_IMAGE_EXEC:-}"
FT_GPT_OSS_ISOLATION="${FT_GPT_OSS_ISOLATION:-bwrap}"
export FT_GPT_OSS_ISOLATION

ROUND="all"
PHASE="all"
DRY_RUN="0"

usage() {
  cat <<EOF
Usage: bash projects/ft_gpt_oss/run_iterative_pipeline.sh [OPTIONS]

Options:
  --round {1|2|3|all}           Pipeline round to run (default: all)
  --phase {data|rollout|train|all}
                                Phase to run (default: all)
                                  data    : regenerate & self-verify 640-task splits (CPU / VLLM_IMAGE_EXEC if set)
                                  rollout : collect 320x8 on-policy Harmony rollouts (halo:vllm-0.32.0, bwrap isolation)
                                  train   : run Offline GRPO LoRA->merged-BF16 update (halo:blackwell-1.3.0)
                                  all     : run rollout -> train for selected round(s) (+ data if --round all)
  --dry-run                     Print resolved commands and container handoff plan without executing
  -h, --help                    Show this help message and exit

Environment Variables:
  OUT_ROOT              Shared checkpoint + round-config root (default: ${OUT_ROOT})
  ROLL_ROOT             Shared rollout JSONL root             (default: ${ROLL_ROOT})
  BASE_MODEL            Starting BF16 checkpoint              (default: ${BASE_MODEL})
  CFG                   Base Offline GRPO YAML config         (default: ${CFG})
  FT_GPT_OSS_ISOLATION  Verifier isolation backend for data/rollout (default: ${FT_GPT_OSS_ISOLATION})
  VLLM_IMAGE_EXEC       Optional command prefix wrapping rollout/data commands (e.g. docker run ... ${VLLM_IMAGE})
  TRAIN_IMAGE_EXEC      Optional command prefix wrapping train commands        (e.g. docker run ... ${TRAIN_IMAGE})
  CKPT_B1, CKPT_B2      Optional explicit overrides for Round 1 / Round 2 merged checkpoints

------------------------------------------------------------------------------
Container Handoff Examples (shared persistent volume for OUT_ROOT & ROLL_ROOT)
------------------------------------------------------------------------------

1) Host-orchestrated 2-image Docker handoff (single command runs all 3 rounds; matches submission.yaml):
   OUT_ROOT=checkpoints/ft-gpt-oss ROLL_ROOT=rollouts/ft-gpt-oss FT_GPT_OSS_ISOLATION=bwrap \\
   VLLM_IMAGE_EXEC="docker run --rm --gpus all -v \$PWD:/workspace -w /workspace -e FT_GPT_OSS_ISOLATION=bwrap ${VLLM_IMAGE}" \\
   TRAIN_IMAGE_EXEC="docker run --rm --gpus all --ipc=host -v \$PWD:/workspace -w /workspace ${TRAIN_IMAGE}" \\
     bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round all --phase all

2) Explicit per-phase Docker container handoff (shared mounted volume \$VOL):
   VOL=/mnt/shared/ft-gpt-oss
   FT_GPT_OSS_ISOLATION=bwrap bash projects/ft_gpt_oss/run_iterative_pipeline.sh --phase data
   for r in 1 2 3; do
     docker run --rm --gpus all -v "\$PWD:/workspace" -v "\$VOL:\$VOL" -w /workspace \\
       -e OUT_ROOT="\$VOL/checkpoints" -e ROLL_ROOT="\$VOL/rollouts" -e FT_GPT_OSS_ISOLATION=bwrap \\
       ${VLLM_IMAGE} \\
       bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round "\$r" --phase rollout

     docker run --rm --gpus all --ipc=host -v "\$PWD:/workspace" -v "\$VOL:\$VOL" -w /workspace \\
       -e OUT_ROOT="\$VOL/checkpoints" -e ROLL_ROOT="\$VOL/rollouts" \\
       ${TRAIN_IMAGE} \\
       bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round "\$r" --phase train
   done

3) Two-image Modal handoff (one shared modal.Volume mounted at /vol in both images):
   # Rollout Modal function  -> image=${VLLM_IMAGE}, gpu="B200", volumes={"/vol": vol}
   OUT_ROOT=/vol/checkpoints ROLL_ROOT=/vol/rollouts FT_GPT_OSS_ISOLATION=bwrap \\
     bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round 1 --phase rollout
   # Training Modal function -> image=${TRAIN_IMAGE}, gpu="B200", volumes={"/vol": vol}
   OUT_ROOT=/vol/checkpoints ROLL_ROOT=/vol/rollouts \\
     bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round 1 --phase train
   # Repeat with --round 2 and --round 3, then evaluate in ${VLLM_IMAGE} via run_unified_eval.py.

4) Unified environment (if both vLLM and Halo training are installed in the same container):
   bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round all --phase all
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --round)
      [[ $# -ge 2 ]] || { echo "ERROR: --round requires an argument." >&2; exit 2; }
      ROUND="$2"
      shift 2
      ;;
    --round=*)
      ROUND="${1#*=}"
      shift
      ;;
    --phase)
      [[ $# -ge 2 ]] || { echo "ERROR: --phase requires an argument." >&2; exit 2; }
      PHASE="$2"
      shift 2
      ;;
    --phase=*)
      PHASE="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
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

case "$ROUND" in
  1|2|3|all) ;;
  *) echo "ERROR: Invalid --round '$ROUND' (expected 1, 2, 3, or all)." >&2; exit 2 ;;
esac

case "$PHASE" in
  data|rollout|train|all) ;;
  *) echo "ERROR: Invalid --phase '$PHASE' (expected data, rollout, train, or all)." >&2; exit 2 ;;
esac

run_with_prefix() {
  local prefix="$1"
  shift
  local -a cmd=()
  if [[ -n "$prefix" ]]; then
    read -r -a cmd <<< "$prefix"
  fi
  cmd+=("$@")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY-RUN]'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    return 0
  fi
  printf '[RUN]'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
}

resolve_latest_ckpt() {
  local run_dir="$1"
  local ckpt=""
  if compgen -G "${run_dir}/checkpoint-*" > /dev/null; then
    ckpt=$(ls -d "${run_dir}"/checkpoint-* | sort -V | tail -n 1)
  fi
  if [[ -z "$ckpt" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "${run_dir}/checkpoint-<latest>"
      return 0
    fi
    echo "ERROR: No checkpoint-* directory found under ${run_dir}. Complete the prior train phase first." >&2
    exit 1
  fi
  echo "$ckpt"
}

write_round_cfg() {
  local cfg_out="$1"
  local model_path="$2"
  local lr="$3"
  local kl="$4"
  local rollout_jsonl="$5"
  local out_dir="$6"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] write ${cfg_out} (model=${model_path}, lr=${lr}, kl_beta=${kl}, dataset=${rollout_jsonl}, output_dir=${out_dir})"
    return 0
  fi

  mkdir -p "$(dirname "$cfg_out")"
  sed \
    -e "s|^model_name_or_path:.*|model_name_or_path: ${model_path}|" \
    -e "s|^learning_rate:.*|learning_rate: ${lr}|" \
    -e "s|^kl_beta:.*|kl_beta: ${kl}|" \
    "$CFG" > "$cfg_out"
  printf "dataset:\n  - %s\noutput_dir: %s\n" "$rollout_jsonl" "$out_dir" >> "$cfg_out"
}

run_data_phase() {
  echo "=== [PHASE: data | isolation: ${FT_GPT_OSS_ISOLATION}] Regenerate & self-verify 640 zero-contamination tasks ==="
  run_with_prefix "$VLLM_IMAGE_EXEC" \
    env "FT_GPT_OSS_ISOLATION=${FT_GPT_OSS_ISOLATION}" \
    python3 projects/ft_gpt_oss/build_dataset.py
}

run_round_rollout() {
  local r="$1"
  local model_path=""
  local seed=""
  local arm=""
  local roll_dir=""

  case "$r" in
    1)
      model_path="$BASE_MODEL"
      seed="101"
      arm="both"
      roll_dir="${ROLL_ROOT}/round1_base"
      ;;
    2)
      model_path="${CKPT_B1:-$(resolve_latest_ckpt "${OUT_ROOT}/arm_b_r1")}"
      seed="202"
      arm="arm_b"
      roll_dir="${ROLL_ROOT}/round2_arm_b"
      ;;
    3)
      model_path="${CKPT_B2:-$(resolve_latest_ckpt "${OUT_ROOT}/arm_b_r2")}"
      seed="303"
      arm="arm_b"
      roll_dir="${ROLL_ROOT}/round3_arm_b"
      ;;
  esac

  echo "=== [ROUND ${r} | PHASE: rollout | container: ${VLLM_IMAGE} | isolation: ${FT_GPT_OSS_ISOLATION}] model=${model_path} -> ${roll_dir} ==="
  run_with_prefix "$VLLM_IMAGE_EXEC" \
    env "FT_GPT_OSS_ISOLATION=${FT_GPT_OSS_ISOLATION}" \
    python3 projects/ft_gpt_oss/rollout_and_eval.py \
    --mode rollout \
    --model "$model_path" \
    --dataset projects/ft_gpt_oss/data/train.jsonl \
    --effort medium \
    --max-tokens 2048 \
    --n-samples 8 \
    --seeds "$seed" \
    --arm "$arm" \
    --out-dir "$roll_dir"
}

run_round_train() {
  local r="$1"
  local model_path=""
  local lr=""
  local kl=""
  local rollout_jsonl=""
  local out_dir=""
  local cfg_out="${OUT_ROOT}/configs/arm_b_r${r}.yaml"

  case "$r" in
    1)
      model_path="$BASE_MODEL"
      lr="6.0e-6"
      kl="0.05"
      rollout_jsonl="${ROLL_ROOT}/round1_base/offline_grpo_arm_b.jsonl"
      out_dir="${OUT_ROOT}/arm_b_r1"
      ;;
    2)
      model_path="${CKPT_B1:-$(resolve_latest_ckpt "${OUT_ROOT}/arm_b_r1")}"
      lr="1.0e-5"
      kl="0.03"
      rollout_jsonl="${ROLL_ROOT}/round2_arm_b/offline_grpo_arm_b.jsonl"
      out_dir="${OUT_ROOT}/arm_b_r2"
      ;;
    3)
      model_path="${CKPT_B2:-$(resolve_latest_ckpt "${OUT_ROOT}/arm_b_r2")}"
      lr="1.0e-5"
      kl="0.03"
      rollout_jsonl="${ROLL_ROOT}/round3_arm_b/offline_grpo_arm_b.jsonl"
      out_dir="${OUT_ROOT}/arm_b_r3"
      ;;
  esac

  if [[ "$DRY_RUN" != "1" && ! -f "$rollout_jsonl" ]]; then
    echo "ERROR: Missing rollout file ${rollout_jsonl}. Run --round ${r} --phase rollout in ${VLLM_IMAGE} first." >&2
    exit 1
  fi

  echo "=== [ROUND ${r} | PHASE: train | container: ${TRAIN_IMAGE}] model=${model_path} -> ${out_dir} ==="
  write_round_cfg "$cfg_out" "$model_path" "$lr" "$kl" "$rollout_jsonl" "$out_dir"
  run_with_prefix "$TRAIN_IMAGE_EXEC" \
    torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$cfg_out"
}

if [[ "$PHASE" == "data" ]]; then
  run_data_phase
  exit 0
fi

if [[ "$PHASE" == "all" && -z "$VLLM_IMAGE_EXEC" && -z "$TRAIN_IMAGE_EXEC" ]]; then
  echo "NOTE: Running --phase all directly in the current environment (VLLM_IMAGE_EXEC & TRAIN_IMAGE_EXEC unset)."
  echo "      In split-image deployments, either set VLLM_IMAGE_EXEC (${VLLM_IMAGE}) and TRAIN_IMAGE_EXEC (${TRAIN_IMAGE}),"
  echo "      or invoke --round {1|2|3} --phase rollout / --phase train inside each container. See --help."
fi

if [[ "$ROUND" == "all" && "$PHASE" == "all" ]]; then
  run_data_phase
fi

if [[ "$ROUND" == "all" ]]; then
  ROUNDS=(1 2 3)
else
  ROUNDS=("$ROUND")
fi

for r in "${ROUNDS[@]}"; do
  if [[ "$PHASE" == "rollout" || "$PHASE" == "all" ]]; then
    run_round_rollout "$r"
  fi
  if [[ "$PHASE" == "train" || "$PHASE" == "all" ]]; then
    run_round_train "$r"
  fi
done
