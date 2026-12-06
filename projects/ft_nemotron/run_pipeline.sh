#!/usr/bin/env bash
set -euo pipefail

# Host-orchestrated two-container reproducible pipeline for ft-nemotron on 1x B200.
# Runs stock White Circle Halo containers sharing $PWD:/workspace:
#   - TRAIN_IMAGE_EXEC: public.ecr.aws/whitecircle/halo:blackwell-1.3.0 (SFT + Offline GRPO)
#   - VLLM_IMAGE_EXEC:  public.ecr.aws/whitecircle/halo:vllm-0.32.0      (Rollout collection + 3-seed eval + GenCap)
# Pass --dry-run to inspect every step without executing GPU jobs.

DRY_RUN=0
for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then DRY_RUN=1; fi
done

TRAIN_IMAGE_EXEC="${TRAIN_IMAGE_EXEC:-docker run --rm --gpus all --ipc=host -v $PWD:/workspace -w /workspace public.ecr.aws/whitecircle/halo:blackwell-1.3.0}"
VLLM_IMAGE_EXEC="${VLLM_IMAGE_EXEC:-docker run --rm --gpus all -v $PWD:/workspace -w /workspace public.ecr.aws/whitecircle/halo:vllm-0.32.0}"
OUT_ROOT="${OUT_ROOT:-checkpoints/ft-nemotron}"
DATA_ROOT="${DATA_ROOT:-data/ft-nemotron}"

run_step() {
  echo "[ft-nemotron] $1"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "  DRY-RUN: $2"
  else
    eval "$2"
  fi
}

run_step "1/5 Generate zero-contamination SFT/RL/Eval splits" \
  "$VLLM_IMAGE_EXEC python3 -m projects.ft_nemotron.datasets_builder $DATA_ROOT"

run_step "2/5 Stage-1 Calibrated Structured-CoT SFT (Arm B2: 1.5 epochs, Attention+Mamba-2+grouped MoE LoRA, merge_expert_lora_on_save=true)" \
  "$TRAIN_IMAGE_EXEC bash -c 'python3 -c \"import pathlib, yaml; c = yaml.safe_load(pathlib.Path(\\\"projects/ft_nemotron/configs/sft_nemotron_calibrated.yaml\\\").read_text()); c[\\\"dataset\\\"] = [\\\"$DATA_ROOT/sft_train_300_cal.jsonl\\\"]; pathlib.Path(\\\"$OUT_ROOT\\\").mkdir(parents=True, exist_ok=True); pathlib.Path(\\\"$OUT_ROOT/sft_calibrated.resolved.yaml\\\").write_text(yaml.safe_dump(c))\" && torchrun --nproc_per_node=1 scripts/training/sft.py $OUT_ROOT/sft_calibrated.resolved.yaml --model_name_or_path=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --output_dir=$OUT_ROOT/arm_b2_sft'"

run_step "3/5 Collect Stage-2 on-policy Offline GRPO rollouts from Arm B2 (140 prompts x k=6 = 840 @ 4096 tok)" \
  "$VLLM_IMAGE_EXEC bash -c 'CKPT=\$(ls -d $OUT_ROOT/arm_b2_sft/checkpoint-* | sort -V | tail -n 1); vllm serve \"\$CKPT\" --served-model-name ft-nemotron-arm_b2 --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 & PID=\$!; trap \"kill \$PID\" EXIT; until curl -sf http://127.0.0.1:8000/health; do sleep 2; done; python3 -m projects.ft_nemotron.collect_offline_grpo --prompts $DATA_ROOT/rl_prompts_246.jsonl --out $DATA_ROOT/arm_c_r1_offline_grpo.jsonl --model ft-nemotron-arm_b2 --k 6 --max-tokens 4096 --max-prompts 140'"

run_step "4/5 Stage-2 Verifiable Offline GRPO (Arm C-R1: DAPO, kl_beta=0.05 ADAPTERS_OFF, 2 epochs, merge_expert_lora_on_save=true)" \
  "$TRAIN_IMAGE_EXEC bash -c 'CKPT=\$(ls -d $OUT_ROOT/arm_b2_sft/checkpoint-* | sort -V | tail -n 1); python3 -c \"import pathlib, yaml; c = yaml.safe_load(pathlib.Path(\\\"projects/ft_nemotron/configs/grpo_offline_nemotron.yaml\\\").read_text()); c[\\\"dataset\\\"] = [\\\"$DATA_ROOT/arm_c_r1_offline_grpo.jsonl\\\"]; pathlib.Path(\\\"$OUT_ROOT/grpo_offline.resolved.yaml\\\").write_text(yaml.safe_dump(c))\" && torchrun --nproc_per_node=1 scripts/training/grpo/offline.py $OUT_ROOT/grpo_offline.resolved.yaml --model_name_or_path=\"\$CKPT\" --output_dir=$OUT_ROOT/arm_c_r1 --learning_rate=4.0e-05 --num_train_epochs=2.0'"

run_step "5/5 Evaluate shipped Arm C-R1 (3-seed 72-task unseen suite @ 2K/4K/6K + 340-item 4-pillar GenCap)" \
  "$VLLM_IMAGE_EXEC bash -c 'CKPT=\$(ls -d $OUT_ROOT/arm_c_r1/checkpoint-* | sort -V | tail -n 1); vllm serve \"\$CKPT\" --served-model-name ft-nemotron-arm_c_r1 --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 & PID=\$!; trap \"kill \$PID\" EXIT; until curl -sf http://127.0.0.1:8000/health; do sleep 2; done; python3 -m projects.ft_nemotron.eval_suite --arm arm_c_r1 --out-dir $OUT_ROOT/evals --model ft-nemotron-arm_c_r1 --budgets 2048,4096,6144 --seeds 101,202,303; python3 -m projects.ft_nemotron.gencap_eval --arm arm_c_r1 --out-dir $OUT_ROOT/gencap --model ft-nemotron-arm_c_r1 --max-tokens 2048 --items-jsonl $DATA_ROOT/gencap_340.jsonl'"
