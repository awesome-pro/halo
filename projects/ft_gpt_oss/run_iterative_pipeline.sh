#!/usr/bin/env bash
# Reproducible 3-round Iterative Offline GRPO (Harmony Adaptive Concise Reasoning) pipeline for gpt-oss-20b.
# Runs on 1x B200 (192 GiB) using Halo 1.3.0 (blackwell-1.3.0 for training, vllm-0.32.0 for rollouts & eval).
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-checkpoints/ft-gpt-oss}"
ROLL_ROOT="${ROLL_ROOT:-rollouts/ft-gpt-oss}"
BASE_MODEL="${BASE_MODEL:-unsloth/gpt-oss-20b-BF16}"
CFG="projects/ft_gpt_oss/configs/offline_grpo_gptoss.yaml"

# 1. Regenerate & self-verify all 640 zero-contamination tasks (640/640 ref pass, 0% overlap)
python3 projects/ft_gpt_oss/build_dataset.py

# 2. Round 1: collect 320x8 on-policy rollouts from Base (vllm-0.32.0) -> train Arm B R1 (lr=6e-6, kl=0.05)
python3 projects/ft_gpt_oss/rollout_and_eval.py \
  --mode rollout --model "$BASE_MODEL" --dataset projects/ft_gpt_oss/data/train.jsonl \
  --effort medium --max-tokens 2048 --n-samples 8 --seeds 101 --arm both \
  --out-dir "$ROLL_ROOT/round1_base"

cp "$CFG" /tmp/arm_b_r1.yaml
printf "dataset:\n  - %s\noutput_dir: %s\n" "$ROLL_ROOT/round1_base/offline_grpo_arm_b.jsonl" "$OUT_ROOT/arm_b_r1" >> /tmp/arm_b_r1.yaml
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /tmp/arm_b_r1.yaml
CKPT_B1=$(ls -d "$OUT_ROOT/arm_b_r1"/checkpoint-* | sort -V | tail -n 1)

# 3. Round 2: fresh 320x8 on-policy rollouts from Arm B R1 -> train Arm B R2 (lr=1e-5, kl=0.03)
python3 projects/ft_gpt_oss/rollout_and_eval.py \
  --mode rollout --model "$CKPT_B1" --dataset projects/ft_gpt_oss/data/train.jsonl \
  --effort medium --max-tokens 2048 --n-samples 8 --seeds 202 --arm arm_b \
  --out-dir "$ROLL_ROOT/round2_arm_b"

cp "$CFG" /tmp/arm_b_r2.yaml
sed -i "s|^model_name_or_path:.*|model_name_or_path: ${CKPT_B1}|" /tmp/arm_b_r2.yaml
sed -i 's|^learning_rate:.*|learning_rate: 1.0e-5|' /tmp/arm_b_r2.yaml
sed -i 's|^kl_beta:.*|kl_beta: 0.03|' /tmp/arm_b_r2.yaml
printf "dataset:\n  - %s\noutput_dir: %s\n" "$ROLL_ROOT/round2_arm_b/offline_grpo_arm_b.jsonl" "$OUT_ROOT/arm_b_r2" >> /tmp/arm_b_r2.yaml
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /tmp/arm_b_r2.yaml
CKPT_B2=$(ls -d "$OUT_ROOT/arm_b_r2"/checkpoint-* | sort -V | tail -n 1)

# 4. Round 3: fresh 320x8 on-policy rollouts from Arm B R2 -> train Arm B R3 (lr=1e-5, kl=0.03)
python3 projects/ft_gpt_oss/rollout_and_eval.py \
  --mode rollout --model "$CKPT_B2" --dataset projects/ft_gpt_oss/data/train.jsonl \
  --effort medium --max-tokens 2048 --n-samples 8 --seeds 303 --arm arm_b \
  --out-dir "$ROLL_ROOT/round3_arm_b"

cp "$CFG" /tmp/arm_b_r3.yaml
sed -i "s|^model_name_or_path:.*|model_name_or_path: ${CKPT_B2}|" /tmp/arm_b_r3.yaml
sed -i 's|^learning_rate:.*|learning_rate: 1.0e-5|' /tmp/arm_b_r3.yaml
sed -i 's|^kl_beta:.*|kl_beta: 0.03|' /tmp/arm_b_r3.yaml
printf "dataset:\n  - %s\noutput_dir: %s\n" "$ROLL_ROOT/round3_arm_b/offline_grpo_arm_b.jsonl" "$OUT_ROOT/arm_b_r3" >> /tmp/arm_b_r3.yaml
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /tmp/arm_b_r3.yaml
