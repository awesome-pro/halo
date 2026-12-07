"""Reproducible Modal 1x B200 two-container orchestrator for ft-nemotron.

Runs the complete two-stage post-training pipeline (Calibrated Structured-CoT SFT,
Arm B2 on-policy rollout collection, Verifiable Offline GRPO, and 3-seed unseen +
340-item GenCap evaluation) across stock White Circle Halo container images
(`halo:blackwell-1.3.0` and `halo:vllm-0.32.0`) sharing one Modal Volume (`halo-ft-nemotron-vol`).
"""

from __future__ import annotations

import argparse
import os
import tarfile
import tempfile
import time
from pathlib import Path

VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
TRAIN_IMAGE_URI = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-ft-nemotron-vol"
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REV = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def upload_project_tree(vol, repo_root: Path) -> None:
    proj_dir = repo_root / "projects" / "ft_nemotron"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        with tarfile.open(tmp_path, mode="w:gz") as tar:
            for p in sorted(proj_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    tar.add(p, arcname=str(p.relative_to(repo_root)))
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(tmp_path), "/src/project.tar.gz")
    finally:
        tmp_path.unlink(missing_ok=True)


def run_modal_sandbox(
    *,
    image_uri: str,
    app_name: str,
    shell_cmd: str,
    repo_root: Path,
    gpu: str | None = "B200:1",
    cpu: int = 12,
    memory: int = 65536,
    timeout: int = 2400,
) -> int:
    import modal

    app = modal.App.lookup(app_name, create_if_missing=True)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    upload_project_tree(vol, repo_root)

    img = modal.Image.from_registry(image_uri).entrypoint([])
    secrets = []
    if os.environ.get("HF_TOKEN"):
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]}))

    wrapped = (
        "set -euo pipefail\n"
        "mkdir -p /tmp/ft-nemotron /data/hf /data/datasets /data/evals /data/rollouts /data/checkpoints /data/vllm_cache\n"
        "tar -xzf /data/src/project.tar.gz -C /tmp/ft-nemotron\n"
        "export HF_HOME=/data/hf VLLM_CACHE_ROOT=/data/vllm_cache PYTHONUNBUFFERED=1 PYTHONPATH=/tmp/ft-nemotron:${PYTHONPATH:-}\n"
        + shell_cmd
    )
    t0 = time.monotonic()
    sb = modal.Sandbox.create(
        "bash", "-c", wrapped,
        app=app, image=img, gpu=gpu, cpu=cpu, memory=memory,
        volumes={"/data": vol}, secrets=secrets, timeout=timeout,
    )
    try:
        for line in sb.stdout:
            print(line, end="", flush=True)
        sb.wait()
    finally:
        try:
            sb.terminate()
        except Exception:
            pass
    print(f"[modal_orchestrator] exit={sb.returncode} wall={time.monotonic()-t0:.1f}s", flush=True)
    return int(sb.returncode or 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Modal 1x B200 orchestrator for ft-nemotron.")
    ap.add_argument("--phase", choices=["sft_cal", "collect_r1", "grpo_r1", "eval_shipped", "all"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    print(f"[modal_orchestrator] phase={args.phase} dry_run={args.dry_run} repo={repo_root}")
    if args.dry_run:
        print(f"  Train image: {TRAIN_IMAGE_URI} | Rollout/Eval image: {VLLM_IMAGE_URI} | Volume: {VOLUME_NAME}")
        return
    if args.phase in ("sft_cal", "all"):
        rc = run_modal_sandbox(
            image_uri=TRAIN_IMAGE_URI, app_name="halo-ft-nemotron-train", repo_root=repo_root,
            shell_cmd=(
                "python3 -m projects.ft_nemotron.datasets_builder /data/datasets\n"
                "python3 -c 'import pathlib, yaml; c=yaml.safe_load(pathlib.Path(\"/tmp/ft-nemotron/projects/ft_nemotron/configs/sft_nemotron_calibrated.yaml\").read_text()); "
                "c[\"dataset\"]=[\"/data/datasets/sft_train_300_cal.jsonl\"]; c[\"output_dir\"]=\"/data/checkpoints/arm_b2_sft\"; "
                "pathlib.Path(\"/tmp/sft_cal.yaml\").write_text(yaml.safe_dump(c))'\n"
                f"cd /workspace && torchrun --nproc_per_node=1 scripts/training/sft.py /tmp/sft_cal.yaml --model_name_or_path={MODEL_ID} --model_revision={MODEL_REV}\n"
            ),
        )
        if rc != 0:
            raise SystemExit(rc)
    if args.phase in ("collect_r1", "all"):
        rc = run_modal_sandbox(
            image_uri=VLLM_IMAGE_URI, app_name="halo-ft-nemotron-vllm", repo_root=repo_root,
            shell_cmd=(
                "CKPT=$(ls -d /data/checkpoints/arm_b2_sft/checkpoint-* | sort -V | tail -n 1)\n"
                "vllm serve \"$CKPT\" --served-model-name ft-nemotron-arm_b2 --host 127.0.0.1 --port 8000 "
                "--tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 "
                "--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 > /tmp/vllm.log 2>&1 &\n"
                "PID=$!; trap 'pkill -9 -P $PID 2>/dev/null || true; kill -9 $PID 2>/dev/null || true' EXIT\n"
                "until curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; do sleep 2; done\n"
                "python3 -m projects.ft_nemotron.collect_offline_grpo --prompts /data/datasets/rl_prompts_246.jsonl "
                "--out /data/rollouts/arm_c_r1_offline_grpo.jsonl --model ft-nemotron-arm_b2 --k 6 --temperature 0.85 "
                "--max-tokens 4096 --seed-offset 2000 --max-prompts 140\n"
            ),
        )
        if rc != 0:
            raise SystemExit(rc)
    if args.phase in ("grpo_r1", "all"):
        rc = run_modal_sandbox(
            image_uri=TRAIN_IMAGE_URI, app_name="halo-ft-nemotron-train", repo_root=repo_root,
            shell_cmd=(
                "CKPT=$(ls -d /data/checkpoints/arm_b2_sft/checkpoint-* | sort -V | tail -n 1)\n"
                "python3 -c 'import pathlib, yaml; c=yaml.safe_load(pathlib.Path(\"/tmp/ft-nemotron/projects/ft_nemotron/configs/grpo_offline_nemotron.yaml\").read_text()); "
                "c[\"dataset\"]=[\"/data/rollouts/arm_c_r1_offline_grpo.jsonl\"]; c[\"output_dir\"]=\"/data/checkpoints/arm_c_r1\"; "
                "pathlib.Path(\"/tmp/grpo_r1.yaml\").write_text(yaml.safe_dump(c))'\n"
                "cd /workspace && torchrun --nproc_per_node=1 scripts/training/grpo/offline.py /tmp/grpo_r1.yaml --model_name_or_path=\"$CKPT\"\n"
            ),
        )
        if rc != 0:
            raise SystemExit(rc)
    if args.phase in ("eval_shipped", "all"):
        rc = run_modal_sandbox(
            image_uri=VLLM_IMAGE_URI, app_name="halo-ft-nemotron-vllm", repo_root=repo_root,
            shell_cmd=(
                "CKPT=$(ls -d /data/checkpoints/arm_c_r1/checkpoint-* | sort -V | tail -n 1)\n"
                "cd /tmp/ft-nemotron && bash projects/ft_nemotron/run_eval.sh --model \"$CKPT\" --arm arm_c_r1 "
                "--budgets 2048,4096,6144 --seeds 101,202,303 --out-dir /data/evals\n"
            ),
        )
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
