"""Modal GPU launcher for Halo 1.3.0 SFT and offline 3-seed evaluation (env-token auth; never touches ~/.modal.toml)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Official Halo 1.3.0 public ECR images matching human-docs/modal.md.
MODAL_GPU_SPECS: dict[str, dict[str, Any]] = {
    "B200": {
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "vram_gb": 180,
        "hourly_usd": 6.25,
    },
    "H200": {
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "vram_gb": 141,
        "hourly_usd": 4.54,
    },
    "H100": {
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "vram_gb": 80,
        "hourly_usd": 3.95,
    },
}


def build_modal_job_plan(
    *,
    job: str,
    gpu: str,
    gpu_count: int = 1,
    estimated_minutes: float = 20.0,
    model: str = "google/gemma-4-26B-A4B-it",
    adapter: str | None = None,
    volume_name: str = "ft-gemma-halo-runs",
) -> dict[str, Any]:
    """Build a declarative Modal job plan and cost estimate without contacting Modal."""
    if gpu not in MODAL_GPU_SPECS:
        raise ValueError(f"Unsupported Modal GPU {gpu!r}; allowed: {sorted(MODAL_GPU_SPECS)}")
    if gpu_count < 1 or gpu_count > 8:
        raise ValueError("gpu_count must be between 1 and 8")
    spec = MODAL_GPU_SPECS[gpu]
    gpu_str = gpu if gpu_count == 1 else f"{gpu}:{gpu_count}"
    est_usd = (estimated_minutes / 60.0) * spec["hourly_usd"] * gpu_count

    return {
        "job": job,
        "gpu": gpu_str,
        "halo_image": spec["image"],
        "modal_image_builder_version": "2025.06",
        "volume": {"name": volume_name, "version": 2, "mount": "/mnt/halo"},
        "auth_mode": "env_only (MODAL_TOKEN_ID / MODAL_TOKEN_SECRET; ~/.modal.toml untouched)",
        "model": model,
        "adapter": adapter,
        "estimated_minutes": estimated_minutes,
        "estimated_cost_usd": round(est_usd, 3),
    }


def _require_modal_env_tokens() -> None:
    if not os.environ.get("MODAL_TOKEN_ID") or not os.environ.get("MODAL_TOKEN_SECRET"):
        raise SystemExit(
            "Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in your environment (never modify ~/.modal.toml) "
            "before launching live Modal jobs."
        )


def _launch_live_modal_job(plan: dict[str, Any], *, repo_root: Path, sft_config: str, eval_seeds: str) -> int:
    """Provision and execute the requested Halo 1.3.0 job on Modal using env credentials."""
    _require_modal_env_tokens()
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    import subprocess  # noqa: PLC0415

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(plan["halo_image"])
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HALO_IN_CONTAINER": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
            }
        )
        .add_local_dir(str(repo_root / "projects" / "ft_gemma"), remote_path="/workspace/projects/ft_gemma")
    )
    volume = modal.Volume.from_name(plan["volume"]["name"], create_if_missing=True, version=2)
    app = modal.App("halo-ft-gemma-runner")

    @app.function(
        image=image,
        gpu=plan["gpu"],
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=4 * 3600,
    )
    def run_remote() -> int:
        for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "eval_reports"):
            (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
        os.chdir("/workspace")
        if plan["job"] == "sft":
            cmd = [
                sys.executable,
                "scripts/training/sft.py",
                sft_config,
                "--output_dir=/mnt/halo/checkpoints/ft-gemma4-sft-lora",
                "--report_to=none",
            ]
        else:
            cmd = [
                sys.executable,
                "projects/ft_gemma/eval_model.py",
                f"--model={plan['model']}",
                "--eval-data=projects/ft_gemma/eval_data/eval_tasks.jsonl",
                f"--seeds={eval_seeds}",
                "--output=/mnt/halo/eval_reports/eval_report.json",
            ]
            if plan["adapter"]:
                cmd.append(f"--adapter={plan['adapter']}")
        completed = subprocess.run(cmd, check=False)
        volume.commit()
        return completed.returncode

    with app.run():
        return int(run_remote.remote())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modal GPU job launcher for Halo 1.3.0 FT-Gemma SFT & eval.")
    parser.add_argument("--job", choices=("sft", "eval"), required=True)
    parser.add_argument("--gpu", choices=tuple(MODAL_GPU_SPECS), default="B200")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--sft-config", default="projects/ft_gemma/configs/sft_gemma4_lora.yaml")
    parser.add_argument("--eval-seeds", default="42,43,44")
    parser.add_argument("--estimated-minutes", type=float, default=20.0)
    parser.add_argument("--volume", default="ft-gemma-halo-runs")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print Modal job plan & USD estimate without launching."
    )
    args = parser.parse_args(argv)

    plan = build_modal_job_plan(
        job=args.job,
        gpu=args.gpu,
        gpu_count=args.gpu_count,
        estimated_minutes=args.estimated_minutes,
        model=args.model,
        adapter=args.adapter,
        volume_name=args.volume,
    )
    if args.dry_run:
        sys.stdout.write(json.dumps({"mode": "dry_run", **plan}, indent=2) + "\n")
        return 0

    repo_root = Path(__file__).resolve().parents[2]
    return _launch_live_modal_job(plan, repo_root=repo_root, sft_config=args.sft_config, eval_seeds=args.eval_seeds)


if __name__ == "__main__":
    raise SystemExit(main())
