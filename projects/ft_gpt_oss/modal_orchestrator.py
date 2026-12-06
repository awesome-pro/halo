"""Two-image Modal 1x B200 orchestrator for ft-gpt-oss (Harmony Concise Offline GRPO).

Orchestrates the official stock Halo container images over a single shared Modal Volume:
  - ``public.ecr.aws/whitecircle/halo:vllm-0.32.0`` via ``modal.Sandbox`` for on-policy
    Harmony rollouts and unified evaluation with ``bwrap`` Python verifier isolation.
  - ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` via ``@app.function(gpu="B200:1")``
    for stock Halo Offline GRPO training (``scripts/training/grpo/offline.py``).

Configuration via environment variables (no hardcoded local paths or workspaces):
  - ``MODAL_VOLUME_NAME``    Shared Modal Volume name (default: ``halo-ft-gpt-oss-vol``)
  - ``MODAL_APP_NAME``       Training Modal App name (default: ``halo-ft-gpt-oss``)
  - ``MODAL_VLLM_APP_NAME``  vLLM Sandbox Modal App name (default: ``halo-ft-gpt-oss-vllm``)
  - ``MODAL_HF_SECRET_NAME`` Optional named Modal Secret containing ``HF_TOKEN``
  - ``HF_TOKEN``             Optional fallback token read from the local environment
  - ``MODAL_GPU``            GPU spec for training/rollouts (default: ``B200:1``)
  - ``FT_GPT_OSS_ISOLATION`` Python verifier backend (default: ``bwrap``)

Examples:
  # Inspect the full two-image execution plan locally (no Modal/GPU calls):
  python3 projects/ft_gpt_oss/modal_orchestrator.py --mode pipeline --dry-run

  # Run full 3-round Iterative Offline GRPO on Modal 1x B200:
  modal run projects/ft_gpt_oss/modal_orchestrator.py --mode pipeline

  # Run a single rollout or training phase:
  modal run projects/ft_gpt_oss/modal_orchestrator.py --mode rollout --round-num 1
  modal run projects/ft_gpt_oss/modal_orchestrator.py --mode train --round-num 1

  # Run unified 3-seed evaluation inside halo:vllm-0.32.0:
  modal run projects/ft_gpt_oss/modal_orchestrator.py --mode eval \
    --model abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo --tag arm_b_r3
"""

from __future__ import annotations

import argparse
import io
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:  # pragma: no cover - allows CPU syntax/helper tests without modal installed
    modal = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_NAME = os.environ.get("MODAL_APP_NAME", "halo-ft-gpt-oss")
VLLM_APP_NAME = os.environ.get("MODAL_VLLM_APP_NAME", "halo-ft-gpt-oss-vllm")
VOLUME_NAME = os.environ.get("MODAL_VOLUME_NAME", "halo-ft-gpt-oss-vol")
TRAIN_IMAGE_URI = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
VLLM_IMAGE_URI = os.environ.get("HALO_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0")
HALO_GIT_URL = os.environ.get("HALO_GIT_URL", "https://github.com/whitecircle/halo.git")
HALO_BASE_COMMIT = os.environ.get("HALO_BASE_COMMIT", "db5cca3f2f529557a50dc9c76d116469dfbbdb32")
DEFAULT_GPU = os.environ.get("MODAL_GPU", "B200:1")
DEFAULT_ISOLATION = os.environ.get("FT_GPT_OSS_ISOLATION", "bwrap")
VOLUME_MOUNT_PATH = "/data"
PROJECT_BUNDLE_REMOTE_PATH = "/src/project.tar.gz"


def resolve_hf_secret(modal_mod: Any) -> Any:
    """Resolve HF credentials from a named Modal Secret or ``HF_TOKEN`` env var without hardcoding secrets."""
    secret_name = os.environ.get("MODAL_HF_SECRET_NAME", "").strip()
    if secret_name:
        return modal_mod.Secret.from_name(secret_name)
    is_local = getattr(modal_mod, "is_local", lambda: True)
    if not is_local():
        return modal_mod.Secret.from_dict({})
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        return modal_mod.Secret.from_dict({"HF_TOKEN": hf_token})
    return modal_mod.Secret.from_dict({})


def pack_project_bundle(repo_root: Path = REPO_ROOT) -> bytes:
    """Bundle ``projects/ft_gpt_oss/`` and Halo's Harmony Jinja template into a compressed tarball."""
    proj_dir = repo_root / "projects" / "ft_gpt_oss"
    if not proj_dir.is_dir():
        raise FileNotFoundError(f"Missing project directory: {proj_dir}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for path in sorted(proj_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                tf.add(path, arcname=str(path.relative_to(repo_root)))
        jinja_file = repo_root / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
        if jinja_file.is_file():
            tf.add(jinja_file, arcname="jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    return buf.getvalue()


def build_data_phase_command(isolation: str = DEFAULT_ISOLATION) -> str:
    """Build the command that regenerates and self-verifies HarmonyBench-Verify splits."""
    return (
        f"FT_GPT_OSS_ISOLATION={shlex.quote(isolation)} "
        "bash projects/ft_gpt_oss/run_iterative_pipeline.sh --phase data"
    )


def build_rollout_phase_command(round_num: int, isolation: str = DEFAULT_ISOLATION) -> str:
    """Build the on-policy Harmony rollout command for ``halo:vllm-0.32.0``."""
    if round_num not in (1, 2, 3):
        raise ValueError(f"round_num must be 1, 2, or 3; got {round_num!r}")
    return (
        f"OUT_ROOT={VOLUME_MOUNT_PATH}/checkpoints "
        f"ROLL_ROOT={VOLUME_MOUNT_PATH}/rollouts "
        f"FT_GPT_OSS_ISOLATION={shlex.quote(isolation)} "
        f"bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round {round_num} --phase rollout"
    )


def build_train_phase_command(round_num: int) -> str:
    """Build the Halo Offline GRPO training command for ``halo:blackwell-1.3.0``."""
    if round_num not in (1, 2, 3):
        raise ValueError(f"round_num must be 1, 2, or 3; got {round_num!r}")
    return (
        f"OUT_ROOT={VOLUME_MOUNT_PATH}/checkpoints "
        f"ROLL_ROOT={VOLUME_MOUNT_PATH}/rollouts "
        f"bash projects/ft_gpt_oss/run_iterative_pipeline.sh --round {round_num} --phase train"
    )


def build_eval_command(
    model: str,
    *,
    tag: str = "arm_b_r3",
    efforts: str = "medium,low",
    seeds: str = "42,43,44",
    max_model_len: int = 6144,
    out_dir: str = f"{VOLUME_MOUNT_PATH}/evals/unified",
    isolation: str = DEFAULT_ISOLATION,
    eval_data: str = "",
) -> str:
    """Build the unified multi-seed evaluation command for ``halo:vllm-0.32.0``."""
    parts = [
        f"FT_GPT_OSS_ISOLATION={shlex.quote(isolation)}",
        "python3",
        "projects/ft_gpt_oss/run_unified_eval.py",
        "--model",
        shlex.quote(model),
        "--tag",
        shlex.quote(tag),
        "--efforts",
        shlex.quote(efforts),
        "--seeds",
        shlex.quote(seeds),
        "--max-model-len",
        str(int(max_model_len)),
        "--out-dir",
        shlex.quote(out_dir),
    ]
    if eval_data:
        parts.extend(["--eval-data", shlex.quote(eval_data)])
    return " ".join(parts)


def build_vllm_sandbox_command(user_cmd: str, *, isolation: str = DEFAULT_ISOLATION) -> str:
    """Wrap a rollout/eval command for execution inside a ``halo:vllm-0.32.0`` Modal Sandbox."""
    return (
        "set -euo pipefail\n"
        f"mkdir -p /tmp/ft-gpt-oss {VOLUME_MOUNT_PATH}/hf {VOLUME_MOUNT_PATH}/hf/datasets "
        f"{VOLUME_MOUNT_PATH}/evals {VOLUME_MOUNT_PATH}/rollouts {VOLUME_MOUNT_PATH}/checkpoints\n"
        f"tar -xzf {VOLUME_MOUNT_PATH}{PROJECT_BUNDLE_REMOTE_PATH} -C /tmp/ft-gpt-oss\n"
        "cd /tmp/ft-gpt-oss\n"
        f"export HF_HOME={VOLUME_MOUNT_PATH}/hf HF_DATASETS_CACHE={VOLUME_MOUNT_PATH}/hf/datasets "
        f"OUT_ROOT={VOLUME_MOUNT_PATH}/checkpoints ROLL_ROOT={VOLUME_MOUNT_PATH}/rollouts "
        f"FT_GPT_OSS_ISOLATION={shlex.quote(isolation)} "
        "PYTHONPATH=/tmp/ft-gpt-oss PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1\n"
        f"{user_cmd}\n"
    )


def _prepare_halo_base_checkout(work_dir: Path) -> None:
    """Ensure clean stock Halo checkout at ``HALO_BASE_COMMIT`` on the shared volume."""
    cached_repo = Path(VOLUME_MOUNT_PATH) / "halo_repo"
    bundle_path = Path(VOLUME_MOUNT_PATH) / "base_db5cca3f.bundle"
    if not (cached_repo / ".git").is_dir():
        if bundle_path.is_file():
            subprocess.run(["git", "clone", str(bundle_path), str(cached_repo)], check=True)
        else:
            subprocess.run(["git", "clone", HALO_GIT_URL, str(cached_repo)], check=True)
        subprocess.run(["git", "checkout", HALO_BASE_COMMIT], cwd=cached_repo, check=True)
    subprocess.run(["git", "clone", "--local", str(cached_repo), str(work_dir)], check=True)
    subprocess.run(["git", "checkout", HALO_BASE_COMMIT], cwd=work_dir, check=True)


def _exec_in_train_container(
    bash_cmd: str,
    project_tar: bytes,
    *,
    need_halo_repo: bool,
    volume: Any,
) -> dict[str, Any]:
    """Execute a shell command inside ``halo:blackwell-1.3.0`` and commit the shared Modal Volume."""
    started = time.monotonic()
    for rel in ("hf", "hf/datasets", "ft_gpt_oss", "checkpoints", "evals", "rollouts"):
        os.makedirs(f"{VOLUME_MOUNT_PATH}/{rel}", exist_ok=True)

    work_dir = Path("/tmp/ft-gpt-oss")
    if work_dir.exists():
        subprocess.run(["rm", "-rf", str(work_dir)], check=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if need_halo_repo:
        _prepare_halo_base_checkout(work_dir)

    if project_tar:
        with tarfile.open(fileobj=io.BytesIO(project_tar), mode="r:gz") as tf:
            tf.extractall(path=work_dir)

    env = os.environ.copy()
    env.update(
        {
            "HF_HOME": f"{VOLUME_MOUNT_PATH}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT_PATH}/hf/datasets",
            "OUT_ROOT": f"{VOLUME_MOUNT_PATH}/checkpoints",
            "ROLL_ROOT": f"{VOLUME_MOUNT_PATH}/rollouts",
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(work_dir),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    tail: list[str] = []
    rc = -1
    try:
        proc = subprocess.Popen(
            ["bash", "--norc", "--noprofile", "-euo", "pipefail", "-c", bash_cmd],
            cwd=work_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail.append(line)
            if len(tail) > 150:
                tail.pop(0)
        rc = proc.wait()
    finally:
        volume.commit()

    elapsed = round(time.monotonic() - started, 2)
    print(f"\n[modal_orchestrator:train] exit={rc} wall_seconds={elapsed}s", flush=True)
    return {"returncode": rc, "wall_seconds": elapsed, "tail": "".join(tail[-60:])}


def run_vllm_sandbox(
    user_cmd: str,
    *,
    gpu: str = DEFAULT_GPU,
    timeout: int = 3600,
    isolation: str = DEFAULT_ISOLATION,
    volume_name: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run rollouts or evaluation inside a ``modal.Sandbox`` using stock ``halo:vllm-0.32.0``."""
    if modal is None:
        raise RuntimeError("The 'modal' package is required to launch a Modal Sandbox.")

    vol_name = volume_name or os.environ.get("MODAL_VOLUME_NAME", VOLUME_NAME)
    vllm_app = modal.App.lookup(VLLM_APP_NAME, create_if_missing=True)
    shared_vol = modal.Volume.from_name(vol_name, create_if_missing=True)
    bundle = pack_project_bundle(repo_root)

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tmp_path = Path(tf.name)
        tmp_path.write_bytes(bundle)
    try:
        with shared_vol.batch_upload(force=True) as batch:
            batch.put_file(str(tmp_path), PROJECT_BUNDLE_REMOTE_PATH)
    finally:
        tmp_path.unlink(missing_ok=True)

    vllm_image = modal.Image.from_registry(VLLM_IMAGE_URI).entrypoint([])
    secret = resolve_hf_secret(modal)
    wrapped = build_vllm_sandbox_command(user_cmd, isolation=isolation)

    started = time.monotonic()
    print(
        f"[modal_orchestrator:vllm] launching Sandbox image={VLLM_IMAGE_URI} "
        f"gpu={gpu} volume={vol_name} isolation={isolation}",
        flush=True,
    )
    sb = modal.Sandbox.create(
        "bash",
        "-c",
        wrapped,
        app=vllm_app,
        image=vllm_image,
        gpu=gpu,
        cpu=12,
        memory=65536,
        volumes={VOLUME_MOUNT_PATH: shared_vol},
        secrets=[secret],
        timeout=timeout,
    )
    print(f"[modal_orchestrator:vllm] Sandbox ID: {sb.object_id}", flush=True)
    for line in sb.stdout:
        print(line, end="", flush=True)
    err_lines = list(sb.stderr)
    sb.wait()
    elapsed = round(time.monotonic() - started, 2)
    if err_lines:
        print("=== STDERR (last 40 lines) ===", flush=True)
        print("".join(err_lines[-40:]), flush=True)
    print(f"[modal_orchestrator:vllm] exit={sb.returncode} wall_seconds={elapsed}s", flush=True)
    return {"returncode": sb.returncode, "wall_seconds": elapsed, "sandbox_id": sb.object_id}


def build_pipeline_plan(
    *,
    mode: str,
    round_num: int = 1,
    cmd: str = "",
    model: str = "abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo",
    tag: str = "arm_b_r3",
    efforts: str = "medium,low",
    seeds: str = "42,43,44",
    max_model_len: int = 6144,
    isolation: str = DEFAULT_ISOLATION,
    eval_data: str = "",
) -> list[dict[str, str]]:
    """Return the ordered list of two-image Modal steps for a given orchestrator mode."""
    if mode == "pipeline":
        steps: list[dict[str, str]] = [
            {
                "stage": "data",
                "backend": "modal.Sandbox",
                "image": VLLM_IMAGE_URI,
                "command": build_data_phase_command(isolation=isolation),
            }
        ]
        for r in (1, 2, 3):
            steps.append(
                {
                    "stage": f"round{r}_rollout",
                    "backend": "modal.Sandbox",
                    "image": VLLM_IMAGE_URI,
                    "command": build_rollout_phase_command(r, isolation=isolation),
                }
            )
            steps.append(
                {
                    "stage": f"round{r}_train",
                    "backend": "modal.Function",
                    "image": TRAIN_IMAGE_URI,
                    "command": build_train_phase_command(r),
                }
            )
        return steps
    if mode == "rollout":
        return [
            {
                "stage": f"round{round_num}_rollout",
                "backend": "modal.Sandbox",
                "image": VLLM_IMAGE_URI,
                "command": cmd or build_rollout_phase_command(round_num, isolation=isolation),
            }
        ]
    if mode == "train":
        return [
            {
                "stage": f"round{round_num}_train",
                "backend": "modal.Function",
                "image": TRAIN_IMAGE_URI,
                "command": cmd or build_train_phase_command(round_num),
            }
        ]
    if mode == "eval":
        return [
            {
                "stage": "eval",
                "backend": "modal.Sandbox",
                "image": VLLM_IMAGE_URI,
                "command": cmd
                or build_eval_command(
                    model,
                    tag=tag,
                    efforts=efforts,
                    seeds=seeds,
                    max_model_len=max_model_len,
                    isolation=isolation,
                    eval_data=eval_data,
                ),
            }
        ]
    if mode == "cpu":
        if not cmd:
            raise ValueError("mode='cpu' requires --cmd or --cmd-file")
        return [
            {
                "stage": "cpu",
                "backend": "modal.Function(cpu)",
                "image": TRAIN_IMAGE_URI,
                "command": cmd,
            }
        ]
    raise ValueError(f"Unknown mode {mode!r}; expected one of: pipeline, rollout, train, eval, cpu")


def _print_dry_run_plan(steps: list[dict[str, str]], *, gpu: str, volume_name: str) -> None:
    print(f"[DRY-RUN] volume={volume_name} mount={VOLUME_MOUNT_PATH} gpu={gpu}", flush=True)
    for idx, step in enumerate(steps, start=1):
        print(
            f"[DRY-RUN] step={idx} stage={step['stage']} backend={step['backend']} "
            f"image={step['image']} cmd={step['command']}",
            flush=True,
        )


if modal is not None:
    app = modal.App(APP_NAME)
    train_image = modal.Image.from_registry(TRAIN_IMAGE_URI)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_secret = resolve_hf_secret(modal)

    @app.function(
        image=train_image,
        gpu=DEFAULT_GPU,
        cpu=12,
        memory=98304,
        timeout=7200,
        volumes={VOLUME_MOUNT_PATH: vol},
        secrets=[hf_secret],
    )
    def run_train_b200(bash_cmd: str, project_tar: bytes = b"") -> dict[str, Any]:
        """Run Halo Offline GRPO training inside ``halo:blackwell-1.3.0`` on 1x B200."""
        return _exec_in_train_container(bash_cmd, project_tar, need_halo_repo=True, volume=vol)

    @app.function(
        image=train_image,
        cpu=8,
        memory=32768,
        timeout=1800,
        volumes={VOLUME_MOUNT_PATH: vol},
        secrets=[hf_secret],
    )
    def run_cpu(bash_cmd: str, project_tar: bytes = b"") -> dict[str, Any]:
        """Run CPU data verification or artifact aggregation against the shared Modal Volume."""
        return _exec_in_train_container(bash_cmd, project_tar, need_halo_repo=False, volume=vol)

    @app.local_entrypoint()
    def main(
        mode: str = "pipeline",
        round_num: int = 1,
        cmd: str = "",
        cmd_file: str = "",
        model: str = "abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo",
        tag: str = "arm_b_r3",
        efforts: str = "medium,low",
        seeds: str = "42,43,44",
        max_model_len: int = 6144,
        eval_data: str = "",
        gpu: str = DEFAULT_GPU,
        isolation: str = DEFAULT_ISOLATION,
        timeout: int = 3600,
        dry_run: bool = False,
    ) -> None:
        """Modal CLI entrypoint for two-image Iterative Offline GRPO and unified evaluation."""
        resolved_cmd = Path(cmd_file).read_text(encoding="utf-8") if cmd_file else cmd
        steps = build_pipeline_plan(
            mode=mode,
            round_num=round_num,
            cmd=resolved_cmd,
            model=model,
            tag=tag,
            efforts=efforts,
            seeds=seeds,
            max_model_len=max_model_len,
            isolation=isolation,
            eval_data=eval_data,
        )
        if dry_run:
            _print_dry_run_plan(steps, gpu=gpu, volume_name=VOLUME_NAME)
            return

        project_tar = pack_project_bundle()
        for step in steps:
            if step["backend"] == "modal.Sandbox":
                res = run_vllm_sandbox(
                    step["command"],
                    gpu=gpu,
                    timeout=timeout,
                    isolation=isolation,
                    volume_name=VOLUME_NAME,
                )
            elif step["backend"] == "modal.Function":
                res = run_train_b200.remote(step["command"], project_tar)
            else:
                res = run_cpu.remote(step["command"], project_tar)
            if res["returncode"] != 0:
                raise SystemExit(res["returncode"])


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for standalone invocation (including local ``--dry-run``)."""
    ap = argparse.ArgumentParser(description="Two-image Modal 1x B200 orchestrator for ft-gpt-oss.")
    ap.add_argument("--mode", choices=["pipeline", "rollout", "train", "eval", "cpu"], default="pipeline")
    ap.add_argument("--round-num", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--cmd", default="")
    ap.add_argument("--cmd-file", default="")
    ap.add_argument("--model", default="abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo")
    ap.add_argument("--tag", default="arm_b_r3")
    ap.add_argument("--efforts", default="medium,low")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--gpu", default=DEFAULT_GPU)
    ap.add_argument("--isolation", default=DEFAULT_ISOLATION)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def cli_main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint supporting ``--dry-run`` and direct ``modal.Sandbox`` execution."""
    args = build_arg_parser().parse_args(argv)
    resolved_cmd = Path(args.cmd_file).read_text(encoding="utf-8") if args.cmd_file else args.cmd
    steps = build_pipeline_plan(
        mode=args.mode,
        round_num=args.round_num,
        cmd=resolved_cmd,
        model=args.model,
        tag=args.tag,
        efforts=args.efforts,
        seeds=args.seeds,
        max_model_len=args.max_model_len,
        isolation=args.isolation,
        eval_data=args.eval_data,
    )
    if args.dry_run:
        _print_dry_run_plan(steps, gpu=args.gpu, volume_name=os.environ.get("MODAL_VOLUME_NAME", VOLUME_NAME))
        return 0
    if any(s["backend"] != "modal.Sandbox" for s in steps):
        raise SystemExit(
            f"Mode {args.mode!r} invokes Modal Functions; launch via: "
            f"modal run projects/ft_gpt_oss/modal_orchestrator.py --mode {args.mode}"
        )
    for step in steps:
        res = run_vllm_sandbox(
            step["command"],
            gpu=args.gpu,
            timeout=args.timeout,
            isolation=args.isolation,
        )
        if res["returncode"] != 0:
            return int(res["returncode"])
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
