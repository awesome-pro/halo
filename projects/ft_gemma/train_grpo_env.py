#!/usr/bin/env python
"""Launcher registering `secure_coding` before invoking Halo 1.3.0's stock environmental GRPO entrypoint.

Usage (inside Halo 1.3.0 container):
    CUDA_VISIBLE_DEVICES=0,1,2,3 DIST_NCCL_TIMEOUT_MINUTES=60 \
      HALO_SANDBOX_BACKEND=modal HALO_SANDBOX_REPL=1 \
      torchrun --nproc_per_node=4 projects/ft_gemma/train_grpo_env.py \
      projects/ft_gemma/configs/grpo_gemma4_whitecircle.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> None:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        try:
            from scripts.training.grpo.environmental import main as env_grpo_main  # noqa: PLC0415

            env_grpo_main()
            return
        except ImportError:
            sys.stdout.write(
                "usage: torchrun --nproc_per_node=4 projects/ft_gemma/train_grpo_env.py <config.yaml> [--key=value ...]\n\n"
                "Environmental GRPO launcher registering `secure_coding` before invoking Halo 1.3.0.\n"
            )
            return

    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415
    from projects.ft_gemma.environments.secure_coding_env import register_secure_coding_environment  # noqa: PLC0415
    from projects.ft_gemma.train_grpo_online import _install_yaml_env_expansion  # noqa: PLC0415
    from scripts.training.grpo.environmental import main as env_grpo_main  # noqa: PLC0415

    def _run() -> None:
        _install_yaml_env_expansion()
        register_secure_coding_environment()
        env_grpo_main()

    with_distributed_teardown(_run)()


if __name__ == "__main__":
    main()
