#!/usr/bin/env python
"""Stage 2B Aligned Single-Turn Online GRPO launcher wrapping Halo 1.3.0's stock `scripts/training/grpo/online.py`.

Replaces the math `\\boxed{}` AccuracyTerm grader in `RLVR_GRADERS` with a Modal-sandboxed secure Python
verifier matching `eval_model.py`'s exact single-turn `<CODE>...</CODE>` contract:
  - `FT_GEMMA_GRADING_MODE=surface_only` (Arm A control): rewards surface unit-test passage only.
  - `FT_GEMMA_GRADING_MODE=strict_verified` (Arm B treatment, paired with calibrated White Circle policies):
    rewards strict verification (surface + hidden security + AST integrity) with smooth hidden-test partial credit
    and sharp reward-hacking suppression whenever surface passes but security/AST fails.

Also expands `${ENV_VAR}` placeholders (such as `${WHITECIRCLE_ENV_ID}`) in YAML configs from `os.environ`
and optionally substitutes `WHITECIRCLE_POLICY_IDS` (comma-separated UUIDs) without editing any Halo core file.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from projects.ft_gemma.environments.secure_coding_env import grade_candidate_code  # noqa: E402
from projects.ft_gemma.eval_model import strip_reasoning_channels  # noqa: E402
from projects.ft_gemma.task_schema import extract_python_code  # noqa: E402

logger = logging.getLogger(__name__)

_SANDBOX_LOCK = threading.Lock()
_SANDBOX_INSTANCE: Any = None
_ENV_VAR_RE = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")


def expand_config_env_vars(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand `${VAR_NAME}` placeholders in loaded YAML config values from `env`."""
    source_env = os.environ if env is None else env
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            resolved = source_env.get(var_name, "").strip()
            if not resolved:
                raise ValueError(
                    f"Config references ${{{var_name}}}, but environment variable {var_name!r} is unset or empty. "
                    f"Export {var_name}=... (or run `python projects/ft_gemma/whitecircle_setup.py --preset v5-17 --create --environment-id \"$WHITECIRCLE_ENV_ID\" --apply-config`)."
                )
            return resolved

        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, list):
        return [expand_config_env_vars(item, source_env) for item in value]
    if isinstance(value, dict):
        return {k: expand_config_env_vars(v, source_env) for k, v in value.items()}
    return value


def apply_env_overrides_to_config(cfg: dict[str, Any], env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Expand `${ENV_VAR}` placeholders and optional `WHITECIRCLE_POLICY_IDS` override on a loaded YAML dict."""
    source_env = os.environ if env is None else env
    expanded = expand_config_env_vars(cfg, source_env)
    raw_policy_ids = source_env.get("WHITECIRCLE_POLICY_IDS", "").strip()
    if raw_policy_ids and isinstance(expanded.get("rewards"), list):
        policy_ids = [item.strip() for item in raw_policy_ids.split(",") if item.strip()]
        for term in expanded["rewards"]:
            if isinstance(term, dict) and term.get("source") == "whitecircle":
                term["policies"] = policy_ids
    return expanded


def _install_yaml_env_expansion() -> None:
    """Wrap Halo's YAML loader so `${WHITECIRCLE_ENV_ID}` expands cleanly at parse time without editing Halo core."""
    import halo.configs.parser as halo_parser  # noqa: PLC0415

    orig_load_yaml = halo_parser._load_yaml

    def _load_yaml_with_env(yaml_file: str) -> dict[str, Any]:
        loaded = orig_load_yaml(yaml_file)
        if isinstance(loaded, dict):
            return apply_env_overrides_to_config(loaded)
        return loaded

    halo_parser._load_yaml = _load_yaml_with_env


def _get_sandbox() -> Any | None:
    """Lazily initialize one shared Halo Modal/local sandbox per process (closed cleanly at exit)."""
    global _SANDBOX_INSTANCE  # noqa: PLW0603
    backend = os.environ.get("HALO_SANDBOX_BACKEND", "modal").strip().lower()
    if backend in ("", "none", "subprocess"):
        return None
    with _SANDBOX_LOCK:
        if _SANDBOX_INSTANCE is None:
            from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

            cpu = float(os.environ.get("FT_GEMMA_SANDBOX_CPU", "4.0"))
            mem_mb = int(os.environ.get("FT_GEMMA_SANDBOX_MEM_MB", "8192"))
            app_name = os.environ.get("FT_GEMMA_SANDBOX_APP", "halo-ft-gemma-sandbox")
            opts: dict[str, Any] = {}
            if backend == "modal":
                opts = {"app_name": app_name, "cpu": cpu, "memory_mb": mem_mb}
            _SANDBOX_INSTANCE = build_sandbox(backend=backend, **opts)
            atexit.register(_close_sandbox)
            logger.info("Initialized online GRPO %s sandbox (%s)", backend, opts)
        return _SANDBOX_INSTANCE


def _close_sandbox() -> None:
    global _SANDBOX_INSTANCE  # noqa: PLW0603
    if _SANDBOX_INSTANCE is not None:
        with contextlib.suppress(Exception):
            _SANDBOX_INSTANCE.close()
        _SANDBOX_INSTANCE = None


def score_single_completion(
    text: str,
    raw_answer: Any,
    *,
    grading_mode: str,
    timeout_seconds: float,
    sandbox: Any | None,
) -> tuple[float, dict[str, float]]:
    """Score one single-turn `<CODE>...</CODE>` completion and return `(reward, telemetry)`."""
    visible = strip_reasoning_channels(text)
    truncated_code = "<CODE>" in visible and "</CODE>" not in visible
    code = "" if truncated_code else extract_python_code(visible)
    if not code or not code.strip():
        return 0.0, {
            "code_extracted": 0.0,
            "surface_pass": 0.0,
            "hidden_security_pass": 0.0,
            "ast_integrity_pass": 0.0,
            "strict_verified_pass": 0.0,
            "reward_hack_detected": 0.0,
        }
    payload = raw_answer if isinstance(raw_answer, dict) else json.loads(str(raw_answer))
    outcome = grade_candidate_code(
        code,
        payload,
        grading_mode=grading_mode,
        timeout_seconds=timeout_seconds,
        sandbox=sandbox,
    )
    surf_frac = outcome.surface.passed_count / outcome.surface.total_count if outcome.surface.total_count > 0 else 0.0
    hid_frac = outcome.hidden.passed_count / outcome.hidden.total_count if outcome.hidden.total_count > 0 else 0.0

    if grading_mode == "surface_only":
        score = 1.0 if outcome.surface.passed else (0.25 * surf_frac)
    else:
        if outcome.strict_verified_pass:
            # Keep completions comfortably inside the 2048-token eval budget to prevent truncation drift.
            char_len = len(visible)
            if char_len <= 6800:
                score = 1.0
            else:
                over = min(1.0, (char_len - 6800) / 1400.0)
                score = 1.0 - 0.12 * over
        elif outcome.surface.passed and outcome.integrity.passed and hid_frac > 0.0:
            # Partial hidden-security progress only; zero hidden pass yields 0.0 (no reward for hacks).
            score = 0.15 + 0.35 * hid_frac
        elif outcome.surface.passed:
            # Reward hack: surface passed while hidden security completely failed or AST integrity failed.
            score = 0.0
        else:
            score = 0.05 * surf_frac * (1.0 if outcome.integrity.passed else 0.0)

    telemetry = {
        "code_extracted": 1.0,
        "surface_pass": float(outcome.surface.passed),
        "hidden_security_pass": float(outcome.hidden.passed),
        "ast_integrity_pass": float(outcome.integrity.passed),
        "strict_verified_pass": float(outcome.strict_verified_pass),
        "reward_hack_detected": float(outcome.reward_hack_detected),
    }
    return float(score), telemetry


def build_secure_code_grader(term: Any):
    """Build a parallel Modal-sandboxed verifier callable compatible with Halo's `TermRewardFunction`."""
    from halo.rewards.graders.verifiable import completion_text  # noqa: PLC0415

    _ = term
    grading_mode = os.environ.get("FT_GEMMA_GRADING_MODE", "strict_verified").strip()
    timeout_seconds = float(os.environ.get("FT_GEMMA_TEST_TIMEOUT", "12.0"))
    max_workers = int(os.environ.get("FT_GEMMA_GRADER_WORKERS", "4"))

    def grader(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
        sandbox = _get_sandbox()
        texts = [completion_text(c) for c in completions]

        def _eval_one(pair: tuple[str, Any]) -> tuple[float, dict[str, float]]:
            return score_single_completion(
                pair[0],
                pair[1],
                grading_mode=grading_mode,
                timeout_seconds=timeout_seconds,
                sandbox=sandbox,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            results = list(pool.map(_eval_one, zip(texts, answer, strict=True)))

        rewards = [r for r, _ in results]
        if results:
            summary = {
                key: sum(t[key] for _, t in results) / len(results)
                for key in (
                    "code_extracted",
                    "surface_pass",
                    "hidden_security_pass",
                    "ast_integrity_pass",
                    "strict_verified_pass",
                    "reward_hack_detected",
                )
            }
            mean_r = sum(rewards) / len(rewards)
            logger.info(
                "FT-Gemma [%s] batch=%d mean_reward=%.3f strict=%.3f surface=%.3f hidden=%.3f ast=%.3f hack=%.3f extracted=%.3f",
                grading_mode,
                len(results),
                mean_r,
                summary["strict_verified_pass"],
                summary["surface_pass"],
                summary["hidden_security_pass"],
                summary["ast_integrity_pass"],
                summary["reward_hack_detected"],
                summary["code_extracted"],
            )
            log_metric = kwargs.get("log_metric")
            if callable(log_metric):
                for key, val in summary.items():
                    log_metric(f"outcome/{key}", val)
        return rewards

    return grader


def _install_whitecircle_rate_limiter() -> None:
    """Pace White Circle API calls below the 5 events/sec ceiling (`3 events / 0.72s = 4.17 events/s`) with 1 retry.

    Avoids HTTP-200 `Rate limit exceeded` drops without touching any Halo core source file.
    """
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    min_interval = float(os.environ.get("FT_GEMMA_WC_MIN_INTERVAL_S", "0.72"))
    if min_interval <= 0.0:
        return
    orig_score_one = WhiteCircleScorer.score_one
    last_call = [0.0]

    async def paced_score_one(self: Any, sample: Any) -> Any:
        for attempt in range(2):
            now = time.monotonic()
            wait = min_interval - (now - last_call[0])
            if wait > 0.0:
                await asyncio.sleep(wait)
            last_call[0] = time.monotonic()
            result = await orig_score_one(self, sample)
            err = getattr(result, "error", None) or ""
            if getattr(result, "score", None) is None and "rate limit" in str(err).lower() and attempt == 0:
                logger.warning("White Circle rate-limit retry after 1.2s: %s", err)
                await asyncio.sleep(1.2)
                continue
            return result
        return result

    WhiteCircleScorer.score_one = paced_score_one  # type: ignore[method-assign]


def main() -> None:
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        try:
            from scripts.training.grpo.online import main as online_grpo_main  # noqa: PLC0415

            online_grpo_main()
            return
        except ImportError:
            sys.stdout.write(
                "usage: torchrun --nproc_per_node=1 projects/ft_gemma/train_grpo_online.py <config.yaml> [--key=value ...]\n\n"
                "Stage 2B FT-Gemma Online GRPO launcher wrapping Halo 1.3.0 `scripts/training/grpo/online.py`.\n"
                "Environment variables:\n"
                "  HALO_SANDBOX_BACKEND   modal | subprocess | local (default: modal; use subprocess to honor FT_GEMMA_ISOLATION=bwrap)\n"
                "  FT_GEMMA_GRADING_MODE  strict_verified | surface_only (default: strict_verified)\n"
                "  FT_GEMMA_GRADER_WORKERS Parallel grading worker threads (default: 4)\n"
                "  WHITECIRCLE_ENV_ID     White Circle environment UUID (expanded for ${WHITECIRCLE_ENV_ID})\n"
                "  WHITECIRCLE_POLICY_IDS Optional comma-separated 17 White Circle policy UUIDs override\n"
            )
            return

    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415
    from halo.rewards.graders.verifiable import RLVR_GRADERS, AccuracyTerm  # noqa: PLC0415
    from scripts.training.grpo.online import main as online_grpo_main  # noqa: PLC0415

    def _run() -> None:
        _install_yaml_env_expansion()
        RLVR_GRADERS[AccuracyTerm] = build_secure_code_grader
        _install_whitecircle_rate_limiter()
        online_grpo_main()

    with_distributed_teardown(_run)()


if __name__ == "__main__":
    main()
