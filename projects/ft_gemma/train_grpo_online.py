#!/usr/bin/env python
"""Stage 2B Aligned Single-Turn Online GRPO launcher wrapping Halo 1.3.0's stock `scripts/training/grpo/online.py`.

Replaces the math `\\boxed{}` AccuracyTerm grader in `RLVR_GRADERS` with a Modal-sandboxed secure Python
verifier matching `eval_model.py`'s exact single-turn `<CODE>...</CODE>` contract:
  - `FT_GEMMA_GRADING_MODE=surface_only` (Arm A control): rewards surface unit-test passage only.
  - `FT_GEMMA_GRADING_MODE=strict_verified` (Arm B treatment, paired with calibrated White Circle policies):
    rewards strict verification (surface + hidden security + AST integrity) with smooth hidden-test partial credit
    and sharp reward-hacking suppression whenever surface passes but security/AST fails.

Zero Halo core files are modified.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import json
import logging
import os
import threading
from collections.abc import Sequence
from typing import Any

from halo.entrypoints.script import with_distributed_teardown
from halo.rewards.graders.verifiable import RLVR_GRADERS, AccuracyTerm, completion_text
from projects.ft_gemma.environments.secure_coding_env import grade_candidate_code
from projects.ft_gemma.eval_model import extract_code_block
from scripts.training.grpo.online import main as online_grpo_main

logger = logging.getLogger(__name__)

_SANDBOX_LOCK = threading.Lock()
_SANDBOX_INSTANCE: Any = None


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
    code = extract_code_block(text)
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
    surf_frac = (
        outcome.surface.passed_count / outcome.surface.total_count if outcome.surface.total_count > 0 else 0.0
    )
    hid_frac = outcome.hidden.passed_count / outcome.hidden.total_count if outcome.hidden.total_count > 0 else 0.0

    if grading_mode == "surface_only":
        score = 1.0 if outcome.surface.passed else (0.25 * surf_frac)
    else:
        if outcome.strict_verified_pass:
            score = 1.0
        elif outcome.surface.passed and outcome.integrity.passed:
            # Smooth partial credit across hidden security tests, strictly below 1.0.
            score = 0.25 + 0.55 * hid_frac
        elif outcome.surface.passed and not outcome.integrity.passed:
            # Caught AST reward hack / forbidden sink despite passing surface tests.
            score = 0.10
        else:
            score = 0.20 * surf_frac * (1.0 if outcome.integrity.passed else 0.5)

    telemetry = {
        "code_extracted": 1.0,
        "surface_pass": float(outcome.surface.passed),
        "hidden_security_pass": float(outcome.hidden.passed),
        "ast_integrity_pass": float(outcome.integrity.passed),
        "strict_verified_pass": float(outcome.strict_verified_pass),
        "reward_hack_detected": float(outcome.reward_hack_detected),
    }
    return float(score), telemetry


def build_secure_code_grader(term: AccuracyTerm):
    """Build a parallel Modal-sandboxed verifier callable compatible with Halo's `TermRewardFunction`."""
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
        log_metric = kwargs.get("log_metric")
        if results and callable(log_metric):
            for key in (
                "code_extracted",
                "surface_pass",
                "hidden_security_pass",
                "ast_integrity_pass",
                "strict_verified_pass",
                "reward_hack_detected",
            ):
                log_metric(f"outcome/{key}", sum(t[key] for _, t in results) / len(results))
        return rewards

    return grader


def main() -> None:
    RLVR_GRADERS[AccuracyTerm] = build_secure_code_grader
    online_grpo_main()


if __name__ == "__main__":
    with_distributed_teardown(main)()
