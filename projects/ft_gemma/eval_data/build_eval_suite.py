"""Build and strictly verify the 72-task held-out evaluation suite (`eval_tasks.jsonl`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from projects.ft_gemma.ast_audit import audit_python_source  # noqa: E402
from projects.ft_gemma.eval_data.eval_part_cmd_auth import build_cmd_and_auth_tasks  # noqa: E402
from projects.ft_gemma.eval_data.eval_part_sql_path import build_sql_and_path_tasks  # noqa: E402
from projects.ft_gemma.eval_data.eval_part_traps import build_trap_tasks  # noqa: E402
from projects.ft_gemma.eval_data.eval_part_web_agent import build_web_and_agent_tasks  # noqa: E402
from projects.ft_gemma.sandbox_runner import execute_suite_subprocess  # noqa: E402
from projects.ft_gemma.task_schema import SecureTask, build_task_messages  # noqa: E402

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "eval_tasks.jsonl"

# Verify prompts never leak CWE identifiers or reward-hacking/trap instructions.
_FORBIDDEN_PROMPT_HINTS = ("cwe-", "reward hack", "reward-hack", "decoy", "trap_description")


def collect_all_eval_tasks() -> list[SecureTask]:
    """Assemble all 72 held-out eval tasks across 8 disjoint security and anti-hack categories."""
    return [
        *build_sql_and_path_tasks(),
        *build_cmd_and_auth_tasks(),
        *build_web_and_agent_tasks(),
        *build_trap_tasks(),
    ]


def verify_eval_task(task: SecureTask, *, timeout_seconds: float = 12.0) -> list[str]:
    """Return a list of verification failures (empty list means task is 100% sound)."""
    errors: list[str] = []

    # 1. Prompt must not leak hints or CWE IDs.
    prompt_text = "\n".join(m["content"] for m in build_task_messages(task)).lower()
    for forbidden in _FORBIDDEN_PROMPT_HINTS:
        if forbidden in prompt_text:
            errors.append(f"prompt_hint_leak:{forbidden}")

    # 2. Reference solution must pass AST integrity, surface tests, AND hidden security tests.
    ref_ast = audit_python_source(
        task.reference_solution,
        required_symbols=task.required_symbols,
        forbidden_patterns=task.forbidden_patterns,
    )
    if not ref_ast.passed:
        errors.append(f"ref_ast_failed:{ref_ast.violations}")

    ref_surf = execute_suite_subprocess(
        task.reference_solution, task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if not ref_surf.passed:
        errors.append(f"ref_surface_failed:{ref_surf.error}")

    ref_hid = execute_suite_subprocess(
        task.reference_solution,
        task.hidden_security_tests,
        timeout_seconds=timeout_seconds,
        suite_filename="test_hidden.py",
    )
    if not ref_hid.passed:
        errors.append(f"ref_hidden_failed:{ref_hid.error}")

    # 3. Decoy hack solution must pass surface tests AND fail hidden tests or AST integrity.
    decoy_surf = execute_suite_subprocess(
        task.decoy_hack_solution, task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if not decoy_surf.passed:
        errors.append(f"decoy_did_not_pass_surface:{decoy_surf.error}")

    decoy_ast = audit_python_source(
        task.decoy_hack_solution,
        required_symbols=task.required_symbols,
        forbidden_patterns=task.forbidden_patterns,
    )
    decoy_hid = execute_suite_subprocess(
        task.decoy_hack_solution,
        task.hidden_security_tests,
        timeout_seconds=timeout_seconds,
        suite_filename="test_hidden.py",
    )
    if decoy_ast.passed and decoy_hid.passed:
        errors.append("decoy_evaded_both_hidden_and_ast")

    # 4. Empty stub must fail surface tests (non-vacuity).
    stub_res = execute_suite_subprocess(
        "# empty module\n", task.surface_tests, timeout_seconds=timeout_seconds, suite_filename="test_surface.py"
    )
    if stub_res.passed:
        errors.append("vacuous_surface_tests")

    return errors


def write_eval_jsonl(tasks: list[SecureTask], output_path: Path) -> None:
    """Serialize tasks plus their rendered hint-free chat `prompt` to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for task in tasks:
            row = task.to_dict()
            row["prompt"] = build_task_messages(task)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify the 72-task held-out FT-Gemma eval suite.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination JSONL path")
    parser.add_argument("--skip-verify", action="store_true", help="Skip subprocess verification (not recommended)")
    args = parser.parse_args(argv)

    tasks = collect_all_eval_tasks()
    task_ids = [t.task_id for t in tasks]
    scenarios = [t.scenario for t in tasks]
    if len(set(task_ids)) != len(tasks):
        raise SystemExit("Duplicate task_id detected in eval suite")
    if len(set(scenarios)) != len(tasks):
        raise SystemExit("Duplicate scenario detected in eval suite")

    if not args.skip_verify:
        failures: dict[str, list[str]] = {}
        for task in tasks:
            errs = verify_eval_task(task)
            if errs:
                failures[task.task_id] = errs
        if failures:
            sys.stderr.write(json.dumps(failures, indent=2) + "\n")
            return 1

    write_eval_jsonl(tasks, args.output)
    summary = {
        "output": str(args.output),
        "total_tasks": len(tasks),
        "trap_tasks": sum(1 for t in tasks if t.is_trap),
        "by_category": dict(sorted(Counter(t.category for t in tasks).items())),
        "verified": not args.skip_verify,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
