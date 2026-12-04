"""Deterministic zero-API-key verifier and reward engine for HarmonyBench-Verify."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYSTEM_INSTRUCTIONS = (
    "You are a precise, concise engineering and analytical reasoning assistant. "
    "Reason cleanly and efficiently in your analysis channel without repeating calculations, "
    "and follow the requested output format exactly in your final response."
)


@dataclass
class VerifyResult:
    passed: bool
    reason: str
    format_valid: bool


def _extract_fenced_block(text: str, lang: str) -> str | None:
    if not text:
        return None
    pattern = rf"```{lang}\s*(.*?)```"
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```(?:\w*)\s*(.*?)```", text, flags=re.DOTALL)
    if generic:
        return generic[-1].strip()
    return None


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    candidates: list[str] = []
    fenced = _extract_fenced_block(text, "json")
    if fenced:
        candidates.append(fenced)
    candidates.append(text.strip())
    # Also try locating the outermost {...}
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _extract_boxed(text: str) -> str | None:
    if not text:
        return None
    # Support nested braces in \boxed{...}
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-2 + 1e-6
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k]) for k in a)
    return a == b


def _verify_sql(vdata: dict[str, Any], final_text: str) -> VerifyResult:
    sql = _extract_fenced_block(final_text, "sql")
    if not sql:
        # Fallback if model emitted raw SELECT/WITH
        stripped = (final_text or "").strip()
        if re.match(r"^(WITH|SELECT)\b", stripped, flags=re.IGNORECASE):
            sql = stripped
    if not sql:
        return VerifyResult(False, "no_sql_extracted", False)

    # Disallow write statements; enforce single read-only query
    if re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|PRAGMA)\b", sql, flags=re.IGNORECASE):
        return VerifyResult(False, "disallowed_sql_mutation", False)

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(vdata["setup_sql"])
        conn.execute("PRAGMA query_only = ON;")
        cur = conn.execute(sql)
        cols = [d[0].lower() for d in (cur.description or [])]
        rows = cur.fetchall()
    except Exception as exc:
        return VerifyResult(False, f"sql_exec_error:{type(exc).__name__}", False)
    finally:
        conn.close()

    exp_cols = [c.lower() for c in vdata["expected_cols"]]
    exp_rows = [tuple(r) for r in vdata["expected_rows"]]
    if cols != exp_cols:
        return VerifyResult(False, f"col_mismatch:{cols}!={exp_cols}", True)
    if len(rows) != len(exp_rows):
        return VerifyResult(False, f"row_count_mismatch:{len(rows)}!={len(exp_rows)}", True)
    for got_r, exp_r in zip(rows, exp_rows):
        if len(got_r) != len(exp_r):
            return VerifyResult(False, "row_width_mismatch", True)
        for gv, ev in zip(got_r, exp_r):
            if not _values_equal(gv, ev):
                return VerifyResult(False, f"cell_mismatch:{gv}!={ev}", True)
    return VerifyResult(True, "ok", True)


def _verify_json_policy(vdata: dict[str, Any], final_text: str) -> VerifyResult:
    obj = _extract_json_obj(final_text)
    if obj is None:
        return VerifyResult(False, "no_json_extracted", False)
    exp = vdata["expected_json"]
    if set(obj.keys()) != set(exp.keys()):
        return VerifyResult(False, f"key_mismatch:{sorted(obj.keys())}!={sorted(exp.keys())}", False)
    for k, ev in exp.items():
        if not _values_equal(obj[k], ev):
            return VerifyResult(False, f"field_mismatch:{k}", True)
    return VerifyResult(True, "ok", True)


def _verify_py_algo(vdata: dict[str, Any], final_text: str) -> VerifyResult:
    code = _extract_fenced_block(final_text, "python")
    if not code:
        code = _extract_fenced_block(final_text, "py")
    if not code:
        return VerifyResult(False, "no_python_extracted", False)
    # Block obvious unsafe imports
    if re.search(r"\b(subprocess|os\.system|socket|urllib|requests|shutil|open\s*\()", code):
        return VerifyResult(False, "disallowed_python_api", False)

    runner_src = code + "\n\n" + vdata["test_script"] + "\nprint('__PASS__')\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_sol.py"
        p.write_text(runner_src)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(p)],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(False, "python_timeout", True)
        if proc.returncode == 0 and "__PASS__" in proc.stdout:
            return VerifyResult(True, "ok", True)
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tag = err[-1][:80] if err else f"rc={proc.returncode}"
        return VerifyResult(False, f"python_fail:{tag}", True)


def _verify_or_constraints(vdata: dict[str, Any], final_text: str) -> VerifyResult:
    obj = _extract_json_obj(final_text)
    if obj is None:
        return VerifyResult(False, "no_json_extracted", False)
    kind = vdata["kind"]

    if kind == "constrained_routing":
        if "min_cost" not in obj or "path" not in obj or not isinstance(obj["path"], list):
            return VerifyResult(False, "bad_schema", False)
        path = obj["path"]
        if len(path) < 2 or path[0] != vdata["src"] or path[-1] != vdata["dst"]:
            return VerifyResult(False, "bad_endpoints", True)
        if len(set(path)) != len(path):
            return VerifyResult(False, "non_simple_path", True)
        if vdata["waypoint"] not in path:
            return VerifyResult(False, "missed_waypoint", True)
        emap = {(e["u"], e["v"]): (e["cost"], e["cap"]) for e in vdata["edges"]}
        total = 0
        for a, b in zip(path, path[1:]):
            if (a, b) not in emap:
                return VerifyResult(False, "invalid_edge", True)
            cost, cap = emap[(a, b)]
            if cap < vdata["min_cap"]:
                return VerifyResult(False, "cap_violation", True)
            total += cost
        if obj["min_cost"] != total:
            return VerifyResult(False, "reported_cost_mismatch", True)
        if total != vdata["optimal_cost"]:
            return VerifyResult(False, f"suboptimal:{total}!={vdata['optimal_cost']}", True)
        return VerifyResult(True, "ok", True)

    if kind == "quota_knapsack":
        if "max_value" not in obj or "selected" not in obj or not isinstance(obj["selected"], list):
            return VerifyResult(False, "bad_schema", False)
        sel = obj["selected"]
        if len(set(sel)) != len(sel):
            return VerifyResult(False, "duplicate_item", True)
        imap = {it["id"]: it for it in vdata["items"]}
        if any(s not in imap for s in sel):
            return VerifyResult(False, "unknown_item", True)
        sel_set = set(sel)
        for a, b in vdata["excl"]:
            if a in sel_set and b in sel_set:
                return VerifyResult(False, "mutual_exclusion_violation", True)
        w = sum(imap[s]["weight"] for s in sel)
        v = sum(imap[s]["value"] for s in sel)
        cats = {imap[s]["cat"] for s in sel}
        if w > vdata["budget"]:
            return VerifyResult(False, "over_budget", True)
        if cats != {"A", "B", "C"}:
            return VerifyResult(False, "missing_category_quota", True)
        if obj["max_value"] != v:
            return VerifyResult(False, "reported_value_mismatch", True)
        if v != vdata["optimal_value"]:
            return VerifyResult(False, f"suboptimal:{v}!={vdata['optimal_value']}", True)
        return VerifyResult(True, "ok", True)

    if kind == "fresh_shift_rostering":
        if "min_cost" not in obj or "assignment" not in obj or not isinstance(obj["assignment"], dict):
            return VerifyResult(False, "bad_schema", False)
        spec = vdata["spec"]
        shifts = spec["shifts"]
        wmap = {w["id"]: w for w in spec["workers"]}
        assign = obj["assignment"]
        if set(assign.keys()) != set(shifts):
            return VerifyResult(False, "shift_keys_mismatch", True)
        cnt = {w: 0 for w in wmap}
        total = 0
        prev_w = None
        for s in shifts:
            w = assign[s]
            if w not in wmap:
                return VerifyResult(False, "unknown_worker", True)
            if s not in wmap[w]["qualified_shifts"]:
                return VerifyResult(False, "unqualified_worker", True)
            if w == prev_w:
                return VerifyResult(False, "consecutive_shifts_violation", True)
            cnt[w] += 1
            if cnt[w] > wmap[w]["max_shifts"]:
                return VerifyResult(False, "max_shifts_violation", True)
            total += wmap[w]["cost_per_shift"][s]
            prev_w = w
        if obj["min_cost"] != total:
            return VerifyResult(False, "reported_cost_mismatch", True)
        if total != vdata["optimal_cost"]:
            return VerifyResult(False, f"suboptimal:{total}!={vdata['optimal_cost']}", True)
        return VerifyResult(True, "ok", True)

    return VerifyResult(False, f"unknown_or_kind:{kind}", False)


def _verify_ood_retention(vdata: dict[str, Any], final_text: str) -> VerifyResult:
    got = _extract_boxed(final_text)
    if got is None:
        return VerifyResult(False, "no_boxed_extracted", False)
    exp = str(vdata["expected_boxed"]).strip()
    got_clean = got.replace(",", "").replace("$", "").replace("%", "").strip()
    if got_clean == exp:
        return VerifyResult(True, "ok", True)
    try:
        if abs(float(got_clean) - float(exp)) < 1e-6:
            return VerifyResult(True, "ok", True)
    except Exception:
        pass
    return VerifyResult(False, f"boxed_mismatch:{got_clean}!={exp}", True)


def verify_completion(task: dict[str, Any], final_text: str) -> VerifyResult:
    """Deterministically verify a completion's final-channel text against the task specification."""
    if not final_text or not final_text.strip():
        return VerifyResult(False, "empty_final_channel", False)
    domain = task["domain"]
    vdata = task["verifier_data"]
    if domain == "sql_analytics":
        return _verify_sql(vdata, final_text)
    if domain == "json_policy":
        return _verify_json_policy(vdata, final_text)
    if domain == "py_algo":
        return _verify_py_algo(vdata, final_text)
    if domain == "or_constraints":
        return _verify_or_constraints(vdata, final_text)
    if domain == "ood_retention":
        return _verify_ood_retention(vdata, final_text)
    raise ValueError(f"Unknown domain: {domain}")


# =============================================================================
# REWARD FUNCTIONS FOR CONTROLLED 2-ARM CAUSAL EXPERIMENT
# =============================================================================

def score_group_arm_a(verify_results: list[VerifyResult]) -> list[float]:
    """Arm A (Accuracy-Only GRPO baseline): pure binary correctness reward (1.0 pass, 0.0 fail)."""
    return [1.0 if r.passed else 0.0 for r in verify_results]


def score_group_arm_b(
    verify_results: list[VerifyResult],
    analysis_tokens: list[int],
    *,
    pass_floor: float = 0.65,
    conciseness_weight: float = 0.35,
    target_soft_tokens: int = 260,
    decay_scale: float = 650.0,
) -> list[float]:
    """Arm B (Adaptive Concise-Reasoning GRPO): strict accuracy dominance + blended conciseness.

    - Failing rollouts ALWAYS score 0.0 (never rewards short wrong answers).
    - Passing rollouts score in [pass_floor, 1.0], strictly beating every failure by >= +0.65.
    - Conciseness blends (a) group-relative rank/spread within the prompt's passing subset so even
      8/8-passing easy/medium prompts retain a clean gradient toward shorter reasoning, and (b) a
      smooth exponential anchor past ``target_soft_tokens`` so hard prompts with 1 passing rollout
      still prefer clean non-looping reasoning.
    """
    pass_lens = [tok for r, tok in zip(verify_results, analysis_tokens) if r.passed]
    l_min = min(pass_lens) if pass_lens else 0
    l_max = max(pass_lens) if pass_lens else 0
    spread = max(l_max - l_min, 160)

    rewards: list[float] = []
    for r, tok in zip(verify_results, analysis_tokens):
        if not r.passed:
            rewards.append(0.0)
            continue
        rel_score = max(0.0, min(1.0, 1.0 - (tok - l_min) / spread)) if len(pass_lens) >= 2 else 0.5
        abs_score = math.exp(-max(0, tok - target_soft_tokens) / decay_scale)
        blended = 0.60 * rel_score + 0.40 * abs_score
        rewards.append(round(pass_floor + conciseness_weight * blended, 6))
    return rewards
