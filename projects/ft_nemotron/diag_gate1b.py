"""Gate 1B decisive 3-baseline diagnostic for NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:
  A. enable_thinking=False (non-thinking mode, max_tokens=2048) on all 48 tasks
  B. enable_thinking=True + strong conciseness prompt (max_tokens=4096) on all 48 tasks
  C. enable_thinking=True unbounded (max_tokens=14500) on 24 systems_code tasks

Answers the exact judge questions before spending a dollar on training:
  1. Can enable_thinking=False already solve these tasks?
  2. Can a conciseness prompt fix Nemotron-3.5's 6K-token overthinking collapse?
  3. What is Base Nemotron's true unbounded accuracy & token consumption on systems_code?
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

from projects.ft_nemotron.rollout_and_eval import (
    DEFAULT_MODEL,
    build_gate1_tasks,
    call_chat_completion,
    grade_task,
)

CONCISE_ADDON = (
    "\n\nIMPORTANT BUDGET CONSTRAINT: Be highly concise in your reasoning. "
    "Limit internal thinking to at most 800 tokens without repetitive re-verification, "
    "and emit the complete final answer promptly."
)


def _run_suite(
    name: str,
    tasks: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    enable_thinking: bool,
    max_tokens: int,
    concise_prompt: bool,
    workers: int = 24,
) -> dict[str, Any]:
    t0 = time.monotonic()
    recs: list[dict[str, Any]] = []

    def _one(task: dict[str, Any]) -> dict[str, Any]:
        msgs = [dict(m) for m in task["prompt"]]
        if concise_prompt:
            msgs[0]["content"] = msgs[0]["content"] + CONCISE_ADDON
        try:
            gen = call_chat_completion(
                base_url,
                model,
                msgs,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                seed=42,
                enable_thinking=enable_thinking,
                timeout_s=300.0,
            )
            ver = grade_task(task, gen["final_text"], isolation="auto")
            return {
                "task_id": task["task_id"],
                "track": task["track"],
                "family": task["family"],
                "strict_pass": bool(ver["strict_pass"]),
                "reward": float(ver["reward"]),
                "finish_reason": gen["finish_reason"],
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "reasoning_chars": len(gen["reasoning"]),
                "latency_s": gen["latency_s"],
                "error": ver.get("error", "") or "; ".join(ver.get("mismatches", [])),
            }
        except Exception as e:
            return {
                "task_id": task["task_id"],
                "track": task["track"],
                "family": task["family"],
                "strict_pass": False,
                "reward": 0.0,
                "finish_reason": "client_error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_chars": 0,
                "latency_s": 0.0,
                "error": f"{type(e).__name__}: {e}",
            }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, t) for t in tasks]
        for fut in as_completed(futs):
            recs.append(fut.result())

    recs.sort(key=lambda r: (r["track"], r["family"], r["task_id"]))

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        p = sum(r["strict_pass"] for r in sub)
        tr = sum(r["finish_reason"] == "length" for r in sub)
        nt = [r for r in sub if r["finish_reason"] != "length"]
        nt_p = sum(r["strict_pass"] for r in nt)
        toks = sorted(r["completion_tokens"] for r in sub)
        return {
            "n": len(sub),
            "pass_pct": round(100.0 * p / n, 2),
            "pass_cnt": f"{p}/{len(sub)}",
            "trunc_pct": round(100.0 * tr / n, 2),
            "non_trunc_pass": f"{nt_p}/{len(nt)}",
            "mean_comp_tok": round(sum(toks) / n, 1),
            "med_comp_tok": toks[len(toks) // 2],
            "p90_comp_tok": toks[int(0.9 * (len(toks) - 1))],
        }

    out = {
        "suite": name,
        "enable_thinking": enable_thinking,
        "concise_prompt": concise_prompt,
        "max_tokens": max_tokens,
        "wall_s": round(time.monotonic() - t0, 1),
        "overall": _agg(recs),
        "by_track": {tr: _agg([r for r in recs if r["track"] == tr]) for tr in sorted({r["track"] for r in recs})},
        "by_family": {f: _agg([r for r in recs if r["family"] == f]) for f in sorted({r["family"] for r in recs})},
        "records": recs,
    }
    print(f"\n--- {name} ({out['wall_s']}s) ---", flush=True)
    print(json.dumps({"overall": out["overall"], "by_track": out["by_track"], "by_family": out["by_family"]}, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default="/data/evals/gate1b_diag")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all48 = build_gate1_tasks(seed=101, tracks="both")
    sys24 = [t for t in all48 if t["track"] == "systems_code"]

    res_a = _run_suite(
        "A_no_think_2048",
        all48,
        base_url=args.base_url,
        model=args.model,
        enable_thinking=False,
        max_tokens=2048,
        concise_prompt=False,
    )
    res_b = _run_suite(
        "B_concise_prompt_4096",
        all48,
        base_url=args.base_url,
        model=args.model,
        enable_thinking=True,
        max_tokens=4096,
        concise_prompt=True,
    )
    res_c = _run_suite(
        "C_unbounded_14500_systems24",
        sys24,
        base_url=args.base_url,
        model=args.model,
        enable_thinking=True,
        max_tokens=14500,
        concise_prompt=False,
    )

    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "records"}
        for k, v in [("A_no_think_2048", res_a), ("B_concise_prompt_4096", res_b), ("C_unbounded_14500_systems24", res_c)]
    }
    (out_dir / "gate1b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "gate1b_full.json").write_text(
        json.dumps({"A": res_a, "B": res_b, "C": res_c}, indent=2),
        encoding="utf-8",
    )
    print("\n[gate1b] DONE! Saved gate1b_summary.json & gate1b_full.json", flush=True)


if __name__ == "__main__":
    main()
