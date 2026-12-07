"""Rigorous multi-seed, multi-budget unseen evaluation harness for ft-nemotron.

Evaluates any served checkpoint across:
  1. mamba_lcr_eval_48 (48 unseen long-context tasks with disjoint regions/services/entities)
  2. systems_code_24   (24 100% ZERO-SHOT unseen hand-crafted RFC/SciCode/SQL tasks)
across multiple inference token budgets (e.g. 2048, 4096, 6144) and seeds (e.g. 101, 202, 303),
recording exact per-task pass/fail, truncation, token counts, reasoning lengths, and wall latency.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

from projects.ft_nemotron.datasets_builder import build_mamba_lcr_eval_48
from projects.ft_nemotron.mamba_lcr import verify_mamba_lcr
from projects.ft_nemotron.rollout_and_eval import DEFAULT_MODEL, call_chat_completion
from projects.ft_nemotron.systems_code import build_systems_code_pilot_24, verify_systems_code


def _normalize_base_url(url: str) -> str:
    u = (url or "http://127.0.0.1:8000/v1").strip().rstrip("/")
    return u if u.endswith("/v1") else f"{u}/v1"


def _assert_endpoint_ready(base_url: str, timeout_s: float = 10.0) -> None:
    """Fail fast with an actionable error if the vLLM endpoint is unreachable."""
    models_url = f"{_normalize_base_url(base_url)}/models"
    try:
        with urllib.request.urlopen(models_url, timeout=timeout_s) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} from {models_url}")
    except Exception as exc:
        raise RuntimeError(
            f"vLLM endpoint unreachable at {models_url} ({type(exc).__name__}: {exc}). "
            "Start vLLM via `bash projects/ft_nemotron/run_eval.sh` or set VLLM_SERVER_URL."
        ) from exc


def run_eval_suite(
    arm_name: str,
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    budgets: list[int],
    seeds: list[int],
    temperature: float = 0.6,
    top_p: float = 0.95,
    workers: int = 24,
    enable_thinking: bool = True,
    isolation: str = "auto",
) -> dict[str, Any]:
    base_url = _normalize_base_url(base_url)
    _assert_endpoint_ready(base_url)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_lcr = build_mamba_lcr_eval_48(seed=9001)
    eval_sys = build_systems_code_pilot_24()
    all_tasks = eval_lcr + eval_sys  # 72 unseen tasks total!

    all_budget_summaries: dict[str, Any] = {}
    for budget in budgets:
        t0 = time.monotonic()
        jobs = [(t, s) for s in seeds for t in all_tasks]
        print(
            f"[eval:{arm_name}] budget={budget} seeds={seeds} -> {len(jobs)} eval calls "
            f"(48 unseen mamba_lcr + 24 zero-shot systems_code)",
            flush=True,
        )
        recs: list[dict[str, Any]] = []

        def _one(task: dict[str, Any], sd: int) -> dict[str, Any]:
            try:
                gen = call_chat_completion(
                    base_url,
                    model,
                    task["prompt"],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=budget,
                    seed=sd,
                    enable_thinking=enable_thinking,
                    timeout_s=240.0,
                )
                ver = (
                    verify_mamba_lcr(task, gen["final_text"])
                    if task["track"] == "mamba_lcr"
                    else verify_systems_code(task, gen["final_text"], isolation=isolation)
                )
                return {
                    "arm": arm_name,
                    "budget": budget,
                    "seed": sd,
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
                    "arm": arm_name,
                    "budget": budget,
                    "seed": sd,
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

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, t, s) for t, s in jobs]
            for fut in as_completed(futs):
                recs.append(fut.result())
                done += 1
                if done % 36 == 0 or done == len(jobs):
                    p = sum(r["strict_pass"] for r in recs)
                    tr = sum(r["finish_reason"] == "length" for r in recs)
                    print(
                        f"[eval:{arm_name}@{budget}] {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s) | "
                        f"pass={p}/{done} ({100*p/done:.1f}%) | trunc={tr}/{done}",
                        flush=True,
                    )

        recs.sort(key=lambda r: (r["seed"], r["track"], r["family"], r["task_id"]))
        jsonl_path = out_dir / f"{arm_name}__b{budget}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = max(1, len(sub))
            p = sum(r["strict_pass"] for r in sub)
            tr = sum(r["finish_reason"] == "length" for r in sub)
            nt = [r for r in sub if r["finish_reason"] != "length"]
            nt_p = sum(r["strict_pass"] for r in nt)
            toks = sorted(r["completion_tokens"] for r in sub)
            lats = sorted(r["latency_s"] for r in sub)
            by_seed = {}
            for s in seeds:
                ss = [r for r in sub if r["seed"] == s]
                by_seed[str(s)] = round(100.0 * sum(r["strict_pass"] for r in ss) / max(1, len(ss)), 2)
            return {
                "n_trials": len(sub),
                "pass_pct": round(100.0 * p / n, 2),
                "pass_cnt": f"{p}/{len(sub)}",
                "trunc_pct": round(100.0 * tr / n, 2),
                "non_trunc_pass_pct": round(100.0 * nt_p / max(1, len(nt)), 2),
                "mean_comp_tok": round(sum(toks) / n, 1),
                "med_comp_tok": toks[len(toks) // 2],
                "mean_latency_s": round(sum(lats) / n, 2),
                "by_seed": by_seed,
            }

        bsum = {
            "arm": arm_name,
            "budget": budget,
            "seeds": seeds,
            "wall_s": round(time.monotonic() - t0, 1),
            "overall_72": _agg(recs),
            "by_track": {tr: _agg([r for r in recs if r["track"] == tr]) for tr in sorted({r["track"] for r in recs})},
            "by_family": {fam: _agg([r for r in recs if r["family"] == fam]) for fam in sorted({r["family"] for r in recs})},
        }
        all_budget_summaries[str(budget)] = bsum
        print(f"\n=== EVAL {arm_name} @ {budget} tok ({bsum['wall_s']}s) ===", flush=True)
        print(json.dumps({"overall_72": bsum["overall_72"], "by_track": bsum["by_track"], "by_family": bsum["by_family"]}, indent=2), flush=True)

    summary_path = out_dir / f"{arm_name}__summary.json"
    summary_path.write_text(json.dumps(all_budget_summaries, indent=2), encoding="utf-8")
    return all_budget_summaries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budgets", default="2048,4096,6144")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--isolation", choices=["auto", "bwrap", "none"], default=os.environ.get("FT_NEMOTRON_ISOLATION", "auto"))
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_eval_suite(
        args.arm,
        Path(args.out_dir),
        base_url=args.base_url,
        model=args.model,
        budgets=budgets,
        seeds=seeds,
        temperature=args.temperature,
        workers=args.workers,
        enable_thinking=not args.no_thinking,
        isolation=args.isolation,
    )


if __name__ == "__main__":
    main()
