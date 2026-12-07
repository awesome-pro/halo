"""Exact paired statistical testing for ft-nemotron:
  1. Primary: exact two-sided task-level paired sign-flip permutation p-value (`p_task_exact`),
     computed via exact integer dynamic programming over per-task seed-sum differences
     (treats each unique task as one independent cluster, avoiding correlated multi-seed inflation).
  2. Secondary: 10,000-resample task-clustered paired bootstrap 95% CI (`boot_ci95_pp`) and
     trial-level exact McNemar binomial p-value (`p_mcnemar`, identical to `p_task_exact`
     on single-seed suites like 340-item GenCap).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value via exact binomial sum."""
    n = b + c
    if n == 0:
        return 1.0
    k_min = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k_min + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def exact_task_sign_flip_p(task_diffs: list[int]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over independent integer task diffs.

    Each entry `d_i = sum_seed(pass_B - pass_A)` is an integer in `[-S, +S]`.
    Zero-diff tasks contribute symmetrically under sign flips and cancel out of the tail probability.
    Uses exact integer DP (`O(m * sum(|d_i|))`), zero Monte Carlo error.
    """
    nz = [abs(d) for d in task_diffs if d != 0]
    if not nz:
        return 1.0
    obs = abs(sum(task_diffs))
    dp: dict[int, int] = {0: 1}
    for v in nz:
        nxt: dict[int, int] = defaultdict(int)
        for s, cnt in dp.items():
            nxt[s + v] += cnt
            nxt[s - v] += cnt
        dp = nxt
    total = 1 << len(nz)
    extreme = sum(cnt for s, cnt in dp.items() if abs(s) >= obs)
    return min(1.0, extreme / total)


def paired_comparison(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    key_fn=lambda r: (r["seed"], r["task_id"]),
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare arm B (treatment) against arm A (baseline) on exact paired trials & task clusters."""
    map_a = {key_fn(r): r for r in rows_a}
    map_b = {key_fn(r): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"n_paired": 0, "n_tasks": 0, "delta_pp": 0.0, "p_task_exact": 1.0, "p_mcnemar": 1.0}

    pa = [1 if map_a[k]["strict_pass"] else 0 for k in common]
    pb = [1 if map_b[k]["strict_pass"] else 0 for k in common]
    n = len(common)
    b_imp = sum(1 for x, y in zip(pa, pb) if x == 0 and y == 1)
    c_reg = sum(1 for x, y in zip(pa, pb) if x == 1 and y == 0)
    rate_a = sum(pa) / n
    rate_b = sum(pb) / n
    delta = rate_b - rate_a

    # Group by independent task_id for exact task-level sign-flip p-value & cluster bootstrap 95% CI
    by_task: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for k, x, y in zip(common, pa, pb):
        tid = k[1] if isinstance(k, tuple) and len(k) > 1 else str(k)
        by_task[tid].append((x, y))
    tids = sorted(by_task)
    task_diffs = [sum(y - x for x, y in by_task[tid]) for tid in tids]
    tasks_improved = sum(1 for d in task_diffs if d > 0)
    tasks_regressed = sum(1 for d in task_diffs if d < 0)
    p_task = exact_task_sign_flip_p(task_diffs)

    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sa = sb = cnt = 0
        for _ in range(len(tids)):
            pairs = by_task[tids[rng.randrange(len(tids))]]
            for x, y in pairs:
                sa += x
                sb += y
                cnt += 1
        deltas.append((sb - sa) / cnt)
    deltas.sort()
    ci_lo = deltas[int(0.025 * n_boot)]
    ci_hi = deltas[int(0.975 * n_boot)]

    tok_a = sum(map_a[k]["completion_tokens"] for k in common) / n
    tok_b = sum(map_b[k]["completion_tokens"] for k in common) / n
    lat_a = sum(map_a[k].get("latency_s", 0.0) for k in common) / n
    lat_b = sum(map_b[k].get("latency_s", 0.0) for k in common) / n

    return {
        "n_paired": n,
        "n_tasks": len(tids),
        "rate_a_pct": round(100.0 * rate_a, 2),
        "rate_b_pct": round(100.0 * rate_b, 2),
        "delta_pp": round(100.0 * delta, 2),
        "boot_ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "tasks_improved": tasks_improved,
        "tasks_regressed": tasks_regressed,
        "p_task_exact": p_task,
        "mcnemar_b_improved": b_imp,
        "mcnemar_c_regressed": c_reg,
        "p_mcnemar": exact_mcnemar_p(b_imp, c_reg),
        "tok_a": round(tok_a, 1),
        "tok_b": round(tok_b, 1),
        "tok_compression_x": round(tok_a / max(1.0, tok_b), 2),
        "lat_a_s": round(lat_a, 2),
        "lat_b_s": round(lat_b, 2),
        "speedup_x": round(lat_a / max(0.01, lat_b), 2),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_full_stats_report(eval_dir: Path, gencap_dir: Path, shipped_arm: str) -> dict[str, Any]:
    arms = ["base", "base_no_think", "arm_a_pure_grpo", "arm_b_sft", "arm_b2_sft", shipped_arm]
    report: dict[str, Any] = {
        "shipped_arm": shipped_arm,
        "primary_p_method": "exact_two_sided_task_level_paired_sign_flip_permutation",
        "comparisons": {},
        "gencap_comparisons": {},
    }

    for budget in (2048, 4096, 6144):
        ship_p = eval_dir / f"{shipped_arm}__b{budget}.jsonl"
        if not ship_p.is_file():
            continue
        ship_rows = load_jsonl(ship_p)
        b_comp: dict[str, Any] = {}
        for ref in arms:
            if ref == shipped_arm:
                continue
            ref_p = eval_dir / f"{ref}__b{budget}.jsonl"
            if not ref_p.is_file():
                continue
            ref_rows = load_jsonl(ref_p)
            b_comp[f"{shipped_arm}_vs_{ref}"] = {
                "overall_72": paired_comparison(ref_rows, ship_rows),
                "mamba_lcr_48": paired_comparison(
                    [r for r in ref_rows if r["track"] == "mamba_lcr"],
                    [r for r in ship_rows if r["track"] == "mamba_lcr"],
                ),
                "systems_code_24": paired_comparison(
                    [r for r in ref_rows if r["track"] == "systems_code"],
                    [r for r in ship_rows if r["track"] == "systems_code"],
                ),
            }
        report["comparisons"][str(budget)] = b_comp

    # GenCap paired comparisons (single-seed: 1 trial per independent task, so p_task_exact == p_mcnemar)
    ship_gc = gencap_dir / f"gencap_{shipped_arm}__b2048.jsonl"
    base_gc = gencap_dir / "gencap_base__b2048.jsonl"
    if ship_gc.is_file() and base_gc.is_file():
        s_rows = load_jsonl(ship_gc)
        b_rows = load_jsonl(base_gc)
        kfn = lambda r: r["id"]
        report["gencap_comparisons"]["overall_340"] = paired_comparison(b_rows, s_rows, key_fn=kfn)
        for p in ("gsm8k", "mmlu", "humaneval", "ifeval"):
            report["gencap_comparisons"][p] = paired_comparison(
                [r for r in b_rows if r["pillar"] == p],
                [r for r in s_rows if r["pillar"] == p],
                key_fn=kfn,
            )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--gencap-dir", required=True)
    ap.add_argument("--shipped-arm", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = build_full_stats_report(Path(args.eval_dir), Path(args.gencap_dir), args.shipped_arm)
    Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Wrote stats report to {args.out}")


if __name__ == "__main__":
    main()
