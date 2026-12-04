"""Compute paired bootstrap 95% CIs (B=10,000) and two-sided paired permutation p-values for ft-gpt-oss."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_records(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _by_task(records: list[dict[str, Any]], split_filter: set[str]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["split"] in split_filter:
            grouped[r["id"]].append(r)
    return grouped


def _bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean, lo, hi


def _paired_test(
    a_map: dict[str, float], b_map: dict[str, float], n_boot: int = 10000, seed: int = 2026
) -> dict[str, Any]:
    ids = sorted(set(a_map) & set(b_map))
    diffs = [b_map[i] - a_map[i] for i in ids]
    n = len(diffs)
    obs = sum(diffs) / n
    rng = random.Random(seed)
    # Paired bootstrap CI of difference
    boots = []
    for _ in range(n_boot):
        boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    # Exact Monte-Carlo two-sided paired sign-flip permutation p-value
    ge = 0
    for _ in range(n_boot):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
        if abs(s) >= abs(obs) - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_boot + 1)
    return {
        "n_tasks": n,
        "a_mean": round(sum(a_map[i] for i in ids) / n, 6),
        "b_mean": round(sum(b_map[i] for i in ids) / n, 6),
        "delta": round(obs, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_value": round(p_val, 6),
    }


def _task_metric_maps(records: list[dict[str, Any]], split_filter: set[str]) -> dict[str, dict[str, float]]:
    grouped = _by_task(records, split_filter)
    acc = {tid: sum(1.0 for x in items if x["passed"]) / len(items) for tid, items in grouped.items()}
    atok = {tid: sum(float(x["analysis_tokens"]) for x in items) / len(items) for tid, items in grouped.items()}
    ttok = {tid: sum(float(x["total_tokens"]) for x in items) / len(items) for tid, items in grouped.items()}
    trunc = {tid: sum(1.0 for x in items if x["truncated"]) / len(items) for tid, items in grouped.items()}
    return {"accuracy": acc, "analysis_tokens": atok, "total_tokens": ttok, "truncation": trunc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    # Load every *.jsonl file keyed by stem (e.g. base__medium, arm_a_r2__medium, arm_b_r3__medium)
    runs: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("*.jsonl")):
        runs[p.stem] = _load_records(p)

    splits = {
        "dev120": {"dev"},
        "fresh80": {"fresh_unseen"},
        "combined200": {"dev", "fresh_unseen"},
        "ood120": {"ood_retention"},
    }

    report: dict[str, Any] = {"n_boot": args.n_boot, "checkpoints": {}, "comparisons": {}}

    for name, recs in runs.items():
        report["checkpoints"][name] = {}
        for sp_name, sp_set in splits.items():
            maps = _task_metric_maps(recs, sp_set)
            if not maps["accuracy"]:
                continue
            acc_m, acc_lo, acc_hi = _bootstrap_ci(list(maps["accuracy"].values()), args.n_boot)
            tok_m, tok_lo, tok_hi = _bootstrap_ci(list(maps["analysis_tokens"].values()), args.n_boot)
            tot_m, tot_lo, tot_hi = _bootstrap_ci(list(maps["total_tokens"].values()), args.n_boot)
            tr_m, tr_lo, tr_hi = _bootstrap_ci(list(maps["truncation"].values()), args.n_boot)
            raw_sub = [r for r in recs if r["split"] in sp_set]
            dom_stats = {}
            for dom in sorted({r["domain"] for r in raw_sub}):
                dsub = [r for r in raw_sub if r["domain"] == dom]
                dom_stats[dom] = {
                    "n_rollouts": len(dsub),
                    "accuracy": round(sum(1 for x in dsub if x["passed"]) / len(dsub), 4),
                    "mean_analysis_tokens": round(statistics.mean(x["analysis_tokens"] for x in dsub), 1),
                    "median_analysis_tokens": round(statistics.median(x["analysis_tokens"] for x in dsub), 1),
                    "truncation": round(sum(1 for x in dsub if x["truncated"]) / len(dsub), 4),
                }
            report["checkpoints"][name][sp_name] = {
                "n_tasks": len(maps["accuracy"]),
                "n_rollouts": len(raw_sub),
                "accuracy": {"mean": round(acc_m, 4), "ci95": [round(acc_lo, 4), round(acc_hi, 4)]},
                "analysis_tokens": {
                    "mean": round(tok_m, 1),
                    "ci95": [round(tok_lo, 1), round(tok_hi, 1)],
                    "median": round(statistics.median(r["analysis_tokens"] for r in raw_sub), 1),
                },
                "total_tokens": {"mean": round(tot_m, 1), "ci95": [round(tot_lo, 1), round(tot_hi, 1)]},
                "truncation": {"mean": round(tr_m, 4), "ci95": [round(tr_lo, 4), round(tr_hi, 4)]},
                "by_domain": dom_stats,
            }

    # Key causal pairwise comparisons
    pairs = [
        ("base__medium", "arm_a_r2__medium"),
        ("base__medium", "arm_b_r2__medium"),
        ("base__medium", "arm_b_r3__medium"),
        ("arm_a_r2__medium", "arm_b_r2__medium"),
        ("arm_a_r2__medium", "arm_b_r3__medium"),
        ("base__low", "arm_b_r3__low"),
        ("base__medium", "arm_b_r3__low"),
        ("base__high_2048", "arm_b_r3__medium"),
        ("base__high_4096", "arm_b_r3__medium"),
        ("base__high_2048", "arm_b_r3__high_2048"),
    ]
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        key = f"{b}__vs__{a}"
        report["comparisons"][key] = {}
        for sp_name, sp_set in splits.items():
            ma = _task_metric_maps(runs[a], sp_set)
            mb = _task_metric_maps(runs[b], sp_set)
            if not ma["accuracy"] or not mb["accuracy"]:
                continue
            report["comparisons"][key][sp_name] = {
                metric: _paired_test(ma[metric], mb[metric], args.n_boot)
                for metric in ("accuracy", "analysis_tokens", "total_tokens", "truncation")
            }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote bootstrap report ({len(runs)} runs, {len(report['comparisons'])} pairs) -> {out_path}")


if __name__ == "__main__":
    main()
