"""Unified single-load vLLM evaluator across bundled HarmonyBench-Verify splits and custom `--eval-data` JSONL files.

Zero external API keys required. Evaluates a checkpoint across all splits (or custom judge-supplied JSONL
datasets via ``--eval-data``) in a single vLLM load so reproduction takes <4 minutes on 1x B200/H200.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from projects.ft_gpt_oss.harmony_parse import parse_harmony_output  # noqa: E402
from projects.ft_gpt_oss.verifier import SYSTEM_INSTRUCTIONS, verify_completion  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SPLITS = "dev,fresh_unseen,ood_retention"
REQUIRED_TASK_KEYS = ("id", "domain", "prompt", "verifier_data")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified single-load vLLM evaluator for HarmonyBench-Verify and custom JSONL task suites."
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--splits",
        default=None,
        help=(
            f"Comma-separated built-in splits from DATA_DIR (default: {DEFAULT_SPLITS} when --eval-data is omitted). "
            "When combined with --eval-data, evaluates both the listed built-in splits and the custom JSONL files."
        ),
    )
    ap.add_argument(
        "--eval-data",
        action="append",
        default=None,
        help=(
            "Optional path(s) to custom JSONL task file(s) in the same schema (repeatable or comma-separated; "
            "split name uses file stem). Replaces bundled splits unless --splits is also explicitly set."
        ),
    )
    ap.add_argument(
        "--efforts",
        default="medium,low",
        help="Comma-separated efforts; supports effort@max_tokens e.g. high@4096",
    )
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--default-max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--template", default=str(ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"))
    ap.add_argument("--out-dir", required=True)
    return ap


def parse_effort_specs(efforts_arg: str, default_max_tokens: int) -> list[tuple[str, int, str]]:
    effort_specs: list[tuple[str, int, str]] = []
    for raw in efforts_arg.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if "@" in raw:
            ef, mt = raw.split("@", 1)
            effort_specs.append((ef.strip(), int(mt), f"{ef.strip()}_{int(mt)}"))
        else:
            effort_specs.append((raw, default_max_tokens, raw))
    return effort_specs


def resolve_eval_sources(
    splits_arg: str | None,
    eval_data_args: list[str] | None,
    *,
    data_dir: Path = DATA_DIR,
) -> list[tuple[str, Path]]:
    """Resolve ordered ``(split_name, jsonl_path)`` pairs from ``--splits`` and ``--eval-data``."""
    raw_custom: list[str] = []
    for entry in eval_data_args or []:
        for piece in entry.split(","):
            piece = piece.strip()
            if piece:
                raw_custom.append(piece)

    if splits_arg is not None:
        builtin_splits = [s.strip() for s in splits_arg.split(",") if s.strip()]
    elif raw_custom:
        builtin_splits = []
    else:
        builtin_splits = [s.strip() for s in DEFAULT_SPLITS.split(",") if s.strip()]

    sources: list[tuple[str, Path]] = []
    seen_names: set[str] = set()

    for sp_name in builtin_splits:
        path = data_dir / f"{sp_name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Built-in split file not found: {path}")
        if sp_name in seen_names:
            continue
        seen_names.add(sp_name)
        sources.append((sp_name, path))

    for raw_path in raw_custom:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Custom --eval-data file not found: {path}")
        base_name = path.stem or "custom"
        sp_name = base_name
        if sp_name in seen_names:
            suffix = 2
            while f"{base_name}_{suffix}" in seen_names:
                suffix += 1
            sp_name = f"{base_name}_{suffix}"
        seen_names.add(sp_name)
        sources.append((sp_name, path))

    if not sources:
        raise ValueError("No evaluation splits or --eval-data files specified.")
    return sources


def load_eval_tasks(sources: list[tuple[str, Path]]) -> tuple[list[str], list[tuple[str, dict[str, Any]]]]:
    """Load and validate all evaluation tasks from resolved ``(split_name, path)`` sources."""
    split_names: list[str] = []
    all_tasks: list[tuple[str, dict[str, Any]]] = []
    for sp_name, path in sources:
        rows = _load_jsonl(path)
        if not rows:
            raise ValueError(f"Eval dataset contains no tasks: {path}")
        for idx, task in enumerate(rows):
            if not isinstance(task, dict):
                raise ValueError(f"Task #{idx} in {path} must be a JSON object.")
            missing = [k for k in REQUIRED_TASK_KEYS if k not in task]
            if missing:
                raise ValueError(f"Task #{idx} in {path} missing required keys: {missing}")
            all_tasks.append((sp_name, task))
        split_names.append(sp_name)
    return split_names, all_tasks


def _percentile(vals: list[int | float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _summarize(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    n = len(records)
    n_pass = sum(1 for r in records if r["passed"])
    n_trunc = sum(1 for r in records if r["truncated"])
    n_nofinal = sum(1 for r in records if not r["has_final"])
    a_toks = [r["analysis_tokens"] for r in records]
    t_toks = [r["total_tokens"] for r in records]
    pass_a = [r["analysis_tokens"] for r in records if r["passed"]]
    by_dom: dict[str, Any] = {}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        buckets[r["domain"]].append(r)
    for dom, items in sorted(buckets.items()):
        dp = sum(1 for x in items if x["passed"])
        da = [x["analysis_tokens"] for x in items]
        dt = [x["total_tokens"] for x in items]
        by_dom[dom] = {
            "n": len(items),
            "passed": dp,
            "accuracy": round(dp / len(items), 4),
            "mean_analysis_tokens": round(statistics.mean(da), 1),
            "median_analysis_tokens": round(statistics.median(da), 1),
            "mean_total_tokens": round(statistics.mean(dt), 1),
            "truncation_rate": round(sum(1 for x in items if x["truncated"]) / len(items), 4),
        }
    return {
        "n": n,
        "passed": n_pass,
        "accuracy": round(n_pass / max(1, n), 4),
        "mean_analysis_tokens": round(statistics.mean(a_toks), 1) if a_toks else 0.0,
        "median_analysis_tokens": round(statistics.median(a_toks), 1) if a_toks else 0.0,
        "p90_analysis_tokens": round(_percentile(a_toks, 90), 1),
        "mean_pass_analysis_tokens": round(statistics.mean(pass_a), 1) if pass_a else 0.0,
        "mean_total_tokens": round(statistics.mean(t_toks), 1) if t_toks else 0.0,
        "truncation_rate": round(n_trunc / max(1, n), 4),
        "no_final_rate": round(n_nofinal / max(1, n), 4),
        "wall_seconds": round(wall_s, 2),
        "by_domain": by_dom,
        "top_fail_reasons": Counter(r["reason"] for r in records if not r["passed"]).most_common(6),
    }


def summarize_run_splits(
    split_names: list[str],
    recs_all: list[dict[str, Any]],
    wall_s: float,
) -> dict[str, Any]:
    split_summaries: dict[str, Any] = {}
    for sp_name in split_names:
        sub = [r for r in recs_all if r["split"] == sp_name]
        split_summaries[sp_name] = _summarize(sub, wall_s * len(sub) / max(1, len(recs_all)))
    if "dev" in split_names and "fresh_unseen" in split_names:
        comb = [r for r in recs_all if r["split"] in ("dev", "fresh_unseen")]
        if comb:
            split_summaries["combined200"] = _summarize(comb, wall_s * len(comb) / max(1, len(recs_all)))
    return split_summaries


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    sources = resolve_eval_sources(args.splits, args.eval_data)
    split_names, all_tasks = load_eval_tasks(sources)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    effort_specs = parse_effort_specs(args.efforts, args.default_max_tokens)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    template_str = Path(args.template).read_text()

    print(
        f"[UNIFIED_EVAL] tag={args.tag} model={args.model} splits={split_names} total_tasks={len(all_tasks)} "
        f"efforts={effort_specs} seeds={seeds}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
        trust_remote_code=True,
    )

    report: dict[str, Any] = {
        "tag": args.tag,
        "model": args.model,
        "splits": split_names,
        "eval_sources": [{"split": sp_name, "path": str(sp_path)} for sp_name, sp_path in sources],
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "runs": {},
    }

    for effort, max_toks, label in effort_specs:
        prompts = []
        for _, t in all_tasks:
            msgs = [
                {"role": "developer", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": t["prompt"]},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    msgs,
                    chat_template=template_str,
                    reasoning_effort=effort,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        recs_all: list[dict[str, Any]] = []
        t0 = time.monotonic()
        for seed in seeds:
            sp = SamplingParams(
                n=1,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=max_toks,
                seed=seed,
                skip_special_tokens=False,
            )
            outputs = llm.generate(prompts, sp)
            for (sp_name, task), req_out in zip(all_tasks, outputs):
                comp = req_out.outputs[0]
                parsed = parse_harmony_output(
                    comp.text, list(comp.token_ids), tokenizer, finish_reason=comp.finish_reason or "stop"
                )
                vres = verify_completion(task, parsed.content)
                recs_all.append(
                    {
                        "split": sp_name,
                        "id": task["id"],
                        "domain": task["domain"],
                        "family": task.get("family", "custom"),
                        "difficulty": task.get("difficulty", "unknown"),
                        "effort": effort,
                        "max_tokens": max_toks,
                        "seed": seed,
                        "passed": vres.passed,
                        "reason": vres.reason,
                        "format_valid": vres.format_valid,
                        "has_final": parsed.has_final,
                        "truncated": parsed.truncated,
                        "analysis_tokens": parsed.analysis_tokens,
                        "final_tokens": parsed.final_tokens,
                        "total_tokens": parsed.total_tokens,
                        "thinking": parsed.thinking[:4000] if seed == seeds[0] else "",
                        "content": parsed.content[:4000] if seed == seeds[0] else "",
                    }
                )
        wall_s = time.monotonic() - t0

        split_summaries = summarize_run_splits(split_names, recs_all, wall_s)

        report["runs"][label] = {
            "effort": effort,
            "max_tokens": max_toks,
            "total_wall_seconds": round(wall_s, 2),
            "splits": split_summaries,
        }
        rec_path = out_dir / f"{args.tag}__{label}.jsonl"
        with rec_path.open("w") as f:
            for r in recs_all:
                f.write(json.dumps(r) + "\n")

        print(f"=== [{args.tag} | {label}] wall={wall_s:.1f}s ===", flush=True)
        ordered_keys = [
            k for k in ("dev", "fresh_unseen", "combined200", "ood_retention") if k in split_summaries
        ]
        for k in split_summaries:
            if k not in ordered_keys:
                ordered_keys.append(k)
        for sp_key in ordered_keys:
            s = split_summaries[sp_key]
            print(
                f"  {sp_key:14s}: acc={s['accuracy']*100:5.2f}% ({s['passed']:3d}/{s['n']:3d}) | "
                f"mean_analysis={s['mean_analysis_tokens']:6.1f} (med={s['median_analysis_tokens']:5.1f}) | "
                f"trunc={s['truncation_rate']*100:4.1f}%",
                flush=True,
            )

    out_json = out_dir / f"{args.tag}__summary.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[UNIFIED_EVAL] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
