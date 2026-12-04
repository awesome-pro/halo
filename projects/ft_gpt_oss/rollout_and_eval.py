"""Batched vLLM rollout collector and deterministic local evaluator for HarmonyBench-Verify.

Runs inside Halo's ``halo:vllm-0.32.0`` image (1x B200) using Halo's exact
``jinja-templates/gpt-oss/gpt-oss-harmony.jinja`` template so prompt/completion rendering is
byte-identical to ``scripts/training/grpo/offline.py``.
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
from projects.ft_gpt_oss.verifier import (  # noqa: E402
    SYSTEM_INSTRUCTIONS,
    score_group_arm_a,
    score_group_arm_b,
    verify_completion,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _render_prompt(tokenizer, template_str: str, task: dict[str, Any], effort: str) -> str:
    messages = [
        {"role": "developer", "content": SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": task["prompt"]},
    ]
    return tokenizer.apply_chat_template(
        messages,
        chat_template=template_str,
        reasoning_effort=effort,
        tokenize=False,
        add_generation_prompt=True,
    )


def _percentile(vals: list[int | float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _summarize_records(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    n = len(records)
    n_pass = sum(1 for r in records if r["passed"])
    n_trunc = sum(1 for r in records if r["truncated"])
    n_nofinal = sum(1 for r in records if not r["has_final"])
    a_toks = [r["analysis_tokens"] for r in records]
    t_toks = [r["total_tokens"] for r in records]
    pass_a_toks = [r["analysis_tokens"] for r in records if r["passed"]]

    by_domain: dict[str, Any] = {}
    dom_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        dom_buckets[r["domain"]].append(r)
    for dom, items in sorted(dom_buckets.items()):
        dp = sum(1 for x in items if x["passed"])
        da = [x["analysis_tokens"] for x in items]
        dt = [x["total_tokens"] for x in items]
        by_domain[dom] = {
            "n": len(items),
            "passed": dp,
            "accuracy": round(dp / len(items), 4),
            "mean_analysis_tokens": round(statistics.mean(da), 1),
            "median_analysis_tokens": round(statistics.median(da), 1),
            "mean_total_tokens": round(statistics.mean(dt), 1),
            "truncation_rate": round(sum(1 for x in items if x["truncated"]) / len(items), 4),
        }

    fail_reasons = Counter(r["reason"] for r in records if not r["passed"])
    return {
        "n": n,
        "passed": n_pass,
        "accuracy": round(n_pass / max(1, n), 4),
        "mean_analysis_tokens": round(statistics.mean(a_toks), 1) if a_toks else 0.0,
        "median_analysis_tokens": round(statistics.median(a_toks), 1) if a_toks else 0.0,
        "p90_analysis_tokens": round(_percentile(a_toks, 90), 1),
        "mean_pass_analysis_tokens": round(statistics.mean(pass_a_toks), 1) if pass_a_toks else 0.0,
        "mean_total_tokens": round(statistics.mean(t_toks), 1) if t_toks else 0.0,
        "truncation_rate": round(n_trunc / max(1, n), 4),
        "no_final_rate": round(n_nofinal / max(1, n), 4),
        "wall_seconds": round(wall_s, 2),
        "by_domain": by_domain,
        "top_fail_reasons": fail_reasons.most_common(8),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "rollout"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--template", default=str(ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"))
    ap.add_argument("--effort", default="medium", help="Comma-separated efforts for eval (e.g. low,medium,high) or single for rollout")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", choices=["both", "arm_a", "arm_b"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    template_str = Path(args.template).read_text()
    tasks = _load_jsonl(Path(args.dataset))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    print(f"[vllm] Loading model={args.model} (tasks={len(tasks)}, mode={args.mode})", flush=True)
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

    if args.mode == "eval":
        efforts = [e.strip() for e in args.effort.split(",") if e.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        summary_all: dict[str, Any] = {"model": args.model, "dataset": args.dataset, "efforts": {}}

        for effort in efforts:
            prompts = [_render_prompt(tokenizer, template_str, t, effort) for t in tasks]
            effort_records: list[dict[str, Any]] = []
            t0 = time.monotonic()
            for seed in seeds:
                sp = SamplingParams(
                    n=1,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=seed,
                    skip_special_tokens=False,
                )
                outputs = llm.generate(prompts, sp)
                for idx_i, (task, req_out) in enumerate(zip(tasks, outputs)):
                    comp = req_out.outputs[0]
                    if idx_i == 0 and seed == seeds[0]:
                        print(f"[RAW SAMPLE effort={effort}] {comp.text[:450]!r}", flush=True)
                    parsed = parse_harmony_output(
                        comp.text, list(comp.token_ids), tokenizer, finish_reason=comp.finish_reason or "stop"
                    )
                    vres = verify_completion(task, parsed.content)
                    effort_records.append(
                        {
                            "id": task["id"],
                            "domain": task["domain"],
                            "family": task["family"],
                            "difficulty": task["difficulty"],
                            "effort": effort,
                            "seed": seed,
                            "passed": vres.passed,
                            "reason": vres.reason,
                            "format_valid": vres.format_valid,
                            "has_final": parsed.has_final,
                            "truncated": parsed.truncated,
                            "analysis_tokens": parsed.analysis_tokens,
                            "final_tokens": parsed.final_tokens,
                            "total_tokens": parsed.total_tokens,
                            "thinking_preview": parsed.thinking[:240],
                            "content_preview": parsed.content[:240],
                        }
                    )
            wall_s = time.monotonic() - t0
            summ = _summarize_records(effort_records, wall_s)
            summary_all["efforts"][effort] = summ
            with (out_dir / f"records_{effort}.jsonl").open("w") as f:
                for rec in effort_records:
                    f.write(json.dumps(rec) + "\n")
            print(
                f"[EVAL effort={effort:6s}] acc={summ['accuracy']*100:5.2f}% ({summ['passed']}/{summ['n']}) | "
                f"mean_analysis={summ['mean_analysis_tokens']:6.1f} tok (med={summ['median_analysis_tokens']:5.1f}, p90={summ['p90_analysis_tokens']:6.1f}) | "
                f"trunc={summ['truncation_rate']*100:4.1f}% | wall={wall_s:.1f}s",
                flush=True,
            )
            for dom, ds in summ["by_domain"].items():
                print(
                    f"   - {dom:16s}: acc={ds['accuracy']*100:5.2f}% ({ds['passed']}/{ds['n']}) | "
                    f"analysis={ds['mean_analysis_tokens']:6.1f} tok | trunc={ds['truncation_rate']*100:4.1f}%",
                    flush=True,
                )

        (out_dir / "summary.json").write_text(json.dumps(summary_all, indent=2))
        print(f"[EVAL] Wrote {out_dir / 'summary.json'}", flush=True)
        return

    # --- ROLLOUT MODE: generate G=n_samples on-policy completions, verify, emit OfflineGRPO datasets ---
    effort = args.effort.split(",")[0].strip()
    seed = int(args.seeds.split(",")[0].strip())
    prompts = [_render_prompt(tokenizer, template_str, t, effort) for t in tasks]
    t0 = time.monotonic()
    sp = SamplingParams(
        n=args.n_samples,
        temperature=1.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=seed,
        skip_special_tokens=False,
    )
    outputs = llm.generate(prompts, sp)
    wall_s = time.monotonic() - t0

    rows_arm_a: list[dict[str, Any]] = []
    rows_arm_b: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    non_degen_a = 0
    non_degen_b = 0

    for task, req_out in zip(tasks, outputs):
        prompt_msgs = [
            {"role": "developer", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": task["prompt"]},
        ]
        comp_msgs: list[list[dict[str, str]]] = []
        vresults = []
        a_toks = []
        for comp in req_out.outputs:
            parsed = parse_harmony_output(
                comp.text, list(comp.token_ids), tokenizer, finish_reason=comp.finish_reason or "stop"
            )
            vres = verify_completion(task, parsed.content)
            vresults.append(vres)
            a_toks.append(parsed.analysis_tokens)
            # Store exact Harmony assistant dict (`thinking` + `content`) so gpt-oss-harmony.jinja
            # renders <|start|>assistant<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>
            comp_msgs.append([{"role": "assistant", "thinking": parsed.thinking, "content": parsed.content}])
            all_records.append(
                {
                    "id": task["id"],
                    "domain": task["domain"],
                    "family": task["family"],
                    "difficulty": task["difficulty"],
                    "passed": vres.passed,
                    "reason": vres.reason,
                    "has_final": parsed.has_final,
                    "truncated": parsed.truncated,
                    "analysis_tokens": parsed.analysis_tokens,
                    "final_tokens": parsed.final_tokens,
                    "total_tokens": parsed.total_tokens,
                }
            )

        rew_a = score_group_arm_a(vresults)
        rew_b = score_group_arm_b(vresults, a_toks)
        if len(set(rew_a)) > 1:
            non_degen_a += 1
        if len(set(rew_b)) > 1:
            non_degen_b += 1

        if args.arm in ("both", "arm_a"):
            rows_arm_a.append(
                {"prompt": prompt_msgs, "reasoning_effort": effort, "completions": comp_msgs, "rewards": rew_a}
            )
        if args.arm in ("both", "arm_b"):
            rows_arm_b.append(
                {"prompt": prompt_msgs, "reasoning_effort": effort, "completions": comp_msgs, "rewards": rew_b}
            )

    summ = _summarize_records(all_records, wall_s)
    summ["n_prompts"] = len(tasks)
    summ["n_samples"] = args.n_samples
    summ["non_degenerate_groups_arm_a"] = non_degen_a
    summ["non_degenerate_groups_arm_b"] = non_degen_b
    (out_dir / "rollout_summary.json").write_text(json.dumps(summ, indent=2))
    if rows_arm_a:
        with (out_dir / "offline_grpo_arm_a.jsonl").open("w") as f:
            for r in rows_arm_a:
                f.write(json.dumps(r) + "\n")
    if rows_arm_b:
        with (out_dir / "offline_grpo_arm_b.jsonl").open("w") as f:
            for r in rows_arm_b:
                f.write(json.dumps(r) + "\n")
    print(
        f"[ROLLOUT] prompts={len(tasks)} x G={args.n_samples} | pass@1={summ['accuracy']*100:.2f}% | "
        f"mean_analysis={summ['mean_analysis_tokens']:.1f} tok | trunc={summ['truncation_rate']*100:.1f}% | "
        f"non_degen_A={non_degen_a}/{len(tasks)} non_degen_B={non_degen_b}/{len(tasks)} | wall={wall_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
