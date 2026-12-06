"""Gate 1 Dual-Probe rollout & deterministic evaluation runner for NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.

Supports:
  --smoke       Verify vLLM 0.32.0 + Nemotron-3.5-Lightning serving & reasoning extraction on 2 prompts
  --pilot       Run all 48 Gate 1 tasks (24 mamba_lcr + 24 systems_code) x k rollouts concurrently,
                grade every rollout deterministically, and compute exact GO/NO-GO headroom statistics.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import time
from typing import Any
from urllib import request as urllib_request

from projects.ft_nemotron.mamba_lcr import build_mamba_lcr_pilot_24, verify_mamba_lcr
from projects.ft_nemotron.systems_code import (
    build_systems_code_pilot_24,
    check_bwrap_available,
    verify_systems_code,
)

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


def parse_nemotron_response(choice_msg: dict[str, Any]) -> tuple[str, str]:
    """Extract (reasoning_text, final_content) cleanly from vLLM Nemotron-3.5 response."""
    raw_content = choice_msg.get("content") or ""
    reasoning = (
        choice_msg.get("reasoning_content")
        or choice_msg.get("reasoning")
        or ""
    )
    if not reasoning and "<think>" in raw_content:
        m = _THINK_RE.search(raw_content)
        if m:
            reasoning = m.group(1).strip()
            raw_content = _THINK_RE.sub("", raw_content).strip()
        elif "</think>" in raw_content:
            idx = raw_content.rfind("</think>")
            reasoning = raw_content[:idx].replace("<think>", "").strip()
            raw_content = raw_content[idx + len("</think>") :].strip()
    return reasoning, raw_content.strip()


def call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    seed: int | None = None,
    enable_thinking: bool = True,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if seed is not None:
        payload["seed"] = seed

    req = urllib_request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib_request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    choice = body["choices"][0]
    msg = choice.get("message", {})
    reasoning, final_text = parse_nemotron_response(msg)
    usage = body.get("usage", {})
    return {
        "final_text": final_text,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "latency_s": round(dt, 3),
    }


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n < k or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def build_gate1_tasks(seed: int = 101, tracks: str = "both") -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    if tracks in ("both", "mamba_lcr"):
        tasks.extend(build_mamba_lcr_pilot_24(seed=seed))
    if tracks in ("both", "systems_code"):
        tasks.extend(build_systems_code_pilot_24())
    return tasks


def grade_task(task: dict[str, Any], final_text: str, isolation: str = "auto") -> dict[str, Any]:
    if task["track"] == "mamba_lcr":
        return verify_mamba_lcr(task, final_text)
    if task["track"] == "systems_code":
        return verify_systems_code(task, final_text, isolation=isolation)
    raise ValueError(f"Unknown track: {task['track']}")


def run_smoke(base_url: str, model: str) -> None:
    print(f"[smoke] testing {model} at {base_url} (bwrap_available={check_bwrap_available()})", flush=True)
    res1 = call_chat_completion(
        base_url,
        model,
        [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": 'Compute 17 * 23 and return JSON {"answer": <int>} inside ```json ... ```.'},
        ],
        temperature=0.0,
        max_tokens=1024,
        seed=42,
    )
    print(
        f"[smoke] prompt_tok={res1['prompt_tokens']} comp_tok={res1['completion_tokens']} "
        f"finish={res1['finish_reason']} lat={res1['latency_s']}s "
        f"reasoning_chars={len(res1['reasoning'])} final={res1['final_text'][:160]!r}",
        flush=True,
    )
    if "391" not in res1["final_text"]:
        raise RuntimeError(f"Smoke arithmetic sanity check failed: {res1['final_text']!r}")
    print("[smoke] PASS", flush=True)


def run_pilot(
    base_url: str,
    model: str,
    out_dir: Path,
    *,
    k: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    workers: int = 24,
    tracks: str = "both",
    isolation: str = "auto",
    seed: int = 101,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_gate1_tasks(seed=seed, tracks=tracks)
    jobs: list[tuple[dict[str, Any], int]] = [(t, r) for t in tasks for r in range(k)]
    print(
        f"[pilot] launching {len(jobs)} rollouts ({len(tasks)} tasks x k={k}, workers={workers}, "
        f"max_tokens={max_tokens}, temp={temperature}, bwrap={check_bwrap_available()}, iso={isolation})",
        flush=True,
    )
    t0 = time.monotonic()
    records: list[dict[str, Any]] = []

    def _run_one(task: dict[str, Any], r_idx: int) -> dict[str, Any]:
        try:
            gen = call_chat_completion(
                base_url,
                model,
                task["prompt"],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed * 1000 + r_idx,
            )
            ver = grade_task(task, gen["final_text"], isolation=isolation)
            return {
                "task_id": task["task_id"],
                "track": task["track"],
                "family": task["family"],
                "rollout_idx": r_idx,
                "strict_pass": bool(ver["strict_pass"]),
                "reward": float(ver["reward"]),
                "finish_reason": gen["finish_reason"],
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "reasoning_chars": len(gen["reasoning"]),
                "latency_s": gen["latency_s"],
                "error": ver.get("error", "") or "; ".join(ver.get("mismatches", [])),
                "final_preview": gen["final_text"][:240],
            }
        except Exception as e:
            return {
                "task_id": task["task_id"],
                "track": task["track"],
                "family": task["family"],
                "rollout_idx": r_idx,
                "strict_pass": False,
                "reward": 0.0,
                "finish_reason": "client_error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_chars": 0,
                "latency_s": 0.0,
                "error": f"{type(e).__name__}: {e}",
                "final_preview": "",
            }

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, t, r) for t, r in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done += 1
            if done % 24 == 0 or done == len(jobs):
                p_so_far = sum(1 for x in records if x["strict_pass"])
                tr_so_far = sum(1 for x in records if x["finish_reason"] == "length")
                print(
                    f"[pilot] {done}/{len(jobs)} done ({time.monotonic() - t0:.1f}s) | "
                    f"pass={p_so_far}/{done} ({100*p_so_far/done:.1f}%) | trunc={tr_so_far}/{done}",
                    flush=True,
                )

    records.sort(key=lambda x: (x["track"], x["family"], x["task_id"], x["rollout_idx"]))
    rollouts_path = out_dir / "gate1_rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in subset:
            by_task[r["task_id"]].append(r)
        n_tasks = len(by_task)
        p1_vals = [pass_at_k_unbiased(len(rs), sum(x["strict_pass"] for x in rs), 1) for rs in by_task.values()]
        pk_vals = [pass_at_k_unbiased(len(rs), sum(x["strict_pass"] for x in rs), min(k, len(rs))) for rs in by_task.values()]
        mixed = sum(1 for rs in by_task.values() if 0 < sum(x["strict_pass"] for x in rs) < len(rs))
        all_pass = sum(1 for rs in by_task.values() if sum(x["strict_pass"] for x in rs) == len(rs))
        all_fail = sum(1 for rs in by_task.values() if sum(x["strict_pass"] for x in rs) == 0)
        trunc = sum(1 for x in subset if x["finish_reason"] == "length")
        p1 = sum(p1_vals) / max(1, n_tasks)
        pk = sum(pk_vals) / max(1, n_tasks)
        return {
            "n_tasks": n_tasks,
            "n_rollouts": len(subset),
            "pass_at_1": round(100.0 * p1, 2),
            f"pass_at_{k}": round(100.0 * pk, 2),
            "headroom_pp": round(100.0 * (pk - p1), 2),
            "mixed_grpo_tasks": mixed,
            "all_pass_tasks": all_pass,
            "all_fail_tasks": all_fail,
            "truncation_pct": round(100.0 * trunc / max(1, len(subset)), 2),
            "mean_prompt_tokens": round(sum(x["prompt_tokens"] for x in subset) / max(1, len(subset)), 1),
            "mean_completion_tokens": round(sum(x["completion_tokens"] for x in subset) / max(1, len(subset)), 1),
            "mean_reward": round(sum(x["reward"] for x in subset) / max(1, len(subset)), 4),
        }

    summary: dict[str, Any] = {
        "model": model,
        "k": k,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "wall_s": round(time.monotonic() - t0, 2),
        "bwrap_available": check_bwrap_available(),
        "overall": _summarize(records),
        "by_track": {},
        "by_family": {},
        "per_task": {},
    }
    for tr in sorted({r["track"] for r in records}):
        summary["by_track"][tr] = _summarize([r for r in records if r["track"] == tr])
    for fam in sorted({r["family"] for r in records}):
        summary["by_family"][fam] = _summarize([r for r in records if r["family"] == fam])
    for tid in sorted({r["task_id"] for r in records}):
        rs = [r for r in records if r["task_id"] == tid]
        summary["per_task"][tid] = {
            "track": rs[0]["track"],
            "family": rs[0]["family"],
            "passes": sum(x["strict_pass"] for x in rs),
            "k": len(rs),
            "trunc": sum(x["finish_reason"] == "length" for x in rs),
            "sample_errors": [x["error"] for x in rs if not x["strict_pass"] and x["error"]][:2],
        }

    summary_path = out_dir / "gate1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ GATE 1 SUMMARY ================", flush=True)
    print(json.dumps({"overall": summary["overall"], "by_track": summary["by_track"], "by_family": summary["by_family"]}, indent=2), flush=True)
    print("================================================", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out-dir", default="/data/evals/gate1_dual_probe")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--tracks", choices=["both", "mamba_lcr", "systems_code"], default="both")
    ap.add_argument("--isolation", choices=["auto", "bwrap", "subprocess"], default="auto")
    args = ap.parse_args()

    if args.smoke:
        run_smoke(args.base_url, args.model)
    if args.pilot:
        run_pilot(
            args.base_url,
            args.model,
            Path(args.out_dir),
            k=args.k,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            workers=args.workers,
            tracks=args.tracks,
            isolation=args.isolation,
        )


if __name__ == "__main__":
    main()
