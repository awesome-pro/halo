"""On-policy rollout collector & length-disciplined verifiable reward scorer for Halo Offline GRPO.

Generates k rollouts per prompt from a served vLLM checkpoint, grades every rollout
deterministically (mamba_lcr / code_train / math_general), applies anti-hackable
length-disciplined verifiable reward, and writes Halo's exact Offline GRPO JSONL format:
  {"prompt": [...], "completions": [[{"role": "assistant", "content": "<think>...</think>..."}], ...], "rewards": [...]}
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from projects.ft_nemotron.datasets_builder import verify_math_general
from projects.ft_nemotron.mamba_lcr import verify_mamba_lcr
from projects.ft_nemotron.rollout_and_eval import DEFAULT_MODEL, call_chat_completion, pass_at_k_unbiased
from projects.ft_nemotron.systems_code import verify_systems_code

TARGET_TOKENS_BY_TRACK = {
    "mamba_lcr": 1200,
    "code_train": 1600,
    "math_general": 600,
}


def compute_budget_verifiable_reward(
    *,
    strict_pass: bool,
    finish_reason: str | None,
    completion_tokens: int,
    track: str,
    max_tokens: int = 4096,
) -> float:
    """Anti-hackable length-disciplined verifiable reward.

    - Any truncated or incorrect rollout gets strictly 0.0 (never rewards wrong short answers!).
    - Any verified passing rollout gets 1.0 if <= target_tokens, smoothly decaying linearly
      from 1.0 down to 0.65 at max_tokens so correctness ALWAYS dominates length by >= +0.65,
      while still creating positive GRPO advantage for crisp over bloated passing rollouts.
    """
    if not strict_pass or finish_reason == "length":
        return 0.0
    target = TARGET_TOKENS_BY_TRACK.get(track, 1200)
    if completion_tokens <= target:
        return 1.0
    denom = max(1, max_tokens - target)
    frac = min(1.0, max(0.0, (completion_tokens - target) / denom))
    return round(1.0 - 0.35 * frac, 4)


def reconstruct_assistant_content(reasoning: str, final_text: str) -> str:
    """Match Nemotron-3.5 chat_template.jinja exact <think>...</think> serialization."""
    r = (reasoning or "").strip()
    f = (final_text or "").strip()
    if r:
        return f"<think>\n{r}\n</think>\n{f}"
    return f"<think></think>{f}"


def grade_rl_task(task: dict[str, Any], final_text: str, isolation: str = "auto") -> dict[str, Any]:
    tr = task["track"]
    if tr == "mamba_lcr":
        return verify_mamba_lcr(task, final_text)
    if tr in ("code_train", "systems_code"):
        return verify_systems_code(task, final_text, isolation=isolation)
    if tr == "math_general":
        return verify_math_general(task, final_text)
    raise ValueError(f"Unknown RL task track: {tr}")


def collect_offline_grpo(
    prompts_jsonl: Path,
    out_jsonl: Path,
    *,
    base_url: str,
    model: str,
    k: int = 6,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_tokens: int = 4096,
    workers: int = 28,
    seed_offset: int = 1000,
    max_prompts: int = 0,
    isolation: str = "auto",
) -> dict[str, Any]:
    tasks = [json.loads(ln) for ln in prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_prompts > 0 and len(tasks) > max_prompts:
        # Exact task-4318 stratified split: 42% mamba_lcr (58) + 48% code_train (67) + 10% math_general (15) = 140
        by_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            by_tr[t["track"]].append(t)
        q_lcr = int(max_prompts * 0.42)
        q_code = int(max_prompts * 0.48)
        q_math = max(0, max_prompts - q_lcr - q_code)
        quotas = {"mamba_lcr": q_lcr, "code_train": q_code, "math_general": q_math}
        chosen: list[dict[str, Any]] = []
        for tr, q in quotas.items():
            chosen.extend(by_tr.get(tr, [])[:q])
        tasks = chosen[:max_prompts]

    jobs = [(idx, t, r) for idx, t in enumerate(tasks) for r in range(k)]
    print(
        f"[collect] {len(tasks)} prompts x k={k} = {len(jobs)} rollouts "
        f"(temp={temperature}, max_tokens={max_tokens}, workers={workers})",
        flush=True,
    )
    t0 = time.monotonic()

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    def _one(idx: int, task: dict[str, Any], r_idx: int) -> tuple[int, dict[str, Any]]:
        try:
            gen = call_chat_completion(
                base_url,
                model,
                task["prompt"],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed_offset + idx * 100 + r_idx,
                enable_thinking=True,
                timeout_s=240.0,
            )
            ver = grade_rl_task(task, gen["final_text"], isolation=isolation)
            strict = bool(ver["strict_pass"])
            rew = compute_budget_verifiable_reward(
                strict_pass=strict,
                finish_reason=gen["finish_reason"],
                completion_tokens=gen["completion_tokens"],
                track=task["track"],
                max_tokens=max_tokens,
            )
            full_text = reconstruct_assistant_content(gen["reasoning"], gen["final_text"])
            return idx, {
                "rollout_idx": r_idx,
                "assistant_text": full_text,
                "strict_pass": strict,
                "reward": rew,
                "finish_reason": gen["finish_reason"],
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "error": ver.get("error", ""),
            }
        except Exception as e:
            return idx, {
                "rollout_idx": r_idx,
                "assistant_text": "",
                "strict_pass": False,
                "reward": 0.0,
                "finish_reason": "client_error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "error": f"{type(e).__name__}: {e}",
            }

    done = 0
    total_pass = 0
    total_trunc = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, idx, t, r) for idx, t, r in jobs]
        for fut in as_completed(futs):
            idx, rec = fut.result()
            grouped[idx].append(rec)
            done += 1
            if rec["strict_pass"]:
                total_pass += 1
            if rec["finish_reason"] == "length":
                total_trunc += 1
            if done % 100 == 0 or done == len(jobs):
                print(
                    f"[collect] {done}/{len(jobs)} ({time.monotonic() - t0:.1f}s) | "
                    f"pass={total_pass}/{done} ({100*total_pass/done:.1f}%) | trunc={total_trunc}/{done}",
                    flush=True,
                )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_non_degen = 0
    by_track_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx, task in enumerate(tasks):
            rs = sorted(grouped[idx], key=lambda x: x["rollout_idx"])
            # Filter out client_error empty strings if any
            valid_rs = [r for r in rs if r["assistant_text"]]
            if len(valid_rs) < 2:
                continue
            rewards = [float(r["reward"]) for r in valid_rs]
            if max(rewards) - min(rewards) > 1e-6:
                n_non_degen += 1
            row = {
                "task_id": task["task_id"],
                "track": task["track"],
                "family": task["family"],
                "prompt": task["prompt"],
                "completions": [[{"role": "assistant", "content": r["assistant_text"]}] for r in valid_rs],
                "rewards": rewards,
            }
            f.write(json.dumps(row) + "\n")
            by_track_rows[task["track"]].extend(valid_rs)

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        return {
            "n_rollouts": len(sub),
            "pass_pct": round(100.0 * sum(r["strict_pass"] for r in sub) / n, 2),
            "trunc_pct": round(100.0 * sum(r["finish_reason"] == "length" for r in sub) / n, 2),
            "mean_reward": round(sum(r["reward"] for r in sub) / n, 4),
            "mean_comp_tok": round(sum(r["completion_tokens"] for r in sub) / n, 1),
        }

    all_rs = [r for rs in grouped.values() for r in rs]
    summary = {
        "prompts_total": len(tasks),
        "k": k,
        "non_degenerate_groups": n_non_degen,
        "wall_s": round(time.monotonic() - t0, 1),
        "overall": _agg(all_rs),
        "by_track": {tr: _agg(rs) for tr, rs in sorted(by_track_rows.items())},
    }
    summary_path = out_jsonl.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OFFLINE GRPO COLLECTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--seed-offset", type=int, default=2000)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--isolation", choices=["auto", "bwrap", "none"], default=os.environ.get("FT_NEMOTRON_ISOLATION", "auto"))
    args = ap.parse_args()

    collect_offline_grpo(
        Path(args.prompts),
        Path(args.out),
        base_url=args.base_url,
        model=args.model,
        k=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        workers=args.workers,
        seed_offset=args.seed_offset,
        max_prompts=args.max_prompts,
        isolation=args.isolation,
    )


if __name__ == "__main__":
    main()
