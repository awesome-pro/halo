"""4-Pillar Hard General Capability Evaluator for ft-gpt-oss (Harmony gpt-oss-20b).

Reuses the exact deterministic tasks & verifiers in `projects/ft_gpt_oss/gencap_hard_suite.py`
(copied from the shared Apache-2.0 4-pillar suite):
  1. math                  (50 embedded hard multi-step math by default -> 170 tasks total,
                            matching `competition/artifacts/general_cap_hard_170.json`;
                            pass `--online-gsm8k` to fetch 60 `openai/gsm8k` main@test items -> 180 tasks)
  2. instruction_following (40 stacked 3-5 constraint IFEval-style programmatic items)
  3. general_knowledge     (40 graduate/systems CS & STEM MCQA items)
  4. tool_use              (40 8-tool enterprise JSON tool-calling items)
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

# Inject lightweight stub for projects.ft_gemma.eval_model so gencap_hard_suite imports standalone
for _mod_name in ("projects", "projects.ft_gemma", "projects.ft_gemma.eval_model"):
    if _mod_name not in sys.modules:
        _mod = types.ModuleType(_mod_name)
        if _mod_name == "projects.ft_gemma.eval_model":
            _mod._chat_completion_vllm_http = None  # type: ignore[attr-defined]
            _mod.resolve_vllm_server_url = lambda x=None: None  # type: ignore[attr-defined]
        sys.modules[_mod_name] = _mod

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import gencap_hard_suite as gch  # noqa: E402
from harmony_parse import parse_harmony_output  # noqa: E402

DEFAULT_HARMONY_JINJA = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
DEFAULT_OUTPUT = "general_cap_hard_170.json"


def eval_model_harmony(
    model_id: str,
    tag: str,
    tasks: list,
    harmony_jinja: str,
    effort: str = "medium",
    max_tokens: int = 2048,
) -> dict:
    """Evaluate a Harmony gpt-oss model greedily via in-process vLLM on the hard capability suite."""
    import torch  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    t0 = time.monotonic()
    print(f"\n[gencap] Loading {tag}: {model_id} ...", flush=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=6144,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()

    prompts: list[str] = []
    for task in tasks:
        messages = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.prompt},
        ]
        prompt_str = tok.apply_chat_template(
            messages,
            chat_template=harmony_jinja,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        prompts.append(prompt_str)

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=42,
        skip_special_tokens=False,
    )
    outputs = llm.generate(prompts, sp)

    samples = []
    by_pillar = defaultdict(list)
    for task, out in zip(tasks, outputs, strict=True):
        raw_text = out.outputs[0].text
        tok_ids = list(out.outputs[0].token_ids)
        finish_reason = out.outputs[0].finish_reason or "stop"
        parsed = parse_harmony_output(raw_text, tok_ids, tok, finish_reason=finish_reason)
        visible = parsed.content.strip()
        passed, reason = task.verifier(visible)
        rec = {
            "task_id": task.task_id,
            "pillar": task.pillar,
            "passed": bool(passed),
            "reason": reason,
            "has_final": bool(parsed.has_final),
            "truncated": bool(parsed.truncated),
            "analysis_tokens": int(parsed.analysis_tokens),
            "final_tokens": int(parsed.final_tokens),
            "total_tokens": int(parsed.total_tokens),
            "response_preview": visible[:300],
        }
        samples.append(rec)
        by_pillar[task.pillar].append(rec)

    per_pillar = {}
    for pillar in gch.PILLARS:
        items = by_pillar[pillar]
        n = len(items)
        n_pass = sum(r["passed"] for r in items)
        n_trunc = sum(r["truncated"] for r in items)
        atoks = [r["analysis_tokens"] for r in items]
        per_pillar[pillar] = {
            "passed": n_pass,
            "total": n,
            "pass_rate": round(n_pass / n, 4) if n else 0.0,
            "trunc_count": n_trunc,
            "trunc_rate": round(n_trunc / n, 4) if n else 0.0,
            "mean_analysis_tokens": round(sum(atoks) / n, 1) if n else 0.0,
            "median_analysis_tokens": round(statistics.median(atoks), 1) if n else 0.0,
        }

    total_pass = sum(r["passed"] for r in samples)
    total_trunc = sum(r["truncated"] for r in samples)
    all_atoks = [r["analysis_tokens"] for r in samples]
    summary = {
        "tag": tag,
        "model": model_id,
        "effort": effort,
        "max_tokens": max_tokens,
        "decoding": "greedy",
        "num_tasks": len(samples),
        "total_passed": total_pass,
        "overall_pass_rate": round(total_pass / len(samples), 4),
        "total_truncated": total_trunc,
        "trunc_rate": round(total_trunc / len(samples), 4),
        "mean_analysis_tokens": round(sum(all_atoks) / len(all_atoks), 1),
        "median_analysis_tokens": round(statistics.median(all_atoks), 1),
        "per_pillar": per_pillar,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    print(f"[gencap] {tag} SUMMARY: {json.dumps(summary, indent=2)}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"summary": summary, "samples": samples}


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Harmony gpt-oss models on the 4-pillar hard capability suite.")
    ap.add_argument("--harmony-jinja", default=DEFAULT_HARMONY_JINJA)
    ap.add_argument("--base-model", default="unsloth/gpt-oss-20b-BF16")
    ap.add_argument("--checkpoint", default="abhinandanbuilds/gpt-oss-20b-harmony-concise-grpo")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument(
        "--online-gsm8k",
        action="store_true",
        help="Fetch 60 openai/gsm8k main@test items (180 total) instead of the 50 embedded hard math items (170 total).",
    )
    ap.add_argument("--out", default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    harmony_jinja = Path(args.harmony_jinja).read_text(encoding="utf-8")
    tasks, math_source = gch.build_hard_capability_suite(math_count=60, offline_math=not args.online_gsm8k)
    print(f"[gencap] Built {len(tasks)} tasks (math_source={math_source})", flush=True)

    base_res = eval_model_harmony(
        args.base_model,
        f"base_{args.effort}",
        tasks,
        harmony_jinja,
        effort=args.effort,
        max_tokens=args.max_tokens,
    )
    shipped_res = eval_model_harmony(
        args.checkpoint,
        f"arm_b_r3_{args.effort}",
        tasks,
        harmony_jinja,
        effort=args.effort,
        max_tokens=args.max_tokens,
    )

    out_doc = {
        "math_source": math_source,
        "num_tasks": len(tasks),
        f"base_{args.effort}": base_res,
        f"arm_b_r3_{args.effort}": shipped_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(
        "\nGENCAP_FINAL_JSON:"
        + json.dumps(
            {
                "math_source": math_source,
                f"base_{args.effort}": base_res["summary"],
                f"arm_b_r3_{args.effort}": shipped_res["summary"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
