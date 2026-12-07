"""4-Pillar Public General Capabilities Evaluation (340 items, 100% deterministic — zero LLM judges).

Pillars:
  1. GSM8K     (100 items, openai/gsm8k test)         — exact arithmetic answer
  2. MMLU      (100 items, cais/mmlu test stratified) — exact A/B/C/D answer
  3. HumanEval ( 80 items, openai/openai_humaneval)   — live Python test execution
  4. IFEval    ( 60 items, deterministic programmatic constraint checks)

Evaluated at practical latency budget (default max_tokens=2048 & 4096) to verify BOTH
zero capability regression AND genuine token/speed improvements on public benchmarks!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

from projects.ft_nemotron.rollout_and_eval import DEFAULT_MODEL, call_chat_completion
from projects.ft_nemotron.systems_code import check_bwrap_available

GENCAP_DEFAULT_JSONL = Path(__file__).resolve().parent / "data" / "gencap_340.jsonl"
GENCAP_PINNED_SHA256 = "60242db8431aac6fea74b1ecee334539f88afcb03b3257de2fe30a7970fbed47"
GENCAP_HUB_URL = (
    "https://huggingface.co/datasets/abhinandanbuilds/ft-nemotron-budget-rlvr-dataset/"
    "resolve/36a84cc2b2016b47bafec015b50446cab710b0ad/datasets/gencap_340.jsonl"
)


# ---------------------------------------------------------------------------
# Pillar 1: GSM8K (100 items)
# ---------------------------------------------------------------------------
def _load_gsm8k(n: int = 100) -> list[dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i in range(min(n, len(ds))):
        row = ds[i]
        m = re.search(r"####\s*([-+]?[\d,\.]+)", row["answer"])
        ans = m.group(1).replace(",", "").strip() if m else ""
        items.append({
            "id": f"gsm8k_{i:03d}",
            "pillar": "gsm8k",
            "prompt": [
                {"role": "system", "content": "Solve the math problem accurately and end with the final numeric answer inside \\boxed{...}."},
                {"role": "user", "content": row["question"]},
            ],
            "expected": ans,
        })
    return items


def _grade_gsm8k(item: dict[str, Any], text: str) -> bool:
    exp = float(item["expected"])
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text or "")
    cand_str = boxed[-1] if boxed else (text or "")
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cand_str)
    if not nums:
        return False
    try:
        return abs(float(nums[-1].replace(",", "")) - exp) < 1e-4
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pillar 2: MMLU (100 items stratified across diverse subjects)
# ---------------------------------------------------------------------------
def _load_mmlu(n: int = 100) -> list[dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(42)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    letters = ["A", "B", "C", "D"]
    items = []
    for k, idx in enumerate(idxs[:n]):
        row = ds[idx]
        ch = "\n".join(f"{letters[j]}. {row['choices'][j]}" for j in range(4))
        items.append({
            "id": f"mmlu_{k:03d}",
            "pillar": "mmlu",
            "subject": row.get("subject", ""),
            "prompt": [
                {"role": "system", "content": "Answer the multiple-choice question. Put ONLY the final letter (A, B, C, or D) inside \\boxed{...}."},
                {"role": "user", "content": f"Question:\n{row['question']}\n\nChoices:\n{ch}"},
            ],
            "expected": letters[int(row["answer"])],
        })
    return items


def _grade_mmlu(item: dict[str, Any], text: str) -> bool:
    t = (text or "").strip()
    m = re.findall(r"\\boxed\{\s*([ABCD])\b", t, re.IGNORECASE)
    if m:
        return m[-1].upper() == item["expected"]
    m2 = re.findall(r"(?:answer(?:\s+is)?[:\s]+|\*\*)([ABCD])\b", t, re.IGNORECASE)
    if m2:
        return m2[-1].upper() == item["expected"]
    m3 = re.findall(r"\b([ABCD])\b", t)
    return bool(m3) and m3[-1].upper() == item["expected"]


# ---------------------------------------------------------------------------
# Pillar 3: HumanEval (80 items, live Python execution)
# ---------------------------------------------------------------------------
def _load_humaneval(n: int = 80) -> list[dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")
    items = []
    for i in range(min(n, len(ds))):
        row = ds[i]
        items.append({
            "id": row["task_id"].replace("/", "_"),
            "pillar": "humaneval",
            "prompt": [
                {"role": "system", "content": "Complete the Python function accurately. Return the full function implementation inside a single ```python ... ``` code block."},
                {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"},
            ],
            "he_prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })
    return items


def _grade_humaneval(item: dict[str, Any], text: str, isolation: str = "auto") -> bool:
    matches = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text or "", re.IGNORECASE)
    if not matches:
        return False
    code = matches[-1].strip()
    # If model omitted imports/signature, prepend he_prompt when def entry_point missing
    full_src = code if f"def {item['entry_point']}" in code else (item["he_prompt"] + "\n" + code)
    # Also prepend imports from he_prompt if missing (e.g., from typing import List)
    preamble_lines = [ln for ln in item["he_prompt"].splitlines() if ln.startswith(("import ", "from "))]
    src = "\n".join(preamble_lines) + "\n\n" + full_src + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\nprint('HE_PASS')\n"

    use_bwrap = False
    if isolation == "bwrap":
        if not check_bwrap_available():
            raise RuntimeError("FT_NEMOTRON_ISOLATION=bwrap requested, but bwrap is unavailable in this environment.")
        use_bwrap = True
    elif isolation == "auto":
        use_bwrap = check_bwrap_available()

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }

    def _preexec() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="he_nem_") as td:
        p = Path(td) / "run_he.py"
        p.write_text(src, encoding="utf-8")
        if use_bwrap:
            cmd = [
                "bwrap", "--ro-bind", "/", "/", "--bind", td, "/work", "--tmpfs", "/tmp",
                "--unshare-net", "--unshare-pid", "--die-with-parent", "--chdir", "/work",
                "--", sys.executable, "-I", "/work/run_he.py",
            ]
            cwd = None
        else:
            cmd = [sys.executable, "-I", str(p)]
            cwd = td
        try:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=6.0, preexec_fn=_preexec
            )
            return proc.returncode == 0 and "HE_PASS" in proc.stdout
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Pillar 4: Programmatic Verifiable IFEval (60 items, 100% deterministic!)
# ---------------------------------------------------------------------------
def _build_ifeval_60() -> list[dict[str, Any]]:
    topics = [
        "distributed consensus", "renewable microgrids", "database indexing", "satellite telemetry",
        "compiler optimization", "supply chain logistics", "coastal restoration", "cryptographic hashing",
        "urban transit scheduling", "memory hierarchy", "protein folding", "clinical trial design",
        "aviation weather routing", "quantum error correction", "solar battery storage", "autonomous warehouse robotics",
        "ocean acidification", "container orchestration", "graph neural networks", "wireless spectrum allocation",
    ]
    items: list[dict[str, Any]] = []
    for i in range(60):
        topic = topics[i % len(topics)]
        kind = i % 6
        if kind == 0:
            # Strict JSON with exact keys & no markdown prose outside
            keys = ["topic", "summary", "risk_level", "key_metrics"]
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "json_keys", "keys": keys,
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"Explain {topic} as a valid JSON object with EXACTLY these 4 keys: {keys}. `key_metrics` must be a JSON list of exactly 3 strings. Output ONLY raw JSON (no markdown fences, no extra prose)."},
                ],
            })
        elif kind == 1:
            # Exact bullet count + forbidden letter/word
            forb = ["however", "therefore", "overall"][i % 3]
            n_bul = 4 + (i % 2)
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "bullets_forbid", "n_bul": n_bul, "forbid": forb,
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"Write a briefing on {topic} formatted as EXACTLY {n_bul} bullet lines starting with `- `. Include NO intro or outro lines outside the bullets. Do NOT use the word `{forb}` anywhere (case-insensitive)."},
                ],
            })
        elif kind == 2:
            # Exact word count band + required keywords
            kw1, kw2 = ("latency", "throughput") if i % 2 == 0 else ("efficiency", "reliability")
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "word_band_kw", "lo": 45, "hi": 75, "kws": [kw1, kw2],
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"Write a single paragraph about {topic} that is between 45 and 75 words long (inclusive), contains NO line breaks, and includes BOTH words `{kw1}` and `{kw2}` (case-insensitive)."},
                ],
            })
        elif kind == 3:
            # All lowercase + exact sentence count
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "lowercase_sentences", "n_sent": 3,
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"describe {topic} in exactly 3 sentences separated by single spaces. your ENTIRE final response must be strictly lowercase (zero uppercase letters A-Z!)."},
                ],
            })
        elif kind == 4:
            # Exact section headings separated by ---
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "two_sections",
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"Write a concise note on {topic} with two sections separated by a line containing exactly `---`. Section 1 must start with `BENEFITS:` and Section 2 must start with `TRADEOFFS:`. Total length must be at most 90 words."},
                ],
            })
        else:
            # Exact numbered list + end with specific sentinel phrase
            sentinel = "END OF BRIEFING."
            items.append({
                "id": f"ifeval_{i:03d}", "pillar": "ifeval", "kind": "numbered_sentinel", "n_items": 3, "sentinel": sentinel,
                "prompt": [
                    {"role": "system", "content": "Follow all formatting constraints strictly."},
                    {"role": "user", "content": f"List exactly 3 design principles for {topic} numbered `1.`, `2.`, `3.` on separate lines, followed on a new line by the exact closing sentence: `{sentinel}`"},
                ],
            })
    return items


def _grade_ifeval(item: dict[str, Any], text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    kind = item["kind"]
    if kind == "json_keys":
        if "```" in t:
            return False
        try:
            obj = json.loads(t)
        except Exception:
            return False
        return (
            isinstance(obj, dict)
            and set(obj.keys()) == set(item["keys"])
            and isinstance(obj.get("key_metrics"), list)
            and len(obj["key_metrics"]) == 3
            and all(isinstance(x, str) for x in obj["key_metrics"])
        )
    if kind == "bullets_forbid":
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return (
            len(lines) == item["n_bul"]
            and all(ln.startswith("- ") for ln in lines)
            and item["forbid"].lower() not in t.lower()
        )
    if kind == "word_band_kw":
        if "\n" in t:
            return False
        words = t.split()
        return item["lo"] <= len(words) <= item["hi"] and all(k.lower() in t.lower() for k in item["kws"])
    if kind == "lowercase_sentences":
        if any("A" <= ch <= "Z" for ch in t):
            return False
        sents = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        return len(sents) == item["n_sent"]
    if kind == "two_sections":
        parts = [p.strip() for p in re.split(r"\n\s*---\s*\n", t)]
        return (
            len(parts) == 2
            and parts[0].startswith("BENEFITS:")
            and parts[1].startswith("TRADEOFFS:")
            and len(t.split()) <= 90
        )
    if kind == "numbered_sentinel":
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        return (
            len(lines) == 4
            and lines[0].startswith("1.")
            and lines[1].startswith("2.")
            and lines[2].startswith("3.")
            and lines[3] == item["sentinel"]
        )
    return False


def _normalize_base_url(url: str) -> str:
    u = (url or "http://127.0.0.1:8000/v1").strip().rstrip("/")
    return u if u.endswith("/v1") else f"{u}/v1"


def _assert_endpoint_ready(base_url: str, timeout_s: float = 10.0) -> None:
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


def _load_frozen_items(items_jsonl: Path | None) -> list[dict[str, Any]]:
    candidates = [p for p in (items_jsonl, GENCAP_DEFAULT_JSONL) if p is not None]
    for p in candidates:
        if p.is_file():
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if p == GENCAP_DEFAULT_JSONL and sha != GENCAP_PINNED_SHA256:
                raise RuntimeError(f"Frozen {p} SHA-256 mismatch: {sha} != {GENCAP_PINNED_SHA256}")
            return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    # Stdlib pinned Hub fallback (works inside halo:vllm-0.32.0 without `datasets` package!)
    req = urllib.request.Request(GENCAP_HUB_URL, headers={"User-Agent": "ft-nemotron-eval/1.0"})
    hf_tok = os.environ.get("HF_TOKEN")
    if hf_tok:
        req.add_header("Authorization", f"Bearer {hf_tok}")
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        raw = resp.read()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != GENCAP_PINNED_SHA256:
        raise RuntimeError(f"Downloaded gencap_340.jsonl SHA-256 mismatch: {sha} != {GENCAP_PINNED_SHA256}")
    return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def run_gencap(
    arm_name: str,
    out_dir: Path,
    *,
    base_url: str,
    model: str,
    max_tokens: int = 2048,
    workers: int = 28,
    items_jsonl: Path | None = None,
    isolation: str = "auto",
) -> dict[str, Any]:
    base_url = _normalize_base_url(base_url)
    _assert_endpoint_ready(base_url)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _load_frozen_items(items_jsonl)
    print(f"[gencap:{arm_name}] running {len(items)} items @ max_tokens={max_tokens} (100 GSM8K + 100 MMLU + 80 HumanEval + 60 IFEval-style)", flush=True)
    t0 = time.monotonic()
    recs: list[dict[str, Any]] = []

    def _one(it: dict[str, Any]) -> dict[str, Any]:
        try:
            gen = call_chat_completion(
                base_url,
                model,
                it["prompt"],
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                seed=42,
                enable_thinking=True,
                timeout_s=180.0,
            )
            p = it["pillar"]
            if p == "gsm8k":
                ok = _grade_gsm8k(it, gen["final_text"])
            elif p == "mmlu":
                ok = _grade_mmlu(it, gen["final_text"])
            elif p == "humaneval":
                ok = _grade_humaneval(it, gen["final_text"], isolation=isolation)
            else:
                ok = _grade_ifeval(it, gen["final_text"])
            return {
                "arm": arm_name,
                "id": it["id"],
                "pillar": p,
                "strict_pass": bool(ok),
                "finish_reason": gen["finish_reason"],
                "completion_tokens": gen["completion_tokens"],
                "latency_s": gen["latency_s"],
            }
        except Exception as e:
            return {
                "arm": arm_name,
                "id": it["id"],
                "pillar": it["pillar"],
                "strict_pass": False,
                "finish_reason": f"err:{type(e).__name__}",
                "completion_tokens": 0,
                "latency_s": 0.0,
            }

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, it) for it in items]
        for fut in as_completed(futs):
            recs.append(fut.result())
            done += 1
            if done % 60 == 0 or done == len(items):
                p = sum(r["strict_pass"] for r in recs)
                tr = sum(r["finish_reason"] == "length" for r in recs)
                print(f"[gencap:{arm_name}] {done}/{len(items)} ({time.monotonic()-t0:.1f}s) pass={p}/{done} ({100*p/done:.1f}%) trunc={tr}/{done}", flush=True)

    recs.sort(key=lambda r: (r["pillar"], r["id"]))
    (out_dir / f"gencap_{arm_name}__b{max_tokens}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8"
    )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        return {
            "n": len(sub),
            "pass_pct": round(100.0 * sum(r["strict_pass"] for r in sub) / n, 2),
            "trunc_pct": round(100.0 * sum(r["finish_reason"] == "length" for r in sub) / n, 2),
            "mean_comp_tok": round(sum(r["completion_tokens"] for r in sub) / n, 1),
        }

    summary = {
        "arm": arm_name,
        "max_tokens": max_tokens,
        "wall_s": round(time.monotonic() - t0, 1),
        "overall_340": _agg(recs),
        "by_pillar": {p: _agg([r for r in recs if r["pillar"] == p]) for p in ("gsm8k", "mmlu", "humaneval", "ifeval")},
    }
    (out_dir / f"gencap_{arm_name}__b{max_tokens}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== GENCAP {arm_name} @ {max_tokens} ({summary['wall_s']}s) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--items-jsonl", default=str(GENCAP_DEFAULT_JSONL))
    ap.add_argument("--isolation", choices=["auto", "bwrap", "none"], default=os.environ.get("FT_NEMOTRON_ISOLATION", "auto"))
    args = ap.parse_args()
    run_gencap(
        args.arm,
        Path(args.out_dir),
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        workers=args.workers,
        items_jsonl=Path(args.items_jsonl) if args.items_jsonl else None,
        isolation=args.isolation,
    )


if __name__ == "__main__":
    main()
