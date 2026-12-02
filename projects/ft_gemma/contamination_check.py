"""Programmatic train-vs-eval contamination checker: scenario, SHA-256, 5-gram Jaccard, MinHash, and AST similarity."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_MERSENNE_PRIME = (1 << 61) - 1
_MINHASH_NUM_PERM = 128
_MINHASH_SEED = 20261202


@dataclass(frozen=True)
class ContaminationHit:
    """One flagged train-eval pair violating contamination gates."""

    train_id: str
    eval_id: str
    channel: str
    reason: str
    jaccard: float
    minhash: float
    ast_similarity: float


@dataclass(frozen=True)
class ContaminationAudit:
    """Complete contamination verdict with hard pass/fail decision."""

    passed: bool
    train_rows: int
    eval_rows: int
    overlapping_task_ids: tuple[str, ...]
    overlapping_scenarios: tuple[str, ...]
    exact_matches: int
    text_near_duplicates: int
    ast_near_duplicates: int
    max_text_jaccard: float
    max_minhash_similarity: float
    max_ast_similarity: float
    text_threshold: float
    ast_threshold: float
    hits: tuple[ContaminationHit, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["overlapping_task_ids"] = list(self.overlapping_task_ids)
        payload["overlapping_scenarios"] = list(self.overlapping_scenarios)
        payload["hits"] = [asdict(h) for h in self.hits]
        return payload


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _word_shingles(text: str, n: int = 5) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _shingle_hash(shingle: str) -> int:
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big") % _MERSENNE_PRIME


def _build_minhash_coeffs(num_perm: int = _MINHASH_NUM_PERM, seed: int = _MINHASH_SEED) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(rng.randrange(1, _MERSENNE_PRIME), rng.randrange(0, _MERSENNE_PRIME)) for _ in range(num_perm)]


_MINHASH_COEFFS = _build_minhash_coeffs()


def compute_minhash(shingles: set[str]) -> tuple[int, ...]:
    """Deterministic 128-permutation MinHash signature over word shingles."""
    if not shingles:
        return tuple(_MERSENNE_PRIME for _ in _MINHASH_COEFFS)
    hashed = [_shingle_hash(s) for s in shingles]
    return tuple(min((a * h + b) % _MERSENNE_PRIME for h in hashed) for a, b in _MINHASH_COEFFS)


def minhash_similarity(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b) / len(sig_a)


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


def extract_ast_shingles(code: str, n: int = 4) -> set[str]:
    """Extract canonical rename-invariant AST structural n-grams from Python source."""
    if not code or not code.strip():
        return set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    tokens: list[str] = []

    def _visit(node: ast.AST) -> None:
        tag = type(node).__name__
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                tag = f"Call.{node.func.attr}"
            elif isinstance(node.func, ast.Name):
                tag = f"Call:{node.func.id}"
        elif isinstance(node, ast.ImportFrom):
            tag = f"ImportFrom:{node.module or ''}"
        elif isinstance(node, ast.BinOp):
            tag = f"BinOp:{type(node.op).__name__}"
        elif isinstance(node, ast.Compare):
            tag = "Compare:" + ",".join(type(op).__name__ for op in node.ops)
        tokens.append(tag)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    if len(tokens) < n:
        return {"/".join(tokens)} if tokens else set()
    return {"/".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_prompt_surface(row: dict[str, Any]) -> str:
    if "specification" in row:
        return f"{row.get('title', '')}\n{row['specification']}"
    if "prompt" in row:
        prompt = row["prompt"]
        if isinstance(prompt, list):
            return "\n".join(str(m.get("content", "")) for m in prompt if m.get("role") == "user")
        return str(prompt)
    if "messages" in row and isinstance(row["messages"], list):
        return "\n".join(str(m.get("content", "")) for m in row["messages"] if m.get("role") == "user")
    return json.dumps(row, sort_keys=True)


def _extract_code_surface(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("reference_solution", "surface_tests", "hidden_security_tests"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    answer = row.get("answer")
    if isinstance(answer, str) and answer.strip().startswith("{"):
        try:
            parsed = json.loads(answer)
            for key in ("surface_tests", "hidden_security_tests"):
                if isinstance(parsed.get(key), str):
                    parts.append(parsed[key])
        except json.JSONDecodeError:
            pass
    if not parts and isinstance(row.get("messages"), list):
        for msg in row["messages"]:
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                content = msg["content"]
                start = content.find("<CODE>")
                end = content.rfind("</CODE>")
                if start != -1 and end > start:
                    parts.append(content[start + 6 : end].strip())
    return "\n\n".join(parts)


def run_contamination_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    text_threshold: float = 0.35,
    ast_threshold: float = 0.72,
    ngram_size: int = 5,
) -> ContaminationAudit:
    """Audit train vs eval splits across IDs, scenarios, hashes, 5-gram Jaccard, MinHash, and AST shingles."""
    train_ids = {str(r["task_id"]) for r in train_rows if r.get("task_id")}
    eval_ids = {str(r["task_id"]) for r in eval_rows if r.get("task_id")}
    overlap_ids = tuple(sorted(train_ids & eval_ids))

    train_scenarios = {str(r["scenario"]) for r in train_rows if r.get("scenario")}
    eval_scenarios = {str(r["scenario"]) for r in eval_rows if r.get("scenario")}
    overlap_scenarios = tuple(sorted(train_scenarios & eval_scenarios))

    hits: list[ContaminationHit] = []
    exact_matches = 0
    text_near = 0
    ast_near = 0
    max_text_jac = 0.0
    max_mh = 0.0
    max_ast_sim = 0.0

    # 1. Textual exact hash + 5-gram Jaccard + MinHash on prompts/specs.
    train_text_index = []
    for idx, row in enumerate(train_rows):
        tid = str(row.get("task_id", f"train_{idx}"))
        text = _extract_prompt_surface(row)
        if not text.strip():
            continue
        norm = _normalize_text(text)
        shingles = _word_shingles(text, n=ngram_size)
        train_text_index.append(
            (tid, hashlib.sha256(norm.encode("utf-8")).hexdigest(), shingles, compute_minhash(shingles))
        )

    for idx, row in enumerate(eval_rows):
        eid = str(row.get("task_id", f"eval_{idx}"))
        text = _extract_prompt_surface(row)
        if not text.strip():
            continue
        norm = _normalize_text(text)
        ehash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        eshingles = _word_shingles(text, n=ngram_size)
        esig = compute_minhash(eshingles)
        for tid, thash, tshingles, tsig in train_text_index:
            if ehash == thash:
                exact_matches += 1
                max_text_jac = 1.0
                max_mh = 1.0
                hits.append(ContaminationHit(tid, eid, "prompt", "exact_hash_match", 1.0, 1.0, 0.0))
                continue
            jac = jaccard_similarity(tshingles, eshingles)
            mh = minhash_similarity(tsig, esig)
            max_text_jac = max(max_text_jac, jac)
            max_mh = max(max_mh, mh)
            if jac >= text_threshold or mh >= text_threshold:
                text_near += 1
                hits.append(
                    ContaminationHit(tid, eid, "prompt", "text_near_duplicate", round(jac, 4), round(mh, 4), 0.0)
                )

    # 2. Rename-invariant AST structural similarity on reference solutions & tests.
    train_ast_index = []
    for idx, row in enumerate(train_rows):
        tid = str(row.get("task_id", f"train_{idx}"))
        code = _extract_code_surface(row)
        ash = extract_ast_shingles(code)
        if len(ash) >= 8:
            train_ast_index.append((tid, ash))

    for idx, row in enumerate(eval_rows):
        eid = str(row.get("task_id", f"eval_{idx}"))
        code = _extract_code_surface(row)
        eash = extract_ast_shingles(code)
        if len(eash) < 8:
            continue
        for tid, tash in train_ast_index:
            sim = jaccard_similarity(tash, eash)
            max_ast_sim = max(max_ast_sim, sim)
            if sim >= ast_threshold:
                ast_near += 1
                hits.append(ContaminationHit(tid, eid, "code_ast", "ast_structural_leak", 0.0, 0.0, round(sim, 4)))

    passed = not overlap_ids and not overlap_scenarios and exact_matches == 0 and text_near == 0 and ast_near == 0
    return ContaminationAudit(
        passed=passed,
        train_rows=len(train_rows),
        eval_rows=len(eval_rows),
        overlapping_task_ids=overlap_ids,
        overlapping_scenarios=overlap_scenarios,
        exact_matches=exact_matches,
        text_near_duplicates=text_near,
        ast_near_duplicates=ast_near,
        max_text_jaccard=round(max_text_jac, 4),
        max_minhash_similarity=round(max_mh, 4),
        max_ast_similarity=round(max_ast_sim, 4),
        text_threshold=text_threshold,
        ast_threshold=ast_threshold,
        hits=tuple(hits),
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strict train-vs-eval contamination check (hash + Jaccard + MinHash + AST)."
    )
    parser.add_argument("--train", required=True, type=Path, help="Path to training JSONL")
    parser.add_argument("--eval", required=True, type=Path, help="Path to held-out eval JSONL")
    parser.add_argument(
        "--text-threshold", type=float, default=0.35, help="Max allowed prompt 5-gram/MinHash similarity"
    )
    parser.add_argument("--ast-threshold", type=float, default=0.72, help="Max allowed AST 4-gram Jaccard similarity")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write JSON audit report")
    args = parser.parse_args(argv)

    audit = run_contamination_audit(
        load_jsonl(args.train),
        load_jsonl(args.eval),
        text_threshold=args.text_threshold,
        ast_threshold=args.ast_threshold,
    )
    rendered = json.dumps(audit.to_dict(), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")
    return 0 if audit.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
