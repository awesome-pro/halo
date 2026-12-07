"""Unit tests for length-disciplined verifiable reward, GenCap deterministic graders,
exact task-level paired sign-flip statistics, frozen GenCap integrity, and manifest contracts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from projects.ft_nemotron.collect_offline_grpo import (
    compute_budget_verifiable_reward,
    reconstruct_assistant_content,
)
from projects.ft_nemotron.gencap_eval import (
    GENCAP_DEFAULT_JSONL,
    GENCAP_PINNED_SHA256,
    _build_ifeval_60,
    _grade_gsm8k,
    _grade_humaneval,
    _grade_ifeval,
    _grade_mmlu,
    _load_frozen_items,
)
from projects.ft_nemotron.stats_eval import exact_mcnemar_p, exact_task_sign_flip_p, paired_comparison


def test_reward_anti_hacking_invariants():
    # Wrong or truncated ALWAYS strictly 0.0 (even if ultra-short!)
    assert compute_budget_verifiable_reward(strict_pass=False, finish_reason="stop", completion_tokens=50, track="code_train") == 0.0
    assert compute_budget_verifiable_reward(strict_pass=True, finish_reason="length", completion_tokens=4096, track="code_train") == 0.0
    # Passing within target budget gets exact 1.0
    assert compute_budget_verifiable_reward(strict_pass=True, finish_reason="stop", completion_tokens=900, track="mamba_lcr") == 1.0
    assert compute_budget_verifiable_reward(strict_pass=True, finish_reason="stop", completion_tokens=1500, track="code_train") == 1.0
    # Passing over target decays smoothly but ALWAYS stays >= 0.65 (dominates wrong 0.0!)
    r_mid = compute_budget_verifiable_reward(strict_pass=True, finish_reason="stop", completion_tokens=2800, track="code_train", max_tokens=4096)
    r_max = compute_budget_verifiable_reward(strict_pass=True, finish_reason="stop", completion_tokens=4096, track="code_train", max_tokens=4096)
    assert 0.65 < r_mid < 1.0
    assert r_max == 0.65
    # Exact chat_template serialization
    assert reconstruct_assistant_content("step 1", '{"a": 1}') == '<think>\nstep 1\n</think>\n{"a": 1}'
    assert reconstruct_assistant_content("", "42") == "<think></think>42"


def test_gencap_graders_and_frozen_340():
    assert _grade_gsm8k({"expected": "1234"}, "Therefore \\boxed{1,234}.") is True
    assert _grade_gsm8k({"expected": "1234"}, "Therefore \\boxed{1235}.") is False
    assert _grade_mmlu({"expected": "C"}, "The correct option is \\boxed{C}.") is True
    assert _grade_mmlu({"expected": "C"}, "The correct option is \\boxed{A}.") is False

    # Frozen 340-item JSONL must exist locally and match pinned SHA-256
    assert GENCAP_DEFAULT_JSONL.is_file()
    assert hashlib.sha256(GENCAP_DEFAULT_JSONL.read_bytes()).hexdigest() == GENCAP_PINNED_SHA256
    items = _load_frozen_items(GENCAP_DEFAULT_JSONL)
    assert len(items) == 340
    # Isolated HumanEval execution sanity check (valid vs wrong solution)
    he_item = next(it for it in items if it["pillar"] == "humaneval")
    dummy_ok = {"he_prompt": "def add_two(a: int, b: int) -> int:\n", "test": "def check(fn):\n    assert fn(2, 3) == 5\n", "entry_point": "add_two"}
    assert _grade_humaneval(dummy_ok, "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```", isolation="auto") is True
    assert _grade_humaneval(dummy_ok, "```python\ndef add_two(a: int, b: int) -> int:\n    return a - b\n```", isolation="auto") is False
    assert he_item["entry_point"]

    ifev = _build_ifeval_60()
    assert len(ifev) == 60
    assert _grade_ifeval(ifev[0], '{"topic": "x", "summary": "y", "risk_level": "low", "key_metrics": ["a", "b", "c"]}') is True
    assert _grade_ifeval(ifev[0], '```json\n{"topic": "x", "summary": "y", "risk_level": "low", "key_metrics": ["a", "b", "c"]}\n```') is False
    assert _grade_ifeval(ifev[1], "- a\n- b\n- c\n- d\n- e") is True
    assert _grade_ifeval(ifev[1], "- a\n- b\n- c\n- d\n- therefore e") is False
    w50 = " ".join(["latency", "throughput"] + ["word"] * 48)
    assert _grade_ifeval(ifev[2], w50) is True
    assert _grade_ifeval(ifev[3], "first sentence. second sentence. third sentence.") is True
    assert _grade_ifeval(ifev[3], "First sentence. second sentence. third sentence.") is False
    assert _grade_ifeval(ifev[4], "BENEFITS: fast.\n---\nTRADEOFFS: memory.") is True
    assert _grade_ifeval(ifev[5], "1. a\n2. b\n3. c\nEND OF BRIEFING.") is True


def test_exact_task_sign_flip_and_mcnemar_stats():
    # Single-seed exact check: b=6, c=0 -> 2 * (1/64) = 0.03125
    assert abs(exact_mcnemar_p(6, 0) - 0.03125) < 1e-12
    assert exact_mcnemar_p(0, 0) == 1.0
    assert abs(exact_task_sign_flip_p([1, 1, 1, 1, 1, 1, 0, 0]) - 0.03125) < 1e-12
    # Multi-seed correlated cluster check: 4 tasks improve on all 3 seeds -> task-level p = 2 / 2^4 = 0.125 (NOT 2 / 2^12!)
    assert abs(exact_task_sign_flip_p([3, 3, 3, 3] + [0] * 20) - 0.125) < 1e-12

    ra = [{"seed": s, "task_id": f"t{i}", "strict_pass": False, "completion_tokens": 4000, "latency_s": 30.0} for s in (1, 2, 3) for i in range(10)]
    rb = [{"seed": s, "task_id": f"t{i}", "strict_pass": i < 4, "completion_tokens": 1000, "latency_s": 8.0} for s in (1, 2, 3) for i in range(10)]
    res = paired_comparison(ra, rb, n_boot=500)
    assert res["delta_pp"] == 40.0
    assert res["tasks_improved"] == 4 and res["tasks_regressed"] == 0
    assert abs(res["p_task_exact"] - 0.125) < 1e-12
    assert res["tok_compression_x"] == 4.0


def test_stratified_140_quotas_match_archived_58_67_15():
    max_prompts = 140
    q_lcr = int(max_prompts * 0.42)
    q_code = int(max_prompts * 0.48)
    q_math = max(0, max_prompts - q_lcr - q_code)
    assert (q_lcr, q_code, q_math) == (58, 67, 15)


def test_manifest_commands_and_artifacts():
    repo_root = Path(__file__).resolve().parents[3]
    sub_path = repo_root / "competition" / "submission.yaml"
    assert sub_path.is_file()
    text = sub_path.read_text(encoding="utf-8")
    assert "run_pipeline.sh" in text
    assert "run_eval.sh" in text
    assert "p_task_exact" in (repo_root / "competition" / "artifacts" / "stats_report.json").read_text(encoding="utf-8")
