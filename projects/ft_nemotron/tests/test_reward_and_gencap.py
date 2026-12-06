"""Unit tests for length-disciplined verifiable reward & GenCap deterministic graders."""

from __future__ import annotations

from projects.ft_nemotron.collect_offline_grpo import (
    compute_budget_verifiable_reward,
    reconstruct_assistant_content,
)
from projects.ft_nemotron.gencap_eval import _build_ifeval_60, _grade_gsm8k, _grade_ifeval, _grade_mmlu
from projects.ft_nemotron.stats_eval import exact_mcnemar_p, paired_comparison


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


def test_gencap_graders():
    assert _grade_gsm8k({"expected": "1234"}, "Therefore \\boxed{1,234}.") is True
    assert _grade_gsm8k({"expected": "1234"}, "Therefore \\boxed{1235}.") is False
    assert _grade_mmlu({"expected": "C"}, "The correct option is \\boxed{C}.") is True
    assert _grade_mmlu({"expected": "C"}, "The correct option is \\boxed{A}.") is False

    ifev = _build_ifeval_60()
    assert len(ifev) == 60
    # Spot check all 6 constraint kinds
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


def test_exact_mcnemar_and_paired_stats():
    # Exact binomial check: b=6, c=0 -> 2 * (1/64) = 0.03125
    assert abs(exact_mcnemar_p(6, 0) - 0.03125) < 1e-12
    assert exact_mcnemar_p(0, 0) == 1.0
    ra = [{"seed": 1, "task_id": f"t{i}", "strict_pass": i < 2, "completion_tokens": 4000, "latency_s": 30.0} for i in range(10)]
    rb = [{"seed": 1, "task_id": f"t{i}", "strict_pass": i < 8, "completion_tokens": 1000, "latency_s": 8.0} for i in range(10)]
    res = paired_comparison(ra, rb, n_boot=500)
    assert res["delta_pp"] == 60.0
    assert res["mcnemar_b_improved"] == 6 and res["mcnemar_c_regressed"] == 0
    assert abs(res["p_mcnemar"] - 0.03125) < 1e-12
    assert res["tok_compression_x"] == 4.0

