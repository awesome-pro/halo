"""Deterministic unit tests for Gate 1 Dual-Probe (24 mamba_lcr + 24 systems_code = 48 tasks)."""

from __future__ import annotations

import pytest

from projects.ft_nemotron.mamba_lcr import build_mamba_lcr_pilot_24, verify_mamba_lcr
from projects.ft_nemotron.rollout_and_eval import parse_nemotron_response
from projects.ft_nemotron.systems_code import build_systems_code_pilot_24, verify_systems_code


def test_mamba_lcr_all_24_oracles_and_lengths():
    tasks = build_mamba_lcr_pilot_24(seed=101)
    assert len(tasks) == 24
    assert len({t["task_id"] for t in tasks}) == 24
    char_lens = []
    for t in tasks:
        # Oracle must pass 100%
        res = verify_mamba_lcr(t, t["oracle_output"])
        assert res["strict_pass"] is True, f"{t['task_id']} oracle failed: {res}"
        assert res["reward"] == 1.0
        # Empty / garbage must fail
        bad = verify_mamba_lcr(t, "I am not sure.")
        assert bad["strict_pass"] is False and bad["reward"] == 0.0
        # Prompt char length fits comfortably in 8192 tokens (~12k-28k chars ~ 3.2K-7.0K tokens)
        plen = sum(len(m["content"]) for m in t["prompt"])
        char_lens.append(plen)
        assert 10000 <= plen <= 30000, f"{t['task_id']} unexpected prompt char len: {plen}"
    print(f"\n[mamba_lcr] 24/24 oracles PASS | prompt chars min={min(char_lens)} max={max(char_lens)} (~{min(char_lens)//4}-{max(char_lens)//4} est tok)")


def test_systems_code_all_24_oracles_and_rejects():
    tasks = build_systems_code_pilot_24()
    assert len(tasks) == 24
    assert len({t["task_id"] for t in tasks}) == 24
    for t in tasks:
        res = verify_systems_code(t, t["oracle_output"], isolation="subprocess")
        assert res["strict_pass"] is True, f"{t['task_id']} oracle failed: {res}"
        assert res["reward"] == 1.0
        bad = verify_systems_code(t, "no code here", isolation="subprocess")
        assert bad["strict_pass"] is False and bad["reward"] == 0.0
        if t["lang"] == "python":
            stub = verify_systems_code(t, "```python\nx = 1\n```", isolation="subprocess")
            assert stub["strict_pass"] is False
        else:
            stub = verify_systems_code(t, "```sql\nSELECT 1 AS wrong;\n```", isolation="subprocess")
            assert stub["strict_pass"] is False


def test_parse_nemotron_response():
    # Case 1: reasoning_content from vLLM --reasoning-parser nemotron_v3
    r1, c1 = parse_nemotron_response({"reasoning_content": "step 1", "content": '{"a": 1}'})
    assert r1 == "step 1" and c1 == '{"a": 1}'
    # Case 2: inline <think> tags fallback
    r2, c2 = parse_nemotron_response({"content": "<think>internal thought</think>\n```json\n{\"a\": 2}\n```"})
    assert r2 == "internal thought" and '"a": 2' in c2
    # Case 3: reasoning key (OpenAI/vLLM alternate field)
    r3, c3 = parse_nemotron_response({"reasoning": "chain", "content": "final"})
    assert r3 == "chain" and c3 == "final"
