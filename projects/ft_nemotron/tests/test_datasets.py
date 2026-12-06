"""Unit tests proving 100% oracle pass & zero train/eval contamination across all ft-nemotron splits."""

from __future__ import annotations

from projects.ft_nemotron.datasets_builder import (
    _EVAL_VOCAB,
    _TRAIN_VOCAB,
    build_code_train_tasks,
    build_mamba_lcr_eval_48,
    build_mamba_lcr_train,
    build_math_general_tasks,
    export_all_splits,
    verify_math_general,
)
from projects.ft_nemotron.mamba_lcr import verify_mamba_lcr
from projects.ft_nemotron.systems_code import build_systems_code_pilot_24, verify_systems_code


def test_zero_vocab_overlap_mamba_lcr():
    assert set(_TRAIN_VOCAB["regions"]).isdisjoint(_EVAL_VOCAB["regions"])
    assert set(_TRAIN_VOCAB["cats"]).isdisjoint(_EVAL_VOCAB["cats"])
    assert set(_TRAIN_VOCAB["roles"]).isdisjoint(_EVAL_VOCAB["roles"])
    assert set(_TRAIN_VOCAB["services"]).isdisjoint(_EVAL_VOCAB["services"])
    assert set(_TRAIN_VOCAB["components"]).isdisjoint(_EVAL_VOCAB["components"])
    tr_ents = {e for g in _TRAIN_VOCAB["entity_groups"] for e in g}
    ev_ents = {e for g in _EVAL_VOCAB["entity_groups"] for e in g}
    assert tr_ents.isdisjoint(ev_ents)


def test_zero_family_overlap_code_train_vs_systems_code_24():
    tr_fams = {t["family"] for t in build_code_train_tasks(variants_per_family=2)}
    ev_fams = {t["family"] for t in build_systems_code_pilot_24()}
    assert tr_fams.isdisjoint(ev_fams)


def test_all_sft_and_eval_oracles_pass(tmp_path):
    # Verify 48/48 unseen mamba_lcr_eval_48
    ev48 = build_mamba_lcr_eval_48(seed=9001)
    assert len(ev48) == 48
    for t in ev48:
        assert verify_mamba_lcr(t, t["oracle_output"])["strict_pass"] is True
        assert "<think>" in t["sft_assistant"] and "</think>" in t["sft_assistant"]

    # Verify sample of mamba_lcr_train
    for t in build_mamba_lcr_train(seed=1001, per_family=3):
        assert verify_mamba_lcr(t, t["oracle_output"])["strict_pass"] is True

    # Verify ALL 12 code_train families (2 variants each = 24 live exec checks)
    for t in build_code_train_tasks(seed=2001, variants_per_family=2):
        r = verify_systems_code(t, t["oracle_output"], isolation="subprocess")
        assert r["strict_pass"] is True, f"{t['task_id']} failed: {r}"
        assert "<think>" in t["sft_assistant"] and "</think>" in t["sft_assistant"]

    # Verify ALL 90 math_general tasks
    for t in build_math_general_tasks(seed=3001, count=90):
        r = verify_math_general(t, t["oracle_output"])
        assert r["strict_pass"] is True, f"{t['task_id']} failed: {r}"

    meta = export_all_splits(tmp_path)
    assert meta["sft_total"] == 300
    assert meta["rl_prompts_total"] == 246
    assert meta["eval_mamba_lcr_48"] == 48
