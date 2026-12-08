#!/usr/bin/env python
"""CPU unit tests for StaticSFTCudaGraphRunner gating, single-document varlen handling, and env kill-switch."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.trainers.cudagraph_step import (
    MAX_CUDAGRAPH_TOKENS,
    StaticSFTCudaGraphRunner,
    _all_dropouts_zero,
    _all_non_lora_dropouts_zero,
    _attention_dropouts_zero,
    _can_use_split_cg,
    _CapturedGraph,
    _single_document_varlen_ok,
)


def _dummy_trainer(*, sync_gradients: bool = True):
    return types.SimpleNamespace(
        accelerator=types.SimpleNamespace(num_processes=1, scaler=None, sync_gradients=sync_gradients),
        args=types.SimpleNamespace(n_gpu=1, gradient_accumulation_steps=1, fp16=False, use_liger_kernel=False),
        parallelism_config=types.SimpleNamespace(
            is_cp_mode=False, has_ep_group=False, is_tp_mode=False, is_expert_tp_mode=False
        ),
        _fsdp_wrapped=False,
        _pp_runner=None,
        aux_loss_enabled=False,
        label_smoother=None,
        compute_loss_func=None,
        _model_supports_halo_fused_head=True,
        LOSS_READS_LOGITS=False,
    )


def test_single_document_varlen_gate():
    assert _single_document_varlen_ok({}, batch=2, seq_len=16)
    one_doc = {
        "cu_seq_lens_q": torch.tensor([0, 16], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 16], dtype=torch.int32),
        "max_length_q": 16,
        "max_length_k": 16,
    }
    assert _single_document_varlen_ok(one_doc, batch=1, seq_len=16)
    assert not _single_document_varlen_ok(one_doc, batch=2, seq_len=16)
    two_docs = {
        "cu_seq_lens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 8, 16], dtype=torch.int32),
        "max_length_q": 8,
        "max_length_k": 8,
    }
    assert not _single_document_varlen_ok(two_docs, batch=1, seq_len=16)
    short_doc = {
        "cu_seq_lens_q": torch.tensor([0, 12], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 12], dtype=torch.int32),
        "max_length_q": 12,
        "max_length_k": 12,
    }
    assert not _single_document_varlen_ok(short_doc, batch=1, seq_len=16)


def test_batch_key_eligibility_and_env_switch(monkeypatch):
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "0")
    runner_off = StaticSFTCudaGraphRunner(_dummy_trainer())
    assert runner_off._disabled

    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    runner = StaticSFTCudaGraphRunner(_dummy_trainer())
    model = nn.Linear(4, 4)
    ids = torch.ones((1, 16), dtype=torch.long)
    labels = torch.ones((1, 16), dtype=torch.long)
    inputs = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": torch.ones_like(ids),
        "cu_seq_lens_q": torch.tensor([0, 16], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 16], dtype=torch.int32),
        "max_length_q": 16,
        "max_length_k": 16,
    }
    assert runner._batch_key_if_eligible(model, inputs, None) == (1, 16, torch.long, torch.long, False)

    # Padded attention_mask rejected.
    padded = dict(inputs, attention_mask=torch.tensor([[1] * 15 + [0]]))
    assert runner._batch_key_if_eligible(model, padded, None) is None

    # Extra multimodal key rejected.
    vlm = dict(inputs, pixel_values=torch.zeros(1, 3))
    assert runner._batch_key_if_eligible(model, vlm, None) is None

    # Over MAX_CUDAGRAPH_TOKENS rejected.
    big = {"input_ids": torch.ones((1, MAX_CUDAGRAPH_TOKENS + 1), dtype=torch.long), "labels": torch.ones((1, MAX_CUDAGRAPH_TOKENS + 1), dtype=torch.long)}
    assert runner._batch_key_if_eligible(model, big, None) is None


def test_all_dropouts_zero_and_attention_dropout_checks():
    m_ok = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.0))
    m_lora_drop = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.05))
    assert _all_dropouts_zero(m_ok)
    assert not _all_dropouts_zero(m_lora_drop)
    assert _attention_dropouts_zero(m_lora_drop)

    m_attn_drop = nn.Linear(4, 4)
    m_attn_drop.attention_dropout = 0.1
    assert not _attention_dropouts_zero(m_attn_drop)
    assert not _all_dropouts_zero(m_attn_drop)


def test_non_lora_dropout_and_split_cg_eligibility():
    class _FakeLoRA(nn.Module):
        def __init__(self, p: float):
            super().__init__()
            self.base_layer = nn.Linear(4, 4, bias=False)
            self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p)})

    # Only LoRA dropout is non-zero -> _all_non_lora_dropouts_zero is True!
    m_lora_only = nn.Sequential(_FakeLoRA(0.05))
    assert not _all_dropouts_zero(m_lora_only)
    assert _all_non_lora_dropouts_zero(m_lora_only)

    # Extra non-LoRA backbone dropout -> _all_non_lora_dropouts_zero is False!
    m_mixed = nn.Sequential(_FakeLoRA(0.05), nn.Dropout(0.05))
    assert not _all_non_lora_dropouts_zero(m_mixed)

    # Non-Muse model is not eligible for Split-CG.
    assert not _can_use_split_cg(m_lora_only)

    # Real MuseGlimmerForConditionalGeneration (and PEFT LoRA with dropout=0.05) IS eligible for Split-CG.
    cfg = MuseGlimmerConfig(
        image_token_id=98,
        video_token_id=99,
        out_hidden_size=32,
        projector_hidden_size=32,
        projector_hidden_act="gelu",
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 4,
            "layer_types": ["full_attention"],
            "layer_rope_theta": [0],
            "output_multiplier": 0.196,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "tie_word_embeddings": False,
            "attention_dropout": 0.0,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "merge_size": 2,
            "layer_types": ["full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )
    muse_base = MuseGlimmerForConditionalGeneration(cfg)
    assert _can_use_split_cg(muse_base)
    muse_lora = get_peft_model(
        muse_base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=["q_proj", "down_proj"], bias="none"),
    )
    assert _can_use_split_cg(muse_lora)


def test_cpu_preverification_skips_device_sync_and_precomputes_active_idx(monkeypatch):
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    runner = StaticSFTCudaGraphRunner(_dummy_trainer())
    model = nn.Linear(4, 4)

    ids = torch.ones((1, 16), dtype=torch.long)
    labels = torch.ones((1, 16), dtype=torch.long)
    labels[:, :8] = -100
    cpu_inputs = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": torch.ones_like(ids),
        "position_ids": torch.arange(16, dtype=torch.long).unsqueeze(0),
        "cu_seq_lens_q": torch.tensor([0, 16], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 16], dtype=torch.int32),
        "max_length_q": 16,
        "max_length_k": 16,
    }
    prepared = dict(cpu_inputs)
    runner.prepare_cpu_batch_hints(cpu_inputs, prepared)

    # Replace attention_mask in prepared with a poisoned tensor that raises if .all() is called —
    # proving _batch_key_if_eligible uses the CPU-preverified cache with ZERO tensor sync!
    class _ForbiddenMask:
        shape = (1, 16)

        def all(self):
            raise AssertionError("Should not inspect attention_mask again when CPU-preverified!")

    prepared["attention_mask"] = _ForbiddenMask()
    key = runner._batch_key_if_eligible(model, prepared, None)
    assert key == (1, 16, torch.long, torch.long, False)

    # Active indices were precomputed on CPU for the 8 unmasked shifted labels.
    active_idx = runner._pop_precomputed_active_idx(labels)
    assert active_idx is not None and active_idx.numel() == 8


def test_recapture_guard_prevents_alternating_shape_thrashing(monkeypatch):
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    runner = StaticSFTCudaGraphRunner(_dummy_trainer(), max_recaptures=1)
    runner._eligible_static = True
    model = nn.Linear(4, 4)

    captured_keys: list[tuple] = []
    replayed_keys: list[tuple] = []

    def _fake_capture(m, key, inputs, num_items):
        captured_keys.append(key)
        return _CapturedGraph(
            key=key,
            graph=types.SimpleNamespace(replay=lambda: None),
            static_input_ids=inputs["input_ids"].clone(),
            static_labels=inputs["labels"].clone(),
            static_num_items=None,
            static_loss=torch.tensor(1.0),
            static_metrics=None,
            trainable_params=(),
            static_grads=(),
        )

    def _fake_replay(cap, inputs, num_items):
        replayed_keys.append(cap.key)
        return torch.tensor(1.0)

    monkeypatch.setattr(runner, "_capture", _fake_capture)
    monkeypatch.setattr(runner, "_replay_single", _fake_replay)

    batch_a = {"input_ids": torch.ones((1, 16), dtype=torch.long), "labels": torch.ones((1, 16), dtype=torch.long)}
    batch_b = {"input_ids": torch.ones((1, 32), dtype=torch.long), "labels": torch.ones((1, 32), dtype=torch.long)}

    # Shape A: steps 1-2 eager, step 3 captures A (recaptures=0), step 4 replays A.
    assert runner.try_step(model, batch_a) is None
    assert runner.try_step(model, batch_a) is None
    assert runner.try_step(model, batch_a) is not None
    assert runner.try_step(model, batch_a) is not None
    assert len(captured_keys) == 1 and runner._recaptures == 0

    # Shape B: steps 1-2 eager, step 3 recaptures B (recaptures=1 == max_recaptures).
    assert runner.try_step(model, batch_b) is None
    assert runner.try_step(model, batch_b) is None
    assert runner.try_step(model, batch_b) is not None
    assert len(captured_keys) == 2 and runner._recaptures == 1

    # Shape A returns: exceeds max_recaptures=1 -> disables CG cleanly instead of thrashing!
    assert runner.try_step(model, batch_a) is None
    assert runner._disabled is True
    assert runner._captured is None
    assert len(captured_keys) == 2


def test_capture_oom_fallback_disables_and_clears_grads(monkeypatch):
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    runner = StaticSFTCudaGraphRunner(_dummy_trainer())
    runner._eligible_static = True
    model = nn.Linear(4, 4)

    def _oom_capture(m, key, inputs, num_items):
        runner._disabled = True
        for p in m.parameters():
            p.grad = None
        return None

    monkeypatch.setattr(runner, "_capture", _oom_capture)
    batch = {"input_ids": torch.ones((1, 16), dtype=torch.long), "labels": torch.ones((1, 16), dtype=torch.long)}
    assert runner.try_step(model, batch) is None
    assert runner.try_step(model, batch) is None
    assert runner.try_step(model, batch) is None
    assert runner._disabled is True
    assert all(p.grad is None for p in model.parameters())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
