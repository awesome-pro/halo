#!/usr/bin/env python
"""CPU unit tests for StaticSFTCudaGraphRunner gating, single-document varlen handling, and env kill-switch."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from halo.trainers.cudagraph_step import (
    MAX_CUDAGRAPH_TOKENS,
    StaticSFTCudaGraphRunner,
    _all_dropouts_zero,
    _attention_dropouts_zero,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
