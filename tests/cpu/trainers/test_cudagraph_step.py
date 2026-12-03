"""CPU unit tests for StaticSFTCudaGraphRunner eligibility gates (no GPU required)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from halo.trainers.cudagraph_step import MAX_CUDAGRAPH_TOKENS, StaticSFTCudaGraphRunner, _all_dropouts_zero


class _TinyModel(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.drop = nn.Dropout(p=dropout)
        self.config = SimpleNamespace(attention_dropout=dropout)


def _mock_trainer(*, num_processes=1, grad_accum=1, fsdp=False, cp_size=1, ep_group=False, tp_size=1, etp_size=1, liger=False, aux=False, fused_head=True):
    return SimpleNamespace(
        parallelism_config=SimpleNamespace(
            is_cp_mode=cp_size > 1,
            has_ep_group=ep_group,
            is_tp_mode=tp_size > 1,
            is_expert_tp_mode=etp_size > 1,
        ),
        accelerator=SimpleNamespace(num_processes=num_processes, scaler=None, sync_gradients=True),
        args=SimpleNamespace(
            n_gpu=1,
            gradient_accumulation_steps=grad_accum,
            fp16=False,
            use_liger_kernel=liger,
        ),
        _fsdp_wrapped=fsdp,
        _pp_runner=None,
        aux_loss_enabled=aux,
        label_smoother=None,
        compute_loss_func=None,
        _model_supports_halo_fused_head=fused_head,
        LOSS_READS_LOGITS=False,
    )


def test_all_dropouts_zero():
    assert _all_dropouts_zero(_TinyModel(0.0)) is True
    assert _all_dropouts_zero(_TinyModel(0.1)) is False


def test_env_disable_turns_off_runner(monkeypatch):
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "0")
    runner = StaticSFTCudaGraphRunner(_mock_trainer())
    assert runner._disabled is True


def test_batch_key_eligibility():
    runner = StaticSFTCudaGraphRunner(_mock_trainer())
    model = _TinyModel(0.0)
    ids = torch.zeros((1, 1024), dtype=torch.long)
    labels = torch.zeros((1, 1024), dtype=torch.long)
    mask_full = torch.ones((1, 1024), dtype=torch.long)
    mask_padded = mask_full.clone()
    mask_padded[0, :5] = 0
    pos_mono = torch.arange(1024).unsqueeze(0)
    pos_packed = torch.cat([torch.arange(512), torch.arange(512)]).unsqueeze(0)

    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels}, None) == (
        1,
        1024,
        torch.long,
        torch.long,
        False,
    )
    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels, "attention_mask": mask_full}, 500) == (
        1,
        1024,
        torch.long,
        torch.long,
        True,
    )
    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels, "attention_mask": mask_padded}, None) is None
    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels, "position_ids": pos_mono}, None) is not None
    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels, "position_ids": pos_packed}, None) is None
    assert runner._batch_key_if_eligible(model, {"input_ids": ids, "labels": labels, "pixel_values": ids}, None) is None

    big_ids = torch.zeros((1, MAX_CUDAGRAPH_TOKENS + 1), dtype=torch.long)
    assert runner._batch_key_if_eligible(model, {"input_ids": big_ids, "labels": big_ids}, None) is None


def test_static_eligibility_rejects_distributed_or_non_fused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    m = _TinyModel(0.0)
    assert StaticSFTCudaGraphRunner(_mock_trainer())._check_static_eligibility(m) is True
    assert StaticSFTCudaGraphRunner(_mock_trainer(fsdp=True))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(ep_group=True))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(cp_size=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(grad_accum=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(fused_head=False))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer())._check_static_eligibility(_TinyModel(0.05)) is False
