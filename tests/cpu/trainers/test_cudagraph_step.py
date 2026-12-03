#!/usr/bin/env python
"""CPU unit tests for StaticSFTCudaGraphRunner eligibility gates and trainer-level fallback (no GPU required)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.trainers.cudagraph_step import MAX_CUDAGRAPH_TOKENS, StaticSFTCudaGraphRunner, _all_dropouts_zero
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.sft import DistributedSFTTrainer


class _TinyModel(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.drop = nn.Dropout(p=dropout)
        self.config = SimpleNamespace(attention_dropout=dropout)


def _mock_trainer(
    *,
    num_processes: int = 1,
    n_gpu: int = 1,
    grad_accum: int = 1,
    fsdp: bool = False,
    pp_runner: object | None = None,
    cp_size: int = 1,
    ep_group: bool = False,
    tp_size: int = 1,
    etp_size: int = 1,
    liger: bool = False,
    aux: bool = False,
    fused_head: bool = True,
):
    return SimpleNamespace(
        parallelism_config=SimpleNamespace(
            is_cp_mode=cp_size > 1,
            has_ep_group=ep_group,
            is_tp_mode=tp_size > 1,
            is_expert_tp_mode=etp_size > 1,
        ),
        accelerator=SimpleNamespace(num_processes=num_processes, scaler=None, sync_gradients=True),
        args=SimpleNamespace(
            n_gpu=n_gpu,
            gradient_accumulation_steps=grad_accum,
            fp16=False,
            use_liger_kernel=liger,
        ),
        _fsdp_wrapped=fsdp,
        _pp_runner=pp_runner,
        aux_loss_enabled=aux,
        label_smoother=None,
        compute_loss_func=None,
        _model_supports_halo_fused_head=fused_head,
        LOSS_READS_LOGITS=False,
    )


class _EagerBaseTrainer:
    def __init__(self) -> None:
        self.eager_steps: list[dict] = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.eager_steps.append(dict(inputs))
        return torch.tensor(float(len(self.eager_steps)))


class _TrainerHarness(DistributedTrainerMixin, _EagerBaseTrainer):
    _try_static_cudagraph_step = DistributedSFTTrainer._try_static_cudagraph_step

    def __init__(self, **trainer_kwargs) -> None:
        _EagerBaseTrainer.__init__(self)
        cfg = _mock_trainer(**trainer_kwargs)
        for key, val in vars(cfg).items():
            setattr(self, key, val)
        self._cudagraph_runner = StaticSFTCudaGraphRunner(self)

    def _accumulate_unmasked_output_tokens(self, _count) -> None:
        pass

    def _extract_output_token_count(self, _inputs) -> int:
        return 0

    def _accumulate_attention_flops(self, _inputs) -> None:
        pass

    def _warn_once_on_thin_memory_margin(self) -> None:
        pass

    def _set_window_end(self, _is_end: bool) -> None:
        pass

    def _finish_fsdp2_backward(self, _model) -> None:
        pass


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
    assert StaticSFTCudaGraphRunner(_mock_trainer(num_processes=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(n_gpu=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(fsdp=True))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(ep_group=True))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(tp_size=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(etp_size=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(cp_size=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(pp_runner=object()))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(grad_accum=2))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer(fused_head=False))._check_static_eligibility(m) is False
    assert StaticSFTCudaGraphRunner(_mock_trainer())._check_static_eligibility(_TinyModel(0.05)) is False


def test_trainer_multidoc_packed_cu_seq_lens_falls_back_to_eager(monkeypatch):
    """Multi-document packed batches carrying cu_seq_lens (>1 doc per row) or restarting position_ids must
    bypass CUDA Graph capture and fall back cleanly to eager training_step."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    trainer = _TrainerHarness()
    model = _TinyModel(0.0)

    def _forbid_capture(*_args, **_kwargs):
        raise AssertionError("CUDA Graph capture must not trigger on packed multi-doc batches")

    monkeypatch.setattr(trainer._cudagraph_runner, "_capture", _forbid_capture)

    ids = torch.ones((1, 1024), dtype=torch.long)
    labels = torch.ones((1, 1024), dtype=torch.long)
    packed_cu_seq_lens_batch = {
        "input_ids": ids,
        "labels": labels,
        "position_ids": torch.cat([torch.arange(512), torch.arange(512)]).unsqueeze(0),
        "cu_seq_lens_q": torch.tensor([0, 512, 1024], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 512, 1024], dtype=torch.int32),
        "max_length_q": 512,
        "max_length_k": 512,
    }
    cu_seq_lens_only_batch = {
        "input_ids": ids,
        "labels": labels,
        "cu_seq_lens_q": torch.tensor([0, 384, 768, 1024], dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 384, 768, 1024], dtype=torch.int32),
        "max_length_q": 384,
        "max_length_k": 384,
    }

    # Run past the step-3 capture threshold for both multi-doc batch encodings.
    for step_idx in range(4):
        loss = trainer.training_step(model, packed_cu_seq_lens_batch)
        assert loss.item() == float(step_idx + 1)
    for step_idx in range(4):
        loss = trainer.training_step(model, cu_seq_lens_only_batch)
        assert loss.item() == float(step_idx + 5)

    assert len(trainer.eager_steps) == 8
    assert trainer._cudagraph_runner._captured is None
    assert trainer._cudagraph_runner._shape_counts == {}


@pytest.mark.parametrize(
    "dist_kwargs",
    [
        {"num_processes": 2},
        {"num_processes": 8, "fsdp": True},
        {"num_processes": 4, "ep_group": True},
        {"num_processes": 2, "fsdp": True, "ep_group": True},
        {"n_gpu": 2},
        {"tp_size": 2},
        {"etp_size": 2},
        {"cp_size": 2},
    ],
)
def test_world_size_gt_1_and_distributed_fallback_gating(monkeypatch, dist_kwargs):
    """Multi-GPU (world_size > 1) and FSDP2/EP/TP/CP configurations must disable single-GPU CUDA Graphs
    and execute every training_step eagerly."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("HALO_SFT_CUDAGRAPH", "1")
    trainer = _TrainerHarness(**dist_kwargs)
    model = _TinyModel(0.0)

    def _forbid_capture(*_args, **_kwargs):
        raise AssertionError(f"CUDA Graph capture must be disabled for {dist_kwargs}")

    monkeypatch.setattr(trainer._cudagraph_runner, "_capture", _forbid_capture)

    valid_single_doc = {
        "input_ids": torch.ones((1, 1024), dtype=torch.long),
        "labels": torch.ones((1, 1024), dtype=torch.long),
        "attention_mask": torch.ones((1, 1024), dtype=torch.long),
        "position_ids": torch.arange(1024).unsqueeze(0),
    }

    for step_idx in range(4):
        loss = trainer.training_step(model, valid_single_doc)
        assert loss.item() == float(step_idx + 1)

    assert trainer._cudagraph_runner._disabled is True
    assert trainer._cudagraph_runner._eligible_static is False
    assert trainer._cudagraph_runner._captured is None
    assert len(trainer.eager_steps) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
