#!/usr/bin/env python
"""CPU end-to-end parity tests for Muse Glimmer family patches: fused skip_logits head, text/packed/padded paths,
graph-safe placeholder replacement, lazy vision offload/restore state, and untouched Liger spec."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.models.families.muse_glimmer import (
    UPSTREAM_COND_GEN_FORWARD,
    _can_offload_vision_modules,
    _vision_submodules,
    apply_muse_glimmer_patches,
    ensure_vision_modules_on_device,
)


def _tiny_muse_model() -> MuseGlimmerForConditionalGeneration:
    cfg = MuseGlimmerConfig(
        image_token_id=98,
        video_token_id=99,
        out_hidden_size=128,
        projector_hidden_size=32,
        projector_hidden_act="gelu",
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "tie_word_embeddings": False,
            "attention_dropout": 0.0,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "merge_size": 2,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(cfg).float()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    return model


def test_patched_skip_logits_matches_full_logits_and_grads():
    apply_muse_glimmer_patches()
    # Idempotent re-application must be a no-op.
    apply_muse_glimmer_patches()
    assert getattr(MuseGlimmerForConditionalGeneration, "_halo_fused_head_skip_logits", False)

    ref_model = _tiny_muse_model().train()
    patched_model = copy.deepcopy(ref_model).train()

    torch.manual_seed(7)
    input_ids = torch.randint(1, 90, (2, 10))
    # Include a placeholder token ID in text to exercise graph-safe torch.where replacement.
    input_ids[0, 3] = 98
    labels = input_ids.clone()
    labels[:, :4] = -100

    # Compare full logits via upstream forward vs patched skip_logits=False.
    out_up = UPSTREAM_COND_GEN_FORWARD(ref_model, input_ids=input_ids, labels=labels, use_cache=False)
    out_full = patched_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    torch.testing.assert_close(out_full.logits, out_up.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_full.loss, out_up.loss, atol=1e-6, rtol=1e-6)

    # Compare patched skip_logits=True loss, metrics, and every parameter gradient.
    out_up.loss.backward()
    out_fused = patched_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    assert out_fused.logits is None
    assert hasattr(out_fused, "_halo_token_metrics")
    correct, entropy, tokens = out_fused._halo_token_metrics
    assert tokens.item() == int((labels[:, 1:] != -100).sum())
    torch.testing.assert_close(out_fused.loss, out_up.loss, atol=1e-6, rtol=1e-6)

    out_fused.loss.backward()
    ref_params = dict(ref_model.named_parameters())
    for name, p in patched_model.named_parameters():
        if ref_params[name].grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, ref_params[name].grad, atol=1e-5, rtol=1e-4, msg=name)


def test_packed_documents_stay_isolated_after_patches():
    apply_muse_glimmer_patches()
    model = _tiny_muse_model().eval()
    torch.manual_seed(11)
    doc_a1 = torch.randint(1, 90, (1, 5))
    doc_a2 = (doc_a1 + 1) % 90 + 1
    doc_b = torch.randint(1, 90, (1, 6))
    pos = torch.cat([torch.arange(5), torch.arange(6)]).unsqueeze(0)
    with torch.no_grad():
        alone = model(input_ids=doc_b, use_cache=False).logits[0]
        p1 = model(input_ids=torch.cat([doc_a1, doc_b], dim=1), position_ids=pos, use_cache=False).logits[0, 5:]
        p2 = model(input_ids=torch.cat([doc_a2, doc_b], dim=1), position_ids=pos, use_cache=False).logits[0, 5:]
    assert torch.equal(p1, p2)
    torch.testing.assert_close(p1, alone, atol=1e-5, rtol=1e-5)


def test_vision_offload_guards_and_multimodal_restore_flag():
    apply_muse_glimmer_patches()
    model = _tiny_muse_model().eval()
    # On CPU, _can_offload_vision_modules returns None (nothing on CUDA).
    assert _can_offload_vision_modules(model.model) is None
    # Calling get_image_features must mark vision as used and return features matching stock.
    pixel_values = torch.randn(16, 2 * 3 * 14 * 14)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    out = model.model.get_image_features(pixel_values, grid)
    assert getattr(model.model, "_halo_vision_used", False) is True
    assert len(out.pooler_output) == 1 and out.pooler_output[0].shape == (4, 32)
    # ensure_vision_modules_on_device is a clean no-op when already on target device.
    ensure_vision_modules_on_device(model.model, torch.device("cpu"))


def test_text_only_step_then_multimodal_forward_reloads_vision_and_matches_upstream(monkeypatch):
    """Sequential text-only forward+backward step followed by a multimodal (pixel_values != None) forward+backward
    step must transparently trigger vision-tower reload and preserve exact logits, loss, and gradient parity."""
    apply_muse_glimmer_patches()
    ref_model = _tiny_muse_model().train()
    patched_model = copy.deepcopy(ref_model).train()

    # Freeze vision submodules on both models to match single-GPU text LoRA SFT.
    for m in (ref_model, patched_model):
        for sub in _vision_submodules(m.model):
            for p in sub.parameters():
                p.requires_grad_(False)

    # Step 1: Text-only forward + backward (skip_logits=True).
    torch.manual_seed(23)
    text_ids = torch.randint(1, 90, (2, 10))
    text_labels = text_ids.clone()
    text_labels[:, :4] = -100

    out_ref_text = UPSTREAM_COND_GEN_FORWARD(ref_model, input_ids=text_ids, labels=text_labels, use_cache=False)
    out_ref_text.loss.backward()

    out_patched_text = patched_model(input_ids=text_ids, labels=text_labels, use_cache=False, skip_logits=True)
    out_patched_text.loss.backward()

    torch.testing.assert_close(out_patched_text.loss, out_ref_text.loss, atol=1e-6, rtol=1e-6)
    ref_params = dict(ref_model.named_parameters())
    for name, p in patched_model.named_parameters():
        if ref_params[name].grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, ref_params[name].grad, atol=1e-5, rtol=1e-4, msg=name)

    assert getattr(patched_model.model, "_halo_vision_used", False) is False

    # Simulate an offloaded vision tower and spy on transparent reload inside get_image_features.
    ref_model.zero_grad(set_to_none=True)
    patched_model.zero_grad(set_to_none=True)
    patched_model.model._halo_vision_offloaded_device = torch.device("cuda", 0)

    reload_calls: list[torch.device] = []
    orig_ensure = ensure_vision_modules_on_device

    def _spy_ensure(muse_model, device):
        if muse_model is patched_model.model:
            reload_calls.append(device)
        orig_ensure(muse_model, device)
        if muse_model is patched_model.model:
            muse_model._halo_vision_offloaded_device = None

    monkeypatch.setattr("halo.models.families.muse_glimmer.ensure_vision_modules_on_device", _spy_ensure)

    # Step 2: Multimodal forward + backward with pixel_values != None (4 merged image tokens for grid [1, 4, 4]).
    torch.manual_seed(29)
    mm_ids = torch.randint(1, 90, (1, 10))
    mm_ids[0, 2:6] = 98  # image_token_id
    mm_labels = mm_ids.clone()
    mm_labels[:, :6] = -100
    pixel_values = torch.randn(16, 2 * 3 * 14 * 14)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)

    out_ref_mm = UPSTREAM_COND_GEN_FORWARD(
        ref_model,
        input_ids=mm_ids,
        pixel_values=pixel_values,
        image_grid_thw=grid,
        labels=mm_labels,
        use_cache=False,
    )
    out_patched_mm_full = patched_model(
        input_ids=mm_ids,
        pixel_values=pixel_values,
        image_grid_thw=grid,
        labels=mm_labels,
        use_cache=False,
        skip_logits=False,
    )
    assert reload_calls == [pixel_values.device]
    assert getattr(patched_model.model, "_halo_vision_used", False) is True
    assert patched_model.model._halo_vision_offloaded_device is None
    assert _can_offload_vision_modules(patched_model.model) is None
    torch.testing.assert_close(out_patched_mm_full.logits, out_ref_mm.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_patched_mm_full.loss, out_ref_mm.loss, atol=1e-6, rtol=1e-6)

    # Also verify skip_logits=True fused head backward parity on the multimodal batch.
    out_ref_mm.loss.backward()
    out_patched_mm_fused = patched_model(
        input_ids=mm_ids,
        pixel_values=pixel_values,
        image_grid_thw=grid,
        labels=mm_labels,
        use_cache=False,
        skip_logits=True,
    )
    assert out_patched_mm_fused.logits is None
    torch.testing.assert_close(out_patched_mm_fused.loss, out_ref_mm.loss, atol=1e-6, rtol=1e-6)
    out_patched_mm_fused.loss.backward()
    for name, p in patched_model.named_parameters():
        if ref_params[name].grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, ref_params[name].grad, atol=1e-5, rtol=1e-4, msg=name)

    # Directly verify ensure_vision_modules_on_device moves every vision submodule when device differs.
    moved_subs: list[tuple[int, torch.device]] = []
    target_dev = torch.device("meta")
    patched_model.model._halo_vision_offloaded_device = target_dev
    for idx, sub in enumerate(_vision_submodules(patched_model.model)):
        monkeypatch.setattr(sub, "to", lambda dev, _i=idx: moved_subs.append((_i, dev)) or sub)
    orig_ensure(patched_model.model, target_dev)
    assert moved_subs == [(i, target_dev) for i in range(len(_vision_submodules(patched_model.model)))]
    assert patched_model.model._halo_vision_offloaded_device is None


def test_patched_nonreentrant_gradient_checkpointing_matches_uncheckpointed():
    apply_muse_glimmer_patches()
    ref_model = _tiny_muse_model().train()
    gc_model = copy.deepcopy(ref_model).train()
    gc_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    torch.manual_seed(19)
    input_ids = torch.randint(1, 90, (2, 10))
    labels = input_ids.clone()
    labels[:, :3] = -100

    out_ref = ref_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    out_ref.loss.backward()
    out_gc = gc_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    out_gc.loss.backward()

    torch.testing.assert_close(out_gc.loss, out_ref.loss, atol=1e-6, rtol=1e-6)
    ref_params = dict(ref_model.named_parameters())
    for name, p in gc_model.named_parameters():
        if ref_params[name].grad is None:
            assert p.grad is None, name
        else:
            torch.testing.assert_close(p.grad, ref_params[name].grad, atol=1e-5, rtol=1e-5, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
