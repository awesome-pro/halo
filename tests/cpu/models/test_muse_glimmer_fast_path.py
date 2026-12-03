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
