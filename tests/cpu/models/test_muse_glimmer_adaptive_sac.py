#!/usr/bin/env python
"""CPU unit tests for 2-level Adaptive Hybrid SAC (budget math across H100/H200/B200/B300 and 4k-64k shapes,
and exact Level-1 Skip-down_proj autograd gradient parity on a tiny Muse-Glimmer LoRA layer)."""

from __future__ import annotations

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

import halo.models.adaptive_sac as adaptive_sac_mod
from halo.kernels.fast_lora import philox_seed_context
from halo.models.adaptive_sac import (
    adaptive_sac_enabled,
    can_use_skip_down_proj,
    plan_adaptive_sac,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches

_GIB = 1024**3


def _tiny_muse_lora_model(*, lora_dropout: float = 0.0) -> MuseGlimmerForConditionalGeneration:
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
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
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
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "merge_size": 2,
            "layer_types": ["full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )
    torch.manual_seed(0)
    base = MuseGlimmerForConditionalGeneration(cfg).float()
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=lora_dropout,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    # Initialize lora_B non-zero so gradients flow through both A and B on step 1!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(mean=0.0, std=0.05)
    return model


@pytest.mark.parametrize(
    ("gpu_name", "total_gib", "alloc_gib", "num_tokens"),
    [
        # Tight 80 GiB H100: must smoothly drop to 0/0 on medium/large shapes and never OOM.
        ("H100-80G", 80, 55, 4096),
        ("H100-80G", 80, 55, 16384),
        ("H100-80G", 80, 55, 32768),
        ("H100-80G", 80, 55, 65536),
        # 141 GiB H200
        ("H200-141G", 141, 55, 4096),
        ("H200-141G", 141, 55, 8192),
        ("H200-141G", 141, 55, 16384),
        ("H200-141G", 141, 55, 32768),
        ("H200-141G", 141, 55, 65536),
        # 180 GiB B200 (BF16 base = 55 GiB, FP8 base = 30 GiB)
        ("B200-180G-BF16", 180, 55, 4096),
        ("B200-180G-BF16", 180, 55, 8192),
        ("B200-180G-BF16", 180, 55, 16384),
        ("B200-180G-BF16", 180, 55, 32768),
        ("B200-180G-BF16", 180, 55, 65536),
        ("B200-180G-FP8", 180, 30, 32768),
        # 270 GiB B300
        ("B300-270G", 270, 55, 16384),
        ("B300-270G", 270, 55, 32768),
        ("B300-270G", 270, 55, 65536),
    ],
)
def test_adaptive_sac_planner_budget_invariants(gpu_name, total_gib, alloc_gib, num_tokens):
    plan = plan_adaptive_sac(
        num_layers=52,
        num_tokens=num_tokens,
        total_memory_bytes=int(total_gib * _GIB),
        current_allocated_bytes=int(alloc_gib * _GIB),
    )
    assert plan.n_full + plan.n_skip_down + plan.n_ckpt == 52
    assert plan.n_full >= 0 and plan.n_skip_down >= 0 and plan.n_ckpt >= 0
    assert plan.estimated_extra_bytes <= plan.usable_budget_bytes
    # Total projected peak (allocated + extra + safety_margin) must stay <= 80% total_memory whenever usable > 0.
    if plan.usable_budget_bytes > 0:
        assert int(alloc_gib * _GIB) + plan.estimated_extra_bytes + plan.safety_margin_bytes <= int(
            0.80 * total_gib * _GIB
        )

    # Layer mode assignment check: top layers are full, middle are skip_down, bottom are ckpt.
    modes = [plan.layer_mode(i) for i in range(52)]
    assert modes.count("full") == plan.n_full
    assert modes.count("skip_down") == plan.n_skip_down
    assert modes.count("ckpt") == plan.n_ckpt
    assert modes == ["ckpt"] * plan.n_ckpt + ["skip_down"] * plan.n_skip_down + ["full"] * plan.n_full


def test_adaptive_sac_specific_gpu_profiles_and_monotonicity():
    # H100 80 GiB at 32k and 64k: must drop smoothly to 0 full, 0 skip_down (zero OOM risk).
    for toks in (16384, 32768, 65536):
        p_h100 = plan_adaptive_sac(
            num_layers=52,
            num_tokens=toks,
            total_memory_bytes=80 * _GIB,
            current_allocated_bytes=55 * _GIB,
        )
        assert p_h100.n_full == 0 and p_h100.n_skip_down == 0 and p_h100.n_ckpt == 52

    # H200 141 GiB: 4k fits all 52 full; 32k upgrades all 52 to at least skip_down + several full; monotonic.
    p_h200_4k = plan_adaptive_sac(num_layers=52, num_tokens=4096, total_memory_bytes=141 * _GIB, current_allocated_bytes=55 * _GIB)
    p_h200_8k = plan_adaptive_sac(num_layers=52, num_tokens=8192, total_memory_bytes=141 * _GIB, current_allocated_bytes=55 * _GIB)
    p_h200_16k = plan_adaptive_sac(num_layers=52, num_tokens=16384, total_memory_bytes=141 * _GIB, current_allocated_bytes=55 * _GIB)
    p_h200_32k = plan_adaptive_sac(num_layers=52, num_tokens=32768, total_memory_bytes=141 * _GIB, current_allocated_bytes=55 * _GIB)
    p_h200_64k = plan_adaptive_sac(num_layers=52, num_tokens=65536, total_memory_bytes=141 * _GIB, current_allocated_bytes=55 * _GIB)
    assert p_h200_4k.n_full == 52
    assert p_h200_4k.n_full >= p_h200_8k.n_full >= p_h200_16k.n_full >= p_h200_32k.n_full >= p_h200_64k.n_full
    assert p_h200_32k.n_skip_down + p_h200_32k.n_full == 52
    assert p_h200_32k.n_full >= 2

    # B200 180 GiB: FP8 freeing 25 GiB must strictly unlock more full uncheckpointed layers at 32k.
    p_b200_bf16 = plan_adaptive_sac(num_layers=52, num_tokens=32768, total_memory_bytes=180 * _GIB, current_allocated_bytes=55 * _GIB)
    p_b200_fp8 = plan_adaptive_sac(num_layers=52, num_tokens=32768, total_memory_bytes=180 * _GIB, current_allocated_bytes=30 * _GIB)
    assert p_b200_fp8.n_full > p_b200_bf16.n_full

    # B300 270 GiB: 8k fits 52/52 full; 16k gets >= 40 full (all 52 >= skip_down); 32k gets >= 18 full.
    p_b300_8k = plan_adaptive_sac(num_layers=52, num_tokens=8192, total_memory_bytes=270 * _GIB, current_allocated_bytes=55 * _GIB)
    p_b300_16k = plan_adaptive_sac(num_layers=52, num_tokens=16384, total_memory_bytes=270 * _GIB, current_allocated_bytes=55 * _GIB)
    p_b300_32k = plan_adaptive_sac(num_layers=52, num_tokens=32768, total_memory_bytes=270 * _GIB, current_allocated_bytes=55 * _GIB)
    assert p_b300_8k.n_full == 52
    assert p_b300_16k.n_full >= 40 and p_b300_16k.n_ckpt == 0
    assert p_b300_32k.n_full >= 18


def test_adaptive_sac_env_switch(monkeypatch):
    monkeypatch.delenv("HALO_ADAPTIVE_SAC", raising=False)
    assert adaptive_sac_enabled() is True
    monkeypatch.setenv("HALO_ADAPTIVE_SAC", "0")
    assert adaptive_sac_enabled() is False
    monkeypatch.setenv("HALO_ADAPTIVE_SAC", "1")
    assert adaptive_sac_enabled() is True


@pytest.mark.parametrize("require_input_grad", [True, False], ids=["with_dx", "layer0_dead_dx"])
def test_skip_down_proj_layer_exact_gradient_parity_vs_uncheckpointed_and_ckpt(
    monkeypatch, require_input_grad
):
    """Level-1 Skip-down_proj must match both uncheckpointed and standard checkpointed decoder layer outputs
    and ALL LoRA parameter gradients to FP32 precision, while calling down_proj forward ONCE (never recomputing)."""
    apply_muse_glimmer_patches()
    ref_model = _tiny_muse_lora_model(lora_dropout=0.0).train()
    ckpt_model = copy.deepcopy(ref_model).train()
    sac_model = copy.deepcopy(ref_model).train()

    ckpt_model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Enable skip_down mode on layer 0 of sac_model.
    ref_layer = ref_model.base_model.model.model.language_model.layers[0]
    ckpt_layer = ckpt_model.base_model.model.model.language_model.layers[0]
    sac_layer = sac_model.base_model.model.model.language_model.layers[0]
    assert can_use_skip_down_proj(sac_layer, allow_cpu=True)
    sac_layer._halo_sac_mode = "skip_down"
    sac_layer.gradient_checkpointing = False

    # Count forward calls to swiglu_down_lora_fwd_no_grad to prove down_proj is NEVER recomputed in backward.
    down_fwd_calls = 0
    orig_down_fwd = adaptive_sac_mod.swiglu_down_lora_fwd_no_grad

    def _spy_down_fwd(*args, **kwargs):
        nonlocal down_fwd_calls
        down_fwd_calls += 1
        return orig_down_fwd(*args, **kwargs)

    monkeypatch.setattr(adaptive_sac_mod, "swiglu_down_lora_fwd_no_grad", _spy_down_fwd)

    torch.manual_seed(42)
    B, S, H = 2, 6, 32
    x_base = torch.randn(B, S, H)
    pos_ids = torch.arange(S).unsqueeze(0).expand(B, S)
    pos_emb = ref_model.base_model.model.model.language_model.rotary_emb(x_base, pos_ids)
    grad_out = torch.randn(B, S, H) * 0.01

    x_ref = x_base.clone().requires_grad_(require_input_grad)
    x_ckpt = x_base.clone().requires_grad_(require_input_grad)
    x_sac = x_base.clone().requires_grad_(require_input_grad)

    y_ref = ref_layer(x_ref, position_embeddings=pos_emb, position_ids=pos_ids)
    y_ckpt = ckpt_layer(x_ckpt, position_embeddings=pos_emb, position_ids=pos_ids)
    y_sac = sac_layer(x_sac, position_embeddings=pos_emb, position_ids=pos_ids)

    assert down_fwd_calls == 1
    torch.testing.assert_close(y_sac, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_sac, y_ckpt, atol=1e-5, rtol=1e-5)

    y_ref.backward(grad_out)
    y_ckpt.backward(grad_out)
    y_sac.backward(grad_out)

    # Critical check: backward MUST NOT call down_proj forward again!
    assert down_fwd_calls == 1

    if require_input_grad:
        torch.testing.assert_close(x_sac.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(x_sac.grad, x_ckpt.grad, atol=1e-5, rtol=1e-4)
    else:
        assert x_sac.grad is None

    ref_params = dict(ref_layer.named_parameters())
    ckpt_params = dict(ckpt_layer.named_parameters())
    checked_trainable = 0
    for name, p in sac_layer.named_parameters():
        if p.requires_grad:
            checked_trainable += 1
            assert p.grad is not None, f"Missing grad on {name}"
            torch.testing.assert_close(p.grad, ref_params[name].grad, atol=1e-5, rtol=1e-4, msg=name)
            torch.testing.assert_close(p.grad, ckpt_params[name].grad, atol=1e-5, rtol=1e-4, msg=name)
        else:
            assert p.grad is None, name
    # 7 LoRA projections * 2 (lora_A + lora_B) = 14 trainable params per layer!
    assert checked_trainable == 14


def test_skip_down_proj_with_philox_dropout_finite_and_deterministic():
    """Level-1 Skip-down_proj with non-zero LoRA dropout=0.05 produces bit-identical outputs and gradients
    under the same Philox seed tensor, and distinct outputs when the step counter advances."""
    apply_muse_glimmer_patches()
    m1 = _tiny_muse_lora_model(lora_dropout=0.05).train()
    l1 = m1.base_model.model.model.language_model.layers[0]
    l1._halo_sac_mode = "skip_down"

    torch.manual_seed(7)
    x = torch.randn(2, 6, 32)
    pos_ids = torch.arange(6).unsqueeze(0).expand(2, 6)
    pos_emb = m1.base_model.model.model.language_model.rotary_emb(x, pos_ids)
    dy = torch.randn(2, 6, 32) * 0.01
    seed_t = torch.tensor([123456789], dtype=torch.int64)

    x1 = x.clone().requires_grad_(True)
    torch.manual_seed(99)
    with philox_seed_context(seed_t):
        y1 = l1(x1, position_embeddings=pos_emb, position_ids=pos_ids)
        y1.backward(dy)
    g1 = {n: p.grad.clone() for n, p in l1.named_parameters() if p.requires_grad}

    l1.zero_grad(set_to_none=True)
    x2 = x.clone().requires_grad_(True)
    torch.manual_seed(99)
    with philox_seed_context(seed_t):
        y2 = l1(x2, position_embeddings=pos_emb, position_ids=pos_ids)
        y2.backward(dy)
    g2 = {n: p.grad.clone() for n, p in l1.named_parameters() if p.requires_grad}

    torch.testing.assert_close(y1, y2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x1.grad, x2.grad, atol=0.0, rtol=0.0)
    for name in g1:
        assert torch.isfinite(g1[name]).all(), name
        torch.testing.assert_close(g1[name], g2[name], atol=0.0, rtol=0.0, msg=name)

    # Advancing Philox step counter by +1 must produce a fresh dropout mask (different output).
    l1.zero_grad(set_to_none=True)
    x3 = x.clone().requires_grad_(True)
    torch.manual_seed(99)
    with philox_seed_context(seed_t + 1):
        y3 = l1(x3, position_embeddings=pos_emb, position_ids=pos_ids)
    assert not torch.equal(y1, y3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
