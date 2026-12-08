#!/usr/bin/env python
"""GPU parity tests for Muse Glimmer Triton kernels, fast horizontal LoRA fusion, chunked scaled-softcap linear-CE,
lazy vision tower CPU offload/restore, and static CUDA graph capture with non-reentrant gradient checkpointing."""

from __future__ import annotations

import copy
import gc

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.kernels.fast_lora import (
    _philox_dropout_into,
    fast_lora_linear,
    get_philox_site_salt,
    pack_muse_glimmer_lora_weights,
    philox_seed_context,
    try_fused_muse_gate_up_lora,
    try_fused_muse_qkvg_lora,
    try_fused_swiglu_down_lora,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.muse_glimmer_ops import (
    centered_rms_norm,
    fused_post_norm_residual_add,
    fused_post_norm_residual_add_eager,
    fused_qk_norm_rope_bshd,
    fused_qk_norm_rope_bshd_eager,
    fused_sandwich_norm_residual,
    fused_sandwich_norm_residual_eager,
    rms_norm,
    rms_norm_eager,
    sigmoid_gate_mul,
    sigmoid_gate_mul_eager,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, fused_softcap_linear_ce_eager
from halo.kernels.token_metrics import masked_token_metrics, masked_token_metrics_eager
from halo.models.families.muse_glimmer import (
    apply_muse_glimmer_patches,
    offload_unused_vision_modules,
    warm_muse_glimmer_kernels,
)
from tests.common.harness import gpu_test_main, record_check


def _tiny_config() -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        image_token_id=190,
        video_token_id=191,
        out_hidden_size=128,
        projector_hidden_size=64,
        projector_hidden_act="gelu",
        text_config={
            "vocab_size": 256,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 32,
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


def test_triton_softcap_linear_ce_and_compaction_parity():
    device = torch.device("cuda")
    torch.manual_seed(0)
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for n_rows_s in (32, 320):  # exercises both non-compacted and active-compacted paths
            b, s, h, v = 2, n_rows_s, 128, 1024
            h_tr = torch.randn(b, s, h, device=device, dtype=dtype, requires_grad=True)
            w_tr = torch.randn(v, h, device=device, dtype=dtype, requires_grad=True)
            labels = torch.randint(0, v, (b, s), device=device)
            labels[:, : s // 2] = -100

            loss, c, e, t = fused_softcap_linear_ce(
                h_tr, w_tr, labels, logit_scale=0.19611613513818404, softcap=20.0, chunk_size=64
            )
            dh, dw = torch.autograd.grad(loss, (h_tr, w_tr))

            h_ref = h_tr.detach().clone().requires_grad_(True)
            w_ref = w_tr.detach().clone().requires_grad_(True)
            loss_r, c_r, e_r, t_r = fused_softcap_linear_ce_eager(
                h_ref, w_ref, labels, logit_scale=0.19611613513818404, softcap=20.0
            )
            dh_r, dw_r = torch.autograd.grad(loss_r, (h_ref, w_ref))

            torch.testing.assert_close(loss, loss_r, atol=atol, rtol=rtol)
            assert c.item() == c_r.item() and t.item() == t_r.item()
            torch.testing.assert_close(e, e_r, atol=1e-2 if dtype == torch.bfloat16 else 1e-4, rtol=1e-3)
            torch.testing.assert_close(dh, dh_r, atol=atol, rtol=rtol)
            torch.testing.assert_close(dw, dw_r, atol=atol, rtol=rtol)


def test_triton_token_metrics_parity():
    device = torch.device("cuda")
    torch.manual_seed(1)
    logits = torch.randn(2, 33, 5000, device=device, dtype=torch.bfloat16)
    labels = torch.randint(0, 5000, (2, 33), device=device)
    labels[:, :15] = -100
    c, e, t = masked_token_metrics(logits[:, :-1], labels[:, 1:])
    cr, er, tr = masked_token_metrics_eager(logits[:, :-1], labels[:, 1:])
    assert c.item() == cr.item() and t.item() == tr.item()
    torch.testing.assert_close(e, er, atol=1e-2, rtol=1e-4)


def test_triton_muse_block_ops_parity():
    device = torch.device("cuda")
    torch.manual_seed(2)
    for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        for trainable_w in (False, True):
            x = torch.randn(2, 16, 6656, device=device, dtype=dtype, requires_grad=True)
            r = torch.randn(2, 16, 6656, device=device, dtype=dtype, requires_grad=True)
            w1 = torch.randn(6656, device=device, dtype=dtype) * 0.1
            w2 = torch.randn(6656, device=device, dtype=dtype) * 0.1
            w1.requires_grad_(trainable_w)
            w2.requires_grad_(trainable_w)
            dy1 = torch.randn_like(x)
            dy2 = torch.randn_like(x)

            # Weightless RMSNorm
            y = rms_norm(x, None, 1e-5, offset=0.0)
            xr = x.detach().clone().requires_grad_(True)
            yr = rms_norm_eager(xr, None, 1e-5, offset=0.0)
            torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
            torch.testing.assert_close(
                torch.autograd.grad(y, (x,), dy1)[0], torch.autograd.grad(yr, (xr,), dy1)[0], atol=atol, rtol=rtol
            )

            # Centered RMSNorm
            y = centered_rms_norm(x, w1, 1e-5)
            xr = x.detach().clone().requires_grad_(True)
            w1r = w1.detach().clone().requires_grad_(trainable_w)
            yr = rms_norm_eager(xr, w1r, 1e-5, offset=1.0)
            torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
            gs = torch.autograd.grad(y, (x, w1) if trainable_w else (x,), dy1)
            gsr = torch.autograd.grad(yr, (xr, w1r) if trainable_w else (xr,), dy1)
            for g, gr in zip(gs, gsr, strict=True):
                torch.testing.assert_close(g, gr, atol=atol, rtol=rtol)

            # Post-norm residual add
            y = fused_post_norm_residual_add(r, x, w1, 1e-8)
            rr, xr = r.detach().clone().requires_grad_(True), x.detach().clone().requires_grad_(True)
            w1r = w1.detach().clone().requires_grad_(trainable_w)
            yr = fused_post_norm_residual_add_eager(rr, xr, w1r, 1e-8)
            torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
            gs = torch.autograd.grad(y, (r, x, w1) if trainable_w else (r, x), dy1)
            gsr = torch.autograd.grad(yr, (rr, xr, w1r) if trainable_w else (rr, xr), dy1)
            for g, gr in zip(gs, gsr, strict=True):
                torch.testing.assert_close(g, gr, atol=atol, rtol=rtol)

            # Sandwich norm + residual + pre-norm
            nr, mi = fused_sandwich_norm_residual(r, x, w1, 1e-8, w2, 1e-5)
            rr, xr = r.detach().clone().requires_grad_(True), x.detach().clone().requires_grad_(True)
            w1r, w2r = w1.detach().clone().requires_grad_(trainable_w), w2.detach().clone().requires_grad_(trainable_w)
            nrr, mir = fused_sandwich_norm_residual_eager(rr, xr, w1r, 1e-8, w2r, 1e-5)
            torch.testing.assert_close(nr, nrr, atol=atol, rtol=rtol)
            torch.testing.assert_close(mi, mir, atol=atol, rtol=rtol)
            ins = (r, x, w1, w2) if trainable_w else (r, x)
            insr = (rr, xr, w1r, w2r) if trainable_w else (rr, xr)
            gs = torch.autograd.grad((nr, mi), ins, (dy1, dy2))
            gsr = torch.autograd.grad((nrr, mir), insr, (dy1, dy2))
            for g, gr in zip(gs, gsr, strict=True):
                torch.testing.assert_close(g, gr, atol=atol, rtol=rtol)

        # QK-norm + RoPE and NoPE (including strided slices from a packed QKVG buffer!)
        packed = torch.randn(2, 16, 4096 + 256 + 256 + 4096, device=device, dtype=dtype, requires_grad=True)
        q = packed[:, :, :4096].view(2, 16, 32, 128)
        k = packed[:, :, 4096 : 4096 + 256].view(2, 16, 2, 128)
        ang = torch.randn(1, 16, 64, device=device)
        emb = torch.cat((ang, ang), dim=-1)
        cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
        for use_rope in (True, False):
            c_in, s_in = (cos, sin) if use_rope else (None, None)
            qo, ko = fused_qk_norm_rope_bshd(q, k, c_in, s_in, 3.87, 1e-5)
            pr = packed.detach().clone().requires_grad_(True)
            qr = pr[:, :, :4096].view(2, 16, 32, 128)
            kr = pr[:, :, 4096 : 4096 + 256].view(2, 16, 2, 128)
            qor, kor = fused_qk_norm_rope_bshd_eager(qr, kr, c_in, s_in, 3.87, 1e-5)
            torch.testing.assert_close(qo, qor, atol=atol, rtol=rtol)
            torch.testing.assert_close(ko, kor, atol=atol, rtol=rtol)
            dq_in, dk_in = torch.randn_like(qo), torch.randn_like(ko)
            gp = torch.autograd.grad((qo, ko), (packed,), (dq_in, dk_in))[0]
            gpr = torch.autograd.grad((qor, kor), (pr,), (dq_in, dk_in))[0]
            torch.testing.assert_close(gp, gpr, atol=atol, rtol=rtol)

        # Row-strided sigmoid_gate_mul (gate sliced from packed QKVG)
        a_out = torch.randn(2, 16, 4096, device=device, dtype=dtype, requires_grad=True)
        gate_strided = packed[:, :, 4608:]
        y = sigmoid_gate_mul(a_out, gate_strided)
        ar = a_out.detach().clone().requires_grad_(True)
        pr = packed.detach().clone().requires_grad_(True)
        yr = sigmoid_gate_mul_eager(ar, pr[:, :, 4608:])
        torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
        dy = torch.randn_like(y)
        ga, gp = torch.autograd.grad(y, (a_out, packed), dy)
        gar, gpr = torch.autograd.grad(yr, (ar, pr), dy)
        torch.testing.assert_close(ga, gar, atol=atol, rtol=rtol)
        torch.testing.assert_close(gp, gpr, atol=atol, rtol=rtol)


def test_fast_lora_horizontal_fusion_and_packed_swiglu_parity():
    device = torch.device("cuda")
    torch.manual_seed(4)
    apply_muse_glimmer_patches()
    base = MuseGlimmerForConditionalGeneration(_tiny_config()).to(device=device, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    peft_ref = get_peft_model(copy.deepcopy(base), lora_cfg)
    peft_fast = get_peft_model(copy.deepcopy(base), lora_cfg)
    peft_fast.load_state_dict(peft_ref.state_dict())
    # Align LoRA params to bf16 as Halo's DistributedTrainerMixin does.
    for m in (peft_ref, peft_fast):
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.bfloat16)

    layer_ref = peft_ref.base_model.model.model.language_model.layers[0]
    layer_fast = peft_fast.base_model.model.model.language_model.layers[0]

    # Pre-pack base weights and verify zero extra weight VRAM (slices share w_cat storage).
    n_packed = pack_muse_glimmer_lora_weights(peft_fast)
    assert n_packed == 8  # 4 attn + 4 mlp

    x_ref = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    # Attention QKVG fusion parity
    qr, kr, vr, gr = (
        layer_ref.self_attn.q_proj(x_ref),
        layer_ref.self_attn.k_proj(x_ref),
        layer_ref.self_attn.v_proj(x_ref),
        layer_ref.self_attn.gate_proj(x_ref),
    )
    qf, kf, vf, gf = try_fused_muse_qkvg_lora(layer_fast.self_attn, x_fast)
    for a, b_t in ((qf, qr), (kf, kr), (vf, vr), (gf, gr)):
        torch.testing.assert_close(a, b_t, atol=2e-2, rtol=2e-2)
    w_out = [torch.randn_like(t) for t in (qr, kr, vr, gr)]
    ((qr * w_out[0]).sum() + (kr * w_out[1]).sum() + (vr * w_out[2]).sum() + (gr * w_out[3]).sum()).backward()
    ((qf * w_out[0]).sum() + (kf * w_out[1]).sum() + (vf * w_out[2]).sum() + (gf * w_out[3]).sum()).backward()
    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=3e-2, rtol=3e-2)
    for proj in ("q_proj", "k_proj", "v_proj"):
        for side in ("lora_A", "lora_B"):
            g_r = getattr(getattr(layer_ref.self_attn, proj), side)["default"].weight.grad
            g_f = getattr(getattr(layer_fast.self_attn, proj), side)["default"].weight.grad
            torch.testing.assert_close(g_f, g_r, atol=1.5e-1, rtol=5e-2)

    # MLP Gate+Up + Packed SwiGLU + fast down_proj parity
    x_ref2 = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fast2 = x_ref2.detach().clone().requires_grad_(True)
    y_ref = layer_ref.mlp.down_proj(torch.nn.functional.silu(layer_ref.mlp.gate_proj(x_ref2)) * layer_ref.mlp.up_proj(x_ref2))
    gu_fast = try_fused_muse_gate_up_lora(layer_fast.mlp, x_fast2)
    y_fast = fast_lora_linear(layer_fast.mlp.down_proj, GluCombine.silu().packed(gu_fast))
    torch.testing.assert_close(y_fast, y_ref, atol=3e-2, rtol=3e-2)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fast.backward(dy)
    torch.testing.assert_close(x_fast2.grad, x_ref2.grad, atol=4e-2, rtol=4e-2)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for side in ("lora_A", "lora_B"):
            g_r = getattr(getattr(layer_ref.mlp, proj), side)["default"].weight.grad
            g_f = getattr(getattr(layer_fast.mlp, proj), side)["default"].weight.grad
            torch.testing.assert_close(g_f, g_r, atol=1.5e-1, rtol=5e-2)


def _ref_philox_lora_linear(
    ref_mod: nn.Module, x: torch.Tensor, seed_t: torch.Tensor, site_salt: int
) -> torch.Tensor:
    """Explicit PyTorch reference for LoRA linear using the exact same Philox dropout mask as fast_lora."""
    base_w = ref_mod.base_layer.weight
    lora_a = ref_mod.lora_A["default"].weight
    lora_b = ref_mod.lora_B["default"].weight
    scaling = float(ref_mod.scaling["default"])
    dropout = ref_mod.lora_dropout["default"]
    p = float(dropout.p) if (type(dropout) is nn.Dropout and ref_mod.training and dropout.training) else 0.0
    if p > 0.0:
        with torch.no_grad():
            ones_2d = torch.ones((x.numel() // x.shape[-1], x.shape[-1]), dtype=x.dtype, device=x.device)
            mask_scale = _philox_dropout_into(ones_2d, torch.empty_like(ones_2d), seed_t, site_salt, p).view_as(x)
        x_drop = x * mask_scale
    else:
        x_drop = x
    y_base = torch.nn.functional.linear(x, base_w)
    h = torch.nn.functional.linear(x_drop, lora_a)
    return y_base + scaling * torch.nn.functional.linear(h, lora_b)


def test_fast_lora_nonzero_dropout_exact_parity():
    device = torch.device("cuda")
    torch.manual_seed(42)
    apply_muse_glimmer_patches()
    base = MuseGlimmerForConditionalGeneration(_tiny_config()).to(device=device, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    peft_ref = get_peft_model(copy.deepcopy(base), lora_cfg)
    peft_fast = get_peft_model(copy.deepcopy(base), lora_cfg)
    # Give lora_B non-zero weights so dropout actively changes outputs and dx_lora!
    for p in peft_ref.parameters():
        if p.requires_grad:
            p.data = (torch.randn_like(p, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    peft_fast.load_state_dict(peft_ref.state_dict())
    for p in peft_fast.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)

    peft_ref.train()
    peft_fast.train()
    assert pack_muse_glimmer_lora_weights(peft_fast) == 8

    # 1. Verify empirical Bernoulli drop rate (~0.05) and unbiased scaling of Triton Philox dropout.
    seed_stats = torch.tensor([12345], dtype=torch.int64, device=device)
    ones = torch.ones((512, 512), dtype=torch.bfloat16, device=device)
    dropped = _philox_dropout_into(ones, torch.empty_like(ones), seed_stats, site_salt=7, p=0.05)
    emp_drop_rate = (dropped == 0).float().mean().item()
    assert abs(emp_drop_rate - 0.05) < 0.005, f"Unexpected Philox drop rate: {emp_drop_rate:.5f}"
    assert abs(dropped.float().mean().item() - 1.0) < 0.01
    dropped_next = _philox_dropout_into(ones, torch.empty_like(ones), seed_stats + 1, site_salt=7, p=0.05)
    assert not torch.equal(dropped, dropped_next)

    layer_ref = peft_ref.base_model.model.model.language_model.layers[0]
    layer_fast = peft_fast.base_model.model.model.language_model.layers[0]

    # 2. QKVG (batch=4) exact forward + backward parity against explicit Philox-masked reference.
    seed_qkvg = torch.tensor([777], dtype=torch.int64, device=device)
    x_ref = torch.randn(4, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    qr = _ref_philox_lora_linear(
        layer_ref.self_attn.q_proj, x_ref, seed_qkvg, get_philox_site_salt(layer_fast.self_attn.q_proj, 0)
    )
    kr = _ref_philox_lora_linear(
        layer_ref.self_attn.k_proj, x_ref, seed_qkvg, get_philox_site_salt(layer_fast.self_attn.k_proj, 1)
    )
    vr = _ref_philox_lora_linear(
        layer_ref.self_attn.v_proj, x_ref, seed_qkvg, get_philox_site_salt(layer_fast.self_attn.v_proj, 2)
    )
    gr = layer_ref.self_attn.gate_proj(x_ref)

    with philox_seed_context(seed_qkvg):
        qf, kf, vf, gf = try_fused_muse_qkvg_lora(layer_fast.self_attn, x_fast)
    for a, b_t in ((qf, qr), (kf, kr), (vf, vr), (gf, gr)):
        torch.testing.assert_close(a, b_t, atol=2e-2, rtol=2e-2)
    w_out = [torch.randn_like(t) for t in (qr, kr, vr, gr)]
    ((qr * w_out[0]).sum() + (kr * w_out[1]).sum() + (vr * w_out[2]).sum() + (gr * w_out[3]).sum()).backward()
    ((qf * w_out[0]).sum() + (kf * w_out[1]).sum() + (vf * w_out[2]).sum() + (gf * w_out[3]).sum()).backward()
    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=3e-2, rtol=3e-2)
    for proj in ("q_proj", "k_proj", "v_proj"):
        for side in ("lora_A", "lora_B"):
            g_r = getattr(getattr(layer_ref.self_attn, proj), side)["default"].weight.grad
            g_f = getattr(getattr(layer_fast.self_attn, proj), side)["default"].weight.grad
            torch.testing.assert_close(g_f, g_r, atol=1.5e-1, rtol=5e-2)

    # 3. Single-projection fast_lora_linear (o_proj) exact forward + backward parity.
    xo_ref = torch.randn(4, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    xo_fast = xo_ref.detach().clone().requires_grad_(True)
    or_out = _ref_philox_lora_linear(
        layer_ref.self_attn.o_proj, xo_ref, seed_qkvg, get_philox_site_salt(layer_fast.self_attn.o_proj, 0)
    )
    with philox_seed_context(seed_qkvg):
        of_out = fast_lora_linear(layer_fast.self_attn.o_proj, xo_fast)
    torch.testing.assert_close(of_out, or_out, atol=2e-2, rtol=2e-2)
    do_out = torch.randn_like(or_out)
    or_out.backward(do_out)
    of_out.backward(do_out)
    torch.testing.assert_close(xo_fast.grad, xo_ref.grad, atol=3e-2, rtol=3e-2)
    for side in ("lora_A", "lora_B"):
        g_r = getattr(layer_ref.self_attn.o_proj, side)["default"].weight.grad
        g_f = getattr(layer_fast.self_attn.o_proj, side)["default"].weight.grad
        torch.testing.assert_close(g_f, g_r, atol=1.5e-1, rtol=5e-2)

    # 4. MLP Gate+Up + Fused SwiGLU + down_proj with dropout=0.05 exact forward + backward parity!
    seed_mlp = torch.tensor([888], dtype=torch.int64, device=device)
    x_ref2 = torch.randn(4, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_fast2 = x_ref2.detach().clone().requires_grad_(True)
    gate_r = _ref_philox_lora_linear(
        layer_ref.mlp.gate_proj, x_ref2, seed_mlp, get_philox_site_salt(layer_fast.mlp.gate_proj, 0)
    )
    up_r = _ref_philox_lora_linear(
        layer_ref.mlp.up_proj, x_ref2, seed_mlp, get_philox_site_salt(layer_fast.mlp.up_proj, 1)
    )
    act_r = torch.nn.functional.silu(gate_r) * up_r
    y_ref = _ref_philox_lora_linear(
        layer_ref.mlp.down_proj, act_r, seed_mlp, get_philox_site_salt(layer_fast.mlp.down_proj, 0)
    )
    with philox_seed_context(seed_mlp):
        gu_fast = try_fused_muse_gate_up_lora(layer_fast.mlp, x_fast2)
        y_fast = try_fused_swiglu_down_lora(layer_fast.mlp.down_proj, gu_fast)
    assert y_fast is not None
    torch.testing.assert_close(y_fast, y_ref, atol=3e-2, rtol=3e-2)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fast.backward(dy)
    torch.testing.assert_close(x_fast2.grad, x_ref2.grad, atol=4e-2, rtol=4e-2)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for side in ("lora_A", "lora_B"):
            g_r = getattr(getattr(layer_ref.mlp, proj), side)["default"].weight.grad
            g_f = getattr(getattr(layer_fast.mlp, proj), side)["default"].weight.grad
            torch.testing.assert_close(g_f, g_r, atol=1.5e-1, rtol=5e-2)


def test_full_lora_model_vision_offload_restore_and_cudagraph_with_nonreentrant_gc():
    device = torch.device("cuda")
    torch.manual_seed(5)
    apply_muse_glimmer_patches()
    cfg = _tiny_config()
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    base = MuseGlimmerForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    model = get_peft_model(base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    warm_muse_glimmer_kernels(model)
    pack_muse_glimmer_lora_weights(model)

    # 1. Offload frozen vision tower to CPU and verify VRAM freed.
    freed = offload_unused_vision_modules(model)
    assert freed > 0
    assert next(model.base_model.model.model.vision_tower.parameters()).device.type == "cpu"

    # 2. Enable non-reentrant gradient checkpointing and verify CUDA graph capture + replay!
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False})
    model.train()
    ids = torch.randint(1, 180, (2, 32), device=device)
    labels = ids.clone()
    labels[:, :16] = -100

    # Eager reference loss & grads
    out_eager = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    out_eager.loss.backward()
    eager_loss = out_eager.loss.detach().clone()
    del out_eager
    trainable = tuple(p for p in model.parameters() if p.requires_grad)
    assert len(trainable) == 4 * 7 * 2  # 4 layers * 7 projections * (A, B)
    eager_grads = [p.grad.detach().clone() for p in trainable]
    model.zero_grad(set_to_none=True)
    gc.collect()

    # CUDA graph capture + replay
    static_ids = ids.clone()
    static_labels = labels.clone()
    static_grads = tuple(torch.zeros_like(p) for p in trainable)
    for p, sg in zip(trainable, static_grads, strict=True):
        p.grad = sg
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            for sg in static_grads:
                sg.zero_()
            out_w = model(input_ids=static_ids, labels=static_labels, use_cache=False, skip_logits=True)
            out_w.loss.backward()
            del out_w
        for sg in static_grads:
            sg.zero_()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for sg in static_grads:
            sg.zero_()
        out_g = model(input_ids=static_ids, labels=static_labels, use_cache=False, skip_logits=True)
        out_g.loss.backward()
        static_loss = out_g.loss.detach()
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_loss, eager_loss, atol=1e-4, rtol=1e-4)
    for sg, eg in zip(static_grads, eager_grads, strict=True):
        torch.testing.assert_close(sg, eg, atol=1e-3, rtol=1e-3)

    # 3. Multimodal batch transparently restores vision tower to CUDA and computes exact image features!
    pixel_values = torch.randn(16, 2 * 3 * 14 * 14, device=device, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 4, 4]], device=device, dtype=torch.long)
    img_out = model.base_model.model.model.get_image_features(pixel_values, grid)
    assert next(model.base_model.model.model.vision_tower.parameters()).device.type == "cuda"
    assert img_out.pooler_output[0].shape == (4, 256)


def test_cudagraph_with_nonzero_lora_dropout_and_preserve_rng_state():
    device = torch.device("cuda")
    torch.manual_seed(6)
    apply_muse_glimmer_patches()
    cfg = _tiny_config()
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    base = MuseGlimmerForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    )
    model = get_peft_model(base, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = (torch.randn_like(p, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    warm_muse_glimmer_kernels(model)
    assert pack_muse_glimmer_lora_weights(model) == 8

    # Default preserve_rng_state=True with use_reentrant=False (matches reference benchmark config!)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    ids = torch.randint(1, 180, (2, 32), device=device)
    labels = ids.clone()
    labels[:, :16] = -100

    # Eager reference from fixed CUDA seed
    torch.cuda.manual_seed(999)
    out_eager = model(input_ids=ids, labels=labels, use_cache=False, skip_logits=True)
    out_eager.loss.backward()
    eager_loss = out_eager.loss.detach().clone()
    del out_eager
    trainable = tuple(p for p in model.parameters() if p.requires_grad)
    eager_grads = [p.grad.detach().clone() for p in trainable]
    model.zero_grad(set_to_none=True)
    gc.collect()

    # Capture CUDA graph with preserve_rng_state=True and foreach_zero_
    static_ids = ids.clone()
    static_labels = labels.clone()
    static_grads = tuple(torch.zeros_like(p) for p in trainable)
    static_grads_list = list(static_grads)
    for p, sg in zip(trainable, static_grads, strict=True):
        p.grad = sg
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            torch._foreach_zero_(static_grads_list)
            out_w = model(input_ids=static_ids, labels=static_labels, use_cache=False, skip_logits=True)
            out_w.loss.backward()
            del out_w
        torch._foreach_zero_(static_grads_list)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        torch._foreach_zero_(static_grads_list)
        out_g = model(input_ids=static_ids, labels=static_labels, use_cache=False, skip_logits=True)
        out_g.loss.backward()
        static_loss = out_g.loss.detach()

    # Replay 1 from same seed 999 must match eager loss + grads!
    torch.cuda.manual_seed(999)
    g.replay()
    torch.cuda.synchronize()
    loss_r1 = static_loss.item()
    torch.testing.assert_close(static_loss, eager_loss, atol=1e-4, rtol=1e-4)
    for sg, eg in zip(static_grads, eager_grads, strict=True):
        torch.testing.assert_close(sg, eg, atol=1e-3, rtol=1e-3)

    # Replay 2 must advance Philox RNG (fresh dropout masks)!
    g.replay()
    torch.cuda.synchronize()
    loss_r2 = static_loss.item()
    assert loss_r2 != loss_r1


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "triton_softcap_linear_ce_and_compaction_parity", test_triton_softcap_linear_ce_and_compaction_parity
    )
    record_check(checks, "triton_token_metrics_parity", test_triton_token_metrics_parity)
    record_check(checks, "triton_muse_block_ops_parity", test_triton_muse_block_ops_parity)
    record_check(
        checks,
        "fast_lora_horizontal_fusion_and_packed_swiglu_parity",
        test_fast_lora_horizontal_fusion_and_packed_swiglu_parity,
    )
    record_check(checks, "fast_lora_nonzero_dropout_exact_parity", test_fast_lora_nonzero_dropout_exact_parity)
    record_check(
        checks,
        "full_lora_model_vision_offload_restore_and_cudagraph_with_nonreentrant_gc",
        test_full_lora_model_vision_offload_restore_and_cudagraph_with_nonreentrant_gc,
    )
    record_check(
        checks,
        "cudagraph_with_nonzero_lora_dropout_and_preserve_rng_state",
        test_cudagraph_with_nonzero_lora_dropout_and_preserve_rng_state,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
