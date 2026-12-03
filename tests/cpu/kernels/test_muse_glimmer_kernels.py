#!/usr/bin/env python
"""CPU numerical and gradient parity tests for Muse Glimmer kernels (softcap linear-CE, token metrics,
centered/weightless RMSNorm, sandwich residual-norm, BSHD QK-norm + RoPE/NoPE, and sigmoid output gate)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
    apply_rotary_pos_emb,
)

from halo.kernels.muse_glimmer_ops import (
    centered_rms_norm,
    fused_post_norm_residual_add,
    fused_qk_norm_rope_bshd,
    fused_sandwich_norm_residual,
    rms_norm,
    sigmoid_gate_mul,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, fused_softcap_linear_ce_eager
from halo.kernels.token_metrics import masked_token_metrics, masked_token_metrics_eager


def _ref_entropy(logits: torch.Tensor) -> torch.Tensor:
    x = logits.float()
    return torch.logsumexp(x, dim=-1) - (F.softmax(x, dim=-1) * x).sum(dim=-1)


def test_masked_token_metrics_exact_accuracy_entropy_and_ties():
    torch.manual_seed(0)
    logits = torch.randn(2, 7, 32)
    # Create an exact tie at token (0, 2) between index 3 and index 11: first-index tie-breaking must pick 3.
    logits[0, 2, :] = -1.0
    logits[0, 2, 3] = 5.0
    logits[0, 2, 11] = 5.0
    labels = torch.randint(0, 32, (2, 7))
    labels[0, 0] = -100
    labels[0, 2] = 3
    labels[1, 4:] = -100

    c, e, t = masked_token_metrics(logits, labels)
    c_e, e_e, t_e = masked_token_metrics_eager(logits, labels)
    assert c.item() == c_e.item()
    assert t.item() == t_e.item() == int((labels != -100).sum())
    torch.testing.assert_close(e, e_e, atol=1e-6, rtol=1e-6)

    mask = labels != -100
    expected_c = ((logits.argmax(dim=-1) == labels) & mask).sum().item()
    expected_e = (_ref_entropy(logits) * mask).sum(dtype=torch.float64)
    assert c.item() == expected_c
    torch.testing.assert_close(e, expected_e, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("logit_scale", "softcap"),
    [(0.19611613513818404, 20.0), (None, 20.0), (0.5, None), (None, None)],
    ids=["muse_glimmer", "softcap_only", "scale_only", "plain"],
)
@pytest.mark.parametrize("use_num_items", [False, True], ids=["mean", "num_items"])
def test_fused_softcap_linear_ce_matches_fp32_reference_and_grads(logit_scale, softcap, use_num_items):
    torch.manual_seed(1)
    b, s, h, v = 2, 9, 16, 48
    hidden = torch.randn(b, s, h, requires_grad=True)
    weight = torch.randn(v, h, requires_grad=True)
    bias = torch.randn(v, requires_grad=True)
    labels = torch.randint(0, v, (b, s))
    labels[:, :4] = -100  # Simulate train_on_completions_only prompt masking
    num_items = 11 if use_num_items else None

    loss, correct, entropy, tokens = fused_softcap_linear_ce(
        hidden,
        weight,
        labels,
        bias=bias,
        logit_scale=logit_scale,
        softcap=softcap,
        num_items_in_batch=num_items,
    )
    dh, dw, db = torch.autograd.grad(loss, (hidden, weight, bias))

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    raw = F.linear(hidden_ref, weight_ref, bias_ref).float()
    if logit_scale is not None:
        raw = raw * logit_scale
    if softcap is not None:
        raw = torch.tanh(raw / softcap) * softcap
    shift_logits = raw[:, :-1, :].reshape(-1, v)
    shift_labels = labels[:, 1:].reshape(-1)
    ref_sum = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum")
    ref_tokens = (shift_labels != -100).sum()
    ref_loss = ref_sum / (float(num_items) if num_items is not None else ref_tokens.float())
    dh_ref, dw_ref, db_ref = torch.autograd.grad(ref_loss, (hidden_ref, weight_ref, bias_ref))

    torch.testing.assert_close(loss, ref_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dh, dh_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(dw, dw_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(db, db_ref, atol=1e-6, rtol=1e-5)
    assert tokens.item() == ref_tokens.item()
    mask = shift_labels != -100
    assert correct.item() == ((shift_logits.argmax(-1) == shift_labels) & mask).sum().item()
    torch.testing.assert_close(entropy, (_ref_entropy(shift_logits) * mask).sum(dtype=torch.float64), atol=1e-5, rtol=1e-5)


def test_fused_softcap_linear_ce_all_masked_returns_zero_loss_and_grads():
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    weight = torch.randn(16, 8, requires_grad=True)
    labels = torch.full((2, 5), -100, dtype=torch.long)
    loss, correct, entropy, tokens = fused_softcap_linear_ce_eager(
        hidden, weight, labels, logit_scale=0.196, softcap=20.0
    )
    assert loss.item() == 0.0 and correct.item() == 0 and entropy.item() == 0.0 and tokens.item() == 0
    dh, dw = torch.autograd.grad(loss, (hidden, weight))
    assert torch.equal(dh, torch.zeros_like(hidden))
    assert torch.equal(dw, torch.zeros_like(weight))


def test_norms_and_sandwich_match_upstream_modules_exactly():
    torch.manual_seed(2)
    b, s, d = 2, 6, 32
    x = torch.randn(b, s, d, requires_grad=True)
    res = torch.randn(b, s, d, requires_grad=True)

    # Weightless MuseGlimmerRMSNorm
    up_unw = MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
    torch.testing.assert_close(rms_norm(x, None, 1e-5, offset=0.0), up_unw(x), atol=1e-6, rtol=1e-6)

    # Weighted MuseGlimmerRMSNorm
    up_w = MuseGlimmerRMSNorm(d, eps=1e-5, with_scale=True)
    with torch.no_grad():
        up_w.weight.copy_(torch.randn(d))
    torch.testing.assert_close(rms_norm(x, up_w.weight, 1e-5, offset=0.0), up_w(x), atol=1e-6, rtol=1e-6)

    # Centered (1 + w) norm + sandwich residual
    post_norm = MuseGlimmerTextCenteredRMSNorm(d, eps=1e-8)
    pre_norm = MuseGlimmerTextCenteredRMSNorm(d, eps=1e-5)
    with torch.no_grad():
        post_norm.weight.copy_(torch.randn(d) * 0.1)
        pre_norm.weight.copy_(torch.randn(d) * 0.1)
    torch.testing.assert_close(centered_rms_norm(x, post_norm.weight, 1e-8), post_norm(x), atol=1e-6, rtol=1e-6)

    nr_ref = res + post_norm(x)
    mi_ref = pre_norm(nr_ref)
    nr_fused, mi_fused = fused_sandwich_norm_residual(res, x, post_norm.weight, 1e-8, pre_norm.weight, 1e-5)
    torch.testing.assert_close(nr_fused, nr_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mi_fused, mi_ref, atol=1e-6, rtol=1e-6)

    post_add_fused = fused_post_norm_residual_add(res, x, post_norm.weight, 1e-8)
    torch.testing.assert_close(post_add_fused, nr_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize("broadcast_cs", [True, False], ids=["b1_cs", "full_cs"])
def test_qk_norm_rope_bshd_and_sigmoid_gate_match_upstream(use_rope, broadcast_cs):
    torch.manual_seed(3)
    b, s, hq, hk, hd = 2, 5, 8, 2, 16
    q = torch.randn(b, s, hq, hd, requires_grad=True)
    k = torch.randn(b, s, hk, hd, requires_grad=True)
    if use_rope:
        cs_b = 1 if broadcast_cs else b
        ang = torch.randn(cs_b, s, hd // 2)
        emb = torch.cat((ang, ang), dim=-1)
        cos, sin = emb.cos(), emb.sin()
    else:
        cos = sin = None

    qo, ko = fused_qk_norm_rope_bshd(q, k, cos, sin, 3.87, 1e-5)
    qk_norm = MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
    q_ref = qk_norm(q.transpose(1, 2)) * 3.87
    k_ref = qk_norm(k.transpose(1, 2))
    if use_rope:
        q_ref, k_ref = apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
    torch.testing.assert_close(qo, q_ref.transpose(1, 2), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ko, k_ref.transpose(1, 2), atol=1e-5, rtol=1e-5)

    attn_out = torch.randn(b, s, hq * hd, requires_grad=True)
    gate = torch.randn(b, s, hq * hd, requires_grad=True)
    torch.testing.assert_close(sigmoid_gate_mul(attn_out, gate), attn_out * torch.sigmoid(gate), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
