#!/usr/bin/env python
"""Fused chunked softcapped linear-CE + token metrics (``halo/kernels/softcap_linear_ce.py``) and Inkling-2-Mini
checkpointed ``message_input`` parity on CPU (including ``TRITON_INTERPRET=1``)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, fused_softcap_linear_ce_eager
from halo.kernels.token_metrics import masked_token_metrics_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

_MARKER = "SOFTCAP_LINEAR_CE_MISMATCHES:"

_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import softcap_linear_ce as slce
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

slce._BLOCK_V = 16
findings = []

def run_check(name, dtype, softcap, trainable_w, with_bias, num_items, mask_all=False):
    gen = torch.Generator().manual_seed(7)
    B, S, H, V = 2, 7, 16, 53
    h0 = torch.randn(B, S, H, generator=gen, dtype=dtype)
    w0 = torch.randn(V, H, generator=gen, dtype=dtype) * 0.5
    b0 = torch.randn(V, generator=gen, dtype=dtype) * 0.1 if with_bias else None
    labels = torch.randint(0, V, (B, S), generator=gen)
    if mask_all:
        labels.fill_(LABEL_IGNORE_INDEX)
    else:
        labels[:, ::2] = LABEL_IGNORE_INDEX

    # Eager reference
    h_ref = h0.clone().detach().requires_grad_(True)
    w_ref = w0.clone().detach().requires_grad_(trainable_w)
    b_ref = b0.clone().detach().requires_grad_(trainable_w) if b0 is not None else None
    loss_ref, corr_ref, ent_ref, tok_ref = slce.fused_softcap_linear_ce_eager(
        h_ref, w_ref, labels, bias=b_ref, softcap=softcap, num_items_in_batch=num_items, shift=True
    )
    loss_ref.backward()

    # Triton path via interpreter (chunk_size=3 forces 4 chunks for N=12 rows)
    h_t = h0.clone().detach().requires_grad_(True)
    w_t = w0.clone().detach().requires_grad_(trainable_w)
    b_t = b0.clone().detach().requires_grad_(trainable_w) if b0 is not None else None
    h_eff, y_eff = slce._shift_inputs(h_t, labels, True)
    loss_t, corr_t, ent_t, tok_t = slce._FusedSoftcapLinearCE.apply(
        h_eff.reshape(-1, H).contiguous(),
        w_t,
        b_t,
        y_eff.reshape(-1).to(torch.int64).contiguous(),
        softcap,
        LABEL_IGNORE_INDEX,
        num_items,
        3,
    )
    loss_t.backward()

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    if not torch.allclose(loss_t, loss_ref, rtol=tol, atol=tol):
        findings.append(f"{{name}}: loss {{loss_t.item()}} != {{loss_ref.item()}}")
    if corr_t.item() != corr_ref.item():
        findings.append(f"{{name}}: correct {{corr_t.item()}} != {{corr_ref.item()}}")
    if tok_t.item() != tok_ref.item():
        findings.append(f"{{name}}: tokens {{tok_t.item()}} != {{tok_ref.item()}}")
    if not torch.allclose(ent_t, ent_ref, rtol=1e-4, atol=1e-4):
        findings.append(f"{{name}}: entropy {{ent_t.item()}} != {{ent_ref.item()}}")
    if not torch.allclose(h_t.grad, h_ref.grad, rtol=tol, atol=tol):
        diff = (h_t.grad - h_ref.grad).abs().max().item()
        findings.append(f"{{name}}: dh max diff {{diff}}")
    if trainable_w and not torch.allclose(w_t.grad, w_ref.grad, rtol=tol, atol=tol):
        diff = (w_t.grad - w_ref.grad).abs().max().item()
        findings.append(f"{{name}}: dw max diff {{diff}}")
    if trainable_w and with_bias and not torch.allclose(b_t.grad, b_ref.grad, rtol=tol, atol=tol):
        diff = (b_t.grad - b_ref.grad).abs().max().item()
        findings.append(f"{{name}}: db max diff {{diff}}")

run_check("fp32_cap_frozen", torch.float32, 30.0, False, False, None)
run_check("fp32_cap_trainable_bias", torch.float32, 30.0, True, True, None)
run_check("fp32_cap_num_items", torch.float32, 30.0, False, False, torch.tensor(10))
run_check("fp32_nocap_trainable", torch.float32, None, True, False, None)
run_check("fp32_all_masked", torch.float32, 30.0, True, False, None, mask_all=True)
run_check("bf16_cap_frozen", torch.bfloat16, 30.0, False, False, None)

print({_MARKER!r} + "|".join(findings))
"""


@pytest.mark.parametrize("softcap", [30.0, None])
@pytest.mark.parametrize("num_items_in_batch", [None, 12])
@pytest.mark.parametrize("trainable_w", [False, True])
def test_eager_matches_for_causal_lm_loss(softcap, num_items_in_batch, trainable_w):
    gen = torch.Generator().manual_seed(0)
    h = torch.randn(2, 9, 16, generator=gen, requires_grad=True)
    w = torch.randn(41, 16, generator=gen) * 0.5
    w.requires_grad_(trainable_w)
    labels = torch.randint(0, 41, (2, 9), generator=gen)
    labels[:, :3] = LABEL_IGNORE_INDEX

    # Upstream reference
    h_u = h.detach().clone().requires_grad_(True)
    w_u = w.detach().clone().requires_grad_(trainable_w)
    raw = F.linear(h_u, w_u).float()
    logits = torch.tanh(raw / softcap) * softcap if softcap is not None else raw
    loss_u = ForCausalLMLoss(logits=logits, labels=labels, vocab_size=41, num_items_in_batch=num_items_in_batch)
    loss_u.backward()
    corr_u, ent_u, tok_u = masked_token_metrics_eager(logits[:, :-1], labels[:, 1:])

    loss_f, corr_f, ent_f, tok_f = fused_softcap_linear_ce(
        h, w, labels, softcap=softcap, num_items_in_batch=num_items_in_batch, shift=True
    )
    loss_f.backward()

    torch.testing.assert_close(loss_f, loss_u, rtol=1e-6, atol=1e-6)
    assert corr_f.item() == corr_u.item()
    assert tok_f.item() == tok_u.item()
    torch.testing.assert_close(ent_f, ent_u, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(h.grad, h_u.grad, rtol=1e-6, atol=1e-6)
    if trainable_w:
        torch.testing.assert_close(w.grad, w_u.grad, rtol=1e-6, atol=1e-6)


def test_triton_interpreter_parity():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("reentrant", [True, False])
def test_inkling2_loop_skip_logits_and_checkpointed_message_input(composite, reentrant):
    """Both ``skip_logits=True`` and checkpointed ``message_input`` match the unfused non-checkpointed forward and
    backward gradients on tiny Inkling-2-Mini."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    ref_model = tiny_family_model(family).train()
    excite_messages(ref_model)
    test_model = copy.deepcopy(ref_model).train()
    test_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator().manual_seed(5)
    input_ids = torch.randint(3, vocab, (2, 18), generator=gen)
    labels = input_ids.clone()
    labels[:, :5] = LABEL_IGNORE_INDEX

    ref_out = ref_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    ref_out.loss.backward()
    ref_corr, ref_ent, ref_tok = masked_token_metrics_eager(ref_out.logits[:, :-1], labels[:, 1:])

    test_out = test_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    assert test_out.logits is None
    test_out.loss.backward()
    got_corr, got_ent, got_tok = test_out._halo_token_metrics

    torch.testing.assert_close(test_out.loss, ref_out.loss, rtol=1e-5, atol=1e-5)
    assert got_corr.item() == ref_corr.item()
    assert got_tok.item() == ref_tok.item()
    torch.testing.assert_close(got_ent, ref_ent, rtol=1e-5, atol=1e-5)

    for (name, p_ref), (_, p_got) in zip(ref_model.named_parameters(), test_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_got.grad is None, name
        else:
            assert p_got.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
