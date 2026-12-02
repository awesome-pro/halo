#!/usr/bin/env python
"""Fused Inkling 2 norms, L2 clips, gated output projection and message gate (``halo/kernels/inkling2_norms.py`` and
``halo/models/families/inkling2.py``): parity against stock transformers classes, ``TRITON_INTERPRET=1`` forward and
backward parity with frozen/trained scales and strided views, and Triton compilation across sm_90/100/103."""

import importlib.util

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import inkling2_norms as norms
from halo.models import kernel_warmups
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.repo import probe_findings

_MARKER = "INKLING2_NORMS_MISMATCHES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))

_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import inkling2_norms as norms

norms._ROW_BLOCK_H = 16
norms._SIGMOID_BLOCK = 32
findings = []

def check_tensors(name, got, want, tol=1e-4):
    if got is None or not torch.allclose(got.float(), want.float(), rtol=tol, atol=tol):
        diff = float("nan") if got is None else (got.float() - want.float()).abs().max().item()
        findings.append(f"{{name}}: max diff {{diff:.2e}}")

gen = torch.Generator().manual_seed(0)

# 1. L2Clip, ScaledL2Clip, LogScaledL2Clip (clipped, unclipped, frozen scale, trainable scale, broadcast pos).
for name, has_scale, has_log, scale_grad, threshold, b_pos in (
    ("l2_clip", False, False, False, 0.8, 1),
    ("l2_unclipped", False, False, False, 100.0, 1),
    ("scaled_train", True, False, True, 0.8, 1),
    ("scaled_frozen", True, False, False, 0.8, 1),
    ("log_scaled_train_bcast", True, True, True, 0.8, 1),
    ("log_scaled_frozen_full", True, True, False, 0.8, 2),
):
    x0 = torch.randn(2, 5, 3, 20, generator=gen)
    s0 = torch.randn(3, 20, generator=gen) if has_scale else None
    pos = torch.arange(5).unsqueeze(0).expand(b_pos, -1).clone() * 20 if has_log else None
    pos_info = norms._resolve_pos_strides(x0, pos)
    pos_t, seq_len, stride_pb, stride_ps = pos_info

    xt = x0.clone().requires_grad_(True)
    st = s0.clone().requires_grad_(scale_grad) if has_scale else None
    yt = norms._L2Clip.apply(xt, threshold, st, pos_t, 0.15, 8.0, seq_len, stride_pb, stride_ps)

    xe = x0.clone().requires_grad_(True)
    se = s0.clone().requires_grad_(scale_grad) if has_scale else None
    ye = norms.l2_clip_eager(xe, threshold, se, pos, log_scaling_alpha=0.15, log_scaling_n_floor=8.0)

    check_tensors(f"{{name}}_fwd", yt, ye)
    dy = torch.randn(ye.shape, generator=gen)
    yt.backward(dy)
    ye.backward(dy)
    check_tensors(f"{{name}}_dx", xt.grad, xe.grad)
    if has_scale:
        if scale_grad:
            check_tensors(f"{{name}}_dscale", st.grad, se.grad)
        elif st.grad is not None:
            findings.append(f"{{name}}: unexpected dscale when scale.requires_grad=False")

# 2. SigmoidGateMul (both inputs trainable, and attn-only / gate-only).
a0 = torch.randn(2, 4, 23, generator=gen)
g0 = torch.randn(2, 4, 23, generator=gen)
at, gt = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
ae, ge = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
yt = norms._SigmoidGateMul.apply(at, gt)
ye = norms.sigmoid_gate_mul_eager(ae, ge)
check_tensors("sigmoid_gate_fwd", yt, ye)
dy = torch.randn(ye.shape, generator=gen)
yt.backward(dy)
ye.backward(dy)
check_tensors("sigmoid_gate_da", at.grad, ae.grad)
check_tensors("sigmoid_gate_dg", gt.grad, ge.grad)

# 3. DualRMSNormCat with strided message (messages.unbind(-2)) and bf16 output.
h0 = torch.randn(2, 4, 23, generator=gen)
msgs = torch.randn(2, 4, 4, 23, generator=gen)
m0 = msgs.unbind(-2)[2]
assert not m0.is_contiguous()
ht, mt = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
he, me = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
yt = norms._DualRMSNormCat.apply(ht, mt, 1e-6, torch.float32)
ye = norms.dual_rms_norm_cat_eager(he, me, 1e-6, torch.float32)
check_tensors("dual_norm_cat_fwd", yt, ye)
dy = torch.randn(ye.shape, generator=gen)
yt.backward(dy)
ye.backward(dy)
check_tensors("dual_norm_cat_dh", ht.grad, he.grad)
check_tensors("dual_norm_cat_dm", mt.grad, me.grad)

# 4. MessageGateBlend with strided message.
fg0 = torch.randn(2, 4, 23, generator=gen)
mg0 = torch.randn(2, 4, 23, generator=gen)
ht = h0.clone().requires_grad_(True)
mt = msgs.clone().requires_grad_(True)
fgt, mgt = fg0.clone().requires_grad_(True), mg0.clone().requires_grad_(True)
he = h0.clone().requires_grad_(True)
me = msgs.clone().requires_grad_(True)
fge, mge = fg0.clone().requires_grad_(True), mg0.clone().requires_grad_(True)
yt = norms._MessageGateBlend.apply(ht, mt.unbind(-2)[1], fgt, mgt)
ye = norms.message_gate_blend_eager(he, me.unbind(-2)[1], fge, mge)
check_tensors("msg_blend_fwd", yt, ye)
dy = torch.randn(ye.shape, generator=gen)
yt.backward(dy)
ye.backward(dy)
check_tensors("msg_blend_dh", ht.grad, he.grad)
check_tensors("msg_blend_dm", mt.grad, me.grad)
check_tensors("msg_blend_dfg", fgt.grad, fge.grad)
check_tensors("msg_blend_dmg", mgt.grad, mge.grad)

print({_MARKER!r} + "|".join(findings))
"""


def _pristine_module(module_name: str):
    spec = importlib.util.find_spec(module_name)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


def test_apply_patches_all_norm_clip_and_gate_classes_and_registers_warmup():
    apply_inkling2_patches()
    for modeling, prefix in (
        (inkling2_modeling, "Inkling2"),
        (inkling2_loop_modeling, "Inkling2Loop"),
    ):
        assert getattr(modeling, f"{prefix}RMSNorm").forward is family._rms_norm_forward
        assert getattr(modeling, f"{prefix}UnweightedRMSNorm").forward is family._unweighted_rms_norm_forward
        assert getattr(modeling, f"{prefix}L2Clip").forward is family._l2_clip_forward
        assert getattr(modeling, f"{prefix}ScaledL2Clip").forward is family._scaled_l2_clip_forward
        assert getattr(modeling, f"{prefix}LogScaledL2Clip").forward is family._log_scaled_l2_clip_forward
        assert getattr(modeling, f"{prefix}GatedOutputProjection").forward is family._gated_output_projection_forward
    assert warm_inkling2_kernels in kernel_warmups._warmups


@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.float32, torch.bfloat16)],
)
def test_patched_rms_norm_matches_pristine_upstream(act_dtype, weight_dtype):
    apply_inkling2_patches()
    pristine = _pristine_module(inkling2_modeling.__name__)
    torch.manual_seed(0)
    ref = pristine.Inkling2RMSNorm(64, eps=1e-6).to(weight_dtype)
    pat = inkling2_modeling.Inkling2RMSNorm(64, eps=1e-6).to(weight_dtype)
    with torch.no_grad():
        ref.weight.normal_(1.0, 0.2)
        pat.weight.copy_(ref.weight)
    x = torch.randn(2, 7, 64, dtype=act_dtype)
    x_ref, x_pat = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y_ref, y_pat = ref(x_ref), pat(x_pat)
    assert y_pat.dtype == y_ref.dtype == act_dtype
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_pat.backward(dy)
    tol = {"rtol": 1e-5, "atol": 1e-5} if act_dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(y_pat, y_ref, **tol)
    torch.testing.assert_close(x_pat.grad, x_ref.grad, **tol)
    torch.testing.assert_close(pat.weight.grad, ref.weight.grad, **tol)


def test_patched_l2_clips_and_gated_output_match_pristine_upstream():
    apply_inkling2_patches()
    pristine = _pristine_module(inkling2_modeling.__name__)
    config = Inkling2TextConfig(**TINY_INKLING2_TEXT)
    torch.manual_seed(1)
    pos = torch.arange(7).unsqueeze(0) * 100

    for ref_mod, pat_mod, args in (
        (
            pristine.Inkling2L2Clip(0.8),
            inkling2_modeling.Inkling2L2Clip(0.8),
            (torch.randn(2, 7, 4, 32),),
        ),
        (
            pristine.Inkling2ScaledL2Clip(4, 32, 0.8),
            inkling2_modeling.Inkling2ScaledL2Clip(4, 32, 0.8),
            (torch.randn(2, 7, 4, 32), pos),
        ),
        (
            pristine.Inkling2LogScaledL2Clip(config, 4, 32, 0.8),
            inkling2_modeling.Inkling2LogScaledL2Clip(config, 4, 32, 0.8),
            (torch.randn(2, 7, 4, 32), pos),
        ),
        (
            pristine.Inkling2GatedOutputProjection(config, 4, 32),
            inkling2_modeling.Inkling2GatedOutputProjection(config, 4, 32),
            (torch.randn(2, 7, 128), torch.randn(2, 7, 128)),
        ),
    ):
        pat_mod.load_state_dict(ref_mod.state_dict())
        ref_in = tuple(t.clone().requires_grad_(t.is_floating_point()) for t in args)
        pat_in = tuple(t.clone().requires_grad_(t.is_floating_point()) for t in args)
        y_ref, y_pat = ref_mod(*ref_in), pat_mod(*pat_in)
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_pat.backward(dy)
        torch.testing.assert_close(y_pat, y_ref, rtol=1e-5, atol=1e-6)
        for t_pat, t_ref in zip(pat_in, ref_in, strict=True):
            if t_ref.requires_grad:
                torch.testing.assert_close(t_pat.grad, t_ref.grad, rtol=1e-5, atol=1e-6)
        for p_pat, p_ref in zip(pat_mod.parameters(), ref_mod.parameters(), strict=True):
            torch.testing.assert_close(p_pat.grad, p_ref.grad, rtol=1e-5, atol=1e-6)


def test_gated_output_projection_preserves_peft_adapters():
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    torch.manual_seed(0)
    proj = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection(config, 4, 32)
    peft_proj = get_peft_model(proj, LoraConfig(r=4, lora_alpha=8, target_modules=["linear", "gate_proj"]))
    attn_out = torch.randn(1, 8, 128, requires_grad=True)
    hidden = torch.randn(1, 8, 128, requires_grad=True)
    peft_proj(attn_out, hidden).square().mean().backward()
    lora_b_grads = {n: p.grad for n, p in peft_proj.named_parameters() if "lora_B" in n}
    assert len(lora_b_grads) == 2
    assert all(g is not None and g.abs().sum() > 0 for g in lora_b_grads.values())


def test_triton_kernels_match_eager_under_interpreter():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


def _compile_signature(kernel, ptr_types: dict[str, str], float_args: set[str], constexprs: dict):
    sig = {}
    for name in kernel.arg_names:
        if name in constexprs:
            sig[name] = "constexpr"
        elif name in ptr_types:
            sig[name] = ptr_types[name]
        elif name in float_args:
            sig[name] = "fp32"
        else:
            sig[name] = "i32"
    return sig


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("dtype_ptr", ["*bf16", "*fp32"], ids=lambda d: d.lstrip("*"))
def test_inkling2_norm_kernels_compile_for_every_target(target, dtype_ptr):
    for has_scale, has_log, compute_dscale in (
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ):
        fwd_cxs = {"HAS_SCALE": has_scale, "HAS_LOG_SCALE": has_log, "BLOCK_N": 16, "BLOCK_D": 128}
        bwd_cxs = {**fwd_cxs, "COMPUTE_DSCALE": compute_dscale}
        l2_ptrs = {
            "x_ptr": dtype_ptr,
            "scale_ptr": dtype_ptr,
            "pos_ptr": "*i64" if has_log else dtype_ptr,
            "out_ptr": dtype_ptr,
            "dout_ptr": dtype_ptr,
            "dx_ptr": dtype_ptr,
            "partial_dscale_ptr": "*fp32",
        }
        for kernel, cxs in ((norms._l2_clip_fwd_kernel, fwd_cxs), (norms._l2_clip_bwd_kernel, bwd_cxs)):
            sig = _compile_signature(kernel, l2_ptrs, {"threshold", "alpha", "n_floor"}, cxs)
            asm = triton.compile(ASTSource(fn=kernel, signature=sig, constexprs=cxs), target=target).asm
            assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"]

    for kernel, ptrs, floats, cxs in (
        (
            norms._sigmoid_gate_fwd_kernel,
            {"attn_ptr": dtype_ptr, "gate_ptr": dtype_ptr, "out_ptr": dtype_ptr},
            set(),
            {"BLOCK": norms._SIGMOID_BLOCK},
        ),
        (
            norms._sigmoid_gate_bwd_kernel,
            {
                "attn_ptr": dtype_ptr,
                "gate_ptr": dtype_ptr,
                "dout_ptr": dtype_ptr,
                "da_ptr": dtype_ptr,
                "dg_ptr": dtype_ptr,
            },
            set(),
            {"BLOCK": norms._SIGMOID_BLOCK},
        ),
        (
            norms._dual_rms_norm_cat_fwd_kernel,
            {"h_ptr": "*fp32", "m_ptr": "*fp32", "out_ptr": dtype_ptr, "rstd_ptr": "*fp32"},
            {"eps"},
            {"BLOCK_H": norms._ROW_BLOCK_H},
        ),
        (
            norms._dual_rms_norm_cat_bwd_kernel,
            {
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "dout_ptr": dtype_ptr,
                "rstd_ptr": "*fp32",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
            },
            set(),
            {"BLOCK_H": norms._ROW_BLOCK_H},
        ),
        (
            norms._message_gate_blend_fwd_kernel,
            {"h_ptr": "*fp32", "m_ptr": "*fp32", "fg_ptr": dtype_ptr, "mg_ptr": dtype_ptr, "out_ptr": "*fp32"},
            set(),
            {"BLOCK_H": norms._ROW_BLOCK_H},
        ),
        (
            norms._message_gate_blend_bwd_kernel,
            {
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "fg_ptr": dtype_ptr,
                "mg_ptr": dtype_ptr,
                "dout_ptr": "*fp32",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
                "dfg_ptr": dtype_ptr,
                "dmg_ptr": dtype_ptr,
            },
            set(),
            {"BLOCK_H": norms._ROW_BLOCK_H},
        ),
    ):
        sig = _compile_signature(kernel, ptrs, floats, cxs)
        asm = triton.compile(ASTSource(fn=kernel, signature=sig, constexprs=cxs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"{kernel.__name__} failed for sm_{target.arch}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
