#!/usr/bin/env python
"""Fused Inkling 2 norms, L2 clips, gated output projection and message gate (``halo/kernels/inkling2_norms.py``) on
CUDA: fp32 and bf16 forward/backward parity at Inkling-2-Mini and Inkling-2-Small shapes, frozen vs trained scale
gradients, strided message views, and zero mid-run recompilation after ``warm_inkling2_kernels``."""

from __future__ import annotations

import torch

from halo.kernels import attention_residual as ar
from halo.kernels import inkling2_norms as norms
from halo.kernels.inkling2_norms import (
    dual_rms_norm_cat,
    dual_rms_norm_cat_eager,
    l2_clip,
    l2_clip_eager,
    message_gate_blend,
    message_gate_blend_eager,
    sigmoid_gate_mul,
    sigmoid_gate_mul_eager,
)
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
_ALL_KERNELS = (
    ar._attn_res_fwd_kernel,
    ar._attn_res_bwd_kernel,
    ar._attn_res_dq_kernel,
    norms._l2_clip_fwd_kernel,
    norms._l2_clip_bwd_kernel,
    norms._sigmoid_gate_fwd_kernel,
    norms._sigmoid_gate_bwd_kernel,
    norms._dual_rms_norm_cat_fwd_kernel,
    norms._dual_rms_norm_cat_bwd_kernel,
    norms._message_gate_blend_fwd_kernel,
    norms._message_gate_blend_bwd_kernel,
)


def _counts() -> dict[str, int]:
    dev = torch.cuda.current_device()
    return {k.__name__: len(k.device_caches[dev][0]) for k in _ALL_KERNELS}


def check_l2_clip_parity(dtype: torch.dtype) -> None:
    gen = torch.Generator(device=DEV).manual_seed(0)
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    for heads, dim, threshold, has_scale, has_log, pos_batch, scale_grad in (
        (8, 128, 10.0, False, False, 1, False),
        (48, 128, 10.0, True, False, 1, True),
        (48, 128, 10.0, True, False, 1, False),
        (48, 128, 10.0, True, True, 1, True),
        (48, 32, 2.0, True, True, 2, False),
        (24, 128, 1000.0, True, True, 2, True),
    ):
        x0 = (torch.randn(2, 64, heads, dim, device=DEV, generator=gen) * 2.0).to(dtype)
        s0 = torch.randn(heads, dim, device=DEV, generator=gen).to(dtype) if has_scale else None
        pos = torch.arange(64, device=DEV).unsqueeze(0).expand(pos_batch, -1).clone() * 64 if has_log else None

        xt = x0.clone().requires_grad_(True)
        st = s0.clone().requires_grad_(scale_grad) if has_scale else None
        yt = l2_clip(xt, threshold, st, pos, log_scaling_alpha=0.15, log_scaling_n_floor=128.0)

        xe = x0.clone().requires_grad_(True)
        se = s0.clone().requires_grad_(scale_grad) if has_scale else None
        ye = l2_clip_eager(xe, threshold, se, pos, log_scaling_alpha=0.15, log_scaling_n_floor=128.0)

        dy = torch.randn(ye.shape, device=DEV, dtype=dtype, generator=gen)
        yt.backward(dy)
        ye.backward(dy)
        torch.testing.assert_close(yt.float(), ye.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(xt.grad.float(), xe.grad.float(), rtol=tol, atol=tol)
        if has_scale:
            if scale_grad:
                torch.testing.assert_close(st.grad.float(), se.grad.float(), rtol=tol, atol=tol)
            else:
                assert st.grad is None


def check_sigmoid_gate_parity(dtype: torch.dtype) -> None:
    gen = torch.Generator(device=DEV).manual_seed(1)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    a0 = torch.randn(1, 512, 3072, device=DEV, dtype=dtype, generator=gen)
    g0 = torch.randn(1, 512, 3072, device=DEV, dtype=dtype, generator=gen)
    dy = torch.randn(1, 512, 3072, device=DEV, dtype=dtype, generator=gen)
    at, gt = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    ae, ge = a0.clone().requires_grad_(True), g0.clone().requires_grad_(True)
    yt = sigmoid_gate_mul(at, gt)
    ye = sigmoid_gate_mul_eager(ae, ge)
    yt.backward(dy)
    ye.backward(dy)
    torch.testing.assert_close(yt.float(), ye.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(at.grad.float(), ae.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(gt.grad.float(), ge.grad.float(), rtol=tol, atol=tol)


def check_message_gate_kernels_parity(out_dtype: torch.dtype) -> None:
    gen = torch.Generator(device=DEV).manual_seed(2)
    tol = 1e-4 if out_dtype == torch.float32 else 2e-2
    h0 = torch.randn(1, 256, 2304, device=DEV, dtype=torch.float32, generator=gen)
    msgs0 = torch.randn(1, 256, 4, 2304, device=DEV, dtype=torch.float32, generator=gen)

    ht, mt = h0.clone().requires_grad_(True), msgs0.clone().requires_grad_(True)
    he, me = h0.clone().requires_grad_(True), msgs0.clone().requires_grad_(True)
    yt = dual_rms_norm_cat(ht, mt.unbind(-2)[2], 1e-6, out_dtype)
    ye = dual_rms_norm_cat_eager(he, me.unbind(-2)[2], 1e-6, out_dtype)
    dy = torch.randn(ye.shape, device=DEV, dtype=out_dtype, generator=gen)
    yt.backward(dy)
    ye.backward(dy)
    torch.testing.assert_close(yt.float(), ye.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(ht.grad, he.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(mt.grad, me.grad, rtol=tol, atol=tol)

    fg0 = torch.randn(1, 256, 2304, device=DEV, dtype=out_dtype, generator=gen)
    mg0 = torch.randn(1, 256, 2304, device=DEV, dtype=out_dtype, generator=gen)
    ht, mt = h0.clone().requires_grad_(True), msgs0.clone().requires_grad_(True)
    fgt, mgt = fg0.clone().requires_grad_(True), mg0.clone().requires_grad_(True)
    he, me = h0.clone().requires_grad_(True), msgs0.clone().requires_grad_(True)
    fge, mge = fg0.clone().requires_grad_(True), mg0.clone().requires_grad_(True)
    yt = message_gate_blend(ht, mt.unbind(-2)[1], fgt, mgt)
    ye = message_gate_blend_eager(he, me.unbind(-2)[1], fge, mge)
    dy_b = torch.randn(ye.shape, device=DEV, dtype=torch.float32, generator=gen)
    yt.backward(dy_b)
    ye.backward(dy_b)
    torch.testing.assert_close(yt, ye, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ht.grad, he.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mt.grad, me.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fgt.grad.float(), fge.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(mgt.grad.float(), mge.grad.float(), rtol=tol, atol=tol)


def check_warm_inkling2_kernels_eliminates_mid_run_compiles(family: str) -> None:
    apply_inkling2_patches()
    for kernel in _ALL_KERNELS:
        kernel.device_caches.clear()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    model.config._attn_implementation = "eager"
    warm_inkling2_kernels(model)
    warmed = _counts()
    log(f"  {family} warmed counts: {warmed}")

    for seq in (16, 47):
        ids = torch.randint(3, model.config.vocab_size, (1, seq), device=DEV)
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False).logits.float().square().mean().backward()
    after = _counts()
    assert after == warmed, f"{family}: mid-run compilations {after} vs warmed {warmed}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"l2_clip_parity[{dtype}]", lambda dt=dtype: check_l2_clip_parity(dt))
        record_check(checks, f"sigmoid_gate_parity[{dtype}]", lambda dt=dtype: check_sigmoid_gate_parity(dt))
        record_check(
            checks, f"message_gate_kernels_parity[{dtype}]", lambda dt=dtype: check_message_gate_kernels_parity(dt)
        )
    for family in ("inkling2_text", "inkling2_loop_text"):
        record_check(
            checks,
            f"warm_eliminates_mid_run_compiles[{family}]",
            lambda fam=family: check_warm_inkling2_kernels_eliminates_mid_run_compiles(fam),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
