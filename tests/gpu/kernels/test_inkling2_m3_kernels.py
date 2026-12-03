#!/usr/bin/env python
"""GPU unit tests for Milestone 3 Inkling 2 / Inkling-2-Mini fused kernels:
1. ``fused_short_conv`` (unpacked, padded, packed, frozen & trainable weights, fp32 & bf16)
2. ``fused_dynamic_short_conv`` (unpacked, padded, packed, frozen & trainable static_weight, fp32 & bf16)
3. ``fused_message_gate_up_blend`` (strided message view, fp32 & bf16)
4. ``fast_lora_linear`` & ``try_fused_attn_projs`` (4-way & 6-way horizontal base fusion vs PEFT LoraLinear)
5. ``fused_sigmoid_topk_renorm`` (E=128, top_k=8, with & without selection bias, fwd + bwd)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.kernels.fast_lora import fast_lora_linear, try_fused_attn_projs
from halo.kernels.inkling2_convs import fused_dynamic_short_conv, fused_short_conv
from halo.kernels.inkling2_norms import fused_message_gate_up_blend, message_gate_blend_eager
from halo.kernels.inkling2_router import fused_sigmoid_topk_renorm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


def _eager_short_conv(x, w, bias=None, conv_mask=None, doc_positions=None):
    k = w.shape[-1]
    in_dt = x.dtype
    res = x.float()
    ctx = res if conv_mask is None else res * conv_mask[:, :, None].float()
    out = F.conv1d(ctx.transpose(1, 2), w.float().unsqueeze(1), None if bias is None else bias.float(), padding=k - 1, groups=x.shape[-1])[:, :, : x.shape[1]]
    if doc_positions is not None:
        pos = doc_positions[0]
        idx = torch.arange(pos.shape[0], device=pos.device)
        for lag in range(1, k):
            toks = torch.nonzero((pos < lag) & (idx >= lag)).squeeze(-1)
            if toks.numel():
                leaked = w.float()[:, k - 1 - lag, None] * ctx.transpose(1, 2)[0][:, toks - lag]
                out = out.index_add(-1, toks, -leaked.unsqueeze(0))
    return ((out.transpose(1, 2) + res) / math.sqrt(k + 1)).to(in_dt)


def _eager_dyn_short_conv(x, dyn, sw, num_heads, conv_mask=None, doc_positions=None):
    B, S, H = x.shape
    k = sw.shape[0]
    in_dt = x.dtype
    dw = dyn.float().view(B, S, num_heads, 1, k)
    weights = sw.float().T.view(num_heads, -1, k) + dw
    if doc_positions is not None:
        pos = doc_positions[0]
        reach = pos[:, None] >= torch.arange(k, device=pos.device)
        weights = weights * reach[None, :, None, None, :]
    res = x.float()
    ctx = (res if conv_mask is None else res * conv_mask[:, :, None].float()).transpose(1, 2)
    ctx = F.pad(ctx, (k - 1, 0))
    win = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(B, S, num_heads, -1, k)
    out = (win * weights).sum(-1).reshape(B, S, H)
    return ((out + res) / math.sqrt(2 * k + 1)).to(in_dt)


def check_short_conv_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(10)
    for dt in (torch.float32, torch.bfloat16):
        tol = 2e-5 if dt == torch.float32 else 2e-2
        for w_grad in (False, True):
            for mode in ("plain", "padded", "packed"):
                B, S, C, K = (1, 137, 256, 4) if mode == "packed" else (3, 137, 256, 4)
                x0 = torch.randn(B, S, C, device=DEV, dtype=dt, generator=gen)
                w0 = torch.randn(C, K, device=DEV, dtype=torch.float32, generator=gen) * 0.2
                dy = torch.randn(B, S, C, device=DEV, dtype=dt, generator=gen)
                mask = None
                pos = None
                if mode == "padded":
                    mask = torch.ones(B, S, device=DEV, dtype=torch.long)
                    mask[1, :17] = 0
                elif mode == "packed":
                    pos = torch.cat([torch.arange(40, device=DEV), torch.arange(61, device=DEV), torch.arange(36, device=DEV)]).unsqueeze(0)

                xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_grad)
                ye = _eager_short_conv(xe, we, conv_mask=mask, doc_positions=pos)
                ye.backward(dy)

                xt, wt = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_grad)
                yt = fused_short_conv(xt, wt, conv_mask=mask, doc_positions=pos)
                yt.backward(dy)

                assert ((yt - ye).abs().max() / ye.abs().max().clamp(min=1e-6)).item() < tol
                assert ((xt.grad - xe.grad).abs().max() / xe.grad.abs().max().clamp(min=1e-6)).item() < tol
                if w_grad:
                    assert ((wt.grad - we.grad).abs().max() / we.grad.abs().max().clamp(min=1e-6)).item() < tol
    log("  PASS short_conv_parity (fp32/bf16 x plain/padded/packed x frozen/trainable)")


def check_dyn_short_conv_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(20)
    for dt in (torch.float32, torch.bfloat16):
        tol = 2e-5 if dt == torch.float32 else 2e-2
        for sw_grad in (False, True):
            for mode in ("plain", "padded", "packed"):
                B, S, KV, D, K = (1, 137, 8, 128, 4) if mode == "packed" else (3, 137, 8, 128, 4)
                x0 = torch.randn(B, S, KV * D, device=DEV, dtype=dt, generator=gen)
                dyn0 = torch.randn(B, S, KV * K, device=DEV, dtype=dt, generator=gen) * 0.2
                sw0 = torch.randn(K, KV * D, device=DEV, dtype=dt, generator=gen) * 0.2
                dy = torch.randn(B, S, KV * D, device=DEV, dtype=dt, generator=gen)
                mask = None
                pos = None
                if mode == "padded":
                    mask = torch.ones(B, S, device=DEV, dtype=torch.bool)
                    mask[2, :23] = False
                elif mode == "packed":
                    pos = torch.cat([torch.arange(50, device=DEV), torch.arange(50, device=DEV), torch.arange(37, device=DEV)]).unsqueeze(0)

                xe = x0.clone().requires_grad_(True)
                de = dyn0.clone().requires_grad_(True)
                swe = sw0.clone().requires_grad_(sw_grad)
                ye = _eager_dyn_short_conv(xe, de, swe, KV, conv_mask=mask, doc_positions=pos)
                ye.backward(dy)

                xt = x0.clone().requires_grad_(True)
                dt_ = dyn0.clone().requires_grad_(True)
                swt = sw0.clone().requires_grad_(sw_grad)
                yt = fused_dynamic_short_conv(xt, dt_, swt, KV, conv_mask=mask, doc_positions=pos)
                yt.backward(dy)

                assert ((yt - ye).abs().max() / ye.abs().max().clamp(min=1e-6)).item() < tol
                assert ((xt.grad - xe.grad).abs().max() / xe.grad.abs().max().clamp(min=1e-6)).item() < tol
                assert ((dt_.grad - de.grad).abs().max() / de.grad.abs().max().clamp(min=1e-6)).item() < tol
                if sw_grad:
                    assert ((swt.grad - swe.grad).abs().max() / swe.grad.abs().max().clamp(min=1e-6)).item() < tol
    log("  PASS dyn_short_conv_parity (fp32/bf16 x plain/padded/packed x frozen/trainable)")


def check_message_gate_up_blend_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(30)
    for g_dt in (torch.float32, torch.bfloat16):
        tol = 5e-5 if g_dt == torch.float32 else 1.5e-2
        B, S, H, R = 2, 137, 2304, 64
        h0 = torch.randn(B, S, H, device=DEV, dtype=torch.float32, generator=gen)
        m_all = torch.randn(B, S, 4, H, device=DEV, dtype=torch.float32, generator=gen)
        g0 = torch.randn(B, S, R, device=DEV, dtype=g_dt, generator=gen)
        wfg = torch.randn(H, R, device=DEV, dtype=torch.float32, generator=gen) * 0.1
        wmg = torch.randn(H, R, device=DEV, dtype=torch.float32, generator=gen) * 0.1
        dy = torch.randn(B, S, H, device=DEV, dtype=torch.float32, generator=gen)

        he, me, ge = h0.clone().requires_grad_(True), m_all.clone().requires_grad_(True), g0.clone().requires_grad_(True)
        fg_e = F.linear(ge.float(), wfg)
        mg_e = F.linear(ge.float(), wmg)
        ye = message_gate_blend_eager(he, me.unbind(-2)[2], fg_e, mg_e)
        ye.backward(dy)

        ht, mt, gt = h0.clone().requires_grad_(True), m_all.clone().requires_grad_(True), g0.clone().requires_grad_(True)
        yt = fused_message_gate_up_blend(ht, mt.unbind(-2)[2], gt, wfg, wmg)
        yt.backward(dy)

        ey = ((yt - ye).abs().max() / ye.abs().max().clamp(min=1e-6)).item()
        eh = ((ht.grad - he.grad).abs().max() / he.grad.abs().max().clamp(min=1e-6)).item()
        em = ((mt.grad - me.grad).abs().max() / me.grad.abs().max().clamp(min=1e-6)).item()
        eg = ((gt.grad - ge.grad).abs().max() / ge.grad.abs().max().clamp(min=1e-6)).item()
        log(f"  message_gate_up_blend [{g_dt}]: y={ey:.2e}, dh={eh:.2e}, dm={em:.2e}, dg={eg:.2e}")
        assert ey < tol and eh < tol and em < tol and eg < tol, f"[{g_dt}] y={ey:.2e} dh={eh:.2e} dm={em:.2e} dg={eg:.2e}"
    log("  PASS message_gate_up_blend_parity (fp32 & bf16)")


def check_fast_lora_and_horizontal_fusion_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(40)

    class _MockProj(nn.Module):
        def __init__(self, d_in, d_out):
            super().__init__()
            self.linear = nn.Linear(d_in, d_out, bias=False)

    class _MockOProj(nn.Module):
        def __init__(self, d_in, d_out):
            super().__init__()
            self.gate_proj = nn.Linear(d_in, d_out, bias=False)
            self.linear = nn.Linear(d_out, d_in, bias=False)

    class _MockAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _MockProj(256, 384)
            self.k_proj = _MockProj(256, 128)
            self.v_proj = _MockProj(256, 128)
            self.relative_position_bias = _MockProj(256, 64)
            self.o_proj = _MockOProj(256, 384)
            self.sink_proj = nn.Linear(256, 12, bias=False)

    for dt in (torch.float32, torch.bfloat16):
        tol = 1e-4 if dt == torch.float32 else 1.5e-2
        attn = _MockAttn().to(device=DEV, dtype=dt)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["linear"])
        attn = get_peft_model(attn, cfg).base_model.model
        # Initialize non-zero lora_B so LoRA gradients & outputs are non-trivial
        for name, p in attn.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(p, std=0.05)

        x0 = torch.randn(2, 64, 256, device=DEV, dtype=dt, generator=gen)
        # 1. Single fast_lora_linear vs PEFT LoraLinear
        xe = x0.clone().requires_grad_(True)
        ye = attn.q_proj.linear(xe)
        dy = torch.randn_like(ye)
        attn.zero_grad(set_to_none=True)
        ye.backward(dy)
        ge = {n: p.grad.clone() for n, p in attn.q_proj.linear.named_parameters() if p.grad is not None}
        dxe = xe.grad.clone()

        xt = x0.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)
        yt = fast_lora_linear(attn.q_proj.linear, xt)
        yt.backward(dy)
        assert ((yt - ye).abs().max() / ye.abs().max()).item() < tol
        assert ((xt.grad - dxe).abs().max() / dxe.abs().max()).item() < tol
        for n, p in attn.q_proj.linear.named_parameters():
            if n in ge:
                assert ((p.grad - ge[n]).abs().max() / ge[n].abs().max()).item() < tol

        # 2. 4-way and 6-way horizontal base fusion vs separate PEFT calls
        for include_kv in (False, True):
            xe = x0.clone().requires_grad_(True)
            attn.zero_grad(set_to_none=True)
            outs_e = [
                attn.q_proj.linear(xe),
                attn.o_proj.gate_proj(xe),
                attn.relative_position_bias.linear(xe),
                attn.sink_proj(xe),
            ]
            if include_kv:
                outs_e += [attn.k_proj.linear(xe), attn.v_proj.linear(xe)]
            dys = [torch.randn_like(t) for t in outs_e]
            sum((o * d).sum() for o, d in zip(outs_e, dys)).backward()
            ge = {n: p.grad.clone() for n, p in attn.named_parameters() if p.grad is not None}
            dxe = xe.grad.clone()

            xt = x0.clone().requires_grad_(True)
            attn.zero_grad(set_to_none=True)
            outs_t = try_fused_attn_projs(attn, xt, include_kv=include_kv)
            assert outs_t is not None and len(outs_t) == len(outs_e)
            sum((o * d).sum() for o, d in zip(outs_t, dys)).backward()
            for ot, oe in zip(outs_t, outs_e):
                assert ((ot - oe).abs().max() / oe.abs().max()).item() < tol
            assert ((xt.grad - dxe).abs().max() / dxe.abs().max()).item() < tol
            for n, p in attn.named_parameters():
                if n in ge:
                    assert ((p.grad - ge[n]).abs().max() / ge[n].abs().max()).item() < tol
    log("  PASS fast_lora_and_horizontal_fusion_parity (fp32 & bf16, 1-way/4-way/6-way)")


def check_router_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(50)
    T, E, K, SCALE = 4096, 128, 8, 8.0
    for has_bias in (False, True):
        x0 = torch.randn(T, E, device=DEV, dtype=torch.float32, generator=gen)
        bias = torch.randn(E, device=DEV, dtype=torch.float32, generator=gen) * 0.1 if has_bias else None
        gw = torch.randn(T, K, device=DEV, dtype=torch.float32, generator=gen)

        xe = x0.clone().requires_grad_(True)
        scores = torch.sigmoid(xe)
        sel = scores + bias if bias is not None else scores
        idx_e = torch.topk(sel, K, dim=-1, sorted=True).indices
        w_e = scores.gather(1, idx_e)
        w_e = w_e / (w_e.sum(dim=-1, keepdim=True) + 1e-20) * SCALE
        w_e.backward(gw)

        xt = x0.clone().requires_grad_(True)
        idx_t, w_t = fused_sigmoid_topk_renorm(xt, bias, top_k=K, norm_prob=True, scale=SCALE, eps=1e-20)
        w_t.backward(gw)

        assert torch.equal(idx_t, idx_e), f"router indices mismatch (has_bias={has_bias})"
        assert (w_t - w_e).abs().max().item() < 1e-5
        assert (xt.grad - xe.grad).abs().max().item() < 1e-5
    log("  PASS router_parity (E=128, K=8, with & without bias)")


@gpu_test_main(exact_world_size=1, prefix="inkling2_m3_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "short_conv_parity", check_short_conv_parity)
    record_check(checks, "dyn_short_conv_parity", check_dyn_short_conv_parity)
    record_check(checks, "message_gate_up_blend_parity", check_message_gate_up_blend_parity)
    record_check(checks, "fast_lora_and_horizontal_fusion_parity", check_fast_lora_and_horizontal_fusion_parity)
    record_check(checks, "router_parity", check_router_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
