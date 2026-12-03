"""Fast cuBLAS ``addmm_`` LoRA execution and zero-VRAM horizontal frozen-base projection fusion for
Muse Glimmer attention (Q/K/V/Gate) and SwiGLU MLP (Gate/Up) modules."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_plain_frozen_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not hasattr(mod.weight, "_local_tensor")
    )


def _extract_fast_lora_parts(mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(base_w, lora_a_w, lora_b_w, scaling)`` for a single-active-adapter vanilla PEFT LoRA linear over a
    frozen bias-free ``nn.Linear`` with zero dropout and no hooks or DTensors; else ``None``."""
    if not hasattr(mod, "lora_A") or not hasattr(mod, "base_layer"):
        return None
    if mod._forward_hooks or mod._forward_pre_hooks:
        return None
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in mod.lora_A or adapter not in mod.lora_B:
        return None
    if adapter in getattr(mod, "lora_variant", ()):
        return None
    base = mod.base_layer
    if not _is_plain_frozen_linear(base):
        return None
    dropout = mod.lora_dropout[adapter]
    if type(dropout) is not nn.Identity:
        return None
    lora_a = mod.lora_A[adapter]
    lora_b = mod.lora_B[adapter]
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or lora_a._forward_hooks
        or lora_a._forward_pre_hooks
        or lora_b._forward_hooks
        or lora_b._forward_pre_hooks
        or hasattr(lora_a.weight, "_local_tensor")
        or hasattr(lora_b.weight, "_local_tensor")
    ):
        return None
    base_w = base.weight
    if base_w.dtype not in _SUPPORTED_DTYPES or not base_w.is_cuda:
        return None
    return base_w, lora_a.weight, lora_b.weight, float(mod.scaling[adapter])


def _prep_2d(t: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    t2 = t.reshape(-1, cols)
    if t2.dtype != dtype:
        t2 = t2.to(dtype)
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


class _FastLoraLinear(torch.autograd.Function):
    """Frozen base linear + single vanilla LoRA adapter in 3 cuBLAS calls fwd / 4 cuBLAS calls bwd."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        in_shape = x.shape
        compute_dtype = base_w.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        y = torch.mm(x_2d, base_w.t())
        h = torch.mm(x_2d, a_c.t())
        y.addmm_(h, b_c.t(), alpha=scaling, beta=1.0)

        ctx.save_for_backward(x_2d, h, base_w, a_c, b_c)
        ctx.meta = (in_shape, scaling, x.dtype, lora_a_w.dtype, lora_b_w.dtype)
        ctx.set_materialize_grads(False)
        return y.view(*in_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        need_dx, _, need_da, need_db = ctx.needs_input_grad[:4]
        if not (need_dx or need_da or need_db):
            return None, None, None, None, None

        x_2d, h, base_w, a_c, b_c = ctx.saved_tensors
        in_shape, scaling, x_dtype, a_dtype, b_dtype = ctx.meta
        compute_dtype = base_w.dtype

        dy_2d = _prep_2d(grad_out, base_w.shape[0], compute_dtype)
        dh = torch.mm(dy_2d, b_c) if (need_dx or need_da) else None

        dx = None
        if need_dx:
            dx_2d = torch.mm(dy_2d, base_w)
            dx_2d.addmm_(dh, a_c, alpha=scaling, beta=1.0)
            if dx_2d.dtype != x_dtype:
                dx_2d = dx_2d.to(x_dtype)
            dx = dx_2d.view(in_shape)

        db = None
        if need_db:
            db = torch.mm(dy_2d.t(), h).to(b_dtype)
            if scaling != 1.0:
                db.mul_(scaling)

        da = None
        if need_da:
            da = torch.mm(dh.t(), x_2d).to(a_dtype)
            if scaling != 1.0:
                da.mul_(scaling)

        return dx, None, da, db, None


def fast_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast cuBLAS ``addmm_`` LoRA path for a plain single-adapter vanilla PEFT LoRA linear on CUDA, else ``mod(x)``."""
    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES and not hasattr(x, "_local_tensor"):
        parts = _extract_fast_lora_parts(mod)
        if parts is not None:
            base_w, lora_a_w, lora_b_w, scaling = parts
            if x.dtype == base_w.dtype:
                return _FastLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling)
    return mod(x)


def _get_fused_base_weight(cache_holder: nn.Module, attr: str, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Zero-VRAM packed base weight: concatenates frozen base weights once and re-views each parameter's ``.data``
    into the packed storage so total GPU weight memory does not grow."""
    key = tuple((id(w), w.data_ptr(), w._version, w.device) for w in weights)
    cached = getattr(cache_holder, attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_cat = torch.cat(weights, dim=0).contiguous()
    if all(isinstance(w, nn.Parameter) and not w.requires_grad and not hasattr(w, "_local_tensor") for w in weights):
        offset = 0
        for w in weights:
            n = w.shape[0]
            w.data = w_cat[offset : offset + n]
            offset += n
        key = tuple((id(w), w.data_ptr(), w._version, w.device) for w in weights)
    setattr(cache_holder, attr, (key, w_cat))
    return w_cat


class _FusedMuseQKVG(torch.autograd.Function):
    """Fused 4-way Muse Glimmer attention projection on shared ``x``:
    ``q, k, v`` (frozen base + vanilla LoRA) and ``gate`` (frozen plain linear) in ONE wide base GEMM
    and ONE stacked LoRA-A GEMM in both forward and backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_q: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        w_k: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        w_v: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
        w_g: torch.Tensor,
    ):
        in_shape = x.shape
        compute_dtype = w_cat.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        aq_c = a_q if a_q.dtype == compute_dtype else a_q.to(compute_dtype)
        bq_c = b_q if b_q.dtype == compute_dtype else b_q.to(compute_dtype)
        ak_c = a_k if a_k.dtype == compute_dtype else a_k.to(compute_dtype)
        bk_c = b_k if b_k.dtype == compute_dtype else b_k.to(compute_dtype)
        av_c = a_v if a_v.dtype == compute_dtype else a_v.to(compute_dtype)
        bv_c = b_v if b_v.dtype == compute_dtype else b_v.to(compute_dtype)

        nq, nk, nv, ng = w_q.shape[0], w_k.shape[0], w_v.shape[0], w_g.shape[0]
        rq, rk, rv = aq_c.shape[0], ak_c.shape[0], av_c.shape[0]

        y_all = torch.mm(x_2d, w_cat.t())
        yq, yk, yv, yg = y_all.split((nq, nk, nv, ng), dim=-1)

        a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0)
        h_qkv = torch.mm(x_2d, a_qkv.t())
        hq, hk, hv = h_qkv.split((rq, rk, rv), dim=-1)

        yq.addmm_(hq, bq_c.t(), alpha=s_q, beta=1.0)
        yk.addmm_(hk, bk_c.t(), alpha=s_k, beta=1.0)
        yv.addmm_(hv, bv_c.t(), alpha=s_v, beta=1.0)

        ctx.save_for_backward(x_2d, h_qkv, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g)
        ctx.meta = (
            in_shape,
            s_q,
            s_k,
            s_v,
            rq,
            rk,
            rv,
            x.dtype,
            a_q.dtype,
            b_q.dtype,
            a_k.dtype,
            b_k.dtype,
            a_v.dtype,
            b_v.dtype,
        )
        ctx.set_materialize_grads(False)
        lead = in_shape[:-1]
        return yq.view(*lead, nq), yk.view(*lead, nk), yv.view(*lead, nv), yg.view(*lead, ng)

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        dq: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
        dg: torch.Tensor | None,
    ):
        x_2d, h_qkv, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g = ctx.saved_tensors
        in_shape, s_q, s_k, s_v, rq, rk, rv, x_dtype, aq_dt, bq_dt, ak_dt, bk_dt, av_dt, bv_dt = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_ak, need_bk = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        need_av, need_bv = ctx.needs_input_grad[11], ctx.needs_input_grad[12]
        compute_dtype = w_cat.dtype

        dq2 = _prep_2d(dq, w_q.shape[0], compute_dtype) if dq is not None else None
        dk2 = _prep_2d(dk, w_k.shape[0], compute_dtype) if dk is not None else None
        dv2 = _prep_2d(dv, w_v.shape[0], compute_dtype) if dv is not None else None
        dg2 = _prep_2d(dg, w_g.shape[0], compute_dtype) if dg is not None else None

        dhq = torch.mm(dq2, bq_c) if (dq2 is not None and (need_dx or need_aq)) else None
        dhk = torch.mm(dk2, bk_c) if (dk2 is not None and (need_dx or need_ak)) else None
        dhv = torch.mm(dv2, bv_c) if (dv2 is not None and (need_dx or need_av)) else None

        all_lora_dh = (dhq is not None) and (dhk is not None) and (dhv is not None)
        uniform_scale = (s_q == s_k == s_v)
        dh_qkv = torch.cat((dhq, dhk, dhv), dim=-1) if (all_lora_dh and uniform_scale) else None
        a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0) if (dh_qkv is not None and need_dx) else None

        dx = None
        if need_dx:
            if dq2 is not None and dk2 is not None and dv2 is not None and dg2 is not None:
                dy_all = torch.cat((dq2, dk2, dv2, dg2), dim=-1)
                dx_2d = torch.mm(dy_all, w_cat)
            else:
                dx_2d = None
                for dy_t, w_t in ((dq2, w_q), (dk2, w_k), (dv2, w_v), (dg2, w_g)):
                    if dy_t is None:
                        continue
                    dx_2d = torch.mm(dy_t, w_t) if dx_2d is None else dx_2d.addmm_(dy_t, w_t)
            if dh_qkv is not None and a_qkv is not None:
                if dx_2d is None:
                    dx_2d = torch.mm(dh_qkv, a_qkv)
                    if s_q != 1.0:
                        dx_2d.mul_(s_q)
                else:
                    dx_2d.addmm_(dh_qkv, a_qkv, alpha=s_q, beta=1.0)
            else:
                for dh_t, a_t, alpha in ((dhq, aq_c, s_q), (dhk, ak_c, s_k), (dhv, av_c, s_v)):
                    if dh_t is None:
                        continue
                    if dx_2d is None:
                        dx_2d = torch.mm(dh_t, a_t)
                        if alpha != 1.0:
                            dx_2d.mul_(alpha)
                    else:
                        dx_2d.addmm_(dh_t, a_t, alpha=alpha, beta=1.0)
            if dx_2d is not None:
                dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if dh_qkv is not None and need_aq and need_ak and need_av:
            da_all = torch.mm(dh_qkv.t(), x_2d)
            daq_r, dak_r, dav_r = da_all.split((rq, rk, rv), dim=0)
            daq = daq_r.to(aq_dt).contiguous()
            dak = dak_r.to(ak_dt).contiguous()
            dav = dav_r.to(av_dt).contiguous()
            if s_q != 1.0:
                daq.mul_(s_q)
                dak.mul_(s_k)
                dav.mul_(s_v)
        else:
            daq = (torch.mm(dhq.t(), x_2d).to(aq_dt).mul_(s_q)) if (need_aq and dhq is not None) else None
            dak = (torch.mm(dhk.t(), x_2d).to(ak_dt).mul_(s_k)) if (need_ak and dhk is not None) else None
            dav = (torch.mm(dhv.t(), x_2d).to(av_dt).mul_(s_v)) if (need_av and dhv is not None) else None

        hq, hk, hv = h_qkv.split((rq, rk, rv), dim=-1)
        dbq = (torch.mm(dq2.t(), hq).to(bq_dt).mul_(s_q)) if (need_bq and dq2 is not None) else None
        dbk = (torch.mm(dk2.t(), hk).to(bk_dt).mul_(s_k)) if (need_bk and dk2 is not None) else None
        dbv = (torch.mm(dv2.t(), hv).to(bv_dt).mul_(s_v)) if (need_bv and dv2 is not None) else None
        return dx, None, None, daq, dbq, None, None, dak, dbk, None, None, dav, dbv, None, None


class _FusedMuseGateUp(torch.autograd.Function):
    """Fused 2-way Muse Glimmer MLP ``[gate_proj | up_proj]`` projection returning a packed ``[..., 2*I]`` buffer
    directly consumable by ``GluCombine.silu().packed()`` with a single wide backward base GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_g: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        s_g: float,
        w_u: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        s_u: float,
    ) -> torch.Tensor:
        in_shape = x.shape
        compute_dtype = w_cat.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        ag_c = a_g if a_g.dtype == compute_dtype else a_g.to(compute_dtype)
        bg_c = b_g if b_g.dtype == compute_dtype else b_g.to(compute_dtype)
        au_c = a_u if a_u.dtype == compute_dtype else a_u.to(compute_dtype)
        bu_c = b_u if b_u.dtype == compute_dtype else b_u.to(compute_dtype)

        ng, nu = w_g.shape[0], w_u.shape[0]
        rg, ru = ag_c.shape[0], au_c.shape[0]

        y_gu = torch.mm(x_2d, w_cat.t())
        a_gu = torch.cat((ag_c, au_c), dim=0)
        h_gu = torch.mm(x_2d, a_gu.t())
        hg, hu = h_gu.split((rg, ru), dim=-1)

        y_gu[:, :ng].addmm_(hg, bg_c.t(), alpha=s_g, beta=1.0)
        y_gu[:, ng:].addmm_(hu, bu_c.t(), alpha=s_u, beta=1.0)

        ctx.save_for_backward(x_2d, h_gu, w_cat, ag_c, bg_c, au_c, bu_c)
        ctx.meta = (in_shape, ng, nu, rg, ru, s_g, s_u, x.dtype, a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        ctx.set_materialize_grads(False)
        return y_gu.view(*in_shape[:-1], ng + nu)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy_gu: torch.Tensor | None):
        if dy_gu is None:
            return None, None, None, None, None, None, None, None, None, None
        x_2d, h_gu, w_cat, ag_c, bg_c, au_c, bu_c = ctx.saved_tensors
        in_shape, ng, nu, rg, ru, s_g, s_u, x_dtype, ag_dt, bg_dt, au_dt, bu_dt = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_ag, need_bg = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_au, need_bu = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        if not (need_dx or need_ag or need_bg or need_au or need_bu):
            return None, None, None, None, None, None, None, None, None, None

        compute_dtype = w_cat.dtype
        dy_2d = _prep_2d(dy_gu, ng + nu, compute_dtype)
        dy_g = dy_2d[:, :ng]
        dy_u = dy_2d[:, ng:]

        dh_g = torch.mm(dy_g, bg_c) if (need_dx or need_ag) else None
        dh_u = torch.mm(dy_u, bu_c) if (need_dx or need_au) else None

        uniform_scale = (s_g == s_u)
        dh_gu = torch.cat((dh_g, dh_u), dim=-1) if (dh_g is not None and dh_u is not None and uniform_scale) else None

        dx = None
        if need_dx:
            dx_2d = torch.mm(dy_2d, w_cat)
            if dh_gu is not None:
                a_gu = torch.cat((ag_c, au_c), dim=0)
                dx_2d.addmm_(dh_gu, a_gu, alpha=s_g, beta=1.0)
            else:
                if dh_g is not None:
                    dx_2d.addmm_(dh_g, ag_c, alpha=s_g, beta=1.0)
                if dh_u is not None:
                    dx_2d.addmm_(dh_u, au_c, alpha=s_u, beta=1.0)
            dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if dh_gu is not None and need_ag and need_au:
            da_gu = torch.mm(dh_gu.t(), x_2d)
            dag_r, dau_r = da_gu.split((rg, ru), dim=0)
            dag = dag_r.to(ag_dt).contiguous()
            dau = dau_r.to(au_dt).contiguous()
            if s_g != 1.0:
                dag.mul_(s_g)
                dau.mul_(s_u)
        else:
            dag = (torch.mm(dh_g.t(), x_2d).to(ag_dt).mul_(s_g)) if (need_ag and dh_g is not None) else None
            dau = (torch.mm(dh_u.t(), x_2d).to(au_dt).mul_(s_u)) if (need_au and dh_u is not None) else None

        hg, hu = h_gu.split((rg, ru), dim=-1)
        dbg = (torch.mm(dy_g.t(), hg).to(bg_dt).mul_(s_g)) if need_bg else None
        dbu = (torch.mm(dy_u.t(), hu).to(bu_dt).mul_(s_u)) if need_bu else None
        return dx, None, None, dag, dbg, None, None, dau, dbu, None


def try_fused_muse_qkvg_lora(
    attn_mod: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Horizontally fuse ``q_proj``, ``k_proj``, ``v_proj`` (vanilla LoRA) and frozen ``gate_proj`` when eligible."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES or hasattr(hidden_states, "_local_tensor"):
        return None
    q_parts = _extract_fast_lora_parts(attn_mod.q_proj)
    k_parts = _extract_fast_lora_parts(attn_mod.k_proj)
    v_parts = _extract_fast_lora_parts(attn_mod.v_proj)
    gate_mod = attn_mod.gate_proj
    if q_parts is None or k_parts is None or v_parts is None or not _is_plain_frozen_linear(gate_mod):
        return None
    w_q, a_q, b_q, s_q = q_parts
    w_k, a_k, b_k, s_k = k_parts
    w_v, a_v, b_v, s_v = v_parts
    w_g = gate_mod.weight
    dt = hidden_states.dtype
    if not (w_q.dtype == w_k.dtype == w_v.dtype == w_g.dtype == dt):
        return None
    w_cat = _get_fused_base_weight(attn_mod, "_halo_w_qkvg", (w_q, w_k, w_v, w_g))
    return _FusedMuseQKVG.apply(
        hidden_states,
        w_cat,
        w_q,
        a_q,
        b_q,
        s_q,
        w_k,
        a_k,
        b_k,
        s_k,
        w_v,
        a_v,
        b_v,
        s_v,
        w_g,
    )


def try_fused_muse_gate_up_lora(mlp_mod: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Horizontally fuse ``gate_proj`` and ``up_proj`` (vanilla LoRA) into packed ``[..., 2*I]`` when eligible."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES or hasattr(hidden_states, "_local_tensor"):
        return None
    g_parts = _extract_fast_lora_parts(mlp_mod.gate_proj)
    u_parts = _extract_fast_lora_parts(mlp_mod.up_proj)
    if g_parts is None or u_parts is None:
        return None
    w_g, a_g, b_g, s_g = g_parts
    w_u, a_u, b_u, s_u = u_parts
    dt = hidden_states.dtype
    if not (w_g.dtype == w_u.dtype == dt and w_g.shape[0] == w_u.shape[0]):
        return None
    w_cat = _get_fused_base_weight(mlp_mod, "_halo_w_gate_up", (w_g, w_u))
    return _FusedMuseGateUp.apply(hidden_states, w_cat, w_g, a_g, b_g, s_g, w_u, a_u, b_u, s_u)


def pack_muse_glimmer_lora_weights(model: nn.Module) -> int:
    """Pre-pack eligible Muse Glimmer attention (QKVG) and MLP (Gate+Up) frozen base weights into zero-copy views
    before step 1 so no transient packing allocation coincides with activation peak."""
    packed = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "MuseGlimmerTextAttention":
            q_parts = _extract_fast_lora_parts(mod.q_proj)
            k_parts = _extract_fast_lora_parts(mod.k_proj)
            v_parts = _extract_fast_lora_parts(mod.v_proj)
            gate_mod = getattr(mod, "gate_proj", None)
            if (
                q_parts is not None
                and k_parts is not None
                and v_parts is not None
                and gate_mod is not None
                and _is_plain_frozen_linear(gate_mod)
            ):
                w_q, w_k, w_v, w_g = q_parts[0], k_parts[0], v_parts[0], gate_mod.weight
                if w_q.dtype == w_k.dtype == w_v.dtype == w_g.dtype:
                    _get_fused_base_weight(mod, "_halo_w_qkvg", (w_q, w_k, w_v, w_g))
                    packed += 1
        elif cls_name == "MuseGlimmerTextMLP":
            g_parts = _extract_fast_lora_parts(mod.gate_proj)
            u_parts = _extract_fast_lora_parts(mod.up_proj)
            if g_parts is not None and u_parts is not None:
                w_g, w_u = g_parts[0], u_parts[0]
                if w_g.dtype == w_u.dtype and w_g.shape[0] == w_u.shape[0]:
                    _get_fused_base_weight(mod, "_halo_w_gate_up", (w_g, w_u))
                    packed += 1
    if packed and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return packed
