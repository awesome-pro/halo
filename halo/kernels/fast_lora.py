"""Fast vanilla LoRA ``addmm`` execution and horizontal shared-input frozen-base projection fusion for
Inkling 2 / Inkling-2-Mini attention modules.

Eliminates:
1. PEFT's per-layer fp32 activation upcast (``_cast_input_dtype``) + fp32 adapter matmuls + fp32 residual add
   on bf16 models with fp32 LoRA master weights (casts only the tiny rank-r weights to the activation dtype).
2. Separate ``mul(scaling)`` + ``add(result)`` kernels via in-place cuBLAS ``addmm_(..., alpha=scaling, beta=1.0)``.
3. Redundant reads of ``hidden_states`` across ``q_proj``, ``o_proj.gate_proj``, ``relative_position_bias``,
   ``sink_proj`` (and ``k_proj`` / ``v_proj`` when they share ``hidden_states``) by fusing their frozen base
   weights into a single wide GEMM.
"""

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
    """Return ``(base_w, lora_a_w, lora_b_w, scaling)`` when ``mod`` is a single-active-adapter vanilla PEFT
    LoRA linear over a frozen bias-free ``nn.Linear`` with zero dropout and no hooks or DTensors; else ``None``."""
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
        x_2d = x.reshape(-1, in_shape[-1])
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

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

        dy_2d = grad_out.reshape(-1, base_w.shape[0])
        if dy_2d.dtype != compute_dtype:
            dy_2d = dy_2d.to(compute_dtype)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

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
    """Fast cuBLAS ``addmm`` LoRA path when ``mod`` is a plain single-adapter vanilla PEFT ``LoraLinear`` on CUDA,
    falling back seamlessly to ``mod(x)`` otherwise."""
    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES:
        parts = _extract_fast_lora_parts(mod)
        if parts is not None:
            base_w, lora_a_w, lora_b_w, scaling = parts
            if x.dtype == base_w.dtype:
                return _FastLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling)
    return mod(x)


# ---------------------------------------------------------------------------
# Horizontal frozen-base fusion for attention projections sharing hidden_states:
# 4-way (q, gate, rel, sink) and 6-way (q, gate, rel, sink, k, v).
# ---------------------------------------------------------------------------


def _get_fused_base_weight(cache_holder: nn.Module, attr: str, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    key = tuple((id(w), w._version) for w in weights)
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
        key = tuple((id(w), w._version) for w in weights)
    setattr(cache_holder, attr, (key, w_cat))
    if attr == "_halo_w_qkvgrs" and hasattr(cache_holder, "_halo_w_qgrs"):
        delattr(cache_holder, "_halo_w_qgrs")
    return w_cat


class _FusedQGRS(torch.autograd.Function):
    """Fused 4-way projection on shared ``x``:
    ``q = x @ Wq.T + s_q * (x @ Aq.T @ Bq.T)``,
    ``gate = x @ Wg.T``,
    ``rel = x @ Wr.T + s_r * (x @ Ar.T @ Br.T)``,
    ``sink = x @ Ws.T``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_q: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        w_g: torch.Tensor,
        w_r: torch.Tensor,
        a_r: torch.Tensor,
        b_r: torch.Tensor,
        s_r: float,
        w_s: torch.Tensor,
    ):
        in_shape = x.shape
        compute_dtype = w_cat.dtype
        x_2d = x.reshape(-1, in_shape[-1])
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        aq_c = a_q if a_q.dtype == compute_dtype else a_q.to(compute_dtype)
        bq_c = b_q if b_q.dtype == compute_dtype else b_q.to(compute_dtype)
        ar_c = a_r if a_r.dtype == compute_dtype else a_r.to(compute_dtype)
        br_c = b_r if b_r.dtype == compute_dtype else b_r.to(compute_dtype)

        nq, ng, nr, ns = w_q.shape[0], w_g.shape[0], w_r.shape[0], w_s.shape[0]
        y_all = torch.mm(x_2d, w_cat.t())
        yq, yg, yr, ys = y_all.split((nq, ng, nr, ns), dim=-1)

        rq, rr = aq_c.shape[0], ar_c.shape[0]
        a_cat = torch.cat((aq_c, ar_c), dim=0)
        h_all = torch.mm(x_2d, a_cat.t())
        hq, hr = h_all.split((rq, rr), dim=-1)
        yq.addmm_(hq, bq_c.t(), alpha=s_q, beta=1.0)
        yr.addmm_(hr, br_c.t(), alpha=s_r, beta=1.0)

        ctx.save_for_backward(x_2d, hq, hr, w_cat, a_cat, w_q, aq_c, bq_c, w_g, w_r, ar_c, br_c, w_s)
        ctx.meta = (in_shape, s_q, s_r, x.dtype, a_q.dtype, b_q.dtype, a_r.dtype, b_r.dtype)
        ctx.set_materialize_grads(False)
        lead = in_shape[:-1]
        return yq.view(*lead, nq), yg.view(*lead, ng), yr.view(*lead, nr), ys.view(*lead, ns)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq: torch.Tensor | None, dg: torch.Tensor | None, dr: torch.Tensor | None, ds: torch.Tensor | None):
        x_2d, hq, hr, w_cat, a_cat, w_q, aq_c, bq_c, w_g, w_r, ar_c, br_c, w_s = ctx.saved_tensors
        in_shape, s_q, s_r, x_dtype, aq_dt, bq_dt, ar_dt, br_dt = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_ar, need_br = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        compute_dtype = w_q.dtype

        def _flat(t: torch.Tensor | None, cols: int) -> torch.Tensor | None:
            if t is None:
                return None
            t2 = t.reshape(-1, cols)
            if t2.dtype != compute_dtype:
                t2 = t2.to(compute_dtype)
            return t2 if t2.stride(-1) == 1 else t2.contiguous()

        dq2 = _flat(dq, w_q.shape[0])
        dg2 = _flat(dg, w_g.shape[0])
        dr2 = _flat(dr, w_r.shape[0])
        ds2 = _flat(ds, w_s.shape[0])

        dhq = torch.mm(dq2, bq_c) if (dq2 is not None and (need_dx or need_aq)) else None
        dhr = torch.mm(dr2, br_c) if (dr2 is not None and (need_dx or need_ar)) else None

        all_base_grads = dq2 is not None and dg2 is not None and dr2 is not None and ds2 is not None
        all_dh = dhq is not None and dhr is not None
        same_scale = s_q == s_r
        dh_cat = None
        if all_dh and (need_dx or (need_aq and need_ar)):
            dh_cat = torch.cat((dhq, dhr), dim=-1) if same_scale else torch.cat((dhq * s_q, dhr * s_r), dim=-1)

        dx = None
        if need_dx:
            dx_2d = None
            if all_base_grads:
                dy_all = torch.cat((dq2, dg2, dr2, ds2), dim=-1)
                dx_2d = torch.mm(dy_all, w_cat)
                if dh_cat is not None:
                    dx_2d.addmm_(dh_cat, a_cat, alpha=(s_q if same_scale else 1.0), beta=1.0)
                else:
                    if dhq is not None:
                        dx_2d.addmm_(dhq, aq_c, alpha=s_q, beta=1.0)
                    if dhr is not None:
                        dx_2d.addmm_(dhr, ar_c, alpha=s_r, beta=1.0)
            else:
                for dy_t, w_t, alpha in (
                    (dq2, w_q, 1.0),
                    (dg2, w_g, 1.0),
                    (dr2, w_r, 1.0),
                    (ds2, w_s, 1.0),
                    (dhq, aq_c, s_q),
                    (dhr, ar_c, s_r),
                ):
                    if dy_t is None:
                        continue
                    if dx_2d is None:
                        dx_2d = torch.mm(dy_t, w_t)
                        if alpha != 1.0:
                            dx_2d.mul_(alpha)
                    else:
                        dx_2d.addmm_(dy_t, w_t, alpha=alpha, beta=1.0)
            if dx_2d is not None:
                dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if dh_cat is not None and need_aq and need_ar:
            da_all = torch.mm(dh_cat.t(), x_2d)
            daq_raw, dar_raw = da_all.split((aq_c.shape[0], ar_c.shape[0]), dim=0)
            if same_scale:
                daq = daq_raw.to(aq_dt).mul_(s_q)
                dar = dar_raw.to(ar_dt).mul_(s_r)
            else:
                daq = daq_raw.to(aq_dt).contiguous()
                dar = dar_raw.to(ar_dt).contiguous()
        else:
            daq = (torch.mm(dhq.t(), x_2d).to(aq_dt).mul_(s_q)) if (need_aq and dhq is not None) else None
            dar = (torch.mm(dhr.t(), x_2d).to(ar_dt).mul_(s_r)) if (need_ar and dhr is not None) else None
        dbq = (torch.mm(dq2.t(), hq).to(bq_dt).mul_(s_q)) if (need_bq and dq2 is not None) else None
        dbr = (torch.mm(dr2.t(), hr).to(br_dt).mul_(s_r)) if (need_br and dr2 is not None) else None
        return dx, None, None, daq, dbq, None, None, None, dar, dbr, None, None


class _FusedQKVGRS(torch.autograd.Function):
    """Fused 6-way projection on shared ``x`` (when ``key_hidden_states is hidden_states`` and
    ``value_hidden_states is hidden_states``): q, gate, rel, sink, k, v in ONE wide base GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_q: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        w_g: torch.Tensor,
        w_r: torch.Tensor,
        a_r: torch.Tensor,
        b_r: torch.Tensor,
        s_r: float,
        w_s: torch.Tensor,
        w_k: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        w_v: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
    ):
        in_shape = x.shape
        compute_dtype = w_cat.dtype
        x_2d = x.reshape(-1, in_shape[-1])
        if x_2d.dtype != compute_dtype:
            x_2d = x_2d.to(compute_dtype)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        aq_c = a_q if a_q.dtype == compute_dtype else a_q.to(compute_dtype)
        bq_c = b_q if b_q.dtype == compute_dtype else b_q.to(compute_dtype)
        ar_c = a_r if a_r.dtype == compute_dtype else a_r.to(compute_dtype)
        br_c = b_r if b_r.dtype == compute_dtype else b_r.to(compute_dtype)
        ak_c = a_k if a_k.dtype == compute_dtype else a_k.to(compute_dtype)
        bk_c = b_k if b_k.dtype == compute_dtype else b_k.to(compute_dtype)
        av_c = a_v if a_v.dtype == compute_dtype else a_v.to(compute_dtype)
        bv_c = b_v if b_v.dtype == compute_dtype else b_v.to(compute_dtype)

        nq, ng, nr, ns, nk, nv = (
            w_q.shape[0],
            w_g.shape[0],
            w_r.shape[0],
            w_s.shape[0],
            w_k.shape[0],
            w_v.shape[0],
        )
        y_all = torch.mm(x_2d, w_cat.t())
        yq, yg, yr, ys, yk, yv = y_all.split((nq, ng, nr, ns, nk, nv), dim=-1)

        rq, rr, rk, rv = aq_c.shape[0], ar_c.shape[0], ak_c.shape[0], av_c.shape[0]
        a_cat = torch.cat((aq_c, ar_c, ak_c, av_c), dim=0)
        h_all = torch.mm(x_2d, a_cat.t())
        hq, hr, hk, hv = h_all.split((rq, rr, rk, rv), dim=-1)
        yq.addmm_(hq, bq_c.t(), alpha=s_q, beta=1.0)
        yr.addmm_(hr, br_c.t(), alpha=s_r, beta=1.0)
        yk.addmm_(hk, bk_c.t(), alpha=s_k, beta=1.0)
        yv.addmm_(hv, bv_c.t(), alpha=s_v, beta=1.0)

        ctx.save_for_backward(
            x_2d,
            hq,
            hr,
            hk,
            hv,
            w_cat,
            a_cat,
            w_q,
            aq_c,
            bq_c,
            w_g,
            w_r,
            ar_c,
            br_c,
            w_s,
            w_k,
            ak_c,
            bk_c,
            w_v,
            av_c,
            bv_c,
        )
        ctx.meta = (
            in_shape,
            s_q,
            s_r,
            s_k,
            s_v,
            x.dtype,
            a_q.dtype,
            b_q.dtype,
            a_r.dtype,
            b_r.dtype,
            a_k.dtype,
            b_k.dtype,
            a_v.dtype,
            b_v.dtype,
        )
        ctx.set_materialize_grads(False)
        lead = in_shape[:-1]
        return (
            yq.view(*lead, nq),
            yg.view(*lead, ng),
            yr.view(*lead, nr),
            ys.view(*lead, ns),
            yk.view(*lead, nk),
            yv.view(*lead, nv),
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        dq: torch.Tensor | None,
        dg: torch.Tensor | None,
        dr: torch.Tensor | None,
        ds: torch.Tensor | None,
        dk: torch.Tensor | None,
        dv: torch.Tensor | None,
    ):
        (
            x_2d,
            hq,
            hr,
            hk,
            hv,
            w_cat,
            a_cat,
            w_q,
            aq_c,
            bq_c,
            w_g,
            w_r,
            ar_c,
            br_c,
            w_s,
            w_k,
            ak_c,
            bk_c,
            w_v,
            av_c,
            bv_c,
        ) = ctx.saved_tensors
        in_shape, s_q, s_r, s_k, s_v, x_dtype, aq_dt, bq_dt, ar_dt, br_dt, ak_dt, bk_dt, av_dt, bv_dt = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_ar, need_br = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        need_ak, need_bk = ctx.needs_input_grad[13], ctx.needs_input_grad[14]
        need_av, need_bv = ctx.needs_input_grad[17], ctx.needs_input_grad[18]
        compute_dtype = w_q.dtype

        def _flat(t: torch.Tensor | None, cols: int) -> torch.Tensor | None:
            if t is None:
                return None
            t2 = t.reshape(-1, cols)
            if t2.dtype != compute_dtype:
                t2 = t2.to(compute_dtype)
            return t2 if t2.stride(-1) == 1 else t2.contiguous()

        dq2 = _flat(dq, w_q.shape[0])
        dg2 = _flat(dg, w_g.shape[0])
        dr2 = _flat(dr, w_r.shape[0])
        ds2 = _flat(ds, w_s.shape[0])
        dk2 = _flat(dk, w_k.shape[0])
        dv2 = _flat(dv, w_v.shape[0])

        dhq = torch.mm(dq2, bq_c) if (dq2 is not None and (need_dx or need_aq)) else None
        dhr = torch.mm(dr2, br_c) if (dr2 is not None and (need_dx or need_ar)) else None
        dhk = torch.mm(dk2, bk_c) if (dk2 is not None and (need_dx or need_ak)) else None
        dhv = torch.mm(dv2, bv_c) if (dv2 is not None and (need_dx or need_av)) else None

        all_base_grads = (
            dq2 is not None
            and dg2 is not None
            and dr2 is not None
            and ds2 is not None
            and dk2 is not None
            and dv2 is not None
        )
        all_dh = dhq is not None and dhr is not None and dhk is not None and dhv is not None
        same_scale = s_q == s_r == s_k == s_v
        dh_cat = None
        if all_dh and (need_dx or (need_aq and need_ar and need_ak and need_av)):
            if same_scale:
                dh_cat = torch.cat((dhq, dhr, dhk, dhv), dim=-1)
            else:
                dh_cat = torch.cat((dhq * s_q, dhr * s_r, dhk * s_k, dhv * s_v), dim=-1)

        dx = None
        if need_dx:
            dx_2d = None
            if all_base_grads:
                dy_all = torch.cat((dq2, dg2, dr2, ds2, dk2, dv2), dim=-1)
                dx_2d = torch.mm(dy_all, w_cat)
                if dh_cat is not None:
                    dx_2d.addmm_(dh_cat, a_cat, alpha=(s_q if same_scale else 1.0), beta=1.0)
                else:
                    for dy_t, w_t, alpha in (
                        (dhq, aq_c, s_q),
                        (dhr, ar_c, s_r),
                        (dhk, ak_c, s_k),
                        (dhv, av_c, s_v),
                    ):
                        if dy_t is not None:
                            dx_2d.addmm_(dy_t, w_t, alpha=alpha, beta=1.0)
            else:
                for dy_t, w_t, alpha in (
                    (dq2, w_q, 1.0),
                    (dg2, w_g, 1.0),
                    (dr2, w_r, 1.0),
                    (ds2, w_s, 1.0),
                    (dk2, w_k, 1.0),
                    (dv2, w_v, 1.0),
                    (dhq, aq_c, s_q),
                    (dhr, ar_c, s_r),
                    (dhk, ak_c, s_k),
                    (dhv, av_c, s_v),
                ):
                    if dy_t is None:
                        continue
                    if dx_2d is None:
                        dx_2d = torch.mm(dy_t, w_t)
                        if alpha != 1.0:
                            dx_2d.mul_(alpha)
                    else:
                        dx_2d.addmm_(dy_t, w_t, alpha=alpha, beta=1.0)
            if dx_2d is not None:
                dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if dh_cat is not None and need_aq and need_ar and need_ak and need_av:
            da_all = torch.mm(dh_cat.t(), x_2d)
            daq_raw, dar_raw, dak_raw, dav_raw = da_all.split(
                (aq_c.shape[0], ar_c.shape[0], ak_c.shape[0], av_c.shape[0]), dim=0
            )
            if same_scale:
                daq = daq_raw.to(aq_dt).mul_(s_q)
                dar = dar_raw.to(ar_dt).mul_(s_r)
                dak = dak_raw.to(ak_dt).mul_(s_k)
                dav = dav_raw.to(av_dt).mul_(s_v)
            else:
                daq = daq_raw.to(aq_dt).contiguous()
                dar = dar_raw.to(ar_dt).contiguous()
                dak = dak_raw.to(ak_dt).contiguous()
                dav = dav_raw.to(av_dt).contiguous()
        else:
            daq = (torch.mm(dhq.t(), x_2d).to(aq_dt).mul_(s_q)) if (need_aq and dhq is not None) else None
            dar = (torch.mm(dhr.t(), x_2d).to(ar_dt).mul_(s_r)) if (need_ar and dhr is not None) else None
            dak = (torch.mm(dhk.t(), x_2d).to(ak_dt).mul_(s_k)) if (need_ak and dhk is not None) else None
            dav = (torch.mm(dhv.t(), x_2d).to(av_dt).mul_(s_v)) if (need_av and dhv is not None) else None
        dbq = (torch.mm(dq2.t(), hq).to(bq_dt).mul_(s_q)) if (need_bq and dq2 is not None) else None
        dbr = (torch.mm(dr2.t(), hr).to(br_dt).mul_(s_r)) if (need_br and dr2 is not None) else None
        dbk = (torch.mm(dk2.t(), hk).to(bk_dt).mul_(s_k)) if (need_bk and dk2 is not None) else None
        dbv = (torch.mm(dv2.t(), hv).to(bv_dt).mul_(s_v)) if (need_bv and dv2 is not None) else None
        return dx, None, None, daq, dbq, None, None, None, dar, dbr, None, None, None, dak, dbk, None, None, dav, dbv, None


def try_fused_attn_projs(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    include_kv: bool,
):
    """Attempt horizontal fusion of frozen base projections sharing ``hidden_states`` inside an Inkling2 attention
    module. Returns ``(q_lin, gate_lin, rel_lin, sink_lin[, k_lin, v_lin])`` or ``None`` if any projection has hooks,
    DTensors, trainable base weights, dropout, or non-matching dtypes."""
    if not hidden_states.is_cuda or hidden_states.dtype not in _SUPPORTED_DTYPES:
        return None
    q_parts = _extract_fast_lora_parts(attn_mod.q_proj.linear)
    r_parts = _extract_fast_lora_parts(attn_mod.relative_position_bias.linear)
    gate_mod = attn_mod.o_proj.gate_proj
    sink_mod = attn_mod.sink_proj
    if q_parts is None or r_parts is None or not _is_plain_frozen_linear(gate_mod) or not _is_plain_frozen_linear(sink_mod):
        return None
    w_q, a_q, b_q, s_q = q_parts
    w_r, a_r, b_r, s_r = r_parts
    w_g = gate_mod.weight
    w_s = sink_mod.weight
    dt = hidden_states.dtype
    if not (w_q.dtype == w_g.dtype == w_r.dtype == w_s.dtype == dt):
        return None

    if include_kv:
        k_parts = _extract_fast_lora_parts(attn_mod.k_proj.linear)
        v_parts = _extract_fast_lora_parts(attn_mod.v_proj.linear)
        if k_parts is not None and v_parts is not None:
            w_k, a_k, b_k, s_k = k_parts
            w_v, a_v, b_v, s_v = v_parts
            if w_k.dtype == w_v.dtype == dt:
                w_cat = _get_fused_base_weight(attn_mod, "_halo_w_qkvgrs", (w_q, w_g, w_r, w_s, w_k, w_v))
                return _FusedQKVGRS.apply(
                    hidden_states,
                    w_cat,
                    w_q,
                    a_q,
                    b_q,
                    s_q,
                    w_g,
                    w_r,
                    a_r,
                    b_r,
                    s_r,
                    w_s,
                    w_k,
                    a_k,
                    b_k,
                    s_k,
                    w_v,
                    a_v,
                    b_v,
                    s_v,
                )

    # Reuse top slice of _halo_w_qkvgrs if already cached on a looped layer so we never double-store weights!
    n_qgrs = w_q.shape[0] + w_g.shape[0] + w_r.shape[0] + w_s.shape[0]
    cached_6 = getattr(attn_mod, "_halo_w_qkvgrs", None)
    if cached_6 is not None:
        key_4 = tuple((id(w), w._version) for w in (w_q, w_g, w_r, w_s))
        if cached_6[0][:4] == key_4:
            w_cat = cached_6[1][:n_qgrs]
        else:
            w_cat = _get_fused_base_weight(attn_mod, "_halo_w_qgrs", (w_q, w_g, w_r, w_s))
    else:
        w_cat = _get_fused_base_weight(attn_mod, "_halo_w_qgrs", (w_q, w_g, w_r, w_s))
    return _FusedQGRS.apply(
        hidden_states, w_cat, w_q, a_q, b_q, s_q, w_g, w_r, a_r, b_r, s_r, w_s
    )
