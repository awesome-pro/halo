"""Fast cuBLAS ``addmm_`` LoRA execution and zero-VRAM horizontal frozen-base projection fusion for
Muse Glimmer attention (Q/K/V/Gate) and SwiGLU MLP (Gate/Up) modules, supporting both zero and non-zero LoRA dropout."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MASKED_ADD_BLOCK = 1024
_MASKED_ADD_WARPS = 8
# Chunk backward dx_lora on very large [M, K] activations (e.g. down_proj at 65k x 40k) to bound peak VRAM.
_DX_LORA_CHUNK_ELEMS = 256 * 1024 * 1024

if triton is not None:

    @triton.jit(do_not_specialize=["n_elements", "scale1"])
    def _masked_add1_inplace_kernel(dst_ptr, src1_ptr, mask1_ptr, scale1, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        acc = acc + tl.where(k1 != 0, s1 * scale1, 0.0)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_elements", "scale1", "scale2"])
    def _masked_add2_inplace_kernel(
        dst_ptr,
        src1_ptr,
        mask1_ptr,
        scale1,
        src2_ptr,
        mask2_ptr,
        scale2,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(mask2_ptr + offs, mask=m, other=0)
        acc = acc + tl.where(k1 != 0, s1 * scale1, 0.0) + tl.where(k2 != 0, s2 * scale2, 0.0)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)

    @triton.jit(do_not_specialize=["n_elements", "scale1", "scale2", "scale3"])
    def _masked_add3_inplace_kernel(
        dst_ptr,
        src1_ptr,
        mask1_ptr,
        scale1,
        src2_ptr,
        mask2_ptr,
        scale2,
        src3_ptr,
        mask3_ptr,
        scale3,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < n_elements
        acc = tl.load(dst_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(src1_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k1 = tl.load(mask1_ptr + offs, mask=m, other=0)
        s2 = tl.load(src2_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(mask2_ptr + offs, mask=m, other=0)
        s3 = tl.load(src3_ptr + offs, mask=m, other=0.0).to(tl.float32)
        k3 = tl.load(mask3_ptr + offs, mask=m, other=0)
        acc = (
            acc
            + tl.where(k1 != 0, s1 * scale1, 0.0)
            + tl.where(k2 != 0, s2 * scale2, 0.0)
            + tl.where(k3 != 0, s3 * scale3, 0.0)
        )
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=m)


def _fused_masked_add1_(dst: torch.Tensor, src1: torch.Tensor, mask1: torch.Tensor, scale1: float) -> None:
    n = dst.numel()
    if n == 0:
        return
    if triton is not None and dst.is_cuda and dst.is_contiguous() and src1.is_contiguous() and mask1.is_contiguous():
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add1_inplace_kernel[grid](
            dst, src1, mask1, float(scale1), n, BLOCK=_MASKED_ADD_BLOCK, num_warps=_MASKED_ADD_WARPS
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))


def _fused_masked_add2_(
    dst: torch.Tensor,
    src1: torch.Tensor,
    mask1: torch.Tensor,
    scale1: float,
    src2: torch.Tensor,
    mask2: torch.Tensor,
    scale2: float,
) -> None:
    n = dst.numel()
    if n == 0:
        return
    if (
        triton is not None
        and dst.is_cuda
        and dst.is_contiguous()
        and src1.is_contiguous()
        and mask1.is_contiguous()
        and src2.is_contiguous()
        and mask2.is_contiguous()
    ):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add2_inplace_kernel[grid](
            dst,
            src1,
            mask1,
            float(scale1),
            src2,
            mask2,
            float(scale2),
            n,
            BLOCK=_MASKED_ADD_BLOCK,
            num_warps=_MASKED_ADD_WARPS,
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))
    dst.add_(torch.where(mask2, src2 * scale2, 0))


def _fused_masked_add3_(
    dst: torch.Tensor,
    src1: torch.Tensor,
    mask1: torch.Tensor,
    scale1: float,
    src2: torch.Tensor,
    mask2: torch.Tensor,
    scale2: float,
    src3: torch.Tensor,
    mask3: torch.Tensor,
    scale3: float,
) -> None:
    n = dst.numel()
    if n == 0:
        return
    if (
        triton is not None
        and dst.is_cuda
        and dst.is_contiguous()
        and src1.is_contiguous()
        and mask1.is_contiguous()
        and src2.is_contiguous()
        and mask2.is_contiguous()
        and src3.is_contiguous()
        and mask3.is_contiguous()
    ):
        grid = ((n + _MASKED_ADD_BLOCK - 1) // _MASKED_ADD_BLOCK,)
        _masked_add3_inplace_kernel[grid](
            dst,
            src1,
            mask1,
            float(scale1),
            src2,
            mask2,
            float(scale2),
            src3,
            mask3,
            float(scale3),
            n,
            BLOCK=_MASKED_ADD_BLOCK,
            num_warps=_MASKED_ADD_WARPS,
        )
        return
    dst.add_(torch.where(mask1, src1 * scale1, 0))
    dst.add_(torch.where(mask2, src2 * scale2, 0))
    dst.add_(torch.where(mask3, src3 * scale3, 0))


def _is_plain_frozen_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not hasattr(mod.weight, "_local_tensor")
    )


def _extract_fast_lora_parts(
    mod: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(base_w, lora_a_w, lora_b_w, scaling, active_dropout_p)`` for a single-active-adapter vanilla PEFT LoRA
    linear over a frozen bias-free ``nn.Linear`` with plain ``nn.Identity`` or ``nn.Dropout`` (``0 <= p < 1``) and no
    hooks or DTensors; else ``None``."""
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
    if type(dropout) is nn.Identity:
        dropout_p = 0.0
    elif (
        type(dropout) is nn.Dropout
        and not dropout.inplace
        and not dropout._forward_hooks
        and not dropout._forward_pre_hooks
        and 0.0 <= float(dropout.p) < 1.0
    ):
        dropout_p = float(dropout.p) if (mod.training and dropout.training) else 0.0
    else:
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
    return base_w, lora_a.weight, lora_b.weight, float(mod.scaling[adapter]), dropout_p


def _prep_2d(t: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    t2 = t.reshape(-1, cols)
    if t2.dtype != dtype:
        t2 = t2.to(dtype)
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


class _FastLoraLinear(torch.autograd.Function):
    """Frozen base linear + single vanilla LoRA adapter (with optional exact ``aten.native_dropout``) in 3 cuBLAS
    calls fwd / 4 cuBLAS calls bwd with fused in-place masked backward accumulation."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        in_shape = x.shape
        compute_dtype = base_w.dtype
        x_2d = _prep_2d(x, in_shape[-1], compute_dtype)

        a_c = lora_a_w if lora_a_w.dtype == compute_dtype else lora_a_w.to(compute_dtype)
        b_c = lora_b_w if lora_b_w.dtype == compute_dtype else lora_b_w.to(compute_dtype)

        y = torch.mm(x_2d, base_w.t())
        if dropout_p > 0.0:
            x_drop, mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
            h = torch.mm(x_drop, a_c.t())
        else:
            x_drop, mask = x_2d, None
            h = torch.mm(x_2d, a_c.t())
        y.addmm_(h, b_c.t(), alpha=scaling, beta=1.0)

        ctx.save_for_backward(x_drop, h, base_w, a_c, b_c, mask)
        ctx.meta = (in_shape, scaling, dropout_p, x.dtype, lora_a_w.dtype, lora_b_w.dtype)
        ctx.set_materialize_grads(False)
        return y.view(*in_shape[:-1], base_w.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None
        need_dx, _, need_da, need_db = ctx.needs_input_grad[:4]
        if not (need_dx or need_da or need_db):
            return None, None, None, None, None, None

        x_drop, h, base_w, a_c, b_c, mask = ctx.saved_tensors
        in_shape, scaling, dropout_p, x_dtype, a_dtype, b_dtype = ctx.meta
        compute_dtype = base_w.dtype

        dy_2d = _prep_2d(grad_out, base_w.shape[0], compute_dtype)
        dh = torch.mm(dy_2d, b_c) if (need_dx or need_da) else None

        dx = None
        if need_dx:
            dx_2d = torch.mm(dy_2d, base_w)
            if mask is None:
                dx_2d.addmm_(dh, a_c, alpha=scaling, beta=1.0)
            else:
                alpha = scaling / (1.0 - dropout_p)
                m_rows, k_cols = dx_2d.shape
                if m_rows * k_cols <= _DX_LORA_CHUNK_ELEMS:
                    dx_lora = torch.mm(dh, a_c)
                    _fused_masked_add1_(dx_2d, dx_lora, mask, alpha)
                else:
                    chunk_rows = max(1, _DX_LORA_CHUNK_ELEMS // max(1, k_cols))
                    for start in range(0, m_rows, chunk_rows):
                        end = min(start + chunk_rows, m_rows)
                        dx_lora = torch.mm(dh[start:end], a_c)
                        _fused_masked_add1_(dx_2d[start:end], dx_lora, mask[start:end], alpha)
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
            da = torch.mm(dh.t(), x_drop).to(a_dtype)
            if scaling != 1.0:
                da.mul_(scaling)

        return dx, None, da, db, None, None


def fast_lora_linear(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast cuBLAS ``addmm_`` LoRA path for a plain single-adapter vanilla PEFT LoRA linear on CUDA, else ``mod(x)``."""
    if x.is_cuda and x.dtype in _SUPPORTED_DTYPES and not hasattr(x, "_local_tensor"):
        parts = _extract_fast_lora_parts(mod)
        if parts is not None:
            base_w, lora_a_w, lora_b_w, scaling, dropout_p = parts
            if x.dtype == base_w.dtype:
                return _FastLoraLinear.apply(x, base_w, lora_a_w, lora_b_w, scaling, dropout_p)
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
    ``q, k, v`` (frozen base + vanilla LoRA with optional independent per-projection dropout) and ``gate`` (frozen
    plain linear) in ONE wide base GEMM in both forward and backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_q: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        s_q: float,
        p_q: float,
        w_k: torch.Tensor,
        a_k: torch.Tensor,
        b_k: torch.Tensor,
        s_k: float,
        p_k: float,
        w_v: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        s_v: float,
        p_v: float,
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

        if p_q == 0.0 and p_k == 0.0 and p_v == 0.0:
            a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0)
            h_qkv = torch.mm(x_2d, a_qkv.t())
            hq, hk, hv = h_qkv.split((rq, rk, rv), dim=-1)
            xq, mq, xk, mk, xv, mv = x_2d, None, None, None, None, None
        else:
            if p_q > 0.0:
                xq, mq = torch.ops.aten.native_dropout(x_2d, p_q, True)
            else:
                xq, mq = x_2d, None
            if p_k > 0.0:
                xk, mk = torch.ops.aten.native_dropout(x_2d, p_k, True)
            else:
                xk, mk = x_2d, None
            if p_v > 0.0:
                xv, mv = torch.ops.aten.native_dropout(x_2d, p_v, True)
            else:
                xv, mv = x_2d, None
            hq = torch.mm(xq, aq_c.t())
            hk = torch.mm(xk, ak_c.t())
            hv = torch.mm(xv, av_c.t())
            h_qkv = None

        yq.addmm_(hq, bq_c.t(), alpha=s_q, beta=1.0)
        yk.addmm_(hk, bk_c.t(), alpha=s_k, beta=1.0)
        yv.addmm_(hv, bv_c.t(), alpha=s_v, beta=1.0)

        if h_qkv is not None:
            ctx.save_for_backward(
                xq, None, None, None, None, None, h_qkv, None, None, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g
            )
        else:
            ctx.save_for_backward(
                xq, xk, xv, mq, mk, mv, hq, hk, hv, w_cat, w_q, aq_c, bq_c, w_k, ak_c, bk_c, w_v, av_c, bv_c, w_g
            )
        ctx.meta = (
            in_shape,
            s_q,
            p_q,
            s_k,
            p_k,
            s_v,
            p_v,
            rq,
            rk,
            rv,
            h_qkv is not None,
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
        (
            xq,
            xk,
            xv,
            mq,
            mk,
            mv,
            h0,
            h1,
            h2,
            w_cat,
            w_q,
            aq_c,
            bq_c,
            w_k,
            ak_c,
            bk_c,
            w_v,
            av_c,
            bv_c,
            w_g,
        ) = ctx.saved_tensors
        (
            in_shape,
            s_q,
            p_q,
            s_k,
            p_k,
            s_v,
            p_v,
            rq,
            rk,
            rv,
            stacked_h,
            x_dtype,
            aq_dt,
            bq_dt,
            ak_dt,
            bk_dt,
            av_dt,
            bv_dt,
        ) = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_aq, need_bq = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_ak, need_bk = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        need_av, need_bv = ctx.needs_input_grad[13], ctx.needs_input_grad[14]
        compute_dtype = w_cat.dtype

        dq2 = _prep_2d(dq, w_q.shape[0], compute_dtype) if dq is not None else None
        dk2 = _prep_2d(dk, w_k.shape[0], compute_dtype) if dk is not None else None
        dv2 = _prep_2d(dv, w_v.shape[0], compute_dtype) if dv is not None else None
        dg2 = _prep_2d(dg, w_g.shape[0], compute_dtype) if dg is not None else None

        dhq = torch.mm(dq2, bq_c) if (dq2 is not None and (need_dx or need_aq)) else None
        dhk = torch.mm(dk2, bk_c) if (dk2 is not None and (need_dx or need_ak)) else None
        dhv = torch.mm(dv2, bv_c) if (dv2 is not None and (need_dx or need_av)) else None

        no_dropout = stacked_h
        all_lora_dh = (dhq is not None) and (dhk is not None) and (dhv is not None)
        uniform_scale = (s_q == s_k == s_v)
        dh_qkv = torch.cat((dhq, dhk, dhv), dim=-1) if (no_dropout and all_lora_dh and uniform_scale) else None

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

            if no_dropout:
                if dh_qkv is not None:
                    a_qkv = torch.cat((aq_c, ak_c, av_c), dim=0)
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
            else:
                if (
                    dx_2d is not None
                    and all_lora_dh
                    and mq is not None
                    and mk is not None
                    and mv is not None
                ):
                    dx_q = torch.mm(dhq, aq_c)
                    dx_k = torch.mm(dhk, ak_c)
                    dx_v = torch.mm(dhv, av_c)
                    _fused_masked_add3_(
                        dx_2d,
                        dx_q,
                        mq,
                        s_q / (1.0 - p_q),
                        dx_k,
                        mk,
                        s_k / (1.0 - p_k),
                        dx_v,
                        mv,
                        s_v / (1.0 - p_v),
                    )
                else:
                    for dh_t, a_t, m_t, s_t, p_t in (
                        (dhq, aq_c, mq, s_q, p_q),
                        (dhk, ak_c, mk, s_k, p_k),
                        (dhv, av_c, mv, s_v, p_v),
                    ):
                        if dh_t is None:
                            continue
                        if m_t is None:
                            if dx_2d is None:
                                dx_2d = torch.mm(dh_t, a_t)
                                if s_t != 1.0:
                                    dx_2d.mul_(s_t)
                            else:
                                dx_2d.addmm_(dh_t, a_t, alpha=s_t, beta=1.0)
                        else:
                            tmp = torch.mm(dh_t, a_t)
                            alpha = s_t / (1.0 - p_t)
                            if dx_2d is None:
                                dx_2d = torch.zeros_like(tmp)
                            _fused_masked_add1_(dx_2d, tmp, m_t, alpha)
            if dx_2d is not None:
                dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if no_dropout and dh_qkv is not None and need_aq and need_ak and need_av:
            da_all = torch.mm(dh_qkv.t(), xq)
            daq_r, dak_r, dav_r = da_all.split((rq, rk, rv), dim=0)
            daq = daq_r.to(aq_dt).contiguous()
            dak = dak_r.to(ak_dt).contiguous()
            dav = dav_r.to(av_dt).contiguous()
            if s_q != 1.0:
                daq.mul_(s_q)
                dak.mul_(s_k)
                dav.mul_(s_v)
        else:
            xk_eff = xq if no_dropout else xk
            xv_eff = xq if no_dropout else xv
            daq = (torch.mm(dhq.t(), xq).to(aq_dt).mul_(s_q)) if (need_aq and dhq is not None) else None
            dak = (torch.mm(dhk.t(), xk_eff).to(ak_dt).mul_(s_k)) if (need_ak and dhk is not None) else None
            dav = (torch.mm(dhv.t(), xv_eff).to(av_dt).mul_(s_v)) if (need_av and dhv is not None) else None

        if stacked_h:
            hq, hk, hv = h0.split((rq, rk, rv), dim=-1)
        else:
            hq, hk, hv = h0, h1, h2
        dbq = (torch.mm(dq2.t(), hq).to(bq_dt).mul_(s_q)) if (need_bq and dq2 is not None) else None
        dbk = (torch.mm(dk2.t(), hk).to(bk_dt).mul_(s_k)) if (need_bk and dk2 is not None) else None
        dbv = (torch.mm(dv2.t(), hv).to(bv_dt).mul_(s_v)) if (need_bv and dv2 is not None) else None
        return (
            dx,
            None,
            None,
            daq,
            dbq,
            None,
            None,
            None,
            dak,
            dbk,
            None,
            None,
            None,
            dav,
            dbv,
            None,
            None,
            None,
        )


class _FusedMuseGateUp(torch.autograd.Function):
    """Fused 2-way Muse Glimmer MLP ``[gate_proj | up_proj]`` projection returning a packed ``[..., 2*I]`` buffer
    directly consumable by ``GluCombine.silu().packed()`` with a single wide backward base GEMM and optional exact
    independent per-projection LoRA dropout."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        w_g: torch.Tensor,
        a_g: torch.Tensor,
        b_g: torch.Tensor,
        s_g: float,
        p_g: float,
        w_u: torch.Tensor,
        a_u: torch.Tensor,
        b_u: torch.Tensor,
        s_u: float,
        p_u: float,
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
        if p_g == 0.0 and p_u == 0.0:
            a_gu = torch.cat((ag_c, au_c), dim=0)
            h_gu = torch.mm(x_2d, a_gu.t())
            hg, hu = h_gu.split((rg, ru), dim=-1)
            xg, mg, xu, mu = x_2d, None, None, None
        else:
            if p_g > 0.0:
                xg, mg = torch.ops.aten.native_dropout(x_2d, p_g, True)
            else:
                xg, mg = x_2d, None
            if p_u > 0.0:
                xu, mu = torch.ops.aten.native_dropout(x_2d, p_u, True)
            else:
                xu, mu = x_2d, None
            hg = torch.mm(xg, ag_c.t())
            hu = torch.mm(xu, au_c.t())
            h_gu = None

        y_gu[:, :ng].addmm_(hg, bg_c.t(), alpha=s_g, beta=1.0)
        y_gu[:, ng:].addmm_(hu, bu_c.t(), alpha=s_u, beta=1.0)

        if h_gu is not None:
            ctx.save_for_backward(xg, None, None, None, h_gu, None, w_cat, ag_c, bg_c, au_c, bu_c)
        else:
            ctx.save_for_backward(xg, xu, mg, mu, hg, hu, w_cat, ag_c, bg_c, au_c, bu_c)
        ctx.meta = (
            in_shape,
            ng,
            nu,
            rg,
            ru,
            s_g,
            p_g,
            s_u,
            p_u,
            h_gu is not None,
            x.dtype,
            a_g.dtype,
            b_g.dtype,
            a_u.dtype,
            b_u.dtype,
        )
        ctx.set_materialize_grads(False)
        return y_gu.view(*in_shape[:-1], ng + nu)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy_gu: torch.Tensor | None):
        if dy_gu is None:
            return None, None, None, None, None, None, None, None, None, None, None, None
        xg, xu, mg, mu, h0, h1, w_cat, ag_c, bg_c, au_c, bu_c = ctx.saved_tensors
        (
            in_shape,
            ng,
            nu,
            rg,
            ru,
            s_g,
            p_g,
            s_u,
            p_u,
            stacked_h,
            x_dtype,
            ag_dt,
            bg_dt,
            au_dt,
            bu_dt,
        ) = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_ag, need_bg = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_au, need_bu = ctx.needs_input_grad[8], ctx.needs_input_grad[9]
        if not (need_dx or need_ag or need_bg or need_au or need_bu):
            return None, None, None, None, None, None, None, None, None, None, None, None

        compute_dtype = w_cat.dtype
        dy_2d = _prep_2d(dy_gu, ng + nu, compute_dtype)
        dy_g = dy_2d[:, :ng]
        dy_u = dy_2d[:, ng:]

        dh_g = torch.mm(dy_g, bg_c) if (need_dx or need_ag) else None
        dh_u = torch.mm(dy_u, bu_c) if (need_dx or need_au) else None

        no_dropout = stacked_h
        uniform_scale = (s_g == s_u)
        dh_gu = (
            torch.cat((dh_g, dh_u), dim=-1)
            if (no_dropout and dh_g is not None and dh_u is not None and uniform_scale)
            else None
        )

        dx = None
        if need_dx:
            dx_2d = torch.mm(dy_2d, w_cat)
            if no_dropout:
                if dh_gu is not None:
                    a_gu = torch.cat((ag_c, au_c), dim=0)
                    dx_2d.addmm_(dh_gu, a_gu, alpha=s_g, beta=1.0)
                else:
                    if dh_g is not None:
                        dx_2d.addmm_(dh_g, ag_c, alpha=s_g, beta=1.0)
                    if dh_u is not None:
                        dx_2d.addmm_(dh_u, au_c, alpha=s_u, beta=1.0)
            else:
                if dh_g is not None and dh_u is not None and mg is not None and mu is not None:
                    dx_g = torch.mm(dh_g, ag_c)
                    dx_u = torch.mm(dh_u, au_c)
                    _fused_masked_add2_(dx_2d, dx_g, mg, s_g / (1.0 - p_g), dx_u, mu, s_u / (1.0 - p_u))
                else:
                    if dh_g is not None:
                        if mg is None:
                            dx_2d.addmm_(dh_g, ag_c, alpha=s_g, beta=1.0)
                        else:
                            _fused_masked_add1_(dx_2d, torch.mm(dh_g, ag_c), mg, s_g / (1.0 - p_g))
                    if dh_u is not None:
                        if mu is None:
                            dx_2d.addmm_(dh_u, au_c, alpha=s_u, beta=1.0)
                        else:
                            _fused_masked_add1_(dx_2d, torch.mm(dh_u, au_c), mu, s_u / (1.0 - p_u))
            dx = (dx_2d if dx_2d.dtype == x_dtype else dx_2d.to(x_dtype)).view(in_shape)

        if no_dropout and dh_gu is not None and need_ag and need_au:
            da_gu = torch.mm(dh_gu.t(), xg)
            dag_r, dau_r = da_gu.split((rg, ru), dim=0)
            dag = dag_r.to(ag_dt).contiguous()
            dau = dau_r.to(au_dt).contiguous()
            if s_g != 1.0:
                dag.mul_(s_g)
                dau.mul_(s_u)
        else:
            xu_eff = xg if no_dropout else xu
            dag = (torch.mm(dh_g.t(), xg).to(ag_dt).mul_(s_g)) if (need_ag and dh_g is not None) else None
            dau = (torch.mm(dh_u.t(), xu_eff).to(au_dt).mul_(s_u)) if (need_au and dh_u is not None) else None

        if stacked_h:
            hg, hu = h0.split((rg, ru), dim=-1)
        else:
            hg, hu = h0, h1
        dbg = (torch.mm(dy_g.t(), hg).to(bg_dt).mul_(s_g)) if need_bg else None
        dbu = (torch.mm(dy_u.t(), hu).to(bu_dt).mul_(s_u)) if need_bu else None
        return dx, None, None, dag, dbg, None, None, None, dau, dbu, None, None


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
    w_q, a_q, b_q, s_q, p_q = q_parts
    w_k, a_k, b_k, s_k, p_k = k_parts
    w_v, a_v, b_v, s_v, p_v = v_parts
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
        p_q,
        w_k,
        a_k,
        b_k,
        s_k,
        p_k,
        w_v,
        a_v,
        b_v,
        s_v,
        p_v,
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
    w_g, a_g, b_g, s_g, p_g = g_parts
    w_u, a_u, b_u, s_u, p_u = u_parts
    dt = hidden_states.dtype
    if not (w_g.dtype == w_u.dtype == dt and w_g.shape[0] == w_u.shape[0]):
        return None
    w_cat = _get_fused_base_weight(mlp_mod, "_halo_w_gate_up", (w_g, w_u))
    return _FusedMuseGateUp.apply(
        hidden_states,
        w_cat,
        w_g,
        a_g,
        b_g,
        s_g,
        p_g,
        w_u,
        a_u,
        b_u,
        s_u,
        p_u,
    )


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
