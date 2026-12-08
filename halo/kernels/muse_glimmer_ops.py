"""Fused Triton block kernels for Muse Glimmer: centered/weightless RMSNorm, sandwich residual-norm fusion,
BSHD Q/K RMSNorm + scale + RoPE/NoPE, and row-strided sigmoid output gating."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_NORM_D = 8192
_MAX_HEAD_D = 256
_HEADS_PER_BLK = 8
_MAX_DW_PROGRAMS = 256


def _is_dtensor(t: torch.Tensor | None) -> bool:
    return t is not None and hasattr(t, "_local_tensor")


def _dummy_of(t: torch.Tensor) -> torch.Tensor:
    return t.new_empty((1,))


def _norm_block(d: int) -> tuple[int, int]:
    block_d = 1 << (d - 1).bit_length()
    if block_d >= 8192:
        num_warps = 16
    elif block_d >= 4096:
        num_warps = 8
    elif block_d >= 1024:
        num_warps = 4
    else:
        num_warps = 2
    return block_d, num_warps


def _as_2d_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    if t.ndim == 2:
        return t
    # Collapse leading dims without copying when they are contiguous with respect to each other.
    flat = t.reshape(-1, t.shape[-1])
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    return flat


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        width,
        stride_x,
        eps,
        HAS_WEIGHT: tl.constexpr,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
            y = y * w
        tl.store(out_ptr + row * width + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        width,
        stride_x,
        stride_dy,
        HAS_WEIGHT: tl.constexpr,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
            u = dy * w
        else:
            u = dy
        dot = tl.sum(u * x_norm, axis=0) / width
        dx = rstd * (u - x_norm * dot)
        tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_progs"])
    def _rms_norm_bwd_dx_dw_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        width,
        stride_x,
        stride_dy,
        n_progs,
        NEED_DX: tl.constexpr,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        row = pid
        while row < n_rows:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_norm = x * rstd
            dw_acc += dy * x_norm
            if NEED_DX:
                u = dy * w
                dot = tl.sum(u * x_norm, axis=0) / width
                dx = rstd * (u - x_norm * dot)
                tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            row += n_progs
        tl.store(partial_dw_ptr + pid * width + cols, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _post_norm_res_add_fwd_kernel(
        res_ptr,
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        width,
        stride_r,
        stride_x,
        eps,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        y_post = (x * rstd * w).to(out_ptr.dtype.element_ty).to(tl.float32)
        res = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        out = (res + y_post).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + cols, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "post_eps", "pre_eps"])
    def _sandwich_norm_res_fwd_kernel(
        res_ptr,
        x_ptr,
        w_post_ptr,
        w_pre_ptr,
        new_res_ptr,
        mlp_in_ptr,
        rstd1_ptr,
        rstd2_ptr,
        n_rows,
        width,
        stride_r,
        stride_x,
        post_eps,
        pre_eps,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fuses ``new_res = res + centered_rms_norm(x, w_post)`` and ``mlp_in = centered_rms_norm(new_res, w_pre)``."""
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        out_ty = new_res_ptr.dtype.element_ty

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd1 = tl.rsqrt(tl.sum(x * x, axis=0) / width + post_eps)
        tl.store(rstd1_ptr + row, rstd1)
        w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        y_post = (x * rstd1 * w1).to(out_ty).to(tl.float32)

        res = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        new_res = (res + y_post).to(out_ty)
        tl.store(new_res_ptr + row * width + cols, new_res, mask=mask)

        nr_f = new_res.to(tl.float32)
        rstd2 = tl.rsqrt(tl.sum(nr_f * nr_f, axis=0) / width + pre_eps)
        tl.store(rstd2_ptr + row, rstd2)
        w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        mlp_in = (nr_f * rstd2 * w2).to(out_ty)
        tl.store(mlp_in_ptr + row * width + cols, mlp_in, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _sandwich_norm_res_bwd_dx_kernel(
        x_ptr,
        new_res_ptr,
        w_post_ptr,
        w_pre_ptr,
        rstd1_ptr,
        rstd2_ptr,
        dnr_ptr,
        dmi_ptr,
        dres_ptr,
        dx_ptr,
        n_rows,
        width,
        stride_x,
        stride_dnr,
        stride_dmi,
        HAS_DNR: tl.constexpr,
        HAS_DMI: tl.constexpr,
        NEED_DRES: tl.constexpr,
        NEED_DX: tl.constexpr,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        out_ty = dres_ptr.dtype.element_ty

        d_total = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if HAS_DNR:
            d_total += tl.load(dnr_ptr + row * stride_dnr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_DMI:
            nr = tl.load(new_res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
            rstd2 = tl.load(rstd2_ptr + row)
            w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
            dmi = tl.load(dmi_ptr + row * stride_dmi + cols, mask=mask, other=0.0).to(tl.float32)
            nr_norm = nr * rstd2
            u2 = dmi * w2
            dot2 = tl.sum(u2 * nr_norm, axis=0) / width
            d_pre = (rstd2 * (u2 - nr_norm * dot2)).to(out_ty).to(tl.float32)
            d_total += d_pre

        d_res_cast = d_total.to(out_ty)
        if NEED_DRES:
            tl.store(dres_ptr + row * width + cols, d_res_cast, mask=mask)
        if NEED_DX:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row)
            w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
            x_norm = x * rstd1
            u1 = d_res_cast.to(tl.float32) * w1
            dot1 = tl.sum(u1 * x_norm, axis=0) / width
            dx = rstd1 * (u1 - x_norm * dot1)
            tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "n_progs"])
    def _sandwich_norm_res_bwd_all_kernel(
        x_ptr,
        new_res_ptr,
        w_post_ptr,
        w_pre_ptr,
        rstd1_ptr,
        rstd2_ptr,
        dnr_ptr,
        dmi_ptr,
        dres_ptr,
        dx_ptr,
        partial_dw1_ptr,
        partial_dw2_ptr,
        n_rows,
        width,
        stride_x,
        stride_dnr,
        stride_dmi,
        n_progs,
        HAS_DNR: tl.constexpr,
        HAS_DMI: tl.constexpr,
        NEED_DRES: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW1: tl.constexpr,
        NEED_DW2: tl.constexpr,
        OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < width
        out_ty = dres_ptr.dtype.element_ty
        w1 = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        w2 = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32) + OFFSET
        dw1_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw2_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        row = pid
        while row < n_rows:
            d_total = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if HAS_DNR:
                d_total += tl.load(dnr_ptr + row * stride_dnr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_DMI:
                nr = tl.load(new_res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
                rstd2 = tl.load(rstd2_ptr + row)
                dmi = tl.load(dmi_ptr + row * stride_dmi + cols, mask=mask, other=0.0).to(tl.float32)
                nr_norm = nr * rstd2
                if NEED_DW2:
                    dw2_acc += dmi * nr_norm
                u2 = dmi * w2
                dot2 = tl.sum(u2 * nr_norm, axis=0) / width
                d_pre = (rstd2 * (u2 - nr_norm * dot2)).to(out_ty).to(tl.float32)
                d_total += d_pre

            d_res_cast = d_total.to(out_ty)
            if NEED_DRES:
                tl.store(dres_ptr + row * width + cols, d_res_cast, mask=mask)
            if NEED_DX or NEED_DW1:
                x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
                rstd1 = tl.load(rstd1_ptr + row)
                x_norm = x * rstd1
                d_res_f = d_res_cast.to(tl.float32)
                if NEED_DW1:
                    dw1_acc += d_res_f * x_norm
                if NEED_DX:
                    u1 = d_res_f * w1
                    dot1 = tl.sum(u1 * x_norm, axis=0) / width
                    dx = rstd1 * (u1 - x_norm * dot1)
                    tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            row += n_progs

        if NEED_DW1:
            tl.store(partial_dw1_ptr + pid * width + cols, dw1_acc, mask=mask)
        if NEED_DW2:
            tl.store(partial_dw2_ptr + pid * width + cols, dw2_acc, mask=mask)

    @triton.jit
    def _qk_norm_rope_group_fwd(
        in_ptr,
        out_ptr,
        rstd_ptr,
        tok,
        h0,
        n_heads,
        stride_t,
        stride_h,
        c1,
        c2,
        s1,
        s2,
        scale,
        eps,
        HAS_ROPE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        HEADS_PER_BLK: tl.constexpr,
    ):
        h_offs = h0 + tl.arange(0, HEADS_PER_BLK)
        d_offs = tl.arange(0, HALF_D)
        half_dim = HEAD_DIM // 2
        h_mask = h_offs < n_heads
        d_mask = d_offs < half_dim
        mask = h_mask[:, None] & d_mask[None, :]

        in_base = in_ptr + tok * stride_t + h_offs[:, None].to(tl.int64) * stride_h
        out_base = out_ptr + (tok * n_heads + h_offs[:, None].to(tl.int64)) * HEAD_DIM
        rstd_base = rstd_ptr + tok * n_heads + h_offs

        x1 = tl.load(in_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_base + half_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / HEAD_DIM + eps)
        tl.store(rstd_base, rstd, mask=h_mask)

        s_vec = (rstd * scale)[:, None]
        u1 = x1 * s_vec
        u2 = x2 * s_vec
        if HAS_ROPE:
            y1 = u1 * c1 - u2 * s1
            y2 = u2 * c2 + u1 * s2
        else:
            y1 = u1
            y2 = u2
        out_ty = out_ptr.dtype.element_ty
        tl.store(out_base + d_offs[None, :], y1.to(out_ty), mask=mask)
        tl.store(out_base + half_dim + d_offs[None, :], y2.to(out_ty), mask=mask)

    @triton.jit
    def _qk_norm_rope_group_bwd(
        in_ptr,
        rstd_ptr,
        dout_ptr,
        dx_ptr,
        tok,
        h0,
        n_heads,
        stride_t,
        stride_h,
        stride_dt,
        stride_dh,
        stride_out_t,
        c1,
        c2,
        s1,
        s2,
        scale,
        HAS_ROPE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        HEADS_PER_BLK: tl.constexpr,
    ):
        h_offs = h0 + tl.arange(0, HEADS_PER_BLK)
        d_offs = tl.arange(0, HALF_D)
        half_dim = HEAD_DIM // 2
        h_mask = h_offs < n_heads
        d_mask = d_offs < half_dim
        mask = h_mask[:, None] & d_mask[None, :]

        in_base = in_ptr + tok * stride_t + h_offs[:, None].to(tl.int64) * stride_h
        dout_base = dout_ptr + tok * stride_dt + h_offs[:, None].to(tl.int64) * stride_dh
        dx_base = dx_ptr + tok * stride_out_t + h_offs[:, None].to(tl.int64) * HEAD_DIM
        rstd = tl.load(rstd_ptr + tok * n_heads + h_offs, mask=h_mask, other=0.0)

        dy1 = tl.load(dout_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dout_base + half_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_ROPE:
            du1 = dy1 * c1 + dy2 * s2
            du2 = -dy1 * s1 + dy2 * c2
        else:
            du1 = dy1
            du2 = dy2

        g1 = du1 * scale
        g2 = du2 * scale
        x1 = tl.load(in_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_base + half_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd_col = rstd[:, None]
        xn1 = x1 * rstd_col
        xn2 = x2 * rstd_col
        dot = (tl.sum(g1 * xn1 + g2 * xn2, axis=1) / HEAD_DIM)[:, None]
        dx1 = rstd_col * (g1 - xn1 * dot)
        dx2 = rstd_col * (g2 - xn2 * dot)
        dx_ty = dx_ptr.dtype.element_ty
        tl.store(dx_base + d_offs[None, :], dx1.to(dx_ty), mask=mask)
        tl.store(dx_base + half_dim + d_offs[None, :], dx2.to(dx_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "n_q_heads", "n_k_heads", "n_q_groups", "qk_scale", "eps"])
    def _qk_norm_rope_bshd_fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        n_tokens,
        seq_len,
        n_q_heads,
        n_k_heads,
        n_q_groups,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        qk_scale,
        eps,
        HAS_ROPE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        HEADS_PER_BLK: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        grp = tl.program_id(1)
        if tok >= n_tokens:
            return

        half_dim = HEAD_DIM // 2
        d_offs = tl.arange(0, HALF_D)
        d_mask = d_offs < half_dim
        if HAS_ROPE:
            b_idx = tok // seq_len
            s_idx = tok % seq_len
            c_base = cos_ptr + b_idx * stride_cb + s_idx * stride_cs
            s_base = sin_ptr + b_idx * stride_sb + s_idx * stride_ss
            c1 = tl.load(c_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            c2 = tl.load(c_base + half_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            s1 = tl.load(s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            s2 = tl.load(s_base + half_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        else:
            c1 = 0.0
            c2 = 0.0
            s1 = 0.0
            s2 = 0.0

        if grp < n_q_groups:
            _qk_norm_rope_group_fwd(
                q_ptr,
                qo_ptr,
                rstd_q_ptr,
                tok,
                grp * HEADS_PER_BLK,
                n_q_heads,
                stride_qt,
                stride_qh,
                c1,
                c2,
                s1,
                s2,
                qk_scale,
                eps,
                HAS_ROPE=HAS_ROPE,
                HEAD_DIM=HEAD_DIM,
                HALF_D=HALF_D,
                HEADS_PER_BLK=HEADS_PER_BLK,
            )
        else:
            _qk_norm_rope_group_fwd(
                k_ptr,
                ko_ptr,
                rstd_k_ptr,
                tok,
                (grp - n_q_groups) * HEADS_PER_BLK,
                n_k_heads,
                stride_kt,
                stride_kh,
                c1,
                c2,
                s1,
                s2,
                1.0,
                eps,
                HAS_ROPE=HAS_ROPE,
                HEAD_DIM=HEAD_DIM,
                HALF_D=HALF_D,
                HEADS_PER_BLK=HEADS_PER_BLK,
            )

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "n_q_heads", "n_k_heads", "n_q_groups", "qk_scale"])
    def _qk_norm_rope_bshd_bwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        dqo_ptr,
        dko_ptr,
        dq_ptr,
        dk_ptr,
        n_tokens,
        seq_len,
        n_q_heads,
        n_k_heads,
        n_q_groups,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_dqt,
        stride_dqh,
        stride_dkt,
        stride_dkh,
        stride_dq_out_t,
        stride_dk_out_t,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        qk_scale,
        HAS_ROPE: tl.constexpr,
        NEED_DQ: tl.constexpr,
        NEED_DK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        HEADS_PER_BLK: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        grp = tl.program_id(1)
        if tok >= n_tokens:
            return

        half_dim = HEAD_DIM // 2
        d_offs = tl.arange(0, HALF_D)
        d_mask = d_offs < half_dim
        if HAS_ROPE:
            b_idx = tok // seq_len
            s_idx = tok % seq_len
            c_base = cos_ptr + b_idx * stride_cb + s_idx * stride_cs
            s_base = sin_ptr + b_idx * stride_sb + s_idx * stride_ss
            c1 = tl.load(c_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            c2 = tl.load(c_base + half_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            s1 = tl.load(s_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
            s2 = tl.load(s_base + half_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        else:
            c1 = 0.0
            c2 = 0.0
            s1 = 0.0
            s2 = 0.0

        if grp < n_q_groups:
            if NEED_DQ:
                _qk_norm_rope_group_bwd(
                    q_ptr,
                    rstd_q_ptr,
                    dqo_ptr,
                    dq_ptr,
                    tok,
                    grp * HEADS_PER_BLK,
                    n_q_heads,
                    stride_qt,
                    stride_qh,
                    stride_dqt,
                    stride_dqh,
                    stride_dq_out_t,
                    c1,
                    c2,
                    s1,
                    s2,
                    qk_scale,
                    HAS_ROPE=HAS_ROPE,
                    HEAD_DIM=HEAD_DIM,
                    HALF_D=HALF_D,
                    HEADS_PER_BLK=HEADS_PER_BLK,
                )
        else:
            if NEED_DK:
                _qk_norm_rope_group_bwd(
                    k_ptr,
                    rstd_k_ptr,
                    dko_ptr,
                    dk_ptr,
                    tok,
                    (grp - n_q_groups) * HEADS_PER_BLK,
                    n_k_heads,
                    stride_kt,
                    stride_kh,
                    stride_dkt,
                    stride_dkh,
                    stride_dk_out_t,
                    c1,
                    c2,
                    s1,
                    s2,
                    1.0,
                    HAS_ROPE=HAS_ROPE,
                    HEAD_DIM=HEAD_DIM,
                    HALF_D=HALF_D,
                    HEADS_PER_BLK=HEADS_PER_BLK,
                )

    @triton.jit(do_not_specialize=["n_rows"])
    def _sigmoid_gate_2d_fwd_kernel(
        a_ptr,
        g_ptr,
        out_ptr,
        n_rows,
        width,
        stride_a,
        stride_g,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
            out = a * tl.sigmoid(g)
            tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "need_a", "need_g"])
    def _sigmoid_gate_2d_bwd_kernel(
        a_ptr,
        g_ptr,
        dy_ptr,
        da_ptr,
        dg_ptr,
        n_rows,
        width,
        stride_a,
        stride_g,
        stride_dy,
        stride_dg,
        need_a,
        need_g,
        BLOCK_W: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            if need_a != 0:
                tl.store(da_ptr + row * width + cols, (dy * s).to(da_ptr.dtype.element_ty), mask=mask)
            if need_g != 0:
                a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(dg_ptr + row * stride_dg + cols, (dy * a * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Eager PyTorch FP32 references (CPU / unsupported shapes / numerical parity)
# ---------------------------------------------------------------------------


def rms_norm_eager(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, offset: float = 0.0
) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        w = weight.float() if offset == 0.0 else (offset + weight.float())
        y = y * w
    return y.type_as(x)


def fused_post_norm_residual_add_eager(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float, *, offset: float = 1.0
) -> torch.Tensor:
    return residual + rms_norm_eager(x, weight, eps, offset=offset)


def fused_sandwich_norm_residual_eager(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
    *,
    offset: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    new_res = residual + rms_norm_eager(x, post_weight, post_eps, offset=offset)
    mlp_in = rms_norm_eager(new_res, pre_weight, pre_eps, offset=offset)
    return new_res, mlp_in


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fused_qk_norm_rope_bshd_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    qf = q.float()
    kf = k.float()
    qn = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps) * float(qk_scale)
    kn = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(2).float()
        s = sin.unsqueeze(2).float()
        qn = (qn * c) + (_rotate_half(qn) * s)
        kn = (kn * c) + (_rotate_half(kn) * s)
    return qn.to(q.dtype), kn.to(k.dtype)


def sigmoid_gate_mul_eager(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)


# ---------------------------------------------------------------------------
# Autograd wrappers + public dispatchers
# ---------------------------------------------------------------------------


def _run_rms_norm_bwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    dy_2d: torch.Tensor,
    rstd: torch.Tensor,
    *,
    offset: float,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, width = x_2d.shape
    block_d, num_warps = _norm_block(width)
    dx_2d = torch.empty((n_rows, width), dtype=x_2d.dtype, device=x_2d.device) if need_dx else None
    if need_dw and weight is not None:
        n_progs = min(n_rows, _MAX_DW_PROGRAMS)
        partial_dw = torch.empty((n_progs, width), dtype=torch.float32, device=x_2d.device)
        _rms_norm_bwd_dx_dw_kernel[(n_progs,)](
            x_2d,
            weight,
            dy_2d,
            rstd,
            dx_2d if dx_2d is not None else _dummy_of(x_2d),
            partial_dw,
            n_rows,
            width,
            x_2d.stride(0),
            dy_2d.stride(0),
            n_progs,
            NEED_DX=need_dx,
            OFFSET=offset,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx_2d, dw
    if need_dx:
        _rms_norm_bwd_dx_kernel[(n_rows,)](
            x_2d,
            weight if weight is not None else _dummy_of(x_2d),
            dy_2d,
            rstd,
            dx_2d,
            n_rows,
            width,
            x_2d.stride(0),
            dy_2d.stride(0),
            HAS_WEIGHT=weight is not None,
            OFFSET=offset,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
    return dx_2d, None


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
        x_2d = _as_2d_rows(x)
        n_rows, width = x_2d.shape
        out = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        block_d, num_warps = _norm_block(width)
        _rms_norm_fwd_kernel[(n_rows,)](
            x_2d,
            weight if weight is not None else _dummy_of(x_2d),
            out,
            rstd,
            n_rows,
            width,
            x_2d.stride(0),
            float(eps),
            HAS_WEIGHT=weight is not None,
            OFFSET=float(offset),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight if weight is not None else x_2d.new_empty(0), rstd)
        ctx.meta = (x.shape, weight is not None, float(offset))
        ctx.set_materialize_grads(False)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None
        x_2d, saved_w, rstd = ctx.saved_tensors
        in_shape, has_weight, offset = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dw = has_weight and ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None, None
        dy_2d = _as_2d_rows(grad_out)
        dx_2d, dw = _run_rms_norm_bwd(
            x_2d,
            saved_w if has_weight else None,
            dy_2d,
            rstd,
            offset=offset,
            need_dx=need_dx,
            need_dw=need_dw,
        )
        return (dx_2d.view(in_shape) if dx_2d is not None else None), dw, None, None


@torch.compiler.disable
def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, offset: float = 0.0
) -> torch.Tensor:
    """Fused FP32-precision RMSNorm (weightless, weighted, or ``(offset + w)`` centered)."""
    width = x.shape[-1] if x.ndim > 0 else 0
    can_triton = (
        triton is not None
        and x.is_cuda
        and not _is_dtensor(x)
        and not _is_dtensor(weight)
        and x.dtype in _SUPPORTED_DTYPES
        and x.numel() > 0
        and 0 < width <= _MAX_NORM_D
        and (
            weight is None
            or (weight.is_cuda and weight.dtype in _SUPPORTED_DTYPES and weight.ndim == 1 and weight.shape[0] == width)
        )
    )
    if not can_triton:
        return rms_norm_eager(x, weight, eps, offset=offset)
    if torch.is_grad_enabled() and (x.requires_grad or (weight is not None and weight.requires_grad)):
        return _FusedRMSNorm.apply(x, weight, float(eps), float(offset))
    x_2d = _as_2d_rows(x)
    n_rows, _ = x_2d.shape
    out = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
    rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    block_d, num_warps = _norm_block(width)
    _rms_norm_fwd_kernel[(n_rows,)](
        x_2d,
        weight if weight is not None else _dummy_of(x_2d),
        out,
        rstd,
        n_rows,
        width,
        x_2d.stride(0),
        float(eps),
        HAS_WEIGHT=weight is not None,
        OFFSET=float(offset),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out.view(x.shape)


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Muse Glimmer ``(1 + w) * rms_norm(x)`` in FP32."""
    return rms_norm(x, weight, eps, offset=1.0)


def post_norm_residual_add_fwd_with_rstd(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float, *, offset: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-grad forward of ``residual + centered_rms_norm(x, weight, eps)`` returning ``(out, rstd)`` for SAC."""
    r_2d = _as_2d_rows(residual)
    x_2d = _as_2d_rows(x)
    n_rows, width = x_2d.shape
    if (
        triton is not None
        and residual.is_cuda
        and x.is_cuda
        and weight.is_cuda
        and not _is_dtensor(residual)
        and not _is_dtensor(x)
        and not _is_dtensor(weight)
        and x.dtype in _SUPPORTED_DTYPES
        and 0 < width <= _MAX_NORM_D
    ):
        out = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        block_d, num_warps = _norm_block(width)
        _post_norm_res_add_fwd_kernel[(n_rows,)](
            r_2d,
            x_2d,
            weight,
            out,
            rstd,
            n_rows,
            width,
            r_2d.stride(0),
            x_2d.stride(0),
            float(eps),
            OFFSET=float(offset),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out.view(x.shape), rstd
    xf = x_2d.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1) + float(eps))
    w = weight.float() if offset == 0.0 else (float(offset) + weight.float())
    y = (xf * rstd.unsqueeze(-1) * w).type_as(x_2d)
    return (r_2d + y).view(x.shape), rstd


def rms_norm_bwd_direct(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_out: torch.Tensor,
    rstd: torch.Tensor,
    *,
    offset: float = 1.0,
    need_dx: bool = True,
    need_dw: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Direct RMSNorm backward from saved ``(x, rstd)`` used by Level-1 Skip-down_proj SAC."""
    x_2d = _as_2d_rows(x)
    dy_2d = _as_2d_rows(grad_out)
    n_rows, width = x_2d.shape
    if (
        triton is not None
        and x.is_cuda
        and weight.is_cuda
        and not _is_dtensor(x)
        and not _is_dtensor(weight)
        and x.dtype in _SUPPORTED_DTYPES
        and 0 < width <= _MAX_NORM_D
    ):
        dx_2d, dw = _run_rms_norm_bwd(
            x_2d, weight, dy_2d, rstd, offset=float(offset), need_dx=need_dx, need_dw=need_dw
        )
        return (dx_2d.view(x.shape) if dx_2d is not None else None), dw
    xf = x_2d.float()
    dyf = dy_2d.float()
    x_norm = xf * rstd.unsqueeze(-1)
    w = weight.float() if offset == 0.0 else (float(offset) + weight.float())
    dw = (dyf * x_norm).sum(dim=0).to(weight.dtype) if need_dw else None
    dx = None
    if need_dx:
        u = dyf * w
        dot = (u * x_norm).mean(dim=-1, keepdim=True)
        dx = (rstd.unsqueeze(-1) * (u - x_norm * dot)).to(x.dtype).view(x.shape)
    return dx, dw


class _FusedPostNormResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float, offset: float
    ) -> torch.Tensor:
        r_2d = _as_2d_rows(residual)
        x_2d = _as_2d_rows(x)
        n_rows, width = x_2d.shape
        out = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        block_d, num_warps = _norm_block(width)
        _post_norm_res_add_fwd_kernel[(n_rows,)](
            r_2d,
            x_2d,
            weight,
            out,
            rstd,
            n_rows,
            width,
            r_2d.stride(0),
            x_2d.stride(0),
            float(eps),
            OFFSET=float(offset),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.meta = (x.shape, float(offset))
        ctx.set_materialize_grads(False)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        x_2d, weight, rstd = ctx.saved_tensors
        in_shape, offset = ctx.meta
        need_dres = ctx.needs_input_grad[0]
        need_dx = ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        dres = grad_out if need_dres else None
        if not (need_dx or need_dw):
            return dres, None, None, None, None
        dy_2d = _as_2d_rows(grad_out)
        dx_2d, dw = _run_rms_norm_bwd(
            x_2d, weight, dy_2d, rstd, offset=offset, need_dx=need_dx, need_dw=need_dw
        )
        return dres, (dx_2d.view(in_shape) if dx_2d is not None else None), dw, None, None


@torch.compiler.disable
def fused_post_norm_residual_add(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float, *, offset: float = 1.0
) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(x, weight, eps)`` in one kernel."""
    width = x.shape[-1] if x.ndim > 0 else 0
    can_triton = (
        triton is not None
        and residual.is_cuda
        and x.is_cuda
        and weight.is_cuda
        and not _is_dtensor(residual)
        and not _is_dtensor(x)
        and not _is_dtensor(weight)
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and x.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and x.numel() > 0
        and 0 < width <= _MAX_NORM_D
        and weight.ndim == 1
        and weight.shape[0] == width
    )
    if not can_triton:
        return fused_post_norm_residual_add_eager(residual, x, weight, eps, offset=offset)
    if torch.is_grad_enabled() and (residual.requires_grad or x.requires_grad or weight.requires_grad):
        return _FusedPostNormResidualAdd.apply(residual, x, weight, float(eps), float(offset))
    r_2d = _as_2d_rows(residual)
    x_2d = _as_2d_rows(x)
    n_rows, _ = x_2d.shape
    out = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
    rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    block_d, num_warps = _norm_block(width)
    _post_norm_res_add_fwd_kernel[(n_rows,)](
        r_2d,
        x_2d,
        weight,
        out,
        rstd,
        n_rows,
        width,
        r_2d.stride(0),
        x_2d.stride(0),
        float(eps),
        OFFSET=float(offset),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out.view(x.shape)


class _FusedSandwichNormResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        post_weight: torch.Tensor,
        post_eps: float,
        pre_weight: torch.Tensor,
        pre_eps: float,
        offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_2d = _as_2d_rows(residual)
        x_2d = _as_2d_rows(x)
        n_rows, width = x_2d.shape
        new_res = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
        mlp_in = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
        rstd1 = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        rstd2 = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        block_d, num_warps = _norm_block(width)
        _sandwich_norm_res_fwd_kernel[(n_rows,)](
            r_2d,
            x_2d,
            post_weight,
            pre_weight,
            new_res,
            mlp_in,
            rstd1,
            rstd2,
            n_rows,
            width,
            r_2d.stride(0),
            x_2d.stride(0),
            float(post_eps),
            float(pre_eps),
            OFFSET=float(offset),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, new_res, post_weight, pre_weight, rstd1, rstd2)
        ctx.meta = (x.shape, float(offset))
        ctx.set_materialize_grads(False)
        return new_res.view(x.shape), mlp_in.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, d_new_res: torch.Tensor | None, d_mlp_in: torch.Tensor | None):
        if d_new_res is None and d_mlp_in is None:
            return None, None, None, None, None, None, None
        x_2d, new_res, post_w, pre_w, rstd1, rstd2 = ctx.saved_tensors
        in_shape, offset = ctx.meta
        need_dres = ctx.needs_input_grad[0]
        need_dx = ctx.needs_input_grad[1]
        need_dw1 = ctx.needs_input_grad[2]
        need_dw2 = ctx.needs_input_grad[4]
        if not (need_dres or need_dx or need_dw1 or need_dw2):
            return None, None, None, None, None, None, None

        n_rows, width = x_2d.shape
        block_d, num_warps = _norm_block(width)
        has_dnr = d_new_res is not None
        has_dmi = d_mlp_in is not None
        dnr_2d = _as_2d_rows(d_new_res) if has_dnr else _dummy_of(x_2d)
        dmi_2d = _as_2d_rows(d_mlp_in) if has_dmi else _dummy_of(x_2d)
        stride_dnr = dnr_2d.stride(0) if has_dnr else 0
        stride_dmi = dmi_2d.stride(0) if has_dmi else 0

        dres_2d = torch.empty((n_rows, width), dtype=x_2d.dtype, device=x_2d.device) if need_dres else None
        dx_2d = torch.empty((n_rows, width), dtype=x_2d.dtype, device=x_2d.device) if need_dx else None
        dw1 = None
        dw2 = None

        if need_dw1 or need_dw2:
            n_progs = min(n_rows, _MAX_DW_PROGRAMS)
            p_dw1 = torch.empty((n_progs, width), dtype=torch.float32, device=x_2d.device) if need_dw1 else _dummy_of(rstd1)
            p_dw2 = torch.empty((n_progs, width), dtype=torch.float32, device=x_2d.device) if need_dw2 else _dummy_of(rstd1)
            _sandwich_norm_res_bwd_all_kernel[(n_progs,)](
                x_2d,
                new_res,
                post_w,
                pre_w,
                rstd1,
                rstd2,
                dnr_2d,
                dmi_2d,
                dres_2d if dres_2d is not None else _dummy_of(x_2d),
                dx_2d if dx_2d is not None else _dummy_of(x_2d),
                p_dw1,
                p_dw2,
                n_rows,
                width,
                x_2d.stride(0),
                stride_dnr,
                stride_dmi,
                n_progs,
                HAS_DNR=has_dnr,
                HAS_DMI=has_dmi,
                NEED_DRES=need_dres,
                NEED_DX=need_dx,
                NEED_DW1=need_dw1,
                NEED_DW2=need_dw2,
                OFFSET=offset,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            if need_dw1:
                dw1 = p_dw1.sum(dim=0).to(post_w.dtype)
            if need_dw2:
                dw2 = p_dw2.sum(dim=0).to(pre_w.dtype)
        else:
            _sandwich_norm_res_bwd_dx_kernel[(n_rows,)](
                x_2d,
                new_res,
                post_w,
                pre_w,
                rstd1,
                rstd2,
                dnr_2d,
                dmi_2d,
                dres_2d if dres_2d is not None else _dummy_of(x_2d),
                dx_2d if dx_2d is not None else _dummy_of(x_2d),
                n_rows,
                width,
                x_2d.stride(0),
                stride_dnr,
                stride_dmi,
                HAS_DNR=has_dnr,
                HAS_DMI=has_dmi,
                NEED_DRES=need_dres,
                NEED_DX=need_dx,
                OFFSET=offset,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return (
            dres_2d.view(in_shape) if dres_2d is not None else None,
            dx_2d.view(in_shape) if dx_2d is not None else None,
            dw1,
            None,
            dw2,
            None,
            None,
        )


@torch.compiler.disable
def fused_sandwich_norm_residual(
    residual: torch.Tensor,
    x: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
    *,
    offset: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused post-attention centered norm + residual add + pre-FFN centered norm in one kernel."""
    width = x.shape[-1] if x.ndim > 0 else 0
    can_triton = (
        triton is not None
        and residual.is_cuda
        and x.is_cuda
        and post_weight.is_cuda
        and pre_weight.is_cuda
        and not _is_dtensor(residual)
        and not _is_dtensor(x)
        and not _is_dtensor(post_weight)
        and not _is_dtensor(pre_weight)
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and x.dtype in _SUPPORTED_DTYPES
        and post_weight.dtype in _SUPPORTED_DTYPES
        and pre_weight.dtype in _SUPPORTED_DTYPES
        and x.numel() > 0
        and 0 < width <= _MAX_NORM_D
        and post_weight.ndim == 1
        and pre_weight.ndim == 1
        and post_weight.shape[0] == width
        and pre_weight.shape[0] == width
    )
    if not can_triton:
        return fused_sandwich_norm_residual_eager(
            residual, x, post_weight, post_eps, pre_weight, pre_eps, offset=offset
        )
    if torch.is_grad_enabled() and (
        residual.requires_grad or x.requires_grad or post_weight.requires_grad or pre_weight.requires_grad
    ):
        return _FusedSandwichNormResidual.apply(
            residual, x, post_weight, float(post_eps), pre_weight, float(pre_eps), float(offset)
        )
    r_2d = _as_2d_rows(residual)
    x_2d = _as_2d_rows(x)
    n_rows, _ = x_2d.shape
    new_res = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
    mlp_in = torch.empty((n_rows, width), dtype=x.dtype, device=x.device)
    rstd1 = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    rstd2 = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    block_d, num_warps = _norm_block(width)
    _sandwich_norm_res_fwd_kernel[(n_rows,)](
        r_2d,
        x_2d,
        post_weight,
        pre_weight,
        new_res,
        mlp_in,
        rstd1,
        rstd2,
        n_rows,
        width,
        r_2d.stride(0),
        x_2d.stride(0),
        float(post_eps),
        float(pre_eps),
        OFFSET=float(offset),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return new_res.view(x.shape), mlp_in.view(x.shape)


def _bshd_token_strides(t: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Ensure ``t`` ``[B, S, H, D]`` is 3D-addressable across flattened ``B*S`` tokens without copying when regular."""
    b, s, h, d = t.shape
    if t.stride(-1) == 1 and (b == 1 or t.stride(0) == s * t.stride(1)):
        return t, t.stride(1), t.stride(2)
    t_c = t.contiguous()
    return t_c, t_c.stride(1), t_c.stride(2)


def _cos_sin_strides(t: torch.Tensor, batch: int, seq_len: int) -> tuple[torch.Tensor, int, int]:
    if t.stride(-1) != 1:
        t = t.contiguous()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    stride_b = 0 if t.shape[0] == 1 else t.stride(0)
    stride_s = t.stride(1)
    if t.shape[0] not in (1, batch) or t.shape[1] != seq_len:
        raise ValueError(f"Expected cos/sin shape [1|{batch}, {seq_len}, D], got {tuple(t.shape)}.")
    return t, stride_b, stride_s


class _FusedQKNormRopeBSHD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        qk_scale: float,
        eps: float,
        dy_all_slot: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, n_q_heads, head_dim = q.shape
        n_k_heads = k.shape[2]
        n_tokens = batch * seq_len
        q_in, stride_qt, stride_qh = _bshd_token_strides(q)
        k_in, stride_kt, stride_kh = _bshd_token_strides(k)
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_in, stride_cb, stride_cs = _cos_sin_strides(cos, batch, seq_len)
            sin_in, stride_sb, stride_ss = _cos_sin_strides(sin, batch, seq_len)
        else:
            cos_in = sin_in = _dummy_of(q_in)
            stride_cb = stride_cs = stride_sb = stride_ss = 0

        q_out = torch.empty((batch, seq_len, n_q_heads, head_dim), dtype=q.dtype, device=q.device)
        k_out = torch.empty((batch, seq_len, n_k_heads, head_dim), dtype=k.dtype, device=k.device)
        rstd_q = torch.empty((n_tokens, n_q_heads), dtype=torch.float32, device=q.device)
        rstd_k = torch.empty((n_tokens, n_k_heads), dtype=torch.float32, device=k.device)

        n_q_groups = triton.cdiv(n_q_heads, _HEADS_PER_BLK)
        n_k_groups = triton.cdiv(n_k_heads, _HEADS_PER_BLK)
        half_d = 1 << (head_dim // 2 - 1).bit_length()

        _qk_norm_rope_bshd_fwd_kernel[(n_tokens, n_q_groups + n_k_groups)](
            q_in,
            k_in,
            cos_in,
            sin_in,
            q_out,
            k_out,
            rstd_q,
            rstd_k,
            n_tokens,
            seq_len,
            n_q_heads,
            n_k_heads,
            n_q_groups,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            float(qk_scale),
            float(eps),
            HAS_ROPE=has_rope,
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            HEADS_PER_BLK=_HEADS_PER_BLK,
            num_warps=4,
        )

        ctx.save_for_backward(
            q_in,
            k_in,
            cos_in if has_rope else q_in.new_empty(0),
            sin_in if has_rope else q_in.new_empty(0),
            rstd_q,
            rstd_k,
        )
        ctx.dy_all_slot = dy_all_slot
        ctx.meta = (
            batch,
            seq_len,
            n_q_heads,
            n_k_heads,
            head_dim,
            half_d,
            has_rope,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            float(qk_scale),
        )
        ctx.set_materialize_grads(False)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None):
        if dq_out is None and dk_out is None:
            return None, None, None, None, None, None, None
        need_dq = ctx.needs_input_grad[0] and dq_out is not None
        need_dk = ctx.needs_input_grad[1] and dk_out is not None
        if not (need_dq or need_dk):
            return None, None, None, None, None, None, None

        q_in, k_in, cos_in, sin_in, rstd_q, rstd_k = ctx.saved_tensors
        (
            batch,
            seq_len,
            n_q_heads,
            n_k_heads,
            head_dim,
            half_d,
            has_rope,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            qk_scale,
        ) = ctx.meta
        n_tokens = batch * seq_len
        nq = n_q_heads * head_dim
        nk = n_k_heads * head_dim

        slot = ctx.dy_all_slot
        use_slot = (
            slot is not None
            and slot.get("total_cols", 0) >= nq + nk
            and slot.get("nq") == nq
            and slot.get("nk") == nk
            and slot.get("dtype") == q_in.dtype
        )
        dy_all = None
        if use_slot:
            dy_all = slot.get("buf")
            if dy_all is None or dy_all.shape != (n_tokens, slot["total_cols"]):
                dy_all = torch.empty((n_tokens, slot["total_cols"]), dtype=q_in.dtype, device=q_in.device)
                slot["buf"] = dy_all
            total_cols = slot["total_cols"]
            dy_all_3d = dy_all.view(batch, seq_len, total_cols)

        if need_dq:
            dqo_in, stride_dqt, stride_dqh = _bshd_token_strides(dq_out)
            if use_slot:
                dq_ptr = dy_all[:, 0:nq]
                dq_ret = dy_all_3d[:, :, 0:nq].view(batch, seq_len, n_q_heads, head_dim)
                stride_dq_out_t = total_cols
            else:
                dq_ptr = dq_ret = torch.empty((batch, seq_len, n_q_heads, head_dim), dtype=q_in.dtype, device=q_in.device)
                stride_dq_out_t = nq
        else:
            dqo_in = dq_ptr = _dummy_of(q_in)
            dq_ret = None
            stride_dqt = stride_dqh = 0
            stride_dq_out_t = nq

        if need_dk:
            dko_in, stride_dkt, stride_dkh = _bshd_token_strides(dk_out)
            if use_slot:
                dk_ptr = dy_all[:, nq : nq + nk]
                dk_ret = dy_all_3d[:, :, nq : nq + nk].view(batch, seq_len, n_k_heads, head_dim)
                stride_dk_out_t = total_cols
            else:
                dk_ptr = dk_ret = torch.empty((batch, seq_len, n_k_heads, head_dim), dtype=k_in.dtype, device=k_in.device)
                stride_dk_out_t = nk
        else:
            dko_in = dk_ptr = _dummy_of(k_in)
            dk_ret = None
            stride_dkt = stride_dkh = 0
            stride_dk_out_t = nk

        n_q_groups = triton.cdiv(n_q_heads, _HEADS_PER_BLK)
        n_k_groups = triton.cdiv(n_k_heads, _HEADS_PER_BLK)

        _qk_norm_rope_bshd_bwd_kernel[(n_tokens, n_q_groups + n_k_groups)](
            q_in,
            k_in,
            cos_in if has_rope else _dummy_of(q_in),
            sin_in if has_rope else _dummy_of(q_in),
            rstd_q,
            rstd_k,
            dqo_in,
            dko_in,
            dq_ptr,
            dk_ptr,
            n_tokens,
            seq_len,
            n_q_heads,
            n_k_heads,
            n_q_groups,
            stride_qt,
            stride_qh,
            stride_kt,
            stride_kh,
            stride_dqt,
            stride_dqh,
            stride_dkt,
            stride_dkh,
            stride_dq_out_t,
            stride_dk_out_t,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            qk_scale,
            HAS_ROPE=has_rope,
            NEED_DQ=need_dq,
            NEED_DK=need_dk,
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            HEADS_PER_BLK=_HEADS_PER_BLK,
            num_warps=4,
        )
        return dq_ret, dk_ret, None, None, None, None, None


@torch.compiler.disable
def fused_qk_norm_rope_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
    *,
    dy_all_slot: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BSHD Q/K weightless RMSNorm + Q ``qk_scale`` + optional RoPE in one Triton kernel."""
    head_dim = q.shape[-1] if q.ndim == 4 else 0
    has_rope = cos is not None and sin is not None
    can_triton = (
        triton is not None
        and q.is_cuda
        and k.is_cuda
        and not _is_dtensor(q)
        and not _is_dtensor(k)
        and q.ndim == 4
        and k.ndim == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == k.shape[-1]
        and q.dtype in _SUPPORTED_DTYPES
        and k.dtype == q.dtype
        and q.numel() > 0
        and k.numel() > 0
        and 0 < head_dim <= _MAX_HEAD_D
        and head_dim % 2 == 0
        and (not has_rope or (cos.is_cuda and sin.is_cuda and cos.shape[-1] == head_dim and sin.shape[-1] == head_dim))
    )
    if not can_triton:
        return fused_qk_norm_rope_bshd_eager(q, k, cos, sin, qk_scale, eps)
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _FusedQKNormRopeBSHD.apply(q, k, cos, sin, float(qk_scale), float(eps), dy_all_slot)
    # No-grad fast path.
    batch, seq_len, n_q_heads, _ = q.shape
    n_k_heads = k.shape[2]
    n_tokens = batch * seq_len
    q_in, stride_qt, stride_qh = _bshd_token_strides(q)
    k_in, stride_kt, stride_kh = _bshd_token_strides(k)
    if has_rope:
        cos_in, stride_cb, stride_cs = _cos_sin_strides(cos, batch, seq_len)
        sin_in, stride_sb, stride_ss = _cos_sin_strides(sin, batch, seq_len)
    else:
        cos_in = sin_in = _dummy_of(q_in)
        stride_cb = stride_cs = stride_sb = stride_ss = 0
    q_out = torch.empty((batch, seq_len, n_q_heads, head_dim), dtype=q.dtype, device=q.device)
    k_out = torch.empty((batch, seq_len, n_k_heads, head_dim), dtype=k.dtype, device=k.device)
    rstd_q = torch.empty((n_tokens, n_q_heads), dtype=torch.float32, device=q.device)
    rstd_k = torch.empty((n_tokens, n_k_heads), dtype=torch.float32, device=k.device)
    n_q_groups = triton.cdiv(n_q_heads, _HEADS_PER_BLK)
    n_k_groups = triton.cdiv(n_k_heads, _HEADS_PER_BLK)
    half_d = 1 << (head_dim // 2 - 1).bit_length()
    _qk_norm_rope_bshd_fwd_kernel[(n_tokens, n_q_groups + n_k_groups)](
        q_in,
        k_in,
        cos_in,
        sin_in,
        q_out,
        k_out,
        rstd_q,
        rstd_k,
        n_tokens,
        seq_len,
        n_q_heads,
        n_k_heads,
        n_q_groups,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_cb,
        stride_cs,
        stride_sb,
        stride_ss,
        float(qk_scale),
        float(eps),
        HAS_ROPE=has_rope,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        HEADS_PER_BLK=_HEADS_PER_BLK,
        num_warps=4,
    )
    return q_out, k_out


def _sigmoid_2d_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_w, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_w)), {"BLOCK_W": block_w, "ROWS": rows}


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor, dy_all_slot: dict | None = None
    ) -> torch.Tensor:
        in_shape = attn_output.shape
        a_2d = _as_2d_rows(attn_output)
        g_2d = _as_2d_rows(gate_logits)
        n_rows, width = a_2d.shape
        out = torch.empty((n_rows, width), dtype=attn_output.dtype, device=attn_output.device)
        grid, tile = _sigmoid_2d_launch(n_rows, width)
        _sigmoid_gate_2d_fwd_kernel[grid](
            a_2d, g_2d, out, n_rows, width, a_2d.stride(0), g_2d.stride(0), **tile, num_warps=4
        )
        ctx.save_for_backward(a_2d, g_2d)
        ctx.in_shape = in_shape
        ctx.dy_all_slot = dy_all_slot
        ctx.set_materialize_grads(False)
        return out.view(in_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        need_a, need_g = ctx.needs_input_grad[:2]
        if not (need_a or need_g):
            return None, None, None
        a_2d, g_2d = ctx.saved_tensors
        dy_2d = _as_2d_rows(grad_out)
        n_rows, width = a_2d.shape
        da = torch.empty((n_rows, width), dtype=a_2d.dtype, device=a_2d.device) if need_a else None

        dg_ptr = None
        dg_ret = None
        stride_dg = width
        if need_g:
            slot = ctx.dy_all_slot
            if (
                slot is not None
                and slot.get("ng") == width
                and slot.get("dtype") == g_2d.dtype
                and slot.get("offset_g", -1) >= 0
                and slot.get("offset_g", 0) + width <= slot.get("total_cols", 0)
            ):
                total_cols = slot["total_cols"]
                offset_g = slot["offset_g"]
                dy_all = slot.get("buf")
                if dy_all is None or dy_all.shape != (n_rows, total_cols):
                    dy_all = torch.empty((n_rows, total_cols), dtype=g_2d.dtype, device=g_2d.device)
                    slot["buf"] = dy_all
                dg_ptr = dy_all[:, offset_g : offset_g + width]
                dg_ret = dy_all.view(*ctx.in_shape[:-1], total_cols)[..., offset_g : offset_g + width]
                stride_dg = total_cols
            else:
                dg_ptr = torch.empty((n_rows, width), dtype=g_2d.dtype, device=g_2d.device)
                dg_ret = dg_ptr.view(ctx.in_shape)
                stride_dg = width

        grid, tile = _sigmoid_2d_launch(n_rows, width)
        _sigmoid_gate_2d_bwd_kernel[grid](
            a_2d,
            g_2d,
            dy_2d,
            da if da is not None else _dummy_of(a_2d),
            dg_ptr if dg_ptr is not None else _dummy_of(g_2d),
            n_rows,
            width,
            a_2d.stride(0),
            g_2d.stride(0),
            dy_2d.stride(0),
            stride_dg,
            int(need_a),
            int(need_g),
            **tile,
            num_warps=4,
        )
        return (
            da.view(ctx.in_shape) if da is not None else None,
            dg_ret,
            None,
        )


@torch.compiler.disable
def sigmoid_gate_mul(
    attn_output: torch.Tensor, gate_logits: torch.Tensor, *, dy_all_slot: dict | None = None
) -> torch.Tensor:
    """Fused ``attn_output * sigmoid(gate_logits)`` supporting row-strided ``gate_logits`` without copying."""
    if attn_output.shape != gate_logits.shape:
        raise ValueError(
            f"sigmoid_gate_mul expects matching shapes, got {tuple(attn_output.shape)} and {tuple(gate_logits.shape)}."
        )
    if not (
        triton is not None
        and attn_output.is_cuda
        and gate_logits.is_cuda
        and not _is_dtensor(attn_output)
        and not _is_dtensor(gate_logits)
        and attn_output.dtype in _SUPPORTED_DTYPES
        and gate_logits.dtype in _SUPPORTED_DTYPES
        and attn_output.numel() > 0
        and attn_output.ndim >= 2
    ):
        return sigmoid_gate_mul_eager(attn_output, gate_logits)
    if torch.is_grad_enabled() and (attn_output.requires_grad or gate_logits.requires_grad):
        return _FusedSigmoidGateMul.apply(attn_output, gate_logits, dy_all_slot)
    a_2d = _as_2d_rows(attn_output)
    g_2d = _as_2d_rows(gate_logits)
    n_rows, width = a_2d.shape
    out = torch.empty((n_rows, width), dtype=attn_output.dtype, device=attn_output.device)
    grid, tile = _sigmoid_2d_launch(n_rows, width)
    _sigmoid_gate_2d_fwd_kernel[grid](
        a_2d, g_2d, out, n_rows, width, a_2d.stride(0), g_2d.stride(0), **tile, num_warps=4
    )
    return out.view(attn_output.shape)


def warm_muse_glimmer_op_kernels(
    device: torch.device,
    dtypes: Iterable[torch.dtype] = (torch.bfloat16,),
    *,
    hidden_sizes: Iterable[int] = (6656,),
    head_dims: Iterable[int] = (128,),
    gate_widths: Iterable[int] = (4096,),
    trainable_norms: bool = False,
) -> None:
    """Pre-compile all Muse Glimmer block Triton kernels (fwd + bwd) on ``device``."""
    if triton is None or device.type != "cuda":
        return
    for dtype in dict.fromkeys(dtypes):
        if dtype not in _SUPPORTED_DTYPES:
            continue
        for hidden in dict.fromkeys(hidden_sizes):
            if not (0 < hidden <= _MAX_NORM_D):
                continue
            x = torch.zeros((2, 4, hidden), dtype=dtype, device=device, requires_grad=True)
            r = torch.zeros((2, 4, hidden), dtype=dtype, device=device, requires_grad=True)
            w1 = torch.zeros((hidden,), dtype=dtype, device=device, requires_grad=trainable_norms)
            w2 = torch.zeros((hidden,), dtype=dtype, device=device, requires_grad=trainable_norms)
            # Weightless & weighted RMSNorm, centered RMSNorm, post-norm res add, sandwich norm-res.
            for out in (
                rms_norm(x, None, 1e-5, offset=0.0),
                rms_norm(x, w1, 1e-5, offset=0.0),
                centered_rms_norm(x, w1, 1e-5),
                fused_post_norm_residual_add(r, x, w1, 1e-8),
            ):
                out.sum().backward()
            nr, mi = fused_sandwich_norm_residual(r, x, w1, 1e-8, w2, 1e-5)
            (nr.sum() + mi.sum()).backward()

        for hd in dict.fromkeys(head_dims):
            if not (0 < hd <= _MAX_HEAD_D and hd % 2 == 0):
                continue
            q = torch.zeros((1, 4, 8, hd), dtype=dtype, device=device, requires_grad=True)
            k = torch.zeros((1, 4, 2, hd), dtype=dtype, device=device, requires_grad=True)
            cos = torch.ones((1, 4, hd), dtype=dtype, device=device)
            sin = torch.zeros((1, 4, hd), dtype=dtype, device=device)
            qo, ko = fused_qk_norm_rope_bshd(q, k, cos, sin, 3.87, 1e-5)
            (qo.sum() + ko.sum()).backward()
            qo2, ko2 = fused_qk_norm_rope_bshd(q, k, None, None, 3.87, 1e-5)
            (qo2.sum() + ko2.sum()).backward()

        for gw in dict.fromkeys(gate_widths):
            a = torch.zeros((2, 4, gw), dtype=dtype, device=device, requires_grad=True)
            g = torch.zeros((2, 4, gw), dtype=dtype, device=device, requires_grad=True)
            sigmoid_gate_mul(a, g).sum().backward()
