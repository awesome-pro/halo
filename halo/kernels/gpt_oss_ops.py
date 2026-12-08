"""Fused Triton kernels for GPT-OSS blocks: direct BSHD half-width RoPE, Gemma-mode residual-RMSNorm,
top-k + softmax router, and single-pass auxiliary load-balancing loss. Every op provides an exact PyTorch CPU
fallback for unit tests and non-CUDA hosts."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_DW_CTAS = 256
_MAX_AUX_CTAS = 256


if triton is not None:

    @triton.jit(do_not_specialize=["seq_len", "stride_qb", "stride_qs", "stride_kb", "stride_ks", "stride_cb", "stride_cs"])
    def _gptoss_rope_bshd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        seq_len,
        num_q_heads,
        num_k_heads,
        half_dim,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_cb,
        stride_cs,
        stride_qob,
        stride_qos,
        stride_qoh,
        stride_kob,
        stride_kos,
        stride_koh,
        COS_HAS_BATCH: tl.constexpr,
        IS_BWD: tl.constexpr,
        BLOCK_HEADS: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        """Apply half-width GPT-OSS RoPE across ``BLOCK_HEADS`` BSHD heads per CTA (reuses cos/sin 8x in registers)."""
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        b = tok // seq_len
        s = tok % seq_len
        cols = tl.arange(0, BLOCK_HALF)
        col_mask = cols < half_dim

        cb = b if COS_HAS_BATCH else tl.zeros((), dtype=tl.int64)
        cos_off = cb * stride_cb + s * stride_cs + cols
        c = tl.load(cos_ptr + cos_off, mask=col_mask, other=0.0).to(q_ptr.dtype.element_ty)[None, :]
        sn = tl.load(sin_ptr + cos_off, mask=col_mask, other=0.0).to(q_ptr.dtype.element_ty)[None, :]

        q_blks = (num_q_heads + BLOCK_HEADS - 1) // BLOCK_HEADS
        h_offs = tl.arange(0, BLOCK_HEADS).to(tl.int64)
        if h_blk < q_blks:
            heads = h_blk * BLOCK_HEADS + h_offs
            mask = (heads < num_q_heads)[:, None] & col_mask[None, :]
            in_base = q_ptr + b * stride_qb + s * stride_qs + heads[:, None] * stride_qh
            out_base = q_out_ptr + b * stride_qob + s * stride_qos + heads[:, None] * stride_qoh
            x0 = tl.load(in_base + cols[None, :], mask=mask, other=0.0)
            x1 = tl.load(in_base + half_dim + cols[None, :], mask=mask, other=0.0)
            if IS_BWD:
                y0 = x0 * c + x1 * sn
                y1 = x1 * c - x0 * sn
            else:
                y0 = x0 * c - x1 * sn
                y1 = x1 * c + x0 * sn
            tl.store(out_base + cols[None, :], y0.to(q_out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_base + half_dim + cols[None, :], y1.to(q_out_ptr.dtype.element_ty), mask=mask)
        else:
            k_blk = h_blk - q_blks
            heads = k_blk * BLOCK_HEADS + h_offs
            mask = (heads < num_k_heads)[:, None] & col_mask[None, :]
            in_base = k_ptr + b * stride_kb + s * stride_ks + heads[:, None] * stride_kh
            out_base = k_out_ptr + b * stride_kob + s * stride_kos + heads[:, None] * stride_koh
            x0 = tl.load(in_base + cols[None, :], mask=mask, other=0.0)
            x1 = tl.load(in_base + half_dim + cols[None, :], mask=mask, other=0.0)
            if IS_BWD:
                y0 = x0 * c + x1 * sn
                y1 = x1 * c - x0 * sn
            else:
                y0 = x0 * c - x1 * sn
                y1 = x1 * c + x0 * sn
            tl.store(out_base + cols[None, :], y0.to(k_out_ptr.dtype.element_ty), mask=mask)
            tl.store(out_base + half_dim + cols[None, :], y1.to(k_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _residual_rms_norm_gemma_fwd_kernel(
        res_ptr,
        delta_ptr,
        w_ptr,
        new_res_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden,
        eps,
        CAST_LLAMA: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused ``new_res = res + delta; out = RMSNorm(new_res, w, eps)`` (Gemma or Liger-Llama casting mode)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        off = row * hidden + cols

        res_v = tl.load(res_ptr + off, mask=mask, other=0.0)
        delta_v = tl.load(delta_ptr + off, mask=mask, other=0.0)
        new_res = (res_v.to(tl.float32) + delta_v.to(tl.float32)).to(res_ptr.dtype.element_ty)
        tl.store(new_res_ptr + off, new_res, mask=mask)

        x_f32 = new_res.to(tl.float32)
        var = tl.sum(x_f32 * x_f32, axis=0) / hidden
        rstd = tl.math.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)

        if CAST_LLAMA:
            x_hat = (x_f32 * rstd).to(out_ptr.dtype.element_ty).to(tl.float32)
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(out_ptr.dtype.element_ty).to(tl.float32)
            y = (x_hat * w_f32).to(out_ptr.dtype.element_ty)
        else:
            w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (x_f32 * rstd * w_f32).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + off, y, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _residual_rms_norm_gemma_bwd_kernel(
        new_res_ptr,
        rstd_ptr,
        w_ptr,
        d_new_res_ptr,
        d_out_ptr,
        d_in_ptr,
        partial_dw_ptr,
        n_rows,
        hidden,
        num_ctas,
        HAS_D_NEW_RES: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        CAST_LLAMA: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Persistent atomic-free backward for fused residual + RMSNorm (Gemma or Liger-Llama casting mode)."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, n_rows, num_ctas):
            off = row * hidden + cols
            x_f32 = tl.load(new_res_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            dy_f32 = tl.load(d_out_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x_hat = x_f32 * rstd
            if CAST_LLAMA:
                x_hat_dw = x_hat.to(d_in_ptr.dtype.element_ty).to(tl.float32)
                if COMPUTE_DW:
                    acc_dw += dy_f32 * x_hat_dw
                dy_w = (dy_f32 * w_f32).to(d_in_ptr.dtype.element_ty).to(tl.float32)
            else:
                if COMPUTE_DW:
                    acc_dw += dy_f32 * x_hat
                dy_w = dy_f32 * w_f32
            mean_dot = tl.sum(dy_w * x_hat, axis=0) / hidden
            dx = rstd * (dy_w - x_hat * mean_dot)
            if HAS_D_NEW_RES:
                dx = dx + tl.load(d_new_res_ptr + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(d_in_ptr + off, dx.to(d_in_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_DW:
            tl.store(partial_dw_ptr + pid * hidden + cols, acc_dw, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _topk_softmax_fwd_kernel(
        logits_ptr,
        scores_ptr,
        indices_ptr,
        n_rows,
        num_experts,
        TOP_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Single-pass exact top-k + softmax over small expert counts (``num_experts <= 64``)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_E)
        mask = cols < num_experts
        vals = tl.load(logits_ptr + row * num_experts + cols, mask=mask, other=-float("inf")).to(tl.float32)

        # Iterative max selection with smallest-index deterministic tie-breaking matching torch.topk.
        top_vals = tl.full((BLOCK_E,), -float("inf"), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            mx = tl.max(vals, axis=0)
            idx = tl.min(tl.where(mask & (vals == mx), cols, BLOCK_E), axis=0)
            tl.store(indices_ptr + row * TOP_K + k, idx.to(tl.int64))
            top_vals = tl.where(cols == k, mx, top_vals)
            vals = tl.where(cols == idx, -float("inf"), vals)

        k_mask = cols < TOP_K
        k_max = tl.max(top_vals, axis=0)
        exps = tl.where(k_mask, tl.exp(top_vals - k_max), 0.0)
        probs = exps / tl.sum(exps, axis=0)
        tl.store(scores_ptr + row * TOP_K + cols, probs.to(scores_ptr.dtype.element_ty), mask=k_mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _topk_softmax_bwd_kernel(
        grad_scores_ptr,
        scores_ptr,
        indices_ptr,
        grad_logits_ptr,
        n_rows,
        num_experts,
        TOP_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Fused softmax backward + scatter into zeroed ``grad_logits [n_rows, E]`` in one coalesced store."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_E)
        k_mask = cols < TOP_K
        g = tl.load(grad_scores_ptr + row * TOP_K + cols, mask=k_mask, other=0.0).to(tl.float32)
        s = tl.load(scores_ptr + row * TOP_K + cols, mask=k_mask, other=0.0).to(tl.float32)
        dot = tl.sum(g * s, axis=0)
        dz = s * (g - dot)

        out_row = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            idx = tl.load(indices_ptr + row * TOP_K + k).to(tl.int32)
            val_k = tl.sum(tl.where(cols == k, dz, 0.0), axis=0)
            out_row = tl.where(cols == idx, val_k, out_row)

        e_mask = cols < num_experts
        tl.store(grad_logits_ptr + row * num_experts + cols, out_row.to(grad_logits_ptr.dtype.element_ty), mask=e_mask)

    @triton.jit(do_not_specialize=["n_layers", "n_tokens", "num_ctas"])
    def _aux_loss_fwd_kernel(
        logits_ptr,
        mask_ptr,
        partial_counts_ptr,
        partial_probs_ptr,
        n_layers,
        n_tokens,
        num_experts,
        num_ctas,
        TOP_K: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Single-pass persistent accumulation of top-k expert counts and softmax prob sums across all layers."""
        pid = tl.program_id(0).to(tl.int64)
        total = n_layers * n_tokens
        cols = tl.arange(0, BLOCK_E)
        e_mask = cols < num_experts

        acc_counts = tl.zeros((BLOCK_E,), dtype=tl.float32)
        acc_probs = tl.zeros((BLOCK_E,), dtype=tl.float32)

        for row in range(pid, total, num_ctas):
            tok = row % n_tokens
            m = tl.load(mask_ptr + tok).to(tl.float32) if HAS_MASK else 1.0
            if not HAS_MASK or m != 0.0:
                z = tl.load(logits_ptr + row * num_experts + cols, mask=e_mask, other=-float("inf")).to(tl.float32)
                z_max = tl.max(z, axis=0)
                exps = tl.where(e_mask, tl.exp(z - z_max), 0.0)
                probs = exps / tl.sum(exps, axis=0)
                acc_probs += probs * m

                # Select top-k on probs (matching upstream torch.topk(routing_weights, top_k)).
                rem = tl.where(e_mask, probs, -1.0)
                for _ in tl.static_range(TOP_K):
                    mx = tl.max(rem, axis=0)
                    idx = tl.min(tl.where(e_mask & (rem == mx), cols, BLOCK_E), axis=0)
                    acc_counts += tl.where(cols == idx, m, 0.0)
                    rem = tl.where(cols == idx, -1.0, rem)

        tl.store(partial_counts_ptr + pid * num_experts + cols, acc_counts, mask=e_mask)
        tl.store(partial_probs_ptr + pid * num_experts + cols, acc_probs, mask=e_mask)

    @triton.jit(do_not_specialize=["n_layers", "n_tokens"])
    def _aux_loss_bwd_kernel(
        logits_ptr,
        mask_ptr,
        tokens_per_expert_ptr,
        grad_scale_ptr,
        grad_logits_ptr,
        n_layers,
        n_tokens,
        num_experts,
        HAS_MASK: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Exact analytical backward: ``dz = scale * m_t * p * (f - sum(p * f))``."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_E)
        e_mask = cols < num_experts
        scale = tl.load(grad_scale_ptr).to(tl.float32)
        tok = row % n_tokens
        m = tl.load(mask_ptr + tok).to(tl.float32) if HAS_MASK else 1.0
        if HAS_MASK and m == 0.0:
            tl.store(
                grad_logits_ptr + row * num_experts + cols,
                tl.zeros((BLOCK_E,), dtype=grad_logits_ptr.dtype.element_ty),
                mask=e_mask,
            )
        else:
            z = tl.load(logits_ptr + row * num_experts + cols, mask=e_mask, other=-float("inf")).to(tl.float32)
            z_max = tl.max(z, axis=0)
            exps = tl.where(e_mask, tl.exp(z - z_max), 0.0)
            probs = exps / tl.sum(exps, axis=0)
            f = tl.load(tokens_per_expert_ptr + cols, mask=e_mask, other=0.0).to(tl.float32)
            dot = tl.sum(probs * f, axis=0)
            dz = (scale * m) * probs * (f - dot)
            tl.store(grad_logits_ptr + row * num_experts + cols, dz.to(grad_logits_ptr.dtype.element_ty), mask=e_mask)


# ---------------------------------------------------------------------------
# 1. Direct BSHD Half-Width RoPE
# ---------------------------------------------------------------------------


def _gptoss_rope_bshd_eager(
    q_bshd: torch.Tensor, k_bshd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    half_dim = q_bshd.shape[-1] // 2
    c = cos[..., :half_dim].unsqueeze(2)
    s = sin[..., :half_dim].unsqueeze(2)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x0, x1 = x.chunk(2, dim=-1)
        return torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1)

    return _rot(q_bshd), _rot(k_bshd)


class _FusedGptOssRopeBSHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_bshd: torch.Tensor, k_bshd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        batch, seq_len, num_q_heads, head_dim = q_bshd.shape
        num_k_heads = k_bshd.shape[2]
        half_dim = head_dim // 2
        if cos.shape[-1] > half_dim:
            cos = cos[..., :half_dim]
            sin = sin[..., :half_dim]
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        if q_bshd.stride(-1) != 1:
            q_bshd = q_bshd.contiguous()
        if k_bshd.stride(-1) != 1:
            k_bshd = k_bshd.contiguous()

        q_out = torch.empty_like(q_bshd, memory_format=torch.contiguous_format)
        k_out = torch.empty_like(k_bshd, memory_format=torch.contiguous_format)
        block_half = triton.next_power_of_2(half_dim)
        block_heads = 8
        cos_has_batch = cos_c.shape[0] == batch and batch > 1
        grid = (batch * seq_len, triton.cdiv(num_q_heads, block_heads) + triton.cdiv(num_k_heads, block_heads))
        _gptoss_rope_bshd_kernel[grid](
            q_bshd,
            k_bshd,
            cos_c,
            sin_c,
            q_out,
            k_out,
            seq_len,
            num_q_heads,
            num_k_heads,
            half_dim,
            q_bshd.stride(0),
            q_bshd.stride(1),
            q_bshd.stride(2),
            k_bshd.stride(0),
            k_bshd.stride(1),
            k_bshd.stride(2),
            cos_c.stride(0),
            cos_c.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            COS_HAS_BATCH=cos_has_batch,
            IS_BWD=False,
            BLOCK_HEADS=block_heads,
            BLOCK_HALF=block_half,
            num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.cos_has_batch = cos_has_batch
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        batch, seq_len, num_q_heads, head_dim = grad_q.shape
        num_k_heads = grad_k.shape[2]
        half_dim = head_dim // 2
        if grad_q.stride(-1) != 1:
            grad_q = grad_q.contiguous()
        if grad_k.stride(-1) != 1:
            grad_k = grad_k.contiguous()
        dq = torch.empty_like(grad_q, memory_format=torch.contiguous_format)
        dk = torch.empty_like(grad_k, memory_format=torch.contiguous_format)
        block_half = triton.next_power_of_2(half_dim)
        block_heads = 8
        grid = (batch * seq_len, triton.cdiv(num_q_heads, block_heads) + triton.cdiv(num_k_heads, block_heads))
        _gptoss_rope_bshd_kernel[grid](
            grad_q,
            grad_k,
            cos_c,
            sin_c,
            dq,
            dk,
            seq_len,
            num_q_heads,
            num_k_heads,
            half_dim,
            grad_q.stride(0),
            grad_q.stride(1),
            grad_q.stride(2),
            grad_k.stride(0),
            grad_k.stride(1),
            grad_k.stride(2),
            cos_c.stride(0),
            cos_c.stride(1),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            COS_HAS_BATCH=ctx.cos_has_batch,
            IS_BWD=True,
            BLOCK_HEADS=block_heads,
            BLOCK_HALF=block_half,
            num_warps=4,
        )
        return dq, dk, None, None


@torch.compiler.disable
def fused_gptoss_rope_bshd(
    q_bshd: torch.Tensor, k_bshd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct BSHD half-width RoPE for ``q_bshd [B, S, Hq, D]`` and ``k_bshd [B, S, Hk, D]``."""
    if (
        triton is not None
        and q_bshd.is_cuda
        and k_bshd.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and q_bshd.ndim == 4
        and k_bshd.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and q_bshd.dtype in _SUPPORTED_DTYPES
        and k_bshd.dtype == q_bshd.dtype
        and q_bshd.shape[-1] % 2 == 0
        and q_bshd.shape[-1] <= 512
        and q_bshd.numel() > 0
    ):
        return _FusedGptOssRopeBSHD.apply(q_bshd, k_bshd, cos, sin)
    return _gptoss_rope_bshd_eager(q_bshd, k_bshd, cos, sin)


# ---------------------------------------------------------------------------
# 2. Fused Residual Add + Gemma-mode RMSNorm
# ---------------------------------------------------------------------------


def fused_residual_rms_norm_gemma_eager(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float, *, casting_mode: str = "gemma"
) -> tuple[torch.Tensor, torch.Tensor]:
    new_res = residual + delta
    x_f32 = new_res.to(torch.float32)
    variance = x_f32.pow(2).mean(-1, keepdim=True)
    x_hat = x_f32 * torch.rsqrt(variance + eps)
    if casting_mode == "llama":
        normed = x_hat.to(new_res.dtype) * weight.to(new_res.dtype)
    else:
        normed = (weight.to(torch.float32) * x_hat).to(new_res.dtype)
    return new_res, normed


class _FusedResidualRMSNormGemma(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float, cast_llama: bool):
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        n_rows = residual.numel() // hidden
        res2d = residual.contiguous().view(n_rows, hidden)
        delta2d = delta.contiguous().view(n_rows, hidden)
        w1d = weight.contiguous()
        new_res = torch.empty_like(res2d)
        out = torch.empty_like(res2d)
        rstd = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        _residual_rms_norm_gemma_fwd_kernel[(n_rows,)](
            res2d,
            delta2d,
            w1d,
            new_res,
            out,
            rstd,
            n_rows,
            hidden,
            float(eps),
            CAST_LLAMA=cast_llama,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 2048 else 4,
        )
        ctx.save_for_backward(new_res, rstd, w1d)
        ctx.orig_shape = orig_shape
        ctx.delta_dtype = delta.dtype
        ctx.cast_llama = cast_llama
        return new_res.view(orig_shape), out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_new_res: torch.Tensor | None, grad_out: torch.Tensor | None):
        new_res, rstd, w1d = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_rows, hidden = new_res.shape
        compute_dw = ctx.needs_input_grad[2] and grad_out is not None
        if grad_out is None:
            if grad_new_res is None:
                return None, None, None, None, None
            return grad_new_res, grad_new_res.to(ctx.delta_dtype), None, None, None

        d_out2d = grad_out.contiguous().view(n_rows, hidden)
        has_d_new_res = grad_new_res is not None
        d_new_res2d = grad_new_res.contiguous().view(n_rows, hidden) if has_d_new_res else d_out2d
        d_in = torch.empty_like(new_res)
        num_ctas = min(n_rows, _MAX_DW_CTAS)
        partial_dw = (
            torch.empty((num_ctas, hidden), device=new_res.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=new_res.device, dtype=torch.float32)
        )
        block_h = triton.next_power_of_2(hidden)
        _residual_rms_norm_gemma_bwd_kernel[(num_ctas,)](
            new_res,
            rstd,
            w1d,
            d_new_res2d,
            d_out2d,
            d_in,
            partial_dw,
            n_rows,
            hidden,
            num_ctas,
            HAS_D_NEW_RES=has_d_new_res,
            COMPUTE_DW=compute_dw,
            CAST_LLAMA=ctx.cast_llama,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 2048 else 4,
        )
        dw = partial_dw.sum(dim=0).to(w1d.dtype) if compute_dw else None
        d_res = d_in.view(orig_shape)
        d_delta = d_res if ctx.delta_dtype == d_res.dtype else d_res.to(ctx.delta_dtype)
        return d_res, d_delta, dw, None, None


@torch.compiler.disable
def fused_residual_rms_norm_gemma(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float, *, casting_mode: str = "gemma"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``new_res = residual + delta; normed = RMSNorm(new_res, weight, eps)``."""
    hidden = residual.shape[-1]
    cast_llama = casting_mode == "llama"
    if (
        triton is not None
        and residual.is_cuda
        and delta.is_cuda
        and weight.is_cuda
        and not hasattr(weight, "_local_tensor")
        and residual.dtype in _SUPPORTED_DTYPES
        and delta.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and residual.shape == delta.shape
        and 0 < hidden <= 8192
        and residual.numel() > 0
    ):
        return _FusedResidualRMSNormGemma.apply(residual, delta, weight, eps, cast_llama)
    return fused_residual_rms_norm_gemma_eager(residual, delta, weight, eps, casting_mode=casting_mode)


# ---------------------------------------------------------------------------
# 3. Fused Top-K + Softmax Router
# ---------------------------------------------------------------------------


def topk_softmax_eager(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    top_vals, indices = torch.topk(router_logits, top_k, dim=-1)
    scores = F.softmax(top_vals, dim=-1, dtype=top_vals.dtype)
    return scores, indices


class _FusedTopKSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, router_logits: torch.Tensor, top_k: int):
        logits2d = router_logits.contiguous()
        n_rows, num_experts = logits2d.shape
        scores = torch.empty((n_rows, top_k), device=logits2d.device, dtype=logits2d.dtype)
        indices = torch.empty((n_rows, top_k), device=logits2d.device, dtype=torch.int64)
        if n_rows > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            _topk_softmax_fwd_kernel[(n_rows,)](
                logits2d,
                scores,
                indices,
                n_rows,
                num_experts,
                TOP_K=top_k,
                BLOCK_E=block_e,
                num_warps=1,
            )
        ctx.save_for_backward(scores, indices)
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.mark_non_differentiable(indices)
        return scores, indices

    @staticmethod
    def backward(ctx, grad_scores: torch.Tensor, _grad_indices):
        scores, indices = ctx.saved_tensors
        n_rows = scores.shape[0]
        num_experts = ctx.num_experts
        grad_logits = torch.empty((n_rows, num_experts), device=scores.device, dtype=scores.dtype)
        if n_rows > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            _topk_softmax_bwd_kernel[(n_rows,)](
                grad_scores.contiguous(),
                scores,
                indices,
                grad_logits,
                n_rows,
                num_experts,
                TOP_K=ctx.top_k,
                BLOCK_E=block_e,
                num_warps=1,
            )
        return grad_logits, None


@torch.compiler.disable
def fused_topk_softmax(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``topk + softmax`` for small-expert routers (``E <= 64, top_k <= 8``)."""
    if (
        triton is not None
        and router_logits.is_cuda
        and router_logits.ndim == 2
        and router_logits.dtype in _SUPPORTED_DTYPES
        and 0 < top_k <= 8
        and top_k <= router_logits.shape[1] <= 64
    ):
        return _FusedTopKSoftmax.apply(router_logits, top_k)
    return topk_softmax_eager(router_logits, top_k)


# ---------------------------------------------------------------------------
# 4. Fused Load-Balancing Aux Loss (Zero one_hot / bincount / 120-launch loop)
# ---------------------------------------------------------------------------


def load_balancing_loss_eager(
    gate_logits: torch.Tensor | tuple[torch.Tensor, ...] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Exact PyTorch reference matching ``transformers.models.gpt_oss.modeling_gpt_oss.load_balancing_loss_func``."""
    if gate_logits is None or not isinstance(gate_logits, tuple) or len(gate_logits) == 0:
        return 0
    compute_device = gate_logits[0].device
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows: torch.Tensor | float = 0.0

    flat_mask = (
        attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32) if attention_mask is not None else None
    )
    for layer_gate in gate_logits:
        routing_weights = F.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if flat_mask is None:
            tokens_per_expert_sum = (
                tokens_per_expert_sum + torch.bincount(selected_experts.reshape(-1), minlength=num_experts).float()
            )
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    return torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0)) * num_experts


class _FusedLoadBalancingLoss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        stacked_logits: torch.Tensor,
        flat_mask: torch.Tensor | None,
        num_experts: int,
        top_k: int,
    ) -> torch.Tensor:
        logits_c = stacked_logits.contiguous()
        n_layers, n_tokens, _ = logits_c.shape
        device = logits_c.device
        total_slots = n_layers * n_tokens
        has_mask = flat_mask is not None
        mask_c = flat_mask.contiguous() if has_mask else logits_c

        num_ctas = min(total_slots, _MAX_AUX_CTAS)
        partial_counts = torch.empty((num_ctas, num_experts), device=device, dtype=torch.float32)
        partial_probs = torch.empty((num_ctas, num_experts), device=device, dtype=torch.float32)
        block_e = max(16, triton.next_power_of_2(num_experts))

        _aux_loss_fwd_kernel[(num_ctas,)](
            logits_c,
            mask_c,
            partial_counts,
            partial_probs,
            n_layers,
            n_tokens,
            num_experts,
            num_ctas,
            TOP_K=top_k,
            HAS_MASK=has_mask,
            BLOCK_E=block_e,
            num_warps=1 if block_e <= 64 else 2,
        )

        counts_sum = partial_counts.sum(dim=0)
        probs_sum = partial_probs.sum(dim=0)
        if has_mask:
            total_rows = flat_mask.sum(dtype=torch.float32) * float(n_layers)
        else:
            total_rows = torch.tensor(float(total_slots), device=device, dtype=torch.float32)

        inv_total = torch.where(total_rows > 0.0, 1.0 / total_rows.clamp(min=1.0), torch.zeros_like(total_rows))
        tokens_per_expert = counts_sum * inv_total
        router_prob_per_expert = probs_sum * inv_total
        loss = torch.sum(tokens_per_expert * router_prob_per_expert) * float(num_experts)

        ctx.save_for_backward(
            logits_c,
            flat_mask if has_mask else logits_c.new_empty(0),
            tokens_per_expert,
            inv_total,
        )
        ctx.has_mask = has_mask
        ctx.num_experts = num_experts
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        logits_c, flat_mask, tokens_per_expert, inv_total = ctx.saved_tensors
        n_layers, n_tokens, num_experts = logits_c.shape
        grad_scale = (grad_loss.float() * float(num_experts) * inv_total).reshape(())
        grad_logits = torch.empty_like(logits_c)
        block_e = max(16, triton.next_power_of_2(num_experts))
        _aux_loss_bwd_kernel[(n_layers * n_tokens,)](
            logits_c,
            flat_mask if ctx.has_mask else logits_c,
            tokens_per_expert,
            grad_scale,
            grad_logits,
            n_layers,
            n_tokens,
            num_experts,
            HAS_MASK=ctx.has_mask,
            BLOCK_E=block_e,
            num_warps=1 if block_e <= 64 else 2,
        )
        return grad_logits, None, None, None


@torch.compiler.disable
def fused_load_balancing_loss(
    gate_logits: torch.Tensor | tuple[torch.Tensor, ...] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Drop-in fused replacement for ``modeling_gpt_oss.load_balancing_loss_func``."""
    if gate_logits is None or not isinstance(gate_logits, tuple) or len(gate_logits) == 0:
        return 0
    if (
        triton is None
        or num_experts is None
        or not (0 < top_k <= 8 and top_k <= num_experts <= 128)
    ):
        return load_balancing_loss_eager(gate_logits, num_experts, top_k, attention_mask)

    first = gate_logits[0]
    if (
        not first.is_cuda
        or first.ndim != 2
        or first.shape[0] == 0
        or first.shape[1] != num_experts
        or first.dtype not in _SUPPORTED_DTYPES
    ):
        return load_balancing_loss_eager(gate_logits, num_experts, top_k, attention_mask)

    target_shape = first.shape
    target_dtype = first.dtype
    device = first.device
    if not all(g.ndim == 2 and g.shape == target_shape and g.dtype == target_dtype for g in gate_logits):
        return load_balancing_loss_eager(gate_logits, num_experts, top_k, attention_mask)

    flat_mask = None
    if attention_mask is not None:
        flat_mask = attention_mask.reshape(-1)
        if flat_mask.numel() != target_shape[0]:
            return load_balancing_loss_eager(gate_logits, num_experts, top_k, attention_mask)
        flat_mask = flat_mask.to(device=device, dtype=torch.float32)

    stacked = torch.stack([g if g.device == device else g.to(device) for g in gate_logits], dim=0)
    return _FusedLoadBalancingLoss.apply(stacked, flat_mask, num_experts, top_k)


def warm_gpt_oss_op_kernels(
    device: torch.device,
    *,
    hidden_size: int,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_experts: int,
    top_k: int,
    dtypes: Iterable[torch.dtype] = (torch.bfloat16,),
    router_dtypes: Iterable[torch.dtype] = (torch.bfloat16, torch.float32),
) -> None:
    """Pre-compile GPT-OSS Triton block kernels before the first DeepEP dispatch."""
    if triton is None or device.type != "cuda":
        return
    with torch.inference_mode(False), torch.enable_grad():
        for dtype in dict.fromkeys(dtypes):
            if dtype not in _SUPPORTED_DTYPES:
                continue
            q = torch.zeros((1, 4, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, 4, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            cos = torch.ones((1, 4, head_dim // 2), device=device, dtype=dtype)
            sin = torch.zeros((1, 4, head_dim // 2), device=device, dtype=dtype)
            q_out, k_out = fused_gptoss_rope_bshd(q, k, cos, sin)
            torch.autograd.grad(q_out.sum() + k_out.sum(), (q, k))

            res = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
            delta = torch.zeros((1, 4, hidden_size), device=device, dtype=dtype, requires_grad=True)
            w = torch.ones((hidden_size,), device=device, dtype=torch.float32, requires_grad=True)
            w_bf = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
            for cm in ("gemma", "llama"):
                new_res, normed = fused_residual_rms_norm_gemma(res, delta, w, 1e-5, casting_mode=cm)
                torch.autograd.grad(new_res.sum() + normed.sum(), (res, delta, w))
                new_res2, normed2 = fused_residual_rms_norm_gemma(res, delta, w_bf, 1e-5, casting_mode=cm)
                torch.autograd.grad(new_res2.sum() + normed2.sum(), (res, delta, w_bf))

        for r_dtype in dict.fromkeys(router_dtypes):
            if r_dtype not in _SUPPORTED_DTYPES:
                continue
            logits = torch.zeros((4, num_experts), device=device, dtype=r_dtype, requires_grad=True)
            scores, _ = fused_topk_softmax(logits, top_k)
            torch.autograd.grad(scores.sum(), (logits,))
            aux = fused_load_balancing_loss((logits,), num_experts, top_k, None)
            torch.autograd.grad(aux, (logits,))
            mask = torch.ones((1, 4), device=device, dtype=torch.int64)
            aux_m = fused_load_balancing_loss((logits,), num_experts, top_k, mask)
            torch.autograd.grad(aux_m, (logits,))
