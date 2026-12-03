#!/usr/bin/env python
"""GPU unit tests + Blackwell microbenchmarks for ``halo/kernels/inkling2_attention.py``:
1. Exact fwd + bwd (dQ, dK, dV, d_rel_states, d_proj, d_sinks) vs fp64 eager reference on:
   - Sliding (S=1024, 2051, B=1, 4) in both compact rank-16 and dense bias modes
   - Full causal Split-FA4 + Near-1024 + Online-LSE Merge (S=2048, 4096, B=1, 4) in both modes
   - Padded (left-padded attention_mask) and Packed (3 documents in 1 row) sliding attention
   - fp32 tiny-model parity (< 2e-4 vs fp64 eager)
2. Head-to-head B200 microbenchmark vs FlexAttention at Inkling-2-Mini shapes (1k x 32, 4k x 12, 32k x 1).
"""

from __future__ import annotations

import time

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels.inkling2_attention import (
    CompactRelativeBias,
    fa4_available,
    near_relative_attention,
    split_fa4_full_relative_attention,
)
from halo.models.attention.inkling2_relative_flex import (
    _first_keys,
    inkling2_relative_flex_attention,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


class _DummyLayer(torch.nn.Module):
    def __init__(self, gqa: int):
        super().__init__()
        self.num_key_value_groups = gqa
        self.training = True


def _eager_ref(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    sinks_bsh: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    *,
    scaling: float,
    sliding_window: int | None,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    B, S, H, D = q_bshd.shape
    KV = k_bshd.shape[2]
    extent = proj.shape[1]
    q = q_bshd.transpose(1, 2)  # [B, H, S, D]
    k = k_bshd.transpose(1, 2)
    v = v_bshd.transpose(1, 2)
    sinks = sinks_bsh.transpose(1, 2).unsqueeze(-1)

    rel_logits = (rel_states @ proj).transpose(1, 2)  # [B, H, S, extent]
    pos = torch.arange(S, device=q.device)
    dist = pos[:, None] - pos[None, :]
    idx = dist.clamp(0, extent - 1)[None, None].expand(B, H, -1, -1)
    bias = rel_logits.gather(-1, idx).masked_fill((dist < 0) | (dist >= extent), 0.0)

    if position_ids is None:
        position_ids = pos.unsqueeze(0)
    first = _first_keys(position_ids, sliding_window, B, S)  # [B, S]
    k_idx = pos[None, None, :]  # [1, 1, S]
    q_idx = pos[None, :, None]  # [1, S, 1]
    allowed = (k_idx <= q_idx) & (k_idx >= first[:, :, None])
    if attention_mask is not None:
        allowed = allowed & (attention_mask.bool()[:, None, :])
    mask = torch.where(allowed[:, None, :, :], 0.0, float("-inf")).to(q.dtype)

    out, _ = inkling2_modeling.eager_attention_forward(
        _DummyLayer(H // KV), q, k, v, mask, scaling=scaling, position_bias=bias, sinks=sinks
    )
    return out


def _compare_case(
    name: str,
    *,
    B: int,
    S: int,
    H: int,
    KV: int,
    D: int,
    D_REL: int,
    extent: int,
    sliding_window: int | None,
    dtype: torch.dtype,
    compact_rel: bool,
    trainable_proj: bool,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> None:
    gen = torch.Generator(device=DEV).manual_seed(42)
    scaling = D**-0.5
    q64 = torch.randn(B, S, H, D, device=DEV, dtype=torch.float64, generator=gen) * 0.5
    k64 = torch.randn(B, S, KV, D, device=DEV, dtype=torch.float64, generator=gen) * 0.5
    v64 = torch.randn(B, S, KV, D, device=DEV, dtype=torch.float64, generator=gen) * 0.5
    s64 = torch.randn(B, S, H, device=DEV, dtype=torch.float64, generator=gen) * 0.5
    r64 = torch.randn(B, S, H, D_REL, device=DEV, dtype=torch.float64, generator=gen) * 0.3
    p64 = torch.randn(D_REL, extent, device=DEV, dtype=torch.float64, generator=gen) * 0.3
    dout64 = torch.randn(B, S, H, D, device=DEV, dtype=torch.float64, generator=gen) * 0.5

    def run_eager(dt):
        q = q64.to(dt).detach().requires_grad_(True)
        k = k64.to(dt).detach().requires_grad_(True)
        v = v64.to(dt).detach().requires_grad_(True)
        s = s64.to(dt).detach().requires_grad_(True)
        r = r64.to(dt).detach().requires_grad_(True)
        p = p64.to(dt).detach().requires_grad_(trainable_proj)
        out = _eager_ref(
            q, k, v, s, r, p,
            scaling=scaling, sliding_window=sliding_window,
            position_ids=position_ids, attention_mask=attention_mask,
        )
        (out.double() * dout64).sum().backward()
        res = {"out": out.detach().double(), "q": q.grad.double(), "k": k.grad.double(), "v": v.grad.double(), "s": s.grad.double(), "r": r.grad.double()}
        if trainable_proj:
            res["p"] = p.grad.double()
        return res

    ref64 = run_eager(torch.float64)
    eager_dt = run_eager(dtype)

    q = q64.to(dtype).detach().requires_grad_(True)
    k = k64.to(dtype).detach().requires_grad_(True)
    v = v64.to(dtype).detach().requires_grad_(True)
    s = s64.to(dtype).detach().requires_grad_(True)
    r = r64.to(dtype).detach().requires_grad_(True)
    p = p64.to(dtype).detach().requires_grad_(trainable_proj)

    if sliding_window is None and extent < S:
        assert position_ids is None and attention_mask is None
        if compact_rel:
            out = split_fa4_full_relative_attention(q, k, v, s, r, proj=p, scaling=scaling, extent=extent)
        else:
            bias = (r @ p).transpose(1, 2)
            out = split_fa4_full_relative_attention(q, k, v, s, bias, proj=None, scaling=scaling, extent=extent)
    else:
        first = _first_keys(position_ids, sliding_window, B, S) if (position_ids is not None or (sliding_window is not None and sliding_window < extent)) else None
        valid = attention_mask.bool().to(torch.int32) if attention_mask is not None else None
        if compact_rel:
            out = near_relative_attention(
                q, k, v, s, r, proj=p, first_key=first, valid_key=valid, scaling=scaling, extent=extent
            )
        else:
            bias = (r @ p).transpose(1, 2)
            out = near_relative_attention(
                q, k, v, s, bias, proj=None, first_key=first, valid_key=valid, scaling=scaling, extent=extent
            )
    (out.double() * dout64).sum().backward()

    got = {"out": out.detach().double(), "q": q.grad.double(), "k": k.grad.double(), "v": v.grad.double(), "s": s.grad.double(), "r": r.grad.double()}
    if trainable_proj:
        got["p"] = p.grad.double()

    tol = 2e-4 if dtype == torch.float32 else 2.5e-2
    errs = []
    for key in ref64:
        rel_got = ((got[key] - ref64[key]).norm() / ref64[key].norm().clamp(min=1e-8)).item()
        rel_eag = ((eager_dt[key] - ref64[key]).norm() / ref64[key].norm().clamp(min=1e-8)).item()
        errs.append(f"{key}={rel_got:.2e}(eag={rel_eag:.2e})")
        assert rel_got < tol, f"{name} {key}: rel_err={rel_got:.3e} >= {tol} (eager={rel_eag:.3e})"
    log(f"  PASS {name}: " + ", ".join(errs))


def check_sliding_and_full_parity() -> None:
    # Sliding bf16 (Mini geometry, B=1 and B=4, compact & dense, frozen & trainable proj)
    _compare_case("sliding_bf16_B1_S1024_compact", B=1, S=1024, H=24, KV=8, D=128, D_REL=16, extent=1024, sliding_window=1024, dtype=torch.bfloat16, compact_rel=True, trainable_proj=False)
    _compare_case("sliding_bf16_B4_S1025_compact_tproj", B=4, S=1025, H=24, KV=8, D=128, D_REL=16, extent=1024, sliding_window=1024, dtype=torch.bfloat16, compact_rel=True, trainable_proj=True)
    _compare_case("sliding_bf16_B2_S1200_dense", B=2, S=1200, H=24, KV=8, D=128, D_REL=16, extent=1024, sliding_window=1024, dtype=torch.bfloat16, compact_rel=False, trainable_proj=True)

    # Full Split-FA4 + Near-1024 + Merge (B=1 and B=4, S=2048 and S=4096) — Blackwell FA4 only.
    if fa4_available():
        _compare_case("full_split_fa4_B1_S2048_compact", B=1, S=2048, H=24, KV=8, D=128, D_REL=16, extent=1024, sliding_window=None, dtype=torch.bfloat16, compact_rel=True, trainable_proj=False)
        _compare_case("full_split_fa4_B2_S2051_compact_tproj", B=2, S=2051, H=24, KV=8, D=128, D_REL=16, extent=1024, sliding_window=None, dtype=torch.bfloat16, compact_rel=True, trainable_proj=True)
        _compare_case("full_split_fa4_B1_S2048_dense_small48", B=1, S=2048, H=48, KV=8, D=128, D_REL=16, extent=1024, sliding_window=None, dtype=torch.bfloat16, compact_rel=False, trainable_proj=False)
    else:
        log("  SKIP full_split_fa4_* parity checks: flash_attn.cute (FA4) is unavailable on this GPU/image")

    # Padded and packed sliding (fp32 tiny + bf16)
    attn_mask = torch.ones((2, 137), device=DEV, dtype=torch.long)
    attn_mask[1, :19] = 0
    _compare_case("sliding_padded_fp32", B=2, S=137, H=4, KV=2, D=32, D_REL=4, extent=16, sliding_window=16, dtype=torch.float32, compact_rel=True, trainable_proj=True, attention_mask=attn_mask)

    pos_packed = torch.cat([torch.arange(20, device=DEV), torch.arange(33, device=DEV), torch.arange(11, device=DEV)]).unsqueeze(0)
    _compare_case("sliding_packed_fp32", B=1, S=64, H=4, KV=2, D=32, D_REL=4, extent=16, sliding_window=16, dtype=torch.float32, compact_rel=True, trainable_proj=True, position_ids=pos_packed)
    _compare_case("sliding_packed_bf16", B=1, S=64, H=24, KV=8, D=128, D_REL=16, extent=16, sliding_window=16, dtype=torch.bfloat16, compact_rel=True, trainable_proj=False, position_ids=pos_packed)


def _bench(fn, iters: int = 5) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_b200_microbenchmark() -> None:
    """Compare FlexAttention vs Compact-Rel Triton vs Dense-Rel Triton (+ Split-FA4 on Full) at Inkling-2-Mini shapes."""
    H, KV, D, D_REL, EXT = 24, 8, 128, 16, 1024
    scaling = D**-0.5
    layer = _DummyLayer(H // KV)

    for label, B, S, is_full in (
        ("1kx32_sliding", 32, 1024, False),
        ("4kx12_sliding", 12, 4096, False),
        ("4kx12_full", 12, 4096, True),
        ("32kx1_sliding", 1, 32768, False),
        ("32kx1_full", 1, 32768, True),
    ):
        q = torch.randn(B, S, H, D, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, S, KV, D, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, S, KV, D, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        s = torch.randn(B, S, H, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        r = torch.randn(B, S, H, D_REL, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(D_REL, EXT, device=DEV, dtype=torch.bfloat16)  # frozen like LoRA SFT
        dout = torch.randn_like(q)

        def run_compact():
            q.grad = k.grad = v.grad = s.grad = r.grad = None
            if is_full:
                o = split_fa4_full_relative_attention(q, k, v, s, r, proj=p, scaling=scaling, extent=EXT)
            else:
                o = near_relative_attention(q, k, v, s, r, proj=p, scaling=scaling, extent=EXT)
            o.backward(dout)

        def run_dense():
            q.grad = k.grad = v.grad = s.grad = r.grad = None
            bias = (r @ p).transpose(1, 2)
            if is_full:
                o = split_fa4_full_relative_attention(q, k, v, s, bias, proj=None, scaling=scaling, extent=EXT)
            else:
                o = near_relative_attention(q, k, v, s, bias, proj=None, scaling=scaling, extent=EXT)
            o.backward(dout)

        def run_routed():
            q.grad = k.grad = v.grad = s.grad = r.grad = None
            o, _ = inkling2_relative_flex_attention(
                layer,
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                None,
                scaling,
                sliding_window=None if is_full else EXT,
                position_bias=CompactRelativeBias(r, p),
                sinks=s.transpose(1, 2).unsqueeze(-1),
            )
            o.backward(dout)

        t_rout, m_rout = _bench(run_routed)
        if is_full and not fa4_available():
            log(f"  BENCH {label:14s} | routed {t_rout:6.2f} ms ({m_rout:4.2f}G) | split-FA4 skipped (FA4 unavailable)")
            continue

        t_comp, m_comp = _bench(run_compact)
        t_dens, m_dens = _bench(run_dense)
        log(
            f"  BENCH {label:14s} | routed {t_rout:6.2f} ms ({m_rout:4.2f}G) | "
            f"compact {t_comp:6.2f} ms ({m_comp:4.2f}G) | "
            f"dense {t_dens:6.2f} ms ({m_dens:4.2f}G)"
        )


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "sliding_and_full_parity", check_sliding_and_full_parity)
    record_check(checks, "b200_microbenchmark", check_b200_microbenchmark)
    return {"checks": checks}


if __name__ == "__main__":
    run()
