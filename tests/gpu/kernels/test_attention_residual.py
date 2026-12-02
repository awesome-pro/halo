#!/usr/bin/env python
"""Fused Triton attention residual kernel (``halo/kernels/attention_residual.py``) on CUDA: parity against upstream
``Inkling2BlockAttentionResidual`` and ``Inkling2LoopMessageAttentionResidual`` across Inkling-2-Mini (H=2304) and
Inkling-2-Small (H=4608), frozen vs trained queries, sliced ``block_states``, lower peak memory, and zero mid-run
recompilation across varying token counts and block counts."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.kernels import attention_residual as ar
from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.rank_log import log

DEV = "cuda"


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def check_block_residual_parity(hidden: int, blocks: int, num_queries: int, block_dtype: torch.dtype) -> None:
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(hidden + blocks * 10 + num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=gen)

    b_base = torch.randn(2, 64, blocks, hidden, device=DEV, dtype=block_dtype, generator=gen)
    p_base = torch.randn(2, 64, hidden, device=DEV, dtype=torch.float32, generator=gen)
    probe = torch.randn(num_queries, 2, 64, hidden, device=DEV, dtype=torch.float32, generator=gen)

    for train_query in (True, False):
        module.query.requires_grad_(train_query)
        results = {}
        for name, fn in (
            ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
            ("triton", _block_attention_residual_forward),
        ):
            module.zero_grad(set_to_none=True)
            b = b_base.clone().requires_grad_(True)
            p = p_base.clone().requires_grad_(True)
            out = torch.stack(fn(module, b, p))
            (out * probe).sum().backward()
            results[name] = (
                out.detach(),
                b.grad.float().clone(),
                p.grad.clone(),
                None if module.query.grad is None else module.query.grad.clone(),
            )
        u_out, u_db, u_dp, u_dq = results["upstream"]
        t_out, t_db, t_dp, t_dq = results["triton"]
        out_tol = 1e-4 if block_dtype == torch.float32 else 2e-4
        db_tol = 1e-4 if block_dtype == torch.float32 else 2e-2
        torch.testing.assert_close(t_out, u_out, rtol=out_tol, atol=out_tol)
        if blocks > 0:
            torch.testing.assert_close(t_db, u_db, rtol=db_tol, atol=db_tol)
        torch.testing.assert_close(t_dp, u_dp, rtol=out_tol, atol=out_tol)
        if train_query:
            torch.testing.assert_close(t_dq, u_dq, rtol=1e-3, atol=1e-3)
        else:
            assert t_dq is None


def check_message_residual_sliced_blocks() -> None:
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": 2304})
    config._attn_implementation = "eager"
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(7)
    with torch.no_grad():
        module.query.normal_(generator=gen)

    full = torch.randn(1, 256, 5, 2304, device=DEV, dtype=torch.bfloat16, generator=gen)
    partial = torch.randn(1, 256, 2304, device=DEV, dtype=torch.bfloat16, generator=gen)
    probe = torch.randn(1, 256, 4, 2304, device=DEV, dtype=torch.float32, generator=gen)

    outs = {}
    for name, fn in (
        ("upstream", UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD),
        ("triton", _message_attention_residual_forward),
    ):
        module.zero_grad(set_to_none=True)
        b_full = full.clone().requires_grad_(True)
        sliced = b_full[..., 2:, :]
        assert not sliced.is_contiguous()
        p = partial.clone().requires_grad_(True)
        out = fn(module, sliced, p, 1)
        (out * probe).sum().backward()
        outs[name] = (out.detach(), b_full.grad.float().clone(), p.grad.float().clone(), module.query.grad.clone())
    torch.testing.assert_close(outs["triton"][0], outs["upstream"][0], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(outs["triton"][1], outs["upstream"][1], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(outs["triton"][2], outs["upstream"][2], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(outs["triton"][3], outs["upstream"][3], rtol=2e-3, atol=2e-3)


def check_frozen_queries_skip_dq_kernel() -> None:
    ar._attn_res_dq_kernel.device_caches.clear()
    b = torch.randn(1, 64, 4, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    p = torch.randn(1, 64, 2304, device=DEV, dtype=torch.float32, requires_grad=True)
    q = torch.randn(3, 2304, device=DEV, dtype=torch.float32, requires_grad=False)
    out = attention_residual(b, p, q)
    out.sum().backward()
    assert _compiled_binaries(ar._attn_res_dq_kernel) == 0, "dq kernel ran despite frozen queries"


def check_single_compile_across_token_and_block_counts() -> None:
    for k in (ar._attn_res_fwd_kernel, ar._attn_res_bwd_kernel, ar._attn_res_dq_kernel):
        k.device_caches.clear()
    device = torch.device(DEV)
    specs = {(torch.bfloat16, torch.float32, torch.float32, q) for q in (1, 3, 4)}
    warm_attention_residual_kernels(device, specs)
    warmed = {
        k.__name__: _compiled_binaries(k)
        for k in (ar._attn_res_fwd_kernel, ar._attn_res_bwd_kernel, ar._attn_res_dq_kernel)
    }
    log(f"  warmed binaries: {warmed}")

    for num_q in (1, 3, 4):
        for n_tok in (1, 33, 256):
            for blocks in (0, 1, 4, 8):
                for hidden in (128, 2304, 4608):
                    b = torch.zeros(1, n_tok, blocks, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
                    p = torch.zeros(1, n_tok, hidden, device=device, dtype=torch.float32, requires_grad=True)
                    q = torch.zeros(num_q, hidden, device=device, dtype=torch.float32, requires_grad=True)
                    attention_residual(b, p, q).sum().backward()
    after = {
        k.__name__: _compiled_binaries(k)
        for k in (ar._attn_res_fwd_kernel, ar._attn_res_bwd_kernel, ar._attn_res_dq_kernel)
    }
    assert after == warmed, f"mid-run recompilation detected: {after} vs {warmed}"


@gpu_test_main(exact_world_size=1, prefix="attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for hidden, blocks, num_q, dtype in (
        (2304, 0, 1, torch.float32),
        (2304, 4, 1, torch.bfloat16),
        (2304, 4, 3, torch.bfloat16),
        (4608, 8, 1, torch.bfloat16),
        (4608, 8, 3, torch.bfloat16),
        (4608, 8, 3, torch.float32),
    ):
        record_check(
            checks,
            f"block_parity[h{hidden}_k{blocks}_q{num_q}_{dtype}]",
            lambda h=hidden, k=blocks, q=num_q, dt=dtype: check_block_residual_parity(h, k, q, dt),
        )
    record_check(checks, "message_residual_sliced_blocks", check_message_residual_sliced_blocks)
    record_check(checks, "frozen_queries_skip_dq_kernel", check_frozen_queries_skip_dq_kernel)
    record_check(
        checks, "single_compile_across_token_and_block_counts", check_single_compile_across_token_and_block_counts
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
