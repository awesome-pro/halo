#!/usr/bin/env python
"""Fused Triton attention residual (``halo/kernels/attention_residual.py``): eager parity against upstream block and
message residuals across ``K_b`` and ``Q``, ``TRITON_INTERPRET=1`` forward/backward parity with frozen and trained
queries and sliced ``block_states``, and Triton compilation across sm_90/100/103."""

from types import SimpleNamespace

import pytest
import torch
import triton
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import attention_residual as ar
from halo.kernels.attention_residual import attention_residual
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.repo import probe_findings

_MARKER = "ATTN_RES_MISMATCHES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))

_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import attention_residual as ar

ar._SINGLE_QUERY_BLOCK_H = 16
ar._MULTI_QUERY_BUDGET = 64
ar._DQ_BLOCK_H = 16
ar._DQ_MAX_SPLITS = 2
findings = []

def check_case(name, blocks, partial, queries, *, q_grad=True, b_grad=True, p_grad=True, tol=1e-4):
    b_t = blocks.detach().clone().requires_grad_(b_grad)
    p_t = partial.detach().clone().requires_grad_(p_grad)
    q_t = queries.detach().clone().requires_grad_(q_grad)
    out_t = ar._AttentionResidual.apply(b_t, p_t, q_t, 1e-6)

    b_e = blocks.detach().clone().requires_grad_(b_grad)
    p_e = partial.detach().clone().requires_grad_(p_grad)
    q_e = queries.detach().clone().requires_grad_(q_grad)
    out_e = ar.attention_residual_eager(b_e, p_e, q_e, 1e-6)

    if not torch.allclose(out_t, out_e, rtol=tol, atol=tol):
        findings.append(f"{{name}}: fwd max diff {{(out_t - out_e).abs().max().item():.2e}}")
        return
    dy = torch.randn(out_e.shape, generator=torch.Generator().manual_seed(99))
    out_t.backward(dy)
    out_e.backward(dy)
    for label, gt, ge, req in (("db", b_t.grad, b_e.grad, b_grad), ("dp", p_t.grad, p_e.grad, p_grad), ("dq", q_t.grad, q_e.grad, q_grad)):
        if not req:
            if gt is not None:
                findings.append(f"{{name}}: unexpected {{label}} when requires_grad=False")
            continue
        if gt is None or not torch.allclose(gt.float(), ge.float(), rtol=tol, atol=tol):
            diff = float("nan") if gt is None else (gt.float() - ge.float()).abs().max().item()
            findings.append(f"{{name}}: {{label}} max diff {{diff:.2e}}")

gen = torch.Generator().manual_seed(0)
# K_b=0 (first block), Q=1 and Q=3.
check_case("k0_q1", torch.empty(2, 3, 0, 23), torch.randn(2, 3, 23, generator=gen), torch.randn(23, generator=gen))
check_case("k0_q3", torch.empty(2, 3, 0, 23), torch.randn(2, 3, 23, generator=gen), torch.randn(3, 23, generator=gen))
# K_b=3, Q=1/3/4, trained vs frozen queries, zero queries, and mixed bf16/fp32 dtypes.
b_full = torch.randn(2, 3, 5, 23, generator=gen)
p_fp32 = torch.randn(2, 3, 23, generator=gen)
for q_cnt in (1, 3, 4):
    q = torch.randn(q_cnt, 23, generator=gen)
    check_case(f"k5_q{{q_cnt}}_train", b_full, p_fp32, q, q_grad=True)
    check_case(f"k5_q{{q_cnt}}_frozen_q", b_full, p_fp32, q, q_grad=False)
    check_case(f"k5_q{{q_cnt}}_zero_q", b_full, p_fp32, torch.zeros_like(q), q_grad=True)
# Sliced block_states (non-contiguous along token axis, as in Inkling2LoopTextModel.forward).
b_slice = b_full[..., 2:, :]
assert not b_slice.is_contiguous()
check_case("sliced_q4", b_slice, p_fp32, torch.randn(4, 23, generator=gen), q_grad=True)
check_case("sliced_q4_frozen", b_slice, p_fp32, torch.randn(4, 23, generator=gen), q_grad=False)
# Mixed bf16 block_states + fp32 partial + fp32 queries (mlp_input layout).
check_case("mixed_bf16_fp32", b_full.bfloat16(), p_fp32, torch.randn(3, 23, generator=gen), tol=2e-2)

print({_MARKER!r} + "|".join(findings))
"""


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", [0, 1, 4, 8])
def test_eager_matches_upstream_block_residual(num_queries, blocks):
    torch.manual_seed(0)
    hidden = 48
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    b = torch.randn(2, 5, blocks, hidden, requires_grad=True)
    p = torch.randn(2, 5, hidden, requires_grad=True)

    want = torch.stack(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(module, b, p))
    got = torch.stack(attention_residual(b, p, module.query, eps=module.norm.eps).unbind(-2))
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_eager_matches_upstream_message_residual_on_sliced_blocks():
    config = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = Inkling2LoopMessageAttentionResidual(config)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=gen))
    full_blocks = torch.randn(2, 6, 4, config.hidden_size, generator=gen)
    sliced = full_blocks[..., 1:, :]
    partial = torch.randn(2, 6, config.hidden_size, generator=gen)
    want = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, sliced, partial, 1)
    got = attention_residual(sliced, partial, module.query[1], eps=module.norm.eps)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_invalid_shapes_fail_loud():
    with pytest.raises(ValueError, match="block_states"):
        attention_residual(torch.randn(2, 4, 2, 16), torch.randn(2, 5, 16), torch.randn(16))
    with pytest.raises(ValueError, match="queries"):
        attention_residual(torch.randn(2, 4, 2, 16), torch.randn(2, 4, 16), torch.randn(15))


def test_triton_kernels_match_eager_under_interpreter():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


def _compile_signature(kernel, ptr_types: dict[str, str], float_args: set[str], constexprs: dict[str, int]):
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
@pytest.mark.parametrize("num_queries", [1, 3, 4], ids=lambda q: f"q{q}")
@pytest.mark.parametrize("block_ptr_ty", ["*bf16", "*fp32"], ids=lambda d: d.lstrip("*"))
def test_attention_residual_kernels_compile_for_every_target(target, num_queries, block_ptr_ty):
    q_pad = triton.next_power_of_2(num_queries)
    block_h = ar._block_h_for_queries(num_queries)
    constexprs = {"Q": num_queries, "Q_PAD": q_pad, "BLOCK_H": block_h}
    fwd_ptrs = {
        "block_ptr": block_ptr_ty,
        "partial_ptr": "*fp32",
        "query_ptr": "*fp32",
        "out_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "scores_ptr": "*fp32",
        "weights_ptr": "*fp32",
    }
    bwd_ptrs = {
        **fwd_ptrs,
        "dout_ptr": "*fp32",
        "ds_ptr": "*fp32",
        "dot_u_ptr": "*fp32",
        "dblock_ptr": block_ptr_ty,
        "dpartial_ptr": "*fp32",
    }
    dq_ptrs = {
        "block_ptr": block_ptr_ty,
        "partial_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "ds_ptr": "*fp32",
        "partial_dq_ptr": "*fp32",
    }
    for kernel, ptrs, floats, cxs in (
        (ar._attn_res_fwd_kernel, fwd_ptrs, {"eps", "inv_sqrt_h"}, constexprs),
        (ar._attn_res_bwd_kernel, bwd_ptrs, {"inv_sqrt_h"}, constexprs),
        (
            ar._attn_res_dq_kernel,
            dq_ptrs,
            {"inv_sqrt_h"},
            {"Q": num_queries, "Q_PAD": q_pad, "BLOCK_H": min(ar._DQ_BLOCK_H, block_h)},
        ),
    ):
        sig = _compile_signature(kernel, ptrs, floats, cxs)
        asm = triton.compile(ASTSource(fn=kernel, signature=sig, constexprs=cxs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"{kernel.__name__} failed for sm_{target.arch}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
