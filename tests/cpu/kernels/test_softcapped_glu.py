#!/usr/bin/env python
"""Softcapped SwiGLU (Inkling 2): analytical backward, Inkling2/Inkling2Loop EP wiring, fail-loud guards,
CudaLike dispatch and Triton compilation across sm_90/100/103. GPU execution lives in
``tests/gpu/kernels/test_fused_glu.py``."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import (
    GluCombine,
    resolve_softcapped_glu_mul,
    softcapped_silu_mul_eager,
)
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config

_CAP_PAIRS = [
    pytest.param(4.0, 25.0, id="inkling2-defaults"),
    pytest.param(0.5, 0.3, id="tight-caps"),
    pytest.param(4.0, None, id="gate-cap-only"),
    pytest.param(None, 25.0, id="up-cap-only"),
    pytest.param(None, None, id="uncapped"),
]
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def _grid() -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.tensor(
        [-64.0, -25.0, -8.0, -4.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 4.0, 8.0, 25.0, 64.0],
        dtype=torch.float64,
    )
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _kernel_math(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float | None,
    up_softcap: float | None,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical forward and backward mirroring ``_glu_fwd_kernel`` / ``_glu_bwd_kernel`` for ``_SOFTCAPPED_SILU``."""
    gate, up, dout = gate.double(), up.double(), dout.double()
    s = torch.sigmoid(gate)
    if gate_softcap is not None:
        tanh_gate = torch.tanh(gate / gate_softcap)
        gate_g = tanh_gate * gate_softcap
        dgate_cap = 1.0 - tanh_gate * tanh_gate
    else:
        gate_g = gate
        dgate_cap = torch.ones_like(gate)
    if up_softcap is not None:
        tanh_up = torch.tanh(up / up_softcap)
        up_g = tanh_up * up_softcap
        dup_cap = 1.0 - tanh_up * tanh_up
    else:
        up_g = up
        dup_cap = torch.ones_like(up)
    activated = gate_g * s
    out = activated * up_g
    dgate = dout * up_g * (s * (dgate_cap + gate_g * (1.0 - s)))
    dup = dout * activated * dup_cap
    return out, dgate, dup


@pytest.mark.parametrize(("gate_cap", "up_cap"), _CAP_PAIRS)
def test_analytical_forward_and_backward_match_autograd(gate_cap, up_cap):
    gate, up = _grid()
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, gate_cap, up_cap, dout)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    eager_out = softcapped_silu_mul_eager(eager_gate, eager_up, gate_cap, up_cap)
    (eager_out * dout).sum().backward()
    torch.testing.assert_close(out, eager_out.detach(), rtol=0, atol=1e-13)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=0, atol=1e-13)
    torch.testing.assert_close(dup, eager_up.grad, rtol=0, atol=1e-13)


@pytest.mark.parametrize(("gate_cap", "up_cap"), [(4.0, 25.0), (0.5, None), (None, 0.3)])
def test_eager_reference_passes_gradcheck(gate_cap, up_cap):
    generator = torch.Generator().manual_seed(0)
    gate = (torch.randn(5, 7, generator=generator, dtype=torch.float64) * 3.0).requires_grad_(True)
    up = (torch.randn(5, 7, generator=generator, dtype=torch.float64) * 3.0).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda g, u: softcapped_silu_mul_eager(g, u, gate_cap, up_cap), (gate, up))


def test_sigmoid_sees_raw_gate_not_softcapped_gate():
    """Inkling 2 caps only the linear gate factor; passing the capped gate into sigmoid produces a different output."""
    gate, up = _grid()
    gate_cap, up_cap = 4.0, 25.0
    got = softcapped_silu_mul_eager(gate, up, gate_cap, up_cap)
    capped_gate = torch.tanh(gate / gate_cap) * gate_cap
    capped_up = torch.tanh(up / up_cap) * up_cap
    wrong = torch.nn.functional.silu(capped_gate) * capped_up
    assert (got - wrong).abs().max() > 0.5


@pytest.mark.parametrize(
    ("config_cls", "act_cls"),
    [(Inkling2TextConfig, Inkling2SoftcappedSwiGLU), (Inkling2LoopTextConfig, Inkling2LoopSoftcappedSwiGLU)],
    ids=["inkling2", "inkling2_loop"],
)
def test_eager_reference_matches_upstream_module_bit_for_bit(config_cls, act_cls):
    config = config_cls(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
    module = act_cls(config)
    gate, up = (t.float() for t in _grid())
    got = softcapped_silu_mul_eager(gate, up, 4.0, 25.0)
    want = module(gate, up)
    assert torch.equal(got, want)
    assert resolve_softcapped_glu_mul(module.forward, 4.0, 25.0) == GluCombine.softcapped_silu(4.0, 25.0)


@pytest.mark.parametrize(("gate_cap", "up_cap"), [(0.0, 25.0), (-1.0, 25.0), (4.0, 0.0), (4.0, -2.0)])
def test_non_positive_softcap_is_refused(gate_cap, up_cap):
    with pytest.raises(ValueError, match="must be positive or None"):
        GluCombine.softcapped_silu(gate_cap, up_cap)


class _RecordedKernel:
    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        self.calls.append(combine)
        return _kernel_math(
            gate.as_subclass(torch.Tensor),
            up.as_subclass(torch.Tensor),
            combine.gate_softcap,
            combine.up_softcap,
            torch.ones_like(gate.as_subclass(torch.Tensor)),
        )[0]


class _RecordedPackedKernel(_RecordedKernel):
    def apply(self, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        self.calls.append(combine)
        gate, up = gate_up.as_subclass(torch.Tensor).chunk(2, dim=-1)
        return _kernel_math(gate, up, combine.gate_softcap, combine.up_softcap, torch.ones_like(gate))[0]


@pytest.mark.parametrize(("gate_cap", "up_cap"), _CAP_PAIRS)
def test_cuda_dispatch_hands_both_forms_the_softcapped_combine(gate_cap, up_cap, monkeypatch):
    separate, packed = _RecordedKernel(), _RecordedPackedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    gate, up = _grid()
    combine = GluCombine.softcapped_silu(gate_cap, up_cap)
    assert combine.name == "softcapped_silu"
    got_sep = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    got_packed = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    assert separate.calls == [combine] and packed.calls == [combine]
    expected = softcapped_silu_mul_eager(gate, up, gate_cap, up_cap)
    torch.testing.assert_close(got_sep, expected, rtol=0, atol=1e-13)
    torch.testing.assert_close(got_packed, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("config_cls", "block_cls", "layer_cls"),
    [
        (Inkling2TextConfig, Inkling2SparseMoeBlock, EPInkling2MoELayer),
        (Inkling2LoopTextConfig, Inkling2LoopSparseMoeBlock, EPInkling2LoopMoELayer),
    ],
    ids=["inkling2", "inkling2_loop"],
)
def test_ep_layers_latch_fused_softcapped_combine(config_cls, block_cls, layer_cls):
    block = block_cls(
        config_cls(
            hidden_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    layer = layer_cls(block, single_process_ep_config(4)).cpu()
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(4.0, 25.0)
    assert layer._glu_combine_name() == "softcapped_silu"


def test_ep_layer_fails_loud_on_missing_softcap_attributes():
    block = Inkling2SparseMoeBlock(
        Inkling2TextConfig(
            hidden_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
    )
    block.experts.act_fn = nn.Identity()
    with pytest.raises(AttributeError, match="gate_softcap"):
        EPInkling2MoELayer(block, single_process_ep_config(4))


def test_divergent_softcapped_module_falls_back_to_eager_without_changing_math():
    class _CappedSigmoidSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = SimpleNamespace(softcap=4.0)
            self.up_softcap = SimpleNamespace(softcap=25.0)

        def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            g = torch.tanh(gate.float() / 4.0) * 4.0
            u = torch.tanh(up.float() / 25.0) * 25.0
            return (torch.nn.functional.silu(g) * u).to(gate.dtype)

    custom = _CappedSigmoidSwiGLU()
    resolved = resolve_softcapped_glu_mul(custom.forward, 4.0, 25.0)
    assert not isinstance(resolved, GluCombine)
    assert resolved == custom.forward


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize(("cap_gate", "cap_up"), [(True, True), (True, False), (False, True), (False, False)])
def test_softcapped_triton_kernels_compile_for_every_target(target, cap_gate, cap_up):
    constexprs = {
        "ACTIVATION": fused_glu._SOFTCAPPED_SILU,
        "CLAMP_ACTIVATED": False,
        "UP_PLUS_ONE": False,
        "CAP_GATE": cap_gate,
        "CAP_UP": cap_up,
        "BLOCK_M": 512,
        "ROWS": 8,
    }
    floats = {"alpha", "limit", "gate_softcap", "up_softcap"}
    for kernel in (fused_glu._glu_fwd_kernel, fused_glu._glu_bwd_kernel):
        signature = {
            name: "constexpr"
            if name in constexprs
            else "*bf16"
            if name.endswith("_ptr")
            else "fp32"
            if name in floats
            else "i32"
            for name in kernel.arg_names
        }
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} did not compile for sm_{target.arch}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
