#!/usr/bin/env python
"""Fused masked token-accuracy and online-softmax Shannon entropy (``halo/kernels/token_metrics.py``):
eager parity, Triton interpreter parity over multi-tile non-contiguous slices and ties, zero host syncs,
and Triton compilation across sm_90/100/103."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from trl.trainer.utils import entropy_from_logits

from halo.kernels import token_metrics
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.token_metrics import masked_token_metrics, masked_token_metrics_eager
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "TOKEN_METRICS_MISMATCHES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
_PTR_DTYPES = ("*fp32", "*bf16", "*fp16")

_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import token_metrics
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

token_metrics._BLOCK_V = 16
findings = []

def check(name, logits, labels, ignore_index=LABEL_IGNORE_INDEX, tol=1e-4):
    got = token_metrics._masked_token_metrics_triton(logits, labels, ignore_index=ignore_index)
    want = token_metrics.masked_token_metrics_eager(logits, labels, ignore_index=ignore_index)
    if got[0].item() != want[0].item():
        findings.append(f"{{name}}: correct {{got[0].item()}} != {{want[0].item()}}")
    if got[2].item() != want[2].item():
        findings.append(f"{{name}}: tokens {{got[2].item()}} != {{want[2].item()}}")
    if not torch.allclose(got[1], want[1], rtol=tol, atol=tol):
        findings.append(f"{{name}}: entropy {{got[1].item()}} != {{want[1].item()}}")

gen = torch.Generator().manual_seed(0)
# Non-contiguous [B, S-1, V] spanning 4 tiles (V=53, BLOCK_V=16) with mixed -100 masks.
full_logits = torch.randn(3, 8, 53, generator=gen)
full_labels = torch.randint(0, 53, (3, 8), generator=gen)
full_labels[:, ::2] = LABEL_IGNORE_INDEX
check("slice_fp32", full_logits[:, :-1], full_labels[:, 1:])
check("slice_bf16", full_logits[:, :-1].bfloat16(), full_labels[:, 1:], tol=1e-3)
check("offset_slice", full_logits[:, 2:-1], full_labels[:, 3:])

# Cross-tile ties: identical max at index 3 (tile 0) and index 35 (tile 2) -> index 3 must win.
tie_logits = torch.full((2, 3, 53), -5.0)
tie_logits[:, :, 3] = 2.0
tie_logits[:, :, 35] = 2.0
tie_labels = torch.tensor([[3, 35, 3], [35, 3, LABEL_IGNORE_INDEX]])
check("cross_tile_ties", tie_logits, tie_labels)

# All-masked rows containing NaN logits must be skipped without reading logits.
nan_logits = torch.full((2, 4, 53), float("nan"))
all_masked = torch.full((2, 4), LABEL_IGNORE_INDEX, dtype=torch.long)
got_nan = token_metrics._masked_token_metrics_triton(nan_logits, all_masked)
if (got_nan[0].item(), got_nan[1].item(), got_nan[2].item()) != (0, 0.0, 0):
    findings.append(f"all_masked_nan: got {{tuple(x.item() for x in got_nan)}}")

# Large constant logit shift (+1e4) verifies shift-invariant entropy accumulation.
shifted = full_logits[:, :-1] + 1e4
check("shifted_1e4", shifted, full_labels[:, 1:])

# Custom ignore_index and 2D input.
check("2d_custom_ignore", full_logits[0], torch.where(full_labels[0] == LABEL_IGNORE_INDEX, -1, full_labels[0]), -1)

# Single-class vocab (entropy == 0).
check("vocab_1", torch.randn(2, 3, 1, generator=gen), torch.zeros(2, 3, dtype=torch.long))

print({_MARKER!r} + "|".join(findings))
"""


def _trl_reference(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX):
    mask = labels != ignore_index
    tokens = mask.sum()
    correct = ((logits.argmax(dim=-1) == labels) & mask).sum()
    entropy = (entropy_from_logits(logits.float()) * mask).sum()
    return correct, entropy, tokens


@pytest.mark.parametrize("shape", [(1, 8, 32), (3, 11, 67), (7, 40)], ids=["b1", "b3-3d", "2d"])
@pytest.mark.parametrize("mask_mode", ["none", "mixed", "all"])
def test_eager_matches_trl_reference(shape, mask_mode):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(shape, generator=generator)
    labels = torch.randint(0, shape[-1], shape[:-1], generator=generator)
    if mask_mode == "all":
        labels.fill_(LABEL_IGNORE_INDEX)
    elif mask_mode == "mixed":
        labels[..., ::2] = LABEL_IGNORE_INDEX

    if len(shape) == 3:
        logits, labels = logits[:, :-1], labels[:, 1:]

    got = masked_token_metrics_eager(logits, labels)
    want = _trl_reference(logits, labels)
    assert got[0].item() == want[0].item()
    assert got[2].item() == want[2].item()
    torch.testing.assert_close(got[1].float(), want[1].float(), rtol=1e-5, atol=1e-5)


def test_empty_and_single_class_inputs():
    empty_logits = torch.empty((2, 0, 16))
    empty_labels = torch.empty((2, 0), dtype=torch.long)
    correct, entropy, tokens = masked_token_metrics(empty_logits, empty_labels)
    assert (correct.item(), entropy.item(), tokens.item()) == (0, 0.0, 0)

    one_logits = torch.randn(2, 4, 1)
    one_labels = torch.zeros(2, 4, dtype=torch.long)
    correct, entropy, tokens = masked_token_metrics(one_logits, one_labels)
    assert (correct.item(), tokens.item()) == (8, 8)
    assert entropy.item() == pytest.approx(0.0, abs=1e-7)


def test_invalid_shapes_fail_loud():
    with pytest.raises(ValueError, match="2D or 3D"):
        masked_token_metrics(torch.randn(1, 2, 3, 4), torch.zeros(1, 2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="leading dims"):
        masked_token_metrics(torch.randn(2, 5, 8), torch.zeros(2, 4, dtype=torch.long))


def test_eager_path_issues_no_host_sync(monkeypatch):
    def forbid(self):
        raise AssertionError("host sync inside masked_token_metrics")

    logits = torch.randn(2, 6, 32)[:, :-1]
    labels = torch.randint(0, 32, (2, 6))[:, 1:]
    labels[0, :2] = LABEL_IGNORE_INDEX
    monkeypatch.setattr(torch.Tensor, "item", forbid)
    monkeypatch.setattr(torch.Tensor, "tolist", forbid)
    out = masked_token_metrics(logits, labels)
    assert len(out) == 3 and all(isinstance(t, torch.Tensor) and t.ndim == 0 for t in out)


def test_cuda_inputs_dispatch_to_triton_kernel(monkeypatch):
    calls = []
    monkeypatch.setattr(
        token_metrics,
        "_masked_token_metrics_triton",
        lambda logits, labels, *, ignore_index=LABEL_IGNORE_INDEX: (
            calls.append((logits.shape, ignore_index)) or (torch.tensor(0), torch.tensor(0.0), torch.tensor(0))
        ),
    )
    logits = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    labels = torch.zeros(2, 4, dtype=torch.long)
    masked_token_metrics(logits.as_subclass(CudaLike), labels.as_subclass(CudaLike))
    assert calls == [((2, 4, 16), LABEL_IGNORE_INDEX)]

    # float64 stays on the eager reference.
    masked_token_metrics(logits.double().as_subclass(CudaLike), labels.as_subclass(CudaLike))
    assert len(calls) == 1


def test_triton_kernel_matches_reference_under_interpreter():
    assert probe_findings(_INTERPRET_PROBE, _MARKER) == []


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("logits_ptr_type", _PTR_DTYPES)
def test_token_metrics_kernel_compiles_for_every_target(target, logits_ptr_type):
    kernel = token_metrics._token_metrics_kernel
    constexprs = {"BLOCK_V": token_metrics._BLOCK_V}
    pointer_types = {
        "logits_ptr": logits_ptr_type,
        "labels_ptr": "*i64",
        "correct_ptr": "*i32",
        "entropy_ptr": "*fp32",
        "active_ptr": "*i32",
    }
    signature = {
        name: "constexpr" if name in constexprs else pointer_types.get(name, "i32") for name in kernel.arg_names
    }
    asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
        f"{kernel.__name__} did not compile for sm_{target.arch} ({logits_ptr_type})"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
