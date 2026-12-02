#!/usr/bin/env python
"""Fused masked token-accuracy and online-softmax Shannon entropy kernel (``halo/kernels/token_metrics.py``):
parity against TRL's ``entropy_from_logits`` and ``torch.argmax`` across Inkling 2's unpadded vocab (200,058),
non-contiguous slices without copying, cross-tile tie-breaking, large (>2**31) batch strides, and single-compile
invariance after warm-up."""

from __future__ import annotations

import torch
from trl.trainer.utils import entropy_from_logits

from halo.kernels import token_metrics
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.token_metrics import masked_token_metrics, warm_token_metrics_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

INKLING2_VOCAB = 200_058
DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 1e-3), (torch.float16, 1e-3))
LARGE_STRIDE_MIN_GIB = 16


def _trl_reference(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = LABEL_IGNORE_INDEX):
    mask = labels != ignore_index
    tokens = mask.sum()
    correct = ((logits.argmax(dim=-1) == labels) & mask).sum()
    # Chunked fp32 reference on the same device.
    entropy = (entropy_from_logits(logits.float()) * mask).sum(dtype=torch.float64)
    return correct, entropy, tokens


def _assert_matches(logits: torch.Tensor, labels: torch.Tensor, tol: float, *, ignore_index: int = LABEL_IGNORE_INDEX):
    got = masked_token_metrics(logits, labels, ignore_index=ignore_index)
    want = _trl_reference(logits, labels, ignore_index=ignore_index)
    assert got[0].item() == want[0].item(), f"correct {got[0].item()} != {want[0].item()}"
    assert got[2].item() == want[2].item(), f"tokens {got[2].item()} != {want[2].item()}"
    torch.testing.assert_close(got[1], want[1], rtol=tol, atol=tol)


def test_parity_across_shapes_and_masks(dtype: torch.dtype, tol: float):
    generator = torch.Generator(device="cuda").manual_seed(0)
    for batch, seq, vocab in ((1, 32, 1), (2, 17, 4096), (3, 19, 4097), (2, 16, INKLING2_VOCAB)):
        logits = torch.randn(batch, seq, vocab, generator=generator, device="cuda", dtype=dtype)
        labels = torch.randint(0, vocab, (batch, seq), generator=generator, device="cuda")
        # Mixed 50% mask over non-contiguous [B, S-1, V] slice.
        mixed = labels.clone()
        mixed[:, ::2] = LABEL_IGNORE_INDEX
        _assert_matches(logits[:, :-1], mixed[:, 1:], tol)
        # Unaligned offset slice (prompt-learning shape).
        _assert_matches(logits[:, 2:-1], mixed[:, 3:], tol)
        # Unmasked and all-masked.
        _assert_matches(logits[:, :-1], labels[:, 1:], tol)
        all_masked = torch.full_like(labels[:, 1:], LABEL_IGNORE_INDEX)
        _assert_matches(logits[:, :-1], all_masked, tol)


def test_masked_rows_skip_logits_reads():
    """Placing NaN in ignored rows proves the kernel returns before reading their logits."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(2, 12, INKLING2_VOCAB, generator=generator, device="cuda", dtype=torch.float32)
    labels = torch.randint(0, INKLING2_VOCAB, (2, 12), generator=generator, device="cuda")
    labels[:, ::2] = LABEL_IGNORE_INDEX
    clean = logits.clone()
    logits[labels == LABEL_IGNORE_INDEX] = float("nan")
    got = masked_token_metrics(logits, labels)
    want = _trl_reference(clean, labels)
    assert got[0].item() == want[0].item() and got[2].item() == want[2].item()
    torch.testing.assert_close(got[1], want[1], rtol=1e-5, atol=1e-5)

    all_nan = torch.full((2, 8, INKLING2_VOCAB), float("nan"), device="cuda", dtype=torch.float32)
    all_masked = torch.full((2, 8), LABEL_IGNORE_INDEX, device="cuda", dtype=torch.long)
    got_all = masked_token_metrics(all_nan, all_masked)
    assert (got_all[0].item(), got_all[1].item(), got_all[2].item()) == (0, 0.0, 0)


def test_tie_breaking_across_tiles_matches_torch_argmax():
    logits = torch.full((2, 4, INKLING2_VOCAB), -5.0, device="cuda", dtype=torch.float32)
    for idx in (17, 4096, 8193, INKLING2_VOCAB - 1):
        logits[:, :, idx] = 3.0
    labels = torch.tensor(
        [[17, 4096, 8193, INKLING2_VOCAB - 1], [17, 17, LABEL_IGNORE_INDEX, 4096]],
        device="cuda",
        dtype=torch.long,
    )
    _assert_matches(logits, labels, 1e-5)


def test_large_shift_and_sharp_range_stability():
    generator = torch.Generator(device="cuda").manual_seed(11)
    base = torch.randn(2, 8, INKLING2_VOCAB, generator=generator, device="cuda", dtype=torch.float32)
    labels = torch.randint(0, INKLING2_VOCAB, (2, 8), generator=generator, device="cuda")
    labels[0, :3] = LABEL_IGNORE_INDEX
    _, base_entropy, _ = _trl_reference(base, labels)
    _, shifted_entropy, _ = masked_token_metrics(base + 1e4, labels)
    torch.testing.assert_close(shifted_entropy, base_entropy, rtol=1e-5, atol=1e-5)

    # Sharp peak + wide range: entropy collapses to 0 with no NaN or negative cancellation.
    sharp = torch.full((1, 4, INKLING2_VOCAB), -100.0, device="cuda", dtype=torch.float32)
    sharp[0, :, 12345] = 100.0
    sharp_labels = torch.full((1, 4), 12345, device="cuda", dtype=torch.long)
    correct, entropy, tokens = masked_token_metrics(sharp, sharp_labels)
    assert (correct.item(), tokens.item()) == (4, 4)
    assert abs(entropy.item()) < 1e-6


def test_non_contiguous_slice_does_not_copy_logits():
    """Slicing ``logits[:, :-1]`` on a multi-row batch must not materialize a contiguous copy."""
    logits = torch.randn(2, 512, INKLING2_VOCAB, device="cuda", dtype=torch.float32)
    labels = torch.randint(0, INKLING2_VOCAB, (2, 512), device="cuda")
    shift_logits, shift_labels = logits[:, :-1], labels[:, 1:]
    assert not shift_logits.is_contiguous()
    # Warm once before measuring allocation.
    masked_token_metrics(shift_logits, shift_labels)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    masked_token_metrics(shift_logits, shift_labels)
    peak_delta_mib = (torch.cuda.max_memory_allocated() - base_alloc) / 2**20
    assert peak_delta_mib < 16.0, f"expected zero-copy launch, allocated {peak_delta_mib:.1f} MiB"


def test_large_batch_stride_exceeding_int32():
    """Batch stride > 2**31 elements exercises the 30-bit hi/lo split without overflowing int32."""
    # 10750 * 200058 = 2,150,623,500 > 2**31 = 2,147,483,648 (~8.0 GiB in bf16).
    seq = 10_750
    backing = torch.zeros(2, seq, INKLING2_VOCAB, device="cuda", dtype=torch.bfloat16)
    assert backing.stride(0) > 2**31
    generator = torch.Generator(device="cuda").manual_seed(3)
    backing[:, :4, :] = torch.randn(2, 4, INKLING2_VOCAB, generator=generator, device="cuda", dtype=torch.bfloat16)
    view = backing[:, :4, :]
    labels = torch.randint(0, INKLING2_VOCAB, (2, 4), generator=generator, device="cuda")
    labels[1, 2] = LABEL_IGNORE_INDEX
    _assert_matches(view, labels, 1e-3)


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_one_compile_serves_every_shape_slice_and_stride():
    """Warm-up compiles one binary per dtype; varying B, S, V, slice offsets and large strides add none."""
    kernel = token_metrics._token_metrics_kernel
    kernel.device_caches.clear()
    device = torch.device("cuda")
    warm_token_metrics_kernels(device, (torch.float32, torch.bfloat16))
    warm = _compiled_binaries(kernel)
    assert warm == 2, f"expected 2 warmed binaries (fp32, bf16), got {warm}"

    for dtype in (torch.float32, torch.bfloat16):
        for batch, seq, vocab in ((1, 1, 1), (1, 17, 33), (2, 16, 4096), (3, 11, 4097), (2, 9, INKLING2_VOCAB)):
            logits = torch.zeros(batch, seq, vocab, device=device, dtype=dtype)
            labels = torch.zeros(batch, seq, device=device, dtype=torch.long)
            masked_token_metrics(logits, labels)
            if seq > 3:
                masked_token_metrics(logits[:, :-1], labels[:, 1:])
                masked_token_metrics(logits[:, 2:-1], labels[:, 3:], ignore_index=-1)
        masked_token_metrics(
            torch.zeros(7, 5000, device=device, dtype=dtype),
            torch.zeros(7, device=device, dtype=torch.long),
        )
    assert _compiled_binaries(kernel) == warm, f"new binaries compiled: {_compiled_binaries(kernel)} vs {warm}"


@gpu_test_main(exact_world_size=1, prefix="token_metrics", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        record_check(
            checks,
            f"parity_across_shapes_and_masks[{dtype}]",
            lambda dt=dtype, t=tol: test_parity_across_shapes_and_masks(dt, t),
        )
    record_check(checks, "masked_rows_skip_logits_reads", test_masked_rows_skip_logits_reads)
    record_check(
        checks, "tie_breaking_across_tiles_matches_torch_argmax", test_tie_breaking_across_tiles_matches_torch_argmax
    )
    record_check(checks, "large_shift_and_sharp_range_stability", test_large_shift_and_sharp_range_stability)
    record_check(checks, "non_contiguous_slice_does_not_copy_logits", test_non_contiguous_slice_does_not_copy_logits)
    record_check(
        checks, "one_compile_serves_every_shape_slice_and_stride", test_one_compile_serves_every_shape_slice_and_stride
    )
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    if free_gib >= LARGE_STRIDE_MIN_GIB:
        record_check(checks, "large_batch_stride_exceeding_int32", test_large_batch_stride_exceeding_int32)
    else:
        log(f"large_batch_stride_exceeding_int32 not run: needs ~{LARGE_STRIDE_MIN_GIB} GiB free, have {free_gib:.0f}")
    return {"checks": checks}


if __name__ == "__main__":
    run()
