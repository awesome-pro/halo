#!/usr/bin/env python
"""GPU verification for ``halo/kernels/softcap_linear_ce.py`` and checkpointed ``message_input`` on Inkling-2-Mini."""

from __future__ import annotations

import copy
import time

import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, fused_softcap_linear_ce_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def check_bf16_and_fp32_parity() -> None:
    for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 2e-2)):
        for trainable_w in (False, True):
            for num_items in (None, torch.tensor(17, device=DEV)):
                gen = torch.Generator(device=DEV).manual_seed(11)
                B, S, H, V = 2, 130, 256, 8201
                h0 = torch.randn(B, S, H, device=DEV, dtype=dtype, generator=gen)
                w0 = torch.randn(V, H, device=DEV, dtype=dtype, generator=gen) * 0.05
                labels = torch.randint(0, V, (B, S), device=DEV, generator=gen)
                labels[:, :40] = LABEL_IGNORE_INDEX

                h_ref = h0.clone().detach().requires_grad_(True)
                w_ref = w0.clone().detach().requires_grad_(trainable_w)
                loss_ref, corr_ref, ent_ref, tok_ref = fused_softcap_linear_ce_eager(
                    h_ref, w_ref, labels, softcap=30.0, num_items_in_batch=num_items, shift=True
                )
                loss_ref.backward()

                h_t = h0.clone().detach().requires_grad_(True)
                w_t = w0.clone().detach().requires_grad_(trainable_w)
                loss_t, corr_t, ent_t, tok_t = fused_softcap_linear_ce(
                    h_t, w_t, labels, softcap=30.0, num_items_in_batch=num_items, shift=True, chunk_size=64
                )
                loss_t.backward()

                loss_err = (loss_t - loss_ref).abs().item()
                dh_rel = ((h_t.grad - h_ref.grad).norm() / h_ref.grad.norm().clamp(min=1e-6)).item()
                assert loss_err < 1e-4, f"{dtype} trainable_w={trainable_w}: loss_err={loss_err}"
                assert corr_t.item() == corr_ref.item(), f"{dtype}: correct {corr_t.item()} != {corr_ref.item()}"
                assert tok_t.item() == tok_ref.item(), f"{dtype}: tokens {tok_t.item()} != {tok_ref.item()}"
                assert abs(ent_t.item() - ent_ref.item()) < 1e-3 * max(1.0, abs(ent_ref.item()))
                assert dh_rel < tol, f"{dtype} trainable_w={trainable_w}: dh_rel={dh_rel}"
                if trainable_w:
                    dw_rel = ((w_t.grad - w_ref.grad).norm() / w_ref.grad.norm().clamp(min=1e-6)).item()
                    assert dw_rel < tol, f"{dtype}: dw_rel={dw_rel}"
    log("  fp32 & bf16 loss/dh/dw/metrics parity PASSED")


def check_large_vocab_vram_and_speed() -> None:
    """Inkling-2-Mini head shape: B=4, S=4096 (16384 tokens), H=2304, V=200058, frozen lm_head."""
    B, S, H, V = 4, 4096, 2304, 200058
    gen = torch.Generator(device=DEV).manual_seed(3)
    h0 = torch.randn(B, S, H, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
    w = torch.randn(V, H, device=DEV, dtype=torch.bfloat16, generator=gen) * 0.02
    labels = torch.randint(0, V, (B, S), device=DEV, generator=gen)
    labels[:, : S // 2] = LABEL_IGNORE_INDEX

    # Warmup
    h = h0.clone().detach().requires_grad_(True)
    loss, *_ = fused_softcap_linear_ce(h, w, labels, softcap=30.0)
    loss.backward()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(3):
        h = h0.clone().detach().requires_grad_(True)
        loss, *_ = fused_softcap_linear_ce(h, w, labels, softcap=30.0)
        loss.backward()
    torch.cuda.synchronize()
    fused_ms = (time.perf_counter() - t0) / 3 * 1e3
    fused_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
    log(f"  16k tokens x 200k vocab head fwd+bwd+metrics: {fused_ms:.2f} ms, +{fused_gib:.2f} GiB peak")
    assert fused_gib < 3.0, f"expected < 3 GiB delta, got {fused_gib:.2f} GiB"


def check_tiny_model_gpu_parity() -> None:
    apply_inkling2_patches()
    torch.manual_seed(0)
    ref_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype=torch.bfloat16).train()
    excite_messages(ref_model)
    test_model = copy.deepcopy(ref_model).train()
    test_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(9)
    input_ids = torch.randint(3, vocab, (2, 32), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :8] = LABEL_IGNORE_INDEX

    ref_out = ref_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    ref_out.loss.backward()

    test_out = test_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
    assert test_out.logits is None
    test_out.loss.backward()

    loss_diff = (test_out.loss - ref_out.loss).abs().item()
    log(f"  tiny bf16 model loss diff: {loss_diff:.2e}")
    assert loss_diff < 1e-3, f"loss diff too large: {loss_diff}"
    for name, p_ref in ref_model.named_parameters():
        p_got = dict(test_model.named_parameters())[name]
        if p_ref.grad is not None:
            assert p_got.grad is not None, f"missing grad on {name}"


@gpu_test_main(exact_world_size=1, prefix="softcap_linear_ce", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bf16_and_fp32_parity", check_bf16_and_fp32_parity)
    record_check(checks, "large_vocab_vram_and_speed", check_large_vocab_vram_and_speed)
    record_check(checks, "tiny_model_gpu_parity", check_tiny_model_gpu_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
