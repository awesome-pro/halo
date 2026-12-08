#!/usr/bin/env python
"""CPU unit tests for Philox-LoRA dropout determinism/statistics/chunked parity, norm & GLU launch tuning,
and rowwise (cuBLASLt torch._scaled_mm) + 128x128 block-scaled FP8 frozen-base quantization/GEMM accuracy."""

from __future__ import annotations

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.kernels.fast_lora import (
    _philox_chunk_rows,
    _philox_da_multi_chunked,
    _philox_lora_dx_add_inplace_,
    _philox_lora_h_fwd_multi,
    _swiglu_tile,
    get_philox_site_salt,
    philox_dropout_reference,
    philox_seed_context,
    resolve_philox_seed,
)
from halo.kernels.fp8_frozen_linear import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    ROWWISE_SCALE_FLOOR,
    dequantize_act_1x128_fp8,
    dequantize_rows_fp8,
    dequantize_weight_128x128_fp8,
    dequantize_weight_rowwise_fp8,
    fp8_base_enabled,
    fp8_frozen_mm_nn,
    fp8_frozen_mm_nt,
    fp8_mode,
    quantize_act_1x128_fp8,
    quantize_muse_glimmer_frozen_weights,
    quantize_rows_to_fp8,
    quantize_weight_128x128_fp8,
    quantize_weight_rowwise_fp8,
    should_quantize_layer,
)
from halo.kernels.muse_glimmer_ops import _norm_block
from halo.kernels.softcap_linear_ce import (
    fused_softcap_linear_ce_direct_bwd,
    fused_softcap_linear_ce_eager,
    resolve_adaptive_chunk_size,
)


def test_philox_dropout_determinism_statistics_and_step_independence():
    torch.manual_seed(0)
    x = torch.randn(512, 512, dtype=torch.float32) + 2.0  # 262,144 elements, non-zero mean
    p = 0.05
    seed1 = torch.tensor([1001], dtype=torch.int64)
    seed2 = torch.tensor([1002], dtype=torch.int64)

    y1a, m1a = philox_dropout_reference(x, p, seed1, site_salt=17)
    y1b, m1b = philox_dropout_reference(x, p, seed1, site_salt=17)
    # 1. Exact determinism for same (seed, site_salt).
    assert torch.equal(m1a, m1b)
    assert torch.equal(y1a, y1b)

    # 2. Exact Bernoulli drop rate ~ 0.05 and unbiased mean preservation E[y] = E[x].
    drop_rate = 1.0 - m1a.float().mean().item()
    assert abs(drop_rate - p) < 0.003, f"drop_rate={drop_rate}"
    assert abs(y1a.mean().item() - x.mean().item()) < 0.015

    # 3. Step-to-step independence (seed1 -> seed2) and site-to-site independence (salt 17 -> 18).
    _, m2 = philox_dropout_reference(x, p, seed2, site_salt=17)
    _, m_other_site = philox_dropout_reference(x, p, seed1, site_salt=18)
    expected_both_kept = (1.0 - p) ** 2
    assert abs((m1a & m2).float().mean().item() - expected_both_kept) < 0.004
    assert abs((m1a & m_other_site).float().mean().item() - expected_both_kept) < 0.004
    assert not torch.equal(m1a, m2)
    assert not torch.equal(m1a, m_other_site)

    # 4. Context binding & deterministic site salt assignment.
    with philox_seed_context(seed1):
        assert resolve_philox_seed(torch.device("cpu")) is seed1
    m_a, m_b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    assert get_philox_site_salt(m_a, 0) == get_philox_site_salt(m_a, 0)
    assert get_philox_site_salt(m_a, 0) != get_philox_site_salt(m_b, 0)


def test_philox_lora_chunked_fwd_da_and_dx_exact_parity(monkeypatch):
    """Verify L2-chunked batched Philox-LoRA fwd (h), bwd (dA), and bwd (dx) match unchunked reference exactly,
    including non-power-of-two tail chunks across 1, 2, and 3 projections."""
    # Check L2 chunk sizing for Muse Glimmer-30B BF16 dims (H200 50 MB / B200 126 MB L2).
    assert _philox_chunk_rows(4096, 6656, 3, 2) == 512  # QKVG: 3 * 512 * 6656 * 2 = 20.4 MB
    assert _philox_chunk_rows(4096, 6656, 2, 2) == 1024  # GateUp: 2 * 1024 * 6656 * 2 = 27.3 MB
    assert _philox_chunk_rows(4096, 4096, 1, 2) == 2048  # o_proj: 1 * 2048 * 4096 * 2 = 16.8 MB

    # Force multiple chunks including an uneven tail chunk (M=600 with chunk_rows=256 -> chunks 256, 256, 88).
    monkeypatch.setattr("halo.kernels.fast_lora._PHILOX_L2_SCRATCH_BYTES", 256 * 64 * 4 * 3)
    torch.manual_seed(11)
    M, K, R = 600, 64, 8
    x = torch.randn(M, K, dtype=torch.float32)
    seed_t = torch.tensor([98765], dtype=torch.int64)
    p = 0.05
    scales = (2.0, 1.5, 0.5)
    salts = (101, 202, 303)
    a_list = [torch.randn(R, K, dtype=torch.float32) * 0.1 for _ in range(3)]
    dh_list = [torch.randn(M, R, dtype=torch.float32) * 0.1 for _ in range(3)]

    for n_projs in (1, 2, 3):
        # Forward h = philox_drop_j(x) @ A_j^T
        hs = _philox_lora_h_fwd_multi(x, seed_t, [(a_list[i], salts[i], p) for i in range(n_projs)])
        for i in range(n_projs):
            x_drop_ref, _ = philox_dropout_reference(x, p, seed_t, salts[i])
            h_ref = torch.mm(x_drop_ref, a_list[i].t())
            torch.testing.assert_close(hs[i], h_ref, atol=1e-5, rtol=1e-5)

        # Backward dA = (dh_j^T @ philox_drop_j(x)) * s_j
        das = _philox_da_multi_chunked(
            x, seed_t, [(dh_list[i], salts[i], p, scales[i], torch.float32) for i in range(n_projs)]
        )
        for i in range(n_projs):
            x_drop_ref, _ = philox_dropout_reference(x, p, seed_t, salts[i])
            da_ref = torch.mm(dh_list[i].t(), x_drop_ref) * scales[i]
            torch.testing.assert_close(das[i], da_ref, atol=1e-4, rtol=1e-4)

        # Backward dx += sum_j where(keep_j, (dh_j @ A_j) * (s_j / (1 - p)), 0)
        dx_init = torch.randn(M, K, dtype=torch.float32)
        dx_fast = dx_init.clone()
        _philox_lora_dx_add_inplace_(
            dx_fast, seed_t, [(dh_list[i], a_list[i], salts[i], p, scales[i]) for i in range(n_projs)]
        )
        dx_ref = dx_init.clone()
        for i in range(n_projs):
            _, keep_ref = philox_dropout_reference(x, p, seed_t, salts[i])
            dx_ref = dx_ref + torch.where(keep_ref, torch.mm(dh_list[i], a_list[i]) * (scales[i] / (1.0 - p)), 0.0)
        torch.testing.assert_close(dx_fast, dx_ref, atol=1e-5, rtol=1e-5)


def test_norm_block_and_swiglu_tuning_for_muse_glimmer_dims():
    # H = 6656 -> BLOCK_D = 8192 with num_warps = 16 (prevents register spills on SM90/SM100).
    assert _norm_block(6656) == (8192, 16)
    assert _norm_block(4096) == (4096, 8)
    assert _norm_block(1024) == (1024, 4)
    assert _norm_block(256) == (256, 2)

    # I = 19968 -> BLOCK_M = 1024, ROWS = 4, num_warps = 8.
    assert _swiglu_tile(19968) == (1024, 4, 8)
    assert _swiglu_tile(1024) == (1024, 4, 4)
    assert _swiglu_tile(4096) == (512, 8, 4)


def test_fp8_rowwise_scaled_mm_quantization_and_fwd_bwd_accuracy(monkeypatch):
    monkeypatch.delenv("HALO_MUSE_FP8_MODE", raising=False)
    assert fp8_mode() == "rowwise"

    torch.manual_seed(7)
    M, N, K = 64, 384, 256
    w = (torch.randn(N, K, dtype=torch.bfloat16) * (K**-0.5)).contiguous()
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.5).contiguous()
    dy = (torch.randn(M, N, dtype=torch.bfloat16) * 1e-4).contiguous()

    fw = quantize_weight_rowwise_fp8(w)
    assert fw.mode == "rowwise"
    assert fw.data.dtype == torch.float8_e4m3fn and fw.data.shape == (N, K)
    assert fw.bwd_data is not None and fw.bwd_data.dtype == torch.float8_e4m3fn and fw.bwd_data.shape == (K, N)
    # Column-major views required by cuBLASLt torch._scaled_mm (stride(0) == 1!).
    assert fw.w_fwd_fp8_t.shape == (K, N) and fw.w_fwd_fp8_t.stride(0) == 1
    assert fw.w_bwd_fp8_t.shape == (N, K) and fw.w_bwd_fp8_t.stride(0) == 1
    assert fw.w_fwd_scale.shape == (1, N) and fw.w_fwd_scale.dtype == torch.float32
    assert fw.w_bwd_scale.shape == (1, K) and fw.w_bwd_scale.dtype == torch.float32
    assert (fw.w_fwd_scale >= ROWWISE_SCALE_FLOOR).all()
    assert (fw.w_bwd_scale >= ROWWISE_SCALE_FLOOR).all()

    # Quantization/dequantization accuracy for both forward and backward weight copies.
    w_fwd_deq = dequantize_weight_rowwise_fp8(fw, for_bwd=False, dtype=torch.float32)
    w_bwd_deq = dequantize_weight_rowwise_fp8(fw, for_bwd=True, dtype=torch.float32)
    assert (w_fwd_deq - w.float()).norm() / w.float().norm() < 0.04
    assert (w_bwd_deq - w.float()).norm() / w.float().norm() < 0.04

    # Forward matmul parity (X @ W^T).
    y_fp8 = fp8_frozen_mm_nt(x, fw)
    y_ref = torch.mm(x.float(), w.float().t())
    rel_y = (y_fp8.float() - y_ref).norm() / y_ref.norm()
    assert y_fp8.dtype == torch.bfloat16 and y_fp8.shape == (M, N)
    assert 0.001 < rel_y.item() < 0.05, f"rowwise fwd rel_err={rel_y.item():.4f}"

    # Backward dgrad parity (dY @ W).
    dx_fp8 = fp8_frozen_mm_nn(dy, fw)
    dx_ref = torch.mm(dy.float(), w.float())
    rel_dx = (dx_fp8.float() - dx_ref).norm() / dx_ref.norm()
    assert dx_fp8.dtype == torch.bfloat16 and dx_fp8.shape == (M, K)
    assert 0.001 < rel_dx.item() < 0.05, f"rowwise bwd rel_err={rel_dx.item():.4f}"

    # Non-multiple-of-16 M and zero-row M shapes must also work cleanly!
    x_odd = (torch.randn(13, K, dtype=torch.bfloat16) * 0.5).contiguous()
    y_odd = fp8_frozen_mm_nt(x_odd, fw)
    y_odd_ref = torch.mm(x_odd.float(), w.float().t())
    assert y_odd.shape == (13, N)
    assert (y_odd.float() - y_odd_ref).norm() / y_odd_ref.norm() < 0.05
    assert fp8_frozen_mm_nt(x_odd[:0], fw).shape == (0, N)

    # Tiny mean-reduced gradients (1e-9) and all-zero rows never underflow or produce NaN!
    tiny_g = torch.randn(16, K, dtype=torch.float32) * 1e-9
    tiny_g[0].zero_()
    q_g, s_g = quantize_rows_to_fp8(tiny_g, scale_floor=ROWWISE_SCALE_FLOOR)
    assert q_g.shape == (16, K) and s_g.shape == (16, 1)
    assert torch.isfinite(s_g).all() and (s_g >= ROWWISE_SCALE_FLOOR).all()
    deq_g = dequantize_rows_fp8(q_g, s_g)
    assert torch.isfinite(deq_g).all()
    assert deq_g[0].abs().max().item() == 0.0
    assert (deq_g[1:] - tiny_g[1:]).norm() / tiny_g[1:].norm() < 0.04


def test_fp8_128x128_weight_and_1x128_act_quantization_and_gemm_accuracy():
    torch.manual_seed(3)
    M, N, K = 64, 384, 256
    w = (torch.randn(N, K, dtype=torch.bfloat16) * (K**-0.5)).contiguous()
    x = (torch.randn(M, K, dtype=torch.bfloat16) * 0.5).contiguous()
    dy = (torch.randn(M, N, dtype=torch.bfloat16) * 1e-4).contiguous()

    fw = quantize_weight_128x128_fp8(w)
    assert fw.mode == "block128"
    assert fw.data.dtype == torch.float8_e4m3fn
    assert fw.data.shape == (N, K)
    assert fw.scales.shape == (N // 128, K // 128)

    w_deq = dequantize_weight_128x128_fp8(fw, dtype=torch.float32)
    rel_w = (w_deq - w.float()).norm() / w.float().norm()
    assert rel_w.item() < 0.04, f"weight quant rel_err={rel_w.item():.4f}"

    # Forward nt: X @ W^T
    y_fp8 = fp8_frozen_mm_nt(x, fw)
    y_ref = torch.mm(x.float(), w.float().t())
    rel_y = (y_fp8.float() - y_ref).norm() / y_ref.norm()
    assert 0.001 < rel_y.item() < 0.05, f"fwd nt rel_err={rel_y.item():.4f}"

    # Backward nn: dY @ W (must preserve small gradients via GRADIENT_AMAX_FLOOR=0.0!)
    dx_fp8 = fp8_frozen_mm_nn(dy, fw)
    dx_ref = torch.mm(dy.float(), w.float())
    rel_dx = (dx_fp8.float() - dx_ref).norm() / dx_ref.norm()
    assert 0.001 < rel_dx.item() < 0.05, f"bwd nn rel_err={rel_dx.item():.4f}"

    # Tiny mean-reduced gradient (1e-11): GRADIENT_AMAX_FLOOR=0.0 keeps accuracy; REFERENCE_AMAX_FLOOR flushes to 0!
    tiny_g = torch.randn(16, 256, dtype=torch.float32) * 1e-11
    q_grad, sf_grad = quantize_act_1x128_fp8(tiny_g, amax_floor=GRADIENT_AMAX_FLOOR)
    deq_grad = dequantize_act_1x128_fp8(q_grad, sf_grad)
    assert (deq_grad - tiny_g).norm() / tiny_g.norm() < 0.04
    q_ref_floor, sf_ref_floor = quantize_act_1x128_fp8(tiny_g, amax_floor=REFERENCE_AMAX_FLOOR)
    deq_ref_floor = dequantize_act_1x128_fp8(q_ref_floor, sf_ref_floor)
    assert deq_ref_floor.abs().max().item() == 0.0


def test_fp8_boundary_layer_skip_and_model_quantization(monkeypatch):
    # Default off on CPU (auto-enabled on SM90+ CUDA), default mode rowwise, default mlp_only=True
    monkeypatch.delenv("HALO_MUSE_FP8_BASE", raising=False)
    monkeypatch.delenv("HALO_MUSE_FP8_MODE", raising=False)
    monkeypatch.setenv("HALO_MUSE_FP8_MLP_ONLY", "0")
    if not torch.cuda.is_available():
        assert fp8_base_enabled() is False
    assert fp8_mode() == "rowwise"

    # 52-layer Muse-Glimmer with skip_boundary=2 -> layers 2..49 (48 layers) quantized; 0,1,50,51 stay BF16.
    quant_flags = [should_quantize_layer(i, 52, skip_boundary=2) for i in range(52)]
    assert sum(quant_flags) == 48
    assert quant_flags[:2] == [False, False]
    assert quant_flags[-2:] == [False, False]
    assert all(quant_flags[2:-2])

    # Tiny 4-layer 128-aligned Muse-Glimmer LoRA model with skip_boundary=1 -> layers 1,2 quantized; 0,3 stay BF16.
    cfg = MuseGlimmerConfig(
        image_token_id=98,
        video_token_id=99,
        out_hidden_size=128,
        projector_hidden_size=128,
        projector_hidden_act="gelu",
        text_config={
            "vocab_size": 128,
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "output_multiplier": 0.196,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "tie_word_embeddings": False,
            "attention_dropout": 0.0,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "merge_size": 2,
            "layer_types": ["full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
        },
    )
    model_rowwise = get_peft_model(
        MuseGlimmerForConditionalGeneration(cfg).to(torch.bfloat16),
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
            bias="none",
        ),
    )
    model_block128 = copy.deepcopy(model_rowwise)

    # 1. Default rowwise mode: 2 interior layers * 4 projection groups = 8 quantized, both fwd & bwd views present!
    n_quant_rw, _ = quantize_muse_glimmer_frozen_weights(model_rowwise, skip_boundary=1)
    assert n_quant_rw == 8
    layers_rw = model_rowwise.base_model.model.model.language_model.layers
    assert layers_rw[0].self_attn.o_proj.base_layer.weight.dtype == torch.bfloat16
    assert layers_rw[3].mlp.down_proj.base_layer.weight.dtype == torch.bfloat16
    assert layers_rw[1].self_attn.o_proj.base_layer.weight.dtype == torch.float8_e4m3fn
    assert layers_rw[2].mlp.down_proj.base_layer.weight.dtype == torch.float8_e4m3fn
    fw_o = layers_rw[1].self_attn.o_proj._halo_fp8_w_base
    assert fw_o.mode == "rowwise" and fw_o.bwd_data is not None and fw_o.bwd_scales is not None
    assert layers_rw[1].mlp.down_proj.lora_A["default"].weight.dtype != torch.float8_e4m3fn
    assert layers_rw[1].mlp.down_proj.lora_A["default"].weight.requires_grad

    # 2. Optional block128 mode via HALO_MUSE_FP8_MODE=block128: frees ~50% of frozen base weight storage!
    monkeypatch.setenv("HALO_MUSE_FP8_MODE", "block128")
    assert fp8_mode() == "block128"
    n_quant_b128, bytes_freed_b128 = quantize_muse_glimmer_frozen_weights(model_block128, skip_boundary=1)
    assert n_quant_b128 == 8
    assert bytes_freed_b128 > 0
    layers_b128 = model_block128.base_model.model.model.language_model.layers
    assert layers_b128[1].self_attn.o_proj._halo_fp8_w_base.mode == "block128"


def test_direct_bwd_softcap_ce_matches_eager_and_adaptive_chunk_size():
    torch.manual_seed(5)
    h = torch.randn(2, 8, 16, requires_grad=True)
    w = torch.randn(32, 16)
    labels = torch.randint(0, 32, (2, 8))
    labels[:, :3] = -100

    loss_ref, c_ref, e_ref, t_ref = fused_softcap_linear_ce_eager(h, w, labels, logit_scale=0.196, softcap=20.0)
    (dh_ref,) = torch.autograd.grad(loss_ref, (h,))

    out_dh = torch.empty_like(h)
    loss_dir, c_dir, e_dir, t_dir = fused_softcap_linear_ce_direct_bwd(
        h.detach(), w, labels, out_dh, logit_scale=0.196, softcap=20.0
    )
    torch.testing.assert_close(loss_dir, loss_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_dh, dh_ref, atol=1e-6, rtol=1e-5)
    assert c_dir.item() == c_ref.item() and t_dir.item() == t_ref.item()
    torch.testing.assert_close(e_dir, e_ref, atol=1e-6, rtol=1e-6)
    # CPU resolves to safe default 2048; explicit chunk_size is respected.
    assert resolve_adaptive_chunk_size(None, 16384, 262144, torch.bfloat16, torch.device("cpu")) == 2048
    assert resolve_adaptive_chunk_size(4096, 16384, 262144, torch.bfloat16, torch.device("cpu")) == 4096


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
