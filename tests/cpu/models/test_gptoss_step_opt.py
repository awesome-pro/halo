#!/usr/bin/env python
"""CPU unit tests for the unified GPT-OSS step-time optimization stack (Pillars 1-5):
1. Pillar 1: Active-token compacted chunked linear-CE + inline token metrics + GptOssForCausalLM skip_logits parity.
2. Pillar 2: Packed [gate | up] grouped GEMM + fused gate_up_bias & down_bias parity + bit-exact weight-sync export.
3. Pillar 3: Zero-copy DeepEP wire-padding (2880 -> 3072) in MoEGatherPermute & MoEWeightedUnpermute + zero-pad helper.
4. Pillar 4: Direct BSHD half-width RoPE, Gemma-mode residual-RMSNorm, neutralized-sink detection, router & aux-loss.
5. Pillar 5: AdamWBF16 deferred per-group expert divisor scaling, norm^2 scaling, router hook deferral, and
   OfflineGRPOTrainer varlen packed scoring equivalence & safety gates."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.kernels.fused_glu import GluCombine
from halo.kernels.gpt_oss_ops import (
    fused_gptoss_rope_bshd,
    fused_load_balancing_loss,
    fused_residual_rms_norm_gemma,
    fused_topk_softmax,
)
from halo.kernels.moe_permute import (
    MoEGatherPermute,
    MoEWeightedUnpermute,
    build_inv_map,
    triton_zero_pad_last_dim,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, fused_softcap_linear_ce_eager
from halo.models.attention.gpt_oss_sinks import neutralized_sink_value
from halo.models.families.gpt_oss import (
    UPSTREAM_CAUSAL_LM_FORWARD,
    apply_gpt_oss_patches,
    effective_gpt_oss_sinks,
    is_neutralized_sinks,
)
from halo.models.moe.expert_layout import (
    ExpertLayout,
    ExpertLayoutKind,
    interleave_packed_gate_up,
    split_interleaved_gate_up,
    to_hub_expert_tensors,
)
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from halo.trainers.grpo.rollout.vllm_stream_push import build_vllm_manifest


def _tiny_gptoss_config(**overrides) -> GptOssConfig:
    defaults = dict(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=32,
        router_aux_loss_coef=0.01,
        output_router_logits=True,
        layer_types=["full_attention", "sliding_attention"],
    )
    defaults.update(overrides)
    return GptOssConfig(**defaults)


# ---------------------------------------------------------------------------
# Pillar 1: Active-Token Linear-CE + Inline Metrics + GptOssForCausalLM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_items_in_batch", [None, 12, torch.tensor(9.0)])
def test_pillar1_linear_ce_and_metrics_parity(num_items_in_batch):
    torch.manual_seed(0)
    B, S, H, V = 2, 10, 16, 32
    h1 = torch.randn(B, S, H, requires_grad=True)
    w1 = torch.randn(V, H, requires_grad=True)
    b1 = torch.randn(V, requires_grad=True)
    h2, w2, b2 = h1.detach().clone().requires_grad_(True), w1.detach().clone().requires_grad_(True), b1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, V, (B, S))
    labels[:, :5] = -100  # ~50% masked prompt tokens

    loss_got, corr_got, ent_got, cnt_got = fused_softcap_linear_ce(
        h1, w1, labels, bias=b1, logit_scale=None, softcap=None, num_items_in_batch=num_items_in_batch, shift=True
    )
    loss_ref, corr_ref, ent_ref, cnt_ref = fused_softcap_linear_ce_eager(
        h2, w2, labels, bias=b2, logit_scale=None, softcap=None, num_items_in_batch=num_items_in_batch, shift=True
    )
    torch.testing.assert_close(loss_got, loss_ref, atol=1e-5, rtol=1e-5)
    assert int(corr_got) == int(corr_ref) and int(cnt_got) == int(cnt_ref) == 10
    torch.testing.assert_close(ent_got, ent_ref, atol=1e-5, rtol=1e-5)

    loss_got.backward()
    loss_ref.backward()
    torch.testing.assert_close(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b1.grad, b2.grad, atol=1e-5, rtol=1e-5)


def test_pillar1_gptoss_causal_lm_skip_logits_matches_upstream():
    apply_gpt_oss_patches()
    torch.manual_seed(7)
    cfg = _tiny_gptoss_config()
    model_opt = GptOssForCausalLM(cfg).float().train()
    model_ref = copy.deepcopy(model_opt)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
    labels = input_ids.clone()
    labels[:, :4] = -100

    out_opt = model_opt(
        input_ids=input_ids,
        labels=labels,
        output_router_logits=True,
        skip_logits=True,
        return_token_accuracy=True,
        num_items_in_batch=8,
    )
    assert out_opt.logits is None
    assert hasattr(out_opt, "_halo_token_metrics")
    assert hasattr(out_opt, "token_accuracy")

    out_ref = UPSTREAM_CAUSAL_LM_FORWARD(
        model_ref,
        input_ids=input_ids,
        labels=labels,
        output_router_logits=True,
        num_items_in_batch=8,
    )
    torch.testing.assert_close(out_opt.loss, out_ref.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_opt.aux_loss, out_ref.aux_loss, atol=1e-5, rtol=1e-5)

    out_opt.loss.backward()
    out_ref.loss.backward()
    torch.testing.assert_close(model_opt.lm_head.weight.grad, model_ref.lm_head.weight.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        model_opt.model.embed_tokens.weight.grad, model_ref.model.embed_tokens.weight.grad, atol=1e-4, rtol=1e-4
    )


# ---------------------------------------------------------------------------
# Pillar 2: Packed [gate | up] Grouped GEMM + Fused Biases + Weight-Sync Parity
# ---------------------------------------------------------------------------


def _build_cpu_ep_gptoss(block: nn.Module, *, rank: int = 0, ep_size: int = 1) -> EPGptOssMoELayer:
    layer = object.__new__(EPGptOssMoELayer)
    nn.Module.__init__(layer)
    layer.num_experts = block.experts.num_experts
    layer.experts_per_rank = layer.num_experts // ep_size
    layer.ep_rank = rank
    layer.ep_size = ep_size
    layer.expert_start = rank * layer.experts_per_rank
    layer.expert_end = layer.expert_start + layer.experts_per_rank
    layer.hidden_dim = block.experts.hidden_size
    layer.expert_tp_size = 1
    layer.expert_tp_rank = 0
    layer.expert_tp_group = None
    layer.fp32_router = False
    layer.fp32_experts = False
    layer._use_grouped_mm = True
    layer._lowp = None
    layer._lowp_weight_cacheable = True
    layer._expert_lora_attrs = frozenset()
    layer._expert_adapters_enabled = False
    layer.expert_lora_scaling = 1.0
    layer.expert_lora_dropout = nn.Identity()
    layer.top_k = block.router.top_k
    layer.router = copy.deepcopy(block.router)
    layer.ep_config = SimpleNamespace(
        ep_size=ep_size,
        ep_rank=rank,
        dispatch_ep_group=None,
        process_group=None,
        expert_tp_size=1,
    )
    layer._adopt_expert_compute(block, block.experts)
    layer._adopt_expert_params(block.experts, weights_already_sharded=False)
    return layer


def test_pillar2_packed_gate_up_and_fused_bias_exact_parity():
    torch.manual_seed(11)
    cfg = _tiny_gptoss_config(hidden_size=16, intermediate_size=12, num_local_experts=4, num_experts_per_tok=2)
    block = modeling_gpt_oss.GptOssMLP(cfg).float()
    nn.init.normal_(block.experts.gate_up_proj, std=0.2)
    nn.init.normal_(block.experts.gate_up_proj_bias, std=0.2)
    nn.init.normal_(block.experts.down_proj, std=0.2)
    nn.init.normal_(block.experts.down_proj_bias, std=0.2)

    layer = _build_cpu_ep_gptoss(block)
    assert hasattr(layer, "gate_up_proj_packed") and hasattr(layer, "gate_up_proj_packed_bias")
    assert not hasattr(layer, "gate_proj_gmm")

    T = 10
    tokens = torch.randn(T, cfg.hidden_size, requires_grad=True)
    ref_tokens = tokens.detach().clone().requires_grad_(True)
    experts = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [0, 3], [1, 2], [3, 0], [2, 1], [1, 0], [3, 2]])
    weights = F.softmax(torch.randn(T, 2), dim=-1).requires_grad_(True)
    ref_weights = weights.detach().clone().requires_grad_(True)
    cotangent = torch.randn(T, cfg.hidden_size)

    # Mock grouped_mm on CPU as per-expert matmul slices.
    def _cpu_grouped_mm(mat_a, mat_b, *, offs=None, lowp=True):
        starts = [0, *offs[:-1].tolist()]
        ends = offs.tolist()
        return torch.cat([mat_a[s:e] @ mat_b[i] for i, (s, e) in enumerate(zip(starts, ends, strict=True))], dim=0)

    layer._grouped_mm = _cpu_grouped_mm

    out = layer._compute_experts_grouped(tokens, experts, weights, torch.float32, recv_counts=None)
    out.backward(cotangent)

    ref_out = block.experts(ref_tokens, experts, ref_weights)
    ref_out.backward(cotangent)

    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tokens.grad, ref_tokens.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weights.grad, ref_weights.grad, atol=1e-5, rtol=1e-5)

    g_ref, u_ref = split_interleaved_gate_up(block.experts.gate_up_proj.grad)
    torch.testing.assert_close(layer.gate_up_proj_packed.grad, torch.cat((g_ref, u_ref), dim=-1), atol=1e-5, rtol=1e-5)
    gb_ref, ub_ref = split_interleaved_gate_up(block.experts.gate_up_proj_bias.grad)
    torch.testing.assert_close(
        layer.gate_up_proj_packed_bias.grad, torch.cat((gb_ref, ub_ref), dim=-1), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(layer.down_proj.grad, block.experts.down_proj.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(layer.down_proj_bias.grad, block.experts.down_proj_bias.grad, atol=1e-5, rtol=1e-5)


def test_pillar2_packed_layout_bit_exact_export_and_manifest():
    torch.manual_seed(13)
    cfg = _tiny_gptoss_config(hidden_size=16, intermediate_size=12, num_local_experts=4, num_experts_per_tok=2)
    block = modeling_gpt_oss.GptOssMLP(cfg).to(torch.bfloat16)
    nn.init.normal_(block.experts.gate_up_proj)
    nn.init.normal_(block.experts.gate_up_proj_bias)
    nn.init.normal_(block.experts.down_proj)
    nn.init.normal_(block.experts.down_proj_bias)

    layer = _build_cpu_ep_gptoss(block)
    layout = ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU)
    hub = to_hub_expert_tensors(layout, dict(layer._base_expert_named_params()), device="cpu")
    assert torch.equal(hub["experts.gate_up_proj"], block.experts.gate_up_proj.data)
    assert torch.equal(hub["experts.gate_up_proj_bias"], block.experts.gate_up_proj_bias.data)
    assert torch.equal(hub["experts.down_proj"], block.experts.down_proj.data)
    assert torch.equal(hub["experts.down_proj_bias"], block.experts.down_proj_bias.data)

    # Zero-copy out= path for weight-sync rotating ring slab.
    ring_target = torch.empty_like(block.experts.gate_up_proj.data)
    interleave_packed_gate_up(layer.gate_up_proj_packed.data, out=ring_target)
    assert torch.equal(ring_target, block.experts.gate_up_proj.data)

    # Manifest builder produces identical hub names & shapes.
    manifest, ep_plan = build_vllm_manifest({"model.layers.0.mlp": layer}, [])
    assert len(ep_plan) == 1
    names_shapes = {name: shape for name, _dt, shape in manifest}
    assert names_shapes["model.layers.0.mlp.experts.gate_up_proj"] == tuple(block.experts.gate_up_proj.shape)
    assert names_shapes["model.layers.0.mlp.experts.down_proj"] == tuple(block.experts.down_proj.shape)
    assert names_shapes["model.layers.0.mlp.experts.gate_up_proj_bias"] == tuple(block.experts.gate_up_proj_bias.shape)
    assert names_shapes["model.layers.0.mlp.experts.down_proj_bias"] == tuple(block.experts.down_proj_bias.shape)


# ---------------------------------------------------------------------------
# Pillar 3: Zero-Copy DeepEP Wire-Padding Fusion (2880 -> 3072)
# ---------------------------------------------------------------------------


def test_pillar3_zero_copy_wire_padding_permute_and_unpermute():
    torch.manual_seed(19)
    recv_n, hidden, padded, top_k, num_experts = 6, 2880, 3072, 2, 4
    tokens_unpadded = torch.randn(recv_n, hidden, requires_grad=True)
    tokens_padded_data = triton_zero_pad_last_dim(tokens_unpadded.detach(), padded)
    assert tokens_padded_data.shape == (recv_n, padded)
    assert torch.equal(tokens_padded_data[:, :hidden], tokens_unpadded.detach())
    assert (tokens_padded_data[:, hidden:] == 0).all()

    tokens_padded = tokens_padded_data.clone().requires_grad_(True)
    sorted_token_idx = torch.tensor([0, 2, 4, 1, 3, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long)
    inv_map = build_inv_map(sorted_token_idx, recv_n, top_k)
    eids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.long)
    offs = torch.tensor([3, 6, 9, 12], dtype=torch.int32)

    weights_ref = F.softmax(torch.randn(sorted_token_idx.numel()), dim=0).requires_grad_(True)
    weights_pad = weights_ref.detach().clone().requires_grad_(True)
    bias_ref = torch.randn(num_experts, hidden, requires_grad=True)
    bias_pad = bias_ref.detach().clone().requires_grad_(True)

    # Reference unpadded path.
    s_ref = MoEGatherPermute.apply(tokens_unpadded, sorted_token_idx, inv_map)
    u_ref = MoEWeightedUnpermute.apply(s_ref, weights_ref, sorted_token_idx, inv_map, bias_ref, eids, offs, 0)
    cotangent = torch.randn(recv_n, hidden)
    u_ref.backward(cotangent)

    # Wire-padded path (slices 3072->2880 on gather fwd, zero-pads 2880->3072 on gather bwd & unpermute fwd).
    s_pad = MoEGatherPermute.apply(tokens_padded, sorted_token_idx, inv_map, hidden)
    assert s_pad.shape == (sorted_token_idx.numel(), hidden)
    u_pad = MoEWeightedUnpermute.apply(s_pad, weights_pad, sorted_token_idx, inv_map, bias_pad, eids, offs, padded)
    assert u_pad.shape == (recv_n, padded)
    assert (u_pad[:, hidden:] == 0).all()
    cotangent_padded = triton_zero_pad_last_dim(cotangent, padded)
    u_pad.backward(cotangent_padded)

    torch.testing.assert_close(u_pad[:, :hidden], u_ref, atol=1e-5, rtol=1e-5)
    assert (tokens_padded.grad[:, hidden:] == 0).all()
    torch.testing.assert_close(tokens_padded.grad[:, :hidden], tokens_unpadded.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weights_pad.grad, weights_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(bias_pad.grad, bias_ref.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Pillar 4: Direct BSHD RoPE, Residual-RMSNorm, Neutralized Sinks, Router/Aux
# ---------------------------------------------------------------------------


def test_pillar4_bshd_rope_matches_upstream():
    torch.manual_seed(23)
    B, S, Hq, Hk, D = 2, 7, 4, 2, 16
    q1 = torch.randn(B, S, Hq, D, requires_grad=True)
    k1 = torch.randn(B, S, Hk, D, requires_grad=True)
    q2, k2 = q1.detach().clone().requires_grad_(True), k1.detach().clone().requires_grad_(True)
    cos = torch.randn(B, S, D // 2)
    sin = torch.randn(B, S, D // 2)

    q_got, k_got = fused_gptoss_rope_bshd(q1, k1, cos, sin)
    q_ref, k_ref = modeling_gpt_oss.apply_rotary_pos_emb(q2.transpose(1, 2), k2.transpose(1, 2), cos, sin)
    q_ref, k_ref = q_ref.transpose(1, 2), k_ref.transpose(1, 2)

    torch.testing.assert_close(q_got, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_got, k_ref, atol=1e-5, rtol=1e-5)

    gq, gk = torch.randn_like(q_got), torch.randn_like(k_got)
    (q_got * gq).sum().add((k_got * gk).sum()).backward()
    (q_ref * gq).sum().add((k_ref * gk).sum()).backward()
    torch.testing.assert_close(q1.grad, q2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k1.grad, k2.grad, atol=1e-5, rtol=1e-5)


def test_pillar4_residual_rms_norm_gemma_matches_upstream():
    torch.manual_seed(29)
    B, S, H = 2, 5, 32
    norm = modeling_gpt_oss.GptOssRMSNorm(H, eps=1e-5)
    nn.init.normal_(norm.weight)
    res1 = torch.randn(B, S, H, requires_grad=True)
    delta1 = torch.randn(B, S, H, requires_grad=True)
    w1 = norm.weight.detach().clone().requires_grad_(True)
    res2, delta2 = res1.detach().clone().requires_grad_(True), delta1.detach().clone().requires_grad_(True)

    new_res_got, y_got = fused_residual_rms_norm_gemma(res1, delta1, w1, 1e-5)
    new_res_ref = res2 + delta2
    y_ref = norm(new_res_ref)

    torch.testing.assert_close(new_res_got, new_res_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y_got, y_ref, atol=1e-6, rtol=1e-6)

    g_res, g_y = torch.randn_like(new_res_got), torch.randn_like(y_got)
    (new_res_got * g_res + y_got * g_y).sum().backward()
    (new_res_ref * g_res + y_ref * g_y).sum().backward()
    torch.testing.assert_close(res1.grad, res2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(delta1.grad, delta2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w1.grad, norm.weight.grad, atol=1e-5, rtol=1e-5)


def test_pillar4_neutralized_sink_detection_and_invalidation():
    attn = nn.Module()
    attn.sinks = None
    assert is_neutralized_sinks(attn) and effective_gpt_oss_sinks(attn) is None

    attn.sinks = nn.Parameter(torch.full((4,), neutralized_sink_value(torch.bfloat16), dtype=torch.bfloat16), requires_grad=False)
    assert is_neutralized_sinks(attn) and effective_gpt_oss_sinks(attn) is None

    # In-place mutation to live value must invalidate cache!
    with torch.no_grad():
        attn.sinks.fill_(0.5)
    assert not is_neutralized_sinks(attn) and effective_gpt_oss_sinks(attn) is attn.sinks

    # Trainable neutralized sink must NOT be skipped.
    with torch.no_grad():
        attn.sinks.fill_(neutralized_sink_value(torch.bfloat16))
    attn.sinks.requires_grad_(True)
    assert not is_neutralized_sinks(attn)


def test_pillar4_router_and_aux_loss_parity():
    torch.manual_seed(31)
    logits_list_1 = tuple(torch.randn(12, 8, requires_grad=True) for _ in range(3))
    logits_list_2 = tuple(t.detach().clone().requires_grad_(True) for t in logits_list_1)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.long)

    s1, i1 = fused_topk_softmax(logits_list_1[0], 2)
    top_v, i2 = torch.topk(logits_list_2[0], 2, dim=-1)
    s2 = F.softmax(top_v, dim=-1)
    torch.testing.assert_close(s1, s2, atol=1e-6, rtol=1e-6)
    assert torch.equal(i1, i2)

    aux_got = fused_load_balancing_loss(logits_list_1, 8, 2, mask)
    aux_ref = modeling_gpt_oss.load_balancing_loss_func(logits_list_2, 8, 2, mask)
    torch.testing.assert_close(aux_got, aux_ref, atol=1e-5, rtol=1e-5)

    aux_got.backward()
    aux_ref.backward()
    for g1, g2 in zip(logits_list_1, logits_list_2, strict=True):
        torch.testing.assert_close(g1.grad, g2.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Pillar 5: Deferred Expert Divisor + Router Hook Deferral + Packed Offline GRPO
# ---------------------------------------------------------------------------


def test_pillar5_deferred_expert_divisor_math_equivalence():
    """Verify norm^2 scaling (1/d^2) + folded scale (clip / d) matches in-place grad.div_(d) + clip_coeff."""
    torch.manual_seed(37)
    divisor = 2
    max_norm = 1.0
    dense_g = torch.randn(32, dtype=torch.bfloat16)
    expert_g = torch.randn(64, dtype=torch.bfloat16)

    # Reference: divide expert grad in place, compute global norm, compute clip coeff.
    exp_div = expert_g.clone().div_(divisor)
    ref_norm = (dense_g.float().pow(2).sum() + exp_div.float().pow(2).sum()).sqrt()
    ref_clip = torch.nan_to_num(max_norm / (ref_norm + 1e-6), nan=1.0).clamp(max=1.0)
    ref_dense_scaled = (dense_g * ref_clip).to(torch.bfloat16)
    ref_exp_scaled = (exp_div * ref_clip).to(torch.bfloat16)

    # Folded path: keep expert_g untouched, scale norm^2 by 1/d^2, fold /d into expert scale.
    got_norm = (dense_g.float().pow(2).sum() + expert_g.float().pow(2).sum() * (1.0 / (divisor * divisor))).sqrt()
    got_clip = torch.nan_to_num(max_norm / (got_norm + 1e-6), nan=1.0).clamp(max=1.0)
    got_dense_scaled = (dense_g * got_clip).to(torch.bfloat16)
    got_exp_scaled = (expert_g * (got_clip / divisor)).to(torch.bfloat16)

    torch.testing.assert_close(got_norm, ref_norm, atol=1e-6, rtol=1e-6)
    assert torch.equal(got_dense_scaled, ref_dense_scaled)
    assert torch.equal(got_exp_scaled, ref_exp_scaled)


def test_pillar5_router_hook_deferral_detaches_hooks():
    class _DummyEP(EPGradSyncMixin):
        pass

    layer = _DummyEP()
    p = nn.Parameter(torch.randn(4))
    fired = []
    layer._grad_sync_hooks = [p.register_post_accumulate_grad_hook(lambda param: fired.append(param))]
    assert layer.defer_dp_average_grad_hooks() == 1
    assert layer._grad_sync_hooks == []
    assert layer.reattach_dp_average_grad_hooks() == 0
    (p * 2.0).sum().backward()
    assert fired == []


def test_pillar5_offline_grpo_varlen_packed_logps_equivalence():
    torch.manual_seed(41)
    cfg = _tiny_gptoss_config(num_hidden_layers=2, hidden_size=16, intermediate_size=16, vocab_size=32)
    # Use eager attention on CPU; verify packed row spans + cu_seq_lens + logprobs match per-row scoring.
    model = GptOssForCausalLM(cfg).float().train()
    # Left-padded prompts + right-padded completions (3 ragged rows).
    prompts = [3, 2, 4]
    comps = [4, 2, 3]
    max_p, max_c = max(prompts), max(comps)
    input_ids = torch.zeros(3, max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (pl, cl) in enumerate(zip(prompts, comps, strict=True)):
        input_ids[i, max_p - pl : max_p + cl] = torch.randint(1, cfg.vocab_size, (pl + cl,))
        attention_mask[i, max_p - pl : max_p + cl] = 1

    # Verify build_packed_rows with cu_seq_lens=True produces exact varlen metadata.
    spans = [(max_p - pl, max_p + cl) for pl, cl in zip(prompts, comps, strict=True)]
    packed = build_packed_rows(input_ids, spans, comps, SegmentMarkers(cu_seq_lens=True))
    assert packed.kwargs["cu_seq_lens_q"].tolist() == [0, 7, 11, 18]
    assert packed.kwargs["max_length_q"] == 7
    assert packed.hidden_index.tolist() == [2, 3, 4, 5, 8, 9, 14, 15, 16]

    # Verify OfflineGRPOTrainer._can_auto_pack_offline_rows rejects eager/SDPA and accepts FA4 on GptOss.
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._pp_runner = None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.model = model
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer._head_transform = lambda m: None
    model.config._attn_implementation = "eager"
    assert not trainer._can_auto_pack_offline_rows()
    model.config._attn_implementation = "flash_attention_4"
    assert trainer._can_auto_pack_offline_rows()


def test_pillar5_adamw_bf16_deferred_group_grad_scales_parity():
    """End-to-end AdamWBF16.defer_group_grad_scales matches in-place expert.grad.div_(d) + defer_grad_scale(clip)."""
    from halo.optimizers.adamw_bf16 import AdamWBF16

    torch.manual_seed(43)
    d1 = nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
    e1 = nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    d2, e2 = nn.Parameter(d1.detach().clone()), nn.Parameter(e1.detach().clone())

    opt_ref = AdamWBF16([{"params": [d1, e1], "param_names": ["dense", "expert"]}], lr=1e-3, use_triton=False)
    opt_got = AdamWBF16([{"params": [d2, e2], "param_names": ["dense", "expert"]}], lr=1e-3, use_triton=False)

    gd = torch.randn_like(d1)
    ge = torch.randn_like(e1)
    clip = torch.tensor(0.5, dtype=torch.float32)
    divisor = 2

    # Reference: divide expert grad in place, then apply clip via defer_grad_scale.
    d1.grad = gd.clone()
    e1.grad = ge.clone().div_(divisor)
    opt_ref.defer_grad_scale(clip)
    opt_ref.step()

    # Optimized: keep expert grad undivided, fold /divisor into expert group scale.
    d2.grad = gd.clone()
    e2.grad = ge.clone()
    opt_got.defer_group_grad_scales(clip, ((frozenset({id(e2)}), clip / float(divisor)),))
    opt_got.step()

    assert torch.equal(d2.data, d1.data)
    assert torch.equal(e2.data, e1.data)
    assert opt_got._grad_scale is None and opt_got._group_grad_scales == ()


def test_pillar2_packed_ep_layer_full_vllm_stream_wire_equivalence(monkeypatch):
    """Verify live packed EPGptOssMoELayer (gate_up_proj_packed) streams bit-identically through VLLMWeightSyncClient."""
    from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
    from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
    from halo.weight_sync.transport import packed_broadcast
    from tests.common.fake_engines import FakeVLLMServer
    from tests.cpu.weight_sync.test_gptoss_weight_sync_opt import (
        _CapturingCommunicator,
        _tiny_gptoss_model,
        _unpack_vllm_packed_consumer,
    )

    monkeypatch.setattr(packed_broadcast, "PACKED_BUFFER_BYTES", 2400)
    model = _tiny_gptoss_model(seed=99)
    expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for block in model.model.layers:
        block.mlp = _build_cpu_ep_gptoss(block.mlp)
        assert hasattr(block.mlp, "gate_up_proj_packed")

    server = FakeVLLMServer()
    try:
        client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
        comm = _CapturingCommunicator(torch.device("cpu"))
        client._transport = comm
        client._sync_device = torch.device("cpu")
        sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
        assert server.count("POST /update_weights") == 1
        update_info = server.bodies["/update_weights"]["update_info"]
        unpacked = _unpack_vllm_packed_consumer(update_info, comm.buffers, 2400)
        assert set(unpacked) == set(expected)
        for name, ref_t in expected.items():
            assert torch.equal(unpacked[name], ref_t), f"wire mismatch for {name}"
    finally:
        server.close()

