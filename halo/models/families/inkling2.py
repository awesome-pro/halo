"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, fused Triton attention residuals, L2 clips, output gating, message gates,
and ``F.rms_norm`` for the RMSNorm layers."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.env import env_flag
from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.kernels.fast_lora import fast_lora_linear, try_fused_attn_projs
from halo.kernels.inkling2_attention import CompactRelativeBias
from halo.kernels.inkling2_convs import (
    can_use_fused_dynamic_short_conv,
    can_use_fused_short_conv,
    fused_dynamic_short_conv,
    fused_short_conv,
    warm_inkling2_conv_kernels,
)
from halo.kernels.inkling2_norms import (
    can_use_fused_message_gate_up_blend,
    dual_rms_norm_cat,
    fused_message_gate_up_blend,
    l2_clip,
    message_gate_blend,
    sigmoid_gate_mul,
    warm_inkling2_norm_kernels,
)
from halo.kernels.inkling2_router import (
    can_use_fused_sigmoid_topk_renorm,
    fused_sigmoid_topk_renorm,
    warm_inkling2_router_kernels,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, warm_softcap_linear_ce_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_NO_CROSSING_ATTR = "_inkling2_no_crossing"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    if self.score_fn is F.sigmoid or self.score_fn is torch.sigmoid:
        if can_use_fused_sigmoid_topk_renorm(logits, self.top_k):
            indices, weights = fused_sigmoid_topk_renorm(
                logits,
                self.e_score_correction_bias,
                top_k=self.top_k,
                norm_prob=True,
                scale=float(self.routed_scaling_factor),
                eps=_TOPK_WEIGHT_NORM_EPS,
            )
            return logits, weights, indices
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Weighted RMSNorm through torch's fused kernel in Gemma casting mode (weight multiplied in fp32 before the cast
    back). Inputs arriving in fp32 from the attention residual multiply a tiny cast weight with no activation copy."""
    shape = (hidden_states.shape[-1],)
    weight = self.weight
    if weight.dtype != hidden_states.dtype:
        if hidden_states.dtype == torch.float32:
            return F.rms_norm(hidden_states, shape, weight.float(), self.variance_epsilon)
        return F.rms_norm(hidden_states.float(), shape, weight.float(), self.variance_epsilon).to(hidden_states.dtype)
    return F.rms_norm(hidden_states, shape, weight, self.variance_epsilon)


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return l2_clip(hidden_states, self.threshold)


def _scaled_l2_clip_forward(
    self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor:
    return l2_clip(hidden_states, self.threshold, self.scale)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    return l2_clip(
        hidden_states,
        self.l2_clip.threshold,
        self.scale,
        position_ids,
        log_scaling_alpha=self.log_scale.log_scaling_alpha,
        log_scaling_n_floor=self.log_scale.log_scaling_n_floor,
    )


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    return fast_lora_linear(self.linear, sigmoid_gate_mul(attn_output, self.gate_proj(hidden_states)))


def _query_projection_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    states = fast_lora_linear(self.linear, hidden_states)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return self.norm(states, position_ids).transpose(1, 2)


@takes_legacy_cache_names
def _kv_projection_forward(
    self,
    hidden_states: torch.Tensor,
    cache=None,
    conv_mask: torch.Tensor | None = None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    states = fast_lora_linear(self.linear, hidden_states)
    states = self.sconv(
        states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return self.norm(states).transpose(1, 2)


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its unweighted-RMS-normalized block states plus partial block in one fused
    Triton pass (or fp32 eager reference off CUDA), with no ``torch.cat`` or ``[N, K, H]`` fp32 staging."""
    eps = getattr(self.norm, "eps", 1e-6)
    return attention_residual(block_states, partial_block_states, self.query, eps=eps).unbind(-2)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Keeps the three linear projections through their
    own calls when adapted/trainable/hooked (for FSDP2 unshard hooks and PEFT adapters), and fuses the rank-64
    up-projections with the tanh blend in SRAM when ``forget_gate_proj`` and ``message_gate_proj`` are frozen plain
    ``nn.Linear`` modules."""
    eps = getattr(self.norm, "eps", 1e-6)
    gate_in = dual_rms_norm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
    gate_hidden = self.down_proj(gate_in)
    fg_proj = self.forget_gate_proj
    mg_proj = self.message_gate_proj
    if (
        type(fg_proj) is nn.Linear
        and type(mg_proj) is nn.Linear
        and fg_proj.bias is None
        and mg_proj.bias is None
        and not fg_proj._forward_hooks
        and not fg_proj._forward_pre_hooks
        and not mg_proj._forward_hooks
        and not mg_proj._forward_pre_hooks
        and not hasattr(fg_proj.weight, "_local_tensor")
        and not hasattr(mg_proj.weight, "_local_tensor")
        and can_use_fused_message_gate_up_blend(hidden_states, message, gate_hidden, fg_proj.weight, mg_proj.weight)
    ):
        return fused_message_gate_up_blend(hidden_states, message, gate_hidden, fg_proj.weight, mg_proj.weight)
    fg_dtype = fg_proj.weight.dtype
    mg_dtype = mg_proj.weight.dtype
    fg_in = gate_hidden if gate_hidden.dtype == fg_dtype else gate_hidden.to(fg_dtype)
    mg_in = (
        fg_in if mg_dtype == fg_dtype else (gate_hidden if gate_hidden.dtype == mg_dtype else gate_hidden.to(mg_dtype))
    )
    return message_gate_blend(hidden_states, message, fg_proj(fg_in), mg_proj(mg_in))


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states via :func:`attention_residual`."""
    eps = getattr(self.norm, "eps", 1e-6)
    return attention_residual(block_states, partial_block_states, self.query[loop_layer_idx], eps=eps)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, returns an unmaterialized ``CompactRelativeBias(relative_states, proj)`` on
    CUDA (so attention never saves a full ``[batch, heads, q_len, rel_extent]`` buffer across checkpoint boundaries) or
    the compact ``[batch, heads, q_len, rel_extent]`` logits off CUDA."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = fast_lora_linear(self.linear, hidden_states).view(
            *hidden_states.shape[:-1], self.num_heads, -1
        )
        relative_states = self.norm(relative_states, position_ids)
        if (
            relative_states.device.type == "cuda"
            and relative_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not hasattr(self.proj, "_local_tensor")
        ):
            return CompactRelativeBias(relative_states, self.proj)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Also computes deferred
    loop messages inside the checkpointed layer frame when ``_message_input`` is supplied so fp32 messages are not
    retained across all looped passes. Set per layer call, so a gradient-checkpoint recompute sets it too."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        message_input = kwargs.pop("_message_input", None)
        loop_layer_idx = kwargs.pop("_loop_layer_idx", None)
        if message_input is not None:
            hidden_states, block_states, prev_block_states, prev_hidden_states = args
            messages = message_input(prev_block_states, prev_hidden_states, loop_layer_idx)
            args = (hidden_states, block_states, messages)
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    if getattr(position_ids, _NO_CROSSING_ATTR, False):
        return ()
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA without a KV cache or ``seq_idx``, runs the single-kernel fused BSHD Triton short convolution
    (supporting both single-document and packed-document rows); off CUDA or with a cache falls back cleanly."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and can_use_fused_short_conv(hidden_states, self.conv_kernel_size)
            and type(self.conv1d) is nn.Conv1d
            and not self.conv1d._forward_hooks
            and not self.conv1d._forward_pre_hooks
            and not hasattr(self.conv1d.weight, "_local_tensor")
        ):
            doc_pos = self.document_positions if taps else None
            return fused_short_conv(
                hidden_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                conv_mask=conv_mask,
                doc_positions=doc_pos,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a KV cache or ``seq_idx``, runs the single-kernel fused BSHD Triton dynamic short convolution
    (zero ``[B, S, KV, D, K]`` unfold materialization, supporting both single-doc and packed rows); otherwise falls
    back to the eager path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and can_use_fused_dynamic_short_conv(hidden_states, self.num_heads, self.conv_kernel_size)
            and not hasattr(self.static_weight, "_local_tensor")
        ):
            dynamic_weights = self.weight_proj(dynamic_input)
            doc_pos = self.document_positions if taps else None
            return fused_dynamic_short_conv(
                hidden_states,
                dynamic_weights,
                self.static_weight,
                self.num_heads,
                conv_mask=conv_mask,
                doc_positions=doc_pos,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _can_fuse_attention_projs(attn: nn.Module, relative_distance: torch.Tensor, cache) -> bool:
    if cache is not None:
        return False
    rpb = attn.relative_position_bias
    if not getattr(rpb, "emits_compact_logits", False):
        return False
    q_len, kv_len = relative_distance.shape[-2:]
    if q_len != kv_len or hasattr(rpb.proj, "_local_tensor"):
        return False
    for sub in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, rpb):
        if sub._forward_hooks or sub._forward_pre_hooks:
            return False
    return True


def _run_fused_attention_body(
    self,
    modeling,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    fused,
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    position_ids = kwargs["position_ids"]
    if len(fused) == 6:
        q_lin, gate_lin, rel_lin, sink_lin, k_lin, v_lin = fused
    else:
        q_lin, gate_lin, rel_lin, sink_lin = fused
        k_lin = fast_lora_linear(self.k_proj.linear, key_hidden_states)
        v_lin = fast_lora_linear(self.v_proj.linear, value_hidden_states)

    query_states = self.q_proj.norm(q_lin.view(*input_shape, -1, self.q_proj.head_dim), position_ids).transpose(1, 2)

    k_conv = self.k_proj.sconv(
        k_lin, key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    key_states = self.k_proj.norm(k_conv.view(*input_shape, -1, self.k_proj.head_dim)).transpose(1, 2)

    v_conv = self.v_proj.sconv(
        v_lin, value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    value_states = self.v_proj.norm(v_conv.view(*input_shape, -1, self.v_proj.head_dim)).transpose(1, 2)

    rpb = self.relative_position_bias
    rel_states = rpb.norm(rel_lin.view(*input_shape, rpb.num_heads, -1), position_ids)
    position_bias = CompactRelativeBias(rel_states, rpb.proj)
    sinks = sink_lin.transpose(1, 2).unsqueeze(-1)

    attention_interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        position_bias=position_bias,
        sinks=sinks,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = fast_lora_linear(self.o_proj.linear, sigmoid_gate_mul(attn_output, gate_lin))
    return attn_output, attn_weights


def _build_sliding_attention_forward(upstream, modeling):
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ):
        if _can_fuse_attention_projs(self, relative_distance, cache):
            k_in = hidden_states if key_hidden_states is None else key_hidden_states
            v_in = hidden_states if value_hidden_states is None else value_hidden_states
            fused = try_fused_attn_projs(self, hidden_states, include_kv=(k_in is hidden_states and v_in is hidden_states))
            if fused is not None:
                return _run_fused_attention_body(
                    self, modeling, hidden_states, k_in, v_in, attention_mask, conv_mask, cache_offset, fused, kwargs
                )
        return upstream(
            self,
            hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def _build_full_attention_forward(upstream, modeling):
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor,
        value_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        cache_offset: int = 0,
        **kwargs,
    ):
        if _can_fuse_attention_projs(self, relative_distance, cache):
            fused = try_fused_attn_projs(
                self,
                hidden_states,
                include_kv=(key_hidden_states is hidden_states and value_hidden_states is hidden_states),
            )
            if fused is not None:
                return _run_fused_attention_body(
                    self,
                    modeling,
                    hidden_states,
                    key_hidden_states,
                    value_hidden_states,
                    attention_mask,
                    conv_mask,
                    cache_offset,
                    fused,
                    kwargs,
                )
        return upstream(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_SLIDING_ATTN_PARAMETERS = (
    "self",
    "hidden_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "key_hidden_states",
    "value_hidden_states",
    "cache_offset",
    "kwargs",
)
_FULL_ATTN_PARAMETERS = (
    "self",
    "hidden_states",
    "key_hidden_states",
    "value_hidden_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
    "kwargs",
)
_SOFTCAP_CLASSES = (inkling2_modeling.Inkling2Softcap, inkling2_loop_modeling.Inkling2LoopSoftcap)
_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_COND_GEN_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)
_LOOP_TEXT_MODEL_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)


def _can_use_fused_softcap_head(
    model: nn.Module, logits_to_keep: int | torch.Tensor, kwargs: dict
) -> bool:
    """True when ``lm_head`` and ``logit_softcap`` are plain unwrapped modules with no hooks and standard CausalLM
    loss semantics, so the fused chunked kernel reproduces the unfused head loss and token metrics exactly."""
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    if kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("return_dict", None) is False or getattr(model.config, "use_return_dict", True) is False:
        return False
    if getattr(model, "loss_function", None) is not ForCausalLMLoss:
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head._forward_hooks or head._forward_pre_hooks:
        return False
    softcap_mod = getattr(model, "logit_softcap", None)
    if type(softcap_mod) not in _SOFTCAP_CLASSES or softcap_mod._forward_hooks or softcap_mod._forward_pre_hooks:
        return False
    return True


def _build_fused_causal_lm_forward(upstream, output_cls):
    """Wraps ``Inkling2*ForCausalLM.forward`` to honor ``skip_logits=True`` via chunked fused softcap linear-CE +
    exact token accuracy & Shannon entropy without materializing ``[B, S, V]`` fp32 logits."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if skip_logits:
            if labels is None and shift_labels is None:
                raise ValueError("skip_logits is True, but labels and shift_labels are None")
            if _can_use_fused_softcap_head(self, logits_to_keep, kwargs):
                backbone_kwargs = {
                    k: v
                    for k, v in kwargs.items()
                    if k
                    not in (
                        "shift_labels",
                        "num_items_in_batch",
                        "ignore_index",
                        "return_token_accuracy",
                        "use_token_scaling",
                    )
                }
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **backbone_kwargs,
                )
                loss, correct, entropy, tokens = fused_softcap_linear_ce(
                    outputs.last_hidden_state,
                    self.lm_head.weight,
                    labels if shift_labels is None else shift_labels,
                    bias=self.lm_head.bias,
                    softcap=self.logit_softcap.softcap,
                    ignore_index=kwargs.get("ignore_index", -100),
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    shift=(shift_labels is None),
                )
                result = output_cls(
                    loss=loss,
                    logits=None,
                    cache=outputs.cache,
                    hidden_states=outputs.hidden_states,
                    attentions=outputs.attentions,
                    router_logits=outputs.router_logits,
                )
                result._halo_token_metrics = (correct, entropy, tokens)
                result.token_accuracy = correct.to(torch.float32) / tokens.clamp(min=1).to(torch.float32)
                return result
        return upstream(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    return forward


def _build_fused_cond_gen_forward(upstream, output_cls):
    """Wraps ``Inkling2*ForConditionalGeneration.forward`` to honor ``skip_logits=True`` via chunked fused softcap
    linear-CE + exact token accuracy & Shannon entropy without materializing ``[B, S, V]`` fp32 logits."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if skip_logits:
            if labels is None and shift_labels is None:
                raise ValueError("skip_logits is True, but labels and shift_labels are None")
            if _can_use_fused_softcap_head(self, logits_to_keep, kwargs):
                backbone_kwargs = {
                    k: v
                    for k, v in kwargs.items()
                    if k
                    not in (
                        "shift_labels",
                        "num_items_in_batch",
                        "ignore_index",
                        "return_token_accuracy",
                        "use_token_scaling",
                    )
                }
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **backbone_kwargs,
                )
                loss, correct, entropy, tokens = fused_softcap_linear_ce(
                    outputs.last_hidden_state,
                    self.lm_head.weight,
                    labels if shift_labels is None else shift_labels,
                    bias=self.lm_head.bias,
                    softcap=self.logit_softcap.softcap,
                    ignore_index=kwargs.get("ignore_index", -100),
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    shift=(shift_labels is None),
                )
                result = output_cls(
                    loss=loss,
                    logits=None,
                    cache=outputs.cache,
                    hidden_states=outputs.hidden_states,
                    attentions=outputs.attentions,
                    image_outputs=outputs.image_outputs,
                    video_outputs=outputs.video_outputs,
                    router_logits=outputs.router_logits,
                )
                result._halo_token_metrics = (correct, entropy, tokens)
                result.token_accuracy = correct.to(torch.float32) / tokens.clamp(min=1).to(torch.float32)
                return result
        return upstream(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    return forward


def _selective_gc_skip_calls(model, inputs_embeds: torch.Tensor) -> frozenset[int]:
    """Compute a deterministic per-call set of effective layer indices (0..47) to run WITHOUT gradient checkpointing,
    bounded by a conservative fraction of total GPU VRAM.

    Pure function of ``(total_vram, param_bytes, num_tokens, layer_layout)`` so CUDA Graph warmup and capture see
    the exact same checkpointing schedule on every step. Prioritizes:
      1. ``full_attention`` calls (highest compute/byte ratio), non-message passes first;
      2. non-message sliding-window calls (pre-loop, pass 0, post-loop: no ``[B, S, 4, H]`` fp32 messages);
      3. looped message-passing sliding-window calls (passes 1..num_passes-1).
    """
    if not env_flag("HALO_INKLING2_SELECTIVE_GC", default=True):
        return frozenset()
    if not (model.training and torch.is_grad_enabled() and inputs_embeds.is_cuda):
        return frozenset()
    if not any(getattr(layer, "gradient_checkpointing", False) for layer in model.layers):
        return frozenset()
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "hidden_size", 2304) != 2304:
        return frozenset()

    num_tokens = int(inputs_embeds.shape[0] * inputs_embeds.shape[1])
    if num_tokens <= 0:
        return frozenset()

    device = inputs_embeds.device
    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    cache_key = (device.index, total_bytes, num_tokens)
    cached = getattr(model, "_halo_selective_gc_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]

    param_bytes = getattr(model, "_halo_param_bytes", None)
    if param_bytes is None:
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        model._halo_param_bytes = param_bytes

    # Empirically calibrated active-frame budget (H200/B200/B300 with grouped_mm + expandable_segments):
    # full-GC active working set scales linearly at ~560 KB/tok (87.3 GiB total at 65,536 tokens on 52.8 GiB model)
    # on top of param_bytes + ~8 GiB (optimizer/LoRA/allocator headroom). Cap planned allocation at 84% of device
    # VRAM (~117 GiB on 140 GiB H200, leaving ~22 GiB headroom) so 1k..32k uncheckpoint maximally and 64k fits cleanly.
    target_bytes = int(total_bytes * 0.84)
    fixed_bytes = int(param_bytes) + int(8 * (1024**3)) + num_tokens * 560_000
    avail_bytes = max(0, target_bytes - fixed_bytes)

    loop_start = model.config.loop_layer_index_start
    loop_end = model.config.loop_layer_index_end
    num_passes = model.config.loop_num_passes

    # Build ordered list of (call_idx, is_full_attn, has_messages) across all effective calls.
    calls: list[tuple[int, bool, bool]] = []
    idx = 0
    for layer in model.layers[:loop_start]:
        calls.append((idx, layer.attention_type == "full_attention", False))
        idx += 1
    for layer in model.layers[loop_start:loop_end]:
        calls.append((idx, layer.attention_type == "full_attention", False))
        idx += 1
    for _pass in range(1, num_passes):
        for layer in model.layers[loop_start:loop_end]:
            calls.append((idx, layer.attention_type == "full_attention", True))
            idx += 1
    for layer in model.layers[loop_end:]:
        calls.append((idx, layer.attention_type == "full_attention", False))
        idx += 1

    # Priority: (not is_full_attn, has_messages, call_idx)
    ranked = sorted(calls, key=lambda c: (0 if c[1] else 1, 1 if c[2] else 0, c[0]))
    non_msg_cost = num_tokens * 135_000
    msg_cost = num_tokens * 175_000
    used = 0
    skip_set: set[int] = set()
    for call_idx, _is_full, has_msg in ranked:
        cost = msg_cost if has_msg else non_msg_cost
        if used + cost <= avail_bytes:
            skip_set.add(call_idx)
            used += cost

    result = frozenset(skip_set)
    model._halo_selective_gc_cache = (cache_key, result)
    return result


@inkling2_loop_modeling.merge_with_config_defaults
@inkling2_loop_modeling.capture_outputs
@takes_legacy_cache_names
def _loop_text_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
):
    """``Inkling2LoopTextModel.forward`` with ``self.message_input`` moved inside each checkpointed looped decoder
    layer frame during gradient-checkpointed training so fp32 ``[B, S, 4, H]`` messages (~40.5 GiB at 4k x 12) are
    freed after every layer instead of held across all 24 looped calls."""
    import copy

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if use_cache and cache is None:
        cache = inkling2_loop_modeling.DynamicCache(config=self.config)

    if position_ids is None:
        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        position_ids = position_ids.unsqueeze(0)
        if past_seen_tokens == 0:
            setattr(position_ids, _RESTARTS_ATTR, False)
            setattr(position_ids, _NO_CROSSING_ATTR, True)

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": inkling2_loop_modeling.create_causal_mask(**mask_kwargs),
            "sliding_attention": inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs),
        }
    relative_distance_mapping = {
        "full_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }

    loop_start = self.config.loop_layer_index_start
    loop_end = self.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start

    if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    skip_gc_calls = _selective_gc_skip_calls(self, inputs_embeds)
    call_idx = 0

    def _call_layer(layer, *args, **call_kwargs):
        nonlocal call_idx
        ci = call_idx
        call_idx += 1
        if ci in skip_gc_calls and layer.gradient_checkpointing:
            layer.gradient_checkpointing = False
            try:
                return layer(*args, **call_kwargs)
            finally:
                layer.gradient_checkpointing = True
        return layer(*args, **call_kwargs)

    # Pre loop layers
    for decoder_layer in self.layers[:loop_start]:
        new_hidden_states = _call_layer(
            decoder_layer,
            hidden_states,
            block_states,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
    num_pre_loop_blocks = pre_loop_block_states.shape[-2]

    # First pass over loop layers
    for decoder_layer in self.layers[loop_start:loop_end]:
        new_hidden_states = _call_layer(
            decoder_layer,
            hidden_states,
            block_states,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    # Remaining passes restart from the pre loop states and receive messages from the previous pass
    grad_on = torch.is_grad_enabled()
    for loop_idx in range(1, self.config.loop_num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

        cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
            will_gc = decoder_layer.gradient_checkpointing and (call_idx not in skip_gc_calls)
            if will_gc and decoder_layer.training and grad_on:
                new_hidden_states = _call_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    previous_block_states,
                    previous_hidden_states,
                    _message_input=self.message_input,
                    _loop_layer_idx=loop_layer_idx,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    cache_offset=cache_offset,
                    position_ids=position_ids,
                    **kwargs,
                )
            else:
                messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                new_hidden_states = _call_layer(
                    decoder_layer,
                    hidden_states,
                    block_states,
                    messages,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    cache_offset=cache_offset,
                    position_ids=position_ids,
                    **kwargs,
                )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

    # Post loop layers
    for decoder_layer in self.layers[loop_end:]:
        new_hidden_states = _call_layer(
            decoder_layer,
            hidden_states,
            block_states,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    hidden_states = self.final_input(block_states, hidden_states)[0]
    hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)
    return inkling2_loop_modeling.MoeModelOutputWithPast(
        last_hidden_state=hidden_states,
        cache=cache,
    )


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(cls("RMSNorm").forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(cls("L2Clip").forward, ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        cls("ScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("LogScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        cls("QueryProjection").forward,
        ("self", "hidden_states", "position_ids"),
        "_query_projection_forward",
    )
    verify_upstream_parameters(
        cls("KeyValueProjection").forward,
        ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
        "_kv_projection_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward)
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward)
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
    patch_layer_forward(cls("QueryProjection"), _query_projection_forward)
    patch_layer_forward(cls("KeyValueProjection"), _kv_projection_forward)
    sliding_attn = cls("SlidingAttention")
    if not getattr(sliding_attn, "_halo_fused_attn_projs", False):
        verify_upstream_parameters(sliding_attn.forward, _SLIDING_ATTN_PARAMETERS, "_build_sliding_attention_forward")
        patch_layer_forward(sliding_attn, _build_sliding_attention_forward(sliding_attn.forward, modeling))
        sliding_attn._halo_fused_attn_projs = True
    full_attn = cls("FullAttention")
    if not getattr(full_attn, "_halo_fused_attn_projs", False):
        verify_upstream_parameters(full_attn.forward, _FULL_ATTN_PARAMETERS, "_build_full_attention_forward")
        patch_layer_forward(full_attn, _build_full_attention_forward(full_attn.forward, modeling))
        full_attn._halo_fused_attn_projs = True
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    causal_lm = cls("ForCausalLM")
    cond_gen = cls("ForConditionalGeneration")
    output_cls = cls("CausalLMOutputWithPast")
    if not getattr(causal_lm, "_halo_fused_head_skip_logits", False):
        verify_upstream_parameters(causal_lm.forward, _CAUSAL_LM_PARAMETERS, "_build_fused_causal_lm_forward")
        patch_layer_forward(causal_lm, _build_fused_causal_lm_forward(causal_lm.forward, output_cls))
        causal_lm._halo_fused_head_skip_logits = True
    if not getattr(cond_gen, "_halo_fused_head_skip_logits", False):
        verify_upstream_parameters(cond_gen.forward, _COND_GEN_PARAMETERS, "_build_fused_cond_gen_forward")
        patch_layer_forward(cond_gen, _build_fused_cond_gen_forward(cond_gen.forward, output_cls))
        cond_gen._halo_fused_head_skip_logits = True


_BLOCK_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
)
_KV_PROJ_CLASSES = (
    inkling2_modeling.Inkling2KeyValueProjection,
    inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
)
_L2_CLIP_CLASSES = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIP_CLASSES = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
_LOG_SCALED_L2_CLIP_CLASSES = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_GATED_O_PROJ_CLASSES = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYN_SHORT_CONV_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)
_ROUTER_CLASSES = (
    inkling2_modeling.Inkling2TopKRouter,
    inkling2_loop_modeling.Inkling2LoopTopKRouter,
)


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile the Triton attention-residual, L2-clip, output-gate, message-gate, short-conv, router, and head
    binaries the Inkling 2 / Mini modules of ``model`` run on CUDA, so no step compiles mid-run. Rank-local;
    no-op off CUDA or on other families."""
    if not torch.cuda.is_available():
        return
    devices: dict[torch.device, dict] = {}

    def bucket(device: torch.device) -> dict:
        return devices.setdefault(
            device,
            {
                "run_dtypes": set(),
                "ar_queries": set(),
                "l2": set(),
                "gate": set(),
                "msg": set(),
                "msg_up": set(),
                "short_conv": set(),
                "dyn_conv": set(),
                "router": set(),
                "head_softcaps": set(),
                "head_dtypes": set(),
            },
        )

    for module in model.modules():
        if isinstance(module, _GATED_O_PROJ_CLASSES):
            dev = module.linear.weight.device
            if dev.type == "cuda":
                b = bucket(dev)
                run_dt = module.linear.weight.dtype
                b["run_dtypes"].add(run_dt)
                b["gate"].add((run_dt, module.gate_proj.weight.dtype))
        elif isinstance(module, _BLOCK_RESIDUAL_CLASSES):
            dev = module.query.device
            if dev.type == "cuda":
                num_q = 1 if module.query.ndim == 1 else module.query.shape[0]
                bucket(dev)["ar_queries"].add((module.query.dtype, num_q))
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
            dev = module.query.device
            if dev.type == "cuda":
                bucket(dev)["ar_queries"].add((module.query.dtype, module.query.shape[1]))
        elif isinstance(module, _KV_PROJ_CLASSES) and isinstance(module.norm, _L2_CLIP_CLASSES):
            dev = module.linear.weight.device
            if dev.type == "cuda":
                b = bucket(dev)
                b["run_dtypes"].add(module.linear.weight.dtype)
                b["l2"].add((module.linear.weight.dtype, None, module.head_dim, False))
        elif isinstance(module, _SCALED_L2_CLIP_CLASSES):
            dev = module.scale.device
            if dev.type == "cuda":
                bucket(dev)["l2"].add((module.scale.dtype, module.scale.dtype, module.scale.shape[1], False))
        elif isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES):
            dev = module.scale.device
            if dev.type == "cuda":
                bucket(dev)["l2"].add((module.scale.dtype, module.scale.dtype, module.scale.shape[1], True))
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            dev = module.down_proj.weight.device
            if dev.type == "cuda":
                b = bucket(dev)
                down_dt = module.down_proj.weight.dtype
                fg_dt = module.forget_gate_proj.weight.dtype
                mg_dt = module.message_gate_proj.weight.dtype
                rank = module.down_proj.weight.shape[0]
                b["run_dtypes"].add(down_dt)
                b["msg"].add((down_dt, fg_dt, mg_dt))
                # FSDP2 mixed precision casts fp32-pinned gate projections to the run dtype on forward.
                b["msg"].add((down_dt, down_dt, down_dt))
                b["msg_up"].add((down_dt, fg_dt, mg_dt, rank))
        elif isinstance(module, _SHORT_CONV_CLASSES):
            dev = module.conv1d.weight.device
            if dev.type == "cuda":
                b = bucket(dev)
                b["short_conv"].add((module.conv1d.weight.dtype, module.conv_kernel_size, module.conv1d.bias is not None))
        elif isinstance(module, _DYN_SHORT_CONV_CLASSES):
            dev = module.static_weight.device
            if dev.type == "cuda":
                b = bucket(dev)
                hidden_sz = module.static_weight.shape[1]
                head_dim = hidden_sz // module.num_heads
                b["dyn_conv"].add(
                    (
                        module.weight_proj.weight.dtype,
                        module.static_weight.dtype,
                        module.num_heads,
                        head_dim,
                        module.conv_kernel_size,
                    )
                )
        elif isinstance(module, _ROUTER_CLASSES):
            dev = module.weight.device
            if dev.type == "cuda":
                bucket(dev)["router"].add((module.num_experts, module.top_k, True, True))
        elif getattr(module, "_halo_fused_head_skip_logits", False):
            head = getattr(module, "lm_head", None)
            softcap_mod = getattr(module, "logit_softcap", None)
            if isinstance(head, nn.Linear) and head.weight.device.type == "cuda":
                b = bucket(head.weight.device)
                b["head_dtypes"].add(head.weight.dtype)
                b["head_softcaps"].add(getattr(softcap_mod, "softcap", None))

    for device, info in sorted(devices.items(), key=lambda item: str(item[0])):
        run_dtypes = info["run_dtypes"] or {q_dt for q_dt, _ in info["ar_queries"]}
        ar_specs: set[tuple[torch.dtype, torch.dtype, torch.dtype, int]] = set()
        for q_dtype, num_q in info["ar_queries"]:
            for run_dt in run_dtypes:
                # Attention inputs hand bf16/run_dt partial states; MLP inputs hand fp32 partial states.
                for partial_dt in (run_dt, torch.float32):
                    ar_specs.add((run_dt, partial_dt, q_dtype, num_q))
                    ar_specs.add((run_dt, partial_dt, run_dt, num_q))
        l2_specs = set(info["l2"])
        for _x_dt, scale_dt, head_dim, has_log in list(info["l2"]):
            if scale_dt is not None:
                for run_dt in run_dtypes:
                    l2_specs.add((run_dt, scale_dt, head_dim, has_log))
                    l2_specs.add((run_dt, run_dt, head_dim, has_log))
        if ar_specs:
            warm_attention_residual_kernels(device, ar_specs)
        if l2_specs or info["gate"] or info["msg"] or info["msg_up"]:
            warm_inkling2_norm_kernels(
                device,
                l2_specs=l2_specs,
                gate_specs=info["gate"],
                message_gate_specs=info["msg"],
                message_gate_up_specs=info["msg_up"],
            )
        if info["short_conv"] or info["dyn_conv"]:
            short_specs = {
                (run_dt, w_dt, k, has_bias)
                for w_dt, k, has_bias in info["short_conv"]
                for run_dt in run_dtypes
            }
            dyn_specs = {
                (run_dt, dyn_dt, sw_dt, nh, hd, k)
                for dyn_dt, sw_dt, nh, hd, k in info["dyn_conv"]
                for run_dt in run_dtypes
            }
            warm_inkling2_conv_kernels(device, short_specs=short_specs, dyn_specs=dyn_specs)
        if info["router"]:
            warm_inkling2_router_kernels(device, info["router"])
        if info["head_dtypes"]:
            warm_softcap_linear_ce_kernels(
                device,
                dtypes=info["head_dtypes"] | run_dtypes,
                softcaps=info["head_softcaps"] or (30.0,),
            )


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if loop_text_model.forward is not _loop_text_model_forward:
        verify_upstream_parameters(loop_text_model.forward, _LOOP_TEXT_MODEL_PARAMETERS, "_loop_text_model_forward")
        patch_layer_forward(loop_text_model, _loop_text_model_forward)
    register_kernel_warmup(warm_inkling2_kernels)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
