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

from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from halo.kernels.inkling2_attention import CompactRelativeBias
from halo.kernels.inkling2_norms import (
    dual_rms_norm_cat,
    l2_clip,
    message_gate_blend,
    sigmoid_gate_mul,
    warm_inkling2_norm_kernels,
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
    return self.linear(sigmoid_gate_mul(attn_output, self.gate_proj(hidden_states)))


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its unweighted-RMS-normalized block states plus partial block in one fused
    Triton pass (or fp32 eager reference off CUDA), with no ``torch.cat`` or ``[N, K, H]`` fp32 staging."""
    eps = getattr(self.norm, "eps", 1e-6)
    return attention_residual(block_states, partial_block_states, self.query, eps=eps).unbind(-2)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Keeps the three linear projections through their
    own calls (for FSDP2 unshard hooks and PEFT adapters) while fusing the dual RMSNorm+concat and tanh blend."""
    eps = getattr(self.norm, "eps", 1e-6)
    gate_in = dual_rms_norm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
    gate_hidden = self.down_proj(gate_in)
    fg_dtype = self.forget_gate_proj.weight.dtype
    mg_dtype = self.message_gate_proj.weight.dtype
    fg_in = gate_hidden if gate_hidden.dtype == fg_dtype else gate_hidden.to(fg_dtype)
    mg_in = (
        fg_in if mg_dtype == fg_dtype else (gate_hidden if gate_hidden.dtype == mg_dtype else gate_hidden.to(mg_dtype))
    )
    return message_gate_blend(hidden_states, message, self.forget_gate_proj(fg_in), self.message_gate_proj(mg_in))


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
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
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
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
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


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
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

    # Pre loop layers
    for decoder_layer in self.layers[:loop_start]:
        new_hidden_states = decoder_layer(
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
        new_hidden_states = decoder_layer(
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
            if decoder_layer.gradient_checkpointing and decoder_layer.training and grad_on:
                new_hidden_states = decoder_layer(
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
                new_hidden_states = decoder_layer(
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
        new_hidden_states = decoder_layer(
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
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward)
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward)
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward)
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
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


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile the Triton attention-residual, L2-clip, output-gate and message-gate binaries the Inkling 2 / Mini
    modules of ``model`` run on CUDA, so no step compiles mid-run. Rank-local; no-op off CUDA or on other families."""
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
                b["run_dtypes"].add(down_dt)
                b["msg"].add((down_dt, module.forget_gate_proj.weight.dtype, module.message_gate_proj.weight.dtype))
                # FSDP2 mixed precision casts fp32-pinned gate projections to the run dtype on forward.
                b["msg"].add((down_dt, down_dt, down_dt))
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
        if l2_specs or info["gate"] or info["msg"]:
            warm_inkling2_norm_kernels(
                device, l2_specs=l2_specs, gate_specs=info["gate"], message_gate_specs=info["msg"]
            )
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
