"""GPT-OSS optimized forwards: active-token compacted chunked linear-CE head, direct BSHD half-width RoPE and
FlashAttention (dense + varlen), neutralized-sink skip, fused residual-RMSNorm, fused top-k softmax router, and
single-pass auxiliary load-balancing loss."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.integrations.flash_attention import _use_top_left_mask
from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.gpt_oss import modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_ops import (
    fused_gptoss_rope_bshd,
    fused_load_balancing_loss,
    fused_residual_rms_norm_gemma,
    fused_topk_softmax,
    warm_gpt_oss_op_kernels,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, warm_softcap_linear_ce_kernels
from halo.models.attention.gpt_oss_sinks import neutralized_sink_floor
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FLASH_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_flash_attn_cache: dict[str, tuple[object, object, object]] = {}
_PATCHED = False

# Kept for parity tests.
UPSTREAM_ATTENTION_FORWARD = gpt_oss_modeling.GptOssAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = gpt_oss_modeling.GptOssDecoderLayer.forward
UPSTREAM_ROUTER_FORWARD = gpt_oss_modeling.GptOssTopKRouter.forward
UPSTREAM_LOAD_BALANCING_LOSS = gpt_oss_modeling.load_balancing_loss_func
UPSTREAM_MODEL_FORWARD = gpt_oss_modeling.GptOssModel.forward
UPSTREAM_CAUSAL_LM_FORWARD = gpt_oss_modeling.GptOssForCausalLM.forward


def is_neutralized_sinks(attn: nn.Module) -> bool:
    """True when ``attn.sinks`` is absent or frozen at/below the neutralized dtype-min floor (exact softmax no-op)."""
    sinks = getattr(attn, "sinks", None)
    if sinks is None:
        return True
    if not isinstance(sinks, torch.Tensor) or sinks.requires_grad:
        return False
    version = sinks._version
    cached = getattr(attn, "_halo_sinks_neutralized_state", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    if getattr(attn, "_halo_sinks_neutralized", False) and cached is None:
        attn._halo_sinks_neutralized_state = (version, True)
        return True
    if hasattr(sinks, "_local_tensor"):
        return False
    if sinks.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    neutralized = bool((sinks.detach() <= neutralized_sink_floor(sinks)).all())
    attn._halo_sinks_neutralized_state = (version, neutralized)
    return neutralized


def effective_gpt_oss_sinks(attn: nn.Module) -> torch.Tensor | None:
    """Return ``attn.sinks`` if live, else ``None`` to skip the sink epilogue safely."""
    return None if is_neutralized_sinks(attn) else attn.sinks


def _is_plain_unhooked_norm(mod: nn.Module) -> bool:
    return (
        not hasattr(mod, "casting_mode")
        and type(mod).__name__ != "LigerRMSNorm"
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and hasattr(mod, "weight")
        and isinstance(mod.weight, torch.Tensor)
        and not hasattr(mod.weight, "_local_tensor")
        and hasattr(mod, "variance_epsilon")
    )


def _can_use_fused_lm_head(model: nn.Module) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        type(head) is nn.Linear
        and not head._forward_hooks
        and not head._forward_pre_hooks
        and not hasattr(head.weight, "_local_tensor")
        and (head.bias is None or not hasattr(head.bias, "_local_tensor"))
    )


def _get_flash_fns(impl: str):
    cached = _flash_attn_cache.get(impl)
    if cached is None:
        (flash_fn, flash_varlen_fn, *_), (process_flash_kwargs_fn, _) = lazy_import_flash_attention(impl)
        cached = (flash_fn, flash_varlen_fn, process_flash_kwargs_fn)
        _flash_attn_cache[impl] = cached
    return cached


def _try_direct_bshd_flash(
    self,
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values,
    dropout: float,
    sinks: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Run FlashAttention directly on BSHD tensors (dense or pre-packed varlen), skipping BHSD<->BSHD transposes."""
    impl = self.config._attn_implementation
    if (
        past_key_values is not None
        or attention_mask is not None
        or dropout != 0.0
        or kwargs.get("output_attentions", False)
        or kwargs.get("block_table") is not None
        or impl not in _FLASH_ATTN_IMPLS
        or not q_bshd.is_cuda
        or q_bshd.dtype not in (torch.bfloat16, torch.float16)
        or k_bshd.dtype != q_bshd.dtype
        or v_bshd.dtype != q_bshd.dtype
    ):
        return None

    batch, seq_len = q_bshd.shape[:2]
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    mq = kwargs.get("max_length_q")
    mk = kwargs.get("max_length_k")
    has_varlen = any(x is not None for x in (cu_q, cu_k, mq, mk))

    flash_fn, flash_varlen_fn, process_flash_kwargs_fn = _get_flash_fns(impl)

    if has_varlen:
        if not (
            batch == 1
            and cu_q is not None
            and cu_k is not None
            and isinstance(mq, int)
            and isinstance(mk, int)
        ):
            return None
        is_single_doc = cu_q.numel() == 2 and cu_k.numel() == 2 and mq == seq_len and mk == seq_len
        if not is_single_doc and flash_varlen_fn is None:
            return None
    else:
        # At batch==1 without cu_seq_lens, position_ids might encode a packed sequence; require batch > 1 or unpacked hint.
        if batch <= 1 and not kwargs.get("_halo_unpacked_flash", False):
            return None
        is_single_doc = True

    flash_kwargs = process_flash_kwargs_fn(
        query_length=mq if has_varlen else seq_len,
        key_length=mk if has_varlen else seq_len,
        is_causal=self.is_causal,
        dropout=0.0,
        softmax_scale=self.scaling,
        sliding_window=self.sliding_window,
        use_top_left_mask=_use_top_left_mask,
        softcap=None,
        s_aux=sinks,
    )
    if sinks is not None and "s_aux" not in flash_kwargs and "learnable_sink" not in flash_kwargs:
        return None

    if not v_bshd.is_contiguous():
        v_bshd = v_bshd.contiguous()

    if has_varlen and not is_single_doc:
        out = flash_varlen_fn(
            q_bshd[0],
            k_bshd[0],
            v_bshd[0],
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=mq,
            max_seqlen_k=mk,
            **flash_kwargs,
        )
        attn_out = out[0] if isinstance(out, tuple) else out
        return attn_out.unsqueeze(0)

    out = flash_fn(q_bshd, k_bshd, v_bshd, **flash_kwargs)
    return out[0] if isinstance(out, tuple) else out


def _gpt_oss_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_bshd = self.q_proj(hidden_states).view(hidden_shape)
    k_bshd = self.k_proj(hidden_states).view(hidden_shape)
    v_bshd = self.v_proj(hidden_states).view(hidden_shape)

    cos, sin = position_embeddings
    q_bshd, k_bshd = fused_gptoss_rope_bshd(q_bshd, k_bshd, cos, sin)

    sinks = effective_gpt_oss_sinks(self)
    dropout = 0.0 if not self.training else self.attention_dropout

    attn_output = _try_direct_bshd_flash(
        self, q_bshd, k_bshd, v_bshd, attention_mask, past_key_values, dropout, sinks, kwargs
    )
    if attn_output is not None:
        attn_weights = None
    else:
        fallback_kwargs = {k: v for k, v in kwargs.items() if k != "_halo_unpacked_flash"}
        query_states = q_bshd.transpose(1, 2)
        key_states = k_bshd.transpose(1, 2)
        value_states = v_bshd.transpose(1, 2)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        attention_interface = gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, gpt_oss_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            s_aux=sinks,
            **fallback_kwargs,
        )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _gpt_oss_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )

    if hidden_states.is_cuda and _is_plain_unhooked_norm(self.post_attention_layernorm):
        residual, hidden_states = fused_residual_rms_norm_gemma(
            residual,
            hidden_states,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
        )
    else:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

    hidden_states, _ = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def _gpt_oss_router_forward(self, hidden_states: torch.Tensor):
    router_logits = F.linear(hidden_states, self.weight, self.bias)
    router_scores, router_indices = fused_topk_softmax(router_logits, self.top_k)
    return router_logits, router_scores, router_indices


@functools.wraps(UPSTREAM_MODEL_FORWARD)
def _gpt_oss_model_forward(self, *args, position_ids=None, **kwargs):
    if "_halo_unpacked_flash" not in kwargs and kwargs.get("cu_seq_lens_q") is None:
        if position_ids is None or position_ids.shape[0] > 1:
            kwargs["_halo_unpacked_flash"] = True
        elif not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            kwargs["_halo_unpacked_flash"] = not positions_restart(position_ids)
    return UPSTREAM_MODEL_FORWARD(self, *args, position_ids=position_ids, **kwargs)


@gpt_oss_modeling.can_return_tuple
def _gpt_oss_causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values=None,
    inputs_embeds: torch.FloatTensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    output_router_logits: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs,
) -> MoeCausalLMOutputWithPast:
    skip_logits = bool(kwargs.pop("skip_logits", False))
    return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
    use_token_scaling = bool(kwargs.pop("use_token_scaling", False))

    use_fused = (
        skip_logits
        and labels is not None
        and not use_token_scaling
        and kwargs.get("return_dict", None) is not False
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and past_key_values is None
        and _can_use_fused_lm_head(self)
    )
    if not use_fused:
        return UPSTREAM_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    output_router_logits = (
        output_router_logits if output_router_logits is not None else self.config.output_router_logits
    )
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_router_logits=output_router_logits,
        **kwargs,
    )
    hidden_states = outputs.last_hidden_state
    loss, correct_sum, entropy_sum, token_count = fused_softcap_linear_ce(
        hidden_states,
        self.lm_head.weight,
        labels,
        bias=self.lm_head.bias,
        logit_scale=None,
        softcap=None,
        num_items_in_batch=num_items_in_batch,
        shift=True,
    )

    aux_loss = None
    if output_router_logits:
        aux_loss = fused_load_balancing_loss(
            outputs.router_logits,
            self.num_experts,
            self.num_experts_per_tok,
            attention_mask,
        )
        if isinstance(aux_loss, torch.Tensor):
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

    result = MoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=None,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
    )
    result._halo_token_metrics = (correct_sum, entropy_sum, token_count)
    if return_token_accuracy:
        result.token_accuracy = correct_sum.float() / token_count.clamp(min=1).float()
    return result


def _warm_gpt_oss_model_kernels(model: nn.Module) -> None:
    config = getattr(model, "config", None)
    if config is None or not model_type_matches(config, "gpt_oss"):
        return
    param = next((p for p in model.parameters() if p.is_floating_point()), None)
    if param is None or param.device.type != "cuda":
        return
    device, dtype = param.device, param.dtype
    hidden_size = int(getattr(config, "hidden_size", 2880))
    num_q_heads = int(getattr(config, "num_attention_heads", 64))
    num_kv_heads = int(getattr(config, "num_key_value_heads", 8))
    head_dim = int(getattr(config, "head_dim", hidden_size // num_q_heads))
    num_experts = int(getattr(config, "num_local_experts", 32))
    top_k = int(getattr(config, "num_experts_per_tok", 4))
    warm_gpt_oss_op_kernels(
        device,
        hidden_size=hidden_size,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        num_experts=num_experts,
        top_k=top_k,
        dtypes=(dtype,),
        router_dtypes=(dtype, torch.float32),
    )
    warm_softcap_linear_ce_kernels(device, dtypes=(dtype,), logit_scale=None, softcaps=(None,))


def apply_gpt_oss_patches() -> None:
    """Install GPT-OSS block, router, aux-loss, and active-token linear-CE patches (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    gpt_oss_modeling.GptOssAttention.forward = _gpt_oss_attention_forward
    patch_layer_forward(gpt_oss_modeling.GptOssDecoderLayer, _gpt_oss_decoder_layer_forward)
    gpt_oss_modeling.GptOssTopKRouter.forward = _gpt_oss_router_forward
    gpt_oss_modeling.load_balancing_loss_func = fused_load_balancing_loss
    gpt_oss_modeling.GptOssModel.forward = _gpt_oss_model_forward
    gpt_oss_modeling.GptOssForCausalLM.forward = _gpt_oss_causal_lm_forward
    gpt_oss_modeling.GptOssForCausalLM._halo_fused_head_skip_logits = True
    register_kernel_warmup(_warm_gpt_oss_model_kernels)
    _PATCHED = True
    if is_global_main_process():
        logger.info(
            "Applied GPT-OSS fast-path patches (active-token linear-CE, direct BSHD RoPE/Flash, "
            "neutralized-sink skip, fused residual-RMSNorm, fused router & aux-loss)"
        )
