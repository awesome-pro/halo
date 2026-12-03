"""Muse Glimmer's optimized forwards: fused chunked scaled-softcap linear-CE head, Triton block kernels,
fast horizontal LoRA fusion, direct BSHD FlashAttention, graph-safe placeholder masking, and lazy vision offload."""

from __future__ import annotations

import dataclasses
import functools
import logging

import torch
import torch.nn as nn
from transformers.integrations.flash_attention import _use_top_left_mask
from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse_modeling

from halo.kernels.fast_lora import (
    fast_lora_linear,
    pack_muse_glimmer_lora_weights,
    try_fused_muse_gate_up_lora,
    try_fused_muse_qkvg_lora,
)
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.muse_glimmer_ops import (
    centered_rms_norm,
    fused_post_norm_residual_add,
    fused_qk_norm_rope_bshd,
    fused_sandwich_norm_residual,
    rms_norm,
    sigmoid_gate_mul,
    warm_muse_glimmer_op_kernels,
)
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce, warm_softcap_linear_ce_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FLASH_ATTN_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})
_FLASH_ATTN_CACHE: dict[str, tuple[object, object]] = {}
_VISION_SUBMODULE_NAMES = ("vision_tower", "vision_adapter", "vision_projection")

# Kept for parity tests.
UPSTREAM_RMS_NORM_FORWARD = muse_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_NORM_FORWARD = muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = muse_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_ATTENTION_FORWARD = muse_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = muse_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_MODEL_FORWARD = muse_modeling.MuseGlimmerModel.forward
UPSTREAM_GET_IMAGE_FEATURES = muse_modeling.MuseGlimmerModel.get_image_features
UPSTREAM_COND_GEN_FORWARD = muse_modeling.MuseGlimmerForConditionalGeneration.forward


def _is_plain_unhooked_norm(mod: nn.Module) -> bool:
    return (
        not mod._forward_hooks
        and not mod._forward_pre_hooks
        and hasattr(mod, "weight")
        and isinstance(mod.weight, torch.Tensor)
        and not hasattr(mod.weight, "_local_tensor")
    )


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight if self.with_scale else None
    if weight is not None and hasattr(weight, "_local_tensor"):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return rms_norm(hidden_states, weight, self.eps, offset=0.0)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if hasattr(self.weight, "_local_tensor"):
        return UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return centered_rms_norm(x, self.weight, self.eps)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    silu_ok = getattr(self, "_halo_is_silu", None)
    if silu_ok is None:
        silu_ok = is_silu_activation(self.act_fn)
        self._halo_is_silu = silu_ok
    if not silu_ok:
        return UPSTREAM_MLP_FORWARD(self, x)
    if x.is_cuda:
        packed_gu = try_fused_muse_gate_up_lora(self, x)
        if packed_gu is not None:
            return fast_lora_linear(self.down_proj, GluCombine.silu().packed(packed_gu))
        gate = fast_lora_linear(self.gate_proj, x)
        up = fast_lora_linear(self.up_proj, x)
        return fast_lora_linear(self.down_proj, GluCombine.silu()(gate, up))
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _can_run_direct_bshd_flash(
    self,
    q_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    dropout: float,
    unpacked_hint: bool,
    kwargs: dict,
) -> bool:
    if (
        cache is not None
        or attention_mask is not None
        or dropout != 0.0
        or kwargs.get("output_attentions", False)
        or kwargs.get("block_table") is not None
        or self.config._attn_implementation not in _FLASH_ATTN_IMPLS
        or not q_bshd.is_cuda
        or q_bshd.dtype not in (torch.bfloat16, torch.float16)
        or v_bshd.dtype != q_bshd.dtype
    ):
        return False
    batch, seq_len = q_bshd.shape[:2]
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    mq = kwargs.get("max_length_q")
    mk = kwargs.get("max_length_k")
    has_varlen = any(x is not None for x in (cu_q, cu_k, mq, mk))
    if has_varlen:
        # Halo's collator emits a 2-element cu_seq_lens=[0, S] for single-document batch=1 rows so transformers'
        # flash path skips _is_packed_sequence. Run dense flash_attn_func directly on that single unpadded document.
        return (
            batch == 1
            and cu_q is not None
            and cu_k is not None
            and cu_q.numel() == 2
            and cu_k.numel() == 2
            and isinstance(mq, int)
            and isinstance(mk, int)
            and mq == seq_len
            and mk == seq_len
        )
    return batch > 1 or unpacked_hint


def _build_attention_forward(upstream, cache_name: str):
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        unpacked_hint = bool(kwargs.pop("_halo_unpacked_flash", False))
        if not hidden_states.is_cuda or cache is not None:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                **{cache_name: cache},
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        fused_qkvg = try_fused_muse_qkvg_lora(self, hidden_states)
        if fused_qkvg is not None:
            q_lin, k_lin, v_lin, gate_lin = fused_qkvg
        else:
            q_lin = fast_lora_linear(self.q_proj, hidden_states)
            k_lin = fast_lora_linear(self.k_proj, hidden_states)
            v_lin = fast_lora_linear(self.v_proj, hidden_states)
            gate_lin = None

        q_bshd = q_lin.view(hidden_shape)
        k_bshd = k_lin.view(hidden_shape)
        v_bshd = v_lin.view(hidden_shape)

        cos = position_embeddings[0] if position_embeddings is not None else None
        sin = position_embeddings[1] if position_embeddings is not None else None

        qk_norm_plain = (
            type(self.qk_norm) is muse_modeling.MuseGlimmerRMSNorm
            and not self.qk_norm.with_scale
            and not self.qk_norm._forward_hooks
            and not self.qk_norm._forward_pre_hooks
        )
        if qk_norm_plain:
            q_bshd, k_bshd = fused_qk_norm_rope_bshd(
                q_bshd, k_bshd, cos, sin, self.qk_scale_factor, self.qk_norm.eps
            )
            dropout = self.attention_dropout if self.training else 0.0
            if _can_run_direct_bshd_flash(
                self, q_bshd, v_bshd, attention_mask, cache, dropout, unpacked_hint, kwargs
            ):
                if not v_bshd.is_contiguous():
                    v_bshd = v_bshd.contiguous()
                impl = self.config._attn_implementation
                cached_flash = _FLASH_ATTN_CACHE.get(impl)
                if cached_flash is None:
                    (flash_fn, *_), (process_flash_kwargs_fn, _) = lazy_import_flash_attention(impl)
                    cached_flash = (flash_fn, process_flash_kwargs_fn)
                    _FLASH_ATTN_CACHE[impl] = cached_flash
                else:
                    flash_fn, process_flash_kwargs_fn = cached_flash
                seq_len = q_bshd.shape[1]
                flash_kwargs = process_flash_kwargs_fn(
                    query_length=seq_len,
                    key_length=seq_len,
                    is_causal=self.is_causal,
                    dropout=0.0,
                    softmax_scale=self.scaling,
                    sliding_window=self.sliding_window,
                    use_top_left_mask=_use_top_left_mask,
                    softcap=None,
                )
                out = flash_fn(q_bshd, k_bshd, v_bshd, **flash_kwargs)
                attn_output = out[0] if isinstance(out, tuple) else out
                attn_weights = None
            else:
                attention_interface = muse_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation, muse_modeling.eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self,
                    q_bshd.transpose(1, 2),
                    k_bshd.transpose(1, 2),
                    v_bshd.transpose(1, 2),
                    attention_mask,
                    dropout=dropout,
                    scaling=self.scaling,
                    sliding_window=self.sliding_window,
                    **kwargs,
                )
        else:
            query_states = self.qk_norm(q_bshd.transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k_bshd.transpose(1, 2))
            value_states = v_bshd.transpose(1, 2)
            if position_embeddings is not None:
                query_states, key_states = muse_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            attention_interface = muse_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, muse_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        attn_flat = attn_output.reshape(*input_shape, -1)
        gate = gate_lin if gate_lin is not None else self.gate_proj(hidden_states)
        gated = sigmoid_gate_mul(attn_flat, gate)
        return fast_lora_linear(self.o_proj, gated), attn_weights

    return forward


def _build_decoder_layer_forward(cache_name: str):
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **{cache_name: cache},
            **kwargs,
        )

        if (
            hidden_states.is_cuda
            and _is_plain_unhooked_norm(self.post_attention_layernorm)
            and _is_plain_unhooked_norm(self.pre_feedforward_layernorm)
        ):
            residual, hidden_states = fused_sandwich_norm_residual(
                residual,
                hidden_states,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm.eps,
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.pre_feedforward_layernorm(hidden_states)

        hidden_states = self.mlp(hidden_states)

        if hidden_states.is_cuda and _is_plain_unhooked_norm(self.post_feedforward_layernorm):
            hidden_states = fused_post_norm_residual_add(
                residual,
                hidden_states,
                self.post_feedforward_layernorm.weight,
                self.post_feedforward_layernorm.eps,
            )
        else:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = residual + hidden_states
        return hidden_states

    return forward


# ---------------------------------------------------------------------------
# Lazy CPU offload of unused frozen vision tower + on-demand GPU restore
# ---------------------------------------------------------------------------


def _vision_submodules(muse_model: nn.Module) -> tuple[nn.Module, ...]:
    return tuple(getattr(muse_model, name) for name in _VISION_SUBMODULE_NAMES if hasattr(muse_model, name))


def _can_offload_vision_modules(muse_model: nn.Module) -> torch.device | None:
    """Return the CUDA device holding ``muse_model``'s vision submodules if all are frozen, unsharded, and on CUDA."""
    if getattr(muse_model, "_halo_vision_used", False):
        return None
    mods = _vision_submodules(muse_model)
    if not mods:
        return None
    cuda_device: torch.device | None = None
    for mod in mods:
        if hasattr(mod, "_fsdp_state"):
            return None
        for p in mod.parameters():
            if p.requires_grad or hasattr(p, "_local_tensor"):
                return None
            if p.device.type == "cuda":
                cuda_device = p.device
    return cuda_device


def offload_unused_vision_modules(model: nn.Module) -> int:
    """Offload frozen unsharded Muse Glimmer vision tower/adapter/projection from CUDA to CPU.
    Transparently restored on demand if ``get_image_features`` is later invoked. Returns offloaded bytes."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return 0
    total_bytes = 0
    for mod in model.modules():
        if not isinstance(mod, muse_modeling.MuseGlimmerModel):
            continue
        cuda_dev = _can_offload_vision_modules(mod)
        if cuda_dev is None:
            continue
        for sub in _vision_submodules(mod):
            total_bytes += sum(p.numel() * p.element_size() for p in sub.parameters() if p.device.type == "cuda")
            sub.to("cpu")
        mod._halo_vision_offloaded_device = cuda_dev
    if total_bytes > 0:
        torch.cuda.empty_cache()
        if is_global_main_process():
            logger.info(
                f"Offloaded unused frozen Muse Glimmer vision tower to CPU "
                f"({total_bytes / (1024**3):.2f} GiB VRAM freed; auto-restores on image inputs)"
            )
    return total_bytes


def ensure_vision_modules_on_device(muse_model: nn.Module, device: torch.device) -> None:
    """Restore offloaded Muse Glimmer vision modules back onto ``device`` before processing images/videos."""
    muse_model._halo_vision_used = True
    mods = _vision_submodules(muse_model)
    moved = False
    for sub in mods:
        first = next(sub.parameters(), None)
        if first is not None and first.device != device:
            sub.to(device)
            moved = True
    if moved:
        muse_model._halo_vision_offloaded_device = None


def _build_get_image_features(upstream):
    @functools.wraps(upstream)
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor,
        **kwargs,
    ):
        ensure_vision_modules_on_device(self, pixel_values.device)
        return upstream(self, pixel_values, image_grid_thw, **kwargs)

    return get_image_features


def _build_model_forward(upstream, cache_name: str, output_cls):
    output_fields = {f.name for f in dataclasses.fields(output_cls)}

    @muse_modeling.can_return_tuple
    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        has_mm = pixel_values is not None or pixel_values_videos is not None or mm_encoder_outputs is not None
        if has_mm:
            if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
                raise ValueError(
                    "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
                )
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **{cache_name: cache},
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        # Text-only batch: lazily offload frozen unsharded vision tower if still sitting on CUDA.
        if (
            input_ids is not None
            and input_ids.is_cuda
            and not getattr(self, "_halo_vision_used", False)
            and not getattr(self, "_halo_vision_offload_checked", False)
            and getattr(self, "_halo_vision_offloaded_device", None) is None
        ):
            offload_unused_vision_modules(self)
            self._halo_vision_offload_checked = True

        # Graph-safe placeholder replacement: avoids boolean index_put_ (nonzero host sync) on pure text batches.
        if inputs_embeds is None:
            multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
            llm_input_ids = torch.where(multimodal_mask, 0, input_ids)
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        # Avoid per-layer _is_packed_sequence host syncs in flash attention when batch is single-doc unpacked.
        if position_ids is None:
            unpacked_flash = True
        elif position_ids.shape[0] > 1:
            unpacked_flash = True
        elif torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            unpacked_flash = False
        else:
            unpacked_flash = not positions_restart(position_ids)

        lm_kwargs = dict(kwargs)
        if unpacked_flash:
            lm_kwargs["_halo_unpacked_flash"] = True

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            **{cache_name: cache},
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **lm_kwargs,
        )
        out_dict = {
            name: getattr(outputs, name)
            for name in output_fields
            if name != "image_hidden_states" and hasattr(outputs, name)
        }
        return output_cls(**out_dict)

    return forward


def _can_use_fused_muse_head(self, logits_to_keep, kwargs: dict) -> bool:
    if kwargs.get("return_dict") is False:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(self, "lm_head", None)
    if head is None or not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return False
    if head._forward_hooks or head._forward_pre_hooks or hasattr(head.weight, "_local_tensor"):
        return False
    return True


def _build_cond_gen_forward(upstream, cache_name: str, output_cls):
    output_fields = {f.name for f in dataclasses.fields(output_cls)}

    @muse_modeling.can_return_tuple
    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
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
            if _can_use_fused_muse_head(self, logits_to_keep, kwargs):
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
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **{cache_name: cache},
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **backbone_kwargs,
                )
                text_cfg = self.config.text_config
                loss, correct, entropy, tokens = fused_softcap_linear_ce(
                    outputs.last_hidden_state,
                    self.lm_head.weight,
                    labels if shift_labels is None else shift_labels,
                    bias=self.lm_head.bias,
                    logit_scale=text_cfg.output_multiplier,
                    softcap=text_cfg.final_logit_softcapping,
                    ignore_index=kwargs.get("ignore_index", -100),
                    num_items_in_batch=kwargs.get("num_items_in_batch"),
                    shift=(shift_labels is None),
                )
                out_dict = {
                    name: getattr(outputs, name)
                    for name in output_fields
                    if name not in ("loss", "logits") and hasattr(outputs, name)
                }
                result = output_cls(loss=loss, logits=None, **out_dict)
                result._halo_token_metrics = (correct, entropy, tokens)
                result.token_accuracy = correct.to(torch.float32) / tokens.clamp(min=1).to(torch.float32)
                return result

        return upstream(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **{cache_name: cache},
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    return forward


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Pre-compile Muse Glimmer block, packed SwiGLU, and scaled-softcap linear-CE Triton binaries on CUDA."""
    if not torch.cuda.is_available():
        return
    devices: dict[torch.device, dict] = {}

    def bucket(device: torch.device) -> dict:
        return devices.setdefault(
            device,
            {
                "dtypes": set(),
                "hidden_sizes": set(),
                "head_dims": set(),
                "gate_widths": set(),
                "intermediate_sizes": set(),
                "trainable_norms": False,
                "head_dtypes": set(),
                "head_scale": None,
                "head_softcaps": set(),
            },
        )

    for module in model.modules():
        if isinstance(module, muse_modeling.MuseGlimmerTextDecoderLayer):
            w = module.input_layernorm.weight
            if w.device.type == "cuda":
                b = bucket(w.device)
                b["dtypes"].add(w.dtype)
                b["hidden_sizes"].add(w.shape[0])
                b["head_dims"].add(module.self_attn.head_dim)
                b["gate_widths"].add(module.self_attn.gate_proj.out_features)
                b["intermediate_sizes"].add(module.mlp.intermediate_size)
                if (
                    w.requires_grad
                    or module.post_attention_layernorm.weight.requires_grad
                    or module.pre_feedforward_layernorm.weight.requires_grad
                    or module.post_feedforward_layernorm.weight.requires_grad
                ):
                    b["trainable_norms"] = True
        elif isinstance(module, muse_modeling.MuseGlimmerForConditionalGeneration):
            head = getattr(module, "lm_head", None)
            if isinstance(head, nn.Linear) and head.weight.device.type == "cuda":
                b = bucket(head.weight.device)
                b["head_dtypes"].add(head.weight.dtype)
                b["head_scale"] = module.config.text_config.output_multiplier
                b["head_softcaps"].add(module.config.text_config.final_logit_softcapping)

    for device, info in sorted(devices.items(), key=lambda item: str(item[0])):
        if info["dtypes"]:
            warm_muse_glimmer_op_kernels(
                device,
                dtypes=info["dtypes"],
                hidden_sizes=info["hidden_sizes"],
                head_dims=info["head_dims"],
                gate_widths=info["gate_widths"],
                trainable_norms=info["trainable_norms"],
            )
            # Pre-compile packed SwiGLU Triton kernel for the MLP intermediate width.
            for dtype in info["dtypes"]:
                for width in info["intermediate_sizes"]:
                    gu = torch.zeros((2, 2 * width), dtype=dtype, device=device, requires_grad=True)
                    GluCombine.silu().packed(gu).sum().backward()
        if info["head_dtypes"]:
            warm_softcap_linear_ce_kernels(
                device,
                dtypes=info["head_dtypes"] | info["dtypes"],
                logit_scale=info["head_scale"],
                softcaps=info["head_softcaps"] or (20.0,),
            )


def prepare_muse_glimmer_for_training(model: nn.Module, *, offload_vision: bool = True) -> None:
    """Post-wrap setup for Muse Glimmer: pre-pack frozen LoRA base projections and offload unused frozen vision."""
    pack_muse_glimmer_lora_weights(model)
    if offload_vision:
        for mod in model.modules():
            if isinstance(mod, muse_modeling.MuseGlimmerModel):
                mod._halo_vision_offload_checked = False
        offload_unused_vision_modules(model)


def apply_muse_glimmer_patches() -> None:
    """Install all Muse Glimmer fast-path forwards once (idempotent)."""
    rms_cls = muse_modeling.MuseGlimmerRMSNorm
    if rms_cls.forward is _rms_norm_forward:
        return

    centered_cls = muse_modeling.MuseGlimmerTextCenteredRMSNorm
    mlp_cls = muse_modeling.MuseGlimmerTextMLP
    attn_cls = muse_modeling.MuseGlimmerTextAttention
    layer_cls = muse_modeling.MuseGlimmerTextDecoderLayer
    model_cls = muse_modeling.MuseGlimmerModel
    cond_gen_cls = muse_modeling.MuseGlimmerForConditionalGeneration

    attn_cache = resolve_cache_name(attn_cls.forward)
    layer_cache = resolve_cache_name(layer_cls.forward)
    model_cache = resolve_cache_name(model_cls.forward)
    cond_gen_cache = resolve_cache_name(cond_gen_cls.forward)

    verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(centered_cls.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(
        attn_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", attn_cache, "kwargs"),
        "_build_attention_forward",
    )
    verify_upstream_parameters(
        layer_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", layer_cache, "kwargs"),
        "_build_decoder_layer_forward",
    )
    verify_upstream_parameters(
        model_cls.get_image_features,
        ("self", "pixel_values", "image_grid_thw", "kwargs"),
        "_build_get_image_features",
    )
    verify_upstream_parameters(
        model_cls.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            model_cache,
            "inputs_embeds",
            "use_cache",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "mm_encoder_outputs",
            "kwargs",
        ),
        "_build_model_forward",
    )
    verify_upstream_parameters(
        cond_gen_cls.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "attention_mask",
            "position_ids",
            cond_gen_cache,
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        "_build_cond_gen_forward",
    )

    patch_layer_forward(rms_cls, _rms_norm_forward)
    patch_layer_forward(centered_cls, _centered_rms_norm_forward)
    patch_layer_forward(mlp_cls, _mlp_forward)
    patch_layer_forward(attn_cls, _build_attention_forward(attn_cls.forward, attn_cache))
    patch_layer_forward(layer_cls, _build_decoder_layer_forward(layer_cache))
    model_cls.get_image_features = _build_get_image_features(model_cls.get_image_features)
    patch_layer_forward(
        model_cls,
        _build_model_forward(model_cls.forward, model_cache, muse_modeling.MuseGlimmerModelOutputWithPast),
    )
    patch_layer_forward(
        cond_gen_cls,
        _build_cond_gen_forward(cond_gen_cls.forward, cond_gen_cache, muse_modeling.MuseGlimmerCausalLMOutputWithPast),
    )
    cond_gen_cls._halo_fused_head_skip_logits = True
    register_kernel_warmup(warm_muse_glimmer_kernels)
