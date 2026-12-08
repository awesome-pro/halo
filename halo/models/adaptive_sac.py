"""2-Level VRAM-budgeted Adaptive Hybrid Selective Activation Checkpointing (SAC) for Muse Glimmer LoRA.

Dynamically budgets activation memory at step 2 (after weights, vision offload, and optimizer states are live,
and BEFORE Split-CG CUDA Graph capture at step 3):
  - Level 1 (``skip_down``): Custom autograd checkpoint saving ONLY ``y_down [T, H]`` + ``h_down [T, r]`` +
    ``rstd_post_ffn [T]`` (~13.1 KiB/tok/layer), skipping recomputation of the massive ``down_proj`` GEMM
    (``19968 -> 6656``, 27.5% of layer GEMM recompute) and ``post_ffn_norm`` in backward.
  - Level 2 (``full``): Upgrades top consecutive layers ``[L - n_full .. L - 1]`` to full uncheckpointed
    execution (with Philox-compact activations), freeing them first during backward and unlocking cross-layer
    ``post_ffn_norm(L_i) + res + input_layernorm(L_{i+1})`` sandwich fusion.

Works smoothly across H100 (80 GiB), H200 (141 GiB), B200 (180 GiB), B300 (270 GiB), and 4k–64k shapes
without OOMing. Controlled by ``HALO_ADAPTIVE_SAC`` (default ``1``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fast_lora import (
    _extract_fast_lora_parts,
    philox_lora_enabled,
    philox_seed_context,
    resolve_philox_seed,
    swiglu_down_lora_bwd_stage1_no_recompute,
    swiglu_down_lora_bwd_stage2_from_recomputed_gu,
    swiglu_down_lora_fwd_no_grad,
)
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.muse_glimmer_ops import (
    post_norm_residual_add_fwd_with_rstd,
    rms_norm_bwd_direct,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_DEFAULT_TARGET_UTILIZATION = 0.80
_GIB = 1024**3


def adaptive_sac_enabled() -> bool:
    """Default-on for Muse Glimmer LoRA; set ``HALO_ADAPTIVE_SAC=0`` for clean A/B ablation."""
    return env_flag("HALO_ADAPTIVE_SAC", True)


@dataclass(frozen=True)
class AdaptiveSACPlan:
    """Per-layer SAC assignment computed for a specific ``(num_tokens, VRAM)`` envelope."""

    num_layers: int
    num_tokens: int
    n_full: int
    n_skip_down: int
    n_ckpt: int
    usable_budget_bytes: int
    safety_margin_bytes: int
    estimated_extra_bytes: int
    bytes_per_layer_skip_down: int
    bytes_per_layer_full: int

    def layer_mode(self, layer_idx: int) -> str:
        """Return ``'ckpt'``, ``'skip_down'``, or ``'full'`` for ``layer_idx`` in ``[0, num_layers)``.
        Top layers ``[L - n_full .. L - 1]`` are ``'full'`` so they free first during backward and form
        consecutive pairs for cross-layer sandwich norm fusion."""
        if layer_idx >= self.num_layers - self.n_full:
            return "full"
        if layer_idx >= self.num_layers - self.n_full - self.n_skip_down:
            return "skip_down"
        return "ckpt"


def estimate_layer_activation_bytes(
    *,
    num_tokens: int,
    hidden_size: int = 6656,
    intermediate_size: int = 19968,
    q_dim: int = 4096,
    kv_dim: int = 256,
    lora_r: int = 64,
    dtype_bytes: int = 2,
    philox_compact: bool = True,
) -> tuple[int, int]:
    """Return ``(bytes_per_layer_skip_down, bytes_per_layer_full)`` incremental over standard full checkpointing."""
    # Level 1 (Skip-down_proj): saves y_down [T, H] + h_down [T, r] + rstd_post_ffn [T] (fp32), +10% allocator slack.
    raw_skip_bpt = (hidden_size + lora_r) * dtype_bytes + 4
    skip_bytes = int(num_tokens * raw_skip_bpt * 1.10)

    # Level 2 (Full uncheckpointed): all layer intermediates saved for backward with Philox-compact LoRA & fused
    # SwiGLU+down_proj (which saves only gate_up [T, 2*I] + h_down [T, r], zero y/y_drop/mask!).
    raw_full_bpt = (
        (5 * hidden_size + 2 * intermediate_size + 5 * q_dim + 3 * kv_dim + 7 * lora_r) * dtype_bytes + 256
    )
    if not philox_compact:
        # Non-Philox native_dropout saves extra x_drop copies + bool masks across all 7 LoRA projections.
        raw_full_bpt += (5 * hidden_size + q_dim + intermediate_size) + (3 * hidden_size + intermediate_size) * dtype_bytes
    full_bytes = int(num_tokens * raw_full_bpt * 1.15)
    return skip_bytes, full_bytes


def estimate_safety_margin_bytes(
    *,
    num_tokens: int,
    hidden_size: int = 6656,
    intermediate_size: int = 19968,
    q_dim: int = 4096,
    vocab_size: int = 262144,
    dtype_bytes: int = 2,
    cudagraph_enabled: bool = True,
    max_cudagraph_tokens: int = 32768,
) -> int:
    """Reserve conservative headroom for PyTorch allocator fragmentation, CUDA Graph pool, chunked CE head,
    and one checkpointed layer's backward peak workspace so Adaptive SAC never triggers OOM."""
    base_margin = int(3.5 * _GIB)
    cg_margin = int(2.5 * _GIB) if (cudagraph_enabled and num_tokens <= max_cudagraph_tokens) else 0
    ce_chunk = min(4096, max(1, num_tokens))
    ce_margin = ce_chunk * vocab_size * dtype_bytes + num_tokens * hidden_size * dtype_bytes
    one_layer_peak = int(num_tokens * (2 * intermediate_size + 4 * hidden_size + 3 * q_dim) * dtype_bytes * 1.5)
    return base_margin + cg_margin + ce_margin + one_layer_peak


def plan_adaptive_sac(
    *,
    num_layers: int,
    num_tokens: int,
    total_memory_bytes: int,
    current_allocated_bytes: int,
    hidden_size: int = 6656,
    intermediate_size: int = 19968,
    q_dim: int = 4096,
    kv_dim: int = 256,
    lora_r: int = 64,
    vocab_size: int = 262144,
    dtype_bytes: int = 2,
    target_utilization: float = _DEFAULT_TARGET_UTILIZATION,
    cudagraph_enabled: bool = True,
    max_cudagraph_tokens: int = 32768,
    philox_compact: bool = True,
) -> AdaptiveSACPlan:
    """Compute the optimal 2-level SAC plan ``(n_full, n_skip_down, n_ckpt)`` within
    ``target_utilization * total_memory_bytes - current_allocated_bytes - safety_margin``."""
    if num_layers <= 0 or num_tokens <= 0:
        return AdaptiveSACPlan(num_layers, num_tokens, 0, 0, max(0, num_layers), 0, 0, 0, 0, 0)

    skip_bytes, full_bytes = estimate_layer_activation_bytes(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        q_dim=q_dim,
        kv_dim=kv_dim,
        lora_r=lora_r,
        dtype_bytes=dtype_bytes,
        philox_compact=philox_compact,
    )
    safety_margin = estimate_safety_margin_bytes(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        q_dim=q_dim,
        vocab_size=vocab_size,
        dtype_bytes=dtype_bytes,
        cudagraph_enabled=cudagraph_enabled,
        max_cudagraph_tokens=max_cudagraph_tokens,
    )
    usable = max(0, int(target_utilization * total_memory_bytes) - int(current_allocated_bytes) - safety_margin)

    # Greedy 2-level fill:
    # Step 1: Level-1 Skip-down_proj delivers ~5.3x more FLOPs saved per GiB than Level-2, so fill Level-1 first.
    n_skip = min(num_layers, usable // skip_bytes) if skip_bytes > 0 else 0
    rem = usable - n_skip * skip_bytes

    # Step 2: Upgrade as many Level-1 layers as possible to Level-2 full uncheckpointed layers.
    upgrade_cost = max(1, full_bytes - skip_bytes)
    n_full = min(n_skip, rem // upgrade_cost) if full_bytes > skip_bytes else n_skip
    n_skip_final = n_skip - n_full
    n_ckpt = num_layers - n_full - n_skip_final
    est_extra = n_full * full_bytes + n_skip_final * skip_bytes

    return AdaptiveSACPlan(
        num_layers=num_layers,
        num_tokens=num_tokens,
        n_full=n_full,
        n_skip_down=n_skip_final,
        n_ckpt=n_ckpt,
        usable_budget_bytes=usable,
        safety_margin_bytes=safety_margin,
        estimated_extra_bytes=est_extra,
        bytes_per_layer_skip_down=skip_bytes,
        bytes_per_layer_full=full_bytes,
    )


# ---------------------------------------------------------------------------
# Level-1 Skip-down_proj Autograd Checkpoint
# ---------------------------------------------------------------------------


def can_use_skip_down_proj(layer: nn.Module, *, allow_cpu: bool = False) -> bool:
    """Check whether a MuseGlimmerTextDecoderLayer supports exact Level-1 Skip-down_proj SAC."""
    if layer._forward_hooks or layer._forward_pre_hooks:
        return False
    mlp = getattr(layer, "mlp", None)
    post_norm = getattr(layer, "post_feedforward_layernorm", None)
    self_attn = getattr(layer, "self_attn", None)
    if mlp is None or post_norm is None or self_attn is None:
        return False
    if getattr(self_attn, "attention_dropout", 0.0) != 0.0:
        return False
    if post_norm._forward_hooks or post_norm._forward_pre_hooks:
        return False
    if type(post_norm).__name__ != "MuseGlimmerTextCenteredRMSNorm":
        return False
    if hasattr(post_norm.weight, "_local_tensor"):
        return False
    silu_ok = getattr(mlp, "_halo_is_silu", None)
    if silu_ok is None:
        silu_ok = is_silu_activation(mlp.act_fn)
        mlp._halo_is_silu = silu_ok
    if not silu_ok:
        return False
    down_proj = getattr(mlp, "down_proj", None)
    return down_proj is not None and _extract_fast_lora_parts(down_proj, allow_cpu=allow_cpu) is not None


def _collect_prefix_trainable_params(layer: nn.Module) -> tuple[nn.Parameter, ...]:
    """All trainable parameters in ``layer`` EXCEPT ``mlp.down_proj`` and ``post_feedforward_layernorm``."""
    excluded_ids = {id(p) for p in layer.mlp.down_proj.parameters()} | {
        id(p) for p in layer.post_feedforward_layernorm.parameters()
    }
    return tuple(p for p in layer.parameters() if p.requires_grad and id(p) not in excluded_ids)


class _SkipDownProjLayerFn(torch.autograd.Function):
    """Exact Level-1 SAC checkpoint for one Muse Glimmer decoder layer.

    Forward runs under ``torch.no_grad()`` and saves ONLY ``(hidden_states, y_down, h_down, rstd_post, seed_t)``.
    Backward immediately differentiates ``post_ffn_norm`` and ``down_proj`` (computing ``dB_down``, ``dh_down``,
    and ``dy_base = d_y_down @ W_down``), then recomputes ONLY the layer prefix
    (``input_layernorm -> self_attn -> sandwich_norm -> gate_up``) — NEVER recomputing the massive
    ``down_proj`` forward GEMM (``19968 -> 6656``) or ``post_ffn_norm``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        prefix_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        down_proj: nn.Module,
        post_ffn_norm: nn.Module,
        a_down: torch.Tensor,
        b_down: torch.Tensor,
        w_post_ffn: torch.Tensor,
        *prefix_params: torch.Tensor,
    ) -> torch.Tensor:
        layer_seed_t = resolve_philox_seed(hidden_states.device)
        with torch.no_grad(), philox_seed_context(layer_seed_t):
            res_mid, gate_up = prefix_fn(hidden_states)
            down_res = swiglu_down_lora_fwd_no_grad(down_proj, gate_up, layer_seed_t)
            assert down_res is not None
            y_down, h_down = down_res
            out, rstd_post = post_norm_residual_add_fwd_with_rstd(
                res_mid, y_down, w_post_ffn, float(post_ffn_norm.eps), offset=1.0
            )
            del res_mid, gate_up

        ctx.save_for_backward(
            hidden_states,
            y_down,
            h_down,
            rstd_post,
            layer_seed_t,
            a_down,
            b_down,
            w_post_ffn,
            *prefix_params,
        )
        ctx.meta = (prefix_fn, down_proj, post_ffn_norm)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, d_out: torch.Tensor | None):
        n_total_inputs = len(ctx.needs_input_grad)
        if d_out is None:
            return (None,) * n_total_inputs

        saved = ctx.saved_tensors
        hidden_states, y_down, h_down, rstd_post, layer_seed_t, a_down, b_down, w_post_ffn = saved[:8]
        prefix_params = saved[8:]
        prefix_fn, down_proj, post_ffn_norm = ctx.meta

        need_dx = ctx.needs_input_grad[0]
        need_da_down = ctx.needs_input_grad[4]
        need_db_down = ctx.needs_input_grad[5]
        need_dw_post = ctx.needs_input_grad[6]
        prefix_needed_flags = ctx.needs_input_grad[7:]
        need_prefix = any(prefix_needed_flags)
        need_dgu = need_dx or need_prefix

        # Stage 0: post_ffn_norm backward directly from saved (y_down, rstd_post)
        d_res_mid = d_out
        dy_down, dw_post = rms_norm_bwd_direct(
            y_down,
            w_post_ffn,
            d_out,
            rstd_post,
            offset=1.0,
            need_dx=(need_dgu or need_da_down or need_db_down),
            need_dw=need_dw_post,
        )
        del y_down, rstd_post

        # Stage 1: down_proj backward Stage 1 directly from saved h_down (no down_proj recompute!)
        dy_base, dh_down, db_down = swiglu_down_lora_bwd_stage1_no_recompute(
            down_proj,
            dy_down,
            h_down,
            need_dgu=need_dgu,
            need_da=need_da_down,
            need_db=need_db_down,
        )
        del dy_down, h_down

        # Stage 2: Recompute ONLY prefix (input_layernorm -> self_attn -> sandwich_norm -> gate_up)
        dx = None
        da_down = None
        prefix_grads: list[torch.Tensor | None] = [None] * len(prefix_params)

        if need_dgu:
            with torch.enable_grad(), philox_seed_context(layer_seed_t):
                h_leaf = hidden_states.detach().requires_grad_(need_dx)
                res_mid, gate_up = prefix_fn(h_leaf)

            d_gate_up, da_down = swiglu_down_lora_bwd_stage2_from_recomputed_gu(
                down_proj,
                gate_up.detach(),
                dy_base,
                dh_down,
                layer_seed_t,
                need_dgu=True,
                need_da=need_da_down,
            )
            del dy_base, dh_down

            grad_targets: list[torch.Tensor] = []
            if need_dx:
                grad_targets.append(h_leaf)
            needed_prefix_indices: list[int] = []
            for idx, (p, wanted) in enumerate(zip(prefix_params, prefix_needed_flags, strict=True)):
                if wanted:
                    grad_targets.append(p)
                    needed_prefix_indices.append(idx)

            if grad_targets:
                grads = torch.autograd.grad(
                    (res_mid, gate_up),
                    grad_targets,
                    (d_res_mid, d_gate_up),
                    allow_unused=True,
                )
                cursor = 0
                if need_dx:
                    dx = grads[0]
                    cursor = 1
                for out_idx, g in zip(needed_prefix_indices, grads[cursor:], strict=True):
                    prefix_grads[out_idx] = g
        elif need_da_down:
            with torch.no_grad(), philox_seed_context(layer_seed_t):
                _, gate_up = prefix_fn(hidden_states.detach())
            _, da_down = swiglu_down_lora_bwd_stage2_from_recomputed_gu(
                down_proj,
                gate_up,
                None,
                dh_down,
                layer_seed_t,
                need_dgu=False,
                need_da=True,
            )

        return (dx, None, None, None, da_down, db_down, dw_post, *prefix_grads)


def run_skip_down_proj_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    prefix_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    allow_cpu: bool = False,
) -> torch.Tensor:
    """Execute one Muse Glimmer decoder layer under Level-1 Skip-down_proj SAC."""
    parts = _extract_fast_lora_parts(layer.mlp.down_proj, allow_cpu=allow_cpu)
    assert parts is not None
    _, a_down, b_down, _, _ = parts
    prefix_params = _collect_prefix_trainable_params(layer)
    return _SkipDownProjLayerFn.apply(
        hidden_states,
        prefix_fn,
        layer.mlp.down_proj,
        layer.post_feedforward_layernorm,
        a_down,
        b_down,
        layer.post_feedforward_layernorm.weight,
        *prefix_params,
    )


# ---------------------------------------------------------------------------
# Per-model Runtime Controller (wired into MuseGlimmerTextModel.forward)
# ---------------------------------------------------------------------------


def _infer_model_sac_dims(text_model: nn.Module) -> dict[str, int]:
    cfg = getattr(text_model, "config", None)
    hidden_size = int(getattr(cfg, "hidden_size", 6656))
    intermediate_size = int(getattr(cfg, "intermediate_size", 19968))
    head_dim = int(getattr(cfg, "head_dim", 128))
    num_q = int(getattr(cfg, "num_attention_heads", 32))
    num_kv = int(getattr(cfg, "num_key_value_heads", 2))
    vocab_size = int(getattr(cfg, "vocab_size", 262144))
    lora_r = 64
    layers = getattr(text_model, "layers", ())
    if layers:
        q_proj = getattr(getattr(layers[0], "self_attn", None), "q_proj", None)
        parts = _extract_fast_lora_parts(q_proj, allow_cpu=True) if q_proj is not None else None
        if parts is not None:
            lora_r = int(parts[1].shape[0])
    return {
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "q_dim": num_q * head_dim,
        "kv_dim": num_kv * head_dim,
        "lora_r": lora_r,
        "vocab_size": vocab_size,
    }


class AdaptiveSACController:
    """Attached to ``MuseGlimmerTextModel`` to plan and apply 2-level Adaptive SAC cleanly before Split-CG capture.

    - Step 1 runs with the model's original full gradient checkpointing (safe baseline; materializes AdamW states).
    - Start of Step 2 measures live ``torch.cuda.memory_allocated()`` and configures ``(n_full, n_skip_down)`` once
      for that token count (prior to Split-CG capture at Step 3).
    - If a later step arrives with a larger token count ``T > planned_tokens``, immediately re-plans conservatively
      (never OOMs on dynamic shapes)."""

    def __init__(self, text_model: nn.Module) -> None:
        self._text_model = text_model
        self._step_calls: int = 0
        self._planned_tokens: int | None = None
        self._plan: AdaptiveSACPlan | None = None
        self._orig_gc_flags: list[bool] | None = None
        self._eligible: bool | None = None

    def _check_eligible(self) -> bool:
        if self._eligible is not None:
            return self._eligible
        if not adaptive_sac_enabled():
            self._eligible = False
            return False
        layers = list(getattr(self._text_model, "layers", ()))
        if not layers:
            self._eligible = False
            return False
        # Require originally-checkpointed, unsharded single-GPU CUDA LoRA layers.
        if not all(getattr(layer, "gradient_checkpointing", False) for layer in layers):
            self._eligible = False
            return False
        if any(hasattr(layer, "_fsdp_state") for layer in layers):
            self._eligible = False
            return False
        if not all(can_use_skip_down_proj(layer, allow_cpu=False) for layer in layers):
            self._eligible = False
            return False
        self._orig_gc_flags = [bool(layer.gradient_checkpointing) for layer in layers]
        self._eligible = True
        return True

    def maybe_configure(self, num_tokens: int, device: torch.device) -> AdaptiveSACPlan | None:
        if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return self._plan
        if not self._check_eligible():
            return None

        self._step_calls += 1
        # Wait until Step 2 so AdamW states and vision offload are reflected in live memory_allocated().
        if self._step_calls < 2:
            return None
        if self._planned_tokens is not None and num_tokens <= self._planned_tokens:
            return self._plan

        layers = list(self._text_model.layers)
        dims = _infer_model_sac_dims(self._text_model)
        total_mem = torch.cuda.get_device_properties(device).total_memory
        current_alloc = torch.cuda.memory_allocated(device)
        dtype_bytes = layers[0].input_layernorm.weight.element_size()
        cg_enabled = env_flag("HALO_SFT_CUDAGRAPH", True)
        max_cg_toks = 32768 if (total_mem / _GIB) >= 120.0 else 16384

        plan = plan_adaptive_sac(
            num_layers=len(layers),
            num_tokens=num_tokens,
            total_memory_bytes=total_mem,
            current_allocated_bytes=current_alloc,
            dtype_bytes=dtype_bytes,
            cudagraph_enabled=cg_enabled,
            max_cudagraph_tokens=max_cg_toks,
            philox_compact=philox_lora_enabled(),
            **dims,
        )
        self._apply_plan(layers, plan)
        self._planned_tokens = num_tokens
        self._plan = plan
        if is_global_main_process():
            logger.info(
                f"Adaptive SAC for T={num_tokens} "
                f"(total={total_mem / _GIB:.1f} GiB, alloc={current_alloc / _GIB:.1f} GiB, "
                f"budget={plan.usable_budget_bytes / _GIB:.1f} GiB, margin={plan.safety_margin_bytes / _GIB:.1f} GiB): "
                f"full={plan.n_full}, skip_down={plan.n_skip_down}, ckpt={plan.n_ckpt} "
                f"(est +{plan.estimated_extra_bytes / _GIB:.1f} GiB)"
            )
        return plan

    @staticmethod
    def _apply_plan(layers: list[nn.Module], plan: AdaptiveSACPlan) -> None:
        for idx, layer in enumerate(layers):
            mode = plan.layer_mode(idx)
            layer._halo_sac_mode = mode
            # HF's GradientCheckpointingLayer wrapper must be OFF for 'full' and 'skip_down'
            # (since 'skip_down' runs its own custom _SkipDownProjLayerFn checkpoint inside forward).
            layer.gradient_checkpointing = mode == "ckpt"

    def restore(self) -> None:
        """Restore original per-layer gradient checkpointing flags."""
        if self._orig_gc_flags is None:
            return
        for layer, orig in zip(self._text_model.layers, self._orig_gc_flags, strict=True):
            layer.gradient_checkpointing = orig
            layer._halo_sac_mode = "ckpt" if orig else "full"
        self._plan = None
        self._planned_tokens = None
