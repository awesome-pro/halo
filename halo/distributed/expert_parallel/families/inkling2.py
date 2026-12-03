"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import resolve_softcapped_glu_mul
from halo.kernels.inkling2_router import can_use_fused_sigmoid_topk_renorm, fused_sigmoid_topk_renorm
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


def _read_softcap(cap: object) -> float | None:
    """Scalar softcap off an ``Inkling2Softcap`` module or a bare numeric bound; ``None`` leaves it uncapped."""
    if cap is None:
        return None
    if isinstance(cap, nn.Module):
        cap = cap.softcap
    return None if cap is None else float(cap)


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.n_group == 1
            and self._forced_topk_indices is None
            and can_use_fused_sigmoid_topk_renorm(router_logits, self.top_k)
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                bias = getattr(*target) if target is not None else None
                transient = self._transient_balancing_bias(router_logits)
                if transient is not None:
                    bias = transient if bias is None else (bias + transient)
                if bias is None or (bias.is_cuda and bias.ndim == 1 and bias.shape[0] == router_logits.shape[1]):
                    return fused_sigmoid_topk_renorm(
                        router_logits,
                        bias,
                        top_k=self.top_k,
                        norm_prob=bool(self.norm_topk_prob),
                        scale=self.routed_scaling_factor,
                        eps=self._TOPK_WEIGHT_NORM_EPS,
                    )
        return super().route_tokens_to_experts(router_logits)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. Read both bounds off ``experts.act_fn`` so an
        upstream rename fails loud, and latch the fused combine when the module reproduces it; any eager fallback takes
        the bound ``forward`` so ``nn.Module.__setattr__`` does not register it as a submodule."""
        self.act_fn = experts.act_fn
        gate_softcap = _read_softcap(experts.act_fn.gate_softcap)
        up_softcap = _read_softcap(experts.act_fn.up_softcap)
        self._fused_glu_mul = resolve_softcapped_glu_mul(experts.act_fn.forward, gate_softcap, up_softcap)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
