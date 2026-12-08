"""Static-shape CUDA Graph capture for single-GPU SFT, featuring Split-CG (backbone-only forward/backward
graphs with eager active-token-compacted ``lm_head`` between them), CPU-preverified zero-sync batch gating,
recapture throttling, and clean OOM cleanup."""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.fast_lora import philox_lora_enabled, philox_seed_context
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_linear_ce import fused_softcap_linear_ce_direct_bwd
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

MAX_CUDAGRAPH_TOKENS = 16384
_LARGE_MEM_CUDAGRAPH_TOKENS = 32768
_LARGE_MEM_GIB_THRESHOLD = 120.0
DEFAULT_MAX_RECAPTURES = 1
_ALLOWED_INPUT_KEYS = frozenset(
    {
        "input_ids",
        "labels",
        "attention_mask",
        "position_ids",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
    }
)


def _cudagraph_enabled_by_env() -> bool:
    return env_flag("HALO_SFT_CUDAGRAPH", True)


def _split_cudagraph_enabled_by_env() -> bool:
    return env_flag("HALO_SFT_SPLIT_CUDAGRAPH", True)


def _max_cudagraph_tokens(device: torch.device) -> int:
    if device.type == "cuda":
        try:
            total_gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            if total_gib >= _LARGE_MEM_GIB_THRESHOLD:
                return _LARGE_MEM_CUDAGRAPH_TOKENS
        except Exception:
            pass
    return MAX_CUDAGRAPH_TOKENS


def _attention_dropouts_zero(model: nn.Module) -> bool:
    for mod in model.modules():
        attn_drop = getattr(mod, "attention_dropout", 0.0)
        if isinstance(attn_drop, (int, float)) and attn_drop != 0.0:
            return False
    cfg = getattr(base_transformers_model(model), "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        val = getattr(text_cfg, "attention_dropout", 0.0)
        if isinstance(val, (int, float)) and val != 0.0:
            return False
    return True


def _all_dropouts_zero(model: nn.Module) -> bool:
    if not _attention_dropouts_zero(model):
        return False
    for mod in model.modules():
        if isinstance(mod, nn.Dropout) and mod.p != 0.0:
            return False
    cfg = getattr(base_transformers_model(model), "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        for attr in ("hidden_dropout", "dropout", "mlp_dropout"):
            val = getattr(text_cfg, attr, 0.0)
            if isinstance(val, (int, float)) and val != 0.0:
                return False
    return True


def _all_non_lora_dropouts_zero(model: nn.Module) -> bool:
    """True when the ONLY non-zero ``nn.Dropout`` modules are PEFT ``lora_dropout`` adapters (which our GPU
    Philox counter handles deterministically across Split-CG forward/backward graphs)."""
    if not _attention_dropouts_zero(model):
        return False
    lora_drop_ids: set[int] = set()
    for mod in model.modules():
        ld = getattr(mod, "lora_dropout", None)
        if isinstance(ld, nn.ModuleDict):
            for sub in ld.values():
                lora_drop_ids.add(id(sub))
    for mod in model.modules():
        if isinstance(mod, nn.Dropout) and mod.p != 0.0 and id(mod) not in lora_drop_ids:
            return False
    cfg = getattr(base_transformers_model(model), "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        for attr in ("hidden_dropout", "dropout", "mlp_dropout"):
            val = getattr(text_cfg, attr, 0.0)
            if isinstance(val, (int, float)) and val != 0.0:
                return False
    return True


def _can_use_split_cg(model: nn.Module) -> bool:
    """True when ``model`` exposes a clean Muse Glimmer backbone + fused softcap linear-CE ``lm_head`` suitable
    for Split-CG (backbone-only Graph 1 fwd + eager compacted ``lm_head`` + backbone-only Graph 2 bwd)."""
    if not _split_cudagraph_enabled_by_env():
        return False
    base = base_transformers_model(model)
    if type(base).__name__ != "MuseGlimmerForConditionalGeneration":
        return False
    if base._forward_hooks or base._forward_pre_hooks:
        return False
    if model is not base and (model._forward_hooks or model._forward_pre_hooks):
        return False
    backbone = getattr(base, "model", None)
    head = getattr(base, "lm_head", None)
    if backbone is None or head is None:
        return False
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return False
    if head._forward_hooks or head._forward_pre_hooks or hasattr(head.weight, "_local_tensor"):
        return False
    # Split-CG uses GPU Philox counter across Graph 1 & Graph 2 when LoRA dropout > 0.
    return _all_dropouts_zero(model) or (philox_lora_enabled() and _all_non_lora_dropouts_zero(model))


@contextlib.contextmanager
def _no_rng_checkpoint_context(model: nn.Module):
    """Set ``preserve_rng_state=False`` on all checkpointed modules during graph capture."""
    saved: list[tuple[nn.Module, object]] = []
    for mod in model.modules():
        fn = getattr(mod, "_gradient_checkpointing_func", None)
        if fn is not None:
            saved.append((mod, fn))
            mod._gradient_checkpointing_func = functools.partial(fn, preserve_rng_state=False)
    try:
        yield
    finally:
        for mod, fn in saved:
            mod._gradient_checkpointing_func = fn


def _single_document_varlen_cond(
    inputs: dict, batch: int, seq_len: int
) -> tuple[bool, torch.Tensor | None]:
    """Check Halo's single-document ``emit_varlen_one_document=True`` keys on ``batch == 1`` rows without host sync.
    Returns ``(shape_ok, bool_cond_or_None)``."""
    cu_q = inputs.get("cu_seq_lens_q")
    cu_k = inputs.get("cu_seq_lens_k")
    mq = inputs.get("max_length_q")
    mk = inputs.get("max_length_k")
    if cu_q is None and cu_k is None and mq is None and mk is None:
        return True, None
    if batch != 1 or cu_q is None or cu_k is None:
        return False, None
    if not (isinstance(cu_q, torch.Tensor) and isinstance(cu_k, torch.Tensor)):
        return False, None
    if cu_q.shape != (2,) or cu_k.shape != (2,):
        return False, None
    if not (isinstance(mq, int) and isinstance(mk, int) and mq == seq_len and mk == seq_len):
        return False, None
    cond = (cu_q[0] == 0) & (cu_q[1] == seq_len) & (cu_k[0] == 0) & (cu_k[1] == seq_len)
    return True, cond


def _single_document_varlen_ok(inputs: dict, batch: int, seq_len: int) -> bool:
    """Allow Halo's single-document ``emit_varlen_one_document=True`` keys on ``batch == 1`` rows only when they
    describe one unpadded document ``[0, seq_len]``; reject multi-document packed or padded varlen sets."""
    shape_ok, cond = _single_document_varlen_cond(inputs, batch, seq_len)
    if not shape_ok:
        return False
    return True if cond is None else bool(cond.item())


@dataclass
class _CapturedGraph:
    """Single full-step captured CUDA Graph (non-Muse-Glimmer fallback)."""

    key: tuple
    graph: torch.cuda.CUDAGraph
    static_input_ids: torch.Tensor
    static_labels: torch.Tensor
    static_num_items: torch.Tensor | None
    static_loss: torch.Tensor
    static_metrics: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    trainable_params: tuple[nn.Parameter, ...]
    static_grads: tuple[torch.Tensor, ...]
    philox_counter: torch.Tensor | None = None


@dataclass
class _CapturedSplitGraph:
    """Split-CG: Graph 1 (backbone fwd) + eager active-token-compacted ``lm_head`` + Graph 2 (backbone bwd)."""

    key: tuple
    graph_fwd: torch.cuda.CUDAGraph
    graph_bwd: torch.cuda.CUDAGraph
    pool: object
    base_model: nn.Module
    static_input_ids: torch.Tensor
    static_last_hidden: torch.Tensor
    static_d_hidden: torch.Tensor
    backbone_params: tuple[nn.Parameter, ...]
    static_grads: tuple[torch.Tensor, ...]
    head_params: tuple[nn.Parameter, ...]
    philox_counter: torch.Tensor


class StaticSFTCudaGraphRunner:
    """Per-trainer controller that captures and replays static-shape SFT steps via Split-CG (backbone-only
    CUDA Graphs + eager active-token-compacted LM head) or single-graph fallback."""

    def __init__(self, trainer, record_loss_metrics=None, *, max_recaptures: int = DEFAULT_MAX_RECAPTURES) -> None:
        self._trainer = trainer
        self._record_loss_metrics = record_loss_metrics
        self._max_recaptures: int = max(0, int(max_recaptures))
        self._recaptures: int = 0
        self._disabled: bool = not _cudagraph_enabled_by_env()
        self._eligible_static: bool | None = None
        self._shape_counts: dict[tuple, int] = {}
        self._captured: _CapturedGraph | _CapturedSplitGraph | None = None
        # Zero-sync CPU pre-verification cache populated by DistributedSFTTrainer._prepare_inputs().
        self._cpu_verified: tuple[int, int, tuple[int, ...], bool] | None = None
        self._cpu_active_idx: tuple[int, int, tuple[int, ...], torch.Tensor | None] | None = None

    def _release_captured(self) -> None:
        """Explicitly drop all captured graph references and reclaim CUDA memory."""
        if self._captured is not None:
            self._captured = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def check_cpu_batch_eligibility(self, cpu_inputs: dict) -> bool | None:
        """Verify mask, position_ids, and varlen keys on CPU BEFORE H2D transfer (eliminates per-step GPU sync!).
        Returns ``True``/``False`` when tensors are on CPU, or ``None`` if inputs are not CPU tensors."""
        if self._disabled or not isinstance(cpu_inputs, dict):
            return None
        if not set(cpu_inputs.keys()).issubset(_ALLOWED_INPUT_KEYS):
            return False
        input_ids = cpu_inputs.get("input_ids")
        labels = cpu_inputs.get("labels")
        if (
            not isinstance(input_ids, torch.Tensor)
            or not isinstance(labels, torch.Tensor)
            or input_ids.device.type != "cpu"
            or input_ids.ndim != 2
            or labels.shape != input_ids.shape
        ):
            return None
        batch, seq_len = input_ids.shape
        if batch * seq_len == 0:
            return False
        attn_mask = cpu_inputs.get("attention_mask")
        if attn_mask is not None:
            if not isinstance(attn_mask, torch.Tensor) or attn_mask.shape != input_ids.shape:
                return False
            if attn_mask.device.type != "cpu":
                return None
            if not bool(attn_mask.all().item()):
                return False
        pos_ids = cpu_inputs.get("position_ids")
        if pos_ids is not None:
            if not isinstance(pos_ids, torch.Tensor) or pos_ids.ndim != 2 or pos_ids.shape[1] != seq_len:
                return False
            if pos_ids.device.type != "cpu":
                return None
            expected = torch.arange(seq_len, dtype=pos_ids.dtype).unsqueeze(0)
            if not bool((pos_ids == expected).all().item()):
                return False
        cu_q = cpu_inputs.get("cu_seq_lens_q")
        cu_k = cpu_inputs.get("cu_seq_lens_k")
        if (isinstance(cu_q, torch.Tensor) and cu_q.device.type != "cpu") or (
            isinstance(cu_k, torch.Tensor) and cu_k.device.type != "cpu"
        ):
            return None
        return _single_document_varlen_ok(cpu_inputs, batch, seq_len)

    def prepare_cpu_batch_hints(self, cpu_inputs: dict, prepared_inputs: dict) -> None:
        """Called by ``DistributedSFTTrainer._prepare_inputs``: records CPU-verified CG eligibility and
        asynchronously transfers CPU-precomputed ``active_idx`` for zero-sync active-token compaction."""
        self._cpu_verified = None
        self._cpu_active_idx = None
        if self._disabled or not isinstance(cpu_inputs, dict) or not isinstance(prepared_inputs, dict):
            return
        cpu_ok = self.check_cpu_batch_eligibility(cpu_inputs)
        prep_ids = prepared_inputs.get("input_ids")
        if cpu_ok is not None and isinstance(prep_ids, torch.Tensor):
            self._cpu_verified = (id(prep_ids), prep_ids.data_ptr(), tuple(prep_ids.shape), cpu_ok)

        # Precompute active_idx on CPU for Split-CG lm_head compaction (zero GPU nonzero() sync!).
        cpu_labels = cpu_inputs.get("labels")
        prep_labels = prepared_inputs.get("labels")
        if (
            cpu_ok is True
            and isinstance(cpu_labels, torch.Tensor)
            and cpu_labels.device.type == "cpu"
            and cpu_labels.ndim == 2
            and cpu_labels.shape[1] > 1
            and isinstance(prep_labels, torch.Tensor)
            and prep_labels.shape == cpu_labels.shape
        ):
            shifted = cpu_labels[:, 1:].reshape(-1)
            active_cpu = (shifted != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
            if active_cpu.numel() < shifted.numel():
                active_dev = (
                    active_cpu.to(device=prep_labels.device, non_blocking=True)
                    if prep_labels.is_cuda
                    else active_cpu
                )
            else:
                active_dev = None
            self._cpu_active_idx = (id(prep_labels), prep_labels.data_ptr(), tuple(prep_labels.shape), active_dev)

    def _pop_precomputed_active_idx(self, labels: torch.Tensor) -> torch.Tensor | None:
        cached = self._cpu_active_idx
        self._cpu_active_idx = None
        if cached is not None and cached[0] == id(labels) and cached[1] == labels.data_ptr() and cached[2] == tuple(labels.shape):
            return cached[3]
        return None

    def _check_static_eligibility(self, model: nn.Module) -> bool:
        if self._eligible_static is not None:
            return self._eligible_static
        t = self._trainer
        cfg = t.parallelism_config
        ok = (
            torch.cuda.is_available()
            and t.accelerator.num_processes == 1
            and t.args.n_gpu <= 1
            and t.args.gradient_accumulation_steps == 1
            and not t._fsdp_wrapped
            and t._pp_runner is None
            and not cfg.is_cp_mode
            and not cfg.has_ep_group
            and not cfg.is_tp_mode
            and not cfg.is_expert_tp_mode
            and getattr(t.accelerator, "scaler", None) is None
            and not getattr(t.args, "fp16", False)
            and not getattr(t.args, "use_liger_kernel", False)
            and not getattr(t, "aux_loss_enabled", False)
            and getattr(t, "label_smoother", None) is None
            and getattr(t, "compute_loss_func", None) is None
            and getattr(t, "_model_supports_halo_fused_head", False)
            and not getattr(t, "LOSS_READS_LOGITS", False)
            and _attention_dropouts_zero(model)
        )
        self._eligible_static = bool(ok)
        if not ok:
            self._disabled = True
        return self._eligible_static

    def _batch_key_if_eligible(self, model: nn.Module, inputs: dict, num_items_in_batch) -> tuple | None:
        if not self._trainer.accelerator.sync_gradients:
            return None
        if not set(inputs.keys()).issubset(_ALLOWED_INPUT_KEYS):
            return None
        input_ids = inputs.get("input_ids")
        labels = inputs.get("labels")
        if (
            not isinstance(input_ids, torch.Tensor)
            or not isinstance(labels, torch.Tensor)
            or input_ids.ndim != 2
            or labels.shape != input_ids.shape
        ):
            return None
        batch, seq_len = input_ids.shape
        if batch * seq_len == 0 or batch * seq_len > _max_cudagraph_tokens(input_ids.device):
            return None

        # Fast path: reuse CPU pre-verification from _prepare_inputs (ZERO GPU kernels, ZERO host sync!).
        cached = self._cpu_verified
        self._cpu_verified = None
        if (
            cached is not None
            and cached[0] == id(input_ids)
            and cached[1] == input_ids.data_ptr()
            and cached[2] == (batch, seq_len)
        ):
            if not cached[3]:
                return None
            return (batch, seq_len, input_ids.dtype, labels.dtype, num_items_in_batch is not None)

        # Fallback path (direct caller without _prepare_inputs): verify tensors directly.
        cond: torch.Tensor | None = None
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            if not isinstance(attn_mask, torch.Tensor) or attn_mask.shape != input_ids.shape:
                return None
            cond = attn_mask.all()
        pos_ids = inputs.get("position_ids")
        if pos_ids is not None:
            if not isinstance(pos_ids, torch.Tensor) or pos_ids.ndim != 2 or pos_ids.shape[1] != seq_len:
                return None
            expected = torch.arange(seq_len, device=pos_ids.device, dtype=pos_ids.dtype).unsqueeze(0)
            pos_ok = (pos_ids == expected).all()
            cond = pos_ok if cond is None else (cond & pos_ok)
        varlen_shape_ok, varlen_cond = _single_document_varlen_cond(inputs, batch, seq_len)
        if not varlen_shape_ok:
            return None
        if varlen_cond is not None:
            if cond is not None and varlen_cond.device != cond.device:
                varlen_cond = varlen_cond.to(cond.device)
            cond = varlen_cond if cond is None else (cond & varlen_cond)
        if cond is not None and not bool(cond.item()):
            return None
        return (batch, seq_len, input_ids.dtype, labels.dtype, num_items_in_batch is not None)

    def _capture_split(
        self, model: nn.Module, key: tuple, inputs: dict, num_items_in_batch
    ) -> _CapturedSplitGraph | None:
        """Capture Split-CG: Graph 1 (backbone fwd) + Graph 2 (backbone bwd) sharing one graph memory pool,
        with eager active-token-compacted ``fused_softcap_linear_ce_direct_bwd`` running between them."""
        base = base_transformers_model(model)
        head_param_ids = {id(p) for p in base.lm_head.parameters()}
        backbone_params = tuple(p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids)
        head_params = tuple(p for p in base.lm_head.parameters() if p.requires_grad)
        if not backbone_params or not backbone_params[0].is_cuda:
            self._disabled = True
            return None
        device = backbone_params[0].device

        static_input_ids = None
        static_grads = None
        static_grads_list = None
        static_last_hidden = None
        static_d_hidden = None
        philox_counter = None
        graph_fwd = None
        graph_bwd = None
        pool = None
        bb_out = None

        try:
            gc.collect()
            static_input_ids = inputs["input_ids"].to(device=device).detach().clone()
            sample_labels = inputs["labels"].to(device=device).detach()
            static_grads = tuple(torch.zeros_like(p) for p in backbone_params)
            static_grads_list = list(static_grads)
            # Initialize GPU Philox counter from PyTorch RNG so each run is unique and every replay advances +1.
            philox_counter = torch.empty((1,), dtype=torch.int64, device=device).random_()
            # Safe to disable checkpoint RNG save/restore when all non-LoRA dropouts are 0 (Philox counter handles LoRA!).
            use_no_rng_ckpt = _all_non_lora_dropouts_zero(model)
            text_cfg = base.config.text_config

            for p, sg in zip(backbone_params, static_grads, strict=True):
                p.grad = sg
            for hp in head_params:
                hp.grad = None

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device=device))

            # 2 warmup iterations on side stream to settle Triton/cuBLAS workspaces and allocate static_d_hidden.
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.stream(stream), philox_seed_context(philox_counter), ckpt_ctx:
                for _ in range(2):
                    torch._foreach_zero_(static_grads_list)
                    philox_counter.add_(1)
                    with self._trainer.compute_loss_context_manager():
                        bb_out = base.model(input_ids=static_input_ids, use_cache=False)
                        h_w = bb_out.last_hidden_state
                    if static_d_hidden is None:
                        static_d_hidden = torch.zeros_like(h_w)
                    with self._trainer.compute_loss_context_manager():
                        fused_softcap_linear_ce_direct_bwd(
                            h_w.detach(),
                            base.lm_head.weight,
                            sample_labels,
                            static_d_hidden,
                            bias=base.lm_head.bias,
                            logit_scale=text_cfg.output_multiplier,
                            softcap=text_cfg.final_logit_softcapping,
                            ignore_index=LABEL_IGNORE_INDEX,
                            num_items_in_batch=num_items_in_batch,
                            shift=True,
                        )
                    h_w.backward(static_d_hidden)
                    del h_w, bb_out
                    bb_out = None
                    torch._foreach_zero_(static_grads_list)
                    for hp in head_params:
                        hp.grad = None

            torch.cuda.current_stream(device=device).wait_stream(stream)
            torch.cuda.synchronize(device)

            # Shared memory pool: Graph 1 allocates saved activations inside `pool`; Graph 2 reads them from `pool`.
            pool = torch.cuda.graph_pool_handle()

            # Capture Graph 1: Backbone Forward (input_ids -> static_last_hidden)
            graph_fwd = torch.cuda.CUDAGraph()
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.graph(graph_fwd, pool=pool, stream=stream), philox_seed_context(philox_counter), ckpt_ctx:
                torch._foreach_zero_(static_grads_list)
                philox_counter.add_(1)
                with self._trainer.compute_loss_context_manager():
                    bb_out = base.model(input_ids=static_input_ids, use_cache=False)
                    static_last_hidden = bb_out.last_hidden_state

            static_last_hidden_detached = static_last_hidden.detach()

            # Capture Graph 2: Backbone Backward (static_last_hidden.backward(static_d_hidden))
            graph_bwd = torch.cuda.CUDAGraph()
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.graph(graph_bwd, pool=pool, stream=stream), philox_seed_context(philox_counter), ckpt_ctx:
                static_last_hidden.backward(static_d_hidden)

            # Drop autograd handle after Graph 2 finishes consuming it; static_last_hidden_detached keeps output buffer.
            del static_last_hidden, bb_out
            static_last_hidden = None
            bb_out = None

            cap = _CapturedSplitGraph(
                key=key,
                graph_fwd=graph_fwd,
                graph_bwd=graph_bwd,
                pool=pool,
                base_model=base,
                static_input_ids=static_input_ids,
                static_last_hidden=static_last_hidden_detached,
                static_d_hidden=static_d_hidden,
                backbone_params=backbone_params,
                static_grads=static_grads,
                head_params=head_params,
                philox_counter=philox_counter,
            )
            logger.info(
                f"Captured Split-CG backbone CUDA graphs (fwd + eager compacted lm_head + bwd) for "
                f"shape=({key[0]}, {key[1]}) ({len(backbone_params)} backbone trainable params)"
            )
            return cap
        except Exception as exc:
            logger.warning(f"Split-CG CUDA graph capture failed ({type(exc).__name__}: {exc}); cleaning up and using eager.")
            for p in backbone_params:
                p.grad = None
            for hp in head_params:
                hp.grad = None
            del (
                static_input_ids,
                static_grads,
                static_grads_list,
                static_last_hidden,
                static_d_hidden,
                philox_counter,
                graph_fwd,
                graph_bwd,
                pool,
                bb_out,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._disabled = True
            return None

    def _capture_single(self, model: nn.Module, key: tuple, inputs: dict, num_items_in_batch) -> _CapturedGraph | None:
        """Fallback single full-step CUDA Graph capture for non-Muse-Glimmer models."""
        trainable_params = tuple(p for p in model.parameters() if p.requires_grad)
        if not trainable_params or not trainable_params[0].is_cuda:
            self._disabled = True
            return None
        device = trainable_params[0].device

        static_input_ids = None
        static_labels = None
        static_num_items = None
        static_grads = None
        static_grads_list = None
        philox_counter = None
        graph = None

        try:
            gc.collect()
            static_input_ids = inputs["input_ids"].to(device=device).detach().clone()
            static_labels = inputs["labels"].to(device=device).detach().clone()
            has_num_items = num_items_in_batch is not None
            if has_num_items:
                static_num_items = torch.empty((), dtype=torch.float32, device=device)
                if isinstance(num_items_in_batch, torch.Tensor):
                    static_num_items.copy_(num_items_in_batch.to(device=device, dtype=torch.float32))
                else:
                    static_num_items.fill_(float(num_items_in_batch))

            static_grads = tuple(torch.zeros_like(p) for p in trainable_params)
            static_grads_list = list(static_grads)
            philox_counter = torch.empty((1,), dtype=torch.int64, device=device).random_()
            use_no_rng_ckpt = _all_dropouts_zero(model) or (
                philox_lora_enabled() and _all_non_lora_dropouts_zero(model)
            )

            def _forward_and_backward(s_ids, s_lbl, s_num, s_grads, p_ctr):
                torch._foreach_zero_(s_grads)
                p_ctr.add_(1)
                kwargs = {
                    "input_ids": s_ids,
                    "labels": s_lbl,
                    "use_cache": False,
                    "skip_logits": True,
                }
                if s_num is not None:
                    kwargs["num_items_in_batch"] = s_num
                with self._trainer.compute_loss_context_manager():
                    outputs = model(**kwargs)
                    loss = outputs.loss
                loss.backward()
                return loss, getattr(outputs, "_halo_token_metrics", None)

            for p, sg in zip(trainable_params, static_grads, strict=True):
                p.grad = sg
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device=device))
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.stream(stream), philox_seed_context(philox_counter), ckpt_ctx:
                for _ in range(2):
                    loss_w, _ = _forward_and_backward(
                        static_input_ids, static_labels, static_num_items, static_grads_list, philox_counter
                    )
                    del loss_w
                    torch._foreach_zero_(static_grads_list)
            torch.cuda.current_stream(device=device).wait_stream(stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.graph(graph, stream=stream), philox_seed_context(philox_counter), ckpt_ctx:
                static_loss, static_metrics = _forward_and_backward(
                    static_input_ids, static_labels, static_num_items, static_grads_list, philox_counter
                )

            cap = _CapturedGraph(
                key=key,
                graph=graph,
                static_input_ids=static_input_ids,
                static_labels=static_labels,
                static_num_items=static_num_items,
                static_loss=static_loss.detach(),
                static_metrics=static_metrics,
                trainable_params=trainable_params,
                static_grads=static_grads,
                philox_counter=philox_counter,
            )
            logger.info(
                f"Captured static-shape SFT CUDA graph for shape=({key[0]}, {key[1]}) "
                f"({len(trainable_params)} trainable params)"
            )
            return cap
        except Exception as exc:
            logger.warning(f"Static-shape SFT CUDA graph capture failed ({type(exc).__name__}: {exc}); using eager.")
            for p in trainable_params:
                p.grad = None
            del static_input_ids, static_labels, static_num_items, static_grads, static_grads_list, philox_counter, graph
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._disabled = True
            return None

    def _capture(
        self, model: nn.Module, key: tuple, inputs: dict, num_items_in_batch
    ) -> _CapturedGraph | _CapturedSplitGraph | None:
        if _can_use_split_cg(model):
            return self._capture_split(model, key, inputs, num_items_in_batch)
        return self._capture_single(model, key, inputs, num_items_in_batch)

    def _copy_single_inputs(self, cap: _CapturedGraph, inputs: dict, num_items_in_batch) -> None:
        cap.static_input_ids.copy_(inputs["input_ids"], non_blocking=True)
        cap.static_labels.copy_(inputs["labels"], non_blocking=True)
        if cap.static_num_items is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                cap.static_num_items.copy_(num_items_in_batch, non_blocking=True)
            else:
                cap.static_num_items.fill_(float(num_items_in_batch))

    def _emit_metrics(self, metrics_tuple, input_ids: torch.Tensor, labels: torch.Tensor) -> None:
        if self._record_loss_metrics is None:
            return

        class _MetricsStub:
            logits = None
            token_accuracy = None
            aux_loss = None
            mtp_loss_split = None
            mtp_acceptance = None

            def __init__(self, m):
                self._halo_token_metrics = m

        self._record_loss_metrics(
            self._trainer._loss_metrics["train"],
            _MetricsStub(metrics_tuple),
            {"input_ids": input_ids},
            labels,
            cp_shard=None,
            training=True,
        )

    def _replay_split(self, cap: _CapturedSplitGraph, inputs: dict, num_items_in_batch) -> torch.Tensor:
        cap.static_input_ids.copy_(inputs["input_ids"], non_blocking=True)
        for p, sg in zip(cap.backbone_params, cap.static_grads, strict=True):
            p.grad = sg
        for hp in cap.head_params:
            hp.grad = None

        # 1. Backbone forward (Graph 1)
        cap.graph_fwd.replay()

        # 2. Eager active-token-compacted LM head (adaptive chunk size, zero-copy d_hidden into static_d_hidden)
        labels = inputs["labels"]
        active_idx = self._pop_precomputed_active_idx(labels)
        if not labels.is_cuda:
            labels = labels.to(device=cap.static_input_ids.device, non_blocking=True)
        base = cap.base_model
        text_cfg = base.config.text_config
        with self._trainer.compute_loss_context_manager():
            loss, correct, entropy, tokens = fused_softcap_linear_ce_direct_bwd(
                cap.static_last_hidden,
                base.lm_head.weight,
                labels,
                cap.static_d_hidden,
                bias=base.lm_head.bias,
                logit_scale=text_cfg.output_multiplier,
                softcap=text_cfg.final_logit_softcapping,
                ignore_index=LABEL_IGNORE_INDEX,
                num_items_in_batch=num_items_in_batch,
                shift=True,
                precomputed_active_idx=active_idx,
            )

        # 3. Backbone backward (Graph 2)
        cap.graph_bwd.replay()

        self._emit_metrics((correct, entropy, tokens), cap.static_input_ids, labels)
        return loss.detach()

    def _replay_single(self, cap: _CapturedGraph, inputs: dict, num_items_in_batch) -> torch.Tensor:
        self._copy_single_inputs(cap, inputs, num_items_in_batch)
        for p, sg in zip(cap.trainable_params, cap.static_grads, strict=True):
            p.grad = sg
        cap.graph.replay()
        cloned_metrics = tuple(t.clone() for t in cap.static_metrics) if cap.static_metrics is not None else None
        self._emit_metrics(cloned_metrics, cap.static_input_ids, cap.static_labels)
        return cap.static_loss.detach().clone()

    def try_step(self, model: nn.Module, inputs: dict, num_items_in_batch=None) -> torch.Tensor | None:
        """Run forward + loss + backward via captured CUDA Graph(s) if eligible; return detached scalar loss
        or ``None`` to fall back to eager."""
        if self._disabled or not self._check_static_eligibility(model):
            return None
        key = self._batch_key_if_eligible(model, inputs, num_items_in_batch)
        if key is None:
            return None

        count = self._shape_counts.get(key, 0) + 1
        self._shape_counts[key] = count
        if count < 3:
            return None

        model.train()
        if self._captured is None or self._captured.key != key:
            is_recapture = self._captured is not None
            if is_recapture:
                if self._recaptures >= self._max_recaptures:
                    logger.warning(
                        f"Static-shape SFT CUDA graph shape changed to ({key[0]}, {key[1]}) after reaching "
                        f"max_recaptures={self._max_recaptures}; disabling CUDA graphs to prevent thrashing."
                    )
                    self._release_captured()
                    self._disabled = True
                    return None
                self._recaptures += 1
            self._release_captured()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._captured = self._capture(model, key, inputs, num_items_in_batch)
            if self._captured is None:
                return None

        cap = self._captured
        if isinstance(cap, _CapturedSplitGraph):
            return self._replay_split(cap, inputs, num_items_in_batch)
        return self._replay_single(cap, inputs, num_items_in_batch)
