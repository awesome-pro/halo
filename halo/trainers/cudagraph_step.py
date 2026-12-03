"""Static-shape CUDA Graph capture for single-GPU SFT forward + loss + backward on small/medium batches
(``B * S <= 16384``), eliminating Python dispatch overhead while keeping checkpointing, loss parity, metrics,
gradient clipping, and optimizer steps intact."""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

MAX_CUDAGRAPH_TOKENS = 16384
_LARGE_MEM_CUDAGRAPH_TOKENS = 32768
_LARGE_MEM_GIB_THRESHOLD = 120.0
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


@contextlib.contextmanager
def _no_rng_checkpoint_context(model: nn.Module):
    """Set ``preserve_rng_state=False`` on all checkpointed modules during graph capture (exact when dropouts are 0)."""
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
    Returns ``(shape_ok, device_bool_cond_or_None)``."""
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
    key: tuple
    graph: torch.cuda.CUDAGraph
    static_input_ids: torch.Tensor
    static_labels: torch.Tensor
    static_num_items: torch.Tensor | None
    static_loss: torch.Tensor
    static_metrics: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    trainable_params: tuple[nn.Parameter, ...]
    static_grads: tuple[torch.Tensor, ...]


class StaticSFTCudaGraphRunner:
    """Per-trainer controller that captures and replays ``forward + loss + backward`` for repeated static shapes."""

    def __init__(self, trainer, record_loss_metrics=None) -> None:
        self._trainer = trainer
        self._record_loss_metrics = record_loss_metrics
        self._disabled: bool = not _cudagraph_enabled_by_env()
        self._eligible_static: bool | None = None
        self._shape_counts: dict[tuple, int] = {}
        self._captured: _CapturedGraph | None = None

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

    def _copy_inputs(self, cap: _CapturedGraph, inputs: dict, num_items_in_batch) -> None:
        cap.static_input_ids.copy_(inputs["input_ids"], non_blocking=True)
        cap.static_labels.copy_(inputs["labels"], non_blocking=True)
        if cap.static_num_items is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                cap.static_num_items.copy_(num_items_in_batch, non_blocking=True)
            else:
                cap.static_num_items.fill_(float(num_items_in_batch))

    def _capture(self, model: nn.Module, key: tuple, inputs: dict, num_items_in_batch) -> _CapturedGraph | None:
        trainable_params = tuple(p for p in model.parameters() if p.requires_grad)
        if not trainable_params or not trainable_params[0].is_cuda:
            self._disabled = True
            return None
        device = trainable_params[0].device

        static_input_ids = inputs["input_ids"].to(device=device).detach().clone()
        static_labels = inputs["labels"].to(device=device).detach().clone()
        has_num_items = num_items_in_batch is not None
        static_num_items = None
        if has_num_items:
            static_num_items = torch.empty((), dtype=torch.float32, device=device)
            if isinstance(num_items_in_batch, torch.Tensor):
                static_num_items.copy_(num_items_in_batch.to(device=device, dtype=torch.float32))
            else:
                static_num_items.fill_(float(num_items_in_batch))

        static_grads = tuple(torch.zeros_like(p) for p in trainable_params)
        static_grads_list = list(static_grads)
        use_no_rng_ckpt = _all_dropouts_zero(model)

        def _forward_and_backward():
            torch._foreach_zero_(static_grads_list)
            kwargs = {
                "input_ids": static_input_ids,
                "labels": static_labels,
                "use_cache": False,
                "skip_logits": True,
            }
            if static_num_items is not None:
                kwargs["num_items_in_batch"] = static_num_items
            with self._trainer.compute_loss_context_manager():
                outputs = model(**kwargs)
                loss = outputs.loss
            loss.backward()
            return loss, getattr(outputs, "_halo_token_metrics", None)

        try:
            gc.collect()
            for p, sg in zip(trainable_params, static_grads, strict=True):
                p.grad = sg
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device=device))
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.stream(stream), ckpt_ctx:
                for _ in range(2):
                    loss_w, _ = _forward_and_backward()
                    del loss_w
                    torch._foreach_zero_(static_grads_list)
            torch.cuda.current_stream(device=device).wait_stream(stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            ckpt_ctx = _no_rng_checkpoint_context(model) if use_no_rng_ckpt else contextlib.nullcontext()
            with torch.cuda.graph(graph, stream=stream), ckpt_ctx:
                static_loss, static_metrics = _forward_and_backward()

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
            self._disabled = True
            return None

    def try_step(self, model: nn.Module, inputs: dict, num_items_in_batch=None) -> torch.Tensor | None:
        """Run forward + loss + backward via captured CUDA Graph if eligible; return detached scalar loss or ``None``."""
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
            self._captured = None
            torch.cuda.synchronize()
            self._captured = self._capture(model, key, inputs, num_items_in_batch)
            if self._captured is None:
                return None

        cap = self._captured
        self._copy_inputs(cap, inputs, num_items_in_batch)
        for p, sg in zip(cap.trainable_params, cap.static_grads, strict=True):
            p.grad = sg
        cap.graph.replay()

        class _MetricsStub:
            logits = None
            token_accuracy = None
            aux_loss = None
            mtp_loss_split = None
            mtp_acceptance = None

            def __init__(self, metrics_tuple):
                self._halo_token_metrics = metrics_tuple

        cloned_metrics = tuple(t.clone() for t in cap.static_metrics) if cap.static_metrics is not None else None
        if self._record_loss_metrics is not None:
            self._record_loss_metrics(
                self._trainer._loss_metrics["train"],
                _MetricsStub(cloned_metrics),
                {"input_ids": cap.static_input_ids},
                cap.static_labels,
                cp_shard=None,
                training=True,
            )
        return cap.static_loss.detach().clone()
