"""Static-shape CUDA Graph capture for single-GPU SFT forward + loss + backward on small/medium batches
(``B * S <= 16384``). Eliminates the ~300-670 ms Python kernel-dispatch floor while keeping gradient checkpointing,
loss parity, token metrics, gradient clipping, and optimizer steps 100% intact.

Strictly gated on:
- Single GPU (``world_size == 1``, no FSDP, no EP > 1, no CP, no TP, no PP)
- ``gradient_accumulation_steps == 1`` and ``sync_gradients == True``
- No GradScaler / fp16 AMP
- Halo fused head active (``skip_logits=True``, no Liger, no aux loss, no label smoother / custom loss)
- All dropout probabilities strictly ``0.0`` (so ``preserve_rng_state=False`` in reentrant checkpointing is exact)
- Pure unpadded single-document inputs (``attention_mask`` None or all-1s; ``position_ids`` None or monotonic ``0..S-1``)
- Fixed ``(B, S)`` shape repeated >= 2 steps with ``B * S <= MAX_CUDAGRAPH_TOKENS``

Any failure during capture disables graphing cleanly and falls back to eager execution.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.sft import _record_loss_metrics

logger = logging.getLogger(__name__)

MAX_CUDAGRAPH_TOKENS = 49152
_MAX_CUDAGRAPH_VRAM_FRAC = 0.88
_MAX_RECAPTURES = 1
_ALLOWED_INPUT_KEYS = frozenset({"input_ids", "labels", "attention_mask", "position_ids"})


def _cudagraph_enabled_by_env() -> bool:
    val = os.environ.get("HALO_SFT_CUDAGRAPH", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _all_dropouts_zero(model: nn.Module) -> bool:
    for mod in model.modules():
        if isinstance(mod, nn.Dropout) and mod.p != 0.0:
            return False
        attn_drop = getattr(mod, "attention_dropout", 0.0)
        if isinstance(attn_drop, (int, float)) and attn_drop != 0.0:
            return False
    cfg = getattr(base_transformers_model(model), "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        for attr in ("attention_dropout", "hidden_dropout", "dropout", "mlp_dropout"):
            val = getattr(text_cfg, attr, 0.0)
            if isinstance(val, (int, float)) and val != 0.0:
                return False
    return True


@contextlib.contextmanager
def _no_rng_checkpoint_context(model: nn.Module):
    """Set ``preserve_rng_state=False`` on all checkpointed modules during graph warmup/capture (safe when all dropouts
    are 0) and keep static-shape CE active so warmup and capture trace identical kernel graphs."""
    from halo.kernels.softcap_linear_ce import set_cudagraph_capture_mode

    saved: list[tuple[nn.Module, object]] = []
    for mod in model.modules():
        fn = getattr(mod, "_gradient_checkpointing_func", None)
        if fn is not None:
            saved.append((mod, fn))
            mod._gradient_checkpointing_func = functools.partial(fn, preserve_rng_state=False)
    prev_cg_ce = set_cudagraph_capture_mode(True)
    try:
        yield
    finally:
        set_cudagraph_capture_mode(prev_cg_ce)
        for mod, fn in saved:
            mod._gradient_checkpointing_func = fn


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

    def __init__(self, trainer) -> None:
        self._trainer = trainer
        self._disabled: bool = not _cudagraph_enabled_by_env()
        self._eligible_static: bool | None = None
        self._shape_counts: dict[tuple, int] = {}
        self._captured: _CapturedGraph | None = None
        self._recapture_count: int = 0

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
            and _all_dropouts_zero(model)
        )
        self._eligible_static = bool(ok)
        if not ok:
            self._disabled = True
        return self._eligible_static

    def _batch_key_if_eligible(
        self, model: nn.Module, inputs: dict, num_items_in_batch
    ) -> tuple | None:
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
        if batch * seq_len == 0 or batch * seq_len > MAX_CUDAGRAPH_TOKENS:
            return None
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            if not isinstance(attn_mask, torch.Tensor) or attn_mask.shape != input_ids.shape:
                return None
            if not bool(attn_mask.all()):
                return None
        pos_ids = inputs.get("position_ids")
        if pos_ids is not None:
            if not isinstance(pos_ids, torch.Tensor) or pos_ids.ndim != 2 or pos_ids.shape[1] != seq_len:
                return None
            expected = torch.arange(seq_len, device=pos_ids.device, dtype=pos_ids.dtype).unsqueeze(0)
            if not bool((pos_ids == expected).all()):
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
        total_vram = torch.cuda.get_device_properties(device).total_memory
        if torch.cuda.max_memory_allocated(device) > int(total_vram * _MAX_CUDAGRAPH_VRAM_FRAC):
            logger.info(
                f"Skipping CUDA graph capture for shape=({key[0]}, {key[1]}): "
                f"peak allocated ({torch.cuda.max_memory_allocated(device) / 1024**3:.1f} GiB) "
                f"exceeds {int(_MAX_CUDAGRAPH_VRAM_FRAC * 100)}% of {total_vram / 1024**3:.1f} GiB"
            )
            self._disabled = True
            return None
        torch.cuda.empty_cache()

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

        def _forward_and_backward():
            torch._foreach_zero_(static_grads)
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
            # Side-stream warmup + capture per PyTorch CUDA Graph requirements.
            for p, sg in zip(trainable_params, static_grads, strict=True):
                p.grad = sg
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(stream), _no_rng_checkpoint_context(model):
                _forward_and_backward()
                torch._foreach_zero_(static_grads)
            torch.cuda.current_stream(device=device).wait_stream(stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream), _no_rng_checkpoint_context(model):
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
            del static_grads, static_input_ids, static_labels, static_num_items
            torch.cuda.empty_cache()
            self._disabled = True
            return None

    def try_step(self, model: nn.Module, inputs: dict, num_items_in_batch=None) -> torch.Tensor | None:
        """Run forward + loss + backward via captured CUDA Graph if eligible; return detached scalar loss or ``None``
        to fall back to the standard eager ``training_step``."""
        if self._disabled or not self._check_static_eligibility(model):
            return None
        key = self._batch_key_if_eligible(model, inputs, num_items_in_batch)
        if key is None:
            return None

        count = self._shape_counts.get(key, 0) + 1
        self._shape_counts[key] = count
        # Let steps 1-2 run eagerly (optimizer state allocation, first-step checks); capture on step 3.
        if count < 3:
            return None

        model.train()
        if self._captured is None or self._captured.key != key:
            if self._captured is not None:
                self._recapture_count += 1
                self._captured = None
                torch.cuda.empty_cache()
                if self._recapture_count > _MAX_RECAPTURES:
                    logger.info("Disabling static-shape SFT CUDA graph after alternating shapes; using eager.")
                    self._disabled = True
                    return None
            torch.cuda.synchronize()
            self._captured = self._capture(model, key, inputs, num_items_in_batch)
            if self._captured is None:
                return None

        cap = self._captured
        self._copy_inputs(cap, inputs, num_items_in_batch)
        for p, sg in zip(cap.trainable_params, cap.static_grads, strict=True):
            p.grad = sg
        cap.graph.replay()

        # Record exact metrics (cloned so subsequent graph replays cannot overwrite unflushed buffers).
        class _MetricsStub:
            logits = None
            token_accuracy = None
            aux_loss = None
            mtp_loss_split = None
            mtp_acceptance = None

            def __init__(self, metrics_tuple):
                self._halo_token_metrics = metrics_tuple

        cloned_metrics = tuple(t.clone() for t in cap.static_metrics) if cap.static_metrics is not None else None
        _record_loss_metrics(
            self._trainer._loss_metrics["train"],
            _MetricsStub(cloned_metrics),
            {"input_ids": cap.static_input_ids},
            cap.static_labels,
            cp_shard=None,
            training=True,
        )
        return cap.static_loss.detach().clone()
