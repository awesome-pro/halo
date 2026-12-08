"""Single-RPC streamed packed broadcast driver for :class:`~halo.weight_sync.clients.vllm.VLLMWeightSyncClient`.

Pre-declares the BF16 hub manifest in one ``/update_weights`` RPC while overlapping session open with initial EP
gathers, streaming packed buffers through rotating GPU ring slabs with GPU-event handoff."""

from __future__ import annotations

import contextlib
import math
from collections import deque
from collections.abc import Iterable, Sequence
from functools import partial

import torch

from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.collectives import collective_side_stream
from halo.runtime.consensus import DeferredRankFailure
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.transport.packed_broadcast import PACKED_NUM_BUFFERS, PackedBufferPlan, plan_packed_buffers

_MAX_INFLIGHT_BUFFERS = 8

ManifestEntry = tuple[str, torch.dtype, tuple[int, ...]]


def hub_param_name(name: str, ep_layers: dict[str, EPMoELayerBase]) -> str:
    """Resolve a parameter path through its owning EP layer's ``to_hub_key`` mapping in O(path depth)."""
    if not ep_layers:
        return name
    idx = name.find(".")
    while idx != -1:
        layer = ep_layers.get(name[:idx])
        if layer is not None:
            return f"{name[:idx]}.{layer.FAMILY.to_hub_key(name[idx + 1 :])}"
        idx = name.find(".", idx + 1)
    return name


def can_stream_to_vllm(
    sender: object,
    ep_layers: dict[str, EPMoELayerBase],
    *,
    is_peft: bool,
    has_conversions: bool,
    has_fp8_plan: bool,
    has_hand_sliced: bool,
    has_engine_buffers: bool,
) -> bool:
    """Whether ``sender`` and the model satisfy the single-RPC streamed packed broadcast contract."""
    if (
        not isinstance(sender, VLLMWeightSyncClient)
        or not sender.has_transport
        or "_broadcast_chunk" in sender.__dict__
        or sender._co_load_groups
        or is_peft
        or has_conversions
        or has_fp8_plan
        or has_hand_sliced
        or has_engine_buffers
    ):
        return False
    return all(
        layer.expert_tp_size == 1
        and layer.FAMILY.expert_layout.kind is ExpertLayoutKind.INTERLEAVED_GLU
        and type(layer).start_gather_expert_state_dict is EPGatherMixin.start_gather_expert_state_dict
        and "start_gather_expert_state_dict" not in layer.__dict__
        for layer in ep_layers.values()
    )


def _ep_entry(
    params: dict[str, torch.nn.Parameter], ep_size: int, split_k: str, fused_k: str, hub_name: str
) -> ManifestEntry | None:
    if split_k in params:
        p = params[split_k]
        return (hub_name, p.dtype, (p.shape[0] * ep_size, *p.shape[1:-1], 2 * p.shape[-1]))
    if fused_k in params:
        p = params[fused_k]
        return (hub_name, p.dtype, (p.shape[0] * ep_size, *p.shape[1:]))
    return None


def build_vllm_manifest(
    ep_layers: dict[str, EPMoELayerBase],
    dense_params: Iterable[tuple[str, torch.nn.Parameter]],
) -> tuple[list[ManifestEntry], list[tuple[str, EPMoELayerBase, ManifestEntry, ManifestEntry]]]:
    """Emit each EP layer's ``[gate_up_proj, down_proj]`` pair first so every GPT-OSS layer fills one packed buffer
    cleanly, deferring tiny expert biases into the dense tail."""
    manifest: list[ManifestEntry] = []
    deferred_biases: list[ManifestEntry] = []
    ep_plan: list[tuple[str, EPMoELayerBase, ManifestEntry, ManifestEntry]] = []
    for layer_name, layer in ep_layers.items():
        params = dict(layer._base_expert_named_params())
        ep_size = layer.ep_config.ep_size

        def hub(key: str, ln: str = layer_name, ly: EPMoELayerBase = layer) -> str:
            return f"{ln}.{ly.FAMILY.to_hub_key(f'experts.{key}')}"

        gu = _ep_entry(params, ep_size, "gate_proj_gmm", "gate_up_proj_packed", hub("gate_up_proj")) or _ep_entry(
            params, ep_size, "", "gate_up_proj", hub("gate_up_proj")
        )
        dn = _ep_entry(params, ep_size, "", "down_proj", hub("down_proj"))
        assert gu is not None and dn is not None
        manifest.extend((gu, dn))
        ep_plan.append((layer_name, layer, gu, dn))
        gu_bias = _ep_entry(
            params, ep_size, "gate_proj_gmm_bias", "gate_up_proj_packed_bias", hub("gate_up_proj_bias")
        ) or _ep_entry(params, ep_size, "", "gate_up_proj_bias", hub("gate_up_proj_bias"))
        for bias in (
            gu_bias,
            _ep_entry(params, ep_size, "", "down_proj_bias", hub("down_proj_bias")),
        ):
            if bias is not None:
                deferred_biases.append(bias)
    manifest.extend(deferred_biases)
    manifest.extend((hub_param_name(name, ep_layers), p.dtype, tuple(p.shape)) for name, p in dense_params)
    return manifest, ep_plan


class PackedRingWriter:
    """Writes tensors in manifest order into rotating GPU ring slabs sized by :func:`plan_packed_buffers`."""

    def __init__(self, client: VLLMWeightSyncClient, plans: list[PackedBufferPlan], device: torch.device):
        self._client = client
        self._plans = plans
        self._device = device
        num_slots = min(len(plans), PACKED_NUM_BUFFERS)
        self._slabs: list[torch.Tensor | None] = [None] * num_slots
        self._slot_sizes = [max((p.nbytes for p in plans[s::num_slots]), default=0) for s in range(num_slots)]
        self._send_done: list[torch.cuda.Event | None] = [None] * num_slots
        self._inflight: deque[torch.cuda.Event] = deque()
        self._pending_sends: list[tuple[torch.Tensor, int, torch.cuda.Event | None]] = []
        self._buf_idx = 0
        self._slice_idx = 0

    @property
    def device(self) -> torch.device:
        return self._device

    def _submit(self, buf: torch.Tensor, slot: int, ready: torch.cuda.Event | None) -> None:
        done = self._client.send_streamed_buffer(buf, slot=slot, ready=ready)
        self._send_done[slot] = done
        if done is not None:
            self._inflight.append(done)
            if len(self._inflight) > _MAX_INFLIGHT_BUFFERS:
                self._client.wait_streamed_event(self._inflight.popleft())

    def _drain_pending_sends(self) -> None:
        if not self._pending_sends:
            return
        pending, self._pending_sends = self._pending_sends, []
        for buf, slot, ready in pending:
            self._submit(buf, slot, ready)

    def flush(self) -> None:
        """Dispatch any buffers pre-gathered while the session-open RPC was still in flight."""
        self._drain_pending_sends()

    def close(self) -> None:
        self._pending_sends.clear()
        self._slabs.clear()

    def _ensure_slab(self, slot: int, stream: torch.cuda.Stream | None, *, wait_slot: bool) -> torch.Tensor:
        if wait_slot and self._pending_sends and any(s == slot for _, s, _ in self._pending_sends):
            self._drain_pending_sends()
        slab = self._slabs[slot]
        if slab is None:
            # Allocate on default stream so freed slabs return to the training caching-allocator pool.
            slab = torch.empty(self._slot_sizes[slot], dtype=torch.uint8, device=self._device)
            self._slabs[slot] = slab
        if wait_slot and self._send_done[slot] is not None:
            if self._device.type == "cuda":
                (stream if stream is not None else torch.cuda.current_stream(self._device)).wait_event(
                    self._send_done[slot]
                )
            self._send_done[slot] = None
        if stream is not None and slab.is_cuda:
            slab.record_stream(stream)
        return slab

    def _slot_view(
        self, buf_idx: int, slice_idx: int, entry: ManifestEntry, stream: torch.cuda.Stream | None, align: int
    ) -> torch.Tensor | None:
        expected, offset, nbytes = self._plans[buf_idx].slices[slice_idx]
        if expected != entry[0]:
            raise RuntimeError(f"Streamed weight-sync manifest mismatch: expected {expected!r}, got {entry[0]!r}")
        if offset % max(align, entry[1].itemsize) != 0 or math.prod(entry[2]) * entry[1].itemsize != nbytes:
            return None
        slab = self._ensure_slab(buf_idx % len(self._slabs), stream, wait_slot=(slice_idx == 0))
        return slab[offset : offset + nbytes].view(entry[1]).view(entry[2])

    def reserve_view(
        self,
        name: str,
        dtype: torch.dtype,
        shape: tuple[int, ...],
        *,
        source_device: torch.device,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor | None:
        """Zero-copy typed view inside the active ring slab when device and alignment match."""
        if source_device != self._device:
            return None
        return self._slot_view(self._buf_idx, self._slice_idx, (name, dtype, shape), stream, 1)

    def reserve_pair(
        self,
        first: ManifestEntry,
        second: ManifestEntry,
        *,
        source_device: torch.device,
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Reserve zero-copy views for two consecutive EP tensors (``gate_up_proj`` and ``down_proj``)."""
        if source_device != self._device:
            return None, None
        buf0, idx0 = self._buf_idx, self._slice_idx
        buf1, idx1 = (buf0, idx0 + 1) if idx0 + 1 < len(self._plans[buf0].slices) else (buf0 + 1, 0)
        view0 = self._slot_view(buf0, idx0, first, stream, 1)
        can_second = buf1 == buf0 or (buf1 % len(self._slabs)) != (buf0 % len(self._slabs))
        view1 = self._slot_view(buf1, idx1, second, stream, 1) if can_second else None
        return view0, view1

    def commit(self, *, stream: torch.cuda.Stream | None = None, ready: torch.cuda.Event | None = None) -> None:
        """Advance past one written slice, broadcasting the buffer once complete (or deferring while session opens)."""
        plan = self._plans[self._buf_idx]
        slot = self._buf_idx % len(self._slabs)
        self._slice_idx += 1
        if self._slice_idx < len(plan.slices):
            return
        slab = self._slabs[slot]
        assert slab is not None
        if ready is None and self._device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(stream if stream is not None else torch.cuda.current_stream(self._device))
        buf = slab[: plan.nbytes]
        if self._client.is_stream_opening:
            self._pending_sends.append((buf, slot, ready))
        else:
            self._drain_pending_sends()
            self._submit(buf, slot, ready)
        self._buf_idx += 1
        self._slice_idx = 0

    def write_bytes(
        self, name: str, chunks_u8: Sequence[torch.Tensor], *, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Copy ordered raw byte slices into the active ring slab at any offset and commit."""
        plan = self._plans[self._buf_idx]
        expected, offset, nbytes = plan.slices[self._slice_idx]
        if expected != name:
            raise RuntimeError(f"Streamed weight-sync manifest mismatch: expected {expected!r}, got {name!r}")
        slab = self._ensure_slab(self._buf_idx % len(self._slabs), stream, wait_slot=(self._slice_idx == 0))
        cursor = offset
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            for chunk in chunks_u8:
                slab[cursor : cursor + chunk.numel()].copy_(chunk, non_blocking=True)
                cursor += chunk.numel()
        assert cursor == offset + nbytes, f"byte size mismatch for {name!r}: {cursor - offset} != {nbytes}"
        self.commit(stream=stream)

    def write_tensor(self, name: str, tensor: torch.Tensor, *, stream: torch.cuda.Stream | None = None) -> None:
        """Copy raw bytes of ``tensor`` into the active ring slab and commit."""
        self.write_bytes(name, (tensor.detach().contiguous().view(-1).view(torch.uint8),), stream=stream)


def stream_ep_weights_to_vllm(
    ep_plan: list[tuple[str, EPMoELayerBase, ManifestEntry, ManifestEntry]],
    writer: PackedRingWriter | None,
    guard: DeferredRankFailure,
    *,
    forwarding_rank: int,
) -> None:
    """COLLECTIVE on rank 0: stream each layer's ``gate_up_proj`` and ``down_proj`` directly into rotating ring slabs
    on ``gather_stream``, deferring tiny expert biases into the dense tail."""
    gather_stream = collective_side_stream()
    target_device: torch.device | str = (
        writer.device if writer is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    deferred_biases: list[tuple[str, torch.Tensor]] = []
    for layer_name, layer, gu_entry, dn_entry in ep_plan:
        retain = writer is not None and guard.reason is None
        out_targets: dict[str, torch.Tensor] | None = None
        gu_view = dn_view = None
        if retain and writer is not None:
            src_device = next(param.device for _, param in layer._base_expert_named_params())
            reserved = guard.run(
                partial(writer.reserve_pair, gu_entry, dn_entry, source_device=src_device, stream=gather_stream)
            )
            if reserved is not None:
                gu_view, dn_view = reserved
                out_targets = {k: v for k, v in (("gate_up_proj", gu_view), ("down_proj", dn_view)) if v is not None}
            retain = guard.reason is None
        gather = partial(
            layer.start_gather_expert_state_dict,
            device=target_device,
            merge_lora=True,
            retain=retain,
            dst=forwarding_rank,
            stream=gather_stream,
            out_targets=out_targets or None,
        )
        pending = guard.run(gather) if retain else gather()
        if pending is None or writer is None or guard.reason is not None:
            del pending
            continue
        ready = pending.ready
        gathered = guard.run(pending.finish)
        del pending
        if not gathered:
            continue
        for view, key, entry in (
            (gu_view, "experts.gate_up_proj", gu_entry),
            (dn_view, "experts.down_proj", dn_entry),
        ):
            if view is not None:
                guard.run(partial(writer.commit, stream=gather_stream, ready=ready))
            else:
                guard.run(partial(writer.write_tensor, entry[0], gathered[key]))
        for bias_key in ("experts.gate_up_proj_bias", "experts.down_proj_bias"):
            if bias_key in gathered:
                deferred_biases.append((f"{layer_name}.{layer.FAMILY.to_hub_key(bias_key)}", gathered[bias_key]))
        del gathered
    if writer is not None:
        for hub_bias, bias_tensor in deferred_biases:
            guard.run(partial(writer.write_tensor, hub_bias, bias_tensor))
    del deferred_biases


def start_vllm_ring_writer(client: VLLMWeightSyncClient, manifest: list[ManifestEntry]) -> PackedRingWriter:
    """Open the overlapped single-RPC update on ``client`` and build its :class:`PackedRingWriter`."""
    client.begin_streamed_update(manifest)
    device = client.sync_device if client.sync_device is not None else client._transport.device
    return PackedRingWriter(client, plan_packed_buffers(manifest), torch.device(device))
