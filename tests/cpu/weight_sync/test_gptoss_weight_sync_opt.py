#!/usr/bin/env python
"""CPU & multi-rank gloo unit tests for the GPT-OSS weight-sync optimizations:
1. Byte-for-byte wire equivalence between the single-RPC streamed VLLMWeightSyncClient path and stock vLLM's
   ``packed_nccl_broadcast_consumer`` (single-buffer, multi-buffer 2-slot rotation, split-layer boundary, EP2+FSDP2).
2. Error & abort lifecycle on the streamed VLLMWeightSyncClient path.
3. ``gather_cat_to_rank`` ``dist.broadcast`` parity (EP2, EP4, non-zero dst, ``out=``, ``dst_ready=``, ``receive=False``).
4. ``interleave_gate_up`` ``out=`` parity and exhaustive 16-bit -> 32-bit bit-packing equivalence.
5. Coalesced dense FSDP2 ``Shard(0)`` gather parity (mixed bf16/fp32, plain tensors, uneven fallback, bucket cap).
6. Zero-copy ``pack_tensors``, persistent keep-alive ``_no_retry_session`` monkeypatch safety, and adaptive waits."""

from __future__ import annotations

import datetime
import json
import math
import os
import threading
import time
from types import SimpleNamespace

import pytest
import requests
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor, init_device_mesh
from transformers import GptOssConfig, GptOssForCausalLM

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer import gather as gather_module
from halo.models.moe.expert_layout import interleave_gate_up, split_interleaved_gate_up
from halo.runtime.collectives import gather_cat_to_rank
from halo.trainers.grpo.rollout import weight_push
from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights, sync_weights_to_client
from halo.weight_sync.clients import base as client_base
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.transport import bounded_waits, packed_broadcast
from halo.weight_sync.transport.packed_broadcast import pack_tensors, plan_packed_buffers
from tests.common.ep_stubs import signed_zero_nan
from tests.common.fake_engines import FakeVLLMServer
from tests.common.gloo import new_groups, run_gloo_ranks
from tests.common.weight_sync import RecordingSender

PG_TIMEOUT = datetime.timedelta(seconds=90)

_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int16": torch.int16,
    "uint8": torch.uint8,
}


class _CapturingCommunicator:
    """CPU stand-in for PyNcclCommunicator recording raw uint8 copies of every packed buffer broadcast."""

    def __init__(self, device: torch.device | None = None):
        self.device = torch.device("cpu") if device is None else device
        self.aborted = False
        self.buffers: list[torch.Tensor] = []

    def abort(self) -> None:
        self.aborted = True

    def broadcast(self, tensor: torch.Tensor) -> None:
        # Clone immediately: rotating ring slabs reuse the same backing storage on subsequent buffers.
        self.buffers.append(tensor.detach().clone())


def _unpack_vllm_packed_consumer(
    update_info: dict, buffers: list[torch.Tensor], buffer_size_bytes: int
) -> dict[str, torch.Tensor]:
    """Faithful replica of stock vLLM 0.32.0's ``packed_nccl_broadcast_consumer`` unpacking rule."""
    names = update_info["names"]
    dtypes = [_DTYPE_BY_NAME[name] for name in update_info["dtype_names"]]
    shapes = [tuple(shape) for shape in update_info["shapes"]]
    manifest = list(zip(names, dtypes, shapes, strict=True))
    plans = plan_packed_buffers(manifest, buffer_size_bytes=buffer_size_bytes)
    assert len(buffers) == len(plans), f"consumer expected {len(plans)} packed buffers, wire sent {len(buffers)}"
    unpacked: dict[str, torch.Tensor] = {}
    name_to_meta = {name: (dtype, shape) for name, dtype, shape in manifest}
    for buf, plan in zip(buffers, plans, strict=True):
        assert buf.dtype == torch.uint8 and buf.ndim == 1
        assert buf.numel() == plan.nbytes, f"buffer length {buf.numel()} != declared {plan.nbytes}"
        for name, offset, nbytes in plan.slices:
            dtype, shape = name_to_meta[name]
            # Byte copy into an aligned buffer before viewing as dtype (matches vLLM consumer's slice-copy).
            aligned = torch.empty(nbytes, dtype=torch.uint8)
            aligned.copy_(buf[offset : offset + nbytes])
            unpacked[name] = aligned.view(dtype).view(shape)
    return unpacked


def _make_ep_gptoss_layer(block: nn.Module, *, rank: int, ep_size: int, process_group, ep_group) -> EPGptOssMoELayer:
    """Wrap a stock ``GptOssMLP`` as a live ``EPGptOssMoELayer`` (``use_grouped_mm=True``) on real gloo groups."""
    layer = object.__new__(EPGptOssMoELayer)
    nn.Module.__init__(layer)
    layer._expert_lora_attrs = frozenset()
    layer.expert_lora_scaling = 1.0
    layer.expert_tp_size = 1
    layer.expert_tp_group = None
    layer._use_grouped_mm = True
    layer.ep_config = SimpleNamespace(
        process_group=process_group,
        dispatch_ep_group=ep_group,
        ep_size=ep_size,
        ep_rank=rank,
    )
    layer.router = block.router
    experts = block.experts
    num_experts = experts.gate_up_proj.shape[0]
    local_e = num_experts // ep_size
    start, end = rank * local_e, (rank + 1) * local_e
    layer.num_experts = num_experts
    layer.experts_per_rank = local_e
    layer.ep_rank = rank
    layer.ep_size = ep_size
    gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
    layer.gate_proj_gmm = nn.Parameter(gate.contiguous().clone())
    layer.up_proj_gmm = nn.Parameter(up.contiguous().clone())
    gb, ub = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
    layer.gate_proj_gmm_bias = nn.Parameter(gb.contiguous().clone())
    layer.up_proj_gmm_bias = nn.Parameter(ub.contiguous().clone())
    layer.down_proj = nn.Parameter(experts.down_proj.data[start:end].contiguous().clone())
    layer.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].contiguous().clone())
    return layer


def _tiny_gptoss_model(*, seed: int = 0) -> GptOssForCausalLM:
    torch.manual_seed(seed)
    cfg = GptOssConfig(
        num_hidden_layers=3,
        hidden_size=16,
        intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=32,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
    )
    model = GptOssForCausalLM(cfg).to(torch.bfloat16)
    # Match real Halo training: fp32 router weights/biases beside bf16 attention/experts.
    for block in model.model.layers:
        block.mlp.router.to(torch.float32)
    return model


def _wrap_single_rank_ep(model: GptOssForCausalLM) -> GptOssForCausalLM:
    for block in model.model.layers:
        block.mlp = _make_ep_gptoss_layer(block.mlp, rank=0, ep_size=1, process_group=None, ep_group=None)
    return model


@pytest.mark.parametrize(
    "pack_budget",
    [
        1024 * 1024 * 1024,  # single buffer containing the entire model
        2400,  # ~1 EP layer per buffer (matches GPT-OSS-20B's 1.5 GiB > 1 GiB geometry & 2-slot rotation)
        1024,  # smaller than gate_up_proj alone (gate_up_proj and down_proj straddle ring slots 0 and 1)
    ],
    ids=["single-buffer", "one-layer-per-buffer", "split-layer-across-slots"],
)
def test_streamed_vllm_push_is_wire_equivalent_to_packed_consumer(monkeypatch, pack_budget):
    """Proves byte-for-byte wire equivalence of the single-RPC streamed VLLMWeightSyncClient path against the legacy
    update_named_param path and stock vLLM's packed_nccl_broadcast_consumer across all buffer-boundary geometries."""
    monkeypatch.setattr(packed_broadcast, "PACKED_BUFFER_BYTES", pack_budget)
    # Legacy _send_ep_expert_weights targets device="cuda"; redirect to CPU for this CPU-only reference run.
    real_hub = gather_module.to_hub_expert_tensors
    monkeypatch.setattr(
        gather_module,
        "to_hub_expert_tensors",
        lambda layout, tensors, *, device: real_hub(layout, tensors, device="cpu"),
    )
    model = _wrap_single_rank_ep(_tiny_gptoss_model(seed=7))

    # Reference tensors from standard non-VLLMWeightSyncClient path (RecordingSender).
    ref_sender = RecordingSender(keep_values=True)
    sync_weights_to_client(model, ref_sender, is_main=True, is_tp_main=True)
    expected = {p.name: p.value for p in ref_sender.params}

    server = FakeVLLMServer()
    try:
        client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
        comm = _CapturingCommunicator(torch.device("cpu"))
        client._transport = comm
        client._sync_device = torch.device("cpu")

        # Run two consecutive syncs (mutating weights in between) to verify slab cleanup & repeatability.
        for round_idx in range(2):
            if round_idx == 1:
                with torch.no_grad():
                    model.model.layers[0].mlp.gate_proj_gmm.add_(0.25)
                    model.model.embed_tokens.weight.add_(0.5)
                ref_sender2 = RecordingSender(keep_values=True)
                sync_weights_to_client(model, ref_sender2, is_main=True, is_tp_main=True)
                expected = {p.name: p.value for p in ref_sender2.params}
                comm.buffers.clear()

            sync_weights_to_client(model, client, is_main=True, is_tp_main=True)

            assert server.count("POST /update_weights") == round_idx + 1, (
                "expected exactly ONE /update_weights per sync"
            )
            assert server.count("POST /pause") == round_idx + 1
            assert "mode=keep" in server.queries["/pause"]
            assert server.count("POST /start_weight_update") == round_idx + 1
            assert server.count("POST /finish_weight_update") == round_idx + 1
            assert server.count("POST /resume") == round_idx + 1
            assert server.paused is False and server.update_open is False
            assert client._stream_state is None

            update_info = server.bodies["/update_weights"]["update_info"]
            assert set(update_info) == {"names", "dtype_names", "shapes"}
            declared_names = update_info["names"]
            assert set(declared_names) == set(expected) and len(declared_names) == len(expected)

            # Compare raw packed wire bytes against pack_tensors on the exact same declared order.
            expected_wire = pack_tensors([expected[name] for name in declared_names], buffer_size_bytes=pack_budget)
            assert len(comm.buffers) == len(expected_wire)
            for idx, (got_buf, ref_buf) in enumerate(zip(comm.buffers, expected_wire, strict=True)):
                assert torch.equal(got_buf, ref_buf), f"packed wire buffer {idx} differs byte-for-byte"

            # Unpack through vLLM consumer replica and check every tensor bit-for-bit.
            unpacked = _unpack_vllm_packed_consumer(update_info, comm.buffers, buffer_size_bytes=pack_budget)
            assert set(unpacked) == set(expected)
            for name, ref_tensor in expected.items():
                assert unpacked[name].dtype == ref_tensor.dtype
                assert unpacked[name].shape == ref_tensor.shape
                assert unpacked[name].view(torch.uint8).equal(ref_tensor.contiguous().view(torch.uint8)), name
    finally:
        server.close()


def _ep2_fsdp2_stream_worker(rank: int, out_dir: str, pack_budget: int) -> None:
    """Rank 0 pushes via streamed VLLMWeightSyncClient while Rank 1 runs the standard peer gather path."""
    packed_broadcast.PACKED_BUFFER_BYTES = pack_budget
    weight_push._DENSE_COALESCE_MAX_BYTES = 1024  # force multiple coalesced dense buckets
    group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    mesh = init_device_mesh("cpu", (2,))

    # Build identical seeded full model on both ranks, then shard experts (EP=2) & dense params (FSDP2 Shard(0)).
    full = _tiny_gptoss_model(seed=13)
    expected_full: dict[str, torch.Tensor] = {}
    if rank == 0:
        expected_full = {name: param.detach().clone() for name, param in full.named_parameters()}

    for block in full.model.layers:
        block.mlp = _make_ep_gptoss_layer(block.mlp, rank=rank, ep_size=2, process_group=group, ep_group=group)

    # Shard eligible dense params with 1-D Shard(0) DTensor (leaving self_attn.sinks plain to test interleaving).
    for name, param in list(full.named_parameters()):
        if ".mlp.gate_proj_gmm" in name or ".mlp.up_proj_gmm" in name or ".mlp.down_proj" in name:
            continue
        if name.endswith(".sinks"):
            continue
        owner_path, _, leaf = name.rpartition(".")
        owner = full.get_submodule(owner_path) if owner_path else full
        setattr(owner, leaf, nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)])))

    server = FakeVLLMServer() if rank == 0 else None
    try:
        client = None
        comm = None
        if rank == 0:
            assert server is not None
            client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
            comm = _CapturingCommunicator(torch.device("cpu"))
            client._transport = comm
            client._sync_device = torch.device("cpu")

        sync_weights_to_client(full, client, is_main=(rank == 0), is_tp_main=True)

        if rank == 0:
            assert server is not None and comm is not None and client is not None
            assert server.count("POST /update_weights") == 1
            assert server.paused is False and server.update_open is False
            update_info = server.bodies["/update_weights"]["update_info"]
            unpacked = _unpack_vllm_packed_consumer(update_info, comm.buffers, buffer_size_bytes=pack_budget)
            assert set(unpacked) == set(expected_full), (
                f"missing={sorted(set(expected_full) - set(unpacked))}, "
                f"extra={sorted(set(unpacked) - set(expected_full))}"
            )
            for name, ref in expected_full.items():
                assert unpacked[name].dtype == ref.dtype, name
                assert unpacked[name].shape == ref.shape, name
                assert unpacked[name].view(torch.uint8).equal(ref.contiguous().view(torch.uint8)), f"mismatch: {name}"
            with open(os.path.join(out_dir, "result.json"), "w") as fh:
                json.dump({"ok": True, "buffers": len(comm.buffers), "tensors": len(unpacked)}, fh)
    finally:
        if server is not None:
            server.close()


def test_ep2_fsdp2_streamed_vllm_push_matches_reference(tmp_path):
    """Real 2-rank gloo EP=2 + FSDP2 Shard(0): Rank 0 streams via single-RPC ring slabs while Rank 1 joins via the
    standard non-forwarding path — exact collective lockstep and bit-identical weights."""
    run_gloo_ranks(_ep2_fsdp2_stream_worker, 2, str(tmp_path), 2400, pg_timeout=PG_TIMEOUT)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["ok"] is True
    assert result["buffers"] >= 4, f"expected multi-buffer rotation, got {result}"


def test_streamed_vllm_error_and_abort_semantics(monkeypatch):
    """Failures before streaming stay replayable and resumed; failures mid-stream or at close leave the server paused
    and mark the client unusable."""
    monkeypatch.setattr(packed_broadcast, "PACKED_BUFFER_BYTES", 2400)
    monkeypatch.setattr(client_base, "CLEANUP_TIMEOUT_S", 5)

    # 1. Pre-stream /pause 500 -> server resumed, client still usable for the next sync.
    server = FakeVLLMServer()
    try:
        client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
        client._transport = _CapturingCommunicator(torch.device("cpu"))
        client._sync_device = torch.device("cpu")
        model = _wrap_single_rank_ep(_tiny_gptoss_model(seed=1))

        server.status["/pause"] = 500
        with pytest.raises(Exception, match="/pause"):
            sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
        assert server.paused is False
        assert client._stream_state is None
        assert client._unusable_reason is None

        server.status.clear()
        sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
        assert server.paused is False and server.count("POST /update_weights") == 1
    finally:
        server.close()

    # 2. Mid-stream /update_weights 500 -> communicator aborted, server paused, next sync refused with RESTART.
    server2 = FakeVLLMServer()
    try:
        client2 = VLLMWeightSyncClient(base_url=server2.url, connection_timeout=5.0)
        comm2 = _CapturingCommunicator(torch.device("cpu"))
        client2._transport = comm2
        client2._sync_device = torch.device("cpu")
        model = _wrap_single_rank_ep(_tiny_gptoss_model(seed=2))
        server2.status["/update_weights"] = 500
        with pytest.raises(Exception, match="500"):
            sync_weights_to_client(model, client2, is_main=True, is_tp_main=True)
        assert comm2.aborted is True
        assert server2.paused is True
        assert client2._unusable_reason is not None
        with pytest.raises(RuntimeError, match="RESTART"):
            sync_weights_to_client(model, client2, is_main=True, is_tp_main=True)
    finally:
        server2.close()

    # 3. /finish_weight_update 500 after streaming -> server stays paused and client becomes unusable.
    server3 = FakeVLLMServer()
    try:
        client3 = VLLMWeightSyncClient(base_url=server3.url, connection_timeout=5.0)
        client3._transport = _CapturingCommunicator(torch.device("cpu"))
        client3._sync_device = torch.device("cpu")
        model = _wrap_single_rank_ep(_tiny_gptoss_model(seed=3))
        server3.status["/finish_weight_update"] = 500
        with pytest.raises(RuntimeError, match="500"):
            sync_weights_to_client(model, client3, is_main=True, is_tp_main=True)
        assert server3.paused is True
        assert server3.count("POST /resume") == 0
        assert client3._unusable_reason is not None
    finally:
        server3.close()


def _gather_broadcast_worker(rank: int, out_dir: str, world: int, dst: int) -> None:
    group = new_groups(rank, [list(range(world))], PG_TIMEOUT)
    counts = {"broadcast": 0, "reduce": 0}
    real_bcast, real_red = dist.broadcast, dist.reduce

    def traced_bcast(tensor, src, group=None, **kwargs):
        counts["broadcast"] += 1
        return real_bcast(tensor, src=src, group=group, **kwargs)

    def traced_red(tensor, dst, group=None, **kwargs):
        counts["reduce"] += 1
        return real_red(tensor, dst=dst, group=group, **kwargs)

    dist.broadcast, dist.reduce = traced_bcast, traced_red

    # 1. Standard gather_cat_to_rank with signed -0.0 and NaN payloads.
    local_f32 = signed_zero_nan(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) + 100 * rank)
    got = gather_cat_to_rank(local_f32, group, world, dst=dst, receive=True)
    if rank == dst:
        expected = torch.cat(
            [signed_zero_nan(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) + 100 * r) for r in range(world)],
            dim=0,
        )
        assert got is not None and got.view(torch.int32).equal(expected.view(torch.int32))
    else:
        assert got is None

    # 2. Direct-write out= with dst_ready=True (pre-filled dst slice).
    local_bf16 = (torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) + 50 * rank).contiguous()
    out_buf = torch.full((2 * world, 8), -99.0, dtype=torch.bfloat16) if rank == dst else None
    if out_buf is not None:
        out_buf[dst * 2 : (dst + 1) * 2].copy_(local_bf16)
    got_out = gather_cat_to_rank(local_bf16, group, world, dst=dst, receive=True, out=out_buf, dst_ready=True)
    if rank == dst:
        assert got_out is out_buf
        expected_bf16 = torch.cat(
            [torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) + 50 * r for r in range(world)], dim=0
        )
        assert got_out.view(torch.int16).equal(expected_bf16.view(torch.int16))
    else:
        assert got_out is None

    # 3. OOM fallback receive=False on dst stays collective-symmetric and returns None everywhere.
    got_oom = gather_cat_to_rank(local_bf16, group, world, dst=dst, receive=False)
    assert got_oom is None

    with open(os.path.join(out_dir, f"counts_{rank}.json"), "w") as fh:
        json.dump(counts, fh)


@pytest.mark.parametrize(("world", "dst"), [(2, 0), (4, 0), (4, 2)], ids=["ep2-dst0", "ep4-dst0", "ep4-dst2"])
def test_gather_cat_to_rank_uses_broadcast_and_preserves_bits_and_symmetry(tmp_path, world, dst):
    run_gloo_ranks(_gather_broadcast_worker, world, str(tmp_path), world, dst, pg_timeout=PG_TIMEOUT)
    counts = [json.loads((tmp_path / f"counts_{r}.json").read_text()) for r in range(world)]
    assert all(c["reduce"] == 0 for c in counts), f"legacy dist.reduce still ran: {counts}"
    # 3 calls x (world - 1) broadcasts each.
    assert all(c["broadcast"] == 3 * (world - 1) for c in counts), counts


def test_interleave_gate_up_out_and_bit_exactness():
    """Verifies ``interleave_gate_up`` with ``out=`` (contiguous & strided) and ``out=None`` across all 65,536 16-bit
    patterns (including -0.0, NaN payloads), 1D/2D/3D odd/even shapes, and 0-element tensors."""
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    gate_bf16 = all_u16.view(torch.bfloat16)
    up_bf16 = all_u16.flip(0).view(torch.bfloat16)

    expected = torch.empty(2 * 65536, dtype=torch.bfloat16)
    expected[0::2] = gate_bf16
    expected[1::2] = up_bf16

    got_alloc = interleave_gate_up(gate_bf16, up_bf16)
    assert got_alloc.view(torch.int16).equal(expected.view(torch.int16))

    got_out = torch.empty_like(expected)
    ret = interleave_gate_up(gate_bf16, up_bf16, out=got_out)
    assert ret is got_out
    assert got_out.view(torch.int16).equal(expected.view(torch.int16))

    # Direct write into contiguous & non-contiguous out= buffers across 1D/2D/3D and odd/even/zero widths.
    for shape in [(0,), (3,), (2, 5), (2, 3, 7), (4, 8, 16)]:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            g = torch.randn(*shape, dtype=dtype)
            u = torch.randn(*shape, dtype=dtype)
            out = torch.empty(*shape[:-1], 2 * shape[-1], dtype=dtype)
            ret = interleave_gate_up(g, u, out=out)
            assert ret is out
            assert torch.equal(out, interleave_gate_up(g, u))
            if shape[-1] > 0:
                padded = torch.empty(*shape[:-1], 2 * shape[-1] + 2, dtype=dtype)
                strided = padded[..., : 2 * shape[-1]]
                ret_s = interleave_gate_up(g, u, out=strided)
                assert ret_s is strided
                assert torch.equal(strided, interleave_gate_up(g, u))


def test_streamed_vllm_defers_open_wait_across_ring_slots(monkeypatch):
    """While session open is in flight, PackedRingWriter pre-gathers into rotating ring slabs instead of stalling on
    buffer 0, then drains all pre-gathered buffers in manifest order once slots wrap or flush runs."""
    monkeypatch.setattr(packed_broadcast, "PACKED_BUFFER_BYTES", 2400)
    real_hub = gather_module.to_hub_expert_tensors
    monkeypatch.setattr(
        gather_module,
        "to_hub_expert_tensors",
        lambda layout, tensors, *, device: real_hub(layout, tensors, device="cpu"),
    )
    model = _wrap_single_rank_ep(_tiny_gptoss_model(seed=19))
    ref_sender = RecordingSender(keep_values=True)
    sync_weights_to_client(model, ref_sender, is_main=True, is_tp_main=True)
    expected = {p.name: p.value for p in ref_sender.params}

    server = FakeVLLMServer()
    try:
        client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
        comm = _CapturingCommunicator(torch.device("cpu"))
        client._transport = comm
        client._sync_device = torch.device("cpu")

        # Slow down _open_update briefly so layers 0..N pre-gather into ring slabs while open_call is alive.
        orig_open = client._open_update
        opened_gate = threading.Event()

        def slow_open():
            opened_gate.wait(timeout=0.05)
            orig_open()

        monkeypatch.setattr(client, "_open_update", slow_open)
        sync_weights_to_client(model, client, is_main=True, is_tp_main=True)

        update_info = server.bodies["/update_weights"]["update_info"]
        unpacked = _unpack_vllm_packed_consumer(update_info, comm.buffers, buffer_size_bytes=2400)
        assert set(unpacked) == set(expected)
        for name, ref_tensor in expected.items():
            assert unpacked[name].view(torch.uint8).equal(ref_tensor.contiguous().view(torch.uint8)), name
    finally:
        server.close()


class _MixedDenseModel(nn.Module):
    """Mix of even Shard(0) bf16 + fp32 DTensors, interleaved plain params, Replicate DTensor, and uneven Shard(0)."""

    def __init__(self, mesh):
        super().__init__()
        torch.manual_seed(99)
        self.expected: dict[str, torch.Tensor] = {}
        self.blocks = nn.ModuleList()
        for i in range(6):
            blk = nn.Module()
            w_bf16 = torch.randn(8, 16, dtype=torch.bfloat16)
            w_fp32 = torch.randn(4, 16, dtype=torch.float32)
            sinks = torch.randn(8, dtype=torch.bfloat16)  # plain unsharded tensor between sharded params
            blk.w_bf16 = nn.Parameter(distribute_tensor(w_bf16, mesh, [Shard(0)]))
            blk.sinks = nn.Parameter(sinks.clone())
            blk.w_fp32 = nn.Parameter(distribute_tensor(w_fp32, mesh, [Shard(0)]))
            self.blocks.append(blk)
            self.expected[f"blocks.{i}.w_bf16"] = w_bf16
            self.expected[f"blocks.{i}.sinks"] = sinks
            self.expected[f"blocks.{i}.w_fp32"] = w_fp32
        rep = torch.randn(4, 4, dtype=torch.bfloat16)
        self.rep = nn.Parameter(distribute_tensor(rep, mesh, [Replicate()]))
        self.expected["rep"] = rep
        # Uneven dim-0 (5 not divisible by 2) must fall back cleanly to DTensor.full_tensor().
        uneven = torch.randn(5, 8, dtype=torch.bfloat16)
        self.uneven = nn.Parameter(distribute_tensor(uneven, mesh, [Shard(0)]))
        self.expected["uneven"] = uneven

    def forward(self, x):  # pragma: no cover
        return x


def _coalesced_dense_worker(rank: int, out_dir: str) -> None:
    # Cap bucket at 2048 B so the 12 sharded params split into 2 coalesced buckets instead of 12 per-param gathers.
    weight_push._DENSE_COALESCE_MAX_BYTES = 2048
    mesh = init_device_mesh("cpu", (2,))
    model = _MixedDenseModel(mesh)

    counts = {"broadcast": 0}
    real_bcast = dist.broadcast

    def traced_bcast(tensor, src, group=None, **kwargs):
        counts["broadcast"] += 1
        return real_bcast(tensor, src=src, group=group, **kwargs)

    dist.broadcast = traced_bcast

    sender = RecordingSender(keep_values=True) if rank == 0 else None
    gather_and_send_weights(model, sender)
    if rank == 0:
        assert sender is not None
        got_order = [p.name for p in sender.params]
        expected_order = [name for name, _ in model.named_parameters()]
        assert got_order == expected_order, f"order drifted: {got_order} != {expected_order}"
        for p in sender.params:
            ref = model.expected[p.name]
            assert not isinstance(p.value, DTensor), p.name
            assert p.value.dtype == ref.dtype and p.value.shape == ref.shape
            assert p.value.view(torch.uint8).equal(ref.contiguous().view(torch.uint8)), p.name
        with open(os.path.join(out_dir, "result.json"), "w") as fh:
            json.dump({"broadcasts": counts["broadcast"], "params": len(got_order)}, fh)


def test_coalesced_dense_fsdp2_gather_parity_and_collective_reduction(tmp_path):
    run_gloo_ranks(_coalesced_dense_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    result = json.loads((tmp_path / "result.json").read_text())
    # 12 sharded params (total 3072 B) coalesce into 2 broadcasts (vs 12 all-gathers previously).
    assert result["broadcasts"] == 2, f"expected 2 coalesced broadcasts, got {result}"
    assert result["params"] == 20


def test_pack_tensors_is_zero_copy_for_single_contiguous_tensor():
    t1 = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    t2 = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4) + 100
    # Each tensor is 32 B; budget 16 B puts each tensor in its own 1-element group -> zero-copy view!
    packed_single = pack_tensors([t1, t2], buffer_size_bytes=16)
    assert len(packed_single) == 2
    assert packed_single[0].data_ptr() == t1.data_ptr()
    assert packed_single[1].data_ptr() == t2.data_ptr()
    # Large budget concatenates both into one buffer.
    packed_multi = pack_tensors([t1, t2], buffer_size_bytes=1024)
    assert len(packed_multi) == 1
    assert torch.equal(packed_multi[0], torch.cat([t1.view(torch.uint8).view(-1), t2.view(torch.uint8).view(-1)]))


def test_no_retry_session_reuses_keep_alive_and_respects_monkeypatch(monkeypatch):
    server = FakeVLLMServer()
    try:
        client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
        seen_session: list[str] = []
        real_session_req = client._no_retry_session.request

        def spy_session(method, url, *args, **kwargs):
            seen_session.append(url)
            return real_session_req(method, url, *args, **kwargs)

        monkeypatch.setattr(client._no_retry_session, "request", spy_session)
        client.request("GET", "/health", retry=False, timeout=5.0)
        assert len(seen_session) == 1 and seen_session[0].endswith("/health")

        # Monkeypatching requests.request (as test_protocol.py does) must bypass _no_retry_session.
        seen_bare: list[str] = []
        real_bare = requests.request

        def spy_bare(method, url, *args, **kwargs):
            seen_bare.append(url)
            return real_bare(method, url, *args, **kwargs)

        monkeypatch.setattr(requests, "request", spy_bare)
        client.request("GET", "/health", retry=False, timeout=5.0)
        assert len(seen_bare) == 1 and len(seen_session) == 1
        client.close_http_session()
    finally:
        server.close()


def test_bounded_event_sync_adaptive_backoff_wakes_promptly():
    class _FastEvent:
        def __init__(self, delay_s: float):
            self._ready_at = time.monotonic() + delay_s
            self.queries = 0

        def query(self) -> bool:
            self.queries += 1
            return time.monotonic() >= self._ready_at

    event = _FastEvent(0.0001)
    started = time.monotonic()
    bounded_waits.bounded_event_sync(event, timeout_s=1.0, what="adaptive", abort=lambda: None)
    assert time.monotonic() - started < 0.02
    assert math.isfinite(event.queries) and event.queries >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
