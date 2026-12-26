"""Engram decode rows produced on the device from a device token (1Cat's ``DeviceEngramProducer``).

The first stage's engram rows depend on the step's input token, so on the host path the stage cannot enqueue a
decode step until that token has reached its host (SERVING_PERFORMANCE.md 415-416).  1Cat hashes and gathers the
rows on the device instead (``VLLM_HPU_DSV41_V2_DEVICE_ENGRAM``): the TP2 bridge's ``DeviceEngramProducer`` maps a
rank's shard of the checkpoint's engram table and, given a device token and the request's three previous tokens,
writes that rank's hash heads' rows.  One producer per engram layer here (1Cat runs layer 1 only and stages layer
14 from the host while the first layers run; this tree's step is one graph, so both layers are produced up front).

Sharding follows 1Cat's ``EngramHashLayout.head_shard``: each TP rank owns half of a layer's 24 hash heads, which
are contiguous rows of the table.  A rank's output is its heads' rows; written into its half of a zero
``[layers, 1, 24, 256]`` buffer it is the partial sum the step program reduces (``capture.engram_reduce_in_step``).

The producer's parameters are this tree's hasher constants in 1Cat's packing (``device_engram_parameters``):
the compressed pad id, the shard's first head and row, each n-gram multiplier as two int32 halves, and the shard's
primes, offsets and 2^64 mod prime.
"""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# Three predecessors (max n-gram 4); the producer's history is most recent first, -1 before the sequence start.
HISTORY = 3
HEAD_DIM = 256
SCALE_BLOCK = 32


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_DEVICE_ENGRAM.get()


def bind_at_load(model) -> None:
    """Build the producers - which map the engram table, four 47 GiB halves on one card, ~7 minutes - while the model
    loads, before the server reports ready; built by the first decode instead, health checks failed while it ran."""
    inner = model.model
    if enabled() and inner.engram_hasher is not None:
        inner._ensure_device_engram(inner.engram_hasher, next(model.parameters()).device)


def _signed_i32(bits: int) -> int:
    bits &= 0xFFFFFFFF
    return bits - (1 << 32) if bits & 0x80000000 else bits


def _tensor_location(root: Path, name: str) -> tuple[str, int]:
    """The file holding checkpoint tensor ``name`` and the absolute offset of its data."""
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    path = root / index[name]
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    return str(path), 8 + size + int(header[name]["data_offsets"][0])


class DeviceEngram:
    """Producers for the first stage's engram layers on one TP rank."""

    def __init__(self, hasher, layer_ids, primes, tp_rank: int, tp_size: int, device, root: str):
        from sglang.srt.hardware_backend.hpu import hpu_bridge

        if hpu_bridge._bridge is None or not hasattr(hpu_bridge._bridge, "DeviceEngramProducer"):
            raise RuntimeError("device engram needs the TP2 bridge's DeviceEngramProducer")
        root = Path(root)
        self.device = device
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.token_map_host = hasher.token_map.to(torch.int64).cpu().numpy()
        token_map = hasher.token_map.to(torch.int32).to(device)
        multipliers = torch.as_tensor(hasher.multipliers).to(torch.int64).cpu()
        offsets = torch.as_tensor(hasher.offsets).to(torch.int64).cpu()
        self.producers, self.rows, self.heads = [], [], []
        self._service_fds = []
        # The producer's ABI holds one TP2 rank's share of a layer's heads (47 parameters), so one card runs both
        # shares of every layer as two producers; a TP group of two or more runs its own share.
        shards = [(0, 2), (1, 2)] if tp_size == 1 else [(tp_rank, tp_size)]
        for index, layer in enumerate(layer_ids):
            for shard_rank, shard_size in shards:
                self._add_producer(
                    hasher, index, layer, primes[index], shard_rank, shard_size, multipliers, offsets, token_map, root
                )
        # Every request's own history pair on the device: (slot, generation) -> [pair, parity, next (slot, position)].
        # A shared pair swapped a request's history in and out with two device copies a step (478); a request's
        # own pair needs none (494).
        self._pairs: dict = {}
        self.current = None

    def _add_producer(
        self, hasher, index, layer, layer_primes, shard_rank, shard_size, multipliers, offsets, token_map, root
    ) -> None:
        """One producer: ``layer``'s heads in share ``shard_rank`` of ``shard_size``, mapped from the table."""
        from sglang.srt.hardware_backend.hpu import hpu_bridge

        device = self.device
        sizes = [int(p) for per_ngram in layer_primes for p in per_ngram]
        per_rank = (len(sizes) + shard_size - 1) // shard_size
        first, last = shard_rank * per_rank, min(len(sizes), (shard_rank + 1) * per_rank)
        row_start, row_stop = sum(sizes[:first]), sum(sizes[:last])
        rows = row_stop - row_start
        parameters = [int(hasher.pad_id), first, row_start]
        for multiplier in multipliers[index].tolist():
            bits = int(multiplier) & 0xFFFFFFFFFFFFFFFF
            parameters += [_signed_i32(bits), _signed_i32(bits >> 32)]
        local = sizes[first:last]
        parameters += local
        parameters += [int(v) for v in offsets[index, first:last].tolist()]
        parameters += [pow(2, 64, p) for p in local]
        if len(parameters) != 47:
            raise RuntimeError(f"device engram parameters: {len(parameters)} values, the producer ABI takes 47")
        from sglang.srt.environ import envs

        service = envs.SGLANG_HPU_DSV41_ENGRAM_SERVICE.get()
        if service:
            # The engram table service's sealed memfd, in the bridge's shared mode: no private copy (engram_service.py).
            from sglang.srt.hardware_backend.hpu.dsv4 import engram_service

            table = engram_service.open_table(service, layer)
            weight_file = scale_file = table.path
            weight_offset, scale_offset, shared = 0, table.scale_offset, True
            self._service_fds.append(table.fd)
        else:
            weight_file, weight_offset = _tensor_location(root, f"layers.{layer}.engram.embed.weight")
            scale_file, scale_offset = _tensor_location(root, f"layers.{layer}.engram.embed.scale")
            shared = False
        producer = hpu_bridge._bridge.DeviceEngramProducer(
            hpu_bridge._backend,
            weight_file,
            weight_offset + row_start * HEAD_DIM,
            rows * HEAD_DIM,
            scale_file,
            scale_offset + row_start * (HEAD_DIM // SCALE_BLOCK),
            rows * (HEAD_DIM // SCALE_BLOCK),
            rows,
            token_map,
            torch.tensor(parameters, dtype=torch.int32, device=device),
            shared,
        )
        self.producers.append(producer)
        self.rows.append(torch.empty((1, last - first, HEAD_DIM), dtype=torch.bfloat16, device=device))
        self.heads.append((index, first, last))
        logger.info(
            "device engram layer %d rank %d: heads %d-%d rows %d mapped %.1f GiB",
            layer, shard_rank, first, last, rows, producer.mapped_bytes() / 2**30,
        )

    def _history_values(self, history_row, position: int) -> list:
        """The producer's history from the host hasher's row for a request about to decode at ``position``.

        The host row holds raw token ids, oldest first (``EngramHasher.history_host``); the producer's history holds
        compressed ids (1Cat's ``EngramTokenHistory.history`` is ``token_map[tokens]``), most recent first, with -1
        for a predecessor before the start of the sequence.
        """
        raw = [int(v) for v in list(history_row)[::-1]]
        return [int(self.token_map_host[v]) if position - s >= 0 else -1 for s, v in enumerate(raw, start=1)]

    def ensure_history(self, slot: int, position: int, previous, generation: int = 0) -> None:
        """Make this request's pair the predecessors at ``position``: it already is when the request's last device
        step fed ``position - 1``; otherwise it is seeded from the host's ``previous`` - the raw ids of the three
        tokens before the one this step feeds, oldest first.  The next :meth:`launch` runs on this pair."""
        key = (slot, int(generation))
        entry = self._pairs.get(key)
        if entry is None:
            pair = (
                torch.full((HISTORY,), -1, dtype=torch.int32, device=self.device),
                torch.full((HISTORY,), -1, dtype=torch.int32, device=self.device),
            )
            entry = self._pairs[key] = [pair, 0, None]
            if len(self._pairs) > 64:
                self._pairs.pop(next(iter(self._pairs)))
        if entry[2] != (slot, position):
            entry[0][entry[1]].copy_(torch.tensor(self._history_values(previous, position), dtype=torch.int32))
        entry[2] = (slot, position + 1)
        self.current = key

    def launch(self, token: torch.Tensor, outputs: Optional[list] = None) -> list:
        """Produce every layer's local rows for one device token (int32, one element) on the pair :meth:`ensure_history`
        chose, into ``outputs`` (one contiguous ``[heads, 256]`` tensor per layer) or this object's row buffers; the
        pair advances in place."""
        entry = self._pairs[self.current]
        pair, parity = entry[0], entry[1]
        targets = self.rows if outputs is None else outputs
        for producer, rows in zip(self.producers, targets):
            producer.launch(token, pair[parity], pair[parity ^ 1], rows)
        entry[1] = parity ^ 1
        return targets
