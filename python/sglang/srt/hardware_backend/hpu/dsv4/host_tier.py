"""Host RAM tier for the Gaudi DeepSeek-V4.1 state, and the DP-X expert page store (EXPERT_RESIDENCY_PLAN.md).

SGLang's hierarchical cache spills a finished prefix's pages to pinned host memory and loads them back on a later
hit (``UnifiedRadixCache.init_hicache`` -> ``HybridCacheController``), moving each registered pool's pages by the
full pool's page indices.  On Gaudi the attention state is not SGLang's KV buffers: the compressed caches
(``Dsv41SharedState.sources[*].main`` / ``.index``) are page-major rows addressed by SGLang's own pages behind a null
page (``CACHE_PAGE_OFFSET``), and the SWA rows live in a per-SWA-slot store (``swa_store``, SERVING_PERFORMANCE.md
469).  Both are already paged the way the host pools are, so the tier is a view and a copy: each cache is exposed to
the controller as a page-major device buffer (one row per SGLang page), and the transfer is a page gather on the
device and a copy - the kernel transfer ops of ``sgl_kernel`` are CUDA and absent here.  What a request needs beyond
those pages (its ring, its mirrors, its compressor histories) is rebuilt at the prefix hit from them
(``_restore_prefix_window``).
"""

from __future__ import annotations

import logging
import os
import re
import pathlib
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.geometry import PAGE_TOKENS
from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

logger = logging.getLogger(__name__)

# Upstream names for a compressed cache of each ratio and its index rows.
_CACHE_POOLS = {
    1: (PoolName.DEEPSEEK_V4_C1, PoolName.DEEPSEEK_V4_C1_INDEXER),
    2: (PoolName.DEEPSEEK_V4_C2, PoolName.DEEPSEEK_V4_C2_INDEXER),
    4: (PoolName.DEEPSEEK_V4_C4, PoolName.DEEPSEEK_V4_C4_INDEXER),
    128: (PoolName.DEEPSEEK_V4_C128, None),
}


class GaudiPagedHostPool(DeepSeekV4PagedHostPool):
    """A host mirror of one Gaudi state buffer, page rows on both sides, moved by torch index ops.

    ``device_buffers[l]`` is ``[pages, item_bytes]`` uint8: row ``p`` holds the state of SGLang page ``p``.  Host
    rows are ``[num_host_pages, item_bytes]`` per layer (``layer_first``), whatever ``--hicache-mem-layout`` says,
    since the copy addresses rows, not kernels.  Transfers ignore ``io_backend`` for the same reason.
    """

    def __init__(self, *, pool_name: str, device_buffers: list, item_bytes: int, num_host_pages: int,
                 slot_page_size: int, pin_memory: bool):
        # Not the base constructor: it builds uint64 pointer tables on the device for the CUDA transfer kernels,
        # and uint64 is not an HPU dtype.  The rows and the allocator are the base's.
        import threading

        from sglang.srt.mem_cache.pool_host.base import host_memory_budget_bytes
        from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS, get_allocator_from_storage

        for buffer in device_buffers:
            if buffer.dtype != torch.uint8 or buffer.dim() != 2 or buffer.shape[1] != item_bytes:
                raise ValueError(
                    f"{pool_name}: device page rows must be [pages, {item_bytes}] uint8, got "
                    f"{tuple(buffer.shape)} {buffer.dtype}"
                )
        self.pool_name = pool_name
        self.layer_num = len(device_buffers)
        self.item_bytes = item_bytes
        self.page_aligned_only = True
        self.num_host_pages = num_host_pages
        self.slot_page_size = slot_page_size
        self.dtype = torch.uint8
        self.device = "cpu"
        self.pin_memory = pin_memory
        self.allocator = get_allocator_from_storage("default")
        self.page_size = slot_page_size
        self.size = num_host_pages * slot_page_size
        self.layout = "layer_first"
        self.size_per_token = item_bytes
        self.start_layer = 0
        self.end_layer = self.layer_num
        self.lock = threading.RLock()
        self.device_buffers = device_buffers
        self.gpu_device = device_buffers[0].device
        requested_bytes = self.layer_num * num_host_pages * item_bytes
        available_bytes = host_memory_budget_bytes()
        if requested_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory for Gaudi state pool {pool_name}: {requested_bytes / 1e9:.2f} GB "
                f"requested, {available_bytes / 1e9:.2f} GB free"
            )
        alloc = ALLOC_MEMORY_FUNCS[self.gpu_device.type]
        self.kv_buffer = [
            alloc((num_host_pages, item_bytes), dtype=self.dtype, device=self.device, pin_memory=pin_memory,
                  allocator=self.allocator)
            for _ in range(self.layer_num)
        ]
        self.data_refs = list(self.kv_buffer)
        self.device_ptrs = None
        self.data_ptrs = None
        self.can_use_jit = False
        self.can_use_write_back_jit = False
        self.staging_buffer = None
        logger.info(
            "Gaudi host tier: %.2f GB of host rows for pool %s (%d layers, %d pages of %d bytes)",
            requested_bytes / 1e9, pool_name, self.layer_num, num_host_pages, item_bytes,
        )
        self.clear()

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        # The controller places indices for its kernels (all on the device for "kernel", all on the host for
        # "direct"); a row copy wants the host rows on the host and the device rows on the device.
        return host_indices.to("cpu"), device_indices.to(self.gpu_device)

    def _rows(self, host_indices, device_indices):
        if host_indices.numel() % self.slot_page_size or device_indices.numel() % self.slot_page_size:
            raise self._unaligned_transfer_error(host_indices, device_indices)
        # A page copy stands for its 128 slots only when each group starts on a page: the full pool's pages do.
        firsts = device_indices.reshape(-1, self.slot_page_size)[:, 0].to("cpu")
        if bool((firsts % self.slot_page_size).any()):
            raise ValueError(f"{self.pool_name}: a transfer group does not start on a page: {firsts[:4].tolist()}")
        return (
            self._to_page_indices(host_indices).to("cpu", torch.int64),
            self._to_page_indices(device_indices).to(self.gpu_device, torch.int64),
        )


    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        host_rows, device_rows = self._rows(host_indices, device_indices)
        logger.info("Gaudi host tier: %s stores %d rows", self.pool_name, host_rows.numel())
        debug = os.environ.get("SGLANG_HPU_DSV4_DEBUG_HOST_TIER") == "1"
        first = []
        for layer in range(self.layer_num):
            rows = self.device_buffers[layer].index_select(0, device_rows).to("cpu")
            self.kv_buffer[layer].index_copy_(0, host_rows, rows)
            if debug:
                first.append(rows)
        if debug:
            torch.hpu.current_stream().synchronize()
            time.sleep(0.2)
            changed = []
            for layer in range(self.layer_num):
                again = self.device_buffers[layer].index_select(0, device_rows).to("cpu")
                diff = (again != first[layer]).any(dim=1)
                if bool(diff.any()):
                    changed.append((layer, int(diff.sum()), [int(r) for r in device_rows.to("cpu")[diff][:4]]))
                    self.kv_buffer[layer].index_copy_(0, host_rows, again)
            logger.info(
                "Gaudi host tier: %s stored %d pages; %s",
                self.pool_name, host_rows.numel(),
                f"STALE {changed}" if changed else "no page changed after the copy",
            )

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend, *,
                                 is_draft: bool = False):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        host_rows, device_rows = self._rows(host_indices, device_indices)
        if layer_id == 0:
            logger.info("Gaudi host tier: %s loads %d rows", self.pool_name, host_rows.numel())
        rows = self.kv_buffer[layer_id].index_select(0, host_rows).to(self.gpu_device)
        self.device_buffers[layer_id].index_copy_(0, device_rows, rows)
        # The attention never waits on the layer counter here, so the rows are in place before this returns.
        _drain_stream()



def swa_host_translation(*, span_start: int, span_stop: int, split_at: int) -> tuple[int, int, int]:
    """Which rows of an SWA host value a split's tail reads, and where they belong on the device.

    A node's SWA value covers a span of *tokens*, ``[span_start, span_stop)``, row ``i`` being token
    ``span_start + i`` - a span that starts mid-page and is anchored at the node's end (SERVING_PERFORMANCE.md 470).
    When the tree splits the node at ``split_at``, the tail owns ``[split_at, span_stop)``, and its row ``j`` is
    therefore host row ``split_at - span_start + j``.  The pool's transfer is slot-for-slot
    (``GaudiSlotHostPool._rows``), so a restore that ignores this offset writes the *head's* rows into the *tail's*
    slots: 128 of 128 rows wrong, which is exactly the 32k host hit 470 records (0 of 128 matching).

    Returns ``(host_first_row, rows, device_first_row)``.  ``device_first_row`` is the tail's own start offset *within
    the page-aligned span the device slots were allocated for*, which is what the transfer must skip on the device
    side when the span does not begin on a page boundary.
    """
    if not (0 <= span_start <= split_at <= span_stop):
        raise ValueError(
            f"a split at {split_at} is not inside the span [{span_start}, {span_stop})"
        )
    return split_at - span_start, span_stop - split_at, 0


class GaudiSlotHostPool(GaudiPagedHostPool):
    """The SWA row store's host mirror, moved slot by slot.

    The tree keeps a node's SWA for its last window plus a page, a span that starts anywhere in a page, and hands
    the transfer that span's slots; so the rows go by slot - the host side is ``[host slots, row bytes]`` per
    layer, the device side the store itself ``[slots, row bytes]`` - while the allocator keeps counting pages.
    """

    def __init__(self, *, pool_name: str, store: torch.Tensor, num_host_pages: int, slot_page_size: int,
                 pin_memory: bool):
        # Rows are *bytes* throughout this pool - the base class's contract, the host buffer's layout, and what the transfer
        # copies.  The SWA store arrives as the model holds it, bf16, so it is viewed as bytes here: a bf16 row of 65536
        # elements is a 131072-byte row, and treating the element count as the byte count was a real defect that only
        # surfaced once the host tier could be built (``swa: device page rows must be [pages, 65536] uint8, got
        # (201, 65536) torch.bfloat16``, SERVING_PERFORMANCE.md 621).
        row_bytes = int(store.shape[2] * store.element_size())
        as_bytes = store.view(torch.uint8) if store.dtype != torch.uint8 else store
        layers, slots, _ = as_bytes.shape
        super().__init__(
            pool_name=pool_name,
            device_buffers=[_page_rows(as_bytes[layer], slots // slot_page_size) for layer in range(layers)],
            item_bytes=slot_page_size * row_bytes,
            num_host_pages=num_host_pages,
            slot_page_size=slot_page_size,
            pin_memory=pin_memory,
        )
        self.device_buffers = [as_bytes[layer] for layer in range(layers)]
        self.kv_buffer = [rows.view(-1, row_bytes) for rows in self.kv_buffer]
        self.data_refs = list(self.kv_buffer)

    def _rows(self, host_indices, device_indices):
        if host_indices.numel() % self.slot_page_size or device_indices.numel() % self.slot_page_size:
            raise self._unaligned_transfer_error(host_indices, device_indices)
        return host_indices.to("cpu", torch.int64), device_indices.to(self.gpu_device, torch.int64)

    def restore_split(self, *, span_start: int, span_stop: int, split_at: int, device_first_slot: int) -> int:
        """Load a split node's SWA rows from their host slots into the slots the tail owns.

        The pool's ordinary transfer is slot for slot, which is right for a node that was backed up as it stands and
        wrong for the tail of a split: its host value covers ``[span_start, span_stop)`` while the tail owns
        ``[split_at, span_stop)``, so row ``j`` of the tail is host row ``split_at - span_start + j``
        (SERVING_PERFORMANCE.md 470, 540).  Returns the number of rows moved.

        The copy is per layer and contiguous on both sides, which is what lets it skip the head's rows without
        touching the device's slot arithmetic.
        """
        host_first, rows, _ = swa_host_translation(
            span_start=span_start, span_stop=span_stop, split_at=split_at
        )
        if rows == 0:
            return 0
        if host_first + rows > self.kv_buffer[0].shape[0]:
            raise ValueError(
                f"the host value holds {self.kv_buffer[0].shape[0]} rows, the tail needs through {host_first + rows}"
            )
        if device_first_slot + rows > self.device_buffers[0].shape[0]:
            raise ValueError(
                f"the device store holds {self.device_buffers[0].shape[0]} slots, the tail needs through "
                f"{device_first_slot + rows}"
            )
        for layer in range(self.layer_num):
            self.device_buffers[layer][device_first_slot:device_first_slot + rows].copy_(
                self.kv_buffer[layer][host_first:host_first + rows]
            )
        return rows


def _drain_stream() -> None:
    """Drain the current HPU stream after a page copy.

    A device-wide ``synchronize()`` in the transfer path segfaulted the eager compiler, so the transfer drains its
    own stream instead; the next layer's kernels must not start before the copy has landed either way.
    """
    torch.hpu.current_stream().synchronize()


#: The host lane's threads.  Arbitrary below the ~80 where its read bandwidth stops growing (SERVING_PERFORMANCE.md 5).
_LANE_THREADS = 64

#: Where the store's bookkeeping lives (see ``ExpertPageStore.__init__``).
_BOOK = torch.device("cpu")


#: The experts the lane computes for one row of one layer: its heaviest misses (6 of 6 is exact). Fewer is inexact
#: routing, accepted when the gate passes; the share left out is counted in the status (``host_wait_dropped_share``).
#: 0 asks the host nothing: each row's routing weight is renormalized onto the experts the card holds, and the step
#: carries no exchange (a cold expert costs the lane ~0.7 ms of DRAM reads, more than the card's whole layer).
#: 6 with the two-bit window of 160 experts a layer and the 5 heaviest routed (``moe._ROUTED_EXPERTS``): 43-45 ms a
#: token, perplexity x1.13, the sound one-card setting; 0 is 31-33 ms at x1.7-1.9 with looping texts.
_HOST_MISSES_PER_ROW = 6
# A status publish drains the card's stream before its device reads; on one card that stall is a decode step's worth
# of host time, so the status (read by people and the dispatcher, not the step) publishes at most once a second.
_STATUS_MIN_SECONDS = 1.0


def _rank_cache_root(raw_dir: str) -> str:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_RANK_CACHE.get() or os.path.join(raw_dir, "rank-cache")


def _checkpoint_identity(raw_dir: str) -> list:
    index = os.stat(os.path.join(raw_dir, "model.safetensors.index.json"))
    return [raw_dir, index.st_size, index.st_mtime_ns]


def _read_demand(raw_dir: str) -> dict:
    """How often each layer's experts were routed on earlier boots of this checkpoint, ``{layer: [count by id]}``."""
    import json

    path = os.path.join(_rank_cache_root(raw_dir), "demand.json")
    if not os.path.exists(path):
        return {}
    with open(path) as handle:
        data = json.load(handle)
    if data.get("checkpoint") != _checkpoint_identity(raw_dir):
        return {}
    return {int(layer): counts for layer, counts in data["layers"].items()}


def _frozen_windows_path(raw_dir: str, slots: int) -> str:
    """One file a slot count, so the windows of two budgets (two profiles) coexist."""
    return os.path.join(_rank_cache_root(raw_dir), f"windows-q2-{int(slots)}.json")


def write_frozen_windows(raw_dir: str, slots: int, windows: dict, four_bit: dict) -> str:
    """Record the one-card windows: the two-bit ones (``{layer: [expert ids]}``) the caches were converted for, and the
    four-bit layers' (``_FOUR_BIT_LAYERS``, ``slots`` experts each). A boot takes these, never the demand of the moment."""
    import json

    path = _frozen_windows_path(raw_dir, slots)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"checkpoint": _checkpoint_identity(raw_dir), "slots": int(slots),
               "layers": {str(layer): [int(e) for e in experts] for layer, experts in windows.items()},
               "four_bit": {str(layer): [int(e) for e in experts] for layer, experts in four_bit.items()}}
    with open(path, "w") as handle:
        json.dump(payload, handle)
    return path


def _read_frozen_windows(raw_dir: str, slots: int) -> tuple[dict, dict]:
    """The recorded two-bit and four-bit windows for this checkpoint and slot count; raises when absent, so a boot never
    converts (17 minutes) or changes its numerics because ``demand.json`` moved."""
    import json

    path = _frozen_windows_path(raw_dir, slots)
    hint = (
        f"run `python -m sglang.srt.hardware_backend.hpu.dsv4.expert_q2 --raw {raw_dir} --slots {slots}` "
        "to convert the two-bit window caches and record the windows"
    )
    if not os.path.exists(path):
        raise RuntimeError(f"one card: no frozen two-bit windows at {path}; {hint}")
    with open(path) as handle:
        data = json.load(handle)
    if data.get("checkpoint") != _checkpoint_identity(raw_dir) or int(data.get("slots", -1)) != int(slots):
        raise RuntimeError(f"one card: {path} was recorded for another checkpoint or slot count; {hint}")
    if "four_bit" not in data:
        raise RuntimeError(f"one card: {path} records no four-bit windows; {hint}")
    return (
        {int(layer): experts for layer, experts in data["layers"].items()},
        {int(layer): experts for layer, experts in data["four_bit"].items()},
    )


def _demanded_window(counts, slots: int) -> list:
    """The ``slots`` experts routed most often (ties to the lower id), in id order; the first ``slots`` with no record."""
    if not counts or not any(counts):
        return list(range(slots))
    ranked = sorted(range(len(counts)), key=lambda expert: (-counts[expert], expert))
    return sorted(ranked[:slots])


class HostServer:
    """One card's in-graph host server (``_native_moe.MissServer``) and its status.

    It does not record routing demand: a layer the card holds whole publishes nothing, so what the server sees leaves
    out the held experts' routings, and windows that followed it drifted from boot to boot (SERVING_PERFORMANCE.md).
    The windows are frozen (``write_frozen_windows``).
    """

    def __init__(self, server):
        self.server = server

    def status(self) -> dict:
        """Floats for the card status; raises if the server thread failed."""
        answers, misses, dropped, dropped_weight, routed_weight, answer_seconds, lane_seconds = self.server.stats()
        per_answer = 1e3 / max(answers, 1)
        return {
            "host_wait_answers": float(answers),
            "host_wait_misses": float(misses),
            "host_wait_dropped": float(dropped),
            "host_wait_dropped_share": dropped_weight / max(routed_weight, 1e-9),
            "host_wait_answer_ms": answer_seconds * per_answer,
            "host_wait_lane_ms": lane_seconds * per_answer,
            # Layers whose routed experts were all on the card and that published anyway; 0 since the publish kernel
            # skips them (kernels/deepseek_v41_host_publish_gaudi2.c).
            "host_wait_zero_miss_share": self.server.zero_miss_answers() / max(answers, 1),
        }



def _window_cache(raw_dir: str, layer: int, experts: list, *, two_bit: bool = False) -> tuple[str, str]:
    """(path, key) of one layer's converted N256 planes for ``experts`` (``SGLANG_HPU_DSV41_RANK_CACHE``, else
    ``<checkpoint>/rank-cache``).  The key names the checkpoint by its index's size and time, the layer, the set and the
    weight format (MXFP4, or ``expert_q2``'s two bits)."""
    import hashlib
    import json

    from sglang.srt.hardware_backend.hpu.dsv4.expert_q2 import Q2_FAMILIES

    fields = {"checkpoint": _checkpoint_identity(raw_dir), "layer": layer, "experts": experts, "layout": "n256", "format": 2}
    if two_bit:
        fields["weights"] = {"bits": 2, "families": list(Q2_FAMILIES)}
    key = json.dumps(fields, sort_keys=True)
    root = _rank_cache_root(raw_dir)
    return os.path.join(root, f"window-layer{layer}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.safetensors"), key


def _read_window_cache(path: str, key: str):
    """``(planes, order)`` when ``path`` holds them for ``key``, else None; ``order[s]`` is the expert in slot ``s``."""
    if not os.path.exists(path):
        return None
    import json

    from safetensors import safe_open

    from sglang.srt.hardware_backend.hpu.moe import N256_PLANE_NAMES

    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("key") != key:
            logger.warning("expert window cache %s was written for another configuration; rebuilding it", path)
            return None
        return {name: handle.get_tensor(name) for name in N256_PLANE_NAMES}, json.loads(metadata["order"])


def _write_window_cache(path: str, key: str, planes: dict, order: list) -> None:
    """Store a layer's converted planes and their slot order for the next boot; written to a temporary name and renamed."""
    import json

    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial = f"{path}.{os.getpid()}.partial"
    save_file(
        {name: value.contiguous() for name, value in planes.items()}, partial,
        metadata={"key": key, "order": json.dumps(order)},
    )
    os.replace(partial, path)


def _short_decoder_scales(read, layer: int, experts: list) -> bool:
    """Whether every raw E8M0 scale of ``experts`` in ``layer`` is a code the short decoder handles (``moe._normal_scales``).

    Read from the checkpoint, so the verdict is exact for the experts this card holds; 1Cat's prepared manifest gives the
    same answer for every layer of the 1017 checkpoint.
    """
    for expert in experts:
        for leaf in ("w1", "w3", "w2"):
            scale = read(f"layers.{layer}.ffn.experts.{expert}.{leaf}.scale")
            if int(scale.min()) < 2 or int(scale.max()) > 254:
                return False
    return True


#: Two-bit experts a slot of MXFP4 bytes holds (``expert_q2``: 2.25 bits a weight against 4.25).
_Q2_EXPERTS_PER_SLOT = 2

#: Layers a one-card window keeps at the checkpoint's 4 bits (half the experts a layer) while the rest are two-bit:
#: the first and last four MoE layers, Project Maya's recipe for its DeepSeek Maya-S (IQ2_S/IQ3_S there, IQ2_XXS
#: elsewhere). Judged on the perplexity set and the greedy texts (SERVING_PERFORMANCE.md, "two-bit experts").
_FOUR_BIT_LAYERS = frozenset(range(0, 4)) | frozenset(range(36, 40))

_LAYER_ID = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def ep_window(rank: int, ranks: int, experts: int) -> list:
    """The experts card ``rank`` of ``ranks`` holds under expert parallelism: its contiguous share of a layer."""
    if experts % ranks:
        raise ValueError(f"{experts} experts a layer do not split over {ranks} cards")
    width = experts // ranks
    return list(range(rank * width, (rank + 1) * width))


def _ep_plane_experts(local_experts: int, prefix: str | None) -> int:
    """A layer's plane width in MXFP4 slots under expert parallelism: its whole share, two-bit (two experts a slot)
    except ``_FOUR_BIT_LAYERS``."""
    match = _LAYER_ID.search(prefix or "")
    if match is None:
        raise ValueError(f"expert parallelism sizes each layer's planes by its id; {prefix!r} names none")
    if int(match.group(1)) in _FOUR_BIT_LAYERS:
        return local_experts
    if local_experts % _Q2_EXPERTS_PER_SLOT:
        raise ValueError(f"{local_experts} experts a card do not pack two to a slot")
    return local_experts // _Q2_EXPERTS_PER_SLOT


def _preload_expert_window(store: "ExpertPageStore", layers: list, lane=None):
    """Fill each layer's planes with this card's window of experts, in slot order, and route the MoE by placement table.

    The table maps each global id to its slot here or -1, so the MoE routes on the card with no host plan and the step
    program traces it (``moe.bind_table_moe``). Under expert parallelism slot ``i`` holds expert ``rank * slots + i``
    and the other ranks hold the rest. With ``lane`` (one card) the window is the layer's frozen window (recorded by
    ``expert_q2`` from the routing demand of earlier boots), held in two bits a weight (twice the slots) except in the
    four-bit layers, and the host computes the rest at the checkpoint's MXFP4:
    every layer publishes its rows and waits in-graph for the returned ``HostServer`` to add them. With a miss budget of 0 the host computes nothing: each row re-selects among the held
    experts.
    """
    from sglang.srt.hardware_backend.hpu.moe import HostWait, bind_table_moe, install_n256_planes, n256_planes

    raw_dir = store.host_source.read.root
    doorbells, hosts = None, [None] * len(layers)
    single_card = lane is not None
    if single_card:
        frozen, frozen_four_bit = _read_frozen_windows(raw_dir, store.slots)
    if single_card and _HOST_MISSES_PER_ROW > 0:
        doorbells, hosts = HostWait.for_layers(len(layers), layers[0].w13_weight.device)
    endpoints = []
    for index, module in enumerate(layers):
        rank, size = int(module.moe_ep_rank), int(module.moe_ep_size)
        if size > 1 and store.slots * size != store.experts_per_layer:
            raise ValueError(
                f"expert parallelism over {size} cards needs {store.experts_per_layer // size} experts a card, "
                f"the planes hold {store.slots}"
            )
        layer = int(module.layer_id)
        two_bit = single_card and layer not in _FOUR_BIT_LAYERS
        if not single_card:
            window = list(range(rank * store.slots, (rank + 1) * store.slots))
        elif two_bit:
            # One card holds its experts in two bits (``expert_q2``): twice the window in the slots' bytes, the
            # set the caches were converted for (the live demand ranking moves with every hosted run).
            if layer not in frozen or len(frozen[layer]) != store.slots * _Q2_EXPERTS_PER_SLOT:
                raise RuntimeError(f"one card: the frozen two-bit windows have no {len(frozen.get(layer, []))}-expert "
                                   f"window for layer {layer}; reconvert with expert_q2 --slots {store.slots}")
            window = list(frozen[layer])
        else:
            # A 4-bit layer: its frozen window, converted at boot when not cached (~1.5 s a layer). Taken from the
            # live demand, these windows changed every boot and so did the output (SERVING_PERFORMANCE.md).
            if len(frozen_four_bit.get(layer, [])) != store.slots:
                raise RuntimeError(f"one card: the frozen windows have no {store.slots}-expert four-bit window for "
                                   f"layer {layer}; reconvert with expert_q2 --slots {store.slots}")
            window = list(frozen_four_bit[layer])
        module._dsv41_expert_pool = None
        module._dsv41_pool_layer = None
        path, key = _window_cache(raw_dir, layer, window, two_bit=two_bit)
        cached = _read_window_cache(path, key)
        if cached is not None:
            # The converted planes of an earlier boot: no page-in, readback or conversion (~1.5 s a layer).
            planes, order = cached
            module._dsv41_normal_scales = True
            install_n256_planes(module, planes)
        elif two_bit:
            raise RuntimeError(f"one card: layer {layer} has no two-bit cache at {path} for its frozen window; "
                               f"reconvert with expert_q2 --slots {store.slots}")
        else:
            store.fetch(layer, window)
            store.pin(layer, window)
            # The store admits only the experts not already resident, into whichever slots are free: the slot order is
            # its own, not the window's.
            order = store.slot_expert[layer].tolist()
            module._dsv41_normal_scales = _short_decoder_scales(store.host_source.read, layer, window)
            if module._dsv41_normal_scales:
                # The FP8 operators require short-decoder scales; a layer with other codes keeps K128's full decoder.
                planes = n256_planes(module)
                install_n256_planes(module, planes)
                _write_window_cache(path, key, planes, order)
        table = torch.full((store.experts_per_layer,), -1, dtype=torch.int32)
        for slot, expert in enumerate(order):
            if expert in window:
                table[expert] = slot
        if int((table >= 0).sum()) != len(window):
            raise RuntimeError(f"layer {layer}: {int((table >= 0).sum())} of the window's {len(window)} experts are resident")
        host = hosts[index]
        bind_table_moe(module, table.to(module.w13_weight.device), host, held_only=single_card and host is None)
        if host is not None:
            address = torch.ops.custom_op.dsv41_fixed_address
            endpoints.append(
                (layer, address(host.mailbox), address(host.answers), address(host.flag), table.tolist())
            )
    held = [store.slots if int(m.layer_id) in _FOUR_BIT_LAYERS
            else store.slots * _Q2_EXPERTS_PER_SLOT for m in layers] if single_card else [store.slots] * len(layers)
    logger.info(
        "%d layers hold their window of %d-%d experts%s, resident and pinned",
        len(layers), min(held), max(held),
        f" ({len(_FOUR_BIT_LAYERS & {int(m.layer_id) for m in layers})} layers at 4 bits, the rest two-bit)" if single_card else "",
    )
    if doorbells is None:
        if single_card:
            logger.info(
                "one card: routing renormalized onto the %d held experts a layer (%s), no host exchange",
                len(window), "frozen windows",
            )
        return None
    from sglang.srt.hardware_backend.hpu._native_moe import MissServer

    # Invariant of this path: no copy is ever queued behind a running step on its stream - such a copy holds the
    # card's DMA engine until the step ends, and the step waits for the host. The scheduler's result copies wait
    # for the step on the host (``GenerationBatchResult.wait_host_copy``), the attention backend writes the step's
    # arguments on a stream of their own, and the status publisher drains the stream before it reads the device.
    torch.hpu.synchronize()
    # The process's one acquired device is Synapse device 0.
    server = MissServer(lane, 0, torch.ops.custom_op.dsv41_fixed_address(doorbells), endpoints, _HOST_MISSES_PER_ROW)
    # The scheduler's result copies (``GenerationBatchResult.wait_host_copy``) run on a bridge stream kept off the
    # server's PDMA queue; read through the exchange's own DMA instead, a token was sometimes stale under overlap
    # scheduling (SERVING_PERFORMANCE.md).
    from sglang.srt.hardware_backend.hpu._native_moe import server_affinity_bits
    from sglang.srt.managers.utils import pin_hpu_copy_stream

    pin_hpu_copy_stream(*server_affinity_bits(0))
    logger.info(
        "one card: the host computes the experts outside the window, in-graph (%d layers, %s, %d misses a row)",
        len(endpoints), "frozen windows", _HOST_MISSES_PER_ROW,
    )
    return HostServer(server)


def _pin_in_background(shards, names: list, host_stats: dict) -> None:
    """Lock the checkpoint's expert ranges in RAM off the boot path; page-ins read the mapping meanwhile.

    An expert that falls out of the page cache comes back from the disk mid-token (SERVING_PERFORMANCE.md 664), and
    faulting ~290 GB in takes minutes, so the boot does not wait for it.  Advisory: a refusal is reported, not fatal.
    """

    def pin() -> None:
        pinned, mapped = shards.pin(names)
        host_stats["pinned_gb"] = pinned / 1e9
        host_stats["mapped_gb"] = mapped / 1e9
        host_stats["experts_pinned"] = 0.0 if mapped <= 0 else (pinned / mapped) * host_stats["experts_total"]
        logger.info(
            "DP-X expert cache: host tier pinned %.1f of %.1f GB of expert tensors%s",
            pinned / 1e9, mapped / 1e9, "" if pinned else " (mlock refused; the pages stay pageable)",
        )

    threading.Thread(target=pin, name="dsv41-expert-pin", daemon=True).start()


def _device_rows(plane, experts: list, device) -> torch.Tensor:
    """A layer plane's rows for ``experts`` as one ``[n, width]`` uint8 tensor on ``device``: one gather, one copy."""
    if isinstance(plane, (torch.Tensor, np.ndarray)):
        return torch.as_tensor(plane[experts]).to(device)
    return plane.device_rows(experts, device)


def _page_rows(buffer: torch.Tensor, pages: int) -> torch.Tensor:
    """``buffer`` as ``[pages, bytes per page]``: the rows of one page, flattened."""
    if buffer.shape[0] % pages:
        raise ValueError(f"{tuple(buffer.shape)} rows do not divide into {pages} pages")
    return buffer.reshape(pages, -1)


def build_gaudi_dsv4_hicache_stack(*, cache, kvcache, params, load_cache_event, storage_backend,
                                   model_name, storage_backend_extra_config, enable_storage_metrics):
    """The ``StackBuildResult`` for a Gaudi DeepSeek-V4.1 pool: the state's pages as host-mirrored pools."""
    from sglang.srt.hardware_backend.hpu.dsv4.state import CACHE_PAGE_OFFSET
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        StackBuildResult,
        _deepseek_v4_num_host_pages,
        _evict_swa_for_device_alloc,
        build_pool_entry,
    )
    from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from sglang.srt.mem_cache.pool_host import HostPoolGroup
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.runtime_context import get_memory

    state = kvcache.hpu_dsv41_state
    page_size = params.page_size
    swa_page_size = kvcache.swa_page_size
    layers = kvcache.end_layer - kvcache.start_layer
    if layers != state.layer_stop - state.layer_start or kvcache.start_layer != state.layer_start:
        raise ValueError(
            f"the Gaudi state holds layers {state.layer_start}..{state.layer_stop}, the pool "
            f"{kvcache.start_layer}..{kvcache.end_layer}"
        )
    if kvcache.swa_kv_pool is None:
        raise ValueError("the Gaudi host tier mirrors the SWA row store; the pool has no SWA component")
    boundary = swa_boundary_error(page_size)
    if boundary is not None:
        # The disk tier stores by page and the SWA rows are only meaningful at the model's page boundary; a page size
        # that does not divide it would store rows whose window cannot be rebuilt (EXPERT_RESIDENCY_PLAN.md 6).
        raise ValueError(f"the DSV4.1 state tier cannot page at this size: {boundary}")
    if storage_backend is not None:
        # Tier 3 is the generic storage backend, so its own page size has to agree with the state page too.
        validate_dsv41_storage_backend(storage_backend, page_size=page_size)
    full_pages, swa_pages, _ = _deepseek_v4_num_host_pages(
        params=params, kvcache=kvcache, page_size=page_size, swa_page_size=swa_page_size
    )
    pin_memory = True
    entries = [
        build_pool_entry(
            name=PoolName.KV,
            host_pool=LogicalHostPool(full_pages * page_size, page_size, layout="layer_first"),
            device_pool=kvcache,
            layer_mapping={layer: layer for layer in range(layers)},
            transfer_layer_id_max=layers,
            is_anchor=True,
        )
    ]
    # The SWA row store: one page of slots per row, per stage layer.
    swa_slots = state.swa_store.shape[1]
    if swa_slots % swa_page_size or swa_slots != kvcache.swa_size:
        raise ValueError(f"the SWA row store holds {swa_slots} slots, the pool {kvcache.swa_size} in {swa_page_size}-slot pages")
    swa_host_pool = GaudiSlotHostPool(
        pool_name=str(PoolName.SWA),
        store=state.swa_store,
        num_host_pages=swa_pages,
        slot_page_size=swa_page_size,
        pin_memory=pin_memory,
    )
    swa_allocator = params.token_to_kv_pool_allocator.swa_attn_allocator
    entries.append(
        build_pool_entry(
            name=PoolName.SWA,
            host_pool=swa_host_pool,
            device_pool=kvcache.swa_kv_pool,
            layer_mapping={layer: layer for layer in range(layers)},
            transfer_layer_id_max=layers,
            host_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
            device_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
            device_alloc_fn=swa_allocator.alloc,
            device_free_fn=swa_allocator.free,
        )
    )
    # The compressed caches, by ratio: the sources of one ratio are the layers of one pool, their SGLang pages the
    # rows past the null page.
    sidecars = []
    by_ratio: dict[int, list] = {}
    for source, source_cache in state.sources.items():
        by_ratio.setdefault(int(source_cache.ratio), []).append(int(source))
    cache_pages = state.block_table.shape[0] + 1
    for ratio, sources in sorted(by_ratio.items()):
        names = _CACHE_POOLS.get(ratio)
        if names is None:
            raise ValueError(f"no host pool name for a ratio-{ratio} compressed cache")
        layer_mapping = {source - state.layer_start: index for index, source in enumerate(sorted(sources))}
        for name, attribute in zip(names, ("main", "index")):
            if name is None:
                continue
            buffers = [
                _page_rows(getattr(state.sources[str(source)], attribute), cache_pages)[CACHE_PAGE_OFFSET:]
                for source in sorted(sources)
            ]
            entries.append(
                build_pool_entry(
                    name=name,
                    host_pool=GaudiPagedHostPool(
                        pool_name=str(name),
                        device_buffers=buffers,
                        item_bytes=buffers[0].shape[1],
                        num_host_pages=full_pages,
                        slot_page_size=page_size,
                        pin_memory=pin_memory,
                    ),
                    device_pool=kvcache,
                    layer_mapping=layer_mapping,
                    transfer_layer_id_max=layers,
                )
            )
            sidecars.append(SidecarPoolSpec(pool_name=name, indices_from_pool=PoolName.KV))
    host_pool_group = HostPoolGroup(entries)
    cache_controller = HybridCacheController(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=get_memory().hicache_write_policy,
        io_backend=get_memory().hicache_io_backend,
        storage_backend=storage_backend,
            model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_id_max=layers,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=get_memory().hicache_host_memory_mode,
    )
    logger.info(
        "Gaudi DeepSeek-V4.1 host tier: %d full pages and %d SWA pages of host rows for pools %s",
        full_pages, swa_pages, [str(entry.name) for entry in entries],
    )
    return StackBuildResult(
        host_pool_group=host_pool_group,
        cache_controller=cache_controller,
        component_host_pools={
            ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
            ComponentType.SWA: swa_host_pool,
        },
        sidecars=sidecars,
        pools_desc="gaudi dsv4.1 state pages",
    )


class ExpertPageStore:
    """The card's resident expert pages for the DP-X layout: a device slot array backed by the host artifact.

    Page = one expert.  The prepared artifact stores ``w13_q16`` + ``w2_q16`` + the BF16 scale planes as one 20.0 MB
    row at full width (SERVING_PERFORMANCE.md 519), so a page here is that row and the store is the
    ``SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB`` budget made concrete: ``layers x slots`` device pages, and a residency
    bitmap that says which of the 384 experts of each layer are in them.

    The transfer is the same one this module already performs for the state pages - a gather on the host and an
    ``index_copy_`` into device rows, followed by a drain of the current stream, because the attention never waits on
    a layer counter here either.  The policy (LRU, or LFU with an age decay) is device tensor arithmetic: the victim
    is ``argmin`` over a masked score, never a Python loop over experts.

    ``host_source`` is one ``[experts_per_layer, expert_bytes]`` CPU tensor per layer - the mmap of the prepared
    shard, so the RAM tier is the page cache and there is no second copy.
    """

    def __init__(
        self,
        *,
        host_source,
        layers: int,
        experts_per_layer: int,
        slots: int,
        expert_bytes: int | tuple[int, ...],
        policy: str = "lru",
        decay: float = 0.0,
        per_layer_floor: int = 0,
        device: str = "hpu",
        device_buffers=None,
    ) -> None:
        if policy not in ("lru", "lfu"):
            raise ValueError(f"policy must be 'lru' or 'lfu', got {policy!r}")
        item_bytes = (int(expert_bytes),) if isinstance(expert_bytes, int) else tuple(int(b) for b in expert_bytes)
        if not item_bytes or any(b <= 0 for b in item_bytes):
            raise ValueError(f"every plane of a page must be positive, got {item_bytes}")
        if slots <= 0 or layers <= 0 or experts_per_layer <= 0:
            raise ValueError("the store needs a positive slot count, page size and geometry")
        if per_layer_floor * layers > slots:
            raise ValueError(f"a floor of {per_layer_floor} over {layers} layers does not fit in {slots} slots")
        if len(host_source) != layers:
            raise ValueError(f"host_source has {len(host_source)} layers, expected {layers}")
        # One expert is several planes - w13, w2 and their scales have different widths - so a page is a tuple of
        # buffers, one a plane.  A single-plane store keeps its tensor shape, which is what every existing caller and
        # test builds.
        if len(item_bytes) == 1:
            if any(tuple(row.shape) != (experts_per_layer, item_bytes[0]) for row in host_source):
                raise ValueError(
                    f"every host layer must be [{experts_per_layer}, {item_bytes[0]}], "
                    f"got {tuple(host_source[0].shape)}"
                )
        else:
            for row in host_source:
                if len(row) != len(item_bytes):
                    raise ValueError(f"a host layer must carry {len(item_bytes)} planes, got {len(row)}")
                for plane, width in zip(row, item_bytes):
                    if tuple(plane.shape) != (experts_per_layer, width):
                        raise ValueError(
                            f"every host plane must be [{experts_per_layer}, {width}], got {tuple(plane.shape)}"
                        )
        self.layers = layers
        self.experts_per_layer = experts_per_layer
        self.slots = slots
        self.item_bytes = item_bytes
        self.page_bytes = sum(item_bytes)
        self.expert_bytes = item_bytes[0] if len(item_bytes) == 1 else self.page_bytes
        self.policy = policy
        self.decay = decay
        self.per_layer_floor = per_layer_floor
        self.device = torch.device(device)
        self.host_source = host_source
        if device_buffers is None:
            self.device_buffers = tuple(
                torch.zeros((layers, slots, width), dtype=torch.uint8, device=self.device)
                for width in item_bytes
            )
        else:
            # The caller supplies the memory: under DP-X these are the layers' own expert planes, so the pool *is* the
            # plane and nothing is allocated twice (SERVING_PERFORMANCE.md 523).  One sequence a plane, one tensor a
            # layer, ``[slots, width]``.
            if len(device_buffers) != len(item_bytes):
                raise ValueError(f"{len(item_bytes)} planes expected, got {len(device_buffers)} buffers")
            for plane, width in zip(device_buffers, item_bytes):
                if len(plane) != layers:
                    raise ValueError(f"a buffer must hold {layers} layers, got {len(plane)}")
                for layer_rows in plane:
                    if tuple(layer_rows.shape) != (slots, width):
                        raise ValueError(
                            f"every layer's buffer must be [{slots}, {width}], got {tuple(layer_rows.shape)}"
                        )
            self.device_buffers = tuple(list(plane) for plane in device_buffers)
        # The single-plane view, kept because it is the shape every existing caller reads.
        self.device_buffer = self.device_buffers[0] if len(item_bytes) == 1 else self.device_buffers
        # The bookkeeping is host memory: a decode layer reads it for six ids, and a device table cost that layer several
        # host syncs and a dozen small eager ops (SERVING_PERFORMANCE.md, "the warm step").  Only the planes are on the card.
        self.resident = torch.zeros((layers, experts_per_layer), dtype=torch.bool, device=_BOOK)
        self.slot_of = torch.full((layers, experts_per_layer), -1, dtype=torch.long, device=_BOOK)
        # slot -> expert, which is what says whether a slot is free; ``slot_of`` is the inverse.
        self.slot_expert = torch.full((layers, slots), -1, dtype=torch.long, device=_BOOK)
        self.last_used = torch.zeros((layers, experts_per_layer), dtype=torch.long, device=_BOOK)
        self.count = torch.zeros((layers, experts_per_layer), dtype=torch.long, device=_BOOK)
        self.pinned = torch.zeros((layers, experts_per_layer), dtype=torch.bool, device=_BOOK)
        self._clock = 0
        self.fetches = 0
        self.hits = 0
        self.evictions = 0
        self._window_hits = 0
        self._window_fetches = 0
        self._rate_ema: float | None = None
        # The gate-position window: for each of the top-k ranks, how many selections were dropped, and how much routing mass
        # those drops carried.  Accumulated on the device so a tile costs a few tensor adds, read once by the publisher - the
        # counters cannot answer "which experts were lost", which is what decides whether more slots would help
        # (PERFORMANCE_PLAN.md P3, SERVING_PERFORMANCE.md 638).
        self._drop_by_position: list[int] = []
        self._drop_rows = 0
        # Device scalars: a tile must not cost a host round trip (SERVING_PERFORMANCE.md 637); the publisher reads them
        # once the step has ended (``_mass_dropped_fraction``), never through a copy queued behind a running step.
        self._drop_mass_t = torch.zeros((), dtype=torch.float32, device=self.device)
        self._total_mass_t = torch.zeros((), dtype=torch.float32, device=self.device)
        self._mass_pinned = torch.zeros(2, dtype=torch.float32, pin_memory=True)
        self.overflow = 0
        # The host lane that computes a decode step's missed experts (`_native_moe.ExpertLane`), set by the install.
        self.lane = None
        self.lane_selections = 0

    @classmethod
    def from_budget(
        cls,
        *,
        budget_bytes: int,
        host_source,
        layers: int,
        experts_per_layer: int,
        expert_bytes: int | tuple[int, ...],
        **kwargs,
    ) -> "ExpertPageStore":
        """Build the store sized by ``experts_resident_gb``: the budget buys pages *across all the layers*.

        ``slots`` is a per-layer count - the store allocates ``layers x slots`` pages - so the budget is divided by
        the layers as well as by the page.  Dividing only by the page was an over-allocation by a factor of the layer
        count, which for this model is 40: a 64 GB budget would have asked for 290 GB of device pages, which is not a
        cache but an out-of-memory error on the first boot.

        A budget larger than the layer's own expert set clamps to it, and a budget that buys less than one page a layer
        is refused rather than silently rounded down to a store that can hold nothing.
        """
        page_bytes = expert_bytes if isinstance(expert_bytes, int) else sum(expert_bytes)
        if page_bytes <= 0:
            raise ValueError("expert_bytes must be positive")
        # The flag's contract is that a budget buys a cache or the cache is off; dpx_slots_per_layer floors at one so
        # that a *layer* always has residency, which is the right answer for sizing a plane and the wrong one here.
        if int(budget_bytes) // (int(page_bytes) * int(layers)) == 0:
            raise ValueError(
                f"a budget of {budget_bytes} bytes buys no {page_bytes}-byte page a layer over {layers} layers: "
                "the cache is off, and that is expressed by not constructing a store"
            )
        try:
            slots = dpx_slots_per_layer(
                float(budget_bytes) / 1e9,
                layers=layers,
                page_bytes=page_bytes,
                experts_per_layer=experts_per_layer,
            )
        except ValueError as exc:
            raise ValueError(f"a budget of {budget_bytes} bytes buys no {page_bytes}-byte page a layer: {exc}") from exc
        return cls(
            host_source=host_source,
            layers=layers,
            experts_per_layer=experts_per_layer,
            slots=slots,  # already clamped to the layer's expert count by dpx_slots_per_layer
            expert_bytes=expert_bytes,
            **kwargs,
        )

    # -- introspection ---------------------------------------------------------------------------
    def mask(self, layer: int) -> torch.Tensor:
        """The residency bitmap the router's ``apply_residency`` consumes for this layer, on the card."""
        return self.resident[layer].to(self.device)

    def size(self) -> int:
        # The slot table is the truth the operator indexes with: ``_admit`` writes both, but a store assembled from an
        # existing slot pool (or a fetch that took the eviction path) can leave the mask behind, and the page then reports
        # resident 0 while the tile reports 20 slots held (SERVING_PERFORMANCE.md 590-591).
        return int((self.slot_of >= 0).sum().item())

    def per_layer(self) -> torch.Tensor:
        return (self.slot_of >= 0).sum(dim=1)

    def note_selection(self, usable: list, rows: int, weights: torch.Tensor) -> None:
        """Record which of this tile's selections were dropped, by gate rank, and the mass they carried.

        ``usable`` is the host's flat ``[rows * k]`` list of the operator's mask (owned *and* resident); ``weights`` the routing
        weights on the card.  The ranks are counted on the host; the card gets one reduction, two when something dropped.
        """
        k = len(usable) // rows
        if len(self._drop_by_position) != k:
            self._drop_by_position = [0] * k
        dropped = [not ok for ok in usable]
        for index, lost in enumerate(dropped):
            if lost:
                self._drop_by_position[index % k] += 1
        self._drop_rows += rows
        self._total_mass_t += weights.to(torch.float32).sum()
        if any(dropped):
            mask = torch.tensor(dropped, dtype=torch.float32).reshape(weights.shape).to(weights.device)
            self._drop_mass_t += (weights.to(torch.float32) * mask).sum()

    def _mass_dropped_fraction(self) -> float:
        """The share of routing mass dropped, read at a publish once the queued step has ended.

        Never a copy queued behind a running step: such a copy holds its DMA queue until the step ends, and a step
        that waits for the host (the in-graph expert exchange) then deadlocks with it - the host server's own copies
        queue behind it and never land (SERVING_PERFORMANCE.md, "the device deaths"). So the stream is drained first;
        at one publish in ``publish_every`` steps the lost overlap is a fraction of a millisecond a token.
        """
        if self._drop_rows == 0:
            return 0.0
        self._mass_pinned[0].copy_(self._total_mass_t)
        self._mass_pinned[1].copy_(self._drop_mass_t)
        total, dropped = float(self._mass_pinned[0]), float(self._mass_pinned[1])
        return 0.0 if total <= 0 else dropped / total

    def resident_ids(self, layer: int) -> list:
        """The expert ids resident in a layer, by id: the store's inverse slot table, read once a publish."""
        slots = self.slot_expert[int(layer)]
        return [int(expert) for expert in slots[slots >= 0].tolist()]

    def stats(self) -> dict:
        total = self.hits + self.fetches
        # A lifetime average cannot be steered: after one bad stretch it stays low for ever, so it says nothing about the set
        # the cache holds *now*.  The windowed rate is the control signal - exponential, so it follows the current behaviour
        # rather than the history (SERVING_PERFORMANCE.md 634).
        window_hits = self.hits - self._window_hits
        window_fetches = self.fetches - self._window_fetches
        window_total = window_hits + window_fetches
        if window_total:
            instant = window_hits / window_total
            self._rate_ema = instant if self._rate_ema is None else 0.9 * self._rate_ema + 0.1 * instant
            self._window_hits, self._window_fetches = self.hits, self.fetches
        # Every device read below runs once the step in flight has ended: a copy queued behind it would hold the
        # card's DMA engine against the host exchange (SERVING_PERFORMANCE.md, "the device deaths").
        torch.hpu.current_stream().synchronize()
        return {
            "resident": float(self.size()),
            "slots": float(self.slots * self.layers),
            "hits": float(self.hits),
            "fetches": float(self.fetches),
            # Selections the host lane computed instead of paging (a decode step's misses).
            "lane": float(self.lane_selections),
            "evictions": float(self.evictions),
            "overflow": float(self.overflow),
            "true_rate": 0.0 if total == 0 else self.hits / total,
            "true_rate_window": self._rate_ema if self._rate_ema is not None else (0.0 if total == 0 else self.hits / total),
            # Which experts, not only how many: "800 of 800" is compatible with the wrong 800, and the page's per-layer
            # heatmap cannot answer "is layer 17 holding the experts it needs" (SERVING_PERFORMANCE.md 625).
            "experts_per_layer": int(self.slot_of.shape[1]),
            # The plan's section 4 asks for three fractions, not one rate.  true_expert_rate is what `true_rate` measures here
            # (a selection served by the expert the model chose); fetch_rate is its complement; substitution_rate is *absent*
            # because no substitution is wired into the running path (635) and a zero would read as a measurement.
            "true_expert_rate": 0.0 if total == 0 else self.hits / total,
            "fetch_rate": 0.0 if total == 0 else self.fetches / total,
            "drop_by_position": list(self._drop_by_position),
            "mass_dropped_fraction": self._mass_dropped_fraction(),
            "per_layer_ids": [self.resident_ids(layer) for layer in range(self.layers)],
        }

    # -- access ----------------------------------------------------------------------------------
    def fetch(self, layer: int, experts) -> torch.Tensor:
        """Make a layer's experts resident; returns a bool mask of the ones that had to be paged in."""
        index = torch.as_tensor(experts, dtype=torch.long, device=_BOOK)
        if index.dim() != 1:
            raise ValueError("fetch takes a list of expert ids for one layer")
        needed = ~self.resident[layer, index]
        self._clock += 1
        wanted = index[needed]
        overwrote = 0
        if wanted.numel():
            # Evict and admit a whole layer's misses in one pass.  `_admit` did five scalar device writes and a 384-wide
            # argmin *per expert*, so a thrashing step spent its time in kernel launches: admission is now a handful of
            # vectorised ops per layer plus the page copies themselves (SERVING_PERFORMANCE.md 634).
            overwrote = self._admit_many(layer, wanted)
        self.last_used[layer, index] = self._clock
        self.count[layer, index] += 1
        self.hits += int((~needed).sum().item())
        # This drain is a *write-after-read* fence.  Removing it entirely measured 1.33x the decode rate and corrupted the answer
        # (` 1. 2.`), and keeping pages with LRU without it corrupted it differently (` a city.`) - both are the same hazard:
        # an evicted slot is overwritten while an in-flight kernel may still be reading it.  Only an *eviction* can do that; an
        # admission into free slots writes rows nothing has read yet, so the fence is taken only then, which is where the 1.33x
        # comes from without the corruption (SERVING_PERFORMANCE.md 636-637).  A device-side event would remove even this stall
        # - the KV path fences the same hazard that way - but `wait_event` is unproven on this backend (627).
        if overwrote:
            _drain_stream()
        return needed

    def _evict_scores(self, layer: int) -> torch.Tensor:
        """This layer's victim scores: lowest is evicted.  LRU is the least recently used, LFU a decaying frequency."""
        if self.policy == "lfu":
            age = (self._clock - self.last_used[layer]).to(torch.float32)
            return self.count[layer].to(torch.float32) / (1.0 + self.decay * age)
        return self.last_used[layer].to(torch.float32)

    def _admit_many(self, layer: int, wanted: torch.Tensor) -> int:
        """Make a vector of experts resident, evicting as few pages as possible, with one tensor op per decision.

        A layer can be asked for more experts than its whole pool: the per-expert path used to admit them one at a time and
        evict its own earlier admissions, so what survived was the *last* ``slots`` of the request.  Admitting the last
        ``slots`` directly is the same resident set with one decision instead of ``need`` of them.
        """
        need = int(wanted.numel())
        if need > self.slots:
            # More misses than the layer has slots: the per-expert path admits them one at a time and evicts its own earlier
            # admissions, so the eviction accounting and the surviving set are what they always were.
            for expert in wanted.tolist():
                self._admit_one(layer, int(expert))
            return 1
        free = (self.slot_expert[layer] < 0).nonzero().flatten()
        evicted = 0
        if free.numel() < need:
            evictable = self.resident[layer] & ~self.pinned[layer]
            if self.per_layer_floor:
                live = int(self.resident[layer].sum().item())
                evictable = evictable & (live > self.per_layer_floor)
            shortfall = need - int(free.numel())
            # A stable sort, so equal scores go to the lowest expert id: topk's tie order differs between devices.
            victims = torch.argsort(self._evict_scores(layer).masked_fill(~evictable, float("inf")), stable=True)[
                : min(shortfall, int(evictable.sum().item()))
            ]
            if victims.numel() < shortfall:
                self.overflow += 1
                raise RuntimeError(
                    f"expert store layer {layer} is full of pinned pages; cannot admit expert {int(wanted[0])}"
                )
            freed = self.slot_of[layer, victims]
            self.resident[layer, victims] = False
            self.slot_of[layer, victims] = -1
            self.slot_expert[layer, freed] = -1
            self.evictions += int(victims.numel())
            evicted = int(victims.numel())
            free = torch.cat([free, freed])
        slots = free[:need]
        # "Batch a layer's misses into one gather of independent DMA copies; the cost is bytes-bound once more than three or
        # four pages are needed" (EXPERT_RESIDENCY_PLAN.md section 3).  One gather plus one host->device copy per plane for the
        # whole layer, instead of a copy per expert per plane: at 20 MB a page the per-copy call overhead dominated, which is
        # what made a thrashing step cost seconds (SERVING_PERFORMANCE.md 634).
        source = self.host_source[layer]
        # A layer's source is one plane when the page has one plane, and a tuple of planes otherwise; a single 2-D tensor is the
        # one-plane form, not a sequence of planes.
        planes = source if isinstance(source, (tuple, list)) else (source,)
        missing = wanted.tolist()
        for plane, buffer in zip(planes, self.device_buffers):
            target = buffer[layer]
            target.index_copy_(0, slots.to(target.device), _device_rows(plane, missing, target.device))
        self.fetches += need
        self.resident[layer, wanted] = True
        self.slot_of[layer, wanted] = slots
        self.slot_expert[layer, slots] = wanted
        return 0 if not evicted else 1

    def plane_views(self, layer: int, *, dtypes, shapes) -> tuple[torch.Tensor, ...]:
        """One layer's device planes as the expert operator reads them: typed views over the slot buffers.

        The operator indexes its weight plane by the ids the routing emits (``moe.HpuPreparedMxfp4ExpertWeights``
        takes ``layer.w13_weight`` untouched and reads ``num_local_experts`` off its first dimension), so binding the
        operator's planes to these views is the whole of "the MoE reads the pool": the ids are slots, the plane is
        the pool, and no expert is copied (SERVING_PERFORMANCE.md 520).

        A view, not a copy - writes through it land in the slot buffer, which is what ``_admit`` relies on.
        """
        if len(dtypes) != len(self.item_bytes) or len(shapes) != len(self.item_bytes):
            raise ValueError(
                f"a page has {len(self.item_bytes)} planes, got {len(dtypes)} dtypes and {len(shapes)} shapes"
            )
        views = []
        for buffer, dtype, shape in zip(self.device_buffers, dtypes, shapes):
            rows = buffer[int(layer)]
            expected = int(torch.tensor(shape).prod().item()) * torch.tensor([], dtype=dtype).element_size()
            if rows.shape[1] != expected:
                raise ValueError(
                    f"plane of {rows.shape[1]} bytes cannot hold {tuple(shape)} {dtype}: needs {expected}"
                )
            views.append(rows.view(dtype).view(self.slots, *shape))
        return tuple(views)

    def release(self, layer: int, experts) -> None:
        index = torch.as_tensor(experts, dtype=torch.long, device=_BOOK)
        slots = self.slot_of[layer, index]
        live = slots >= 0
        if not bool(live.any()):
            return
        for buffer in self.device_buffers:
            buffer[layer].index_fill_(0, slots[live].to(buffer[layer].device), 0)
        self.slot_of[layer, index[live]] = -1
        self.slot_expert[layer, slots[live]] = -1
        self.resident[layer, index[live]] = False
        self.pinned[layer, index[live]] = False
        _drain_stream()

    def pin(self, layer: int, experts) -> None:
        index = torch.as_tensor(experts, dtype=torch.long, device=_BOOK)
        self.pinned[layer, index] = True

    def unpin(self, layer: int, experts) -> None:
        index = torch.as_tensor(experts, dtype=torch.long, device=_BOOK)
        self.pinned[layer, index] = False

    # -- admission ---------------------------------------------------------------------------------
    def _admit_one(self, layer: int, expert: int) -> None:
        """Admit one expert, evicting a victim when the layer is full.  Used only when a layer's misses exceed its slots."""
        free = self.slot_expert[layer] < 0
        if bool(free.any()):
            slot = int(free.nonzero()[0].item())
        else:
            victim = self._victim(layer)
            if victim is None:
                self.overflow += 1
                raise RuntimeError(
                    f"expert store layer {layer} is full of pinned pages; cannot admit expert {expert}"
                )
            slot = int(self.slot_of[layer, victim].item())
            self.resident[layer, victim] = False
            self.slot_of[layer, victim] = -1
            self.slot_expert[layer, slot] = -1
            self.evictions += 1
        source = self.host_source[layer]
        planes = source if isinstance(source, (tuple, list)) else (source,)
        if len(planes) == 1:
            self.device_buffers[0][layer][slot].copy_(planes[0][expert])
        else:
            for plane, buffer in zip(planes, self.device_buffers):
                buffer[layer][slot].copy_(plane[expert])
        self.resident[layer, expert] = True
        self.slot_of[layer, expert] = slot
        self.slot_expert[layer, slot] = expert
        self.last_used[layer, expert] = self._clock
        self.count[layer, expert] += 1
        self.fetches += 1

    def _victim(self, layer: int):
        """The layer's least valuable evictable expert, or None when every page is pinned or floored."""
        evictable = self.resident[layer] & ~self.pinned[layer]
        if self.per_layer_floor and int(self.resident[layer].sum().item()) <= self.per_layer_floor:
            return None
        if not bool(evictable.any()):
            return None
        return int(torch.argmin(self._evict_scores(layer).masked_fill(~evictable, float("inf"))).item())

def card_status(
    *,
    card: int,
    dp_size: int,
    expert: dict,
    kv: dict,
    requests: dict | None = None,
    device: dict | None = None,
    host: dict | None = None,
) -> dict:
    """One card's status, in the shape ``/dsv41/status`` serves and the UI renders.

    The numbers are the two caches' own accounting, not a second measurement: ``expert`` is an ``ExpertPageStore``'s
    ``stats()`` and ``kv`` is the per-tier page counts and hits the state pool already keeps.  Building the payload
    here rather than in the proxy is deliberate - the stores know their numbers, the proxy only merges what the
    instances report (EXPERT_RESIDENCY_PLAN.md 9).
    """
    requests = requests or {}
    return {
        "card": int(card),
        "dp_size": int(dp_size),
        "experts": {
            "resident": float(expert.get("resident", 0.0)),
            "slots": float(expert.get("slots", 0.0)),
            "true_rate": float(expert.get("true_rate", 0.0)),
            # The current rate, not the lifetime one: this is what a controller would act on, and what the operator should read.
            "true_rate_window": float(expert.get("true_rate_window", expert.get("true_rate", 0.0))),
            # The two fractions this port can actually measure, and the gate-position window that says whether a dropped expert
            # was the model's first choice or its sixth (PERFORMANCE_PLAN.md P3).
            "true_expert_rate": float(expert.get("true_expert_rate", expert.get("true_rate", 0.0))),
            "fetch_rate": float(expert.get("fetch_rate", 0.0)),
            "drop_by_position": [float(value) for value in expert.get("drop_by_position", [])],
            "mass_dropped_fraction": float(expert.get("mass_dropped_fraction", 0.0)),
            # The page reads `experts.hits` beside `fetches`; without the key it rendered null, which is not the same
            # statement as "no hits" (SERVING_PERFORMANCE.md 590).
            "hits": float(expert.get("hits", 0.0)),
            "fetches": float(expert.get("fetches", 0.0)),
            "evictions": float(expert.get("evictions", 0.0)),
            "overflow": float(expert.get("overflow", 0.0)),
            # Per layer, which is what the heatmap needs: the store knows residency per layer, and a single scalar
            # would hide a layer that is being paged out constantly (EXPERT_RESIDENCY_PLAN.md 9).
            "per_layer": [float(value) for value in expert.get("per_layer", [])],
            # Which experts, as ids, per layer.  Absent when the store cannot say (a dict-only caller), never a
            # placeholder list that would read as "no experts resident" (SERVING_PERFORMANCE.md 625).
            **(
                {
                    "experts_per_layer": int(expert["experts_per_layer"]),
                    "per_layer_ids": [[int(e) for e in ids] for ids in expert["per_layer_ids"]],
                }
                if "per_layer_ids" in expert
                else {}
            ),
        },
        # The card itself: memory in use and the share of wall time the device spent computing.  Only the keys the caller
        # measured, so an unmeasured number stays absent rather than becoming a zero or a guess (SERVING_PERFORMANCE.md 596).
        "device": {
            key: float(value)
            for key, value in (device or {}).items()
            if key in ("vram_used_gb", "vram_total_gb", "vram_util")
        },
        "compute": {
            key: float(value) for key, value in (device or {}).items() if key in ("busy", "ms_per_step")
        },
        # The host (RAM) tier's experts: the checkpoint's own set, and how much of it is pinned.
        "host": {key: float(value) for key, value in (host or {}).items()},
        # Only the tiers the caller actually measured.  A tier reported as 0 pages is a claim that it is empty; the host and
        # disk tiers are not wired to this payload at all, so writing 0 for them was a false statement (the page now shows
        # them as unknown) - SERVING_PERFORMANCE.md 596.
        "kv": {
            tier: {
                "pages": float(kv[f"{tier}_pages"]),
                "hits": float(kv.get(f"{tier}_hits", 0.0)),
            }
            for tier in ("vram", "ram", "disk")
            if f"{tier}_pages" in kv
        },
        "requests": {
            "active": float(requests.get("active", 0.0)),
            "tokens": float(requests.get("tokens", 0.0)),
        },
    }


def prometheus_lines(*, card: int, expert: dict, kv: dict, requests: dict | None = None) -> list[str]:
    """The same numbers as Prometheus text: ``dsv41_*`` series with a ``card`` label, one line each.

    Kept beside ``card_status`` so the two cannot drift: a number the UI shows is a number the scrape shows, and the
    plan's three fractions (true-expert, substituted, fetched) are named unambiguously rather than as a "hit rate".
    """
    requests = requests or {}
    lines = [
        "# HELP dsv41_expert_resident Resident expert pages on this card.",
        "# TYPE dsv41_expert_resident gauge",
        f'dsv41_expert_resident{{card="{card}"}} {float(expert.get("resident", 0.0))}',
        "# TYPE dsv41_expert_slots gauge",
        f'dsv41_expert_slots{{card="{card}"}} {float(expert.get("slots", 0.0))}',
        "# TYPE dsv41_expert_true_rate gauge",
        f'dsv41_expert_true_rate{{card="{card}"}} {float(expert.get("true_rate", 0.0))}',
        "# TYPE dsv41_expert_fetches_total counter",
        f'dsv41_expert_fetches_total{{card="{card}"}} {float(expert.get("fetches", 0.0))}',
        "# TYPE dsv41_expert_evictions_total counter",
        f'dsv41_expert_evictions_total{{card="{card}"}} {float(expert.get("evictions", 0.0))}',
        "# TYPE dsv41_expert_overflow_total counter",
        f'dsv41_expert_overflow_total{{card="{card}"}} {float(expert.get("overflow", 0.0))}',
    ]
    for layer, resident in enumerate(expert.get("per_layer", []) or []):
        lines.append(f'dsv41_expert_resident{{card="{card}",layer="{layer}"}} {float(resident)}')
    for tier in ("vram", "ram", "disk"):
        lines.append(f'dsv41_kv_pages{{card="{card}",tier="{tier}"}} {float(kv.get(f"{tier}_pages", 0.0))}')
        lines.append(f'dsv41_kv_hits_total{{card="{card}",tier="{tier}"}} {float(kv.get(f"{tier}_hits", 0.0))}')
    lines.append(f'dsv41_requests_active{{card="{card}"}} {float(requests.get("active", 0.0))}')
    lines.append(f'dsv41_request_tokens{{card="{card}"}} {float(requests.get("tokens", 0.0))}')
    return lines

#: The disk tier stores whole pages of the model's page size - ``geometry.PAGE_TOKENS``, the 128 tokens the SWA store
#: and the compressed caches are paged by.  A partial page is never written: a restore recomputes it, because the
#: window it would need to rebuild is the page before it (EXPERT_RESIDENCY_PLAN.md 6, DEEPINFER_STUDY.md 4).
SWA_PAGE_TOKENS = PAGE_TOKENS


def storable_tokens(prefix_tokens: int, *, page_tokens: int = SWA_PAGE_TOKENS) -> int:
    """How many tokens of a finished prefix the disk tier can store: whole pages, the tail left for a recompute."""
    if prefix_tokens < 0:
        raise ValueError(f"a prefix cannot have {prefix_tokens} tokens")
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    return (prefix_tokens // page_tokens) * page_tokens


@dataclass(frozen=True)
class DiskTierPlan:
    """What the third tier does with a finished prefix, in tokens and pages."""

    prefix_tokens: int
    stored_tokens: int
    recomputed_tokens: int
    page_tokens: int

    @property
    def stored_pages(self) -> int:
        return self.stored_tokens // self.page_tokens

    def bytes(self, page_bytes: int) -> int:
        return self.stored_pages * page_bytes


def disk_tier_plan(prefix_tokens: int, *, page_tokens: int = SWA_PAGE_TOKENS) -> DiskTierPlan:
    """The store side of the boundary rule: whole pages in, the trailing partial page recomputed on a hit."""
    stored = storable_tokens(prefix_tokens, page_tokens=page_tokens)
    return DiskTierPlan(
        prefix_tokens=prefix_tokens,
        stored_tokens=stored,
        recomputed_tokens=prefix_tokens - stored,
        page_tokens=page_tokens,
    )


def restore_span(
    prefix_tokens: int, *, window_tokens: int, page_tokens: int = SWA_PAGE_TOKENS
) -> tuple[int, int, int]:
    """The restore side: the tokens a hit must fetch for a request continuing at ``prefix_tokens``.

    The window that has to exist is the last ``window_tokens`` of the prefix, widened to whole pages because a page
    is the unit the tier stores, and clamped to the prefix.  Returns ``(first_page, last_page_exclusive, leading)``,
    where ``leading`` is the number of tokens in the first page that the caller recomputes because the stored page
    starts before the window.
    """
    if prefix_tokens < 0 or window_tokens <= 0:
        raise ValueError("the prefix must be non-negative and the window positive")
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    stored = storable_tokens(prefix_tokens, page_tokens=page_tokens)
    if stored == 0:
        return 0, 0, 0
    window_start = max(0, stored - window_tokens)
    first_page = window_start // page_tokens
    last_page = stored // page_tokens
    leading = window_start - first_page * page_tokens
    return first_page, last_page, leading


def validate_dsv41_storage_backend(backend, *, page_size: int, page_tokens: int = SWA_PAGE_TOKENS) -> None:
    """Refuse a tier-3 backend whose page size cannot hold the DSV4.1 state page.

    The generic selection (``StorageBackendFactory``) knows nothing about this model's 128-token page, and a backend
    built for a token-granular KV layout would store rows whose window cannot be rebuilt - the same defect the SWA
    store's boundary rule exists to prevent, one layer down.  A backend that reports no page size is opaque rather
    than wrong, so it is judged by the pool's page size instead of being refused: only a *reported* incompatibility
    is an error.
    """
    reported = getattr(backend, "page_size", None)
    if reported is None:
        reported = page_size
    error = swa_boundary_error(int(reported), page_tokens=page_tokens)
    if error is not None:
        raise ValueError(f"the DSV4.1 disk tier refuses this storage backend: {error}")


def swa_boundary_error(page_size: int, *, page_tokens: int = SWA_PAGE_TOKENS) -> str | None:
    """The reason the disk tier cannot be used at this page size, or None when the boundary rule can hold.

    The tier stores by page, and the SWA store's rows are only meaningful at the model's page boundary, so a
    configured page size that does not divide it would store rows whose window cannot be rebuilt.
    """
    if page_size <= 0:
        return f"page size {page_size} is not positive"
    if page_tokens % page_size:
        return f"page size {page_size} does not divide the {page_tokens}-token state page"
    return None

def write_status(path, payload: dict) -> None:
    """Publish one card's status atomically: a reader sees the old file or the new one, never half of either.

    The scheduler and the frontend that serves ``/dsv41/status`` are different processes, so the status travels
    through a file rather than a request: the scheduler writes it, the proxy reads every card's file and merges them
    (``read_status_dir``).  Written to a temporary name in the same directory and renamed, because the page polls.
    """
    import json
    import os
    import pathlib
    import tempfile

    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(target.parent), prefix=".status-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_status(path, *, stale_after_s: float | None = 5.0, now: float | None = None) -> dict | None:
    """One card's published status, or None when it is missing, unreadable or older than ``stale_after_s``.

    A stale file is not a status: the page must show a gap rather than a number from a card that stopped reporting.
    """
    import json
    import pathlib
    import time

    target = pathlib.Path(path)
    try:
        stat = target.stat()
    except FileNotFoundError:
        return None
    if stale_after_s is not None:
        age = (time.time() if now is None else now) - stat.st_mtime
        if age > stale_after_s:
            return None
    try:
        return json.loads(target.read_text())
    except (OSError, ValueError):
        return None


def read_status_dir(directory, *, stale_after_s: float | None = 5.0, now: float | None = None):
    """Every card's status in ``directory``: returns ``(cards, errors)``, with missing cards named in ``errors``.

    ``cards`` are ordered by card id; ``errors`` name the files that were unreadable or stale, so the page shows the
    gap instead of a total that silently omits a card.
    """
    import pathlib

    root = pathlib.Path(directory)
    cards: list[dict] = []
    errors: list[str] = []
    if not root.is_dir():
        return cards, [f"status directory {root} does not exist"]
    for path in sorted(root.glob("*.json")):
        payload = read_status(path, stale_after_s=stale_after_s, now=now)
        if payload is None:
            errors.append(f"{path.name}: missing or stale")
            continue
        cards.append(payload)
    return cards, errors

def publish_card_status(
    directory,
    *,
    card: int,
    dp_size: int,
    expert_store=None,
    expert: dict | None = None,
    kv: dict | None = None,
    requests: dict | None = None,
    device: dict | None = None,
    host: dict | None = None,
):
    """Publish this card's status for the page and the dispatcher, from whatever holds the store.

    This is the producer the ``/dsv41/status`` page and the ``EXPERT_AWARE`` dispatcher were waiting for: the runner
    that owns the expert cache calls it on its metrics tick, and it writes ``card<N>.json`` into the shared directory
    through ``write_status`` (atomic, so a polling reader never sees half a payload).  ``expert_store`` is read for
    its own accounting - ``stats()`` for the totals and ``per_layer()`` for the heatmap - so the publisher never
    invents a number; a caller that holds only a dict passes ``expert=`` instead.

    Returns the path written.  The scheduling of the call is the runner's business, not this function's: it is the
    publish, and it needs no device of its own.
    """
    import pathlib

    if expert is None:
        if expert_store is None:
            raise ValueError("publish_card_status needs an expert store or an expert stats dict")
        stats = dict(expert_store.stats())
        per_layer = expert_store.per_layer()
        if hasattr(per_layer, "tolist"):
            per_layer = per_layer.tolist()
        stats["per_layer"] = [float(value) for value in per_layer]
        expert = stats
    payload = card_status(
        card=card,
        dp_size=dp_size,
        expert=expert,
        kv=kv or {},
        requests=requests,
        device=device or {},
        host=host or {},
    )
    target = pathlib.Path(directory) / f"card{int(card)}.json"
    write_status(target, payload)
    return target

class ExpertCacheRuntime:
    """One card's expert cache, owned: the store and its status.

    - it constructs the store from ``experts_resident_gb`` (``from_budget``), so the budget that the KV solver charges
      is the budget the cache uses;
    - ``tick`` publishes the card's status every ``publish_every`` steps, at most once in ``_STATUS_MIN_SECONDS``
      (``publish_card_status``), which is what the page and the EXPERT_AWARE dispatcher read; ``due`` and
      ``publish`` are its two halves, for a caller whose inputs cost something to gather.

    Paging is the store's: ``moe.translate_to_slots`` pages a tile's selections before the operator reads them.
    """

    def __init__(
        self,
        *,
        host_source,
        layers: int,
        experts_per_layer: int,
        budget_gb: float,
        expert_bytes: int | tuple[int, ...] = 20_000_000,
        policy: str = "lru",
        decay: float = 0.0,
        per_layer_floor: int = 0,
        device: str = "hpu",
        card: int = 0,
        dp_size: int = 1,
        status_dir=None,
        publish_every: int = 8,
        device_buffers=None,
    ) -> None:
        # One card's in-graph host server (``_preload_expert_window``); None under expert parallelism.
        self.host_server = None
        self.store = ExpertPageStore.from_budget(
            budget_bytes=int(float(budget_gb) * 1e9),
            host_source=host_source,
            layers=layers,
            experts_per_layer=experts_per_layer,
            expert_bytes=expert_bytes,
            policy=policy,
            decay=decay,
            per_layer_floor=per_layer_floor,
            device=device,
            device_buffers=device_buffers,
        )
        self.layers = layers
        self.card = card
        self.dp_size = dp_size
        self.status_dir = status_dir
        self.publish_every = max(1, int(publish_every))
        # The RAM tier's numbers, set by whoever holds its source (the loader): the checkpoint's expert set and how much of
        # it is pinned.  Empty until then, so the page shows no host row rather than a zero.
        self.host_stats: dict = {}
        self._steps = 0
        self._published = 0
        self._last_publish = -float("inf")

    def tick(self, *, kv=None, requests=None, device=None) -> bool:
        """Publish the card's status on the metrics cadence; returns whether this call published."""
        if not self.due():
            return False
        self.publish(kv=kv, requests=requests, device=device)
        return True

    def due(self) -> bool:
        """Counts a step; whether it publishes: every ``publish_every`` steps, at most once in ``_STATUS_MIN_SECONDS``."""
        self._steps += 1
        if not self.status_dir or self._steps % self.publish_every:
            return False
        now = time.monotonic()
        if now - self._last_publish < _STATUS_MIN_SECONDS:
            return False
        self._last_publish = now
        return True

    def publish(self, *, kv=None, requests=None, device=None) -> None:
        if self.host_server is not None:
            self.host_stats.update(self.host_server.status())
        publish_card_status(
            self.status_dir,
            card=self.card,
            dp_size=self.dp_size,
            expert_store=self.store,
            kv=kv or {},
            requests=requests,
            device=device or {},
            host=self.host_stats,
        )
        self._published += 1

    # -- metrics --------------------------------------------------------------------------------
    def stats(self) -> dict:
        stats = self.store.stats()
        stats["steps"] = float(self._steps)
        stats["published"] = float(self._published)
        return stats

#: The plane names a prepared shard gives one layer's routed experts, in the order a page carries them.  ``w13`` holds
#: the fused gate+up rows, ``w2`` the down rows, and each has a BF16-labelled scale plane whose payload is int16
#: (prepared_load's own note).  Used only to build a PreparedExpertPlanes; a deployment with another layout passes its
#: own.
#: The layer attribute each of ``EXPERT_PLANE_NAMES`` lands in, in the same order.
_PLANE_ATTRIBUTES = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
)

EXPERT_PLANE_NAMES = (
    "layers.{layer}.ffn.experts.w13_q16",
    "layers.{layer}.ffn.experts.w2_q16",
    "layers.{layer}.ffn.experts.w13_s16",
    "layers.{layer}.ffn.experts.w2_s16",
)


class _PlaneRows:
    """One plane of one layer's experts, read a row at a time from the shard.

    The store admits an expert, so the read is exactly that expert's bytes: 20 MB a page at the prepared layout, taken
    with a seek rather than by materialising the plane (which would be 2.3 GB a plane a layer).  This is the disk tier
    the plan describes - the page cache is the RAM tier, and there is no second copy.
    """

    def __init__(self, path: str, name: str, *, experts: int, width: int) -> None:
        self.path = path
        self.name = name
        self._experts = int(experts)
        self.width = int(width)

    def __getitem__(self, expert: int) -> torch.Tensor:
        from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import _read_expert_rows

        rows = _read_expert_rows(self.path, self.name, int(expert), int(expert) + 1)
        raw = np.ascontiguousarray(rows).view(np.uint8).reshape(-1)
        if raw.size != self.width:
            raise ValueError(
                f"{self.name}: expert {expert} is {raw.size} bytes, the page plane is {self.width}"
            )
        return torch.from_numpy(raw.copy())

    def device_rows(self, experts, device) -> torch.Tensor:
        return torch.stack([self[expert] for expert in experts]).to(device)

    @property
    def shape(self) -> tuple[int, int]:
        """``[experts, width]``, which is the shape the store validates a host layer against."""
        return (int(self._experts), self.width)


def join_tp_halves(half0: torch.Tensor, half1: torch.Tensor, *, axis: str) -> torch.Tensor:
    """Join two TP ranks' halves of one expert plane into the plane a single rank must hold.

    ``w13`` and its scales split on the **row-block** axis: each half holds half the 128-row blocks, so the join stacks
    them.  ``w2`` and its scales split on the **reduction** axis, inside each row - the prepared row layout is
    ``[k_bytes, 64, 2]`` with ``k_bytes`` outermost - so the join appends the second half's bytes to the first's *per row*,
    not page after page (SERVING_PERFORMANCE.md 561-562).
    """
    if axis not in ("rows", "stream"):
        raise ValueError(f"a TP join is on 'rows' or 'stream', got {axis!r}")
    return torch.cat([half0, half1], dim=0 if axis == "rows" else -1)


class _JoinedPlaneRows:
    """One plane of one layer as the join of two TP ranks' halves, still read a row at a time.

    ``rows`` is the plane's row count from the shard header (the block count for ``w13``, 40 for ``w2``); with it the two
    joins are distinguishable without guessing, and nothing is materialised - the disk tier stays the shard's page cache.
    """

    def __init__(self, halves, *, axis: str, rows: int, experts: int) -> None:
        if len(halves) != 2:
            raise ValueError(f"a TP join needs two halves, got {len(halves)}")
        if axis not in ("rows", "stream"):
            raise ValueError(f"a TP join is on 'rows' or 'stream', got {axis!r}")
        self.halves = tuple(halves)
        self.axis = axis
        self.rows = int(rows)
        self._experts = int(experts)

    def __getitem__(self, expert: int) -> torch.Tensor:
        first, second = (torch.asarray(half[int(expert)], dtype=torch.uint8).view(self.rows, -1)
                         for half in self.halves)
        return join_tp_halves(first, second, axis=self.axis).reshape(-1)

    def device_rows(self, experts, device) -> torch.Tensor:
        return torch.stack([self[expert] for expert in experts]).to(device)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._experts), sum(int(half.width) for half in self.halves))


class PreparedExpertPlanes:
    """A layer's expert planes as the store wants them: ``source[layer]`` is a tuple of per-plane row readers.

    Nothing is materialised: the store asks for an expert and this reads that expert's bytes, so the host tier is the
    shard's page cache.  ``shards`` is one path a stage; a layer is looked up in the stage that holds it, because the
    prepared directory splits the layers between the pipeline stages and a DP-X card owns all of them.
    """

    def __init__(
        self,
        *,
        shards,
        layers: int,
        experts: int,
        planes=EXPERT_PLANE_NAMES,
        widths,
        tp_pairs=None,
        join_axes=None,
        join_rows=None,
    ) -> None:
        """``tp_pairs`` joins two TP ranks' halves per stage: one ``(tp0, tp1)`` path a stage.

        A prepared artifact with ``pp*-tp0`` and ``pp*-tp1`` shards stores *half* of each expert's intermediate width in
        every shard, so a one-rank serve must read both.  ``join_axes`` and ``join_rows`` say, per plane, whether the halves
        stack on rows or append within each row, and how many rows a half has (SERVING_PERFORMANCE.md 561-562).
        """
        if not shards:
            raise ValueError("the source needs at least one shard")
        if layers % len(shards):
            raise ValueError(f"{layers} layers do not divide over {len(shards)} shards")
        if len(planes) != len(widths):
            raise ValueError(f"{len(planes)} plane names but {len(widths)} widths")
        self.shards = tuple(str(path) for path in shards)
        self.layers = int(layers)
        self.experts = int(experts)
        self.planes = tuple(planes)
        self.widths = tuple(int(width) for width in widths)
        self.layers_per_shard = self.layers // len(self.shards)
        self.tp_pairs = (tuple(tuple(pair) for pair in tp_pairs) if tp_pairs else None)
        if self.tp_pairs is not None and len(self.tp_pairs) != len(self.shards):
            raise ValueError(f"{len(self.tp_pairs)} TP pairs for {len(self.shards)} stages")
        self.join_axes = tuple(join_axes) if join_axes else None
        self.join_rows = tuple(int(value) for value in join_rows) if join_rows else None

    def __len__(self) -> int:
        return self.layers

    def shard_for(self, layer: int) -> str:
        return self.shards[int(layer) // self.layers_per_shard]

    def __getitem__(self, layer: int):
        path = self.shard_for(layer)
        stage = int(layer) // self.layers_per_shard
        out = []
        for index, (name, width) in enumerate(zip(self.planes, self.widths)):
            filled = name.format(layer=int(layer))
            axis = self.join_axes[index] if self.join_axes is not None else None
            if self.tp_pairs is None or axis is None:
                out.append(_PlaneRows(path, filled, experts=self.experts, width=width))
                continue
            # Each half holds half the page; the joined plane is what the operator's contract wants.
            first, second = self.tp_pairs[stage]
            out.append(
                _JoinedPlaneRows(
                    (
                        _PlaneRows(first, filled, experts=self.experts, width=width // 2),
                        _PlaneRows(second, filled, experts=self.experts, width=width // 2),
                    ),
                    axis=axis,
                    rows=self.join_rows[index],
                    experts=self.experts,
                )
            )
        return tuple(out)

    @property
    def expert_bytes(self) -> tuple[int, ...]:
        """The page's plane widths, which is what ``ExpertPageStore.from_budget`` divides the budget by."""
        return self.widths


class Dsv41StatusCollector:
    """The DP-X numbers as a ``prometheus_client`` collector, for the registry ``/metrics`` is mounted from.

    ``utils/common`` mounts ``/metrics`` on a registry it owns, so the way to be scraped is to register a collector
    there rather than to render text beside it: this one reads the same ``card_status`` payloads the page does
    (``source()`` returns one per card) and yields them as metric families.  The per-layer residency is its own family
    - 40 series a card, which is what the layer heatmap needs and what one gauge cannot carry.

    ``source`` is a zero-argument callable so a scrape sees the state at scrape time, not at registration time.
    """

    def __init__(self, source) -> None:
        self._source = source

    def collect(self):  # noqa: D401 - prometheus_client's protocol
        from prometheus_client.core import GaugeMetricFamily

        cards = list(self._source() or [])
        resident = GaugeMetricFamily(
            "dsv41_expert_resident", "Resident expert pages on this card.", labels=["card"]
        )
        slots = GaugeMetricFamily("dsv41_expert_slots", "Expert pages the card's budget buys.", labels=["card"])
        true_rate = GaugeMetricFamily(
            "dsv41_expert_true_rate", "Selections served by the expert the model chose.", labels=["card"]
        )
        fetches = GaugeMetricFamily("dsv41_expert_fetches_total", "Expert pages fetched.", labels=["card"])
        per_layer = GaugeMetricFamily(
            "dsv41_expert_resident_layer", "Resident expert pages on one layer.", labels=["card", "layer"]
        )
        kv_pages = GaugeMetricFamily(
            "dsv41_kv_pages", "State pages held, by tier.", labels=["card", "tier"]
        )
        kv_hits = GaugeMetricFamily(
            "dsv41_kv_hits_total", "State pages served from a tier, by tier.", labels=["card", "tier"]
        )
        active = GaugeMetricFamily("dsv41_requests_active", "Requests on this card.", labels=["card"])
        tokens = GaugeMetricFamily("dsv41_request_tokens", "Tokens the card is holding.", labels=["card"])

        for card in cards:
            label = str(card.get("card", 0))
            expert = card.get("experts", {})
            resident.add_metric([label], float(expert.get("resident", 0.0)))
            slots.add_metric([label], float(expert.get("slots", 0.0)))
            true_rate.add_metric([label], float(expert.get("true_rate", 0.0)))
            fetches.add_metric([label], float(expert.get("fetches", 0.0)))
            for layer, value in enumerate(expert.get("per_layer", []) or []):
                per_layer.add_metric([label, str(layer)], float(value))
            for tier, values in (card.get("kv") or {}).items():
                kv_pages.add_metric([label, str(tier)], float(values.get("pages", 0.0)))
                kv_hits.add_metric([label, str(tier)], float(values.get("hits", 0.0)))
            requests = card.get("requests", {})
            active.add_metric([label], float(requests.get("active", 0.0)))
            tokens.add_metric([label], float(requests.get("tokens", 0.0)))

        yield resident
        yield slots
        yield true_rate
        yield fetches
        yield per_layer
        yield kv_pages
        yield kv_hits
        yield active
        yield tokens


def register_dsv41_metrics(registry, source) -> "Dsv41StatusCollector":
    """Register the DP-X collector on the registry ``/metrics`` is mounted from; returns it so a caller can keep it."""
    collector = Dsv41StatusCollector(source)
    registry.register(collector)
    return collector

def dpx_slots_per_layer(budget_gb: float, *, layers: int, page_bytes: int, experts_per_layer: int) -> int:
    """How many experts of one layer the DP-X budget keeps resident.

    This is the number the model's expert planes have to be allocated with instead of the checkpoint's 384: a card that
    allocates 384 experts a layer needs 136 GB for the planes alone, which is why a boot cannot start before this
    number exists.  The budget is a card-wide figure, so it is divided by the layers first - every layer needs *some*
    residency or its first step would page - and the result is clamped to the layer's own expert count, because a
    budget that buys more than a layer holds buys nothing more.
    """
    if layers <= 0 or page_bytes <= 0 or experts_per_layer <= 0:
        raise ValueError("the layout needs positive layers, page bytes and experts")
    if budget_gb <= 0:
        raise ValueError(f"the DP-X budget must be positive, got {budget_gb}")
    per_layer_bytes = int(float(budget_gb) * 1e9) / float(layers)
    return max(1, min(int(per_layer_bytes // int(page_bytes)), int(experts_per_layer)))


#: The per-layer expert count a DP-X card allocates, computed once per (directory, budget): ``create_weights`` runs
#: before the model exists, so the layer count has to come from the shards' headers rather than from the module tree.
_DPX_PLANE_EXPERTS: dict[tuple[str, float, int], int] = {}


def dpx_active(directory: str | None = None) -> bool:
    """Whether this process serves the DP-X layout with an artifact to page from.

    The loader asks this, not for a count: ``dpx_plane_experts`` answers a number for the allocation and would have to
    guess an expert count to be asked a yes/no question.
    """
    from sglang.srt.environ import envs

    # The cache is orthogonal to the replica count: a single replica needs it too, because one card cannot hold the
    # checkpoint's expert planes (SERVING_PERFORMANCE.md 522).  What turns it on is the budget, not the topology.
    if envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() <= 0:
        return False
    if directory:
        return any(pathlib.Path(directory).glob("pp*-tp*.safetensors"))
    return dpx_layout()


def dpx_layout() -> bool:
    """Whether the expert planes are allocated in the prepared operator's layout, whoever fills them.

    Two sources produce that layout: the prepared artifact (``SGLANG_HPU_DSV41_PREPARED_DIR``) and the raw checkpoint
    (``SGLANG_HPU_DSV41_RAW_DIR``, whose loader allocates the planes from the checkpoint's own geometry).  This is a
    *layout* question, and the quant method asks it to decide whether the padding repack is needed at all - which is why
    it must not be answered by the paging budget: a raw serve without a pool still has the layout and still must not
    repack (SERVING_PERFORMANCE.md 575).
    """
    prepared = os.environ.get("SGLANG_HPU_DSV41_PREPARED_DIR", "").strip()
    if prepared and any(pathlib.Path(prepared).glob("pp*-tp*.safetensors")):
        return True
    raw = os.environ.get("SGLANG_HPU_DSV41_RAW_DIR", "").strip()
    return bool(raw) and pathlib.Path(raw).is_dir()


#: The prefixes whose routed experts the DP-X pool pages: the target's transformer.  A draft (nextn/DSpark) model's experts are
#: its own and are loaded normally, so its layers must keep the checkpoint allocation (SERVING_PERFORMANCE.md 649).
_TARGET_LAYER_PREFIX = re.compile(r"^(model\.)?layers\.\d+\.")


def targets_pooled_layer(prefix: str | None) -> bool:
    """Whether ``prefix`` names a target transformer layer, i.e. one the pool's planes replace."""
    return prefix is None or bool(_TARGET_LAYER_PREFIX.match(prefix))


def dpx_plane_experts(
    num_experts: int,
    *,
    directory: str | None = None,
    budget_gb: float | None = None,
    prefix: str | None = None,
) -> int | None:
    """The expert count a layer's plane must be allocated with under DP-X, or None when the layout is not DP-X.

    This is the number ``create_weights`` needs and cannot get from the model, because it runs before the model is
    built: the layer count comes from the shards themselves (every ``pp*-tp*.safetensors`` under the prepared directory,
    a layer per distinct ``layers.N`` name), and a page's width from one header.  Cached, because the quant method asks
    once per layer and reading forty headers forty times is pointless.

    Returns None - never a guess - when the layout is not DP-X, no artifact is configured, or the artifact does not
    look like this model's expert planes; a single-replica serve must keep its checkpoint allocation.
    """
    from sglang.srt.environ import envs

    # Asked by a layer that is not the target's routed expert layer (a draft's stage, say): the pool does not page it, so the
    # checkpoint's own allocation stands.
    if not targets_pooled_layer(prefix):
        return None
    raw_dir = os.environ.get("SGLANG_HPU_DSV41_RAW_DIR", "").strip()
    if raw_dir:
        budget = envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() if budget_gb is None else float(budget_gb)
        if budget <= 0:
            raise ValueError(
                "the raw source needs SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB to size the routed-expert planes"
            )
        # The count comes from the checkpoint's own page geometry, computed the same way the source computes it - this
        # runs in create_weights, before any provider exists, which is why it cannot ask the pool (SERVING_PERFORMANCE.md
        # 520, 585).
        from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards, _raw_index
        from sglang.srt.hardware_backend.hpu.dsv4.raw_pages import RawExpertPages

        index = _raw_index(raw_dir)
        layer_ids = {
            int(name.split(".")[1])
            for name in index
            if name.startswith("layers.") and ".ffn.experts." in name and not name.startswith("mtp.")
        }
        experts = sum(
            1 for name in index if name.startswith("layers.0.ffn.experts.") and name.endswith(".w1.weight")
        )
        if not layer_ids or not experts:
            return None
        if int(num_experts) < experts:
            # Expert parallelism: every layer holds its whole share, so the budget sizes nothing.
            return _ep_plane_experts(int(num_experts), prefix)

        # One mapping per shard rather than an open/seek/read per page: the artifact *is* the host tier, and a mapping is the
        # only thing that can be locked (EXPERT_RESIDENCY_PLAN.md section 3).
        source = RawExpertPages(read=MappedShards(raw_dir, index), layers=len(layer_ids), experts=experts)
        key = ("raw", raw_dir, float(budget), int(num_experts))
        if key in _DPX_PLANE_EXPERTS:
            return _DPX_PLANE_EXPERTS[key]
        slots = dpx_slots_per_layer(
            budget, layers=len(layer_ids), page_bytes=sum(source.widths), experts_per_layer=int(num_experts)
        )
        _DPX_PLANE_EXPERTS[key] = slots
        logger.info(
            "DP-X expert planes (raw): %d layers, %d bytes a page, %.1f GB buys %d of %d experts a layer",
            len(layer_ids), sum(source.widths), budget, slots, int(num_experts),
        )
        return slots
    if envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() <= 0:
        return None
    directory = directory or os.environ.get("SGLANG_HPU_DSV41_PREPARED_DIR", "").strip()
    if not directory:
        return None
    budget = envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() if budget_gb is None else float(budget_gb)
    key = (directory, float(budget), int(num_experts))
    if key in _DPX_PLANE_EXPERTS:
        return _DPX_PLANE_EXPERTS[key]

    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import (
        _artifact_is_tp_split,
        expert_plane_geometry,
        read_header,
    )

    stages = sorted(pathlib.Path(directory).glob("pp*-tp0.safetensors")) or sorted(
        pathlib.Path(directory).glob("pp*-tp*.safetensors")
    )
    if not stages:
        return None
    # Every stage contributes its own layers; a page's width is the same in all of them and is read once.
    layers: set[int] = set()
    page_bytes = 0
    for index, stage in enumerate(stages):
        header = read_header(str(stage))
        stage_layers = [
            int(name.split(".")[1])
            for name in header
            if ".experts." in name and not name.startswith("mtp.")
        ]
        layers.update(stage_layers)
        if index or not stage_layers:
            continue
        for template in EXPERT_PLANE_NAMES:
            entry = header.get(template.format(layer=min(stage_layers)))
            if entry is not None:
                # The *joined* page: a TP-split artifact halves each expert per shard, and this number decides how many
                # slots the budget buys - so it has to be the same geometry `install_expert_pool` and the loader's plane
                # allocation use, or the three disagree by the factor of two (SERVING_PERFORMANCE.md 563-564).
                shape, _axis = expert_plane_geometry(
                    template, entry["shape"][1:], joined=_artifact_is_tp_split(str(stages[0]))
                )
                page_bytes += int(np.prod(shape)) * 2  # every plane is int16 payload
    if not layers or page_bytes == 0:
        return None
    slots = dpx_slots_per_layer(budget, layers=len(layers), page_bytes=page_bytes, experts_per_layer=int(num_experts))
    _DPX_PLANE_EXPERTS[key] = slots
    logger.info(
        "DP-X expert planes: %d layers, %d bytes a page, %.1f GB buys %d of %d experts a layer",
        len(layers), page_bytes, budget, slots, num_experts,
    )
    return slots


def install_expert_windows(model, layers: list, raw_dir: str, experts: int) -> None:
    """Expert parallelism: each card holds its share of every layer (``ep_window``), all resident, from the window caches
    ``expert_q2 --ep`` converts (two-bit except ``_FOUR_BIT_LAYERS``), and routes by placement table; nothing pages, so
    there is no store and no host lane."""
    from sglang.srt.hardware_backend.hpu.moe import bind_table_moe, install_n256_planes

    # Both install call sites (the loader, then the attention backend's preload) reach here; the second finds it done.
    if getattr(model, "_dsv41_expert_windows", False):
        return
    for module in layers:
        rank, size, layer = int(module.moe_ep_rank), int(module.moe_ep_size), int(module.layer_id)
        window = ep_window(rank, size, experts)
        path, key = _window_cache(raw_dir, layer, window, two_bit=layer not in _FOUR_BIT_LAYERS)
        cached = _read_window_cache(path, key)
        if cached is None:
            raise RuntimeError(
                f"expert parallelism: card {rank} has no layer {layer} window at {path}; "
                f"run `python -m sglang.srt.hardware_backend.hpu.dsv4.expert_q2 --raw {raw_dir} --ep {size}`"
            )
        planes, order = cached
        module._dsv41_normal_scales = True
        install_n256_planes(module, planes)
        module._dsv41_weights_prepared = True
        module._dsv41_expert_pool = None
        module._dsv41_pool_layer = None
        table = torch.full((experts,), -1, dtype=torch.int32)
        table[torch.tensor(order, dtype=torch.long)] = torch.arange(len(order), dtype=torch.int32)
        bind_table_moe(module, table.to(module.w13_weight.device))
    model._dsv41_expert_windows = True
    logger.info(
        "expert parallelism: %d layers hold their %d-expert share (%d at 4 bits, the rest two-bit), resident",
        len(layers), experts // int(layers[0].moe_ep_size), len(_FOUR_BIT_LAYERS & {int(m.layer_id) for m in layers}),
    )


def install_expert_pool(
    model,
    *,
    prepared_dir: str | None = None,
    dp_size: int | None = None,
    status_dir: str | None = None,
    card: int = 0,
    publishers: int | None = None,
):
    """Build the DP-X expert pool from the prepared shard and bind every MoE layer to it.

    Called from the DSV4.1 preload, after the weights are loaded and before ``preload_hpu_mxfp4_moe`` builds the
    operators - which is the only window in which binding means anything, because the operator reads the four planes
    off the layer and caches them (EXPERT_RESIDENCY_PLAN.md, "where the pool is installed").

    Returns the runtime, or None when the layout is not DP-X or nothing is configured: a single-replica serve must be
    untouched by this, so every guard returns rather than raising.  The shard is read on demand through
    ``PreparedExpertPlanes``, so this allocates the device slot pool and the residency tables and nothing on the host.
    """
    from sglang.srt.environ import envs

    # One pool per model.  There are two call sites - the loader's raw path binds before the model is handed over, and the
    # attention backend binds again in its preload window - and installing twice built a second store that the layers were
    # rebound to while `model._dsv41_expert_runtime` kept the first.  The tiles then filled store #2 (20 slots resident) and
    # the status publish read store #1 (resident 0), which is the contradiction that started the 590-597 investigation
    # (SERVING_PERFORMANCE.md 597).
    existing = getattr(model, "_dsv41_expert_runtime", None)
    if existing is not None:
        logger.info("DP-X expert cache: already installed for this model; keeping the bound pool")
        return existing

    dp_size = envs.SGLANG_HPU_DSV41_DP_SIZE.get() if dp_size is None else int(dp_size)
    # The install is gated on the cache, not the replica count: a single replica needs the pool as much as eight do.
    if envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() <= 0:
        return None
    # Read the same way the loader reads it (model_loader/loader.py), which is where the artifact is selected.
    directory = prepared_dir or (os.environ.get("SGLANG_HPU_DSV41_PREPARED_DIR", "").strip())
    if not directory and not os.environ.get("SGLANG_HPU_DSV41_RAW_DIR", "").strip():
        logger.info(
            "DP-X expert cache: neither SGLANG_HPU_DSV41_RAW_DIR nor SGLANG_HPU_DSV41_PREPARED_DIR, so there is no "
            "source to page from"
        )
        return None
    # Both sources page the same layers: the model's modules that hold expert planes.
    layers = [module for module in model.modules() if getattr(module, "w13_weight", None) is not None]
    if not layers:
        logger.info("DP-X expert cache: the model has no layer with expert planes")
        return None

    raw_dir = os.environ.get("SGLANG_HPU_DSV41_RAW_DIR", "").strip()
    host_stats: dict = {}
    # Expert parallelism: each card holds its own window of every layer's experts, all of it resident, so nothing pages.
    expert_parallel = int(getattr(layers[0], "moe_ep_size", 1) or 1) > 1
    if raw_dir:
        # The checkpoint is the source, not the artifact: the pool asks this source for one expert at a time and it reads
        # that expert's w1/w3/w2 (and their scales) from the 1017 shards, running the operator's own transforms so the
        # bytes and the geometry cannot drift (SERVING_PERFORMANCE.md 585-586).
        from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards, _raw_index
        from sglang.srt.hardware_backend.hpu.dsv4.raw_pages import RawExpertPages

        index = _raw_index(raw_dir)
        if not index:
            logger.info("DP-X expert cache: %s has no safetensors index", raw_dir)
            return None

        shards = MappedShards(raw_dir, index)
        experts = sum(1 for name in index if name.startswith("layers.0.ffn.experts.") and name.endswith(".w1.weight"))
        if not experts:
            logger.info("DP-X expert cache: %s holds no routed experts for layer 0", raw_dir)
            return None
        if expert_parallel:
            install_expert_windows(model, layers, raw_dir, experts)
            return None
        # The RAM tier as the page reports it: every expert the checkpoint holds is addressable there, and `pinned` says how
        # much of that set is locked rather than pageable (SERVING_PERFORMANCE.md 620, 625).
        host_stats = {
            "experts_per_layer": float(experts),
            "layers": float(len(layers)),
            "pinned_gb": 0.0,
            "mapped_gb": 0.0,
            "experts_pinned": 0.0,
        }
        host_stats["experts_total"] = host_stats["experts_per_layer"] * host_stats["layers"]
        if not expert_parallel:
            _pin_in_background(
                shards, [name for name in index if ".ffn.experts." in name and not name.startswith("mtp.")], host_stats
            )
        source = RawExpertPages(read=shards, layers=len(layers), experts=experts)
        planes = list(source.planes)
        shapes = list(source.geometry())
        widths = list(source.widths)
        # Two bytes a value for every plane, in the pool's order: the two quantised planes then the two scale planes.
        dtypes = [torch.int16, torch.int16, torch.bfloat16, torch.bfloat16]
        logger.info(
            "DP-X expert cache: paging %d experts a layer from the checkpoint itself (%s)", experts, raw_dir
        )
    else:
        shards = sorted(str(path) for path in pathlib.Path(directory).glob("pp*-tp*.safetensors"))
        if not shards:
            logger.info("DP-X expert cache: %s holds no pp*-tp*.safetensors shard", directory)
            return None

        from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import DTYPES, read_header
        header = read_header(shards[0])
        # A prepared artifact with pp*-tp0 and pp*-tp1 keeps half of each expert's intermediate width in every shard, so a
        # one-rank serve has to read both: the dense path already joins the halves (``dense_tensor``), and the expert planes
        # need the same rule - w13 stacks on its 128-row blocks, w2 appends within each row (SERVING_PERFORMANCE.md 561).
        tp_pairs = []
        for shard in shards:
            stem = str(shard)[: -len(".safetensors")]
            pair = (stem[:-1] + "0.safetensors", stem[:-1] + "1.safetensors")
            if all(os.path.exists(path) for path in pair) and pair[0] != pair[1]:
                tp_pairs.append(pair)
            else:
                tp_pairs.append(None)
        # A one-rank serve joins the halves.  The DSV4.1 argument hook already refuses tp > 1, so "the artifact is TP-split"
        # is the whole condition - there is no second rank here to own the other half.
        joined = len(tp_pairs) == len(shards) and all(pair is not None for pair in tp_pairs)
        planes, widths, dtypes, shapes, join_axes, join_rows = [], [], [], [], [], []
        for index, template in enumerate(EXPERT_PLANE_NAMES):
            name = template.format(layer=0)
            entry = header.get(name)
            if entry is None:
                logger.info("DP-X expert cache: %s has no %s, so the layout is not the prepared expert layout",
                            shards[0], name)
                return None
            dtype = DTYPES[entry["dtype"]]
            shape = tuple(int(value) for value in entry["shape"][1:])
            planes.append(template)
            dtypes.append(torch.int16)  # every plane is stored as int16 payload, scales included
            join_rows.append(shape[0])
            # The same geometry the loader allocates the device plane with, from one function (SERVING_PERFORMANCE.md 562).
            from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import expert_plane_geometry

            shape, axis = expert_plane_geometry(name, shape, joined=joined)
            join_axes.append(axis)
            shapes.append(shape)
            widths.append(int(np.prod(shape)) * 2)

        source = PreparedExpertPlanes(
            shards=shards, layers=len(layers), experts=int(header[EXPERT_PLANE_NAMES[0].format(layer=0)]["shape"][0]),
            planes=tuple(planes), widths=tuple(widths),
            tp_pairs=tp_pairs if joined else None,
            join_axes=tuple(join_axes) if joined else None,
            join_rows=tuple(join_rows) if joined else None,
        )

    # The pool's buffers are the layers' own planes: create_weights already allocated them at the pool's width, and a
    # second allocation of the same 64 GB is what failed the boot at 2160 MB (SERVING_PERFORMANCE.md 523).  The planes
    # are int16-typed tensors of [slots, *shape]; viewed as bytes they are the [slots, width] rows the store copies
    # into, so the pool is the plane and nothing is copied to bind it.
    # The width `create_weights` allocated is the only answer: one card's pool, or under expert parallelism the card's window
    # of experts, which a second computation from the checkpoint's 384 got wrong.
    slots = int(getattr(layers[0], _PLANE_ATTRIBUTES[0]).shape[0])
    # A budget that buys exactly `slots`: half a page over, so the store's floor division lands on it.
    budget_gb = (slots + 0.5) * sum(widths) * len(layers) / 1e9
    # One line, because the slot count is computed three times (create_weights, the loader's plane allocation, and here)
    # and a disagreement between them surfaces as a reshape error that names only the product (SERVING_PERFORMANCE.md 563).
    logger.info(
        "DP-X expert cache: %d slots a layer, page %d bytes, plane 0 is %s; first layer's w13 is %s",
        slots, sum(widths), widths[0],
        tuple(getattr(layers[0], _PLANE_ATTRIBUTES[0]).shape) if layers else None,
    )
    supplied = [[] for _ in widths]
    for plane_index, attribute in enumerate(_PLANE_ATTRIBUTES):
        for module in layers:
            plane = getattr(module, attribute, None)
            if plane is None:
                logger.warning("DP-X expert cache: a layer has no %s, so the pool cannot use its plane", attribute)
                return None
            supplied[plane_index].append(plane.view(torch.uint8).reshape(slots, widths[plane_index]))
    runtime = ExpertCacheRuntime(
        host_source=source,
        layers=len(layers),
        experts_per_layer=source.experts,
        budget_gb=budget_gb,
        expert_bytes=source.expert_bytes,
        policy=envs.SGLANG_HPU_DSV41_EXPERT_POLICY.get(),
        decay=envs.SGLANG_HPU_DSV41_EXPERT_DECAY.get(),
        card=card,
        dp_size=dp_size,
        status_dir=status_dir or envs.SGLANG_HPU_DSV41_STATUS_DIR.get(),
        publish_every=publishers if publishers is not None else envs.SGLANG_HPU_DSV41_STATUS_EVERY.get(),
        device_buffers=tuple(supplied),
    )
    runtime.host_stats = host_stats
    if raw_dir and not expert_parallel:
        # A decode step's missed experts are computed on the host from the checkpoint instead of paged in; the module is
        # required, not optional (devtools/hpu/build_native_moe.sh).
        from sglang.srt.hardware_backend.hpu._native_moe import ExpertLane

        runtime.store.lane = ExpertLane(raw_dir, _LANE_THREADS)
    from sglang.srt.hardware_backend.hpu.moe import bind_expert_pool

    for module in layers:
        layer_id = getattr(module, "layer_id", None)
        if layer_id is None or not (0 <= int(layer_id) < len(layers)):
            logger.warning("DP-X expert cache: a layer with planes has no usable layer_id, leaving it unbound")
            continue
        bind_expert_pool(
            module,
            runtime.store.plane_views(int(layer_id), dtypes=tuple(dtypes), shapes=tuple(shapes)),
            pool=runtime.store,
            pool_layer=int(layer_id),
        )
    # One card holds its window and the host serves the rest in-graph; the server lives as long as the runtime.
    runtime.host_server = _preload_expert_window(runtime.store, layers, None if expert_parallel else runtime.store.lane)
    if not expert_parallel:
        from sglang.srt.hardware_backend.hpu.dsv4 import capture

        # The prefill stays eager: its capture traces dynamic row counts, and the host-wait nodes are built on concrete
        # ones (a symbolic geometry fails the node with synStatus 26).
        capture.set_expert_pool_active(True)
    logger.info(
        "DP-X expert cache: %d layers, %d experts, %d slots, %.1f GB, paging from %s",
        len(layers), source.experts, runtime.store.slots,
        runtime.store.slots * sum(widths) / 1e9,
        raw_dir or f"{len(shards)} shard(s)",
    )
    # Recorded here, not only by the caller: the status publish reads it, and a second install (the attention backend's
    # preload runs one) must find it and keep the pool the layers are already bound to (SERVING_PERFORMANCE.md 597).
    model._dsv41_expert_runtime = runtime
    return runtime
