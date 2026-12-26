"""Host RAM and disk tiers of the hierarchical cache for a GDN hybrid (Qwen3.8) on Gaudi.

SGLang's HiCache keeps the radix tree's pages in a host pool after the device evicts them and loads them back on a
hit (``UnifiedRadixCache`` + ``HybridCacheController``); for a GDN hybrid a hit needs the full-attention KV of every
prefix token and the GDN state (conv window + recurrent state) where the prefix ends. The stock host pools move pages
with ``sgl_kernel`` transfer kernels and uint64 pointer tables on the device, neither of which exists on HPU. These
pools hold one host row per page and move rows with torch index ops; the controller, the tree and the GDN component
are the stock ones.

- KV: a row is one token's K and V of every full-attention layer (``[2 * layers, heads, head_dim]``), so a token is
  contiguous on the host and on disk.
- GDN: a row is one state slot of every GDN layer, as two planes (conv window, recurrent state).

Transfers are synchronous: the AOT forward (``aot_model.py``) launches its recipes on the compute stream without the
per-layer waits HiCache's layer-wise loading relies on, so a load finishes before the forward that reads it is issued.

The disk tier (``GaudiTierStorage``, a ``--hicache-storage-backend dynamic`` backend) is ``_kv_tier.KvTierStore``
(``rust/sglang-hpu-kv-tier``): one record file per stored node instead of one file per page key.
"""

from __future__ import annotations

import fcntl
import logging
import os
import threading
import time
from typing import List, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.pool_host.base import HostKVCache, host_memory_budget_bytes

logger = logging.getLogger(__name__)

# Rows a transfer moves at once: the pinned staging (and device temporaries) of a pool, 512 MiB of KV (64 KiB a
# token) or 314 MiB of GDN state (75 MiB a slot).
_KV_CHUNK_TOKENS = 8192
_STATE_CHUNK_SLOTS = 4


def _copy_rows(src: torch.Tensor, dst: torch.Tensor, *, count: int, src_rows: Optional[torch.Tensor] = None,
               dst_rows: Optional[torch.Tensor] = None) -> None:
    """``dst[dst_rows[i]] = src[src_rows[i]]`` for i < count (a missing index list means row i), host tensors.

    Measured on the Gaudi host (devtools/hpu/kv_tier_probe.py, 8192 rows of 64 KiB): torch's CPU ``index_select``
    gathers at 1.9-5.0 GB/s; the parallel copy (``_kv_tier.copy_rows``) runs at the DRAM rate.
    """
    from sglang.srt.hardware_backend.hpu._kv_tier import copy_rows

    row_bytes = src[0].numel() * src.element_size()
    if dst[0].numel() * dst.element_size() != row_bytes or not (src.is_contiguous() and dst.is_contiguous()):
        raise ValueError(f"row copy between {tuple(src.shape)} and {tuple(dst.shape)}")
    addresses = []
    for rows, buffer in ((src_rows, src), (dst_rows, dst)):
        if rows is None:
            if count > buffer.shape[0]:
                raise ValueError(f"{count} rows into a buffer of {buffer.shape[0]}")
            addresses.append(0)
            continue
        if rows.dtype != torch.int64 or rows.device.type != "cpu" or not rows.is_contiguous() or rows.numel() < count:
            raise ValueError(f"row indices must be {count}+ contiguous host int64, got {rows.dtype} {rows.device}")
        if count and (int(rows[:count].min()) < 0 or int(rows[:count].max()) >= buffer.shape[0]):
            raise ValueError(f"row index outside [0, {buffer.shape[0]})")
        addresses.append(rows.data_ptr())
    copy_rows(src.data_ptr(), addresses[0], dst.data_ptr(), addresses[1], count, row_bytes)


class _GaudiRowHostPool(HostKVCache):
    """A host pool of ``size`` rows, each the concatenation of one row of every plane (``[size, *row_shape]``)."""

    def __init__(self, *, device_pool, pool_label: str, row_shapes: list, dtype: torch.dtype, size: int,
                 layer_num: int, device_capacity: int, device: torch.device):
        # Not the base constructor: it sizes from token bytes and allocates a layout for the CUDA transfer kernels.
        self.device_pool = device_pool
        self.pool_label = pool_label
        self.page_size = 1
        # Rows are whole pages: "direct" IO keeps host indices on the host (cache_controller.move_indices).
        self.layout = "page_first_direct"
        self.pin_memory = False
        self.device = "cpu"
        self.allocator = None
        self.can_use_write_back_jit = False
        self.dtype = dtype
        self.row_shapes = row_shapes
        self.row_bytes = sum(int(torch.Size(s).numel()) for s in row_shapes) * dtype.itemsize
        self.size_per_token = self.row_bytes
        self.device_capacity_tokens = device_capacity
        self.size = size
        self.page_num = size
        self.layer_num = layer_num
        self.start_layer = 0
        self.end_layer = layer_num
        self.fd = None
        self.gpu_device = device
        requested = size * self.row_bytes
        available = host_memory_budget_bytes(requested)
        if requested > available:
            raise ValueError(
                f"HiCache {pool_label} host pool: {requested / 1e9:.1f} GB requested, {available / 1e9:.1f} GB "
                f"available; lower --hicache-size"
            )
        self.kv_buffer = self.init_kv_buffer()
        # Pinned: device copies to and from it run at ~25 GB/s, against ~9 from pageable memory (kv_tier_probe.py).
        self.staging = [
            torch.empty((self.chunk_rows, *shape), dtype=dtype, pin_memory=True) for shape in row_shapes
        ]
        self.lock = threading.RLock()
        self.clear()
        logger.info(
            "Gaudi host tier: %s pool of %d rows x %d bytes = %.1f GB (device holds %d)",
            pool_label, size, self.row_bytes, requested / 1e9, device_capacity,
        )

    def init_kv_buffer(self):
        # Zeroed, so the pages are faulted in at boot rather than inside a transfer.
        return [torch.zeros((self.size, *shape), dtype=self.dtype, device="cpu") for shape in self.row_shapes]

    def get_size_per_token(self):
        return self.row_bytes

    def tier_planes(self) -> list:
        """(address of row 0, bytes a row) of each plane, for ``KvTierStore.register_pool``."""
        return [(plane.data_ptr(), plane[0].numel() * plane.element_size()) for plane in self.kv_buffer]

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices.to("cpu", torch.int64), device_indices.to(self.gpu_device, torch.int64)

    def load_to_device_per_layer_physical(self, device_pool, host_indices, device_indices, layer_id, io_backend, *,
                                          is_draft: bool = False):
        self.load_to_device_per_layer(device_pool, host_indices, device_indices, layer_id, io_backend,
                                      is_draft=is_draft)

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend, *,
                                 is_draft: bool = False):
        # The whole row set moves with the pool's first layer; the forward reads none of it before the load returns.
        if layer_id != 0 or host_indices.numel() == 0:
            return
        start = time.perf_counter()
        self._load_rows(host_indices, device_indices)
        _drain()
        _log_transfer("load", self.pool_label, host_indices.numel(), self.row_bytes, start)

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        if host_indices.numel() == 0:
            return
        start = time.perf_counter()
        self._backup_rows(host_indices, device_indices)
        _log_transfer("backup", self.pool_label, host_indices.numel(), self.row_bytes, start)

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        return torch.cat([plane[index].flatten() for plane in self.kv_buffer])

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(self.row_bytes // self.dtype.itemsize, dtype=self.dtype)

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        at = 0
        for plane in self.kv_buffer:
            count = plane[index].numel()
            plane[index].copy_(data_page[at:at + count].view(plane[index].shape))
            at += count

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return all(bytes_ % page_size_bytes == 0 for _, bytes_ in self.tier_planes())


class GaudiKVHostPool(_GaudiRowHostPool):
    """Full-attention KV: host row ``t`` holds token ``t``'s K and V of every full-attention layer."""

    chunk_rows = _KV_CHUNK_TOKENS

    def __init__(self, *, kv_pool, size: int):
        self.k_buffers, self.v_buffers = list(kv_pool.k_buffer), list(kv_pool.v_buffer)
        token_shape = tuple(self.k_buffers[0].shape[1:])
        super().__init__(
            device_pool=kv_pool, pool_label="kv", row_shapes=[(2 * len(self.k_buffers), *token_shape)],
            dtype=self.k_buffers[0].dtype, size=size, layer_num=len(self.k_buffers), device_capacity=kv_pool.size,
            device=self.k_buffers[0].device,
        )

    def _backup_rows(self, host_indices, device_indices):
        plane, staging = self.kv_buffer[0], self.staging[0]
        for at in range(0, host_indices.numel(), self.chunk_rows):
            rows = device_indices[at:at + self.chunk_rows]
            parts = []
            for k, v in zip(self.k_buffers, self.v_buffers):
                parts += [k.index_select(0, rows), v.index_select(0, rows)]
            count = rows.numel()
            staging[:count].copy_(torch.stack(parts, dim=1))
            _drain()
            _copy_rows(staging, plane, count=count, dst_rows=host_indices[at:at + count])

    def _load_rows(self, host_indices, device_indices):
        plane, staging = self.kv_buffer[0], self.staging[0]
        for at in range(0, host_indices.numel(), self.chunk_rows):
            rows = device_indices[at:at + self.chunk_rows]
            count = rows.numel()
            _copy_rows(plane, staging, count=count, src_rows=host_indices[at:at + count])
            data = staging[:count].to(self.gpu_device)
            _drain()
            for layer, (k, v) in enumerate(zip(self.k_buffers, self.v_buffers)):
                k.index_copy_(0, rows, data[:, 2 * layer])
                v.index_copy_(0, rows, data[:, 2 * layer + 1])


class GaudiStateHostPool(_GaudiRowHostPool):
    """GDN state: host row ``r`` holds one slot's conv window and recurrent state of every GDN layer.

    The device pools are ``[layers, slots, ...]``; they are addressed as ``[layers * slots, ...]`` rows, since an indexed
    write over the slot axis materializes gigabytes of temporaries on HPU (``memory_pool._copy_slot_rows_hpu``).
    """

    chunk_rows = _STATE_CHUNK_SLOTS

    def __init__(self, *, mamba_pool, size: int):
        cache = mamba_pool.mamba_cache
        if len(cache.conv) != 1:
            raise ValueError(f"expected one conv state pool, got {len(cache.conv)}")
        self.device_pools = [cache.conv[0], cache.temporal]
        layers = cache.temporal.shape[0]
        if any(p.dtype != cache.temporal.dtype for p in self.device_pools):
            raise ValueError(f"conv {cache.conv[0].dtype} and recurrent {cache.temporal.dtype} state dtypes differ")
        super().__init__(
            device_pool=mamba_pool, pool_label="mamba", row_shapes=[(layers, *p.shape[2:]) for p in self.device_pools],
            dtype=cache.temporal.dtype, size=size, layer_num=layers, device_capacity=mamba_pool.size,
            device=cache.temporal.device,
        )
        self.num_mamba_layers = layers

    def _slot_rows(self, pool, slots):
        layers, count = pool.shape[:2]
        base = torch.arange(layers, dtype=torch.int64, device=pool.device)[None, :] * count
        return (base + slots.view(-1, 1)).flatten()  # slot-major: a slot's layers are adjacent, as on the host

    def _backup_rows(self, host_indices, device_indices):
        for at in range(0, host_indices.numel(), self.chunk_rows):
            slots = device_indices[at:at + self.chunk_rows]
            count = slots.numel()
            for pool, plane, staging in zip(self.device_pools, self.kv_buffer, self.staging):
                rows = pool.view(-1, *pool.shape[2:]).index_select(0, self._slot_rows(pool, slots))
                staging[:count].copy_(rows.view(count, *plane.shape[1:]))
                _drain()
                _copy_rows(staging, plane, count=count, dst_rows=host_indices[at:at + count])

    def _load_rows(self, host_indices, device_indices):
        for at in range(0, host_indices.numel(), self.chunk_rows):
            slots = device_indices[at:at + self.chunk_rows]
            count = slots.numel()
            for pool, plane, staging in zip(self.device_pools, self.kv_buffer, self.staging):
                _copy_rows(plane, staging, count=count, src_rows=host_indices[at:at + count])
                data = staging[:count].to(self.gpu_device)
                _drain()
                pool.view(-1, *pool.shape[2:]).index_copy_(
                    0, self._slot_rows(pool, slots), data.view(-1, *pool.shape[2:])
                )


def _drain() -> None:
    """The staging buffer is reused by the next chunk and read or written by host threads: its copy must have landed.
    The current stream only; a device-wide synchronize in a transfer path segfaulted the eager compiler (dsv4)."""
    torch.hpu.current_stream().synchronize()


def _log_transfer(kind: str, pool: str, rows: int, row_bytes: int, start: float) -> None:
    seconds = time.perf_counter() - start
    logger.info(
        "Gaudi host tier: %s %s %d rows (%.1f MB) in %.1f ms (%.1f GB/s)",
        kind, pool, rows, rows * row_bytes / 1e6, seconds * 1e3, rows * row_bytes / max(seconds, 1e-9) / 1e9,
    )


def build_gaudi_hybrid_host_pools(*, kv_pool, mamba_pool, budget_gb: float, tokens_per_state: int):
    """Host pools splitting ``budget_gb`` so the host keeps one GDN state per ``tokens_per_state`` cached tokens.

    With ``--mamba-radix-cache-strategy no_buffer`` the tree checkpoints a state at every prefill-chunk boundary and
    request end, so a cached prefix holds about one state a chunk.
    """
    if budget_gb <= 0:
        raise ValueError("the Gaudi HiCache tiers are sized by --hicache-size (GB of host memory a rank)")
    k = kv_pool.k_buffer[0]
    kv_row = 2 * len(kv_pool.k_buffer) * k[0].numel() * k.element_size()
    cache = mamba_pool.mamba_cache
    state_row = sum(p[:, 0].numel() * p.element_size() for p in (*cache.conv, cache.temporal))
    units = int(budget_gb * 1e9) // (tokens_per_state * kv_row + state_row)
    if units < 1:
        raise ValueError(f"--hicache-size {budget_gb} GB holds no {tokens_per_state}-token unit")
    return (
        GaudiKVHostPool(kv_pool=kv_pool, size=units * tokens_per_state),
        GaudiStateHostPool(mamba_pool=mamba_pool, size=units),
    )


def _store_call(op, pool: str, keys: List[str], host_indices: torch.Tensor) -> List[bool]:
    """A disk tier read or write. An IO error is reported as missing pages, not raised: raising would end the
    controller's storage thread. A missed read is recomputed by the request (the prefix it loads is shorter)."""
    try:
        return op(pool, keys, host_indices.to("cpu", torch.int64).tolist())
    except RuntimeError as error:
        logger.error("Gaudi disk tier: %s of %d %s pages failed (%s); they are recomputed / not stored",
                     op.__name__, len(keys), pool, error)
        return [False] * len(keys)


class GaudiTierStorage(HiCacheStorage):
    """The disk tier: ``--hicache-storage-backend dynamic`` with extra config
    ``{"backend_name": "gaudi_tier", "module_path": "sglang.srt.hardware_backend.hpu.kv_tier",
    "class_name": "GaudiTierStorage", "interface_v1": 1, "dir": ..., "max_gb": ..., "threads": ...}``.

    The KV anchor moves through the v1 zero-copy calls (host rows by index), the GDN states through the v2 pool calls.
    Records live in ``dir/<model>_cards<visible modules>_tp<rank>_dp<rank>``; a restart re-indexes them, so the tier
    outlives the server.
    """

    # A storage call is a few ms of fixed cost: 128 one-token pages (8 MiB) a call read 40K tokens at 3.3 GB/s.
    batch_pages = 8192

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        from sglang.srt.hardware_backend.hpu._kv_tier import KvTierStore

        extra = storage_config.extra_config or {}
        if not extra.get("interface_v1"):
            raise ValueError('the Gaudi disk tier needs "interface_v1": 1 (the KV pages move by host row, zero copy)')
        model = "-".join((storage_config.model_name or "model").split("/"))
        # One process a directory (the index lives in the process): one per card, held by a lock for the server's life.
        cards = os.environ.get("HABANA_VISIBLE_MODULES", "").replace(",", "-") or "all"
        directory = os.path.join(
            extra["dir"], f"{model}_cards{cards}_tp{storage_config.tp_rank}_dp{storage_config.dp_rank}"
        )
        os.makedirs(directory, exist_ok=True)
        self._lock = open(os.path.join(directory, "lock"), "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another server holds the disk tier in {directory}") from None
        self.store = KvTierStore(directory, int(float(extra["max_gb"]) * 1e9), int(extra.get("threads", 16)))
        self.registered_pools = {}
        records, keys, used, limit, _ = self.store.stats()
        logger.info("Gaudi disk tier %s: %d records, %d keys, %.1f of %.1f GB", directory, records, keys, used / 1e9,
                    limit / 1e9)

    def register_mem_pool_host(self, mem_pool_host):
        self.mem_pool_host = mem_pool_host
        self.store.register_pool(str(PoolName.KV), mem_pool_host.tier_planes(), mem_pool_host.size)

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        self.registered_pools[str(host_pool_name)] = host_pool
        self.store.register_pool(str(host_pool_name), host_pool.tier_planes(), host_pool.size)

    def batch_exists_v2(self, keys: List[str], pool_transfers: Optional[List[PoolTransfer]] = None,
                        extra_info: Optional[HiCacheStorageExtraInfo] = None) -> PoolTransferResult:
        present = self.store.contains(str(PoolName.KV), keys)
        kv_pages = present.index(False) if False in present else len(present)
        hits = {PoolName.KV: kv_pages} if kv_pages else {}
        final = kv_pages
        for transfer in pool_transfers or []:
            if final == 0 or transfer.name in (PoolName.KV, "__default__"):
                continue
            component = self.store.contains(str(transfer.name), keys[:final])
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = component.index(False) if False in component else final
            else:
                # The state of a prefix lives at its last page: the longest prefix ending on a stored state.
                trailing = max(1, len(transfer.keys or []))
                boundary = next(
                    (n for n in range(final, 0, -1) if all(component[max(0, n - trailing):n])), 0
                )
            if boundary:
                hits[transfer.name] = boundary
            final = min(final, boundary)
        return PoolTransferResult(final, hits)

    def _io(self, transfers: List[PoolTransfer], op) -> dict:
        results = {}
        for transfer in transfers:
            keys = transfer.keys or []
            rows = transfer.host_indices
            if rows is None or rows.numel() != len(keys):
                raise ValueError(
                    f"disk tier {op.__name__} {transfer.name}: {len(keys)} keys for "
                    f"{0 if rows is None else rows.numel()} host rows"
                )
            start = time.perf_counter()
            results[transfer.name] = _store_call(op, str(transfer.name), keys, rows)
            pool = self.registered_pools[str(transfer.name)]
            _log_transfer(f"disk {op.__name__}", str(transfer.name), len(keys), pool.row_bytes, start)
        return results

    def batch_get_v2(self, transfers: List[PoolTransfer],
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> dict:
        results = self._io(transfers, self.store.get)
        for name, found in results.items():
            if not all(found):
                logger.warning("Gaudi disk tier: %s read %d of %d pages", name, sum(found), len(found))
        return results

    def batch_set_v2(self, transfers: List[PoolTransfer],
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> dict:
        return self._io(transfers, self.store.put)

    def batch_exists(self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None) -> int:
        present = self.store.contains(str(PoolName.KV), keys)
        return present.index(False) if False in present else len(present)

    def _io_v1(self, op, keys: List[str], host_indices: torch.Tensor) -> List[bool]:
        start = time.perf_counter()
        result = _store_call(op, str(PoolName.KV), keys, host_indices)
        _log_transfer(f"disk {op.__name__}", str(PoolName.KV), len(keys), self.mem_pool_host.row_bytes, start)
        return result

    def batch_get_v1(self, keys: List[str], host_indices: torch.Tensor,
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> List[bool]:
        found = self._io_v1(self.store.get, keys, host_indices)
        if not all(found):
            logger.warning("Gaudi disk tier: kv read %d of %d pages", sum(found), len(found))
        return found

    def batch_set_v1(self, keys: List[str], host_indices: torch.Tensor,
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> List[bool]:
        return self._io_v1(self.store.put, keys, host_indices)

    def get(self, key, target_location=None, target_sizes=None):
        raise NotImplementedError("the Gaudi disk tier moves host rows (v1 zero copy, v2 pools)")

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        raise NotImplementedError("the Gaudi disk tier moves host rows (v1 zero copy, v2 pools)")

    def set(self, key, value=None, target_location=None, target_sizes=None):
        raise NotImplementedError("the Gaudi disk tier moves host rows (v1 zero copy, v2 pools)")

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        raise NotImplementedError("the Gaudi disk tier moves host rows (v1 zero copy, v2 pools)")

    def exists(self, key: str) -> bool:
        return self.store.contains(str(PoolName.KV), [key])[0]

    def clear(self) -> None:
        self.store.clear()

    def get_stats(self):
        records, keys, used, limit, evicted = self.store.stats()
        return {"records": records, "keys": keys, "used_bytes": used, "max_bytes": limit, "evicted_records": evicted}
