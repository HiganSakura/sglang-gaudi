"""Decode KV slots computed on the host (Gaudi).

``alloc_for_decode`` reads each request's last slot from the device page table, translates it to the SWA pool,
runs both allocators' page arithmetic on the device and writes the page table and the full-to-SWA mapping back:
~16 eager device ops a step, each ~75-130 us of eager-pipeline time on Gaudi, all of which the step's first
host-to-device copy waits out on the first PP stage's critical path (SERVING_PERFORMANCE.md 404, 407).

Every input of that arithmetic is host data once the previous step's slots are known: the lengths are on the
host, a new page comes from the allocator's host free list, and a slot inside a page is the previous one plus
one.  So the slots are mirrored per request-pool row, keyed by the row's generation and the token position, and
a step's allocation is one host-to-device copy of a packet plus two ``index_copy_`` writes.  A row without a
current mirror entry (a request's first decode, or anything that moved its last position) takes the device path,
whose result then seeds the mirror with one device read.
"""

from __future__ import annotations

from typing import Optional

import torch



def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_HOST_DECODE_SLOTS.get()


def _allocators(batch):
    """The SWA allocator and its two HPU page allocators, or None when this batch's pools do not have that shape."""
    from sglang.srt.hardware_backend.hpu.allocator_hpu import HPUPagedTokenToKVPoolAllocator

    allocator = batch.tree_cache.token_to_kv_pool_allocator
    full = getattr(allocator, "full_attn_allocator", None)
    swa = getattr(allocator, "swa_attn_allocator", None)
    if (
        not isinstance(full, HPUPagedTokenToKVPoolAllocator)
        or not isinstance(swa, HPUPagedTokenToKVPoolAllocator)
        or getattr(allocator, "_swa_req_ring", False)
        or hasattr(allocator, "c128_attn_allocator")
        or getattr(allocator, "full_to_swa_index_mapping", None) is None
    ):
        return None
    return allocator, full, swa


def _eligible(batch, token_per_req: int):
    if (
        not enabled()
        or token_per_req != 1
        or batch.model_config.is_encoder_decoder
        or batch.req_pool_indices_cpu is None
        or batch.seq_lens_cpu is None
        or not batch.req_to_token_pool.req_to_token.is_contiguous()
    ):
        return None
    return _allocators(batch)


def _mirror(pool) -> dict:
    mirror = pool.__dict__.get("_hpu_decode_slots")
    if mirror is None:
        mirror = pool.__dict__["_hpu_decode_slots"] = {}
    return mirror


def allocate(batch, token_per_req: int) -> Optional[torch.Tensor]:
    """``alloc_for_decode`` from the host mirror: the new full-pool slots (int32, device), or None to take the device path."""
    allocators = _eligible(batch, token_per_req)
    if allocators is None:
        return None
    allocator, full_alloc, swa_alloc = allocators
    pool = batch.req_to_token_pool
    mirror = _mirror(pool)
    rows = batch.req_pool_indices_cpu.tolist()
    lens = batch.seq_lens_cpu.tolist()
    generations = pool.req_generation[rows].tolist()
    last_full, last_swa = [], []
    for row, length, generation in zip(rows, lens, generations):
        entry = mirror.get(row)
        if entry is None or entry[0] != generation or entry[1] != length - 1:
            return None
        last_full.append(entry[2])
        last_swa.append(entry[3])

    # The same evictions ``alloc_for_decode`` runs before it allocates.
    from sglang.srt.mem_cache.common import evict_from_tree_cache

    batch.maybe_evict_swa()
    evict_from_tree_cache(batch.tree_cache, len(rows) * full_alloc.page_size)

    lengths_next = [length + 1 for length in lens]
    if not (full_alloc.can_alloc_decode_host(lengths_next) and swa_alloc.can_alloc_decode_host(lengths_next)):
        # Short of pages: the device path raises the out-of-memory error with its usual report.
        return None
    full = full_alloc.alloc_decode_host(lengths_next, last_full)
    swa = swa_alloc.alloc_decode_host(lengths_next, last_swa)

    width = pool.req_to_token.shape[1]
    count = len(rows)
    values = full + swa + [row * width + length for row, length in zip(rows, lens)]
    staging = pool.__dict__.get("_hpu_decode_slots_staging")
    if staging is None or staging[0].numel() < len(values):
        # Pageable on purpose: under the eager pipeline the bridge makes a copy from pinned memory blocking
        # (``Pipeline_Or_Direct_Copy``), and a blocking copy waits out the step in flight; from pageable memory it
        # snapshots the bytes and queues the copy.  Sized for the largest batch seen.
        staging = pool.__dict__["_hpu_decode_slots_staging"] = [
            torch.empty(max(len(values), 64), dtype=torch.int64) for _ in range(4)
        ]
    buffer = staging.pop(0)
    staging.append(buffer)
    buffer[: len(values)].copy_(torch.tensor(values, dtype=torch.int64))
    packet = buffer[: len(values)].to(pool.req_to_token.device, non_blocking=True)
    full_dev = packet[:count]
    swa_dev = packet[count : 2 * count]
    out_cache_loc = full_dev.to(torch.int32)
    pool.req_to_token.view(-1).index_copy_(0, packet[2 * count :], out_cache_loc)
    mapping = allocator.full_to_swa_index_mapping
    mapping.index_copy_(0, full_dev, swa_dev if mapping.dtype == torch.int64 else swa_dev.to(mapping.dtype))

    for row, length, generation, slot, swa_slot in zip(rows, lens, generations, full, swa):
        mirror[row] = (generation, length, slot, swa_slot)
    return out_cache_loc


def record(batch, token_per_req: int, out_cache_loc: torch.Tensor) -> None:
    """Seed the mirror from a device-path allocation (one device read)."""
    allocators = _eligible(batch, token_per_req)
    if allocators is None:
        return
    allocator = allocators[0]
    pool = batch.req_to_token_pool
    rows = batch.req_pool_indices_cpu.tolist()
    lens = batch.seq_lens_cpu.tolist()
    generations = pool.req_generation[rows].tolist()
    full = out_cache_loc.to(torch.int64)
    swa = allocator.full_to_swa_index_mapping[full]
    mirror = _mirror(pool)
    for row, length, generation, slot, swa_slot in zip(rows, lens, generations, full.tolist(), swa.tolist()):
        mirror[row] = (generation, length, slot, swa_slot)
