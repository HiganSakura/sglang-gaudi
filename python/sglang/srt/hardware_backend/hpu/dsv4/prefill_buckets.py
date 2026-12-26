"""Bucketed expert routing: full 256-row slabs plus one rounded remainder per expert.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_prefill_buckets.py``:
``expert_bucket_width`` and ``device_bucketed_route_blocks``.  The executor class and its
three helpers (``run_bucketed_prefill``, ``invalidate_bucketed_prefill_plans``,
``bucketed_prefill_plan_stats``) are **not** ported — they manage compiled plans, which
this tree does not build.

**This is a refinement of `route_blocks.device_route_blocks`, not a duplicate.** That
function emits fixed ``rows``-sized blocks for every expert.  This one emits **full
256-row slabs plus a single remainder rounded up to the quantum**, which matters because
most experts in a real prompt hold far fewer than 256 routes: one block per expert wastes
most of the tile, and a rounded remainder is cheaper than a padded slab.

**The capacity bound is the subtle part and is exact rather than generous.** For a block
of ``rows`` with quantum ``q``, any *non-empty* group holds at least ``rows - q + 1``
routes — a remainder rounds up to ``rows`` from somewhere above ``rows - q``, and a full
slab holds at least ``rows``.  So at most ``routes // (rows - quantum + 1)`` blocks of that
size can be non-empty, which is the capacity used.  It depends only on the input shape, so
every descriptor has a fixed shape for a given tile — **the occupied prefixes depend on the
current route IDs, the buffers do not resize.**

Two details preserved: the block width is **24 for ``rows <= 128`` and 16 otherwise**,
because the route-write operator accepts at most 4096 rows and these widths also retain
the qualified compiler's W13 N256 and W2 batch-two tiles; and the same unique integer sort
key (``flat * routes + arange(routes)``) is used, so ordering is total without a stable sort
and **stable token/top-k positions are retained for the ordered route reduction**.
"""

from __future__ import annotations

import torch

_ROW_BUCKETS = (64, 128, 192, 256)
_FP8_ROW_BUCKETS = tuple(range(32, 257, 32))
_FULL_SLAB = 256


def expert_bucket_width(rows: int, quantum: int = 64) -> int:
    """Route-write batch width for a given bucket; bounded by the operator's 4096 rows."""
    buckets = _FP8_ROW_BUCKETS if quantum == 32 else _ROW_BUCKETS
    if rows not in buckets:
        raise ValueError("Unsupported expert row bucket")
    # The route-write operator accepts at most 4096 rows.  These batch widths also
    # retain the qualified compiler's W13 N256 and W2 batch-two tiles.
    return 24 if rows <= 128 else 16


def device_bucketed_route_blocks(ids, experts: int = 384, quantum: int = 64):
    """Describe full 256-row slabs and one rounded remainder per expert.

    Capacities depend on input shape; occupied prefixes depend on current IDs.  Stable
    token/top-k positions are retained for the ordered route reduction.
    """
    if ids.ndim != 2 or ids.shape[1] != 6 or ids.numel() == 0:
        raise ValueError("Prefill routes must be nonempty [tokens,6]")
    if ids.dtype not in (torch.int32, torch.int64) or experts <= 0 or quantum not in (32, 64):
        raise ValueError(
            "Prefill requires integer routes and positive expert count"
        )
    routes = ids.numel()
    if routes * experts >= 2**31:
        raise ValueError("Route sort key exceeds I32 capacity")
    flat = ids.reshape(-1).int()
    expert_range = torch.arange(experts, dtype=torch.int32, device=ids.device)
    counts = (flat[None] == expert_range[:, None]).sum(-1, dtype=torch.int32)
    route_ends = counts.cumsum(0, dtype=torch.int32)
    keys = flat * routes + torch.arange(routes, dtype=torch.int32, device=ids.device)
    order = keys.sort().values.remainder(routes).long()
    full = counts // _FULL_SLAB
    rounded = ((counts.remainder(_FULL_SLAB) + quantum - 1) // quantum) * quantum
    descriptors, occupied = [], []
    buckets = _FP8_ROW_BUCKETS if quantum == 32 else _ROW_BUCKETS
    for rows in buckets:
        width = expert_bucket_width(rows, quantum)
        block_counts = (rounded == rows).int()
        if rows == _FULL_SLAB:
            block_counts = block_counts + full
        # Every remainder has at least rows-quantum+1 routes; full slabs do as well.
        capacity = routes // (rows - quantum + 1)
        if rows < _FULL_SLAB:
            capacity = min(experts, capacity)
        capacity = max(width, ((capacity + width - 1) // width) * width)
        block_ends = block_counts.cumsum(0, dtype=torch.int32)
        block = torch.arange(capacity, dtype=torch.int32, device=ids.device)
        owners = (block[:, None] >= block_ends[None]).sum(-1, dtype=torch.int32)
        safe = owners.clamp(max=experts - 1).long()
        if rows == _FULL_SLAB:
            relative = block - (block_ends - block_counts)[safe]
            offset = relative * _FULL_SLAB
        else:
            offset = full[safe] * _FULL_SLAB
        local = offset[:, None] + torch.arange(
            rows, dtype=torch.int32, device=ids.device
        )[None]
        valid = (owners[:, None] < experts) & (local < counts[safe, None])
        positions = (route_ends - counts)[safe, None] + local
        slots = torch.where(valid, order[positions.clamp(0, routes - 1).long()], -1)
        expert_ids = torch.where(owners < experts, owners, -1).reshape(1, -1)
        descriptors.extend((expert_ids, slots))
        occupied.append(block_counts.sum())
    return (*descriptors, torch.stack(occupied))
