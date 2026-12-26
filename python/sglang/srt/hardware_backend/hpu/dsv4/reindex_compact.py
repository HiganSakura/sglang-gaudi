"""Bounded Reindex compaction: the CPU reference, its validator and its tile bound.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_reindex_compact.py``:
``bounded_reindex_bucket``, ``unique_pool_tile_bound``, ``validate_compact_inputs``,
``compact_reindex_reference``.  **`compact_reindex` is not ported** — it is a thin call to
the native ``custom_deepseek_v41_reindex_compact_gaudi2`` op.

**The reference exists so the native path has something to be checked against**, and its
docstring is unusually careful about what it does *not* claim:

* **counting is in blocks, not key rows.** The last retained block may contain invisible
  rows, so **the consumer must still apply its per-row length mask** — a count alone is
  not a length.
* **holes, duplicate ids and original tie order are all preserved.** `source_slots`
  carries the map needed for tie resolution, which a compaction that only returned
  compacted values would destroy.
* **it is CPU-only on purpose.** Requiring `candidates.device.type == "cpu"` means a
  caller cannot accidentally trigger an implicit device readback through the reference
  path.

`unique_pool_tile_bound` is also deliberately strict: **it rejects tensors outright**, not
just using them, because the bound must come from host metadata that the scheduler already
owns. It also only holds for pools produced by the unique Full emitter — the docstring
says it "does NOT apply to arbitrary externally supplied duplicate pools", because Full's
stable unique selection is what bounds the count by `ceil(visible/8)`; an arbitrary pool
with duplicates has no such bound.

`bounded_reindex_bucket` is a one-line predicate — only 8 rows are qualified for the
bounded-tile scorer and replay ABI.
"""

from __future__ import annotations

import torch

_TILE_ROWS = 2048
_CANDIDATE_COLUMNS = 2048
_DIRECT_PREFIX_LIMIT = 512
_MAX_REQUESTS = 64
_MAX_CONTEXT = 1048576


def bounded_reindex_bucket(rows: int) -> bool:
    """Buckets qualified for the optional bounded-tile scorer and replay ABI."""
    return rows == 8


def unique_pool_tile_bound(positions, ratio: int, tile_rows: int = _TILE_ROWS) -> int:
    """Scheduler-side bound for pools produced by the unique Full emitter.

    This contract does **not** apply to arbitrary externally supplied duplicate pools.
    Full's stable unique block selection and forward-only history bound the count by
    ``ceil(visible/8)``.  Positions must already be owned host metadata; this function
    deliberately rejects tensors to prohibit implicit D2H.
    """
    if isinstance(positions, torch.Tensor) or ratio not in (1, 2) or tile_rows != _TILE_ROWS:
        raise ValueError("Tile bound requires host positions and the fixed 2048-row tile")
    if not 1 <= len(positions) <= _MAX_REQUESTS or any(
        not isinstance(p, int) or p < -1 or p >= _MAX_CONTEXT for p in positions
    ):
        raise ValueError("Invalid scheduler position range")
    visible = max((p + 1) // ratio for p in positions)
    if visible <= _DIRECT_PREFIX_LIMIT:
        return 0
    return min(8, (visible + tile_rows - 1) // tile_rows)


def validate_compact_inputs(candidates, positions, ratio: int) -> None:
    if (
        candidates.ndim != 2
        or candidates.shape[1] != _CANDIDATE_COLUMNS
        or not 1 <= candidates.shape[0] <= _MAX_REQUESTS
        or positions.shape != (candidates.shape[0],)
        or candidates.dtype != torch.int32
        or positions.dtype != torch.int32
        or candidates.device != positions.device
        or not candidates.is_contiguous()
        or not positions.is_contiguous()
        or ratio not in (1, 2)
    ):
        raise ValueError(
            "Reindex compaction requires contiguous I32 [B,2048]/[B], B=1..64, ratio=1/2"
        )


def compact_reindex_reference(candidates, positions, ratio: int):
    """CPU oracle, preserving holes, duplicate IDs and original tie order.

    Counts are blocks, not key rows.  The last retained block may contain invisible rows,
    so **the consumer must still apply its per-row length mask**.  ``<= 512`` uses the
    existing direct-prefix emitter and needs no score tiles.
    """
    validate_compact_inputs(candidates, positions, ratio)
    if candidates.device.type != "cpu":
        raise ValueError(
            "The compaction reference is CPU-only; no implicit device readback"
        )
    compact = torch.full_like(candidates, -1)
    source_slots = torch.full_like(candidates, -1)
    counts = torch.zeros_like(positions)
    slots = torch.arange(_CANDIDATE_COLUMNS, dtype=torch.int32)
    for request in range(candidates.shape[0]):
        visible = max(0, (int(positions[request]) + 1) // ratio)
        if visible <= _DIRECT_PREFIX_LIMIT:
            continue
        pool = candidates[request]
        # Compare before multiplication: malformed I32 IDs must not wrap into valid key
        # rows.  Duplicates remain distinct route slots.
        valid = (pool >= 0) & (pool < (visible + 7) // 8)
        count = int(valid.sum())
        compact[request, :count] = pool[valid]
        source_slots[request, :count] = slots[valid]
        counts[request] = count
    return compact, source_slots, counts
