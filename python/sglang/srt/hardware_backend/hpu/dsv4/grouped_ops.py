"""Pure helpers recovered from 1Cat's coupled modules.

Ported from ``vllm_gaudi/ops/deepseek_v41_paged_attention.py`` (2 functions),
``deepseek_v41_grouped_prefill.py`` (4) and ``deepseek_v41_host.py`` (1).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

**Why these are separate from the modules they came from.** `paged_attention`,
`grouped_prefill` and `host` are each coupled as *modules* — to native ops, to
`torch.compile` bodies, or to the checkpoint format — which is why they are not ported.
But coupling is a property of the whole file, not of every function in it, and these seven
are marker-free and take only tensors, arrays and scalars.  A function-level sweep of the
six coupled modules found 29 such module-level functions (442 lines); these are the ones
with no coupled call at all.

**Two of them carry a caveat the original states and a port should not tidy away.**

`candidate_columns` bounds the source layer's non-padding candidate prefix.  It is
deliberately *not* `search_length // ratio // 8`: full selection emits at most
`ceil(source_rows/8)` blocks and then appends `-1` up to capacity, and **holes inside the
prefix are load-bearing** — only the provably appended padding may be omitted by Reindex.
Rounding this down would drop real candidates rather than padding.

`grouped_scatter_` exists specifically because **Habana eager lowers `index_copy_` through
a compiled graph**, so leaving it outside the finite prefill recipe bundle makes the first
real prompt compile beside the resident model.  Keeping the write as a bounded recipe is
what stops the large route buffer being cloned or retained by the expert MME graph.  It is
a one-line function whose whole content is *where it is called from*.
"""

from __future__ import annotations

import numpy as np
import torch

# The TP query partition is only used for graph shapes qualified on Gaudi2.
INDEX_QUERY_TP_MIN_TOKENS = 1024


def can_partition_prefill_index(tokens: int, source_rows: int) -> bool:
    """Use TP query partition only for graph shapes qualified on Gaudi2."""
    return tokens >= INDEX_QUERY_TP_MIN_TOKENS and 512 < source_rows <= 32768


def candidate_columns(search_length: int, ratio: int, capacity: int) -> int:
    """Bound the source layer's non-padding candidate prefix.

    Full selection emits at most ``ceil(source_rows/8)`` blocks, then appends -1 up to
    ``capacity``.  Keep its original ordering, including holes within this prefix; only
    the provably appended padding can be omitted by Reindex.
    """
    return min(capacity, (search_length // ratio + 7) // 8)


def signed_i32_bits(value) -> int:
    """Reinterpret an unsigned 32-bit value as signed, as the wire format requires."""
    value = int(value) & 0xFFFFFFFF
    return value if value < 0x80000000 else value - 0x100000000


def route_batches(
    ids: np.ndarray, experts: int, max_experts: int = 8, max_rows: int = 8192
):
    """Yield bounded expert IDs, padded route slots, and valid local slots.

    Repeated expert IDs are legal to this adapter; even that worst case is split
    without losing routes or allocating an oversized bucket.
    """
    if ids.ndim != 2 or ids.shape[1] != 6 or ids.size == 0:
        raise ValueError("V4.1 prefill routing must be nonempty [tokens,6]")
    flat = ids.reshape(-1).astype(np.int64, copy=False)
    if np.any(flat < 0) or np.any(flat >= experts):
        raise ValueError("V4.1 prefill contains an out-of-range expert ID")
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=experts)
    ends = np.cumsum(counts)
    buckets: dict[int, list] = {}
    for expert in np.flatnonzero(counts):
        slots = order[ends[expert] - counts[expert] : ends[expert]]
        for start in range(0, slots.size, max_rows):
            part = slots[start : start + max_rows]
            capacity = max(16, 1 << (part.size - 1).bit_length())
            buckets.setdefault(capacity, []).append((expert, part))
    for capacity, rows in sorted(buckets.items()):
        width = min(max_experts, max_rows // capacity)
        for start in range(0, len(rows), width):
            batch = rows[start : start + width]
            slots = np.full((len(batch), capacity), -1, dtype=np.int64)
            expert_ids = np.empty((1, len(batch)), dtype=np.int32)
            for index, (expert, part) in enumerate(batch):
                expert_ids[0, index] = expert
                slots[index, : part.size] = part
            valid = np.flatnonzero(slots.reshape(-1) >= 0).astype(np.int64)
            yield expert_ids, slots, valid


def grouped_gather(value: torch.Tensor, routing: torch.Tensor, slots: torch.Tensor):
    """Build one canonical activation/route block without decoding weights."""
    groups, rows = slots.shape
    safe_slots = slots.clamp(min=0)
    selected = value.index_select(
        0, (safe_slots // 6).reshape(-1)
    ).reshape(groups, rows, value.shape[-1])
    route = routing.reshape(-1).index_select(0, safe_slots.reshape(-1)).reshape(groups, rows)
    return selected, route.masked_fill(slots < 0, 0)


def ordered_reduce(value: torch.Tensor) -> torch.Tensor:
    """Sum six top-k contributions in a fixed order, then narrow to BF16.

    Fixed order rather than ``sum(-1)``: the accumulation sequence is part of the
    numerics, and a reduction that reorders it changes the last bits.
    """
    total = value[:, 0].float()
    for index in range(1, 6):
        total = total + value[:, index].float()
    return total.to(torch.bfloat16)


def grouped_scatter_(padded: torch.Tensor, destinations, output: torch.Tensor):
    """Write one expert group into the canonical route buffer in place.

    Habana eager lowers ``index_copy_`` through a compiled graph.  Leaving it outside
    the finite prefill recipe bundle makes the first real C2048 prompt compile beside
    the resident model.  Keep the write as a bounded recipe so the large route buffer is
    neither cloned nor retained by the expert MME graph.
    """
    padded.index_copy_(0, destinations, output)
    return padded


def expert_owners(ids: torch.Tensor):
    """Deduplicate expert routes, keeping repeated ids inside one token distinct.

    From ``deepseek_v41_shared_experts.py``.  An expert selected by several tokens owns
    one decoded matrix, so those routes share an owner — but **repeated ids within a
    single token keep separate occurrence numbers**, because their W2 inputs are rounded
    independently and must not collide.  Returns the active-batch mask and the source row
    for each route, both in fixed shapes.
    """
    tokens, experts = ids.shape
    flat = ids.reshape(-1)
    slots = torch.arange(flat.numel(), dtype=torch.int32, device=ids.device)
    equal = flat[:, None] == flat[None, :]
    earlier = slots[None, :] < slots[:, None]
    same_token = slots[:, None] // experts == slots[None, :] // experts
    occurrence = (equal & earlier & same_token).to(torch.int32).sum(
        -1, dtype=torch.int32
    )
    matches = equal & (occurrence[:, None] == occurrence[None, :])
    owner = torch.where(matches, slots[None, :], flat.numel()).amin(-1)
    active = (owner == slots).to(torch.int32).reshape(1, -1).contiguous()
    token = slots // experts
    rows = (owner * tokens + token).to(torch.int64)
    return active, rows


def ordered_route_rows(ids: torch.Tensor):
    """Stable device permutation with one row per real route, including duplicates.

    From ``deepseek_v41_grouped_decode.py``.  Unique low bits make ties deterministic
    **without depending on backend stable-sort support** — the same total-order trick the
    prefill route blocks use, applied to the decode-side top-6.
    """
    if ids.ndim != 2 or ids.shape[1] != 6 or not 1 <= ids.shape[0] <= 64:
        raise ValueError("Ordered routes require B1..64 top6")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Route IDs must be integers")
    size = ids.numel()
    # IDs come from the validated top6 producer.  Unique low bits make ties
    # deterministic without depending on backend stable-sort support.
    flat = ids.reshape(-1).int()
    original = torch.arange(size, device=ids.device, dtype=torch.int32)
    order = (flat * size + original).sort().values.remainder(size).long()
    inverse = torch.empty(size, dtype=torch.int64, device=ids.device)
    inverse.scatter_(0, order, original.long())
    return flat.index_select(0, order).reshape(1, -1), order[:, None], inverse


def assemble_kv_reuse(main, swa, indices, selected):
    """Join reused rows onto the SWA prefix, keeping ``-1`` selections invalid."""
    offset = swa.shape[0]
    return (
        torch.cat((swa, main), 0),
        torch.cat(
            (indices, torch.where(selected >= 0, selected + offset, -1)), -1
        ).int(),
    )


def tensor_signature(*values):
    """A hashable identity for tensors, used to key prepared state by layout."""
    return tuple(
        (tuple(v.shape), v.stride(), v.storage_offset(), v.dtype, v.device)
        if isinstance(v, torch.Tensor)
        else v
        for v in values
    )
