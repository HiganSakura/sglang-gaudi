"""host_tier.ExpertPageStore: the DP-X expert page store on device tensors.

The store is the ``experts_resident_gb`` budget made concrete: a device slot array whose pages are experts, backed by
the host artifact, with a device-side residency bitmap that the router consumes.  These checks are about the
contract the step relies on - a page that is fetched is the host's row, an eviction is the policy's choice and never
a pinned page, and the bitmap agrees with the slots.
"""

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import os
# sglang's HPU import installs a recipe-cache path containing "{rank}", which the Synapse runtime refuses as unsafe
# when no server has substituted it; a test pins a plain path instead.
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
# Eager mode, as the launcher boots (PT_HPU_LAZY_MODE=0 in tools/serve_dsv41_gaudi.sh): these tests create a handful of
# small ops, and lazy mode would try to compile a graph for each of them outside any server's environment.
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
    ExpertPageStore,
    PreparedExpertPlanes,
    dpx_slots_per_layer,
)

DEV = "hpu"
LAYERS, EXPERTS, SLOTS, BYTES = 2, 6, 3, 8


def host_source():
    """One row per expert, each filled with the expert's id so a fetched page can be identified by content."""
    return [
        torch.arange(EXPERTS, dtype=torch.uint8).unsqueeze(1).expand(EXPERTS, BYTES).contiguous()
        for _ in range(LAYERS)
    ]


def make(**kwargs):
    return ExpertPageStore(
        host_source=host_source(),
        layers=LAYERS,
        experts_per_layer=EXPERTS,
        slots=SLOTS,
        expert_bytes=BYTES,
        **kwargs,
    )


store = make()
assert store.size() == 0
assert not bool(store.mask(0).any())

# --- a fetch lands the host's row in a slot, and the bitmap says so ---------------------------------
fetched = store.fetch(0, [0, 1, 2])
assert fetched.tolist() == [True, True, True], fetched
assert store.size() == 3
assert store.mask(0).tolist() == [True, True, True, False, False, False]
for expert in (0, 1, 2):
    slot = int(store.slot_of[0, expert].item())
    assert slot >= 0, f"expert {expert} has no slot"
    row = store.device_buffer[0, slot].to("cpu")
    assert bool((row == expert).all()), f"slot {slot} holds {row.tolist()}, expected expert {expert}'s row"
print("a fetched page is the host row, and the residency bitmap and slot map agree with it")

# --- a second fetch of the same expert is a hit, not a page-in -------------------------------------
before = store.stats()["fetches"]
fetched = store.fetch(0, [1])
assert fetched.tolist() == [False] and store.stats()["fetches"] == before
print("fetching a resident expert is a hit and moves no page")

# --- capacity: the fourth page evicts the least recently used tenant -------------------------------
store.fetch(0, [3])
assert store.size() == SLOTS, store.size()
assert not bool(store.mask(0)[0]), "expert 0 was the least recently used and had to go"
assert bool(store.mask(0)[3]), "the newly fetched expert 3 must be resident"
slot3 = int(store.slot_of[0, 3].item())
assert bool((store.device_buffer[0, slot3].to("cpu") == 3).all()), "the evicted slot must hold expert 3's row"
print("a full store evicts the least recently used page and reuses its slot")

# --- a pinned page is never the victim -------------------------------------------------------------
store.pin(0, [1])
store.fetch(0, [4])
assert bool(store.mask(0)[1]), "the pinned expert was evicted"
assert bool(store.mask(0)[4])
print("a pinned page survives eviction")

# --- a store whose pages are all pinned refuses rather than dropping one ---------------------------
full = make()
full.fetch(0, [0, 1, 2])
full.pin(0, [0, 1, 2])
try:
    full.fetch(0, [3])
except RuntimeError as exc:
    assert "pinned" in str(exc), exc
else:
    raise AssertionError("a store of pinned pages admitted another page")
assert full.stats()["overflow"] == 1
print("a store whose every page is pinned raises instead of evicting")

# --- release empties the slot and clears the bit ---------------------------------------------------
store.release(0, [4])
assert not bool(store.mask(0)[4])
assert int(store.slot_of[0, 4].item()) == -1
print("release clears the slot map and the bitmap")

# --- the policy is the one asked for: an LFU store keeps the frequently used page -------------------
lfu = make(policy="lfu")
lfu.fetch(0, [0])
for _ in range(5):
    lfu.fetch(0, [0])
lfu.fetch(0, [1, 2])
lfu.fetch(0, [3])
assert bool(lfu.mask(0)[0]), "the frequently used expert was evicted under lfu"
print("an lfu store keeps the frequently used page where lru would drop it")

# --- the per-layer floor stops a layer from being stripped -----------------------------------------
floored = make(per_layer_floor=1)
floored.fetch(0, [0])
assert floored._victim(0) is None, "a layer at its floor offered a victim"
floored.fetch(0, [1])
assert floored._victim(0) is not None, "a layer above its floor must offer a victim"
print("a layer at its per-layer floor offers no victim")

# --- stats ------------------------------------------------------------------------------------------
stats = store.stats()
assert stats["resident"] == float(store.size())
assert 0.0 <= stats["true_rate"] <= 1.0
print("stats report the resident count and a rate in [0, 1]")

# --- one expert, several planes: w13 and w2 have different widths, and both must travel (520) ----------------
# A page is the expert's bytes as the GEMM reads them, not one flat row: the prepared shard holds w13 and w2 as
# separate planes, so the store pages a tuple and every plane lands in its own buffer.
W13, W2 = 6, 3  # bytes a plane, small enough to write distinct values into


def multi_host():
    return [
        (
            torch.arange(EXPERTS * W13, dtype=torch.uint8).reshape(EXPERTS, W13) + layer * 100,
            torch.arange(EXPERTS * W2, dtype=torch.uint8).reshape(EXPERTS, W2) + layer * 200,
        )
        for layer in range(LAYERS)
    ]


store = ExpertPageStore.from_budget(
    budget_bytes=EXPERTS * (W13 + W2) * LAYERS,   # room for every expert of every layer
    host_source=multi_host(),
    layers=LAYERS,
    experts_per_layer=EXPERTS,
    expert_bytes=(W13, W2),
)
assert store.item_bytes == (W13, W2) and store.page_bytes == W13 + W2
assert len(store.device_buffers) == 2
assert tuple(store.device_buffers[0].shape) == (LAYERS, store.slots, W13)
assert tuple(store.device_buffers[1].shape) == (LAYERS, store.slots, W2)
assert store.fetch(0, [2]).tolist() == [True]
slot = int(store.slot_of[0, 2].item())
host = multi_host()
assert torch.equal(store.device_buffers[0][0, slot].cpu(), host[0][0][2]), "the w13 plane must be the host's w13 row"
assert torch.equal(store.device_buffers[1][0, slot].cpu(), host[0][1][2]), "the w2 plane must be the host's w2 row"
print("a two-plane page admits both planes into their own buffers, byte for byte")

# release empties every plane of the slot, not only the first
store.release(0, [2])
assert not store.device_buffers[0][0, slot].any(), "w13 must be cleared"
assert not store.device_buffers[1][0, slot].any(), "w2 must be cleared too"
print("release clears every plane of the slot")

# a mismatched plane width is refused rather than silently half-copied
try:
    ExpertPageStore(host_source=[(torch.zeros((EXPERTS, W13), dtype=torch.uint8),) for _ in range(LAYERS)],
                    layers=LAYERS, experts_per_layer=EXPERTS, slots=4, expert_bytes=(W13, W2))
except ValueError as exc:
    assert "planes" in str(exc), exc
else:
    raise AssertionError("a page missing a plane was accepted")
print("a page that is missing a plane is refused")

# and the single-plane shape every other caller builds still works
single = ExpertPageStore(host_source=host_source(), layers=LAYERS, experts_per_layer=EXPERTS,
                         slots=4, expert_bytes=BYTES)
assert single.item_bytes == (BYTES,) and single.page_bytes == BYTES
assert single.device_buffer is single.device_buffers[0]
print("a single-plane store keeps its tensor shape")

# --- the pool as the operator reads it: typed views over the slot buffers (520) ------------------------------
# int16 planes of 2x3 elements a expert: 12 bytes, and a bf16 scale plane of 2 elements: 4 bytes.
W13_BYTES, S_BYTES = 12, 4
host = [
    (
        torch.zeros((EXPERTS, W13_BYTES), dtype=torch.uint8),
        torch.zeros((EXPERTS, S_BYTES), dtype=torch.uint8),
    )
    for _ in range(LAYERS)
]
pool = ExpertPageStore(host_source=host, layers=LAYERS, experts_per_layer=EXPERTS,
                       slots=4, expert_bytes=(W13_BYTES, S_BYTES))
q13, s13 = pool.plane_views(0, dtypes=(torch.int16, torch.bfloat16), shapes=((2, 3), (2,)))
assert tuple(q13.shape) == (4, 2, 3) and q13.dtype == torch.int16, (q13.shape, q13.dtype)
assert tuple(s13.shape) == (4, 2) and s13.dtype == torch.bfloat16, (s13.shape, s13.dtype)
assert q13.untyped_storage().data_ptr() == pool.device_buffers[0].untyped_storage().data_ptr(), (
    "the view must share storage with the pool, not copy it")
print("plane_views returns typed views over the pool's own storage")

# a view is how _admit is observed: writing the host row and admitting it changes what the view reads
host[0][0][1] = torch.arange(W13_BYTES, dtype=torch.uint8)
pool.fetch(0, [1])
slot = int(pool.slot_of[0, 1].item())
assert q13[slot].reshape(-1).view(torch.uint8).tolist() == list(range(W13_BYTES)), q13[slot]
print("a page admitted after binding is visible through the operator's view")

# a shape the plane cannot hold is refused, not silently reinterpreted
try:
    pool.plane_views(0, dtypes=(torch.int16,), shapes=((2, 3),))
except ValueError as exc:
    assert "planes" in str(exc), exc
else:
    raise AssertionError("a mismatched plane count was accepted")
try:
    pool.plane_views(0, dtypes=(torch.int16, torch.bfloat16), shapes=((4, 4), (2,)))
except ValueError as exc:
    assert "cannot hold" in str(exc), exc
else:
    raise AssertionError("a shape wider than the plane was accepted")
print("a shape the plane cannot hold is refused")

# --- the disk tier: the store can admit straight out of a prepared shard --------------------------------
# A synthetic shard in the format prepared_load reads: 8-byte little-endian header length, a JSON header of names with
# "dtype"/"shape"/"data_offsets", then the raw payload.
import json
import struct
import tempfile
from pathlib import Path as _Path

PLANES = 2
SHAPE = (2, 3)          # 2x3 int16 a plane a expert = 12 bytes
WIDTHS = tuple(2 * 3 * 2 for _ in range(PLANES))

def write_shard(path, *, layers, experts):
    header, payload = {}, b""
    for layer in range(layers):
        for plane in range(PLANES):
            name = f"layers.{layer}.ffn.experts.p{plane}_q16"
            raw = bytes((layer * 16 + plane * 8 + expert) % 256 for expert in range(experts) for _ in range(WIDTHS[plane]))
            begin = len(payload)
            payload += raw
            header[name] = {"dtype": "I16", "shape": [experts, *SHAPE],
                            "data_offsets": [begin, len(payload)]}
    blob = json.dumps(header).encode()
    _Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)

with tempfile.TemporaryDirectory() as directory:
    shard = f"{directory}/pp0-tp0.safetensors"
    write_shard(shard, layers=2, experts=EXPERTS)
    source = PreparedExpertPlanes(
        shards=[shard], layers=2, experts=EXPERTS,
        planes=("layers.{layer}.ffn.experts.p0_q16", "layers.{layer}.ffn.experts.p1_q16"),
        widths=WIDTHS,
    )
    assert source.expert_bytes == WIDTHS
    plane0, plane1 = source[1]
    row = plane0[3]
    assert tuple(row.shape) == (WIDTHS[0],), row.shape
    assert int(row[0]) == (1 * 16 + 0 * 8 + 3) % 256, "the reader must return that expert's own bytes"
    assert int(plane1[3][0]) == (1 * 16 + 1 * 8 + 3) % 256

    pool = ExpertPageStore.from_budget(
        budget_bytes=EXPERTS * sum(WIDTHS) * 2, host_source=source,
        layers=2, experts_per_layer=EXPERTS, expert_bytes=WIDTHS,
    )
    assert pool.fetch(1, [3]) .tolist() == [True]
    slot = int(pool.slot_of[1, 3].item())
    assert int(pool.device_buffers[0][1, slot][0]) == (1 * 16 + 0 * 8 + 3) % 256
    assert int(pool.device_buffers[1][1, slot][0]) == (1 * 16 + 1 * 8 + 3) % 256
    print("a page is admitted straight out of a prepared shard, one expert's bytes at a time")

    # a wrong width is refused rather than truncated
    bad = PreparedExpertPlanes(shards=[shard], layers=2, experts=EXPERTS,
                               planes=("layers.{layer}.ffn.experts.p0_q16",), widths=(WIDTHS[0] + 2,))
    try:
        bad[0][0][0]
    except ValueError as exc:
        assert "the page plane is" in str(exc), exc
    else:
        raise AssertionError("a page of the wrong width was accepted")
    print("a plane whose bytes do not fill the page is refused")

# --- the allocation number: how many experts a layer may hold, so the planes can be allocated at all --------------
# 64 GB over 40 layers with a 8.8 MB page a expert: 1.6 GB a layer, 181 experts.  Allocating 384 instead is the 136 GB
# that keeps a boot from starting (EXPERT_RESIDENCY_PLAN.md, "where the pool is installed").
assert dpx_slots_per_layer(64.0, layers=40, page_bytes=8_800_000, experts_per_layer=384) == 181
assert dpx_slots_per_layer(64.0, layers=1, page_bytes=8_800_000, experts_per_layer=384) == 384, "clamped to the layer"
assert dpx_slots_per_layer(0.001, layers=40, page_bytes=8_800_000, experts_per_layer=384) == 1, "never zero"
for bad in ({"budget_gb": 0.0, "layers": 40}, {"budget_gb": 64.0, "layers": 0},
            {"budget_gb": 64.0, "layers": 40, "page_bytes": 0}):
    args = {"layers": 40, "page_bytes": 8_800_000, "experts_per_layer": 384, **bad}
    try:
        dpx_slots_per_layer(args.pop("budget_gb"), **args)
    except ValueError:
        pass
    else:
        raise AssertionError(f"dpx_slots_per_layer accepted {bad}")
print(f"the budget buys 181 experts a layer, not 384 - the difference between 136 GB and 64 GB of planes")
