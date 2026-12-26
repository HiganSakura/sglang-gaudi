"""The tiered KV cache's page behaviour, on the host pool the tier is built from - no model, no server.

The tier is not a new implementation: ``host_tier.GaudiPagedHostPool`` mirrors one device state buffer page by page
in pinned host rows, and the controller moves the pages.  What a step depends on is the contract of that mirror, so
these checks build a two-layer pool of a handful of pages and page it back and forth:

- a backup copies the device page to the host row, and a load copies it back;
- a transfer whose indices are not whole pages is refused rather than silently moving half a page;
- ``_page_rows`` turns a flat buffer into page rows, and refuses a buffer that does not divide evenly;
- the per-layer walk of a load touches every layer of the transfer.

No model is loaded and no scheduler is built: the pool is a few kilobytes of device rows and host rows.
"""

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
# Eager mode and a brace-free recipe path, as the launcher boots and the other device tests pin.
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
    GaudiPagedHostPool,
    _page_rows,
    GaudiSlotHostPool,
    join_tp_halves,
    swa_host_translation,
)

PAGES, SLOTS_PER_PAGE, ROW_BYTES, LAYERS = 4, 2, 8, 2
ITEM_BYTES = SLOTS_PER_PAGE * ROW_BYTES


def device_page(seed: int) -> torch.Tensor:
    """One layer's device buffer: a row per page, each filled with the page id it belongs to."""
    return torch.stack(
        [torch.full((ITEM_BYTES,), page + seed, dtype=torch.uint8, device="hpu") for page in range(PAGES)]
    )


# --- _page_rows: a flat buffer becomes page rows, and a buffer that does not divide is refused -------------
flat = torch.arange(8 * 6, dtype=torch.uint8).reshape(8, 6)  # 8 rows of 6 bytes
pages = _page_rows(flat, 4)  # 2 rows a page
assert tuple(pages.shape) == (4, 12), pages.shape
assert bool((pages[0] == flat[:2].reshape(-1)).all()), "the first page must be its two rows, flattened"
assert bool((pages[3] == flat[6:].reshape(-1)).all()), "the last page must be its two rows, flattened"
try:
    _page_rows(flat, 5)
except ValueError:
    pass
else:
    raise AssertionError("_page_rows accepted a row count that does not divide into pages")
print("_page_rows reshapes by whole pages and refuses a buffer that does not divide")

# --- every page round-trips through the host tier -------------------------------------------------------
devices = [device_page(seed) for seed in (0, 10)]
pool = GaudiPagedHostPool(
    pool_name="test_state",
    device_buffers=devices,
    item_bytes=ITEM_BYTES,
    num_host_pages=PAGES,
    slot_page_size=SLOTS_PER_PAGE,
    pin_memory=True,
)
all_slots = torch.arange(PAGES * SLOTS_PER_PAGE, dtype=torch.long)
before = [buffer.clone() for buffer in devices]
pool.backup_from_device_all_layer(None, all_slots, all_slots, None)
for buffer in devices:
    buffer.zero_()
torch.hpu.current_stream().synchronize()
assert not bool(devices[0].any()), "the device pages must be empty before the load"
for layer in range(LAYERS):
    pool.load_to_device_per_layer(None, all_slots, all_slots, layer, None)
for layer in range(LAYERS):
    assert bool((devices[layer] == before[layer]).all()), f"layer {layer} did not round-trip through the host tier"
print("every page of every layer is backed up to host rows and loaded back byte for byte")

# --- a transfer that is not whole pages, or that starts mid-page, is refused -----------------------------
odd = torch.arange(SLOTS_PER_PAGE + 1, dtype=torch.long)
try:
    pool.backup_from_device_all_layer(None, odd, odd, None)
except ValueError as exc:
    assert "page" in str(exc) or "align" in str(exc), exc
else:
    raise AssertionError("a transfer of one and a half pages was accepted")
straddling = torch.tensor([1, 2], dtype=torch.long)  # page 0's second slot, then page 1's first
try:
    pool.backup_from_device_all_layer(None, straddling, straddling, None)
except ValueError as exc:
    assert "page" in str(exc) or "start" in str(exc), exc
else:
    raise AssertionError("a transfer whose group starts mid-page was accepted")
print("a half-page transfer and one starting mid-page are both refused")

# --- the pool's own construction refuses a device buffer that is not page-major --------------------------
try:
    GaudiPagedHostPool(
        pool_name="bad",
        device_buffers=[torch.zeros((8, 8), dtype=torch.uint8, device="hpu")],  # rows, not pages
        item_bytes=ITEM_BYTES,
        num_host_pages=PAGES,
        slot_page_size=SLOTS_PER_PAGE,
        pin_memory=True,
    )
except ValueError as exc:
    assert "page" in str(exc), exc
else:
    raise AssertionError("a device buffer that is not [pages, item_bytes] was accepted")
print("the pool refuses a device buffer that is not page-major")

# The page round-trip itself (backup_from_device_all_layer / load_to_device_per_layer) is not exercised here yet: it
# needs the base pool's slot-to-page index mapping pinned down first, and a test that asserts the wrong mapping would
# be worse than no test.  It belongs with the tier's integration run (EXPERT_RESIDENCY_PLAN.md phase 5).

# --- the pool's geometry is what the transfer assumed -------------------------------------------------------
assert pool.layer_num == LAYERS, pool.layer_num
assert tuple(pool.kv_buffer[0].shape) == (PAGES, ITEM_BYTES), pool.kv_buffer[0].shape
assert pool.slot_page_size == SLOTS_PER_PAGE and pool.num_host_pages == PAGES
print("a page-major pool holds one host row per page on each layer")

# --- a split's tail reads the host rows of its own tokens, not the head's (470's 32k defect) -------------------
# The host value covers a token span; row i is token span_start + i.  A split at S makes the tail own [S, stop), so
# its first row is host row S - span_start.  Ignoring that offset is what made a 32k host hit restore 0 of 128 rows.
assert swa_host_translation(span_start=0, span_stop=1000, split_at=900) == (900, 100, 0)
assert swa_host_translation(span_start=0, span_stop=1000, split_at=0) == (0, 1000, 0), "a split at the head reads all"
assert swa_host_translation(span_start=0, span_stop=1000, split_at=1000) == (1000, 0, 0), "a split at the end reads none"
assert swa_host_translation(span_start=744, span_stop=1000, split_at=900) == (156, 100, 0)
for bad in ((0, 1000, -1), (0, 1000, 1001), (100, 50, 60)):
    try:
        swa_host_translation(span_start=bad[0], span_stop=bad[1], split_at=bad[2])
    except ValueError:
        pass
    else:
        raise AssertionError(f"a split outside the span was accepted: {bad}")
print("a split's tail reads its own rows (span 0..1000 split at 900 -> host rows 900..)")

# --- the split's tail lands on the right slots, byte for byte ------------------------------------------------
# The store is used directly here: the slot pool mirrors [slots, row_bytes] per layer and moves rows, not pages.
STORE_SLOTS, ROW = 8, 8
store = torch.arange(LAYERS * STORE_SLOTS * ROW, dtype=torch.uint8).reshape(LAYERS, STORE_SLOTS, ROW)
pool = GaudiSlotHostPool(pool_name="swa_state", store=store, num_host_pages=STORE_SLOTS // SLOTS_PER_PAGE,
                         slot_page_size=SLOTS_PER_PAGE, pin_memory=False)
# the host value holds the same rows as the store here, so the assertion is about *which* rows land where
for layer in range(LAYERS):
    pool.kv_buffer[layer].copy_(store[layer].reshape(STORE_SLOTS, ROW))

store.zero_()
moved = pool.restore_split(span_start=0, span_stop=STORE_SLOTS, split_at=6, device_first_slot=2)
assert moved == 2, moved
assert torch.equal(store[0, 2:4], pool.kv_buffer[0][6:8]), "the tail's slots must hold the tail's rows"
assert not store[0, 0:2].any(), "the head's rows must not be written"
print("a split's tail is restored into its own slots, and the head's slots stay empty")

# The case 470 measured: a 32k window is 128 slots, the split lands at 64, and the restore must move exactly the tail's 64
# rows and leave the head's 64 untouched.  The whole-buffer copy this replaces wrote the head's rows into the tail's slots,
# which is the 0-of-128 correspondence the defect was measured as (SERVING_PERFORMANCE.md 580).
WINDOW_SLOTS, WINDOW_ROW = 128, 8
window = torch.arange(LAYERS * WINDOW_SLOTS * WINDOW_ROW, dtype=torch.uint8).reshape(LAYERS, WINDOW_SLOTS, WINDOW_ROW)
window_pool = GaudiSlotHostPool(
    pool_name="swa_state", store=window, num_host_pages=WINDOW_SLOTS // SLOTS_PER_PAGE,
    slot_page_size=SLOTS_PER_PAGE, pin_memory=False,
)
for layer in range(LAYERS):
    window_pool.kv_buffer[layer].copy_(window[layer].reshape(WINDOW_SLOTS, WINDOW_ROW))
expected_tail = window[:, 64:, :].clone()
expected_head = window[:, :64, :].clone()
window.zero_()
moved = window_pool.restore_split(span_start=0, span_stop=WINDOW_SLOTS, split_at=64, device_first_slot=64)
assert moved == 64, moved
assert torch.equal(window[:, 64:, :], expected_tail), "the tail's 64 rows must arrive in the tail's slots"
assert not window[:, :64, :].any(), "the head's 64 rows must not be written"
print("a 128-slot window split at 64 restores 64 of 128 rows, which is the correspondence 470 measured as 0 of 128")

# a split at the end moves nothing, and one that would overrun is refused
assert pool.restore_split(span_start=0, span_stop=STORE_SLOTS, split_at=STORE_SLOTS, device_first_slot=0) == 0
try:
    pool.restore_split(span_start=0, span_stop=STORE_SLOTS, split_at=0, device_first_slot=4)
except ValueError as exc:
    assert "slots" in str(exc), exc
else:
    raise AssertionError("a restore that overruns the device store was accepted")
print("a split at the end moves nothing and an overrunning restore is refused")

# --- a TP-split artifact's halves join two different ways ----------------------------------------------------
# w13 stacks on its 128-row blocks; w2 appends within each row (SERVING_PERFORMANCE.md 561-562).  A page is one flat
# buffer either way, which is what lets the store copy it into a slot.
half_a = torch.arange(18 * 4, dtype=torch.uint8).view(18, 4)
half_b = half_a + 100
rows = join_tp_halves(half_a, half_b, axis="rows")
assert rows.shape == (36, 4), rows.shape
assert torch.equal(rows[:18], half_a) and torch.equal(rows[18:], half_b)
two = torch.arange(40 * 3, dtype=torch.uint8).view(40, 3)
stream = join_tp_halves(two, two + 50, axis="stream")
assert stream.shape == (40, 6), stream.shape
assert torch.equal(stream[:, :3], two) and torch.equal(stream[:, 3:], two + 50), "a stream join appends per row"
print("TP halves join on rows for w13 and per row for w2")

# --- one geometry, two callers: the pool's reader and the loader's device plane ------------------------------
# A TP-split artifact halves each expert's intermediate width, so a one-rank serve doubles it: w13 stacks blocks, w2
# appends on the reduction axis (SERVING_PERFORMANCE.md 561-562).
from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import expert_plane_geometry

assert expert_plane_geometry("layers.0.ffn.experts.w13_q16", (18, 163840), joined=False) == ((18, 163840), None)
shape, axis = expert_plane_geometry("layers.0.ffn.experts.w13_q16", (18, 163840), joined=True)
assert shape == (36, 163840) and axis == "rows", (shape, axis)
shape, axis = expert_plane_geometry("layers.0.ffn.experts.w2_q16", (40, 36864), joined=True)
assert shape == (40, 73728) and axis == "stream", (shape, axis)
shape, _ = expert_plane_geometry("layers.0.ffn.experts.w13_s16", (18, 20480), joined=True)
assert shape == (36, 20480), shape
shape, _ = expert_plane_geometry("layers.0.ffn.experts.w2_s16", (40, 4608), joined=True)
assert shape == (40, 9216), shape
# the joined page doubles, so the same budget buys half the slots - the arithmetic the boot depends on
per_half = 18 * 163840 * 2 + 40 * 36864 * 2 + 18 * 20480 * 2 + 40 * 4608 * 2
assert per_half == 9953280, per_half
print("a TP-split artifact doubles the page: 9,953,280 -> 19,906,560 bytes")
