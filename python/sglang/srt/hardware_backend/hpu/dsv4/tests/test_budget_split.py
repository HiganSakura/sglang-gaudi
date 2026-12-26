"""The DP-X budget split: the expert cache's reservation, and the store it buys.

Two numbers have to agree, and both are decided before a pool exists: how much HBM the expert cache claims out of the
device budget (``expert_resident_reservation_gb``), and how many pages that claim buys (``ExpertPageStore.from_budget``
- ``budget_bytes // expert_bytes``).  A disagreement between them is a cache that silently does not fit, so this test
pins both, and pins the two edges that matter: the single-replica layout reserves nothing, and a reservation larger
than the expert set clamps to the set instead of pretending the card could hold more.

No model and no pool: the store is built at a few bytes a page.
"""

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import ExpertPageStore
from sglang.srt.mem_cache.kv_cache_configurator import expert_resident_reservation_gb

EXPERT_BYTES, LAYERS, EXPERTS = 20_000_000, 40, 384
WHOLE_SET_GB = LAYERS * EXPERTS * EXPERT_BYTES / 1e9  # 307.2

# --- the reservation: nothing for the single-replica layout, the flag's value for DP-X ------------------
assert expert_resident_reservation_gb(dp_size=1, configured_gb=72.0) == 0.0, "the single-replica path must reserve nothing"
assert expert_resident_reservation_gb(dp_size=8, configured_gb=72.0) == 72.0
assert expert_resident_reservation_gb(dp_size=8, configured_gb=0.0) == 0.0
assert expert_resident_reservation_gb(dp_size=2, configured_gb=1.0) == 1.0
print("the expert reservation is 0 for one replica and the flag's value for DP-X")

# --- a claim beyond the expert set clamps to the set ---------------------------------------------------
assert expert_resident_reservation_gb(dp_size=8, configured_gb=10_000.0) == WHOLE_SET_GB
assert expert_resident_reservation_gb(dp_size=8, configured_gb=WHOLE_SET_GB) == WHOLE_SET_GB
print(f"a claim beyond the expert set clamps to it ({WHOLE_SET_GB:.1f} GB)")

# --- the flag is the default, so the solver and the launcher read the same number ----------------------
os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "64"
try:
    from sglang.srt.environ import envs

    assert envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() == 64.0
    assert expert_resident_reservation_gb(dp_size=8) == 64.0
finally:
    del os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"]
print("with no explicit value the reservation reads the flag the launcher validates")

# --- the store the budget buys: pages = budget / page size, clamped to the set --------------------------
tiny = dict(
    host_source=[torch.zeros((6, 8), dtype=torch.uint8) for _ in range(2)],
    layers=2,
    experts_per_layer=6,
    expert_bytes=8,
)
store = ExpertPageStore.from_budget(budget_bytes=24, **tiny)
assert store.slots == 1, store.slots  # 24 bytes / (8 a page x 2 layers) = 1 a layer, not 3
store = ExpertPageStore.from_budget(budget_bytes=240, **tiny)
assert store.slots == 6, store.slots  # 240 / (8 x 2) = 15, clamped to the layer's 6 experts
print("the budget buys budget/page pages, clamped to the expert set")

# --- a budget of zero is refused: that is the cache being off, not a zero-page cache -------------------
try:
    ExpertPageStore.from_budget(budget_bytes=7, **tiny)
except ValueError as exc:
    assert "page" in str(exc), exc
else:
    raise AssertionError("a budget smaller than one page built a store")
print("a budget that buys no page is refused rather than building an empty store")

# --- and the full-size arithmetic the plan quotes -------------------------------------------------------
store_slots = int(72e9) // EXPERT_BYTES // LAYERS  # a per-layer count: the store allocates layers x slots
assert store_slots == 90, store_slots
assert store_slots < EXPERTS, "90 of a layer's 384 experts, about a quarter of the set"
print(f"72 GB buys {store_slots} experts a layer out of {EXPERTS} - {store_slots / EXPERTS:.0%} of a layer's set")
