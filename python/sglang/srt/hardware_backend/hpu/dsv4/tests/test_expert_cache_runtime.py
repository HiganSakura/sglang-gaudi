"""ExpertCacheRuntime: the store plus the status it publishes on the cadence ``tick`` counts.

Small geometry (a few bytes a page): no model, no scheduler, no device beyond the tensors.
"""

import os
import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import ExpertCacheRuntime, read_status

LAYERS, EXPERTS, BYTES = 2, 6, 8


def make(**kwargs):
    # 48 bytes over 2 layers at 8 bytes a page = 3 slots a layer: enough to hold part of the set, so a fetch is
    # not a no-op, and small enough that a wider step evicts.
    return ExpertCacheRuntime(
        host_source=[torch.zeros((EXPERTS, BYTES), dtype=torch.uint8) for _ in range(LAYERS)],
        layers=LAYERS, experts_per_layer=EXPERTS, budget_gb=48 / 1e9, expert_bytes=BYTES, **kwargs,
    )


# --- tick: the status lands on the cadence it counts, with the store's own numbers ---------------------------
with tempfile.TemporaryDirectory() as directory:
    runtime = make(card=4, dp_size=8, status_dir=directory, publish_every=2)
    runtime.store.fetch(0, [0])
    assert runtime.tick() is False, "step 1 of 2 must not publish"
    assert runtime.tick() is True, "step 2 of 2 must publish"
    published = read_status(directory + "/card4.json")
    assert published is not None and published["card"] == 4 and published["dp_size"] == 8
    assert published["experts"]["resident"] == float(runtime.store.size())
    assert published["experts"]["per_layer"] == [float(value) for value in runtime.store.per_layer().tolist()]
    assert runtime.stats()["published"] == 1.0
    print("the status publishes on the cadence, carrying the store's own per-layer numbers")

# --- no directory, no publish -------------------------------------------------------------------------------
quiet = make(card=0, publish_every=1)
assert quiet.tick() is False and quiet.stats()["published"] == 0.0
print("without a status directory nothing is published and nothing fails")
