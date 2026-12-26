"""Where a DP-X page-in's time goes: one layer's missed experts, stage by stage, from the raw checkpoint.

usage: python devtools/hpu/page_in_probe.py RAW_DIR [EXPERTS_PER_CALL] [CALLS]

Stages, each timed with a device sync where the device is involved:
  read      the plane's rows for each expert out of the mapped shards (w1/w3 concatenated), host only
  stack     one contiguous host array for the call
  h2d       that array to the card from pageable memory
  pinned    the same bytes staged in pinned host memory first, then to the card
  transform the operator's layout transform on the card (the loader's chunked version)
  device_rows the page-in path end to end: threaded single copies, one transfer, one permutation
"""
import os
import sys
import time

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

import habana_frameworks.torch.core  # noqa: F401,E402  registers the hpu device
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards, _raw_index  # noqa: E402
from sglang.srt.hardware_backend.hpu.dsv4.raw_pages import RawExpertPages  # noqa: E402
from sglang.srt.hardware_backend.hpu.moe import _prepare_q16, _prepare_s16  # noqa: E402

raw_dir = sys.argv[1]
per_call = int(sys.argv[2]) if len(sys.argv) > 2 else 6
calls = int(sys.argv[3]) if len(sys.argv) > 3 else 8
warmup = 2  # uncounted: the first calls of a shape pay allocation and recipe compile

index = _raw_index(raw_dir)
experts = sum(1 for name in index if name.startswith("layers.0.ffn.experts.") and name.endswith(".w1.weight"))
pages = RawExpertPages(read=MappedShards(raw_dir, index), layers=40, experts=experts)
rng = np.random.default_rng(0)
totals = {key: 0.0 for key in ("read", "stack", "h2d", "pinned", "transform", "device_rows")}
moved = 0
for call in range(calls + warmup):
    if call == warmup:
        totals = dict.fromkeys(totals, 0.0)
        moved = 0
    layer = int(rng.integers(0, 40))
    chosen = [int(e) for e in rng.choice(experts, per_call, replace=False)]
    for page in pages[layer]:
        start = time.perf_counter()
        raws = [page._raw(expert) for expert in chosen]
        totals["read"] += time.perf_counter() - start
        start = time.perf_counter()
        raw = np.stack(raws)
        raw = raw.view(np.uint8) if raw.dtype == np.int8 else raw
        totals["stack"] += time.perf_counter() - start
        moved += raw.nbytes
        host = torch.from_numpy(raw)
        start = time.perf_counter()
        device = host.to("hpu")
        torch.hpu.synchronize()
        totals["h2d"] += time.perf_counter() - start
        staging = torch.empty(host.shape, dtype=host.dtype).pin_memory()
        staging.copy_(host)
        start = time.perf_counter()
        pinned = staging.to("hpu", non_blocking=True)
        torch.hpu.synchronize()
        totals["pinned"] += time.perf_counter() - start
        transform = _prepare_q16 if page.key.endswith("q16") else _prepare_s16
        start = time.perf_counter()
        transform(device)
        torch.hpu.synchronize()
        totals["transform"] += time.perf_counter() - start
        del pinned
        start = time.perf_counter()
        page.device_rows(chosen, "hpu")
        torch.hpu.synchronize()
        totals["device_rows"] += time.perf_counter() - start
pages_moved = calls * per_call
print(f"{pages_moved} expert pages, {moved / 1e9:.2f} GB raw")
for key, seconds in totals.items():
    print(f"  {key:9s} {seconds * 1e3 / pages_moved:7.2f} ms a page   {moved / seconds / 1e9 if seconds else 0:7.2f} GB/s")
