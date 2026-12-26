"""Bandwidth of the host-tier transfer stages on one Gaudi card (run alone on the card: it acquires it).

Stages of moving N KV rows (64 KiB a token, kv_tier.GaudiKVHostPool) between the card and the host rows:
device gather (index_select over 32 per-layer buffers + stack), device<->host copy from/to pageable or pinned memory,
and the host scatter/gather of 64 KiB rows (torch index ops, the Rust row copy, a contiguous copy).

Usage: HABANA_VISIBLE_MODULES=3 PT_HPU_LAZY_MODE=0 PYTHONPATH=python python kv_tier_probe.py [--tokens 8192]
"""

import argparse
import time

import torch

import habana_frameworks.torch  # noqa: F401  (registers the hpu device)

parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=int, default=8192)
parser.add_argument("--host-rows", type=int, default=65536)
args = parser.parse_args()
n, row = args.tokens, 32 * 4 * 256  # bf16 elements a token: 16 layers x K,V x 4 heads x 256
gb = n * row * 2 / 1e9


def timed(name, fn, repeat=3):
    fn()
    torch.hpu.synchronize()
    best = 1e9
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        torch.hpu.synchronize()
        best = min(best, time.perf_counter() - start)
    print(f"{name:48s} {best * 1e3:8.1f} ms  {gb / best:6.1f} GB/s", flush=True)


layers = [torch.randn(300000, 4, 256, dtype=torch.bfloat16, device="hpu") for _ in range(32)]
rows = torch.randperm(300000, device="hpu")[:n]
staged = torch.empty(n, 32, 4, 256, dtype=torch.bfloat16, device="hpu")
pageable = torch.empty(n, row, dtype=torch.bfloat16)
pinned = torch.empty(n, row, dtype=torch.bfloat16, pin_memory=True)
host = torch.zeros(args.host_rows, row, dtype=torch.bfloat16)
host_rows = torch.randperm(args.host_rows)[:n]
host_rows_sorted = torch.arange(n)

timed("device gather (32 index_select + stack)", lambda: torch.stack([b.index_select(0, rows) for b in layers], 1))
timed("D2H .to('cpu') (new pageable tensor)", lambda: staged.to("cpu"))
timed("D2H copy_ into pageable", lambda: pageable.copy_(staged.view(n, row)))
timed("D2H copy_ into pinned", lambda: pinned.copy_(staged.view(n, row)))
timed("H2D .to('hpu') from pageable", lambda: pageable.to("hpu"))
timed("H2D .to('hpu') from pinned", lambda: pinned.to("hpu"))
timed("H2D copy_ from pinned, non_blocking", lambda: staged.view(n, row).copy_(pinned, non_blocking=True))
timed("host scatter index_copy_ (random rows)", lambda: host.index_copy_(0, host_rows, pageable))
timed("host gather index_select (random rows)", lambda: host.index_select(0, host_rows))
timed("host gather index_select out=pinned", lambda: torch.index_select(host, 0, host_rows, out=pinned))
timed("host contiguous copy (memcpy bound)", lambda: host[:n].copy_(pageable))
from sglang.srt.hardware_backend.hpu.kv_tier import _copy_rows  # noqa: E402

timed("host gather _kv_tier.copy_rows into pinned", lambda: _copy_rows(host, pinned, count=n, src_rows=host_rows))
timed("host scatter _kv_tier.copy_rows from pinned", lambda: _copy_rows(pinned, host, count=n, dst_rows=host_rows))
timed("device scatter (32 index_copy_)", lambda: [b.index_copy_(0, rows, staged[:, i]) for i, b in enumerate(layers)])
print(f"torch threads {torch.get_num_threads()}")
