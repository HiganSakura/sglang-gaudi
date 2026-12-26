"""Disk tier throughput without a card: write and read back ROWS 64 KiB rows through _kv_tier.KvTierStore (O_DIRECT)
for a few storage batch sizes and thread counts. Uses (and then deletes) DIR, which must be on the tier's file system.

Usage: python -I devtools/hpu/kv_tier_disk_probe.py [--dir /data/qwen38/scratch/diskprobe] [--rows 40960]
"""

import argparse
import pathlib
import shutil
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))
from sglang.srt.hardware_backend.hpu._kv_tier import KvTierStore  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="/data/qwen38/scratch/diskprobe")
parser.add_argument("--rows", type=int, default=40960)
args = parser.parse_args()
rows, row = args.rows, 65536
host = torch.zeros(rows, row // 2, dtype=torch.bfloat16).random_(0, 100)
keys = [f"k{i}" for i in range(rows)]


def store(threads: int) -> KvTierStore:
    s = KvTierStore(args.dir, 100 * 10**9, threads)
    s.register_pool("kv", [(host.data_ptr(), row)], rows)
    return s


for batch in (128, 8192):
    for threads in (16, 32, 64):
        shutil.rmtree(args.dir, ignore_errors=True)
        s = store(threads)
        start = time.perf_counter()
        for i in range(0, rows, batch):
            s.put("kv", keys[i:i + batch], list(range(i, min(rows, i + batch))))
        write = time.perf_counter() - start
        del s
        s = store(threads)  # re-indexed from disk; reads bypass the page cache (O_DIRECT)
        start = time.perf_counter()
        for i in range(0, rows, batch):
            if not all(s.get("kv", keys[i:i + batch], list(range(i, min(rows, i + batch))))):
                raise RuntimeError("a stored row was not found")
        read = time.perf_counter() - start
        gb = rows * row / 1e9
        print(f"batch {batch:5d} threads {threads:3d}: write {gb / write:5.2f} GB/s  read {gb / read:5.2f} GB/s")
        del s
shutil.rmtree(args.dir, ignore_errors=True)
