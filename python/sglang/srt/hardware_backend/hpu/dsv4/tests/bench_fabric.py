import os, time, torch
import torch.distributed as dist

dist.init_process_group("hccl")
rank = dist.get_rank()
local = int(os.environ.get("LOCAL_RANK", "0"))
torch.hpu.set_device(local)

def sync():
    torch.hpu.synchronize()

def agg(mb, dt):
    # aggregate bytes crossing the fabric (send + recv) per second
    return (2 * mb / 1000.0) / dt

# ---- collectives (all-reduce) at several payloads: aggregate fabric bandwidth ----
for mb in (20, 100, 400):
    n = mb * 1_000_000 // 2
    t = torch.randn(n, dtype=torch.bfloat16, device="hpu")
    for _ in range(3):
        dist.all_reduce(t); sync()
    it = 10 if mb <= 100 else 5
    sync(); t0 = time.perf_counter()
    for _ in range(it):
        dist.all_reduce(t)
    sync(); dt = (time.perf_counter() - t0) / it
    if rank == 0:
        print(f"all_reduce {mb:4d} MB  {dt*1e3:8.3f} ms   aggregate {agg(mb, dt):7.1f} GB/s   per-link {mb/1000.0/dt:6.1f} GB/s", flush=True)

# ---- point-to-point: one expert page (20 MB) ----
n = 20 * 1_000_000 // 2
s = torch.randn(n, dtype=torch.bfloat16, device="hpu")
for _ in range(5):
    if rank == 0: dist.send(s, 1)
    else: dist.recv(s, 0)
    sync()
it = 20
t0 = time.perf_counter()
for _ in range(it):
    if rank == 0: dist.send(s, 1)
    else: dist.recv(s, 0)
sync()
dt = (time.perf_counter() - t0) / it
if rank == 0:
    print(f"send 20 MB  {dt*1e3:8.3f} ms   one-way {0.02/dt:6.1f} GB/s", flush=True)

# ---- small message latency (activation dispatch size, 256 KB) ----
n2 = 256 * 1000 // 2
m = torch.randn(n2, dtype=torch.bfloat16, device="hpu")
for _ in range(10):
    if rank == 0: dist.send(m, 1)
    else: dist.recv(m, 0)
    sync()
it = 100
t0 = time.perf_counter()
for _ in range(it):
    if rank == 0: dist.send(m, 1)
    else: dist.recv(m, 0)
sync()
dt = (time.perf_counter() - t0) / it
if rank == 0:
    print(f"send 256 KB {dt*1e6:8.1f} us   latency floor", flush=True)

dist.destroy_process_group()
