import time, torch
import habana_frameworks.torch as ht

def bench(nbytes, iters=20, pinned=True, warmup=5):
    h = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
    d = torch.empty(nbytes, dtype=torch.uint8, device="hpu")
    h.fill_(1); torch.hpu.synchronize()
    for _ in range(warmup):
        d.copy_(h); h.copy_(d)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        d.copy_(h)
    torch.hpu.synchronize()
    h2d = (time.perf_counter() - t0) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        h.copy_(d)
    torch.hpu.synchronize()
    d2h = (time.perf_counter() - t0) / iters
    gb = nbytes / 1e9
    print(f"{'pinned' if pinned else 'pageable'} {nbytes/1e6:8.1f} MB  H2D {h2d*1e3:7.3f} ms ({gb/h2d:6.2f} GB/s)   D2H {d2h*1e3:7.3f} ms ({gb/d2h:6.2f} GB/s)")

for nb in (20_000_000, 200_000_000, 1_000_000_000):
    bench(nb, iters=20 if nb < 1_000_000_000 else 8)
bench(20_000_000, iters=50, pinned=False)
