import time, torch
import habana_frameworks.torch as ht

def timeit(fn, it=20, warm=5):
    for _ in range(warm): fn()
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(it): fn()
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / it

def read_bw(mb):
    n = int(mb * 1e6) // 2
    t = torch.ones(n, dtype=torch.bfloat16, device="hpu")
    dt = timeit(lambda: t.sum(), it=50 if mb < 100 else 10)
    gb = n * 2 / 1e9
    print(f"read   {mb:7.1f} MB : {dt*1e6:9.1f} us   {gb/dt:8.0f} GB/s", flush=True)
    del t

def copy_bw(mb):
    n = int(mb * 1e6) // 2
    a = torch.ones(n, dtype=torch.bfloat16, device="hpu")
    b = torch.empty_like(a)
    dt = timeit(lambda: b.copy_(a), it=20)
    gb = n * 2 / 1e9
    print(f"copy   {mb:7.1f} MB : {dt*1e6:9.1f} us   {2*gb/dt:8.0f} GB/s (r+w)", flush=True)
    del a, b

def gemm_bw(rows, k, n, iters=50):
    w = torch.randn(n, k, dtype=torch.bfloat16, device="hpu")
    x = torch.randn(rows, k, dtype=torch.bfloat16, device="hpu")
    dt = timeit(lambda: torch.nn.functional.linear(x, w), it=iters)
    wbytes = n * k * 2
    print(f"gemm   M={rows:3d} K={k} N={n:5d} ({wbytes/1e6:6.1f} MB weights): {dt*1e6:8.1f} us   {wbytes/dt/1e9:6.0f} GB/s effective", flush=True)
    del w, x

for mb in (20, 200, 4000):
    read_bw(mb)
copy_bw(1000)
print("--- decode-shaped GEMMs (weights read once per call) ---")
for rows in (1, 4, 16):
    gemm_bw(rows, 5120, 4608)   # one expert w13, full width
    gemm_bw(rows, 2304, 5120)   # one expert w2, full width
    gemm_bw(rows, 5120, 32768)  # attention q_b_proj-ish
