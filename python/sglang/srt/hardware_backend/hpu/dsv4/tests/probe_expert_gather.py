"""Can the MoE's expert weights be gathered per step instead of bound as parameters?

DP-X needs the GEMM to read expert i from a slot, not from the layer's parameter row.  The cheapest indirection is a
per-step gather of the selected experts out of the full plane, and this measures what that costs: the same shapes the
dshard holds, six experts of 384, on one card.  If the gather is small beside the step, DP-X can be built on it; if it
is not, the expert GEMM has to learn to address slots itself.
"""
import time, torch
import habana_frameworks.torch  # noqa: F401

dev = "hpu"
# the prepared shard's shapes (SERVING_PERFORMANCE.md 313): w13 [384, 18, 163840] int16, w2 [384, 40, 36864] int16
W13 = torch.empty((384, 18, 163840), dtype=torch.int16, device=dev)
W2 = torch.empty((384, 40, 36864), dtype=torch.int16, device=dev)
for t in (W13, W2):
    t.normal_(0, 1)
torch.hpu.synchronize()

idx = torch.tensor([7, 88, 129, 200, 301, 383], dtype=torch.long, device=dev)

def bench(fn, iters=50):
    for _ in range(5):
        fn()
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3

g13 = lambda: torch.index_select(W13, 0, idx)
g2 = lambda: torch.index_select(W2, 0, idx)
both = lambda: (g13(), g2())

m13 = bench(g13); m2 = bench(g2); mb = bench(both)
print(f"gather w13 (6 of 384, {6*18*163840*2/1e6:.1f} MB): {m13:.3f} ms")
print(f"gather w2  (6 of 384, {6*40*36864*2/1e6:.1f} MB): {m2:.3f} ms")
print(f"both, one layer: {mb:.3f} ms")
print(f"x40 layers, one step: {mb*40:.3f} ms")
print(f"x40 layers, four-row step: {mb*40*4:.3f} ms (no batching across rows)")

# and the alternative: a gather from a pre-allocated slot pool of the same width, to see the floor
SLOTS = 6
POOL13 = torch.empty((SLOTS, 18, 163840), dtype=torch.int16, device=dev)
POOL2 = torch.empty((SLOTS, 40, 36864), dtype=torch.int16, device=dev)
flat = torch.arange(6, dtype=torch.long, device=dev)
p13 = bench(lambda: torch.index_select(POOL13, 0, flat))
p2 = bench(lambda: torch.index_select(POOL2, 0, flat))
print(f"from a 6-slot pool instead: {p13 + p2:.3f} ms  (the pool is the indirection, the gather is the same call)")
