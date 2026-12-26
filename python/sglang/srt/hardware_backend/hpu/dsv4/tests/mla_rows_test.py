"""The row-batched decode MLA (custom_deepseek_v41_mla_mme_rows{N}_gaudi2) against the per-row op on the same rows:
bit-exact per row at 2, 4 and 6 rows with distinct per-row caches and selections; time of one call each."""
import time, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(3)
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
B, H, W, S, M, MAIN_ROWS, OFF, PREFIX = 6, 32, 576, 1024, 2560, 1024, 512, 256
q = bf(B, H, 512, scale=0.2)
swa = bf(B, S, 512); main = bf(B, M, 512)
g = torch.Generator().manual_seed(5)
ids = torch.stack([torch.randperm(PREFIX + MAIN_ROWS, generator=g)[:W].sort().values for _ in range(B)]).to(torch.int32).to(dev)
ids[1, 500:] = -1  # a row with invalid tail entries
sink = (torch.randn(H) * 0.1).to(dev); scale = torch.tensor([512 ** -0.5], device=dev)
lengths = torch.tensor([W, W, 300, W, W, 64], dtype=torch.int32, device=dev)
done = torch.zeros(B, dtype=torch.int32, device=dev)
def per_row(n):
    return torch.cat([O.custom_deepseek_v41_mla_mme_gaudi2(q[b:b+1], swa[b], main[b], ids[b:b+1], sink, scale, lengths[b:b+1],
                                                           done[b:b+1], done[b:b+1], OFF, MAIN_ROWS, PREFIX) for b in range(n)])
def rows(n):
    args = []
    for b in range(n):
        args += [q[b:b+1], swa[b], main[b], ids[b:b+1], lengths[b:b+1], done[b:b+1], done[b:b+1]]
    return getattr(O, f"custom_deepseek_v41_mla_mme_rows{n}_gaudi2")(*args, sink, scale, OFF, MAIN_ROWS, PREFIX)
for n in (2, 4, 6):
    with dynamo_tracing():
        pr = torch.compile(lambda: per_row(n), backend="hpu_backend", dynamic=False)
        rw = torch.compile(lambda: rows(n), backend="hpu_backend", dynamic=False)
        a, b = pr().cpu(), rw().cpu(); torch.hpu.synchronize()
        eq = [bool(torch.equal(a[i], b[i])) for i in range(n)]
        times = {}
        for name, f in (("per-row", pr), ("rows", rw)):
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(200): f()
                torch.hpu.synchronize(); best = min(best, (time.perf_counter() - t0) / 200 * 1e3)
            times[name] = best
    print(f"rows={n}: bit-exact per row {eq}; max diff {float((a.float()-b.float()).abs().max()):.3g}; "
          f"per-row op {times['per-row']:.4f} ms, rows op {times['rows']:.4f} ms", flush=True)
