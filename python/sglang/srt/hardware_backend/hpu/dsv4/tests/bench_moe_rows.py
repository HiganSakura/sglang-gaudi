"""Decode expert operators by row count on one card: time per call and whether each row equals its one-row result."""
import time
import numpy as np, torch
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.moe import _mxfp4_lookup, _ordered_routing
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
O = torch.ops.custom_op
dev = torch.device("hpu"); E, H, I = 384, 5120, 1152
rng = np.random.default_rng(0)
def plane(b, n): return torch.from_numpy(rng.integers(-2000, 2000, (E, b, n), dtype=np.int16)).to(dev)
def codes(b, n):
    v = rng.integers(122, 127, (E, b, n, 2), dtype=np.uint8)
    return torch.from_numpy(v.view(np.uint16)[..., 0].view(np.int16).copy()).to(dev)
q13, s13, q2, s2 = plane(9, H * 64), codes(9, H * 8), plane(20, I * 64), codes(20, I * 8)
c13 = torch.full((E, 9, 256), 2.0 ** -8, dtype=torch.bfloat16, device=dev)
c2 = torch.full((E, 20, 256), 2.0 ** -8, dtype=torch.bfloat16, device=dev)
lut = _mxfp4_lookup(dev)
ROWS = 6
x_all = (torch.randn(ROWS, H) * 0.05).to(torch.bfloat16).to(dev)
ids_all = torch.stack([torch.from_numpy(rng.choice(E, 6, replace=False)) for _ in range(ROWS)]).to(torch.int32).to(dev)
route_all = torch.softmax(torch.randn(ROWS, 6), -1).to(dev)

def c1(x, ids, route):
    return O.custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2(x, ids, route, q13, q2, s13, s2, lut, c13, c2, True)
def c1_rows(x, ids, route):
    return torch.cat([c1(x[i:i + 1], ids[i:i + 1], route[i:i + 1]) for i in range(x.shape[0])])
def token_major(x, ids, route):
    o_ids, o_route = _ordered_routing(ids, route)
    return O.custom_deepseek_v41_expert_n256_moe_fp8_gaudi2(x, o_ids.to(torch.int32), o_route.float(), q13, q2, s13, s2, lut, c13, c2, True)
def batch_prefetch(x, ids, route):
    return O.custom_deepseek_v41_expert_n256_moe_batch_prefetch_w2_fp8_gaudi2(x, ids, route, q13, q2, s13, s2, lut, c13, c2, True)

progs = {}
def run(name, fn, n, args=None):
    key = (name, n)
    if key not in progs:
        with dynamo_tracing():
            progs[key] = torch.compile(fn, backend="hpu_backend", dynamic=False)
    if args is None:
        args = (x_all[:n].contiguous(), ids_all[:n].contiguous(), route_all[:n].contiguous())
    with dynamo_tracing():
        out = progs[key](*args); torch.hpu.synchronize()
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(100):
                out = progs[key](*args)
            torch.hpu.synchronize()
            best = min(best, (time.perf_counter() - t0) / 100 * 1e3)
    return out.reshape(n, -1).cpu(), best

one = {}
for i in range(ROWS):
    o, _ = run("c1", c1, 1) if i == 0 else (None, None)
for n in (1, 2, 4, 6):
    line = [f"rows {n}:"]
    ref_rows = None
    for name, fn in (("token_major", token_major), ("c1_batched", c1), ("c1_per_row", c1_rows), ("batch_prefetch", batch_prefetch)):
        try:
            out, ms = run(name, fn, n)
        except Exception as e:  # report and continue: a refused shape is a result
            line.append(f"{name} ERR {str(e).splitlines()[0][:80]}")
            continue
        if name == "c1_per_row":
            ref_rows = out
        line.append(f"{name} {ms:.3f} ms")
        progs.setdefault(("out", name, n), out)
    print(" | ".join(line), flush=True)
# exactness: each batched row against the same row alone (c1, one row)
alone = torch.cat([run("c1", c1, 1, (x_all[i:i+1].contiguous(), ids_all[i:i+1].contiguous(), route_all[i:i+1].contiguous()))[0] for i in range(ROWS)])
for name in ("token_major", "c1_batched", "c1_per_row", "batch_prefetch"):
    for n in (2, 4, 6):
        out = progs.get(("out", name, n))
        if out is None: continue
        eq = [bool(torch.equal(out[i], alone[i])) for i in range(n)]
        diff = float((out.float() - alone[:n].float()).abs().max())
        print(f"{name} rows {n}: rows equal to alone {sum(eq)}/{n}, max abs diff {diff:.3g}", flush=True)
