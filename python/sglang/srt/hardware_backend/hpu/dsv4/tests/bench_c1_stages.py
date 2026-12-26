"""The C1 expert operator against its dequant stage alone, by row count, one card: where a row's expert time goes.
Bytes per routed expert per layer: FP4 planes w13 5120x2304 + w2 1152x5120 = 17.7 MB read; the FP8 workspace of the
same weights is 17.7 MB written then read by the MME."""
import time, numpy as np, torch
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.moe import _mxfp4_lookup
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
x_all = (torch.randn(6, H) * 0.05).to(torch.bfloat16).to(dev)
ids_all = torch.stack([torch.from_numpy(rng.choice(E, 6, replace=False)) for _ in range(6)]).to(torch.int32).to(dev)
route_all = torch.softmax(torch.randn(6, 6), -1).to(dev)
def c1(x, ids, route):
    return O.custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2(x, ids, route, q13, q2, s13, s2, lut, c13, c2, True)
def dq13(ids): return O.custom_deepseek_v41_expert_n256_fp8_gaudi2(ids, q13, s13, lut, True)
def dq2(ids): return O.custom_deepseek_v41_expert_n256_fp8_gaudi2(ids, q2, s2, lut, True)
def dq13_bf16(ids): return O.custom_deepseek_v41_expert_n256_bf16_gaudi2(ids, q13, s13, lut, True)
def timed(fn, args, n=100):
    with dynamo_tracing():
        prog = torch.compile(fn, backend="hpu_backend", dynamic=False)
        out = prog(*args); torch.hpu.synchronize()
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(n): out = prog(*args)
            torch.hpu.synchronize(); best = min(best, (time.perf_counter() - t0) / n * 1e3)
    return best, out
for rows in (1, 2, 4):
    x, ids, route = x_all[:rows].contiguous(), ids_all[:rows].contiguous(), route_all[:rows].contiguous()
    t_c1, _ = timed(c1, (x, ids, route))
    t13, o13 = timed(dq13, (ids,)); t2, o2 = timed(dq2, (ids,))
    try:
        tb, ob = timed(dq13_bf16, (ids,)); tb = f"{tb:.3f} ms ({tuple(ob.shape)} {ob.dtype})"
    except Exception as e:
        tb = f"ERR {repr(e)[:60]}"
    mb = rows * 6 * (H * 2 * I + I * H) / 2 / 1e6
    print(f"rows {rows}: C1 op {t_c1:.3f} ms | dequant w13 {t13:.3f} ms {tuple(o13.shape)} {o13.dtype} | dequant w2 {t2:.3f} ms | dequant sum {t13 + t2:.3f} ms "
          f"| bf16 dequant w13 {tb} | FP4 bytes {mb:.0f} MB -> floor at 2.4 TB/s {mb / 2.4e6 * 1e3:.3f} ms", flush=True)
