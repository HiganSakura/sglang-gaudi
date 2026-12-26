"""Do per-row chains still overlap when each row's chain holds a NATIVE in-place write into one shared cache tensor
(swa_pack_write_bf16: Tensor(a!) cache [<=512,528] u8, value [1,512], position [1])?  1/2/4 rows, compiled."""
import time, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(1)
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
def timed(fn, n=200):
    with dynamo_tracing():
        prog = torch.compile(fn, backend="hpu_backend", dynamic=False); prog(); torch.hpu.synchronize()
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(n): prog()
            torch.hpu.synchronize(); best = min(best, (time.perf_counter() - t0) / n * 1e3)
    return best
L = 4096; ang = torch.rand(L, 32) * 6.283; phase = torch.cat((ang.cos(), ang.sin()), -1).contiguous().to(dev)
kvi = bf(8, 512, scale=2); kvn = (torch.rand(512) + 0.5).to(torch.bfloat16).to(dev)
cache_shared = torch.zeros(512, 528, dtype=torch.uint8, device=dev)
caches = [torch.zeros(512, 528, dtype=torch.uint8, device=dev) for _ in range(4)]
posr = [torch.tensor([100 + i], dtype=torch.int32, device=dev) for i in range(4)]
q = bf(1, 32, 512, scale=0.2); swa = bf(1024, 512); main = bf(2560, 512)
ids = torch.arange(576, dtype=torch.int32, device=dev).reshape(1, 576); sink = torch.zeros(32, device=dev)
scale = torch.tensor([512 ** -0.5], device=dev); lengths = torch.tensor([1500], dtype=torch.int32, device=dev)
d1 = torch.zeros(1, dtype=torch.int32, device=dev); d2 = torch.zeros(1, dtype=torch.int32, device=dev)
def chain(i, cache):
    kv = O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(kvi[i:i+1], kvn, posr[i], phase, 1e-6)
    w = O.custom_deepseek_v41_swa_pack_write_bf16_gaudi2(cache, kv, posr[i])  # in-place into the cache
    out = O.custom_deepseek_v41_mla_mme_gaudi2(q, swa, main, ids, sink, scale, lengths, d1, d2, 512, 1024, 256)
    return (out.reshape(1, -1)[:, :512].float() + w.reshape(-1)[:1].float()).to(torch.bfloat16)
for label, pick in (("shared cache", lambda i: cache_shared), ("per-row cache", lambda i: caches[i])):
    for n in (1, 2, 4):
        try:
            print(f"{label:14s} rows {n}: {timed(lambda: torch.cat([chain(i, pick(i)) for i in range(n)])):.4f} ms", flush=True)
        except Exception as e:
            print(f"{label:14s} rows {n}: ERR {repr(e)[:160]}", flush=True)
