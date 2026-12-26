"""Do per-row dependent chains overlap inside one compiled graph, and does an in-place write into a shared tensor
serialize them?  Chain per row: kv_norm_rope -> (store) -> compressor_pair-like dependent op -> prefix_layout.
Time 1, 2, 4 rows with (a) in-place stores into one shared buffer, (b) outputs gathered with cat."""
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
pos = torch.tensor([1500], dtype=torch.int32, device=dev)
kvi = bf(8, 512, scale=2); kvn = (torch.rand(512) + 0.5).to(torch.bfloat16).to(dev)
kvh = torch.randn(8, 512, device=dev); sch = torch.randn(8, 512, device=dev); sc32 = torch.randn(1, 512, device=dev)
sel = torch.arange(512, dtype=torch.int32, device=dev).reshape(1, 512); table = torch.arange(1, 65, dtype=torch.int32, device=dev)
shared = torch.zeros(8, 512, dtype=torch.bfloat16, device=dev)
q = bf(1, 32, 512, scale=0.2); swa = bf(1024, 512); main = bf(2560, 512)
ids = torch.arange(576, dtype=torch.int32, device=dev).reshape(1, 576); sink = torch.zeros(32, device=dev)
scale = torch.tensor([512 ** -0.5], device=dev); lengths = torch.tensor([1500], dtype=torch.int32, device=dev)
d1 = torch.zeros(1, dtype=torch.int32, device=dev); d2 = torch.zeros(1, dtype=torch.int32, device=dev)
def row_chain(i, inplace):
    kv = O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(kvi[i:i+1], kvn, pos, phase, 1e-6)
    if inplace:
        shared[i:i+1].copy_(kv); kvf = shared[i:i+1].float()
    else:
        kvf = kv.float()
    latent = O.custom_deepseek_v41_compressor_pair_bf16_gaudi2(kvh, sch, kvf, sc32, pos)  # depends on kv
    _, idx, ln = O.custom_deepseek_v41_prefix_layout_r2_i32_gaudi2(sel, pos, table)
    out = O.custom_deepseek_v41_mla_mme_gaudi2(q, swa, main, ids, sink, scale, lengths, d1, d2, 512, 1024, 256)
    return (out.reshape(1, -1)[:, :512].float() + latent.reshape(1, -1)[:, :512].float()).to(torch.bfloat16)
for inplace in (True, False):
    for n in (1, 2, 4):
        t = timed(lambda: torch.cat([row_chain(i, inplace) for i in range(n)]))
        print(f"{'in-place shared store' if inplace else 'cat only           '} rows {n}: {t:.4f} ms", flush=True)
