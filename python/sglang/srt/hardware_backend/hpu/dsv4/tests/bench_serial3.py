"""The served per-row pattern: each row's chain writes the SHARED paged caches in place (fp4_paged_decoded_write on
main [P,288] / index [P,68]), then reads index (as the selection does), then runs mla_mme.  Rows 1/2/4 with the
caches shared across rows against per-row caches, compiled on one card."""
import time, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(1); P = 1024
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
mains = [torch.zeros(P, 288, dtype=torch.uint8, device=dev) for _ in range(5)]
indexes = [torch.zeros(P, 68, dtype=torch.uint8, device=dev) for _ in range(5)]
decoded = [bf(1024, 512) for _ in range(4)]
ivs = [bf(1, 128) for _ in range(4)]
ppos = [torch.tensor([10 + i], dtype=torch.int32, device=dev) for i in range(4)]
dpos = [torch.tensor([10 + i], dtype=torch.int32, device=dev) for i in range(4)]
q = bf(1, 32, 512, scale=0.2); swa = bf(1024, 512)
ids = torch.arange(576, dtype=torch.int32, device=dev).reshape(1, 576); sink = torch.zeros(32, device=dev)
scale = torch.tensor([512 ** -0.5], device=dev); lengths = torch.tensor([1500], dtype=torch.int32, device=dev)
d1 = torch.zeros(1, dtype=torch.int32, device=dev); d2 = torch.zeros(1, dtype=torch.int32, device=dev)
def chain(i, main, index, consume):
    kv = O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(kvi[i:i+1], kvn, ppos[i], phase, 1e-6)
    done = O.custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2(main, index, kv, ivs[i], ppos[i], dpos[i], decoded[i])
    probe = index[10 + i:11 + i, :1].to(torch.int32).float()  # the selection reads the fresh index row
    md = done.reshape(-1)[:1].contiguous() if consume else d2  # the served MLA consumes the write's completion
    out = O.custom_deepseek_v41_mla_mme_gaudi2(q, swa, decoded[i], ids, sink, scale, lengths, d1, md, 512, 1024, 256)
    return (out.reshape(1, -1)[:, :512].float() + probe + done.reshape(-1)[:1].float()).to(torch.bfloat16)
for label, pick, consume in (("shared caches", lambda i: (mains[4], indexes[4]), False), ("shared + completion", lambda i: (mains[4], indexes[4]), True), ("per-row caches", lambda i: (mains[i], indexes[i]), False), ("per-row + completion", lambda i: (mains[i], indexes[i]), True)):
    for n in (1, 2, 4):
        try:
            print(f"{label:22s} rows {n}: {timed(lambda: torch.cat([chain(i, *pick(i), consume) for i in range(n)])):.4f} ms", flush=True)
        except Exception as e:
            print(f"{label:22s} rows {n}: ERR {repr(e)[:180]}", flush=True)
