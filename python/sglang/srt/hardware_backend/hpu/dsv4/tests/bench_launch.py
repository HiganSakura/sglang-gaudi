"""(a) In-graph cost of one more per-row launch: 1 vs 8 chained kv_norm_rope / prefix_layout calls in one compiled
function.  (b) The indexer's batched mode: scores+threshold+emit for 4 requests in one call vs 4 single calls."""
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
sel = torch.arange(512, dtype=torch.int32, device=dev).reshape(1, 512); table = torch.arange(1, 65, dtype=torch.int32, device=dev)
def kv_chain(n):
    def f():
        outs = [O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(kvi[i:i+1], kvn, pos, phase, 1e-6) for i in range(n)]
        return torch.cat(outs)
    return f
def pl_chain(n):
    def f():
        outs = [O.custom_deepseek_v41_prefix_layout_r2_i32_gaudi2(sel, pos, table)[1] for _ in range(n)]
        return torch.cat(outs)
    return f
for name, mk in (("kv_norm_rope", kv_chain), ("prefix_layout", pl_chain)):
    t1, t8 = timed(mk(1)), timed(mk(8))
    print(f"{name:14s}: 1 call {t1:.4f} ms, 8 chained {t8:.4f} ms -> per extra launch in graph {(t8 - t1) / 7 * 1e3:.1f} us", flush=True)
# indexer batched: decoded cache mode (bf16 [rows,128]), ratio 2, 16 pages x 64 rows = 1024 compressed rows
B = 4; cache = bf(8192, 128); pages1 = torch.arange(16, dtype=torch.int32, device=dev); pagesB = torch.stack([pages1 + 16 * b for b in range(B)])
q1 = bf(1, 32, 128); w1 = bf(1, 32); qB = bf(B, 32, 128); wB = bf(B, 32)
posB = torch.tensor([1500] * B, dtype=torch.int32, device=dev); cand1 = torch.zeros(1, 2048, dtype=torch.int32, device=dev); candB = torch.zeros(B, 2048, dtype=torch.int32, device=dev)
def index_one():
    s, _ = O.custom_deepseek_v41_index_scores_decoded_gaudi2(q1, w1, cache, pages1, pos, cand1, 2, 0, 1024)
    st = O.custom_deepseek_v41_index_threshold_gaudi2(s, pos, 2, 0, 0)
    return O.custom_deepseek_v41_index_emit_gaudi2(s, pos, cand1, st, 2, 0, 0)
def index_four_single():
    return torch.cat([index_one() for _ in range(B)])
def index_batched():
    s, _ = O.custom_deepseek_v41_index_scores_decoded_gaudi2(qB, wB, cache, pagesB, posB, candB, 2, 0, 1024)
    st = O.custom_deepseek_v41_index_threshold_gaudi2(s, posB, 2, 0, 0)
    return O.custom_deepseek_v41_index_emit_gaudi2(s, posB, candB, st, 2, 0, 0)
for name, fn in (("indexer 1 request", index_one), ("indexer 4 x single", index_four_single), ("indexer batched [4]", index_batched)):
    try:
        print(f"{name:22s} {timed(fn):.4f} ms", flush=True)
    except Exception as e:
        print(f"{name:22s} ERR {repr(e)[:200]}", flush=True)
