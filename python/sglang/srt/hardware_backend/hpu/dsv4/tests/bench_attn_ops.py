"""Per-row native attention ops at the served decode shapes, one card, compiled, one row: time per call."""
import time, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(1)
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
L = 4096; ang = torch.rand(L, 32) * 6.283; phase = torch.cat((ang.cos(), ang.sin()), -1).contiguous().to(dev)
pos = torch.tensor([1500], dtype=torch.int32, device=dev)
qi = bf(1, 1280, scale=2); qn = (torch.rand(1280) + 0.5).to(torch.bfloat16).to(dev)
wq_b = (torch.randn(16384, 1280) * 0.05).to(torch.float8_e4m3fn).to(dev); wq_b_scale = (torch.rand(1, 16384) * 0.01).to(dev)
kvi = bf(1, 512, scale=2); kvn = (torch.rand(512) + 0.5).to(torch.bfloat16).to(dev)
kvh = torch.randn(8, 512, device=dev); sch = torch.randn(8, 512, device=dev); kv32 = torch.randn(1, 512, device=dev); sc32 = torch.randn(1, 512, device=dev)
sel = torch.arange(512, dtype=torch.int32, device=dev).reshape(1, 512); table = torch.arange(1, 65, dtype=torch.int32, device=dev)
q = bf(1, 32, 512, scale=0.2); swa = bf(1024, 512); main = bf(2560, 512)
ids = torch.arange(576, dtype=torch.int32, device=dev).reshape(1, 576); sink = torch.zeros(32, device=dev)
scale = torch.tensor([512 ** -0.5], device=dev); lengths = torch.tensor([1500], dtype=torch.int32, device=dev)
done1 = torch.zeros(1, dtype=torch.int32, device=dev); done2 = torch.zeros(1, dtype=torch.int32, device=dev)
cases = {
    "q_norm_projection_rope": (lambda: O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(qi, qn, wq_b, wq_b_scale, pos, phase, 1e-6)),
    "kv_norm_rope": (lambda: O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(kvi, kvn, pos, phase, 1e-6)),
    "compressor_pair": (lambda: O.custom_deepseek_v41_compressor_pair_bf16_gaudi2(kvh, sch, kv32, sc32, pos)),
    "prefix_layout_r2": (lambda: O.custom_deepseek_v41_prefix_layout_r2_i32_gaudi2(sel, pos, table)),
    "mla_mme (576 ids, 1024 main rows)": (lambda: O.custom_deepseek_v41_mla_mme_gaudi2(q, swa, main, ids, sink, scale, lengths, done1, done2, 512, 1024, 256)),
}
for name, fn in cases.items():
    try:
        with dynamo_tracing():
            prog = torch.compile(fn, backend="hpu_backend", dynamic=False)
            prog(); torch.hpu.synchronize()
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(200): prog()
                torch.hpu.synchronize(); best = min(best, (time.perf_counter() - t0) / 200 * 1e3)
        print(f"{name:36s} {best:.4f} ms/call", flush=True)
    except Exception as e:
        print(f"{name:36s} ERR {repr(e)[:170]}", flush=True)
