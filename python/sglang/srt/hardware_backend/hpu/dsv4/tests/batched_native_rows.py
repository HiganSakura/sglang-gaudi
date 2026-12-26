"""The native q and kv projections called once for N rows against each row alone (64 rows, 4-row batches)."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(21); R = 64
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
L = 4096; ang = torch.rand(L, 32) * 6.283; phase = torch.cat((ang.cos(), ang.sin()), -1).contiguous().to(dev)
pos = torch.arange(100, 100 + R, dtype=torch.int32, device=dev)
qi = bf(R, 1280, scale=2); qn = (torch.rand(1280) + 0.5).to(torch.bfloat16).to(dev)
wq_b = (torch.randn(16384, 1280) * 0.05).to(torch.float8_e4m3fn).to(dev); wq_b_scale = (torch.rand(1, 16384) * 0.01).to(dev)
kvi = bf(R, 512, scale=2); kvn = (torch.rand(512) + 0.5).to(torch.bfloat16).to(dev)
cases = {
    "q_norm_projection_rope batched": (lambda q, p: O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(q, qn, wq_b, wq_b_scale, p, phase, 1e-6), (qi, pos)),
    "kv_norm_rope batched": (lambda k, p: O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(k, kvn, p, phase, 1e-6), (kvi, pos)),
}
for name, (fn, args) in cases.items():
    f = torch.compile(fn, backend="hpu_backend", dynamic=False)
    sl = lambda i, j: [a[i:j].contiguous() for a in args]
    one = torch.cat([f(*sl(i, i + 1)).float().cpu() for i in range(R)])
    for m in (2, 4):
        bat = torch.cat([f(*sl(i, i + m)).float().cpu() for i in range(0, R, m)])
        bad = [i for i in range(R) if not torch.equal(bat[i], one[i])]
        print(f"{name:34s} {m}-row batches: rows differing {len(bad)}/{R} max {float((bat - one).abs().max()):.3g}", flush=True)
