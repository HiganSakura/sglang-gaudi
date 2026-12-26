"""Served-form per-row ops paired inside ONE compiled graph vs alone (32 rows): the fused qkv GEMM (per-row pair,
and batched [2]), the native q_norm_projection_rope and kv_norm_rope kernels (per-row pairs on identical inputs)."""
import os, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(13); R = 32
x = (torch.randn(R, 5120) * 2).to(torch.bfloat16).to(dev)
fused = (torch.randn(1280 + 576, 5120) * 0.02).to(torch.bfloat16).to(dev)
qi = (torch.randn(R, 1280) * 2).to(torch.bfloat16).to(dev); qn = (torch.rand(1280) + 0.5).to(torch.bfloat16).to(dev)
wq_b = (torch.randn(16384, 1280) * 0.05).to(torch.float8_e4m3fn).to(dev); wq_b_scale = (torch.rand(1, 16384) * 0.01).to(dev)
L = 4096; ang = torch.rand(L, 32) * 6.283; phase = torch.cat((ang.cos(), ang.sin()), -1).contiguous().to(dev)
pos = torch.arange(100, 100 + R, dtype=torch.int32, device=dev)
kvi = (torch.randn(R, 512) * 2).to(torch.bfloat16).to(dev); kvn = (torch.rand(512) + 0.5).to(torch.bfloat16).to(dev)
def qkv(xr): return torch.nn.functional.linear(xr, fused)
def qproj(q, p): return O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(q, qn, wq_b, wq_b_scale, p, phase, 1e-6)
def kvproj(k, p): return O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(k, kvn, p, phase, 1e-6)
def pair(fn, *args): return torch.cat([fn(*[a[0:1] for a in args]), fn(*[a[1:2] for a in args])])
cases = [
    ("fused qkv GEMM per-row pair", lambda xr: qkv(xr), lambda x2: pair(qkv, x2), (x,)),
    ("fused qkv GEMM batched [2]", lambda xr: qkv(xr), lambda x2: qkv(x2), (x,)),
    ("q_norm_projection_rope per-row pair", qproj, lambda q2, p2: pair(qproj, q2, p2), (qi, pos)),
    ("kv_norm_rope per-row pair", kvproj, lambda k2, p2: pair(kvproj, k2, p2), (kvi, pos)),
]
for name, f1, f2, args in cases:
    try:
        c1 = torch.compile(f1, backend="hpu_backend", dynamic=False); c2 = torch.compile(f2, backend="hpu_backend", dynamic=False)
        sl = lambda i, j: [a[i:j].contiguous() for a in args]
        alone = torch.cat([c1(*sl(i, i + 1)).float().cpu() for i in range(R)])
        paired = torch.cat([c2(*sl(i, i + 2)).float().cpu() for i in range(0, R, 2)])
        bad = [i for i in range(R) if not torch.equal(paired[i], alone[i])]
        print(f"{name:38s} differing: {len(bad)}/{R} max {float((paired - alone).abs().max()):.3g}", flush=True)
    except Exception as e:
        print(f"{name:38s} ERR {repr(e)[:160]}", flush=True)
