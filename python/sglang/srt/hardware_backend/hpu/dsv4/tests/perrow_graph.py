"""Two per-row query projections inside ONE compiled graph (as the 2-row step does) against the same row in a
one-row graph: F.linear 5120->1280 (+ bf16 cast) and the native q_norm_projection_rope, 32 rows, one card."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(9); R = 32
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
x = bf(R, 5120, scale=2); wq_a = bf(1280, 5120, scale=0.02); wkv = bf(576, 5120, scale=0.02)
qn = (torch.rand(1280) + 0.5).to(torch.bfloat16).to(dev)
wq_b = (torch.randn(16384, 1280) * 0.05).to(torch.float8_e4m3fn).to(dev); wq_b_scale = (torch.rand(1, 16384) * 0.01).to(dev)
L = 4096; ang = torch.rand(L, 32) * 6.283; phase = torch.cat((ang.cos(), ang.sin()), -1).contiguous().to(dev)
pos = torch.arange(100, 100 + R, dtype=torch.int32, device=dev)
def per_row_chain(xr, pr):  # one row: linear -> native norm+proj+rope
    qi = torch.nn.functional.linear(xr, wq_a)
    return O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(qi, qn, wq_b, wq_b_scale, pr, phase, 1e-6)
def one(xr, pr): return per_row_chain(xr, pr)
def two(x2, p2):  # two per-row calls in one graph, concatenated
    return torch.cat([per_row_chain(x2[0:1], p2[0:1]), per_row_chain(x2[1:2], p2[1:2])])
def lin_one(xr): return torch.nn.functional.linear(xr, wq_a)
def lin_two(x2): return torch.cat([torch.nn.functional.linear(x2[0:1], wq_a), torch.nn.functional.linear(x2[1:2], wq_a)])
def lin_batched(x2): return torch.nn.functional.linear(x2, wq_a)
def kv_one(xr): return torch.nn.functional.linear(xr, wkv)
def kv_two(x2): return torch.cat([torch.nn.functional.linear(x2[0:1], wkv), torch.nn.functional.linear(x2[1:2], wkv)])
import os
cases = [("linear 5120->1280 per-row x2", lin_one, lin_two, (x,)), ("linear 5120->1280 batched [2]", lin_one, lin_batched, (x,)), ("linear 5120->576 per-row x2", kv_one, kv_two, (x,))]
if os.environ.get("FULL"): cases.append(("linear + q_norm_projection_rope", one, two, (x, pos)))
for name, f1, f2, args in cases:
    try:
        c1 = torch.compile(f1, backend="hpu_backend", dynamic=False); c2 = torch.compile(f2, backend="hpu_backend", dynamic=False)
        sl = lambda i, j: [a[i:j].contiguous() for a in args]
        alone = torch.cat([c1(*sl(i, i + 1)).float().cpu() for i in range(R)])
        paired = torch.cat([c2(*sl(i, i + 2)).float().cpu() for i in range(0, R, 2)])
        bad = [i for i in range(R) if not torch.equal(paired[i], alone[i])]
        print(f"{name:34s} rows differing (two per-row calls in one graph vs alone): {len(bad)}/{R} max {float((paired - alone).abs().max()):.3g}", flush=True)
    except Exception as e:
        print(f"{name:34s} ERR {repr(e)[:200]}", flush=True)
