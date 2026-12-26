"""The attention block's batched tail at served shapes, one card, compiled: inverse rope on [N,32,512], wo_a FP8
roundtrip on [N,4,4096], wo_b dense FP8 on [N,4096], and the whole chain; 64 distinct rows, 4-row batches vs alone."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import math as M, ops
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(7); R = 64
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
def fp8(*s): return (torch.randn(*s) * 0.05).to(torch.float8_e4m3fn).to(dev)
L = 4096
ang = torch.rand(L, 32) * 6.283
table = torch.stack([ang.cos(), ang.sin()], -1).to(dev)                      # [L,32,2]
native_table = torch.cat((table[..., 0], table[..., 1]), -1).contiguous()  # [L,64]
pos = torch.arange(100, 100 + R, dtype=torch.int32, device=dev)
attn = bf(R, 32, 512, scale=2)
wo_a = fp8(4, 4096, 1024)
wo_b = fp8(5120, 4096); wo_b_scale = (torch.rand(1, 5120) * 0.01).to(dev)
def rope_inv(x, p): return M.apply_rope(x, p, table, True, native_table=native_table)
def woa(x, sc): return ops.woa_fp8_roundtrip(x.reshape(-1, 4, 4096), wo_a, sc)
def chain(x, p, sc): return ops.dense_fp8(woa(rope_inv(x, p), sc), wo_b, wo_b_scale)
def run(name, fn_, args, slicer):
    try:
        f = torch.compile(fn_, backend="hpu_backend", dynamic=False)
        one = torch.cat([f(*slicer(args, i, i + 1)).float().cpu() for i in range(R)])
        four = torch.cat([f(*slicer(args, i, i + 4)).float().cpu() for i in range(0, R, 4)])
        bad = [i for i in range(R) if not torch.equal(four[i], one[i])]
        print(f"{name:34s} rows differing in 4-row batches: {len(bad)}/{R} {bad[:6]} max {float((four - one).abs().max()):.3g}", flush=True)
        return True
    except Exception as e:
        print(f"{name:34s} ERR {repr(e)[:220]}", flush=True)
        return False
sl = lambda args, i, j: [a[i:j].contiguous() if (torch.is_tensor(a) and a.dim() >= 1 and a.shape[0] == R) else a for a in args]
run("rope_inverse [N,32,512]", rope_inv, (attn, pos), sl)
for sc_name, sc in (("scale [4,1,1024]", (torch.rand(4, 1, 1024) * 0.01).to(dev)), ("scale [4,1024]", (torch.rand(4, 1024) * 0.01).to(dev)), ("scale [1,4096]", (torch.rand(1, 4096) * 0.01).to(dev))):
    if run(f"woa_fp8_roundtrip {sc_name}", woa, (attn, sc), sl):
        run("chain rope->wo_a->wo_b", chain, (attn, pos, sc), sl)
        break
run("dense_fp8 wo_b [N,4096]", lambda x: ops.dense_fp8(x, wo_b, wo_b_scale), (bf(R, 4096, scale=2),), sl)
