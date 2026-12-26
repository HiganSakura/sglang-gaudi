"""Row invariance of the batch-level native kernels, one card, compiled: copies of one row at 1-4 rows."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
torch._dynamo.config.cache_size_limit = 512
O = torch.ops.custom_op
dev = torch.device("hpu")
torch.manual_seed(0)
H, C = 5120, 4
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
def fp8(n, k): return (torch.randn(n, k) * 0.05).to(torch.float8_e4m3fn).to(dev)
cases = {}
for k, n in ((1280, 16384), (4096, 5120), (6144, 25600), (1024, 1792)):
    cases[f"dense_fp8 K={k}"] = (lambda x, w, s: O.custom_deepseek_v41_dense_fp8_gaudi2(x, w, s),
                                 (lambda k=k: bf(1, k, scale=3)), [fp8(n, k), (torch.rand(1, n) * 0.01).to(dev)])
def first(out):
    return out[0] if isinstance(out, (tuple, list)) else out
for name, (fn, make, extra) in cases.items():
    try:
        x = make()
        f = torch.compile(fn, backend="hpu_backend", dynamic=False)
        rep_extra = lambda m: [e.repeat(m, *([1] * (e.dim() - 1))) if (not name.startswith("dense") and e.dim() >= 1 and e.shape[0] == 1 and e.dtype != torch.int32) or (name == "rope_bf16" and e.dtype == torch.int32) else e for e in extra]
        one = [t.float().cpu() for t in (f(x, *rep_extra(1)) if isinstance(f(x, *rep_extra(1)), (tuple, list)) else [f(x, *rep_extra(1))])]
        res = []
        for m in (2, 3, 4):
            outs = f(x.repeat(m, *([1] * (x.dim() - 1))).contiguous(), *rep_extra(m))
            outs = outs if isinstance(outs, (tuple, list)) else [outs]
            ok = all(all(torch.equal(o.float().cpu()[i], one[k][0]) for i in range(m)) for k, o in enumerate(outs) if o.dim() >= 1 and o.shape[0] == m)
            res.append(ok)
        print(f"{name}: copies equal to one row at m=2,3,4: {res}", flush=True)
    except Exception as e:
        print(f"{name}: ERR {repr(e)[:900]}", flush=True)
