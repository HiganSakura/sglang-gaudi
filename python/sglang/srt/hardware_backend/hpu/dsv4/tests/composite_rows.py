"""Row invariance of the served torch composites in dsv4/math.py (reductions over copies and width), one card,
compiled: copies of one row at 2-6 rows against the one-row result."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import math as M
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu")
torch.manual_seed(0)
H, C = 5120, 4
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
fn = (torch.randn(24, C * H) * 0.02).to(dev)
scale3 = torch.tensor([1.0, 1.0, 1.0], device=dev)
base24 = (torch.randn(24) * 0.1).to(dev)
w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
qw, kw = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev), (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
def rep(t, m): return t.repeat(m, *([1] * (t.dim() - 1))).contiguous()
cases = {
    "hc_pre packed (collapse+gates)": (lambda r: M.hc_pre(r, None, fn, scale3, base24, packed_fn=fn.to(torch.bfloat16)), bf(1, C, H, scale=3)),
    "hc_pre packed f32": (lambda r: M.hc_pre(r, None, fn, scale3, base24, packed_fn=fn), bf(1, C, H, scale=3)),
    "hc_pre unpacked": (lambda r: M.hc_pre(r, None, fn, scale3, base24), bf(1, C, H, scale=3)),
    "hc_post": (lambda v, r, p, c: M.hc_post(v, r, p, c), (bf(1, H, scale=3), bf(1, C, H, scale=3), torch.rand(1, C, device=dev) * 2, torch.softmax(torch.randn(1, C, C, device=dev), -1))),
    "engram_update": (lambda r, kv: M.engram_update(r, kv, qw, kw, torch.ones(1, C, dtype=torch.bool, device=dev)), (bf(1, C, H, scale=3), bf(1, C * H + H, scale=3))),
    "rms_norm 5120": (lambda x: M.rms_norm(x, w, 1e-6), bf(1, H, scale=3)),
    "rms_norm 20480": (lambda x: M.rms_norm(x, torch.cat([w] * 4), 1e-6), bf(1, C * H, scale=3)),
    "final_collapse_rms_norm": (lambda r, p: M.final_collapse_rms_norm(r, p, w, 1e-6), (bf(1, C, H, scale=3), torch.rand(1, C, device=dev))),
}
for name, (fn_, args) in cases.items():
    args = args if isinstance(args, tuple) else (args,)
    try:
        f = torch.compile(fn_, backend="hpu_backend", dynamic=False)
        def outs(m):
            margs = [rep(a, m) if (a.dim() >= 1 and a.shape[0] == 1) else a for a in args]
            o = f(*margs)
            o = o if isinstance(o, (tuple, list)) else [o]
            return [t.float().cpu() for t in o if torch.is_tensor(t)]
        one = outs(1)
        res = []
        for m in (2, 3, 4, 6):
            o = outs(m)
            res.append(all(all(torch.equal(t[i], one[k][0]) for i in range(m)) for k, t in enumerate(o) if t.shape[0] == m))
        print(f"{name}: copies equal to one row at m=2,3,4,6: {res}", flush=True)
    except Exception as e:
        print(f"{name}: ERR {repr(e)[:300]}", flush=True)
