"""Row invariance of the decode mHC composites (hpu_math.hc_pre: collapse, projection, gates; hpu_math.hc_post) at
1..6-row batches against one row, distinct rows, compiled with the HPU backend as the server runs them.  Prints, per
output, the rows differing per batch size."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import hpu_math as M
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(5); R, H, C = 60, 5120, 4
residual = (torch.randn(R, C, H) * 2).to(torch.bfloat16).to(dev)
prev_pre = (torch.rand(R, C) + 0.5).to(dev)
fn = (torch.randn(3 * C + 12, H) * 0.02).to(dev)           # 24 x 5120 projection
scale = torch.tensor([1.0, 1.0, 1.0], device=dev); base = (torch.randn(3 * C + 12) * 0.1).to(dev)
value = (torch.randn(R, H) * 2).to(torch.bfloat16).to(dev)
post = (torch.rand(R, C) * 2).to(dev)
comb = torch.softmax(torch.randn(R, C, C), -1).to(dev)
def pre(res, pp): return M.hc_pre(res, pp, fn, scale, base)
def postf(v, res, p, c): return M.hc_post(v, res, p, c)
def check(name, fn_, args_of, outs):
    if True:
        f1 = fn_
        ones = [torch.cat(x) for x in zip(*[[t.cpu() for t in (f1(*args_of(i, i + 1)) if isinstance(f1(*args_of(i, i + 1)), tuple) else (f1(*args_of(i, i + 1)),))] for i in range(R)])]
        for m in (2, 3, 4, 5, 6):
            fm = fn_
            parts = [fm(*args_of(i, i + m)) for i in range(0, R, m)]
            parts = [p if isinstance(p, tuple) else (p,) for p in parts]
            bats = [torch.cat([p[k].cpu() for p in parts]) for k in range(len(parts[0]))]
            rep = []
            for k, (b, o) in enumerate(zip(bats, ones)):
                bad = [i for i in range(R) if not torch.equal(b[i], o[i])]
                rep.append(f"{outs[k]}:{len(bad)}/{R}(max {float((b.float()-o.float()).abs().max()):.2g})")
            print(f"{name} {m}-row batches: " + " ".join(rep), flush=True)
check("hc_pre ", pre, lambda a, b: (residual[a:b].contiguous(), prev_pre[a:b].contiguous()), ["collapsed", "pre", "post", "comb"])
check("hc_post", postf, lambda a, b: (value[a:b].contiguous(), residual[a:b].contiguous(), post[a:b].contiguous(), comb[a:b].contiguous()), ["out"])
