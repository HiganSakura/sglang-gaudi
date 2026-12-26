"""Which reduction is row-variant: fp32 mean/sum over 5120 at 1-6 rows, and whether ffn_norm_quant's normalized output
equals the torch rms_norm at one row."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import math as M
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(0); H = 5120
w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
x1 = (torch.randn(1, H) * 3).to(torch.bfloat16).to(dev)
def rep(t, m): return t.repeat(m, 1).contiguous()
tests = {
    "f32 mean(-1)": lambda x: x.float().square().mean(-1, keepdim=True),
    "f32 sum(-1)": lambda x: x.float().square().sum(-1, keepdim=True),
    "f32 sum(-1) no square": lambda x: x.float().sum(-1, keepdim=True),
    "bf16 sum(-1)": lambda x: x.sum(-1, keepdim=True),
    "rsqrt(mean)+scale": lambda x: (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16),
    "M.rms_norm": lambda x: M.rms_norm(x, w, 1e-6),
    "ffn_norm_quant[0]": lambda x: O.custom_deepseek_v41_ffn_norm_quant_gaudi2(x, w, 1e-6)[0],
}
outs = {}
for name, fn in tests.items():
    f = torch.compile(fn, backend="hpu_backend", dynamic=False)
    one = f(x1).cpu(); outs[name] = one
    res = []
    for m in (2, 3, 4, 6):
        o = f(rep(x1, m)).cpu()
        res.append(sum(torch.equal(o[i], one[0]) for i in range(m)))
    print(f"{name:24s} copies equal to alone at m=2,3,4,6 (of m): {res}", flush=True)
a, b = outs["M.rms_norm"], outs["ffn_norm_quant[0]"]
print(f"one row: ffn_norm_quant normalized == M.rms_norm: {torch.equal(a, b)}, max diff {float((a.float()-b.float()).abs().max()):.3g}, differing {int((a != b).sum())}/{H}")
