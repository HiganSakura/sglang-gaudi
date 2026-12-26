"""Row invariance of a compiled multi-op chain (rmsnorm, matmul, silu, matmul, residual), one card: copies of one
row at 1-6 rows, against each other and against the one-row result."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
torch._dynamo.config.cache_size_limit = 256
dev = torch.device("hpu")
torch.manual_seed(0)
H, I = 4096, 2048
g = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
w1 = (torch.randn(H, 2 * I) * 0.02).to(torch.bfloat16).to(dev)
w2 = (torch.randn(I, H) * 0.02).to(torch.bfloat16).to(dev)
def chain(x):
    v = x.float()
    h = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * g
    a = h @ w1
    gate, up = a[:, :I], a[:, I:]
    m = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
    return x + m @ w2
x = (torch.randn(1, H) * 3).to(torch.bfloat16).to(dev)
f = torch.compile(chain, backend="hpu_backend", dynamic=False)
one = f(x).cpu()
for m in range(2, 7):
    out = f(x.repeat(m, 1).contiguous()).cpu()
    eq_alone = sum(torch.equal(out[i], one[0]) for i in range(m))
    eq_row0 = sum(torch.equal(out[i], out[0]) for i in range(m))
    print(f"rows {m}: equal to alone {eq_alone}/{m}, equal to row 0 {eq_row0}/{m}, max diff {float((out.float() - one.float()).abs().max()):.3g}", flush=True)
