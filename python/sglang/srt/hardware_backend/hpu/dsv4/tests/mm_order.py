"""Compile-order dependence: a 5120x4096 matmul at 1-6 rows first, then 4096x5120 at 1-6 rows; rows of the second
against its one-row result."""
import torch
import habana_frameworks.torch as ht  # noqa
dev = torch.device("hpu")
torch.manual_seed(0)
for k, n in ((5120, 4096), (4096, 5120)):
    w = (torch.randn(k, n) * 0.02).to(torch.bfloat16).to(dev)
    x = torch.randn(6, k).to(torch.bfloat16).to(dev)
    f = torch.compile(lambda a, b: a @ b, backend="hpu_backend", dynamic=False)
    one = f(x[:1].contiguous(), w).cpu()
    res = []
    for m in range(2, 7):
        rep = f(x[:1].repeat(m, 1).contiguous(), w).cpu()
        res.append(sum(torch.equal(rep[i], one[0]) for i in range(m)))
    print(f"{k}x{n}: copies equal to alone at m=2..6: {res}", flush=True)
