"""K=4096 x N=5120 BF16 matmul, several seeds: rows equal to the one-row result at 2..6 rows (row 0 and copies)."""
import torch
import habana_frameworks.torch as ht  # noqa
dev = torch.device("hpu")
f = torch.compile(lambda a, b: a @ b, backend="hpu_backend", dynamic=False)
for seed in range(6):
    torch.manual_seed(seed)
    w = (torch.randn(4096, 5120) * 0.02).to(torch.bfloat16).to(dev)
    x = torch.randn(6, 4096).to(torch.bfloat16).to(dev)
    one = f(x[:1].contiguous(), w).cpu()
    res = []
    for m in range(2, 7):
        rep = f(x[:1].repeat(m, 1).contiguous(), w).cpu()
        res.append(sum(torch.equal(rep[i], one[0]) for i in range(m)))
    print(f"seed {seed}: copies equal to alone at m=2..6: {res}", flush=True)
