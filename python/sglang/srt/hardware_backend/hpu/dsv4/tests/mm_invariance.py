"""Row invariance of compiled BF16 matmuls by row count, one card: row 0 against its one-row result, and copies of
one row inside a call against each other."""
import sys, torch
import habana_frameworks.torch as ht  # noqa
dev = torch.device("hpu")
torch.manual_seed(0)
shapes = [(4096, 5120), (4096, 1024), (2048, 5120)]
fails = []
for k, n in shapes:
    w = (torch.randn(k, n) * 0.02).to(torch.bfloat16).to(dev)
    x = (torch.randn(6, k)).to(torch.bfloat16).to(dev)
    f = torch.compile(lambda a, b: a @ b, backend="hpu_backend", dynamic=False)
    one = f(x[:1].contiguous(), w).cpu()
    row0, copies = [], []
    for m in range(2, 7):
        out = f(x[:m].contiguous(), w).cpu()
        row0.append(bool(torch.equal(out[0], one[0])))
        rep = f(x[:1].repeat(m, 1).contiguous(), w).cpu()
        copies.append((all(torch.equal(rep[i], one[0]) for i in range(m)), all(torch.equal(rep[i], rep[0]) for i in range(m))))
    print(f"{k}x{n}: row0==alone at m=2..6 {row0}  copies==alone {copies}", flush=True)
    fails += [r for r in row0 if not r] + [c for c in copies if not c[0]]
print("ALL ROW-INVARIANT" if not fails else f"{len(fails)} variant cases")
