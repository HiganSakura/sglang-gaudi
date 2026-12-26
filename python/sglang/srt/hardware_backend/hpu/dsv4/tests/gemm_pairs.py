"""Which bf16 GEMM shapes round differently when two per-row calls share a weight in one graph (32 rows)."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(17); R = 32
for K, N in ((5120, 64), (5120, 128), (5120, 512), (5120, 576), (5120, 1024), (5120, 1280), (5120, 1856), (1536, 2048), (512, 128), (1280, 512), (4096, 5120)):
    x = (torch.randn(R, K) * 2).to(torch.bfloat16).to(dev); w = (torch.randn(N, K) * 0.02).to(torch.bfloat16).to(dev)
    f1 = torch.compile(lambda a: torch.nn.functional.linear(a, w), backend="hpu_backend", dynamic=False)
    f2 = torch.compile(lambda a: torch.cat([torch.nn.functional.linear(a[0:1], w), torch.nn.functional.linear(a[1:2], w)]), backend="hpu_backend", dynamic=False)
    alone = torch.cat([f1(x[i:i+1].contiguous()).float().cpu() for i in range(R)])
    paired = torch.cat([f2(x[i:i+2].contiguous()).float().cpu() for i in range(0, R, 2)])
    bad = sum(1 for i in range(R) if not torch.equal(paired[i], alone[i]))
    print(f"K={K:5d} N={N:5d}: per-row pair differing rows {bad}/{R}", flush=True)
