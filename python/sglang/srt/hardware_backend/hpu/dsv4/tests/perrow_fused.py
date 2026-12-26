"""The served per-row q/kv projection form: one F.linear on the fused [1280+576, 5120] bf16 weight per row, two rows
as two per-row calls in ONE compiled graph vs the same row alone (32 rows), plus the compressor's fp32 projections."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(13); R = 32
x = (torch.randn(R, 5120) * 2).to(torch.bfloat16).to(dev)
fused = (torch.randn(1280 + 576, 5120) * 0.02).to(torch.bfloat16).to(dev)
wkv32 = (torch.randn(512, 5120) * 0.02).to(dev); wgate32 = (torch.randn(1, 5120) * 0.02).to(dev)
fusedc = torch.cat([wkv32, wgate32], 0).contiguous()
def one(xr): return torch.nn.functional.linear(xr, fused)
def two(x2): return torch.cat([torch.nn.functional.linear(x2[0:1], fused), torch.nn.functional.linear(x2[1:2], fused)])
def c_one(xr): return torch.nn.functional.linear(xr.float(), fusedc)
def c_two(x2): return torch.cat([torch.nn.functional.linear(x2[0:1].float(), fusedc), torch.nn.functional.linear(x2[1:2].float(), fusedc)])
for name, f1, f2 in (("fused qkv linear 5120->1856 bf16", one, two), ("compressor fused fp32 5120->513", c_one, c_two)):
    c1 = torch.compile(f1, backend="hpu_backend", dynamic=False); c2 = torch.compile(f2, backend="hpu_backend", dynamic=False)
    alone = torch.cat([c1(x[i:i+1].contiguous()).float().cpu() for i in range(R)])
    paired = torch.cat([c2(x[i:i+2].contiguous()).float().cpu() for i in range(0, R, 2)])
    bad = [i for i in range(R) if not torch.equal(paired[i], alone[i])]
    print(f"{name:36s} rows differing (two per-row calls in one graph vs alone): {len(bad)}/{R} max {float((paired - alone).abs().max()):.3g}", flush=True)
