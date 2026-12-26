"""engram_update row invariance (mask is [N]), plus final_rms_norm / final_collapse_rms_norm in batches of distinct rows."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4 import math as M
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(2); H, C = 5120, 4
w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
qw, kw = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev), (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
eng = torch.compile(lambda r, kv, m: M.engram_update(r, kv, qw, kw, m), backend="hpu_backend", dynamic=False)
res = (torch.randn(16, C, H) * 3).to(torch.bfloat16).to(dev); kv = (torch.randn(16, C * H + H) * 3).to(torch.bfloat16).to(dev)
mask = torch.ones(16, dtype=torch.bool, device=dev)
e1 = torch.cat([eng(res[i:i+1], kv[i:i+1], mask[i:i+1]).cpu() for i in range(16)])
for m in (2, 4, 8):
    em = torch.cat([eng(res[i:i+m].contiguous(), kv[i:i+m].contiguous(), mask[i:i+m].contiguous()).cpu() for i in range(0, 16, m)])
    print(f"engram_update {m}-row batches: rows equal to alone {sum(torch.equal(em[i], e1[i]) for i in range(16))}/16", flush=True)
fin = torch.compile(lambda r: M.final_rms_norm(r, w, 1e-6), backend="hpu_backend", dynamic=False)
col = torch.compile(lambda r, p: M.final_collapse_rms_norm(r, p, w, 1e-6), backend="hpu_backend", dynamic=False)
x = (torch.randn(16, H) * 3).to(torch.bfloat16).to(dev); pre = torch.rand(16, C, device=dev)
try:
    f1 = torch.cat([fin(x[i:i+1]).cpu() for i in range(16)])
    f4 = torch.cat([fin(x[i:i+4].contiguous()).cpu() for i in range(0, 16, 4)])
    print(f"final_rms_norm 4-row batches: rows equal to alone {sum(torch.equal(f4[i], f1[i]) for i in range(16))}/16", flush=True)
except Exception as e:
    print("final_rms_norm ERR", repr(e)[:200])
c1 = torch.cat([col(res[i:i+1], pre[i:i+1]).cpu() for i in range(16)])
c4 = torch.cat([col(res[i:i+4].contiguous(), pre[i:i+4].contiguous()).cpu() for i in range(0, 16, 4)])
print(f"final_collapse_rms_norm 4-row batches: rows equal to alone {sum(torch.equal(c4[i], c1[i]) for i in range(16))}/16", flush=True)
