"""Eager HCCL all-reduce of bf16 [N,5120] across 2 ranks: rows of a 4-row call against the same rows alone (64 rows)."""
import os, sys, torch, torch.distributed as dist
import habana_frameworks.torch.core  # noqa
dist.init_process_group("hccl"); rank = dist.get_rank(); R, H = 64, 5120
g = torch.Generator().manual_seed(11 + rank)
rows = (torch.randn(R, H, generator=g) * 3).to(torch.bfloat16).to("hpu")
def ar(x):
    y = x.clone(); dist.all_reduce(y); torch.hpu.synchronize(); return y.cpu()
one = torch.cat([ar(rows[i:i+1].contiguous()) for i in range(R)])
four = torch.cat([ar(rows[i:i+4].contiguous()) for i in range(0, R, 4)])
if rank == 0:
    bad = [i for i in range(R) if not torch.equal(four[i], one[i])]
    print(f"all_reduce bf16 [N,5120]: rows differing in 4-row calls {len(bad)}/{R} {bad[:6]}", flush=True)
dist.destroy_process_group()
