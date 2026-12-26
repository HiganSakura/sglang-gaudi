"""TP2 bridge fused all-reduce + residual + RMS norm, two ranks: copies of one row at 1-4 rows against one row."""
import os, sys
sys.path.insert(0, "/opt/sglang/csrc/hpu/tp2_bridge")
import bench_tp2_fused_ar_norm as B  # pins the rank's module at import
import torch, torch.distributed as dist
sys.path.insert(0, "/opt/sglang/python")
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
dist.init_process_group("hccl")
rank = dist.get_rank()
w = torch.ones(128, dtype=torch.bfloat16, device="hpu"); dist.all_reduce(w); torch.hpu.synchronize()
bridge = B._load_bridge(B.Path("/data/tp2-bridge-build/tp2_fused_ar_norm_bridge.so"))
backend = dist.group.WORLD._get_backend(torch.device("hpu"))
H = 5120
g = torch.Generator().manual_seed(1)
part_row = (torch.randn(1, H, generator=g) * (1 + rank)).to(torch.bfloat16)
res_row = (torch.randn(1, H, generator=g) * 4).to(torch.bfloat16)
weight = (torch.rand(H, generator=g) + 0.5).to(torch.bfloat16).to("hpu")
m = int(os.environ["ROWS"])
partial = part_row.repeat(m, 1).to("hpu").contiguous()
residual = res_row.repeat(m, 1).to("hpu").contiguous()
outputs = B._allocate_outputs((m, H), 1)
normalized, residual_out = B._run_direct_chain(bridge, backend, partial, residual, weight, outputs, 1e-6)
torch.hpu.synchronize()
torch.save((normalized.cpu(), residual_out.cpu()), f"/data/dsv41-1017/tp2rows_m{m}_r{rank}.pt")
dist.destroy_process_group()
