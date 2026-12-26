"""route_pack: scatter routes into sorted order, derived from the TPC kernel.

UNVERIFIED: written in a code-only round. The contract comes from the kernel source
(kernels/deepseek_v41_route_pack_gaudi2.c) and the host glue, not from a Python fallback, so the
open question is transcription rather than interpretation.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

ROUTES, H = 12, 256            # routes must be a multiple of 6; tokens = ROUTES // 6
BATCH = ROUTES // 6
torch.manual_seed(0)
x = torch.randint(0, 256, (H, BATCH), dtype=torch.uint8)
sx = torch.rand(1, BATCH, dtype=torch.float32)
ids = torch.randint(0, 64, (ROUTES, 1), dtype=torch.int32)
route = torch.rand(ROUTES, 1, dtype=torch.float32)
inverse = torch.randperm(ROUTES, dtype=torch.int32)

packed, scales, experts, weights = O.custom_deepseek_v41_route_pack_gaudi2(x, sx, ids, route, inverse)
assert packed.shape == (H, 1, ROUTES) and packed.dtype == torch.uint8, packed.shape
assert scales.shape == (1, 1, ROUTES) and scales.dtype == torch.float32, scales.shape
assert experts.shape == (ROUTES, 1, 1) and experts.dtype == torch.int32, experts.shape
assert weights.shape == (1, ROUTES, 1) and weights.dtype == torch.float32, weights.shape
print(f"route_pack OK: {ROUTES} routes, hidden {H}; four outputs with the glue's declared shapes")

# the kernel, transcribed directly
want_packed = torch.zeros_like(packed)
want_scales = torch.zeros_like(scales)
want_experts = torch.zeros_like(experts)
want_weights = torch.zeros_like(weights)
for original in range(ROUTES):
    dest = int(inverse[original])
    token = original // 6
    want_experts[dest, 0, 0] = ids[original, 0]
    want_scales[0, 0, dest] = sx[0, token]
    want_weights[0, dest, 0] = route[original, 0]
    want_packed[:, 0, dest] = x[:, token]
assert torch.equal(packed, want_packed), "packed must be the scattered activation column"
assert torch.equal(scales, want_scales), "scales must be scattered by token"
assert torch.equal(experts, want_experts), "experts must be scattered"
assert torch.equal(weights, want_weights), "weights must be scattered"
print("   matches the transcribed kernel loop exactly")

# inverse is a permutation, so every destination is filled and nothing is left zero
assert torch.count_nonzero(experts) > 0
assert torch.equal(experts.reshape(-1).sort().values, ids.reshape(-1).sort().values)
print("   every destination is written: the expert multiset is preserved")

# token = original // 6 is observable: routes 0..5 share token 0's scale and activation
first_six = [int(inverse[i]) for i in range(6)]
assert all(torch.equal(packed[:, 0, d], x[:, 0]) for d in first_six), "routes 0-5 share token 0"
assert all(scales[0, 0, d] == sx[0, 0] for d in first_six)
print("   routes 0-5 share token 0's activation and scale, confirming the //6 grouping")

raise SystemExit(0)
