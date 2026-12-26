"""mhc_gates_f32: two sigmoid paths plus a Sinkhorn-normalised 4x4 combination."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

N, C, eps, iters = 5, 4, 1e-6, 20
torch.manual_seed(0)
projection = torch.randn(N, 24, dtype=torch.float32)
rrms = torch.rand(N, 1, dtype=torch.float32) + 0.5
scale = torch.randn(3, dtype=torch.float32)
base = torch.randn(24, dtype=torch.float32)

gates = O.custom_deepseek_v41_mhc_gates_f32_gaudi2(projection, rrms, scale, base)
assert gates.shape == (N, 24) and gates.dtype == torch.float32, (gates.shape, gates.dtype)
print(f"mhc_gates OK: {(N, 24)} {gates.dtype}")

# verbatim reference, transcribed from the unfused branch
mixes = projection * rrms
pre = torch.sigmoid(mixes[:, :C] * scale[0] + base[:C]) + eps
post = torch.sigmoid(mixes[:, C:2*C] * scale[1] + base[C:2*C]) * 2.0
comb = torch.softmax(mixes[:, 2*C:].reshape(-1, C, C) * scale[2]
                     + base[2*C:].reshape(1, C, C), -1) + eps
comb = comb / (comb.sum(-2, keepdim=True) + eps)
for _ in range(iters - 1):
    comb = comb / (comb.sum(-1, keepdim=True) + eps)
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
want = torch.cat((pre, post, comb.reshape(-1, C*C)), 1)
assert torch.equal(gates, want), f"mismatch {(gates-want).abs().max()}"
print("   matches the unfused branch verbatim, including the Sinkhorn ordering")

# the caller's split must land where the reference puts the three parts
g_pre, g_post = gates[:, :C], gates[:, C:2*C]
g_comb = gates[:, 2*C:].reshape(-1, C, C)
assert torch.equal(g_pre, pre) and torch.equal(g_post, post) and torch.equal(g_comb, comb)
print("   splitting at 0, 4 and 8 recovers pre, post and comb")

# post is doubled and pre is not -- that asymmetry is a real contract
raw_post = torch.sigmoid(mixes[:, C:2*C] * scale[1] + base[C:2*C])
assert torch.allclose(g_post, raw_post * 2.0, atol=0), "post must be exactly doubled"
assert torch.allclose(g_pre, torch.sigmoid(mixes[:, :C] * scale[0] + base[:C]) + eps, atol=0)
print("   post is doubled and pre is not; eps is added after the sigmoid")

# the Sinkhorn result must be column-normalised (the loop ends on a column step)
col = g_comb.sum(-2)
assert torch.allclose(col, torch.ones_like(col), atol=1e-4), f"columns must sum to 1, got {col[0]}"
print("   the Sinkhorn loop ends on a column normalisation, so columns sum to 1")

# inputs are live
assert not torch.equal(O.custom_deepseek_v41_mhc_gates_f32_gaudi2(projection * 2, rrms, scale, base), gates)
print("   projection is live")
print("\nMHC GATES TESTS PASSED")
