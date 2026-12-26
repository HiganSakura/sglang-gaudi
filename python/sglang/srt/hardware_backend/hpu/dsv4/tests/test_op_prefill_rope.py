import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

torch.manual_seed(0)
rows, heads, W, ROWS = 20, 2, 128, 8
v = torch.randn(rows, heads, W, dtype=torch.bfloat16)
pos = torch.randint(0, ROWS, (rows,), dtype=torch.int32)
# A real rotary table holds cos/sin pairs of an angle, so the transform is a genuine
# rotation and its inverse (the sine negated) undoes it.  Random values are not
# unit-magnitude and make the "rotation" non-orthogonal, which is un-invertible.
angles = torch.randn(ROWS, 32)
tbl = torch.stack((torch.cos(angles), torch.sin(angles)), -1).reshape(ROWS, 64)

fwd = O.custom_deepseek_v41_prefill_rope_bf16_gaudi2(v, pos, tbl)
small = O.custom_deepseek_v41_rope_bf16_gaudi2(v, pos, tbl)
assert fwd.shape == v.shape and fwd.dtype == v.dtype
assert torch.equal(fwd, small), "the large-query variant is the same rotation"
print(f"prefill_rope OK: {(rows,heads,W)} matches the small-query rope exactly")

inv = O.custom_deepseek_v41_prefill_rope_inverse_bf16_gaudi2(v, pos, tbl)
small_inv = O.custom_deepseek_v41_rope_inverse_bf16_gaudi2(v, pos, tbl)
assert torch.equal(inv, small_inv)
print("   prefill_rope_inverse matches rope_inverse")

# inverse undoes forward up to the BF16 boundary
round_trip = O.custom_deepseek_v41_prefill_rope_inverse_bf16_gaudi2(fwd, pos, tbl)
err = (round_trip.float() - v.float()).abs().max()
assert err < 1e-1, f"inverse must approximately undo forward, max err {err}"
print(f"   inverse approximately undoes forward (max err {err:.4f}, BF16 rounding only)")

# forward and inverse are genuinely different transforms
assert not torch.equal(fwd, inv)
print("   forward and inverse differ, so the sign flip is real")
print("\nPREFILL ROPE TESTS PASSED")
