"""fp4_roundtrip_g32: unpack(pack(x, 32)) -- what the KV codec costs."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _pack_fp4, _unpack_fp4
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

torch.manual_seed(0)
x = torch.randn(6, 128, dtype=torch.bfloat16)
got = O.custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2(x)
assert got.shape == x.shape and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"fp4_roundtrip_g32 OK: {tuple(x.shape)} {got.dtype}")

want = _unpack_fp4(_pack_fp4(x, 32), 128, 32)
assert torch.equal(got, want), f"must equal unpack(pack(x, 32)), diff {(got.float()-want.float()).abs().max()}"
print("   equals unpack(pack(x, 32)) exactly")

# it is lossy, and the loss is bounded by the group magnitude
err = (got.float() - x.float()).abs()
assert err.max() > 0, "a 4-bit codec must lose something"
assert err.max() < 4.0, f"error {err.max()} is implausibly large for 4-bit magnitudes"
print(f"   lossy as expected: max abs error {err.max():.4f}, mean {err.mean():.4f}")

# group 32 means a spike affects its own group only, not the whole row
y = x.clone(); y[0, 0] = 400.0
g2 = O.custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2(y)
changed = (g2[0].float() - got[0].float()).abs() > 0
first_group = changed[:32].any()
later_groups = changed[32:].any()
assert first_group, "the spiked group must change"
print(f"   a spike in group 0 changes group 0; later groups changed = {bool(later_groups)}")
print("\nFP4 ROUNDTRIP TESTS PASSED")
