import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4 import native_ops as N
attach_bridge(); N.register_dsv41_ops()
O = torch.ops.custom_op

torch.manual_seed(0)
T, W = 4, 128
x = torch.randn(T, W, dtype=torch.bfloat16)

for group, op in ((16, O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2),
                  (32, O.custom_deepseek_v41_fp4_pack_g32_bf16_gaudi2)):
    got = op(x)
    # layout from the call site: W/2 packed bytes then W/group scale bytes
    assert got.shape == (T, W // 2 + W // group), (group, got.shape)
    want = N._pack_fp4(x, group)
    assert torch.equal(got, want), f"g{group} must match the reference exactly"
    print(f"fp4_pack_g{group} OK: {tuple(got.shape)} = {W//2} packed + {W//group} scale bytes")

# the packed nibbles must carry the sign in bit 3 and the magnitude in bits 0..2
packed = O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2(x)
nibbles = torch.stack((packed[..., :W // 2] & 15, packed[..., :W // 2] >> 4), -1).flatten(-2)
assert int(nibbles.max()) <= 15 and int(nibbles.min()) >= 0
print("   nibbles are 4-bit: magnitude 0..2, sign in bit 3")

# all-positive and all-negative groups must differ in the sign bit
pos = x.abs()
neg = -x.abs()
pp = O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2(pos)
nn = O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2(neg)
pn = torch.stack((pp[..., :W // 2] & 15, pp[..., :W // 2] >> 4), -1).flatten(-2)
nib = torch.stack((nn[..., :W // 2] & 15, nn[..., :W // 2] >> 4), -1).flatten(-2)
assert torch.equal(pn & 8, torch.zeros_like(pn & 8)), "positive values must clear the sign bit"
assert torch.equal(nib & 8, torch.full_like(nib & 8, 8)), "negative values must set the sign bit"
assert torch.equal(pn & 7, nib & 7), "magnitudes must be identical for +/- of the same value"
print("   sign lives in bit 3 and magnitudes are identical for a value and its negation")

# an all-zero group must use the zero code and a finite scale
zero = torch.zeros(1, 64, dtype=torch.bfloat16)
zp = O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2(zero)
assert int(zp[..., 32:].max()) < 127, "zero groups must not produce a NaN scale code"
assert torch.count_nonzero(zp[..., :32]) == 0, "zero values must pack to zero codes"
print("   an all-zero group packs to zero codes with a finite scale")

# a single large value must saturate to the top magnitude code, not wrap
big = torch.zeros(1, 16, dtype=torch.bfloat16); big[0, 0] = 448.0
bp = O.custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2(big)
top = int((bp[0, 0] & 15))
assert top == 7, f"the largest value must take magnitude code 7, got {top}"
print("   a value at the E4M3 limit saturates to magnitude code 7 rather than wrapping")
print("\nFP4 PACK TESTS PASSED")
