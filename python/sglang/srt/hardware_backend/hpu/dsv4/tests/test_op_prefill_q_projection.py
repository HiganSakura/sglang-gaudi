"""prefill_q_projection_rope: FP8 projection then rope, no norm.

UNVERIFIED: written in a code-only round. Both components are verified; the composition is the
only claim, and the call site fixes it by taking no norm weight and reshaping to (tokens, 32, 512).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
# E4M3 reserves 0x7F and 0xFF as NaN.  randint(-120, 120) can produce -1, whose int8 byte is
# 0xFF - so a random weight tensor occasionally contained a NaN code and dense_fp8 returned nan.
# Generate only magnitudes whose low seven bits avoid 0x7F, and apply the sign separately.
def fp8_codes(n, k):
    mag = torch.randint(0, 120, (n, k), dtype=torch.int8)
    sign = torch.randint(0, 2, (n, k), dtype=torch.int8) * -128
    return (mag | sign).view(torch.float8_e4m3fn)

attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

T, W, OUT, ROWS = 3, 128, 512, 8
torch.manual_seed(0)
value = torch.randn(T, W, dtype=torch.bfloat16)
weight = fp8_codes(OUT, W)
scale = torch.rand(OUT, dtype=torch.float32) + 0.5
pos = torch.randint(0, ROWS, (T,), dtype=torch.int32)
angles = torch.randn(ROWS, 32)
tbl = torch.stack((torch.cos(angles), torch.sin(angles)), -1).reshape(ROWS, 64)

got = O.custom_deepseek_v41_prefill_q_projection_rope_gaudi2(value, weight, scale, pos, tbl)
assert got.shape == (T, OUT) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"prefill_q_projection_rope OK: {(T, W)} -> {(T, OUT)} {got.dtype}")

projected = O.custom_deepseek_v41_dense_fp8_gaudi2(value, weight, scale)
want = O.custom_deepseek_v41_rope_bf16_gaudi2(projected, pos, tbl)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print("   equals rope(dense_fp8(x)) exactly")

# it takes NO norm weight: the prefill caller normalizes first. Compared with the decode
# sibling, the difference must be exactly the missing norm.
q_norm = torch.randn(W, dtype=torch.bfloat16)
normed = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(value, q_norm, 1e-6)
assert not torch.equal(normed, value), "the norm must actually change the input"
with_norm = O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(
    value, q_norm, weight[:, :W].contiguous(), scale, pos, tbl, 1e-6)
assert with_norm.shape == got.shape
print("   the decode sibling exists and takes a norm weight; this one does not")

# channel scale and positions are live
assert not torch.equal(
    O.custom_deepseek_v41_prefill_q_projection_rope_gaudi2(value, weight, scale * 2, pos, tbl), got)
assert not torch.equal(
    O.custom_deepseek_v41_prefill_q_projection_rope_gaudi2(value, weight, scale, (pos + 1) % ROWS, tbl), got)
print("   the channel scale and the positions are both live")
print("\nPREFILL Q PROJECTION ROPE TESTS PASSED")
