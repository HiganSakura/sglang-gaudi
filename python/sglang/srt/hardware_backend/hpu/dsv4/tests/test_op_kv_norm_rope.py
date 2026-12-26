"""kv_norm_rope_bf16: RMSNorm then rotary, with the BF16 boundary between them kept.

UNVERIFIED: written in a code-only round. Both components are individually verified, so the
open question is only whether the composition point matches - the source comment says the
BF16 boundary is preserved, which this reproduces.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

T, H, W, ROWS = 4, 2, 128, 8
torch.manual_seed(0)
value = torch.randn(T, H, W, dtype=torch.bfloat16)
weight = torch.randn(W, dtype=torch.bfloat16)
pos = torch.randint(0, ROWS, (T,), dtype=torch.int32)
angles = torch.randn(ROWS, 32)
tbl = torch.stack((torch.cos(angles), torch.sin(angles)), -1).reshape(ROWS, 64)
eps = 1e-6

got = O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(value, weight, pos, tbl, eps)
assert got.shape == value.shape and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"kv_norm_rope OK: {tuple(value.shape)} {got.dtype}")

# the composition the fallback states: norm, then rope, with the boundary between them
normed = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(value, weight, eps)
want = O.custom_deepseek_v41_rope_bf16_gaudi2(normed, pos, tbl)
assert torch.equal(got, want), f"must equal rope(norm(x)), diff {(got.float()-want.float()).abs().max()}"
print("   equals rope(attention_norm(x)) with the BF16 narrow kept")

# composing in FP32 must be DIFFERENT, which is what proves the boundary is preserved
# rather than coincidentally invisible
normed32 = (value.float() * torch.rsqrt(value.float().pow(2).mean(-1, keepdim=True) + eps)
            * weight.float())
w32 = O.custom_deepseek_v41_rope_bf16_gaudi2(normed32.to(torch.bfloat16), pos, tbl)
high = (value.float() * torch.rsqrt(value.float().pow(2).mean(-1, keepdim=True) + eps)
        * weight.float())
# rope applied to the un-narrowed norm: reimplement the rotation in FP32
# The table's width IS the rotated width: tbl is [rows, width] holding cos and sin interleaved, so
# `tbl.reshape(rows, -1, 2)` yields width/2 pairs.  Halving it again here made the phase 32-long
# against 16 pairs of real/imag.
width = tbl.shape[-1]
phase = tbl.reshape(ROWS, -1, 2).index_select(0, pos.long()).unsqueeze(1)
pairs = high[..., -width:].unflatten(-1, (-1, 2))
real, imag = pairs[..., 0], pairs[..., 1]
c, s_ = phase[..., 0], phase[..., 1]
rot = torch.stack((real * c - imag * s_, real * s_ + imag * c), -1)
fp32_rope = torch.cat((high[..., :-width], rot.flatten(-2)), -1)
assert not torch.equal(got.float(), fp32_rope), "the BF16 boundary must be observable"
print("   the BF16 narrow is observable: composing in FP32 gives a different result")

# the norm is live and the rope is live
assert not torch.equal(O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(
    value, weight * 2.0, pos, tbl, eps), got)
p2 = (pos + 1) % ROWS
assert not torch.equal(O.custom_deepseek_v41_kv_norm_rope_bf16_gaudi2(
    value, weight, p2, tbl, eps), got)
print("   both the norm weight and the positions are live")
print("\nKV NORM ROPE TESTS PASSED")
