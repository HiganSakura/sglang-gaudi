"""q_norm_projection_rope: norm, FP8 projection with channel scale, then rope.

UNVERIFIED: written in a code-only round. All three components are verified individually; the
open question is only the composition order, which the op's name and the caller's immediate
reshape to (-1, heads, 512) both support.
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

T, QW, W, ROWS = 3, 512, 128, 8
torch.manual_seed(0)
value = torch.randn(T, QW, dtype=torch.bfloat16)
q_norm = torch.randn(QW, dtype=torch.bfloat16)
wq_b = fp8_codes(W, QW)
scale = torch.rand(W, dtype=torch.float32) + 0.5
pos = torch.randint(0, ROWS, (T,), dtype=torch.int32)
angles = torch.randn(ROWS, 32)
tbl = torch.stack((torch.cos(angles), torch.sin(angles)), -1).reshape(ROWS, 64)
eps = 1e-6

got = O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(value, q_norm, wq_b, scale, pos, tbl, eps)
assert got.shape == (T, W) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"q_norm_projection_rope OK: {(T, QW)} -> {(T, W)} {got.dtype}")

# the composition, spelled out
normed = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(value, q_norm, eps)
projected = O.custom_deepseek_v41_dense_fp8_gaudi2(normed, wq_b, scale)
want = O.custom_deepseek_v41_rope_bf16_gaudi2(projected, pos, tbl)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print("   equals rope(dense_fp8(attention_norm(x))) exactly")

# the order matters: projecting before the norm must differ
alt = O.custom_deepseek_v41_dense_fp8_gaudi2(value, wq_b, scale)
alt = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(alt, q_norm[:W], eps)
assert alt.shape != got.shape or not torch.equal(alt, got), "the order must be observable"
print("   the order is observable: norm-then-project differs from project-then-norm")

# each input is live
for name, kwargs in (
    ("q_norm", dict(q_norm_weight=q_norm * 2)),
    ("positions", dict(positions=(pos + 1) % ROWS)),
):
    args = dict(value=value, q_norm_weight=q_norm, wq_b_weight=wq_b, wq_b_channel_scale=scale,
                positions=pos, phase=tbl, epsilon=eps)
    args.update(kwargs)
    other = O.custom_deepseek_v41_q_norm_projection_rope_gaudi2(**args)
    assert not torch.equal(other, got), f"{name} must be live"
print("   the norm weight and the positions are both live")
print("\nQ NORM PROJECTION ROPE TESTS PASSED")
