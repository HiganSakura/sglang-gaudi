"""control_gemv_rrms_bf16: 24 projection rows plus the reciprocal RMS at row 24.

UNVERIFIED: written in a code-only round. The layout is read from the kernel's two stores, so the
open question is the transposition of weight rather than the arrangement of the output.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

K, T, ROWS = 20480, 3, 24
torch.manual_seed(0)
x = torch.randn(K, T, dtype=torch.bfloat16)
w = torch.randn(K, ROWS, dtype=torch.bfloat16)
eps = 1e-6

out = O.custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2(x, w, eps)
assert out.shape == (25, T) and out.dtype == torch.float32, (out.shape, out.dtype)
print(f"control_gemv_rrms OK: {(K,T)} -> {(25,T)} {out.dtype}; 24 projection rows + 1 rrms row")

# rows 0..23 are the projection, weight transposed relative to F.linear
want_proj = (w.float().T @ x.float())
assert torch.allclose(out[:24], want_proj, atol=1e-4), \
    f"projection mismatch {(out[:24]-want_proj).abs().max()}"
print("   rows 0..23 equal weight.T @ input, so the weight is [K, 24] not [24, K]")

# row 24 is the reciprocal RMS over the 20480-wide row
# Row 24 is positive_rsqrt(mean_square + epsilon) per TOKEN: the mean is over K, the 20480 rows of
# input.  `mean(-1)` averaged over the three tokens instead, giving a [20480] expectation against a
# [3] result.
want_rrms = torch.rsqrt(x.float().pow(2).mean(0) + eps)
assert torch.allclose(out[24], want_rrms, atol=1e-6), \
    f"rrms mismatch {(out[24]-want_rrms).abs().max()}"
print("    row 24 equals rsqrt(mean(x^2) + eps), the reciprocal RMS")

# the two halves are independent: scaling the weight must not move the norm
x2 = x.clone(); x2[0] = x2[0]
w2 = w * 2.0
out2 = O.custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2(x2, w2, eps)
assert not torch.equal(out2[:24], out[:24]), "the weight must affect the projection"
assert torch.allclose(out2[24], out[24], atol=1e-6), "the weight must NOT affect the norm"
print("   scaling the weight moves the projection and leaves the norm untouched")

# epsilon is live in the norm only
out3 = O.custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2(x, w, 10.0)
assert not torch.allclose(out3[24], out[24]), "epsilon must participate in the norm"
assert torch.equal(out3[:24], out[:24]), "epsilon must not affect the projection"
print("   epsilon changes the norm row and nothing else")
print("\nCONTROL GEMV RRMS TESTS PASSED")
