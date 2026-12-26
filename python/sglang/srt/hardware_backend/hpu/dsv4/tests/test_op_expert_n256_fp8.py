"""expert_n256_fp8: the same N256 decode as the BF16 op, encoded to E4M3.

UNVERIFIED: written in a code-only round. Both halves are verified - the N256 decode and the
E4M3 encoder - so the claim is that the op is their composition and that no scale is applied,
which is what the consumer expects.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _e4m3_decode
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K, N = 3, 1, 128, 256
rng = np.random.default_rng(13)

def forward(codes):
    g = K // 32
    words = np.zeros((codes.shape[0], BLOCKS, K * 8), dtype=np.uint16)
    for b in range(BLOCKS):
        for t in range(2):
            for r in range(128):
                row = b * 256 + t * 128 + r; bi = t * 128 + r
                for gi in range(g):
                    e = gi * 256 + bi // 2; v = codes[:, row, gi].astype(np.uint16)
                    words[:, b, e] = ((words[:, b, e] & 0xFF00) | v) if bi % 2 == 0 else ((words[:, b, e] & 0x00FF) | (v << 8))
    return torch.from_numpy(words.view(np.int16))

q16 = torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, K * 64), dtype=np.int16))
# E8M0 codes are `2**(code-127)`.  The first version used 120..135, i.e. scales from 2**-7 to
# 2**8, so the decoded weights reached the hundreds and E4M3 - which saturates at 448 - clipped
# them.  Real per-group scales sit near 127, so the test now uses a realistic band and the
# round-trip is bounded by E4M3 precision rather than by saturation.
s16 = forward(rng.integers(125, 130, (E, N, K // 32), dtype=np.uint8))
lut = torch.zeros(128, dtype=torch.bfloat16)
ids = torch.arange(E, dtype=torch.int32).reshape(1, E)

fp8 = O.custom_deepseek_v41_expert_n256_fp8_gaudi2(ids, q16, s16, lut, True)
bf16 = O.custom_deepseek_v41_expert_n256_bf16_gaudi2(ids, q16, s16, lut, True)
assert fp8.dtype == torch.float8_e4m3fn, fp8.dtype
assert fp8.shape == bf16.shape, (fp8.shape, bf16.shape)
print(f"expert_n256_fp8 OK: {tuple(fp8.shape)} {fp8.dtype}, same geometry as the bf16 form")

# it is the same decode, encoded: decoding the fp8 recovers the bf16 values approximately
back = _e4m3_decode(fp8.view(torch.uint8))
err = (back.float() - bf16.float()).abs().max()
assert err < 8.0, f"the fp8 form must be the bf16 form re-encoded, got error {err}"
print(f"   decoding it recovers the bf16 weights to {err:.4f}, so the decode is shared")

# NO scale is applied: the values are the raw E4M3 encoding of the weight, so the maximum
# magnitude stays inside the E4M3 range rather than being normalised
assert back.abs().max() <= 448.0 + 1e-3, "E4M3 saturates at 448"
assert back.abs().max() > 1.0, "an unscaled weight should use a wide range, not be normalised to ~1"
print(f"   no scale applied: max magnitude {back.abs().max():.2f}, inside E4M3's 448 but not normalised")

# ids still gather: a permuted selection gives permuted output
perm = torch.tensor([2, 0, 1], dtype=torch.int32).reshape(1, E)
sel = O.custom_deepseek_v41_expert_n256_fp8_gaudi2(perm, q16, s16, lut, True)
assert torch.equal(sel[0], fp8[2]) and torch.equal(sel[1], fp8[0])
print("   ids gather the right experts")
print("\nEXPERT N256 FP8 TESTS PASSED")
