"""expert_n256_bf16: dequantize N256-packed experts to BF16 [E, K, N].

The scale plane is built from KNOWN VALID E8M0 codes with the forward transform of
restore_n256_scale_u8, rather than from random int16.  Random bits hit code 255 (a
legitimate NaN) with probability ~1/512 per entry, which over thousands of entries is
near-certain, and the validator correctly refuses it - that is what made three earlier
attempts look like a transform bug.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import restore_n256_mxfp4_u8, restore_n256_scale_u8
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import dequantize_mxfp4
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K = 3, 2, 128
# The two N256 planes have different widths: q16 is K*64 int16 per block (nibbles, two
# N128 halves packed together) and the scale plane is K*8 (one byte per 32 K elements per
# row).  Using one width for both is what the first attempt got wrong.
QSTREAM = K * 64
SSTREAM = K * 8
G = K // 32                        # scale groups per row
N = BLOCKS * 256


def forward_codes(codes):
    """Inverse of restore_n256_scale_u8: place codes at bytes 0..255 of each 512-byte chunk."""
    words = np.zeros((codes.shape[0], BLOCKS, K * 8), dtype=np.uint16)
    for b in range(BLOCKS):
        for t in range(2):
            for r in range(128):
                row = b * 256 + t * 128 + r
                bi = t * 128 + r
                for g in range(G):
                    elem = g * 256 + bi // 2
                    v = codes[:, row, g].astype(np.uint16)
                    if bi % 2 == 0:
                        words[:, b, elem] = (words[:, b, elem] & 0xFF00) | v
                    else:
                        words[:, b, elem] = (words[:, b, elem] & 0x00FF) | (v << 8)
    return torch.from_numpy(words.view(np.int16))


rng = np.random.default_rng(5)
q16 = torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, QSTREAM), dtype=np.int16))
# Real E8M0 codes cluster near 127 (scale near 1).  A full [2,254) spread gives scales up
# to 2^127, which overflows FP32 on multiply - the code range is a property of the data,
# not of the decoder.
codes = rng.integers(120, 135, (E, N, G), dtype=np.uint8)
s16 = forward_codes(codes)
lut = torch.zeros(128, dtype=torch.bfloat16)
ids = torch.arange(E, dtype=torch.int32).reshape(1, E)

out = O.custom_deepseek_v41_expert_n256_bf16_gaudi2(ids, q16, s16, lut, True)
assert out.shape == (E, K, N), f"expected {(E, K, N)}, got {tuple(out.shape)}"
assert out.dtype == torch.bfloat16
assert torch.isfinite(out.float()).all()
print(f"expert_n256_bf16 OK: {(E, K, N)} = [experts, K, N], {out.dtype}, all finite")

# the scale plane really is the code plane the op consumes
assert np.array_equal(restore_n256_scale_u8(s16).cpu().numpy(), codes), "forward transform must round-trip"
print("   scale plane round-trips to the E8M0 codes fed to the op")

# cross-check against the composition of the two ported layout inverses
packed = restore_n256_mxfp4_u8(q16).cpu().numpy()
dec = dequantize_mxfp4(packed, codes)
want = torch.from_numpy(np.ascontiguousarray(dec)).to(torch.bfloat16).transpose(1, 2).contiguous()
assert torch.equal(out, want), f"mismatch {(out.float()-want.float()).abs().max()}"
print("   matches dequantize_mxfp4 over the restored layout, transposed to [K, N]")

# ids select which block is decoded
sel = torch.tensor([2, 0, 2], dtype=torch.int32).reshape(1, 3)
out_sel = O.custom_deepseek_v41_expert_n256_bf16_gaudi2(sel, q16, s16, lut, True)
assert torch.equal(out_sel[0], out[2]) and torch.equal(out_sel[1], out[0])
print("   ids gather the right blocks")

# an E8M0 code of 255 must be refused rather than decoded as a NaN scale
bad_codes = codes.copy(); bad_codes[0, 0, 0] = 255
try:
    O.custom_deepseek_v41_expert_n256_bf16_gaudi2(ids, q16, forward_codes(bad_codes), lut, True)
    raise AssertionError("code 255 must be refused")
except ValueError:
    pass
print("   a scale code of 255 (NaN) is refused rather than propagated")
print("\nEXPERT N256 TESTS PASSED")
