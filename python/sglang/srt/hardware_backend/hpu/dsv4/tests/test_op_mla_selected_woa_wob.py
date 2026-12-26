"""mla_selected_woa_wob: attention over a fixed 512-row selection, then WoA, inverse rope, WoB.

UNVERIFIED: written in a code-only round. Every stage is verified separately and the one fact
taken from the source is `selected.sizes() == {1, 512}`; the open risk is the order of the
inverse rotation relative to the two projections.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, H, W, SWA, M, OFF, ROWS = 2, 2, 16, 640, 3, 128, 8
OUT_A, OUT_B = 32, 24
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
swa = torch.randn(SWA, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
# mla_selected_woa_wob takes a SHARED selection, [1, 512] - its own guard says so.  The reference
# call to packed_attention takes one row per query, [B, 512].  They are different contracts and the
# first version of this fixture tried to satisfy both with one tensor.
# Index into the 512-row SELECTED PREFIX, not into swa: the op slices 512 rows out of swa at OFF
# and indexes that slice.  randint(-1, SWA, ...) reached 639 and overran it.
selected = torch.randint(-1, 512, (1, 512), dtype=torch.int32)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)
done = torch.zeros(1, dtype=torch.int32)
# E4M3 reserves 0x7F and 0xFF as NaN.  randint(-120, 120) can produce -1, whose int8 byte is 0xFF,
# so the reference accumulated a NaN and every comparison read "mismatch nan".
def _fp8_codes(n, k):
    mag = torch.randint(0, 120, (n, k), dtype=torch.int8)
    sign = torch.randint(0, 2, (n, k), dtype=torch.int8) * -128
    return (mag | sign).view(torch.float8_e4m3fn)

wa = _fp8_codes(OUT_A, W)
wb = _fp8_codes(OUT_B, OUT_A)
sa = torch.rand(OUT_A, dtype=torch.float32) + 0.5
sb = torch.rand(OUT_B, dtype=torch.float32) + 0.5
pos = torch.randint(0, ROWS, (B,), dtype=torch.int32)
angles = torch.randn(ROWS, OUT_A // 2)
phase = torch.stack((torch.cos(angles), torch.sin(angles)), -1).reshape(ROWS, OUT_A)

got = O.custom_deepseek_v41_mla_selected_woa_wob_fp8_roundtrip_gaudi2(
    q, swa, main, selected, sink, scale, done, done, OFF, M, wa, sa, pos, phase, wb, sb)
assert got.shape == (B, H, OUT_B) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"mla_selected_woa_wob OK: {(B,H,W)} -> {(B,H,OUT_B)} {got.dtype}")

# the chain, spelled out: attention -> WoA -> inverse rope -> WoB
lengths = torch.full((B,), 512, dtype=torch.int32)
attn = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, swa[OFF:OFF + 512], main[:M], selected.repeat(B, 1).contiguous(), sink, scale, lengths)
woa = O.custom_deepseek_v41_dense_fp8_gaudi2(attn, wa, sa)
rot = O.custom_deepseek_v41_rope_inverse_bf16_gaudi2(woa, pos, phase)
want = O.custom_deepseek_v41_dense_fp8_gaudi2(rot, wb, sb)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print("   equals dense_fp8(rope_inverse(dense_fp8(attention))) exactly")

# selected must be exactly [1, 512] - that is the fact the schema withheld
try:
    O.custom_deepseek_v41_mla_selected_woa_wob_fp8_roundtrip_gaudi2(
        q, swa, main, torch.zeros(1, 256, dtype=torch.int32), sink, scale, done, done,
        OFF, M, wa, sa, pos, phase, wb, sb)
    raise AssertionError("a [1,256] selection must be refused")
except ValueError as e:
    assert "[1, 512]" in str(e)
print("   a [1,256] selection is refused, so the 512 length is enforced rather than incidental")

# the rotation really is inverse: the forward op must differ
fwd = O.custom_deepseek_v41_rope_bf16_gaudi2(woa, pos, phase)
assert not torch.equal(fwd, rot), "inverse=True must differ from the forward rotation"
print("   the rotation is the inverse form, not the forward one")
raise SystemExit(0)
