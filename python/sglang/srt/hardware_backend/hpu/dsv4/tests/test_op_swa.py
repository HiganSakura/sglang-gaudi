"""SWA KV codec and its write variants.

UNVERIFIED: written in a code-only round. The pack is transcribed from _pack_swa_torch and
uses the already-verified E4M3 helpers, so the open questions are the row width (width + width/32)
and the decoded mirror being the unpacking of the write rather than a second encode.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import (
    register_dsv41_ops, _pack_swa, _unpack_swa)
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

W, ROWS, SLOTS = 512, 16, 4
torch.manual_seed(0)
value = torch.randn(SLOTS, W, dtype=torch.bfloat16)
pos = torch.tensor([1, 3, 5, 7], dtype=torch.int32)

packed = O.custom_deepseek_v41_swa_pack_bf16_gaudi2(value)
assert packed.shape == (SLOTS, W + W // 32), packed.shape
assert packed.dtype == torch.uint8
print(f"swa_pack OK: {(SLOTS, W)} -> {(SLOTS, W + W//32)} (width + width/32 bytes)")

# matches the transcribed codec
assert torch.equal(packed, _pack_swa(value)), "must equal the transcribed pack"
print("   equals the transcribed _pack_swa")

# round trip: unpacking is close to the original, and the error is bounded by the group scale
back = _unpack_swa(packed, W)
err = (back.float() - value.float()).abs().max()
assert err > 0 and err < 1.0, f"E4M3 group-32 error {err} is implausible"
print(f"   round trip error {err:.4f}, consistent with 8-bit payload at group 32")

# the sign survives, including on a negative value
neg = -value.abs()
pn = O.custom_deepseek_v41_swa_pack_bf16_gaudi2(neg)
# Compare only the PAYLOAD bytes: a packed row is width + width/32, and the trailing scale bytes
# are E8M0 exponents, not signed payloads.  The first version compared the whole row against a
# width-wide constant, so the shapes differed and the assertion was false regardless of the data.
payload = pn[:, :W]
assert torch.equal(payload & 128, torch.full_like(payload, 128)), "negative payloads must set the sign bit"
print("   the sign bit is set for every negative element")

# write variants: cache gets the packed rows, decoded gets the unpacking
cache = torch.zeros(ROWS, W + W // 32, dtype=torch.uint8)
marker = O.custom_deepseek_v41_swa_pack_write_bf16_gaudi2(cache, value, pos)
# the write returns a COMPLETION MARKER, not the packed data: the caller assigns it to a
# variable named completion.  An earlier version returned the packed bytes here.
assert marker.numel() == 1 and marker.dtype == torch.int32, (marker.shape, marker.dtype)
assert marker.shape != packed.shape, "the marker must not be the packed rows"
assert torch.equal(cache[pos.long()], packed)
assert torch.count_nonzero(cache[[r for r in range(ROWS) if r not in pos.tolist()]]) == 0
print("   swa_pack_write stores the packed rows and leaves others untouched")

dec = torch.zeros(ROWS, W, dtype=torch.bfloat16)
cache2 = torch.zeros_like(cache)
m2 = O.custom_deepseek_v41_swa_decoded_write_bf16_gaudi2(cache2, value, pos, dec, 0)
assert m2.numel() == 1 and m2.shape != packed.shape
assert torch.equal(dec[pos.long()], _unpack_swa(packed, W)), "mirror must be the unpacking of the write"
print("   swa_decoded_write mirrors unpack(pack(x)) exactly")

# the ordered form must not mutate its inputs
c3 = torch.zeros_like(cache); d3 = torch.zeros_like(dec)
O.custom_deepseek_v41_swa_decoded_ordered_bf16_gaudi2(c3, value, pos, d3, 0)
assert torch.count_nonzero(c3) == 0 and torch.count_nonzero(d3) == 0
print("   the ordered form leaves its inputs untouched")

# paged form indexes the two destinations separately
cp = torch.zeros_like(cache); dp = torch.zeros(ROWS, W, dtype=torch.bfloat16)
pp = torch.tensor([2, 4], dtype=torch.int32); dpz = torch.tensor([9, 11], dtype=torch.int32)
O.custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2(cp, value[:2], pp, dpz, dp, 0)
assert torch.equal(cp[pp.long()], packed[:2])
assert torch.count_nonzero(dp[dpz.long()]) > 0
assert torch.count_nonzero(dp[pp.long()]) == 0, "the decoded mirror uses its own slots"
print("   the paged form writes packed and decoded slots independently")
# the two ordered variants not covered above. Both are non-mutating, and both must leave their
# inputs clean -- that is the whole distinction from the mutating writes, so it is what is tested
c4 = torch.zeros_like(cache)
out_pack = O.custom_deepseek_v41_swa_pack_write_ordered_bf16_gaudi2(c4, value, pos)
assert torch.count_nonzero(c4) == 0, "pack_write_ordered must not touch its cache"
assert out_pack.shape == packed.shape and torch.equal(out_pack, packed), "it returns the packed rows"
print("   swa_pack_write_ordered leaves the cache clean and returns the packed rows")

cp2 = torch.zeros_like(cache)
dp2 = torch.zeros(ROWS, W, dtype=torch.bfloat16)
O.custom_deepseek_v41_swa_paged_decoded_ordered_bf16_gaudi2(
    cp2, value[:2], torch.tensor([2, 4], dtype=torch.int32),
    torch.tensor([9, 11], dtype=torch.int32), dp2, 0)
assert torch.count_nonzero(cp2) == 0 and torch.count_nonzero(dp2) == 0, "must not mutate either"
print("   swa_paged_decoded_ordered leaves both destinations clean")

print("\nSWA TESTS PASSED")
