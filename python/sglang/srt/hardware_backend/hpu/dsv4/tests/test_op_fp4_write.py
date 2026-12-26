"""fp4 cache writes: pack both caches, mirror the main one unpacked."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _pack_fp4, _unpack_fp4
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

W, slots_n = 128, 4
torch.manual_seed(0)
main = torch.zeros(16, W // 2 + W // 16, dtype=torch.uint8)
index = torch.zeros(16, W // 2 + W // 32, dtype=torch.uint8)
mv = torch.randn(slots_n, W, dtype=torch.bfloat16)
iv = torch.randn(slots_n, W, dtype=torch.bfloat16)
slots = torch.tensor([1, 3, 5, 7], dtype=torch.int32)

marker = O.custom_deepseek_v41_fp4_cache_write_bf16_gaudi2(main, index, mv, iv, slots)
assert marker.numel() == 1
# the caches hold exactly the packed values the fallback writes
assert torch.equal(main[slots.long()], _pack_fp4(mv, 16)), "main must hold group-16 packing"
assert torch.equal(index[slots.long()], _pack_fp4(iv, 32)), "index must hold group-32 packing"
print(f"fp4_cache_write OK: main group-16, index group-32, {slots_n} rows written, marker per call")

# untouched rows must stay untouched
untouched = [r for r in range(16) if r not in slots.tolist()]
assert torch.count_nonzero(main[torch.tensor(untouched)]) == 0
print("   rows outside the slot vector are untouched")

# the decoded mirror must be the unpacked form of what was written, not a re-quantization
dec = torch.zeros(16, W, dtype=torch.bfloat16)
main2 = torch.zeros_like(main); index2 = torch.zeros_like(index)
O.custom_deepseek_v41_fp4_decoded_write_bf16_gaudi2(main2, index2, mv, iv, slots, dec)
assert torch.equal(dec[slots.long()], _unpack_fp4(_pack_fp4(mv, 16), W, 16)), "mirror must be the unpacking of the write"
print("   decoded mirror equals unpack(pack(main_value)) exactly")

# round trip: packing then unpacking is close to the original
err = (dec[slots.long()].float() - mv.float()).abs().max()
assert err < 0.5, f"FP4 round trip error {err} is implausibly large"
print(f"   round trip error {err:.4f}, consistent with 4-bit magnitudes")

# paged variant indexes packed and decoded slots separately
mp = torch.zeros_like(main); ip = torch.zeros_like(index); dp = torch.zeros(32, W, dtype=torch.bfloat16)
packed_slots = torch.tensor([2, 4], dtype=torch.int32)
decoded_slots = torch.tensor([20, 22], dtype=torch.int32)
O.custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2(
    mp, ip, mv[:2], iv[:2], packed_slots, decoded_slots, dp)
assert torch.equal(mp[packed_slots.long()], _pack_fp4(mv[:2], 16))
assert torch.count_nonzero(dp[decoded_slots.long()]) > 0
assert torch.count_nonzero(dp[packed_slots.long()]) == 0, "the decoded mirror uses its own slots"
print("   paged variant writes packed and decoded slots independently")
print("\nFP4 WRITE TESTS PASSED")
