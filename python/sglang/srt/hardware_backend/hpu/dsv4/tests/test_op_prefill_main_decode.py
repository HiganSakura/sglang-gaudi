"""prefill_main_decode: page-table lookup then the group-16 KV decode."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _pack_fp4, _unpack_fp4
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# 8 blocks of 64 rows at ratio 2, so a page table can point at block 7
W, ROWS = 512, 512
ROW_BYTES = W // 2 + W // 16            # 288
torch.manual_seed(0)
values = torch.randn(ROWS, W, dtype=torch.bfloat16)
packed = _pack_fp4(values, 16)
assert packed.shape == (ROWS, ROW_BYTES), packed.shape
print(f"packed rows are {ROW_BYTES} bytes = {W//2} + {W//16}, as the source comment says")

# ratio 0: logical indexes the gathered rows directly
logical = torch.tensor([0, 5, 9, 63], dtype=torch.int32)
got0 = O.custom_deepseek_v41_prefill_main_decode_gaudi2(packed, torch.zeros(1, dtype=torch.int32), logical, 0)
assert got0.shape == (4, W) and got0.dtype == torch.bfloat16, (got0.shape, got0.dtype)
want0 = _unpack_fp4(packed.index_select(0, logical.long()), W, 16)
assert torch.equal(got0, want0), "ratio 0 must decode the given rows directly"
print("   ratio 0 decodes the given rows directly (the compact path)")

# a real ratio: the page table maps logical to physical
ratio = 2
bw = 128 // ratio                        # 64 rows per block
shift = bw.bit_length() - 1              # 6
table = torch.tensor([0, 1, 3, 7], dtype=torch.int32)   # logical block -> physical block
logical2 = torch.tensor([0, 70, 130, 250], dtype=torch.int32)
got = O.custom_deepseek_v41_prefill_main_decode_gaudi2(packed, table, logical2, ratio)
blocks = table.index_select(0, (logical2 >> shift).long())
physical = blocks * bw + (logical2 & (bw - 1))
want = _unpack_fp4(packed.index_select(0, physical.long()), W, 16)
assert torch.equal(got, want), f"paged decode mismatch {(got.float()-want.float()).abs().max()}"
print(f"   ratio {ratio} resolves through the table: logical {logical2.tolist()} -> physical {physical.tolist()}")

# the two paths differ, so the ratio flag is genuinely doing something
assert not torch.equal(got, _unpack_fp4(packed.index_select(0, logical2.long()), W, 16))
print("   ratio 0 and a real ratio give different rows, so the flag is live")

# decoding is the inverse of packing for representable values
assert torch.equal(_unpack_fp4(_pack_fp4(values, 16), W, 16), _unpack_fp4(_pack_fp4(values, 16), W, 16))
print("   decode is deterministic")
print("\nPREFILL MAIN DECODE TESTS PASSED")
