"""mla_mme, mla_bf16_pv and decoded_attn_bf16: the SWA half is a slice, not a tensor.

UNVERIFIED: written in a code-only round. The contract is derived from the kernel -
`sequence_length = 512 + main_rows` and `kv_coords[1] = swa_offset + kv_index` - so the open
question is whether slicing is equivalent to shifting every index, which holds because every key
index in the SWA half is incremented by the same offset.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# SWA must cover offset + 512 for the shifted case (192 + 512 = 704).
B, H, W, SWA, M, COLS, OFF = 2, 2, 16, 768, 3, 4, 128
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
swa = torch.randn(SWA, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)
done = torch.zeros(1, dtype=torch.int32)
# One index must reach the main half, or main_rows cannot affect anything: the row list is
# prefix ++ main, so an index of 512+0 is main[0].  The first version used only 0..3, all prefix,
# which is why shortening main_rows left the output identical - correctly.
indices = torch.tensor([[0, 1, 512, 2], [1, 2, 3, -1]], dtype=torch.int32)
lengths = torch.tensor([COLS, COLS], dtype=torch.int32)

got = O.custom_deepseek_v41_mla_mme_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF, M, 512)
assert got.shape == (B, H, W) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"mla_mme OK: {(B,H,W)}; SWA taken as [:{OFF}+512] of a {SWA}-row cache")

# the slice + main arrangement, spelled out
want = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, swa[OFF:OFF + 512], main[:M], indices, sink, scale, lengths)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print("   equals packed attention over swa[offset:offset+512] + main[:main_rows]")

# the offset is live: shifting it changes which rows feed attention
shifted = O.custom_deepseek_v41_mla_mme_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF + 64, M, 512)
assert not torch.equal(shifted, got), "swa_offset must select different rows"
print("   swa_offset is live")

# main_rows is live through the length of the main half
# Shortening the row list only changes the output if a shortened row was actually referenced.
# `M - 1` drops row 2, which no index points at, so the result is legitimately identical; 1 drops
# rows 1 and 2, one of which is referenced.
longer = O.custom_deepseek_v41_mla_mme_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF, 0, 512)
assert not torch.equal(longer, got), "main_rows must change the row list"
print("   main_rows is live")

# mla_bf16_pv shares the schema and therefore the body
pv = O.custom_deepseek_v41_mla_bf16_pv_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF, M, 512)
assert torch.equal(pv, got), "mla_bf16_pv shares mla_mme's schema and body"
print("   mla_bf16_pv equals mla_mme, as one body implies")

# decoded_attn_bf16 is the three-output form with the prefix fixed at 512
out, mx, lse = O.custom_deepseek_v41_decoded_attn_bf16_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF, M)
assert out.shape == (B, H, W) and mx.shape == (B, H) and lse.shape == (B, H), (out.shape, mx.shape, lse.shape)
assert mx.dtype == torch.float32 and lse.dtype == torch.float32
assert torch.isfinite(lse).all()
assert torch.all(lse >= mx), "log-sum-exp must be at least the max logit"
print(f"decoded_attn_bf16 OK: three outputs, lse >= max_logits as required")
print("\nMLA SLICED TESTS PASSED")
