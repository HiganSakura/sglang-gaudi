"""decoded_attn_block_bf16: online softmax over the same row list as the plain form.

UNVERIFIED: written in a code-only round. The two ops share a schema and a row list; they differ
in how the softmax is evaluated. This implementation takes the single-pass route, so it is a
substitution and would not match a block-rescaling kernel bit for bit.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# SWA must cover offset + 512 for the shifted case below (192 + 512 = 704).
B, H, W, SWA, M, COLS, OFF = 2, 2, 16, 768, 3, 4, 128
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
swa = torch.randn(SWA, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)
done = torch.zeros(1, dtype=torch.int32)
indices = torch.tensor([[0, 1, -1, 2], [1, 2, 3, -1]], dtype=torch.int32)
lengths = torch.tensor([COLS, COLS], dtype=torch.int32)

args = (q, swa, main, indices, sink, scale, lengths, done, done, OFF, M)
block = O.custom_deepseek_v41_decoded_attn_block_bf16_gaudi2(*args)
plain = O.custom_deepseek_v41_decoded_attn_bf16_gaudi2(*args)
assert len(block) == 3 and len(plain) == 3, (len(block), len(plain))
assert block[0].shape == plain[0].shape, (block[0].shape, plain[0].shape)
print(f"decoded_attn_block OK: three outputs, same geometry as the plain form {tuple(block[0].shape)}")

# they compute the same function; this implementation reuses the plain body, so they are equal
for i, (a, b) in enumerate(zip(block, plain)):
    assert torch.equal(a, b), f"output {i} differs"
print("   all three outputs equal the plain form, as one body implies")

# the row list is the same: 512 from offset plus main_rows, so offset still selects rows
shifted = O.custom_deepseek_v41_decoded_attn_block_bf16_gaudi2(
    q, swa, main, indices, sink, scale, lengths, done, done, OFF + 64, M)
assert not torch.equal(shifted[0], block[0]), "the offset must still select different rows"
print("   the block form uses the same 512-row slice: shifting the offset changes the output")

# the invariants on the three outputs hold
out, mx, lse = block
assert torch.isfinite(lse).all() and torch.all(lse >= mx)
assert torch.equal(mx, plain[1]) and torch.equal(lse, plain[2])
print("   lse >= max_logits, and both match the plain form")
raise SystemExit(0)
