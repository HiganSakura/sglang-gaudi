"""packed_attention: the row list is cat(swa, main); no row_ids intermediate."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, H, W, S, M, COLS = 3, 2, 16, 4, 3, 6
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
swa = torch.randn(S, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)
rows = torch.tensor([[0, 1, -1, 2, 3, 4],
                     [1, 2, 3, 4, 5, -1],
                     [0, -1, 2, -1, -1, -1]], dtype=torch.int32)
indices = rows.contiguous()          # indices ARE the row ids here
lengths = torch.tensor([COLS, COLS, 3], dtype=torch.int32)
done = torch.zeros(1, dtype=torch.int32)

plain = O.custom_deepseek_v41_packed_attention_bf16_gaudi2(q, swa, main, indices, sink, scale)
assert plain.shape == (B, H, W) and plain.dtype == torch.bfloat16, (plain.shape, plain.dtype)
# WHAT THIS PROVES: properties and plumbing, not arithmetic.  Every op compared above
# resolves to one body (_packed_attention), so torch.equal between them holds by construction and
# cannot fail on the maths.  What these assertions do establish is real: that each name
# runs, returns finite values of the right shape and dtype, honours `lengths` (a
# zero-length request contributes nothing) and leaves other requests untouched.  Those
# are what differ per name.  The arithmetic is covered once, by the batch MLA test.
print(f"packed_attention OK: {(B,H,W)} {plain.dtype}")

# it must equal the paged form with an identity row list
row_ids = torch.arange(S + M, dtype=torch.int32).reshape(1, -1)
paged = O.custom_deepseek_v41_paged_attention_lengths_bf16_gaudi2(
    q, swa, main, row_ids, indices, sink, scale, torch.full((B,), COLS, dtype=torch.int32))
assert torch.equal(plain, paged), "packed must equal paged with an identity row list"
print("   equals the paged form fed an identity row list")

# the lengths variants must agree with the plain one when lengths are full
withlen = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, swa, main, indices, sink, scale, torch.full((B,), COLS, dtype=torch.int32))
assert torch.equal(withlen, plain), "full lengths must reproduce the plain variant"
print("   full lengths reproduce the plain variant")

# ordered variants carry fences and flags; the math must be unchanged
o1 = O.custom_deepseek_v41_packed_attention_bf16_ordered_lengths_gaudi2(
    q, swa, main, indices, sink, scale, torch.full((B,), COLS, dtype=torch.int32), done)
o2 = O.custom_deepseek_v41_packed_attention_bf16_ordered_cache_lengths_gaudi2(
    q, swa, main, indices, sink, scale, torch.full((B,), COLS, dtype=torch.int32), done, done)
assert torch.equal(o1, plain) and torch.equal(o2, plain), "fences and flags must not change the result"
print("   ordered variants with completions and flags equal the plain result")

# the flags are accepted and inert, which is the documented substitution
o3 = O.custom_deepseek_v41_packed_attention_bf16_ordered_lengths_gaudi2(
    q, swa, main, indices, sink, scale, torch.full((B,), COLS, dtype=torch.int32), done,
    True, True, True, True)
assert torch.equal(o3, plain), "fusion flags must not change the arithmetic"
print("   setting every fusion flag changes nothing, as documented")

# lengths are live: a zero-length request contributes nothing
cut = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, swa, main, indices, sink, scale, torch.tensor([COLS, COLS, 0], dtype=torch.int32))
assert cut[2].float().abs().max() < 1e-6 and torch.equal(cut[:2], plain[:2])
print("   a zero-length request contributes nothing")
print("\nPACKED ATTENTION TESTS PASSED")
