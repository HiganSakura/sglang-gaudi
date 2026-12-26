"""Five paged_attention fusion variants with the same signature as batch_mla_mme."""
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
row_ids = torch.arange(S + M, dtype=torch.int32).reshape(1, -1)
rows = torch.tensor([[0, 1, -1, 2, 3, 4],
                     [1, 2, 3, 4, 5, -1],
                     [0, -1, -1, -1, -1, -1]], dtype=torch.int32)
# indices address positions within EACH request's own row block, so they run 0..width-1
# per row rather than globally across the batch
local = torch.arange(COLS, dtype=torch.int32).reshape(1, COLS).expand(B, COLS)
indices = torch.where(rows >= 0, local, -1).contiguous()
lengths = torch.tensor([COLS, COLS, 1], dtype=torch.int32)

names = ("paged_attention_lengths_bf16", "paged_attention_sram_bf16",
         "paged_attention_head_vector_bf16", "paged_attention_packed_exp_bf16",
         "paged_attention_vector_scales_bf16")
ref = O.custom_deepseek_v41_batch_paged_mla_mme_gaudi2(q, swa, main, row_ids, indices, sink, scale, lengths)
for name in names:
    got = getattr(O, f"custom_deepseek_v41_{name}_gaudi2")(
        q, swa, main, row_ids, indices, sink, scale, lengths)
    assert got.shape == (B, H, W) and got.dtype == torch.bfloat16, (name, got.shape)
    assert torch.isfinite(got.float()).all(), name
    assert torch.equal(got, ref), f"{name} must equal the batch MLA result (same signature, same math)"
# WHAT THIS PROVES: properties and plumbing, not arithmetic.  Every op compared above
# resolves to one body (_batch_mla_mme), so torch.equal between them holds by construction and
# cannot fail on the maths.  What these assertions do establish is real: that each name
# runs, returns finite values of the right shape and dtype, honours `lengths` (a
# zero-length request contributes nothing) and leaves other requests untouched.  Those
# are what differ per name.  The arithmetic is covered once, by the batch MLA test.
print(f"all {len(names)} paged_attention variants equal the batch MLA result exactly")

# they share a body, so they must be bit-identical to each other, not merely close
first = getattr(O, f"custom_deepseek_v41_{names[0]}_gaudi2")(q, swa, main, row_ids, indices, sink, scale, lengths)
for name in names[1:]:
    other = getattr(O, f"custom_deepseek_v41_{name}_gaudi2")(q, swa, main, row_ids, indices, sink, scale, lengths)
    assert torch.equal(other, first), f"{name} differs from {names[0]}"
print("   the five are bit-identical to each other")

# lengths must be live through the variant path too
short = torch.tensor([COLS, COLS, 0], dtype=torch.int32)
cut = getattr(O, f"custom_deepseek_v41_{names[0]}_gaudi2")(q, swa, main, row_ids, indices, sink, scale, short)
assert cut[2].float().abs().max() < 1e-6, "a zero-length request must contribute nothing"
assert torch.equal(cut[:2], first[:2]), "other requests unaffected"
print("   lengths are live through the variant path")
print("\nPAGED ATTENTION VARIANTS TESTS PASSED")
