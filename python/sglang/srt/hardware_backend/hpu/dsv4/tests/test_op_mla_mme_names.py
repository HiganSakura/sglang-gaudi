"""paged_mla_mme and selected_mla_mme: two more names for the attention bodies.

UNVERIFIED: written in a code-only round. paged_mla_mme has the identical signature to
batch_paged_mla_mme and reuses that body; selected_mla_mme is the single-cache arrangement, and
the only claim is that passing the cache as the short-window half with an empty long half is it.
"""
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
indices = torch.tensor([[0, 1, -1, 2, 3, 4],
                        [1, 2, 3, 4, 5, -1],
                        [0, -1, -1, -1, -1, -1]], dtype=torch.int32)
lengths = torch.tensor([COLS, COLS, 1], dtype=torch.int32)

# paged_mla_mme has batch_paged_mla_mme's exact signature
a = O.custom_deepseek_v41_paged_mla_mme_gaudi2(q, swa, main, row_ids, indices, sink, scale, lengths)
b = O.custom_deepseek_v41_batch_paged_mla_mme_gaudi2(q, swa, main, row_ids, indices, sink, scale, lengths)
assert a.shape == (B, H, W) and torch.equal(a, b), "identical signature, identical result"
print(f"paged_mla_mme OK: {(B,H,W)}, equals batch_paged_mla_mme")

# selected_mla_mme: the cache is the whole row list
cache = torch.randn(S + M, W, dtype=torch.bfloat16)
sel = O.custom_deepseek_v41_selected_mla_mme_gaudi2(q, cache, indices, sink, scale, lengths)
assert sel.shape == (B, H, W) and torch.isfinite(sel.float()).all()
# and it must equal the packed form given the same cache as its only rows
packed = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, cache, cache[:0], indices, sink, scale, lengths)
assert torch.equal(sel, packed), "the single-cache form must equal the packed form with an empty main"
print(f"selected_mla_mme OK: {(B,H,W)}, equals packed_attention with an empty long half")

# lengths remain live through both
short = torch.tensor([COLS, COLS, 0], dtype=torch.int32)
cut = O.custom_deepseek_v41_selected_mla_mme_gaudi2(q, cache, indices, sink, scale, short)
assert cut[2].float().abs().max() < 1e-6 and torch.equal(cut[:2], sel[:2])
print("   a zero-length request contributes nothing in the selected form")
print("\nMLA MME NAME TESTS PASSED")
