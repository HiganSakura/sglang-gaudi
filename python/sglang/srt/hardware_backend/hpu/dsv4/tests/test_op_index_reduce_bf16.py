"""index_reduce_bf16 and prefill_index_scores: one head reduction, two visibility rules.

OPEN QUESTION the review found and could not resolve from the source: the prefill call site is

    keys = index_keys(packed, table, rows.reshape(1, -1), ratio)[0]
    return prefill_index_scores(query, weights, keys, positions, rows, ratio)

and index_keys is given a single flattened row vector, so keys comes back with batch 1 while
query may have batch B.  This test uses a matching batch for both, which is the only reading
that multiplies.  If the real contract is "query is [1, H, W] with all requests' rows packed
into one vector", the implementation is right and the test is merely narrower; if it is "query
is [B, H, W]", the einsum needs a per-request gather this version does not do.  Unresolved.

UNVERIFIED: written in a code-only round. The BF16 boundary placement was resolved from
the source: two shard-sum boundaries, one per TP shard - "two checkpoint BF16 shard boundaries" read as two TP
shards implies ONE rounding, at the output, which is what this now does; read as two
sequential stages it would imply a rounding between the ReLU and the weight.  If the second
reading is right the last bits differ and no shape check would notice. Run before trusting.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops


def independent_reduce(raw_scores, weights, visible):
    """The reduction written out here rather than imported.

    The test previously called `_head_reduce` - the implementation's own helper - to check the
    op that uses it, which cannot detect an error in the helper.  This version spells out the
    two shard-sum boundaries so the test and the implementation are arrived at separately.
    """
    rectified = torch.relu(raw_scores.float())
    shard = weights.shape[1] // 2
    weighted = rectified * weights.float().unsqueeze(-1)
    first = weighted[:, :shard].sum(1).to(torch.bfloat16)
    second = weighted[:, shard:].sum(1).to(torch.bfloat16)
    reduced = (first.float() + second.float()).to(torch.bfloat16)
    return reduced.masked_fill(~visible, -torch.inf)
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, H, N = 2, 3, 32
torch.manual_seed(0)
raw = torch.randn(B, H, N, dtype=torch.float32)
w = torch.rand(B, H, dtype=torch.float32) + 0.5

# decode form: visible past (position + 1) // ratio
pos = torch.tensor([10, 20], dtype=torch.int32)
out = O.custom_deepseek_v41_index_reduce_bf16_gaudi2(raw, w, pos, 1)
assert out.shape == (B, N) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
visible = torch.arange(N)[None, :] < (pos + 1).unsqueeze(-1)
want = independent_reduce(raw, w, visible)
assert torch.equal(out, want), "must match the shared reduction"
print(f"index_reduce_bf16 OK: {(B, N)} {out.dtype}, masked past the visible row")

# invisible columns are -inf, not zero -- that is what keeps them out of a following top-k
assert torch.isinf(out[~visible]).all() and (out[~visible] < 0).all()
assert torch.isfinite(out[visible]).all()
print("   invisible columns are -inf and visible ones finite")

# the per-head weights are live
w2 = w.clone(); w2[:, 0] *= 5.0
assert not torch.equal(O.custom_deepseek_v41_index_reduce_bf16_gaudi2(raw, w2, pos, 1), out)
print("   per-head weights are live")

# prefill form: explicit rows, masked by position and by a negative row
rows = torch.tensor([[0, 1, -1, 3], [2, 5, 6, -1]], dtype=torch.int32)
q = torch.randn(B, H, 8, dtype=torch.float32)
# the keys are shared across the batch: the contract is einsum("bhd,nd->bhn"), so this is 2-D
keys = torch.randn(4, 8, dtype=torch.float32)
ppos = torch.tensor([10, 3], dtype=torch.int32)
got = O.custom_deepseek_v41_prefill_index_scores_gaudi2(q, w, keys, ppos, rows, 1)
assert got.shape == (B, 4) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
pp = (rows >= 0) & (rows < ((ppos + 1) // 1).unsqueeze(-1))
pw = independent_reduce(torch.einsum("bhd,nd->bhn", q, keys), w, pp)
assert torch.equal(got, pw), "prefill form must use the same reduction with its own mask"
print("   prefill form reduces the same way over explicit rows")

# request 1 has position 3, so its row 5 and 6 are invisible
assert torch.isinf(got[1, 1:]).all(), "rows past the position must be -inf"
print("   rows past the position are -inf in the prefill form")
print("\nINDEX REDUCE BF16 TESTS PASSED")
