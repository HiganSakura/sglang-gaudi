"""index_scores: per-row scores and eight-row block maxima.

UNVERIFIED: written in a code-only round. The shape of the algorithm is read from the kernel and
the glue; the open risks are the key decode and the +inf sentinel on the last visible block.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _index_keys
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

ROWS, H, D, BATCH, CAP = 64, 2, 16, 2, 128
torch.manual_seed(0)
query = torch.randn(D, H, BATCH, dtype=torch.bfloat16)
weights = torch.rand(BATCH, H, dtype=torch.float32) + 0.5
# A physical row is page * page_width + offset.  With 8 pages the addresses reach 767 for 256
# logical rows (measured, not assumed), so the cache needs 8 * CAP slots rather than CAP.  ROWS is
# a logical count and was never the number of physical slots.
cache = torch.randn(8 * CAP, D, dtype=torch.bfloat16)
# [batch, n_pages]: batch_physical_rows gathers a page id per logical block with
# pages.gather(1, ...), so a flat 1-D page list cannot be addressed.
pages = torch.randint(0, 8, (1, 64), dtype=torch.int32)
pos = torch.tensor([20, 30], dtype=torch.int32)
cand = torch.zeros(CAP // 8, BATCH, dtype=torch.int32)

scores, block_scores = O.custom_deepseek_v41_index_scores_gaudi2(
    query, weights, cache, pages, pos, cand, 1, False, CAP)
assert scores.shape == (CAP, BATCH) and scores.dtype == torch.float32, (scores.shape, scores.dtype)
assert block_scores.shape == ((CAP // 8 + 63) // 64 * 64, BATCH), block_scores.shape
print(f"index_scores OK: scores {tuple(scores.shape)}, block_scores {tuple(block_scores.shape)}")

# row scores: the transcribed inner loop, for the first request
for req in range(BATCH):
    visible = int(pos[req]) + 1
    q = query[..., req].float()
    for block in range(min((visible + 7) // 8, CAP // 8)):
        rows = torch.arange(8) + block * 8
        keys = _index_keys(cache, pages, rows.reshape(1, -1), 1).reshape(8, -1)
        raw = keys.float() @ q
        rec = torch.relu(raw.to(torch.bfloat16).float())
        want = (rec * weights[req].float().unsqueeze(0)).sum(-1).to(torch.bfloat16).float()
        want = want.masked_fill(rows >= visible, -torch.inf)
        assert torch.equal(scores[block*8:block*8+8, req], want), (req, block)
print("   each row equals key@q, ReLU'd at BF16, weighted, reduced and masked past visible")

# the sentinel: the last visible block's maximum is +inf on the non-reindex path
for req in range(BATCH):
    visible = int(pos[req]) + 1
    last = (visible - 1) // 8
    assert block_scores[last, req].item() == float("inf"), (req, last, block_scores[last, req].item())
    assert block_scores[:last, req].isfinite().all(), "earlier blocks must be finite maxima"
print("   the last visible block's maximum is +inf, earlier blocks are finite")

# reindex caps at 2048 blocks and reads candidates instead of the block index
cand2 = torch.zeros(CAP // 8, BATCH, dtype=torch.int32)
s2, b2 = O.custom_deepseek_v41_index_scores_gaudi2(
    query, weights, cache, pages, pos, cand2, 1, True, CAP)
# This is a DIFFERENT call from the plain one above: under reindex the score width is 16384, not
# `capacity` - the reindex path emits the full candidate range, which is the documented behaviour
# of `width = 16384 if reindex else capacity`.  Comparing s2 against the plain call's `scores` was
# wrong and briefly looked like an op bug emitting 2048*8 rows.
assert s2.shape == (16384, scores.shape[1]), (s2.shape, scores.shape)
assert b2.shape == (((16384 // 8 + 63) // 64) * 64, scores.shape[1]), b2.shape
assert b2[(int(pos[0]) - 1) // 8, 0].isfinite(), "under reindex the sentinel is not applied"
print("   under reindex the +inf sentinel is not applied")
raise SystemExit(0)
