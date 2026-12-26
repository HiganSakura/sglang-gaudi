"""candidate_gather_f32: expand block ids to eight rows and gather their scores."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

R, SRC = 2, 64
torch.manual_seed(0)
common = torch.randn(R, SRC, dtype=torch.float32)
blocks = torch.tensor([[0, 3, -1, 5], [2, -1, 6, 7]], dtype=torch.int32)
pos = torch.tensor([40, 20], dtype=torch.int32)
ratio = 1

gathered, rows = O.custom_deepseek_v41_candidate_gather_f32_gaudi2(common, blocks, pos, ratio)
assert gathered.shape == (R, 32) and rows.shape == (R, 32), (gathered.shape, rows.shape)
assert rows.dtype == torch.int32 and gathered.dtype == torch.float32
print(f"candidate_gather OK: {(R, 32)} rows from 4 blocks of 8")

# rows are block*8 + i, with -1 for absent blocks
assert rows[0, 0:8].tolist() == list(range(0, 8)), rows[0, 0:8].tolist()
assert rows[0, 8:16].tolist() == list(range(24, 32)), rows[0, 8:16].tolist()
assert rows[0, 16:24].tolist() == [-1] * 8, "an absent block must expand to -1s"
print("   blocks expand to block*8+i, and an absent block to eight -1 rows")

# the reference, verbatim
count = ((pos + 1) // ratio).unsqueeze(-1)
want_rows = torch.where(blocks.unsqueeze(-1).expand(-1, -1, 8).flatten(1) >= 0, rows, -1)
want = common.gather(1, want_rows.clamp(0, SRC - 1).long())
want = want.masked_fill((want_rows < 0) | (want_rows >= SRC) | (want_rows >= count), -torch.inf)
assert torch.equal(rows, want_rows)
assert torch.equal(gathered, want), f"gather mismatch {(gathered-want).abs().max()}"
print("   matches the transcribed reference exactly")

# the visible-count term is live: request 1 has position 20, so rows 21.. are invisible
invisible = (want_rows >= count)
assert invisible[1].any(), "the test must exercise the visible-count mask"
assert torch.isinf(gathered[invisible]).all(), "rows past the visible count must be -inf"
print("   rows past the visible count are -inf (position 20 masks row 21+)")

# perturbing common moves only visible entries
c2 = common.clone(); c2[0, 0] += 10.0
g2, _ = O.custom_deepseek_v41_candidate_gather_f32_gaudi2(c2, blocks, pos, ratio)
assert g2[0, 0] != gathered[0, 0], "a visible row must track its source"
assert torch.equal(g2[1], gathered[1]), "another request must be unaffected"
print("   a visible row tracks its source, other requests unaffected")
print("\nCANDIDATE GATHER TESTS PASSED")
