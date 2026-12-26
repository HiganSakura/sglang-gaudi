"""prefix_layout r1/r2: window, selected rows, and paged row ids.

UNVERIFIED: written in a code-only round. Shapes come from the host glue and the three traps are
recorded in the inventory; the open risk is the paged row_id arithmetic.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

TOKENS = 2
torch.manual_seed(0)
selected = torch.randint(-1, 300, (512, TOKENS), dtype=torch.int32)
positions = torch.tensor([400, 900], dtype=torch.int32)
block_table = torch.arange(8, 24, dtype=torch.int32)      # 8 entries, distinct pages

row_ids, indices, lengths = O.custom_deepseek_v41_prefix_layout_r1_i32_gaudi2(
    selected, positions, block_table)
assert row_ids.shape == (768, 1) and indices.shape == (640, TOKENS) and lengths.shape == (TOKENS,)
assert row_ids.dtype == torch.int32 and indices.dtype == torch.int32
print(f"prefix_layout_r1 OK: row_ids {(768,1)}, indices {(640,TOKENS)}, lengths {TOKENS}")

# the window branch, bounded & 255 not by the page width
for t, p in enumerate(positions.tolist()):
    lane = torch.arange(64)
    for chunk in (0, 1):
        absolute = lane + chunk * 64 + p - 127
        want = torch.where(absolute >= 0, absolute & 255, torch.full_like(absolute, -1))
        assert torch.equal(indices[chunk*64:(chunk+1)*64, t], want.to(torch.int32)), (t, chunk)
print("   the window is bounded & 255 and clamped to -1, as the kernel writes it")

# the selected branch: +256, and lengths counts the non-negative entries
for t in range(TOKENS):
    part = selected[:, t]
    want = torch.where(part >= 0, part + 256, torch.full_like(part, -1))
    assert torch.equal(indices[128:, t], want), t
    assert int(lengths[t]) == int((part >= 0).sum()) + 128, (int(lengths[t]), int((part >= 0).sum()))
print("   selected rows carry +256 and lengths is count(selected>=0) + 128")

# row_ids: identity head, then paged +256 only on the LAST token
assert torch.equal(row_ids[:256, 0], torch.arange(256, dtype=torch.int32))
part = selected[:, TOKENS - 1]
safe = part.clamp(min=0)
blocks = block_table[(safe // 128).long()]
want = torch.where(part >= 0, blocks * 128 + (safe % 128) + 256, torch.full_like(part, -1))
assert torch.equal(row_ids[256:, 0], want), "row_ids tail mismatch"
print("   row_ids head is the identity and its tail is paged +256 from the last token only")

# r2 differs only by page_width
r2_ids, r2_idx, r2_len = O.custom_deepseek_v41_prefix_layout_r2_i32_gaudi2(
    selected, positions, block_table)
assert torch.equal(r2_idx, indices) and torch.equal(r2_len, lengths), \
    "r2 must agree with r1 on the window and lengths"
safe = selected[:, TOKENS - 1].clamp(min=0)
blocks = block_table[(safe // 64).long()]
want2 = torch.where(selected[:, TOKENS - 1] >= 0,
                    blocks * 64 + (safe % 64) + 256,
                    torch.full_like(safe, -1))
assert torch.equal(r2_ids[256:, 0], want2), "r2 must use page_width 64"
assert not torch.equal(r2_ids, row_ids), "r1 and r2 must differ in the paged half"
print("   r2 agrees on the window and lengths and differs only in page_width (128 vs 64)")
raise SystemExit(0)
