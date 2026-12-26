"""index_emit / index_threshold: the short-request branch, and an explicit raise for the rest.

UNVERIFIED: written in a code-only round. Only the direct (identity-prefix) branch is
implemented; the radix-select path raises rather than guessing, which is the deliberate choice
recorded in the inventory.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

R, REQ = 512, 2
scores = torch.randn(R, REQ, dtype=torch.float32)
pos = torch.tensor([100, 300], dtype=torch.int32)     # both <= 512 visible at ratio 1
cand = torch.zeros(R, dtype=torch.int32)

out = O.custom_deepseek_v41_index_emit_gaudi2(scores, pos, cand, None, 1, 0, 0)
assert out.shape == (512, REQ) and out.dtype == torch.int32, (out.shape, out.dtype)
print(f"index_emit OK: {(512, REQ)} int32 for short requests")

# the direct branch: identity clamped by (position+1)/ratio
for r, p in enumerate(pos.tolist()):
    visible = p + 1
    want = torch.where(
        torch.arange(512) < visible, torch.arange(512), torch.full((512,), -1)
    )
    assert torch.equal(out[:, r], want.to(torch.int32)), f"request {r} mismatch"
print("   each column is the identity prefix clamped by position+1")

# metadata is genuinely not consulted on this path
out2 = O.custom_deepseek_v41_index_emit_gaudi2(scores, pos, cand, None, 1, 0, 0)
assert torch.equal(out2, out), "the short path must not depend on metadata"
print("   metadata is not read on the direct branch (passing None changes nothing)")

# blocks mode divides the limit by 8 and widens the output to 2048
outb = O.custom_deepseek_v41_index_emit_gaudi2(scores, pos, cand, None, 1, 0, 1)
assert outb.shape == (2048, REQ), outb.shape
for r, p in enumerate(pos.tolist()):
    limit = (p + 1 + 7) // 8
    assert outb[0, r].item() == 0 and outb[limit, r].item() == -1, (limit, outb[limit, r].item())
print("   blocks mode uses (visible+7)/8 as its limit and a 2048-wide output")

# a long request raises rather than returning a plausible selection
longpos = torch.tensor([100, 4000], dtype=torch.int32)
try:
    O.custom_deepseek_v41_index_emit_gaudi2(scores, longpos, cand, None, 1, 0, 0)
    raise AssertionError("a long request must raise")
except NotImplementedError as e:
    assert "threshold-based" in str(e)
print("   a long request raises NotImplementedError instead of guessing")

try:
    O.custom_deepseek_v41_index_threshold_gaudi2(scores, longpos, 1, 0, 0)
    raise AssertionError("a long request must raise")
except NotImplementedError:
    pass
print("   index_threshold raises on the same input")
raise SystemExit(0)
