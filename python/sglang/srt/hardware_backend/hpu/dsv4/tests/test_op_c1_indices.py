"""c1_indices_i32: a 128-entry sliding window then published blocks offset by 512.

UNVERIFIED: written in a code-only round. The kernel is the specification and it is 24 lines, so
the open question is transcription rather than interpretation.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

PUB = 5
pos = torch.tensor([200], dtype=torch.int32)
compressed = torch.tensor([3, -1, 7, 0, -1], dtype=torch.int32)

out, lengths = O.custom_deepseek_v41_c1_indices_i32_gaudi2(pos, compressed, 1)
assert out.shape == (128 + PUB,) and out.dtype == torch.int32, (out.shape, out.dtype)
assert lengths.shape == (1,) and lengths.dtype == torch.int32
print(f"c1_indices OK: {128 + PUB} indices ({128} window + {PUB} published), lengths {int(lengths[0])}")

# the window branch: position-127 .. position, negatives clamped to -1
want_head = torch.arange(200 - 127, 201, dtype=torch.int32)
assert torch.equal(out[:128], want_head), f"window mismatch {out[:3]} vs {want_head[:3]}"
print("   first 128 entries are position-127 .. position")

# the published branch: compressed + 512, -1 preserved
want_tail = torch.tensor([3 + 512, -1, 7 + 512, 0 + 512, -1], dtype=torch.int32)
assert torch.equal(out[128:], want_tail), f"published mismatch {out[128:].tolist()}"
print("   then compressed+512 with -1 preserved for unallocated blocks")

# lengths is 128 + visible, and ratio changes visible
_, l1 = O.custom_deepseek_v41_c1_indices_i32_gaudi2(pos, compressed, 1)
_, l2 = O.custom_deepseek_v41_c1_indices_i32_gaudi2(pos, compressed, 2)
_, l0 = O.custom_deepseek_v41_c1_indices_i32_gaudi2(pos, compressed, 0)
assert int(l1[0]) == 128 + 201, int(l1[0])
assert int(l2[0]) == 128 + 100, int(l2[0])          # (200+1)>>1
assert int(l0[0]) == 128 + 0, int(l0[0])
print("   lengths is 128 + visible, with ratio 1/2/0 giving 201, 100 and 0")

# an early position clamps the leading window entries
early = torch.tensor([2], dtype=torch.int32)
o2, _ = O.custom_deepseek_v41_c1_indices_i32_gaudi2(early, compressed, 1)
# window slot 127 is `position`, slot 126 is position-1, and so on back to slot 0 = position-127.
# So only slots whose value would be negative become -1: 125 of them at position 2.
assert o2[127].item() == 2 and o2[126].item() == 1 and o2[125].item() == 0
assert (o2[:125] < 0).all(), "window slots that would index before 0 must be -1"
print("   at position 2 the window ends 0,1,2 and the preceding 125 slots are -1")
print("\nC1 INDICES TESTS PASSED")
