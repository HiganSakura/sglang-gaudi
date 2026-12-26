"""prefill_permuted_bf16: the N256 decode with the slot axis moved to the end.

UNVERIFIED: written in a code-only round. Both halves are verified - the N256 decode and a
permute - so the claim is the axis order, which comes from the kernel's destination index.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K, N = 2, 1, 128, 256
rng = np.random.default_rng(17)

def forward(codes):
    g = K // 32
    words = np.zeros((codes.shape[0], BLOCKS, K * 8), dtype=np.uint16)
    for b in range(BLOCKS):
        for t in range(2):
            for r in range(128):
                row = b * 256 + t * 128 + r; bi = t * 128 + r
                for gi in range(g):
                    e = gi * 256 + bi // 2; v = codes[:, row, gi].astype(np.uint16)
                    words[:, b, e] = ((words[:, b, e] & 0xFF00) | v) if bi % 2 == 0 else ((words[:, b, e] & 0x00FF) | (v << 8))
    return torch.from_numpy(words.view(np.int16))

q16 = torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, K * 64), dtype=np.int16))
s16 = forward(rng.integers(120, 135, (E, N, K // 32), dtype=np.uint8))
lut = torch.zeros(128, dtype=torch.bfloat16)

SLOTS = 6
ids = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.int32)     # flat, one per slot

got = O.custom_deepseek_v41_prefill_permuted_bf16_gaudi2(ids, q16, s16, lut)
assert got.shape == (K, N, SLOTS) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"prefill_permuted_bf16 OK: {SLOTS} slots -> {(K, N, SLOTS)}; slot axis is LAST")

# the arrangement: the decode is expert-indexed, this is slot-indexed
# This cross-check decodes the blocks themselves, so it takes one id per BLOCK - arange - not the
# per-slot ids used above.  `expert_n256_bf16` requires exactly one id per block; that requirement
# is right, and prefill_permuted satisfies it internally now.
decoded = O.custom_deepseek_v41_expert_n256_bf16_gaudi2(
    torch.arange(q16.shape[0], dtype=torch.int32), q16, s16, lut, False)
assert decoded.shape == (q16.shape[0], K, N), decoded.shape
# `got` is per slot; `decoded` is per block.  The op is the per-block decode gathered by ids, with
# the slot axis moved last - so the reference has to gather before it can compare.
assert torch.equal(got, decoded[ids.long()].permute(1, 2, 0).contiguous()), \
    "must be the decode with slots last"
print("   equals the expert decode with the slot axis permuted to the end")

# ids is flat and per-slot: a permuted ids vector permutes the last axis of the output
perm = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.int32)
other = O.custom_deepseek_v41_prefill_permuted_bf16_gaudi2(perm, q16, s16, lut)
assert torch.equal(other[..., 0], got[..., 1]) and torch.equal(other[..., 1], got[..., 0])
print("   a permuted ids vector permutes the last axis, confirming ids is per-slot and flat")

# no group-to-expert selection: there is no axis whose size is groups
assert got.shape[0] == K and got.shape[1] == N, "the first two axes are the weight geometry"
assert got.shape[2] == SLOTS, "the only slot-axis is the last"
print("   the first two axes are the weight geometry and the third is slots")
raise SystemExit(0)
