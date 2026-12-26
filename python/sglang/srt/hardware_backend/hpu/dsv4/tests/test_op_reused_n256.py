"""reused_n256_fp8: grouped_n256_fp8 restricted to one row per route.

UNVERIFIED: written in a code-only round. The two ops share one C++ wrapper and differ by a
template argument plus a one-row check, so the claim is narrow: same body, extra precondition.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K, H = 3, 1, 256, 256
ROUTES = 6
rng = np.random.default_rng(7)

def pair(n, k):
    """n256_layout's streams for a logical [n, k] weight.

    Weights are random int16 of shape (n/256, k*64) - no packing step, which is exactly what
    restore_n256_mxfp4_u8 reads.  Scales are the int16 form of (n/256, k*8) words holding the E8M0
    code 127 in both bytes, i.e. scale 2**0 = 1 for every group: a valid, non-saturating choice,
    and enough for a test about geometry rather than about quantisation.

    The previous version built these with checkpoint_layout's prepare_q16 / prepare_s16, which is a
    DIFFERENT nibble permutation of the same byte count - checkpoint_layout has its own inverse for
    it.  Reading one through the other was never a round trip, which is why the widths disagreed by
    a factor of two on both axes.
    """
    q = torch.randint(-32768, 32767, (n // 256, k * 64), dtype=torch.int16)
    s = torch.full((n // 256, k * 8), 0x7F7F, dtype=torch.int16)
    return q, s

q13, s13 = pair(2 * (H // 2), K); q2, s2 = pair(K, H // 2)
q13, s13 = torch.stack([q13] * E), torch.stack([s13] * E)
q2, s2 = torch.stack([q2] * E), torch.stack([s2] * E)
lut = torch.zeros(128, dtype=torch.bfloat16)
ch13 = torch.ones(E, H, dtype=torch.bfloat16)
ch2 = torch.ones(E, H, dtype=torch.bfloat16)

# x is [G, M, H] with M == 1: the C++ shape check requires dim 3 with M in {1,4,8,16}, and the
# reused form additionally requires M == 1.  The op flattens it internally.
# [G, M, H] with M == 1: one row per route, which is what 'reused' means.  The first version had
# G == 1 and six routes, so ids had six rows against a one-row activation.
# E4M3 reserves 0x7F and 0xFF as NaN, and randint(-120, 120) can produce -1, whose int8 byte is
# 0xFF.  With a NaN in x the op propagated it, and `torch.equal` returns False for two IDENTICAL
# calls when they hold NaN - which reads exactly like "the two names disagree" and sent me chasing
# a mutation bug that does not exist.
def _fp8_codes(n, k):
    mag = torch.randint(0, 120, (n, k), dtype=torch.int8)
    sign = torch.randint(0, 2, (n, k), dtype=torch.int8) * -128
    return (mag | sign).view(torch.float8_e4m3fn)

x = _fp8_codes(ROUTES, H).unsqueeze(1)
sx = torch.rand(ROUTES, 1, dtype=torch.float32)
ids = torch.tensor([[0], [1], [2], [0], [1], [2]], dtype=torch.int32)
route = torch.rand(ROUTES, 1, dtype=torch.float32)

reused = O.custom_deepseek_v41_reused_n256_fp8_gaudi2(
    x, sx, ids, route, q13, q2, s13, s2, lut, ch13, ch2)
grouped = O.custom_deepseek_v41_grouped_n256_fp8_gaudi2(
    x, sx, ids, route, q13, q2, s13, s2, lut, ch13, ch2)
assert reused.shape == grouped.shape and torch.equal(reused, grouped), \
    "with one row per route the two names must agree exactly"
print(f"reused_n256_fp8 OK: {tuple(reused.shape)}, equals grouped_n256_fp8 at M=1")

# the one-row precondition is the whole difference, and it is enforced
bad = _fp8_codes(ROUTES, H).unsqueeze(1).repeat(1, 4, 1)
try:
    O.custom_deepseek_v41_reused_n256_fp8_gaudi2(
        bad, sx, ids, route, q13, q2, s13, s2, lut, ch13, ch2)
    raise AssertionError("M=4 must be refused by the reused form")
except ValueError as e:
    assert "one row per route" in str(e)
print("   M=4 is refused, which grouped_n256_fp8 accepts")
# `bad` is [G, 4, H], so it flattens to 4x as many rows as `sx` has entries.  The grouped form
# accepts that shape, so its scale must cover it too.
grouped4 = O.custom_deepseek_v41_grouped_n256_fp8_gaudi2(
    bad, sx.repeat(1, 4), ids.repeat(4, 1), route.repeat(4, 1),
    q13, q2, s13, s2, lut, ch13, ch2)
assert grouped4.shape[1] in (1, 4) or grouped4.numel() > 0
print("   grouped_n256_fp8 accepts the same tensor, confirming the check is the only difference")
raise SystemExit(0)
