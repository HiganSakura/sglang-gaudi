"""dequant_block32_fp8: the block-32 E8M0 decode 1Cat's dense loader performs.

The arithmetic is checked against hand-computed values rather than against itself, because the
spec (exp2(code-127), code 255 -> NaN, expand by 32 on both axes) came from 1Cat's loader and a
test that reimplemented the same expression would agree with any reading of it.
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

from sglang.srt.hardware_backend.hpu.dsv4.prepared_shards import dequant_block32_fp8

# Four 32x32 blocks with deliberately distinct E8M0 codes: 127 -> 1.0, 128 -> 2.0, 126 -> 0.5,
# and 255, which is not a number.
codes = torch.tensor([[127, 128], [126, 255]], dtype=torch.uint8)
weight = torch.ones(64, 64, dtype=torch.float32).to(torch.float8_e4m3fn)
out = dequant_block32_fp8(weight, codes)

assert tuple(out.shape) == (64, 64) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
assert float(out[0, 0]) == 1.0, float(out[0, 0])
assert float(out[0, 32]) == 2.0, float(out[0, 32])
assert float(out[32, 0]) == 0.5, float(out[32, 0])
assert bool(torch.isnan(out[32, 32])), "code 255 must decode to NaN, not to a large finite value"
print("codes 127/128/126 decode to 1.0 / 2.0 / 0.5 and 255 to NaN")

# The scale is per 32x32 block, so a block's interior is constant and its neighbours differ.
assert bool((out[:32, :32] == 1.0).all())
assert bool((out[:32, 32:] == 2.0).all())
print("each scale covers exactly one 32x32 block, with no bleed across the boundary")

# A non-unit weight must be multiplied, not replaced by the scale.
halves = torch.full((64, 64), 0.5, dtype=torch.float32).to(torch.float8_e4m3fn)
half = dequant_block32_fp8(halves, codes)
assert float(half[0, 0]) == 0.5 and float(half[0, 32]) == 1.0, (float(half[0, 0]), float(half[0, 32]))
print("the decoded weight is multiplied by the scale, not replaced by it")

# Refusals: a loader that guessed the geometry would silently mis-scale.
for args, why in (
    ((weight, torch.zeros(2, 3, dtype=torch.uint8)), "a scale that is not block 32 x 32"),
    ((weight.bfloat16(), codes), "a weight that is not float8_e4m3fn"),
    ((torch.ones(4, dtype=torch.float8_e4m3fn), torch.zeros(1, 1, dtype=torch.uint8)), "a 1-D weight"),
):
    try:
        dequant_block32_fp8(*args)
        raise AssertionError(f"{why} was accepted")
    except ValueError:
        pass
print("wrong scale geometry, wrong weight dtype and a 1-D weight are all refused")

print("\nDENSE DEQUANT TESTS PASSED")
