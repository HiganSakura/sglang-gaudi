import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[0]) if False else "/tmp")
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import (
    dequantize_mxfp4, restore_expert_weight, E2M1_VALUES)

# E2M1 table sanity: 0, .5, 1, 1.5, 2, 3, 4, 6 and negatives
assert list(E2M1_VALUES[:8]) == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], E2M1_VALUES[:8]
assert list(E2M1_VALUES[8:]) == [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
print("E2M1 table OK:", E2M1_VALUES[:8].tolist())

# round trip: random MXFP4 weight -> prepare -> restore -> compare
rng = np.random.default_rng(7)
N, K = 256, 4096                      # two 128-row blocks, K a multiple of 128
packed = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)   # random nibbles
codes = rng.integers(120, 135, (N, K // 32), dtype=np.uint8)  # normal E8M0 scales
want = dequantize_mxfp4(packed, codes)

q16, logical = prepare_q16(packed)
s16, normal = prepare_s16(codes, logical)
assert logical == (N, K), logical
assert q16.shape == (N // 128, (K // 2) * 64), q16.shape
assert s16.shape == (N // 128, (K // 32) * 128), s16.shape
assert normal, "scales in [120,135) must be representable"
print("prepare layout OK: q16", q16.shape, "s16", s16.shape, "normal", normal)

got = restore_expert_weight(q16, s16)
assert got.shape == (N, K), got.shape
assert np.array_equal(got, want), f"round trip mismatch, max |diff|={np.abs(got-want).max()}"
print(f"ROUND TRIP EXACT: dequantize -> prepare_q16/prepare_s16 -> restore == original ({N}x{K})")
print("\nMXFP4 TESTS PASSED")
