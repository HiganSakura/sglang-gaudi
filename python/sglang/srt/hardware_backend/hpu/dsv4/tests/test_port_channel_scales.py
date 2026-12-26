import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np
from sglang.srt.hardware_backend.hpu.dsv4 import fp8_prepare as FP
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import E2M1_VALUES

rng = np.random.default_rng(3)
N, K = 256, 256              # (K/2)*64 = 8192, divisible by 4096
packed = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
scales = rng.integers(122, 132, (N, K // 32), dtype=np.uint8)

q16, _ = prepare_q16(packed)
s16, _ = prepare_s16(scales, (N, K))
assert q16.dtype == np.dtype("<i2") and s16.dtype == np.dtype("<u2"), (q16.dtype, s16.dtype)
assert q16.shape[1] % 4096 == 0 and q16.shape[1] == s16.shape[1] * 8

bits, rec = FP.channel_scales(q16, s16)
assert bits.dtype == np.dtype("<u2") and bits.shape == (N // 128, 128), bits.shape
print(f"channel_scales OK: bits {bits.shape} dtype {bits.dtype}")

# independent recomputation of the row exponents
OFFS = np.array([-32000, -8, -7, -7, -6, -6, -5, -5], dtype=np.int64)
E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
want = np.empty((N // 128, 128), dtype=np.int64)
for b in range(N // 128):
    for r in range(128):
        row = rng  # placeholder to keep lint quiet
        rp = packed[b * 128 + r]
        exp_groups = []
        for g in range(K // 32):
            byte_lo = int(rp[(g * 32) // 2]) & 0x0F
            byte_hi = int(rp[(g * 32) // 2]) >> 4
            # E2M1 codes 8..15 are the negatives of magnitudes 0..7, so the offset table
            # is indexed by nibble & 7, not by the raw nibble.
            mx = max((int(x) & 7) for x in rp[g * 16:(g + 1) * 16])
            mx = max(mx, max(((int(x) >> 4) & 7) for x in rp[g * 16:(g + 1) * 16]))
            code = int(scales[b * 128 + r, g])
            exp_groups.append(code - 127 + int(OFFS[mx]))
        want[b, r] = max(exp_groups)
        if all(((int(x) & 7) == 0 and ((int(x) >> 4) & 7) == 0) for x in rp):
            want[b, r] = 0
got = ((bits.astype(np.int64) >> 7) & 0xFFFF) - 127
assert np.array_equal(got, want), f"exponent mismatch, max |diff| {np.abs(got - want).max()}"
print("   exponents match an independent recomputation exactly (max over group ceilings)")

# stored as (exponent + 127) << 7
assert np.array_equal(((got + 127) << 7).astype("<u2"), bits), "bits must be (exp+127)<<7"
print("   encoding is (exponent + 127) << 7")

# the derived scale must actually cover every value in the row
# one scale covers 32 K elements of the SAME row, so only the column axis repeats
expanded = np.repeat(scales.astype(np.int64) - 127, 32, axis=1)
vals = np.ldexp(E2M1_VALUES[np.stack([(packed & 0x0F), (packed >> 4)], -1).reshape(N, K)], expanded)
row_max = np.abs(vals).max(axis=1)
scaled = row_max / np.ldexp(np.ones(N), got.reshape(-1))
assert np.all(scaled <= 240.0), f"scale must cover every value, worst {scaled.max()}"
print(f"   derived scales cover every row maximum (worst ratio {scaled.max():.3f} <= 240)")

for key in ("minimum_channel_exponent", "maximum_channel_exponent",
            "minimum_nonzero_scale_delta", "zero_rows", "temporary_upper_bound_bytes"):
    assert key in rec, key
assert rec["zero_rows"] == 0, "no zero rows in this data"
assert rec["temporary_upper_bound_bytes"] > 0
print(f"   record sane: exponents [{rec['minimum_channel_exponent']}, "
      f"{rec['maximum_channel_exponent']}], zero_rows {rec['zero_rows']}")

# an all-zero row pins exponent 0
zp = packed.copy(); zp[0, :] = 0
zq, _ = prepare_q16(zp)
zb, zrec = FP.channel_scales(zq, s16)
assert int(((zb.astype(np.int64) >> 7) & 0xFFFF)[0, 0]) - 127 == 0, "zero row must use exponent 0"
assert zrec["zero_rows"] == 1, zrec["zero_rows"]
print("   an all-zero row pins its exponent to 0 and is counted")

# malformed inputs must be refused
for bad_q, bad_s in ((q16.astype(np.uint16), s16), (q16, s16.astype(np.int16)),
                     (q16[:, :2048], s16)):
    try:
        FP.channel_scales(bad_q, bad_s); raise AssertionError("malformed input must be refused")
    except ValueError:
        pass
print("   wrong dtypes and mismatched streams refused")
print("\nCHANNEL SCALES TESTS PASSED")
