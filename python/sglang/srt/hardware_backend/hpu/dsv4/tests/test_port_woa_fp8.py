import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np
from sglang.srt.hardware_backend.hpu.dsv4 import woa_fp8 as Q

rng = np.random.default_rng(0)

# --- covering_scale: the minimum covering power of two, computed without log2 ---
def brute(v):
    """Smallest power of two p with v/p <= 240, by exact exponent search.

    Smallest, not largest: the scale should push the maximum as high into the E4M3
    range as it can without exceeding 240, which is what preserves precision.  Powers
    of two are exact in float, so an exponent scan is an exact reference.
    """
    if v == 0: return 1.0
    for e in range(-300, 300):
        p = 2.0 ** e
        if v / p <= 240:
            return p
    raise AssertionError("no covering power of two found")

vals = np.array([0.0, 1e-30, 1e-6, 0.5, 1.0, 239.0, 240.0, 240.5, 241.0, 1e6, 1e30], dtype=np.float32)
got = Q.covering_scale(vals)
for v, g in zip(vals, got):
    if v == 0:
        # A zero channel pins the exponent to 0, giving scale 1.0 rather than 0 --
        # a valid choice that keeps the division well defined.
        assert g == 1.0, (v, g); continue
    assert g == brute(float(v)), f"covering_scale({v}) = {g}, brute says {brute(float(v))}"
    assert g > 0 and (np.log2(g) % 1 == 0), f"{g} must be a power of two"
    assert v / g <= 240.0, f"{v}/{g} = {v/g} exceeds 240"
print("covering_scale OK: exact minimum covering power of two across 11 magnitudes (no log2)")

# the boundary that a rounded log2 would get wrong: 240 exactly must be covered by 1.0
assert Q.covering_scale(np.array([240.0], dtype=np.float32))[0] == 1.0
assert Q.covering_scale(np.array([240.5], dtype=np.float32))[0] == 2.0
print("   boundary exact: 240 -> 1.0, 240.5 -> 2.0")

# non-finite and negative must be refused
for bad in (np.array([np.nan], dtype=np.float32), np.array([np.inf], dtype=np.float32),
            np.array([-1.0], dtype=np.float32)):
    try:
        Q.covering_scale(bad); raise AssertionError(f"{bad} must be refused")
    except ValueError:
        pass
print("   NaN, inf and negative refused")

# --- encode/decode: exact for representable values, and the flush is real ---
representable = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 240.0,
                          -0.5, -2.0, -240.0], dtype=np.float32)
codes = Q.encode_gaudi2(representable)
assert codes.dtype == np.uint8
back = Q.decode_gaudi2(codes)
assert np.array_equal(back, representable), f"representable values must round-trip exactly: {back}"
print("encode/decode OK: all representable E4M3 values round-trip exactly (incl. negatives)")

# values below 2**-6 must flush to canonical zero, not a denormal
tiny = np.array([1e-9, 1e-7, 0.001], dtype=np.float32)
assert np.all(Q.decode_gaudi2(Q.encode_gaudi2(tiny)) == 0.0), "sub-2^-6 values must flush to zero"
print("   subnormal flush works: values below 2^-6 become canonical zero")

# E4M3 has THREE mantissa bits, so 1.125/1.25/1.375/1.5 are all exactly representable
# and are not ties.  The real midpoints in [1, 2) are 1.0625, 1.1875, 1.3125, ...;
# nearest-even takes the even mantissa at a tie.
for exact in (1.125, 1.25, 1.375, 1.5, 1.75):
    v = np.array([exact], dtype=np.float32)
    assert float(Q.decode_gaudi2(Q.encode_gaudi2(v))[0]) == exact, f"{exact} is representable"
# tie at 1.0625 sits between mantissa 000 and 001 -> even (000) wins -> 1.0
assert float(Q.decode_gaudi2(Q.encode_gaudi2(np.array([1.0625], dtype=np.float32)))[0]) == 1.0
# tie at 1.1875 sits between 001 and 010 -> even (010) wins -> 1.25
assert float(Q.decode_gaudi2(Q.encode_gaudi2(np.array([1.1875], dtype=np.float32)))[0]) == 1.25
print("   all 3-bit mantissas exact; nearest-even confirmed at the 1.0625 and 1.1875 ties")

# out-of-range and non-finite inputs are refused
for bad in (np.array([241.0], dtype=np.float32), np.array([np.nan], dtype=np.float32)):
    try:
        Q.encode_gaudi2(bad); raise AssertionError("out of range must be refused")
    except ValueError:
        pass
print("   encode refuses magnitudes above 240 and non-finite input")

# non-finite byte patterns are refused on decode
for bad in (np.array([0x7F], dtype=np.uint8), np.array([0xFF], dtype=np.uint8)):
    try:
        Q.decode_e4m3fn(bad); raise AssertionError("nonfinite encoding must be refused")
    except ValueError:
        pass
print("   decode_e4m3fn refuses the NaN encodings 0x7F and 0xFF")

# --- prepare_block32_rows: keeps block scales and returns a measured record ---
rows, k = 32, 256
# random raw bytes can hit 0x7F/0xFF, which are the NaN encodings the decoder
# correctly refuses; encoding real values guarantees finite E4M3 bytes
packed = Q.encode_gaudi2(rng.uniform(-240, 240, (rows, k)).astype(np.float32))
# UB scales are per (32-row block, 32-column group), not per row per group
# wo_a is E4M3 at one byte per element, so the stream is k bytes wide and there is
# one scale per 32 columns
scales = rng.integers(120, 135, (rows // 32, k // 32), dtype=np.uint8)
out, channel, rec = Q.prepare_block32_rows(packed, scales)
assert out.shape == (rows, k) and out.dtype == np.uint8   # one byte per element
assert channel.shape == (rows, 1) and np.all(channel > 0)
assert all(np.log2(channel.ravel()) % 1 == 0), "channel scales must be powers of two"
for key in ("values", "changed", "new_zero", "source_energy", "error_energy",
            "maximum_absolute_error", "minimum_scale", "maximum_scale",
            "temporary_upper_bound_bytes"):
    assert key in rec, key
assert rec["values"] == rows * k
assert rec["maximum_absolute_error"] > 0, "requantizing should introduce some error"
assert rec["new_zero"] >= 0
print(f"prepare_block32_rows OK: measured record, max abs error {rec['maximum_absolute_error']:.3g}, "
      f"{rec['new_zero']} values pushed to zero")

# unrepresentable scales must be refused, not silently clamped
bad_scales = scales.copy(); bad_scales[0, 0] = 255
try:
    Q.prepare_block32_rows(packed, bad_scales); raise AssertionError("NaN scale must be refused")
except ValueError:
    pass
print("   a scale code of 255 (NaN) is refused")
print("\nWOA FP8 TESTS PASSED")
