"""Gaudi2 E4M3 FP8 quantization for the Attention projections (wo_a).

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_woa_fp8.py``: the pure
quantization half — ``QUANTIZATION``, ``layer_selection``, ``decode_e4m3fn``,
``covering_scale``, ``encode_gaudi2``, ``decode_gaudi2``, ``prepare_rows``,
``prepare_block32_rows``.  ``WoaFP8Sidecar`` is **not** ported: it validates
their checkpoint/sidecar layout.

**Why this matters beyond its size:** it is the reference for the accuracy claim the
sidecar makes.  The format tag says exactly what is being traded — ``maximum: 240``,
``rounding: nearest-even-then-flush-fp8-subnormal-canonical-zero``, and the epilogue
``f32-product-times-weight-scale-times-activation-scale-to-bf16`` — and
``prepare_block32_rows`` returns a **measured** error record rather than trusting that.

Three details are the reason this is code and not a one-liner:

* **`covering_scale` does not use `log2`.** A rounded `log2` can pick a threshold that
  fails to cover the maximum by one ulp, which silently saturates the largest element of
  a channel.  It uses `frexp` and an exact comparison against `240/256`, so the chosen
  power of two provably covers the maximum.  It also refuses scales outside the normal
  FP32 exponent range instead of producing a denormal scale.
* **`encode_gaudi2` flushes exponent-zero results explicitly.** Gaudi2's E4M3 has no
  subnormals at this bias, so anything that rounds below `2**-6` must become canonical
  zero rather than a denormal the hardware would misread.  That flush is deliberate and
  is what the format tag names.
* **`prepare_block32_rows` keeps per-block scales.** Requantizing to a per-channel scale
  discards the K-direction block scales, so they are expanded back into the values first
  and the residual error is measured and returned — not assumed small.

The error record includes `new_zero`, which counts values that a scale change pushed to
zero: a distinguishable, irreversible loss that an aggregate error sum would hide.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import canonical_hash

QUANTIZATION = {
    "version": 1,
    "source": "e4m3fn-ue8m0-block32",
    "format": "gaudi2-e4m3-bias7",
    "maximum": 240,
    "rounding": "nearest-even-then-flush-fp8-subnormal-canonical-zero",
    "weight_scale": "per-output-channel-minimum-covering-power-of-two-f32",
    "activation_scale": "per-token-group-minimum-covering-power-of-two-f32",
    "layout": "G4-K4096-N1024",
    "epilogue": (
        "f32-product-times-weight-scale-times-activation-scale-to-bf16"
    ),
}
FINGERPRINT = canonical_hash(QUANTIZATION)

_BIAS = 7
_MAX_CODE = 240
_SUBNORMAL_FLUSH = np.float32(2**-6)


def layer_selection(path) -> dict:
    """Which backbone layers get wo_a FP8, validated as unique indices in 0..39."""
    data = (
        {"version": 1, "layers": list(range(40))}
        if not path
        else json.loads(Path(path).read_text())
    )
    if (
        set(data) != {"version", "layers"}
        or data["version"] != 1
        or not isinstance(data["layers"], list)
    ):
        raise ValueError("Invalid wo_a precision configuration")
    layers = data["layers"]
    if any(type(x) is not int or not 0 <= x < 40 for x in layers) or len(
        set(layers)
    ) != len(layers):
        raise ValueError("wo_a layers must be unique backbone layer indices")
    return {"version": 1, "layers": sorted(layers)}


def decode_e4m3fn(codes) -> np.ndarray:
    """Decode bias-7 E4M3 bytes, refusing the non-finite encodings."""
    codes = np.asarray(codes, dtype=np.uint8)
    exponent = ((codes >> 3) & 15).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    if np.any((exponent == 15) & (mantissa == 7)):
        raise ValueError("Nonfinite wo_a checkpoint encoding")
    value = np.where(
        exponent == 0,
        np.ldexp(mantissa, -9),
        np.ldexp(1 + mantissa / 8, exponent - _BIAS),
    )
    return np.where(codes & 128, -value, value).astype(np.float32)


def covering_scale(values) -> np.ndarray:
    """Exact power-of-two threshold choice, without rounded log2 decisions."""
    values = np.asarray(values, dtype=np.float32)
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Scale maxima must be finite and nonnegative")
    fraction, exponent = np.frexp(values)
    power = exponent - 8 + (fraction > np.float32(_MAX_CODE / 256))
    power = np.where(values == 0, 0, power)
    if np.any(power < -126) or np.any(power > 127):
        raise ValueError("wo_a scale must be a normal FP32 power of two")
    return np.ldexp(np.ones_like(values), power).astype(np.float32)


def encode_gaudi2(values) -> np.ndarray:
    """RNE to bias-7 E4M3, then flush exponent-zero results explicitly."""
    values = np.asarray(values, dtype=np.float32)
    if np.any(~np.isfinite(values)) or np.any(np.abs(values) > _MAX_CODE):
        raise ValueError("FP8 encoding input exceeds finite Gaudi2 range")
    absolute = np.abs(values)
    _, exponent = np.frexp(absolute)
    step = np.ldexp(np.ones_like(absolute), np.maximum(exponent - 4, -9))
    rounded = np.rint(absolute / step) * step
    fraction, exponent = np.frexp(rounded)
    mantissa = np.rint((fraction * 2 - 1) * 8).astype(np.int32)
    code = ((exponent + 6) << 3) + mantissa
    # Gaudi2 E4M3 at this bias has no subnormals; anything below 2**-6 is canonical zero.
    code = np.where(rounded < _SUBNORMAL_FLUSH, 0, code)
    code = np.where((values < 0) & (code != 0), code | 128, code)
    return code.astype(np.uint8)


def decode_gaudi2(codes) -> np.ndarray:
    """Decode only the normal/zero finite bytes that :func:`encode_gaudi2` emits."""
    codes = np.asarray(codes, dtype=np.uint8)
    if np.any((codes & 0x78) == 0x78) or np.any(
        ((codes & 0x78) == 0) & ((codes & 0x7F) != 0)
    ):
        raise ValueError("Expected normal/zero finite Gaudi2 FP8 bytes")
    return decode_e4m3fn(codes)


def prepare_rows(codes, scales):
    """Prepare aligned N rows; source and expanded temporaries stay bounded."""
    if (
        codes.dtype != np.uint8
        or codes.ndim != 2
        or codes.shape[1] != 4096
        or codes.shape[0] % 32
    ):
        raise ValueError("wo_a row blocks require uint8 [multiple-of-32,4096]")
    return prepare_block32_rows(codes, scales)


def prepare_block32_rows(codes, scales):
    """Channel-requantize a bounded, aligned block without discarding K scales.

    Returns the packed codes, the per-channel scale, and a **measured** error record.
    ``new_zero`` counts values that the scale change pushed to zero — an irreversible
    loss an aggregate error sum would hide.
    """
    if (
        codes.dtype != np.uint8
        or codes.ndim != 2
        or codes.shape[0] % 32
        or codes.shape[1] % 32
        or not codes.size
    ):
        raise ValueError(
            "Channel preparation requires nonempty block32-aligned uint8 rows"
        )
    if (
        scales.dtype != np.uint8
        or scales.shape != (codes.shape[0] // 32, codes.shape[1] // 32)
        or np.any(scales == 255)
    ):
        raise ValueError("Channel preparation requires finite UE8M0 block32 scales")
    powers = np.repeat(np.repeat(scales.astype(np.int32) - 127, 32, 0), 32, 1)
    values = np.ldexp(decode_e4m3fn(codes), powers)
    channel = covering_scale(np.max(np.abs(values), axis=1, keepdims=True))
    packed = encode_gaudi2(values / channel)
    restored = decode_gaudi2(packed) * channel
    error = restored.astype(np.float64) - values
    record = {
        "values": int(values.size),
        "changed": int(np.count_nonzero(restored != values)),
        "new_zero": int(np.count_nonzero((restored == 0) & (values != 0))),
        "source_energy": float(np.sum(values.astype(np.float64) ** 2)),
        "error_energy": float(np.sum(error**2)),
        "maximum_absolute_error": float(np.max(np.abs(error))),
        "minimum_scale": float(channel.min()),
        "maximum_scale": float(channel.max()),
        "temporary_upper_bound_bytes": int(codes.nbytes * 128),
    }
    return packed, channel, record
