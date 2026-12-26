"""MXFP4 weight decoding: E2M1 nibbles and E8M0 group-32 scales.

The weight format behind ``custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2`` and the
other MXFP4 kernels.  The Synapse kernels consume the prepared Gaudi lane layout directly;
here the layout is first inverted with ``checkpoint_layout.restore_q16``/``restore_s16``
(which this tree already had) and then decoded with ordinary arithmetic.

**The E2M1 value set is not a formula, it is a table**, and the table is preserved exactly
from 1Cat's ``_MXFP4_FP8_E4M3_BITS``: the 16 codes as E4M3 bytes
(``0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C`` and their sign-flipped counterparts).
That byte sequence encodes ``0, 0.5, 1, 1.5, 2, 3, 4, 6`` and the negatives — an
irregular set, not ``2^k`` steps, which is why it cannot be computed. The original stores
it as *bytes and reinterprets them as bf16*, because the kernel reads it as a byte lookup;
here it is written as the float values it denotes, which is what the arithmetic needs.

**The scale is E8M0**: one byte per 32 weights, value ``2^(code - 127)``. A scale code of
255 is NaN and is rejected by the layout validators, so decoding does not need to handle
it — but a decoded NaN would propagate silently into every weight of its group, which is
why the rejection is upstream and explicit rather than left to propagate.
"""

from __future__ import annotations

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import restore_q16, restore_s16

__all__ = [
    "E2M1_VALUES",
    "decode_mxfp4_nibbles",
    "decode_e8m0_scales",
    "dequantize_mxfp4",
    "restore_expert_weight",
]

# The 16 E2M1 codes in order: 0, .5, 1, 1.5, 2, 3, 4, 6 and their negatives.
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_SCALE_GROUP = 32
_E8M0_BIAS = 127


def decode_mxfp4_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack ``[..., K/2]`` bytes into ``[..., K]`` E2M1 values, low nibble first."""
    packed = np.asarray(packed)
    if packed.dtype != np.uint8:
        raise ValueError("packed MXFP4 weights must be uint8 bytes")
    low = (packed & 0x0F).astype(np.int64)
    high = ((packed >> 4) & 0x0F).astype(np.int64)
    # Interleave: byte b holds element 2b in the low nibble and 2b+1 in the high nibble.
    codes = np.stack((low, high), axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return E2M1_VALUES[codes]


def decode_e8m0_scales(codes: np.ndarray) -> np.ndarray:
    """Decode ``2^(code-127)`` per group; 255 (NaN) is rejected, not propagated."""
    codes = np.asarray(codes)
    if codes.dtype != np.uint8:
        raise ValueError("E8M0 scales must be uint8 codes")
    if np.any(codes == 255):
        raise ValueError("E8M0 scale code 255 is NaN and cannot be decoded")
    return np.ldexp(np.ones(codes.shape, dtype=np.float32), codes.astype(np.int32) - _E8M0_BIAS)


def dequantize_mxfp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Full MXFP4 dequantization: nibble values times their group-32 scale."""
    values = decode_mxfp4_nibbles(packed)
    expanded = np.repeat(decode_e8m0_scales(scales), _SCALE_GROUP, axis=-1)
    if expanded.shape != values.shape:
        raise ValueError(
            f"scale expansion {expanded.shape} does not match values {values.shape}"
        )
    return values * expanded


def restore_expert_weight(q16, s16) -> np.ndarray:
    """Dequantize one expert from the prepared Gaudi Q16/S16 layout to ``[N, K]`` BF16.

    ``q16`` is ``[N/128, (K/2)*64]`` and ``s16`` is ``[N/128, (K/32)*128]``, the lane
    layouts the kernels consume.  ``restore_q16``/``restore_s16`` invert them to
    ``[N, K/2]`` packed bytes and ``[N, K/32]`` scale codes first.
    """
    q16 = np.asarray(q16)
    s16 = np.asarray(s16)
    if q16.ndim != 2 or s16.ndim != 2:
        raise ValueError("prepared expert weights must be rank two")
    blocks, stream = q16.shape
    if stream % 4096:
        raise ValueError("Q16 stream must be a whole number of K128 blocks")
    n = blocks * 128
    # s16 carries one E8M0 byte per 32 K elements for each of its 128 rows, so its stream
    # is (K/32)*128 wide and K = (stream/128) * 32.
    if s16.shape[1] % 128:
        raise ValueError("S16 stream must be a whole number of K32 groups")
    k = (s16.shape[1] // 128) * _SCALE_GROUP
    packed = restore_q16(q16, (n, k))
    codes = restore_s16(s16, (n, k))
    return dequantize_mxfp4(packed, codes)
