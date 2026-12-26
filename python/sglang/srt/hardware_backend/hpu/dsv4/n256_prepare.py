"""Load-time K128 -> N256 expert conversion with FP8 channel scales (1Cat's ``prepare_expert``).

Ported unchanged in arithmetic from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_expert_n256.py``
(``prepare_expert``, layout version 3) and ``vllm_gaudi/ops/deepseek_v41_fp8.py`` (``channel_scales``).  1Cat
converts the prepared shard's K128 Q16/S16 planes to this layout while loading, one expert at a time, so nothing
is written to disk:

* Q16 becomes N256 k-major adjacent-N nibbles (``[N/256, K*64]`` int16);
* each S16 group keeps its 256 original E8M0 bytes followed by 256 FP8 exponent offsets relative to a per-output
  channel scale, so the same planes serve the BF16 prefill operator (original scales) and the FP8 decode operator
  (offsets + ``channel``);
* ``channel`` is the minimum covering power-of-two BF16 scale per output row (``[N/256, 256]``).

The FP8 decode operator, ``custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2``, is 1Cat's
production C1 path: 0.079 ms per dependent call against the K128 operator's 0.110 (SERVING_PERFORMANCE.md 401).
"""

from __future__ import annotations

import numpy as np


def channel_scales(q16: np.ndarray, s16: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return [N/128,128] raw BF16 powers, without unpacking full weights."""
    if (
        q16.dtype != np.dtype("<i2")
        or s16.dtype != np.dtype("<u2")
        or q16.ndim != 2
        or s16.ndim != 2
        or q16.shape[0] != s16.shape[0]
        or q16.shape[1] % 4096
        or q16.shape[1] != s16.shape[1] * 8
    ):
        raise ValueError("FP8 channel preparation requires one K128 Q16/S16 expert")
    blocks, stream = q16.shape
    groups = stream // 1024
    codes = (s16.reshape(blocks, groups, 128) >> 7).astype(np.int16)
    if not ((codes >= 2) & (codes <= 254)).all():
        raise ValueError("FP8 preparation requires finite normal E8M0 source encodings")
    raw = q16.view(np.uint8).reshape(blocks, groups, 16, 128)
    maximum = np.maximum((raw & 7).max(2), ((raw >> 4) & 7).max(2))
    # ceil(log2(E2M1[code] / 240)), exactly. Zero groups never set a row range.
    offsets = np.array([-32000, -8, -7, -7, -6, -6, -5, -5], dtype=np.int16)
    exponent = (codes - 127 + offsets[maximum]).max(1)
    nonzero = maximum != 0
    exponent[np.all(~nonzero, axis=1)] = 0
    if not ((exponent >= -126) & (exponent <= 127)).all():
        raise ValueError("FP8 channel scale exceeds normal BF16 power-of-two storage")
    delta = codes - 127 - exponent[:, None, :]
    if ((delta < -5) & nonzero).any():
        raise ValueError("FP8 base-LUT decoder cannot represent this row's subnormal range")
    bits = np.ascontiguousarray(((exponent + 127) << 7).astype("<u2"))
    return bits, {"minimum_channel_exponent": int(exponent.min()), "maximum_channel_exponent": int(exponent.max())}


def prepare_expert(q16: np.ndarray, s16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert one expert's K128 ``q16`` [blocks, stream] / ``s16`` (as ``<u2``) to N256 (q, planes, channel)."""
    if np.any(s16 & 127):
        raise ValueError("Prepared scales must retain exact E8M0 encodings")
    channels, _ = channel_scales(q16, s16)
    blocks, stream = q16.shape
    if blocks % 2:
        raise ValueError("N256 expert output width must be divisible by 256")
    k = stream // 32
    n = blocks * 128
    raw = q16.view(np.uint8).reshape(blocks, k // 2, 128)
    packed = np.empty((blocks // 2, k, 128), dtype=np.uint8)
    for half in range(2):
        rows = raw[half::2]
        low = rows[..., 0::2]
        high = rows[..., 1::2]
        packed[:, 0::2, half * 64 : (half + 1) * 64] = (low & 15) | ((high & 15) << 4)
        packed[:, 1::2, half * 64 : (half + 1) * 64] = (low >> 4) | (high & 240)
    q = packed.view("<i2").reshape(n // 256, k * 64)
    codes = (s16.reshape(blocks, k // 32, 128) >> 7).astype(np.uint8)
    original = codes.reshape(blocks // 2, 2, k // 32, 128).transpose(0, 2, 1, 3).reshape(n // 256, k // 32, 256)
    channel = channels.reshape(n // 256, 256)
    channel_code = (channel >> 7).astype(np.int16)
    offsets = ((original.astype(np.int16) - channel_code[:, None, :]) * 8).astype(np.uint8)
    planes = np.concatenate((original, offsets), axis=-1).view("<i2").reshape(n // 256, k * 8)
    return q, planes, channel


def prepare_projection(q16: np.ndarray, s16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every expert of one projection: ``q16`` [E, blocks, stream] int16, ``s16`` [E, blocks, groups] 16-bit.

    Returns int16 q [E, blocks/2, stream*2], int16 planes [E, blocks/2, groups*2] and the channel scales as BF16
    bit patterns (uint16) [E, blocks/2, 256].
    """
    from concurrent.futures import ThreadPoolExecutor

    experts, blocks, stream = q16.shape
    out_q = np.empty((experts, blocks // 2, stream * 2), dtype="<i2")
    out_p = np.empty((experts, blocks // 2, s16.shape[2] * 2), dtype="<i2")
    out_c = np.empty((experts, blocks // 2, 256), dtype="<u2")
    scales = s16.view("<u2")

    def one(expert: int) -> None:
        q, planes, channel = prepare_expert(
            np.ascontiguousarray(q16[expert]), np.ascontiguousarray(scales[expert])
        )
        out_q[expert], out_p[expert], out_c[expert] = q, planes, channel

    # NumPy releases the GIL inside its array kernels, so experts convert in parallel.
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, range(experts)))
    return out_q, out_p, out_c
