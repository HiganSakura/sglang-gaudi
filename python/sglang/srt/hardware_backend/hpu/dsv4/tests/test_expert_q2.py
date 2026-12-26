"""Two-bit experts: the refit stays MXFP4, and the q2 planes decode to exactly the refit weights."""
from __future__ import annotations

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
from sglang.srt.hardware_backend.hpu.dsv4.expert_q2 import (
    Q2_FAMILIES,
    decode_q2_fp8_bytes,
    prepare_expert_q2,
    refit_k128,
)
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import restore_expert_weight


def _projection(seed: int, n: int = 512, k: int = 1024):
    rng = np.random.default_rng(seed)
    # Gaussian weights quantized to MXFP4 the plain way: a group's scale covers its maximum.
    weights = rng.standard_normal((n, k)).astype(np.float32) * rng.uniform(0.2, 3.0, (n, 1)).astype(np.float32)
    groups = weights.reshape(n, k // 32, 32)
    exponent = np.ceil(np.log2(np.abs(groups).max(-1) / 6.0)).astype(np.int32)
    scaled = groups / np.ldexp(1.0, exponent)[..., None]
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    magnitude = np.abs(np.abs(scaled)[..., None] - levels).argmin(-1)
    nibbles = (magnitude | ((scaled < 0) << 3)).astype(np.uint8).reshape(n, k)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    q16, shape = prepare_q16(packed)
    s16, _ = prepare_s16((exponent + 127).astype(np.uint8), shape)
    return weights, q16, s16


def test_refit_keeps_mxfp4_and_halves_the_levels():
    weights, q16, s16 = _projection(0)
    refit_q, refit_s, stats = refit_k128(q16, s16, Q2_FAMILIES)
    refit_nibbles = np.concatenate((refit_q.view(np.uint8) & 7, refit_q.view(np.uint8) >> 4 & 7))
    assert np.isin(refit_nibbles, (2, 3, 6, 7)).all()
    before = restore_expert_weight(q16, s16)
    after = restore_expert_weight(refit_q, refit_s)
    relative = float(((after - before) ** 2).sum() / (before**2).sum())
    # Gaussian weights: the Lloyd-Max four-level floor is 0.1175.
    assert 0.10 < relative < 0.14 and abs(relative - stats["relative_mse"]) < 1e-3


def test_q2_planes_decode_to_the_refit_weights_exactly():
    _, q16, s16 = _projection(1)
    refit_q, refit_s, _ = refit_k128(q16, s16, Q2_FAMILIES)
    q, planes, channel = prepare_expert_q2(refit_q, refit_s)
    assert q.dtype == np.int8 and planes.dtype == np.int8
    assert q.nbytes * 2 == refit_q.nbytes and planes.shape == (512 // 256, 1024 * 8)
    encoded = torch.from_numpy(decode_q2_fp8_bytes(q, planes)).view(torch.float8_e4m3fn).float()
    scale = torch.from_numpy(channel.view(np.int16).copy()).view(torch.bfloat16).float().reshape(-1, 1)
    expected = torch.from_numpy(restore_expert_weight(refit_q, refit_s)).float()
    assert torch.equal(encoded * scale, expected)
