"""A bf16 payload written into a wider float parameter must keep its numeric value (SERVING_PERFORMANCE.md 589).

The shard stores bf16 as int16 bit patterns because numpy has no bfloat16, and the difference between reinterpreting and
converting is the difference between loading a weight and loading its bits: 1.0 in bf16 is the int16 16256.
"""

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import _as_target_dtype


def _bits(values):
    """The int16 bit pattern an int16-read bf16 shard would hand over."""
    bf16 = torch.tensor(values, dtype=torch.bfloat16)
    return bf16.view(torch.int16).numpy()


def test_bf16_bits_into_float32_keep_their_value():
    payload = _bits([1.0, -2.0, 0.5, 3.25])
    out = _as_target_dtype(payload, torch.float32, torch)
    assert out.dtype == torch.float32, out.dtype
    assert torch.allclose(out, torch.tensor([1.0, -2.0, 0.5, 3.25])), out


def test_bf16_bits_into_bfloat16_still_reinterpret():
    payload = _bits([1.0, -2.0])
    out = _as_target_dtype(payload, torch.bfloat16, torch)
    assert out.dtype == torch.bfloat16, out.dtype
    assert torch.allclose(out.float(), torch.tensor([1.0, -2.0])), out


def test_a_genuine_int16_plane_is_not_reinterpreted():
    # The prepared operator's planes are real int16 values whose destination is int16: they must pass through unchanged.
    payload = np.array([1234, -32768, 7], dtype=np.int16)
    out = _as_target_dtype(payload, torch.int16, torch)
    assert out.dtype == torch.int16 and out.tolist() == [1234, -32768, 7], out


if __name__ == "__main__":
    test_bf16_bits_into_float32_keep_their_value()
    test_bf16_bits_into_bfloat16_still_reinterpret()
    test_a_genuine_int16_plane_is_not_reinterpreted()
    print("test bf16 widen: 3 passed")
