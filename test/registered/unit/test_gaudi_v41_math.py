"""CPU tests for the Gaudi DeepSeek-V4.1 arithmetic (codecs and RoPE)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.hpu import native as native_module
from sglang.srt.hardware_backend.hpu.dsv4 import math as dsv4_math
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestRotaryTable(unittest.TestCase):
    def test_shape_and_closed_form(self):
        table = dsv4_math.rotary_table(64, 8, 10000.0)
        self.assertEqual(table.shape, (8, 32, 2))
        freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        angles = torch.outer(torch.arange(8, dtype=torch.float32), freq)
        self.assertTrue(torch.allclose(table[..., 0], torch.cos(angles), atol=1e-6))
        self.assertTrue(torch.allclose(table[..., 1], torch.sin(angles), atol=1e-6))

    def test_torch_rope_round_trip(self):
        table = dsv4_math.rotary_table(64, 8, 10000.0)
        value = torch.randn(3, 64)
        positions = torch.tensor([0, 3, 7])
        rotated = dsv4_math._apply_rope_torch(value, positions, table)
        self.assertFalse(torch.allclose(rotated, value))
        restored = dsv4_math._apply_rope_torch(rotated, positions, table, inverse=True)
        self.assertTrue(torch.allclose(restored, value, atol=1e-5))


class TestNativeFallbackLogging(unittest.TestCase):
    def test_unavailable_extension_warns_once(self):
        with (
            patch.object(dsv4_math, "_native_ready", None),
            patch.object(native_module, "load", side_effect=RuntimeError("missing")),
        ):
            with self.assertLogs(dsv4_math.logger, level="WARNING") as logs:
                self.assertFalse(dsv4_math._ensure_native())
        self.assertEqual(sum("fall back" in line for line in logs.output), 1)

    def test_missing_op_warns_once(self):
        name = "custom_deepseek_v41_absent_gaudi2"
        with (
            patch.object(dsv4_math, "_ensure_native", return_value=True),
            patch.object(dsv4_math, "_missing_ops", set()),
            patch.object(torch.ops, "custom_op", SimpleNamespace(), create=True),
            self.assertLogs(dsv4_math.logger, level="WARNING") as logs,
        ):
            self.assertFalse(dsv4_math._has_op(name))
            self.assertFalse(dsv4_math._has_op(name))
        self.assertEqual(sum(name in line for line in logs.output), 1)


class TestCodecs(unittest.TestCase):
    def test_e4m3_round_trip_exact_values(self):
        values = torch.tensor([0.0, 1.0, 2.0, 0.5, 0.25, -1.0], dtype=torch.float32)
        code = dsv4_math.e4m3_encode(values)
        recovered = dsv4_math.e4m3_decode(code)
        self.assertTrue(torch.allclose(recovered, values))

    def test_fp4_codec_shapes_and_round_trip(self):
        value = torch.randn(4, 64, dtype=torch.bfloat16)
        packed = dsv4_math.pack_fp4(value, 16)
        self.assertEqual(packed.shape[-1], 64 // 2 + 64 // 16)
        unpacked = dsv4_math.unpack_fp4(packed, 64, 16)
        self.assertEqual(unpacked.shape, value.shape)

    def test_swa_codec_shapes(self):
        value = torch.randn(4, 64, dtype=torch.bfloat16)
        packed = dsv4_math.pack_swa(value)
        self.assertEqual(packed.shape[-1], 64 * 33 // 32)
        unpacked = dsv4_math.unpack_swa(packed, 64)
        self.assertEqual(unpacked.shape, value.shape)

    def test_quantize_activation_shape(self):
        value = torch.randn(4, 64, dtype=torch.bfloat16)
        self.assertEqual(dsv4_math.quantize_activation(value).shape, value.shape)


class TestNormAndHc(unittest.TestCase):
    def test_rms_norm_matches_manual(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        weight = torch.randn(64)
        got = dsv4_math.rms_norm(x, weight, 1e-6)
        ref = (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            * weight
        )
        self.assertTrue(torch.allclose(got.float(), ref, atol=5e-2, rtol=5e-2))

    def test_final_rms_norm_cpu_matches_rms_norm(self):
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        weight = torch.randn(128)
        self.assertTrue(
            torch.allclose(
                dsv4_math.final_rms_norm(x, weight, 1e-6),
                dsv4_math.rms_norm(x, weight, 1e-6),
            )
        )

    def test_hc_post_shape(self):
        value = torch.randn(4, 512)
        residual = torch.randn(4, 4, 512)
        post = torch.rand(4, 4)
        comb = torch.softmax(torch.randn(4, 4, 4), -1)
        self.assertEqual(
            dsv4_math.hc_post(value, residual, post, comb).shape, residual.shape
        )


if __name__ == "__main__":
    unittest.main()
