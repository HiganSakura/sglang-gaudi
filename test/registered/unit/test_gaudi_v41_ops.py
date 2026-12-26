"""Unit coverage for the native Gaudi DeepSeek-V4.1 operator wrappers."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import ops
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_OP = "sglang.srt.hardware_backend.hpu.native.op"


def _recorder():
    calls = {}

    def fake_op(name):
        def op(*args, **kwargs):
            calls["name"] = name
            calls["args"] = args
            calls["kwargs"] = kwargs
            return "result"

        return op

    return calls, fake_op


class TestNativeOpWrappers(unittest.TestCase):
    def test_attention_norm_forwards(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            out = ops.attention_norm(torch.randn(2, 8), torch.randn(8), 1e-6)
        self.assertEqual(out, "result")
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_attention_norm_bf16_gaudi2"
        )
        self.assertEqual(calls["args"][2], 1e-6)

    def test_kv_norm_rope_casts_positions(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.kv_norm_rope(
                torch.randn(1, 8),
                torch.randn(8),
                torch.tensor([3]),
                torch.randn(4, 4),
                1e-6,
            )
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_kv_norm_rope_bf16_gaudi2"
        )
        self.assertEqual(calls["args"][2].dtype, torch.int32)

    def test_prefill_mla_forwards(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.prefill_mla(
                torch.randn(2, 1, 8),
                torch.randn(4, 8),
                torch.tensor([[0, 1]], dtype=torch.int32),
                torch.randn(1),
                torch.tensor(8**-0.5),
                torch.tensor([2]),
            )
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_prefill_mla_mme_gaudi2"
        )

    def test_prefill_q_projection_rope_casts_positions(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.prefill_q_projection_rope(
                torch.randn(4, 64),
                torch.randn(4, 64),
                torch.randn(4),
                torch.tensor([0, 1, 2, 3]),
                torch.randn(4, 64),
            )
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_prefill_q_projection_rope_gaudi2"
        )
        self.assertEqual(calls["args"][3].dtype, torch.int32)

    def test_dense_fp8_forwards(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.dense_fp8(torch.randn(2, 4), torch.randn(8, 4), torch.randn(1))
        self.assertEqual(calls["name"], "custom_deepseek_v41_dense_fp8_gaudi2")

    def test_index_reduce_bf16_forwards(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.index_reduce_bf16(
                torch.randn(2, 4, 8), torch.randn(4), torch.tensor([1]), 2
            )
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_index_reduce_bf16_gaudi2"
        )
        self.assertEqual(calls["args"][3], 2)

    def test_index_scores_forwards(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.index_scores(
                torch.randn(1, 4, 8),
                torch.randn(4),
                torch.randn(8, 128),
                torch.tensor([0]),
                torch.tensor([0]),
                torch.tensor([0]),
                1,
                0,
                512,
            )
        self.assertEqual(
            calls["name"], "custom_deepseek_v41_index_scores_gaudi2"
        )

    def test_mla_casts_scalars_to_int(self):
        calls, fake = _recorder()
        with patch(_OP, side_effect=fake):
            ops.mla(
                torch.randn(1, 1, 8),
                torch.randn(4, 8),
                torch.randn(4, 8),
                torch.tensor([[0]], dtype=torch.int32),
                torch.randn(1),
                torch.tensor(8**-0.5),
                torch.tensor([1]),
                torch.tensor([1]),
                torch.tensor([0]),
                1,
                2,
                0,
            )
        self.assertEqual(calls["name"], "custom_deepseek_v41_mla_mme_gaudi2")
        self.assertIsInstance(calls["args"][9], int)
        self.assertIsInstance(calls["args"][10], int)


if __name__ == "__main__":
    unittest.main()
