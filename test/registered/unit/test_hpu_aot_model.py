"""The Gaudi AOT model's host-side tables (``hardware_backend.hpu.aot_model``) against the PyTorch path they replace."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.hpu.aot_model import _mrope_select
from sglang.srt.layers.rotary_embedding.mrope import apply_interleaved_rope
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestMropeSelect(unittest.TestCase):
    def test_gather_matches_interleaved_rope(self):
        """The compiled steps gather M-RoPE cos/sin through this table from the [T, half, 3] axis-interleaved rows;
        a wrong column silently rotates by another axis's position."""
        for sections in ([11, 11, 10], [16, 24, 24]):
            half = sum(sections)
            rotary = SimpleNamespace(rotary_dim=2 * half, mrope_section=sections, mrope_interleaved=True)
            x = torch.randn(3, 5, half)
            select = _mrope_select(rotary, device="cpu")
            gathered = x.permute(1, 2, 0).reshape(5, 3 * half).index_select(1, select)
            torch.testing.assert_close(gathered, apply_interleaved_rope(x, sections), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
