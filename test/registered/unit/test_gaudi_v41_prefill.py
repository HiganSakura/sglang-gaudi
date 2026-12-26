"""CPU tests for the Gaudi DeepSeek-V4.1 prefill workspaces."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import prefill
from sglang.srt.hardware_backend.hpu.dsv4.math import pack_swa
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestPrefillMainWorkspace(unittest.TestCase):
    def test_appends_and_offsets_selections(self):
        ratio = 2
        packed = torch.randint(0, 256, (128, 288), dtype=torch.uint8)
        table = torch.zeros(4, dtype=torch.int32)
        table[0] = 1
        cache = torch.zeros(3, 512, dtype=torch.bfloat16)
        indices = torch.full((2, 4), 7, dtype=torch.int32)
        selected = torch.tensor([[0, -1], [1, 2]], dtype=torch.int32)
        logical = torch.tensor([0, 1], dtype=torch.int32)
        new_cache, new_indices = prefill.prefill_main_workspace(
            packed, table, cache, indices, selected, logical, ratio
        )
        self.assertEqual(tuple(new_cache.shape), (3 + 2, 512))
        self.assertEqual(tuple(new_indices.shape), (2, 6))
        # selected >= 0 is shifted by the existing cache length (3); -1 stays.
        self.assertEqual(new_indices[0].tolist(), [7, 7, 7, 7, 3, -1])
        self.assertEqual(new_indices[1].tolist(), [7, 7, 7, 7, 4, 5])


class TestPrefillSwaWorkspace(unittest.TestCase):
    def test_window_and_ring_tail(self):
        window, ring_rows, tokens = 4, 8, 3
        kv = torch.randn(tokens, 512, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1, 2], dtype=torch.int32)
        swa = torch.zeros(ring_rows, 528, dtype=torch.uint8)
        window_offsets = torch.arange(window, dtype=torch.int32)
        cache, indices = prefill.prefill_swa_workspace(
            kv, positions, swa, window_offsets, None, 0
        )
        self.assertEqual(tuple(cache.shape), (window - 1 + tokens, 512))
        self.assertEqual(tuple(indices.shape), (tokens, window))
        self.assertEqual(
            indices.tolist(),
            [[-1, -1, -1, 3], [-1, -1, 3, 4], [-1, 3, 4, 5]],
        )
        # The unique ring tail was committed.
        self.assertFalse(torch.equal(swa[0], torch.zeros_like(swa[0])))
        self.assertTrue(torch.equal(swa[3], torch.zeros_like(swa[3])))


if __name__ == "__main__":
    unittest.main()
