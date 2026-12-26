"""Unit coverage for the Gaudi DeepSeek-V4.1 CSA2 index selection."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import indexer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestRuntimeIndexSelectValidation(unittest.TestCase):
    def _args(self):
        return dict(
            query=torch.randn(1, 4, 8),
            weights=torch.randn(4),
            cache=torch.randn(8, 128),
            pages=torch.tensor([0]),
            positions=torch.tensor([0]),
            candidates=torch.tensor([0]),
        )

    def test_rejects_bad_ratio(self):
        with self.assertRaises(ValueError):
            indexer.runtime_index_select(ratio=4, capacity=512, **self._args())

    def test_rejects_unaligned_capacity(self):
        with self.assertRaises(ValueError):
            indexer.runtime_index_select(ratio=1, capacity=513, **self._args())

    def test_rejects_publish_and_reindex(self):
        with self.assertRaises(ValueError):
            indexer.runtime_index_select(
                ratio=1, capacity=512, reindex=True, publish_candidates=True, **self._args()
            )

    def test_rejects_wrong_hot_geometry(self):
        with self.assertRaises(ValueError):
            indexer.runtime_index_select(
                ratio=1,
                capacity=512,
                decoded_hot=torch.randn(4, 4, dtype=torch.bfloat16),
                **self._args(),
            )


if __name__ == "__main__":
    unittest.main()
