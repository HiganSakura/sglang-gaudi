"""Unit coverage for the Gaudi V4.1 KV layout and paged allocator seams."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.hpu.allocator_hpu import (
    HPUPagedTokenToKVPoolAllocator,
)
from sglang.srt.hardware_backend.hpu.dsv4.layout import select_hpu_dsv4_kv_layout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestHpuDsv4KvLayout(unittest.TestCase):
    def test_default_is_v4(self):
        with envs.SGLANG_DSV4_KV_LAYOUT.override(
            "v4"
        ), envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"):
            layout, option = select_hpu_dsv4_kv_layout()
        self.assertIs(layout, KVLayout.V4)
        self.assertIsNone(option)

    def test_explicit_v41_is_allowed_without_sm100(self):
        with envs.SGLANG_DSV4_KV_LAYOUT.override(
            "v41"
        ), envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("fp8"):
            layout, option = select_hpu_dsv4_kv_layout()
        self.assertIs(layout, KVLayout.V41)
        self.assertEqual(option, "fp8")

    def test_unknown_layout_rejected(self):
        with envs.SGLANG_DSV4_KV_LAYOUT.override("bogus"):
            with self.assertRaises(ValueError):
                select_hpu_dsv4_kv_layout()


class TestHpuPagedAllocator(unittest.TestCase):
    def _allocator(self, *, num_pages=8, page_size=4):
        return HPUPagedTokenToKVPoolAllocator(
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )

    def test_alloc_extend_starts_a_new_page(self):
        alloc = self._allocator()
        out = alloc.alloc_extend(
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            seq_lens_cpu=torch.tensor([3]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=3,
        )
        self.assertEqual(out.tolist(), [4, 5, 6])
        self.assertEqual(alloc.free_pages.tolist(), [2, 3, 4, 5, 6, 7, 8])

    def test_alloc_decode_allocates_at_page_boundary(self):
        alloc = self._allocator()
        # Page 1 is already held by the request's prefix.
        alloc.alloc_extend(
            prefix_lens=torch.tensor([0]),
            prefix_lens_cpu=torch.tensor([0]),
            seq_lens=torch.tensor([3]),
            seq_lens_cpu=torch.tensor([3]),
            last_loc=torch.tensor([-1]),
            extend_num_tokens=3,
        )
        out = alloc.alloc_decode(
            seq_lens=torch.tensor([5]),
            seq_lens_cpu=torch.tensor([5]),
            last_loc=torch.tensor([7]),
        )
        self.assertEqual(out.tolist(), [8])
        self.assertEqual(alloc.free_pages.tolist(), [3, 4, 5, 6, 7, 8])

    def test_alloc_decode_within_page(self):
        alloc = self._allocator()
        out = alloc.alloc_decode(
            seq_lens=torch.tensor([4]),
            seq_lens_cpu=torch.tensor([4]),
            last_loc=torch.tensor([6]),
        )
        self.assertEqual(out.tolist(), [7])
        # No new page consumed.
        self.assertEqual(alloc.free_pages.tolist(), list(range(1, 9)))


if __name__ == "__main__":
    unittest.main()
