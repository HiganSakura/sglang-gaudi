"""``fused_topk_torch_native`` with softmax scoring and renormalization: the top-k of the logits and a k-wide softmax
against the full-width softmax, top-k and renormalization it replaces - the same experts, in the same order, ties
included (BF16 router logits tie at the top-k boundary often), and the same weights to FP32 rounding."""

import unittest

import torch

from sglang.srt.layers.moe.topk import fused_topk_torch_native
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reference(logits: torch.Tensor, topk: int):
    weights, ids = torch.topk(logits.float().softmax(dim=-1), topk, dim=-1)
    return weights / (weights.sum(dim=-1, keepdim=True) + 1e-20), ids


class TestTopkSoftmaxRenormalize(unittest.TestCase):
    def test_matches_full_softmax(self):
        generator = torch.Generator().manual_seed(0)
        for tokens, experts, topk in ((1, 256, 8), (8, 256, 8), (64, 128, 4)):
            logits = (torch.randn(tokens, experts, generator=generator) * 3).to(torch.bfloat16)
            # Ties at and around the boundary: BF16 logits coarsened to a 0.25 grid.
            logits[: tokens // 2] = (logits[: tokens // 2].float() * 4).round().div(4).to(torch.bfloat16)
            hidden = torch.zeros(tokens, 16)
            weights, ids = fused_topk_torch_native(hidden, logits, topk, renormalize=True)
            expected_weights, expected_ids = _reference(logits, topk)
            with self.subTest(tokens=tokens, experts=experts, topk=topk):
                torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
                torch.testing.assert_close(weights, expected_weights, rtol=1e-6, atol=1e-7)

    def test_without_renormalize_unchanged(self):
        logits = torch.randn(4, 64)
        weights, ids = fused_topk_torch_native(torch.zeros(4, 8), logits, 6, renormalize=False)
        expected_weights, expected_ids = torch.topk(logits.softmax(dim=-1), 6, dim=-1)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
