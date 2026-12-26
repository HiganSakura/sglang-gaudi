"""The torch sampler ranking only a top-k-bounded batch's best candidates keeps the weights the full-vocabulary sort
keeps (so draws from the same distribution)."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers import sampler as sampler_module
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _info(top_ks, vocab_size):
    return SimpleNamespace(
        npu_top_k_top_p_eligible=all(1 <= k <= 1024 for k in top_ks),
        max_sampled_top_k=max((k for k in top_ks if k > 1), default=0),
        vocab_size=vocab_size,
    )


class TestTorchSamplerCandidates(unittest.TestCase):
    def test_candidates(self):
        self.assertEqual(sampler_module._top_k_candidates(_info([20, 1], 248320)), 32)
        self.assertEqual(sampler_module._top_k_candidates(_info([1, 1], 248320)), 16)
        self.assertEqual(sampler_module._top_k_candidates(_info([1024], 248320)), 1024)
        self.assertEqual(sampler_module._top_k_candidates(_info([20], 10)), 10)
        self.assertIsNone(sampler_module._top_k_candidates(_info([20, 1 << 30], 248320)))
        self.assertIsNone(sampler_module._top_k_candidates(_info([1025], 248320)))

    def test_same_kept_weights_as_full_sort(self):
        torch.manual_seed(0)
        vocab, rows = 4096, 6
        probs = torch.softmax(torch.randn(rows, vocab) * 3, dim=-1)
        top_ks = torch.tensor([20, 1, 50, 7, 20, 300], dtype=torch.int32)
        top_ps = torch.tensor([0.95, 1.0, 0.5, 0.9, 1.0, 0.99])
        min_ps = torch.tensor([0.0, 0.0, 0.0, 0.05, 0.0, 0.0])
        candidates = sampler_module._top_k_candidates(_info(top_ks.tolist(), vocab))
        self.assertEqual(candidates, 512)
        positions = torch.zeros(rows, dtype=torch.int64)
        for step in range(8):
            full = sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
                probs.clone(), top_ks, top_ps, min_ps, False, None, positions, return_filtered_probs=True
            )
            bounded = sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
                probs.clone(), top_ks, top_ps, min_ps, False, None, positions,
                return_filtered_probs=True, candidates=candidates,
            )
            torch.testing.assert_close(bounded[1], full[1][:, :candidates], rtol=0, atol=0)
            torch.testing.assert_close(bounded[2], full[2][:, :candidates], rtol=0, atol=0)
            self.assertEqual(int((full[1][:, candidates:] > 0).sum()), 0)
            # Each draw is a kept token of its row.
            for draws, weights, ids in ((bounded[0], bounded[1], bounded[2]), (full[0], full[1], full[2])):
                for row in range(rows):
                    kept = set(ids[row][weights[row] > 0].tolist())
                    self.assertIn(int(draws[row]), kept)

    def test_hpu_draw_is_the_stock_distribution(self):
        """The Gaudi draw (hardware_backend/hpu/sampling._draw, run eagerly on the CPU) over a grid of uniforms picks
        each token as often as the stock sampler's kept weight for it."""
        from sglang.srt.hardware_backend.hpu.sampling import _draw

        torch.manual_seed(1)
        vocab, rows, grid = 2048, 4, 4000
        logits = torch.randn(rows, vocab) * 3
        temperatures = torch.tensor([1.0, 0.7, 1.3, 1.0]).view(-1, 1)
        top_ks = torch.tensor([20, 1, 50, 7], dtype=torch.int32)
        top_ps = torch.tensor([0.95, 1.0, 0.5, 0.9])
        min_ps = torch.tensor([0.0, 0.0, 0.0, 0.05])
        probs = torch.softmax(logits / temperatures, dim=-1)
        _, weights, ids, _ = sampler_module.top_k_top_p_min_p_sampling_from_probs_torch(
            probs, top_ks, top_ps, min_ps, True, None, torch.zeros(rows, dtype=torch.int64),
            return_filtered_probs=True,
        )
        expected = torch.zeros(rows, vocab).scatter_(1, ids.long(), weights)
        expected /= expected.sum(-1, keepdim=True)
        counts = torch.zeros(rows, vocab)
        for j in range(grid):
            uniform = torch.full((rows,), (j + 0.5) / grid)
            tokens = _draw(logits, temperatures, top_ks, top_ps, min_ps, uniform, 64)
            self.assertEqual(tokens.dtype, torch.int32)
            counts[torch.arange(rows), tokens.long()] += 1
        torch.testing.assert_close(counts / grid, expected, rtol=0, atol=2.0 / grid)

        # No row bounded: the whole vocabulary ranked, the same kept weights.
        counts.zero_()
        for j in range(grid):
            uniform = torch.full((rows,), (j + 0.5) / grid)
            counts[torch.arange(rows), _draw(logits, temperatures, top_ks, top_ps, min_ps, uniform, vocab).long()] += 1
        torch.testing.assert_close(counts / grid, expected, rtol=0, atol=2.0 / grid)

    def test_hpu_plain_draw_is_the_softmax(self):
        from sglang.srt.hardware_backend.hpu.sampling import _draw_plain

        torch.manual_seed(2)
        vocab, rows, grid = 64, 3, 20000
        logits = torch.randn(rows, vocab) * 2
        temperatures = torch.tensor([1.0, 0.5, 2.0]).view(-1, 1)
        expected = torch.softmax(logits / temperatures, dim=-1)
        counts = torch.zeros(rows, vocab)
        for j in range(grid):
            tokens = _draw_plain(logits, temperatures, torch.full((rows,), (j + 0.5) / grid))
            counts[torch.arange(rows), tokens.long()] += 1
        torch.testing.assert_close(counts / grid, expected, rtol=0, atol=2.0 / grid)


if __name__ == "__main__":
    unittest.main()
