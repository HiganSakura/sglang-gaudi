"""The Gaudi BF16 routed experts (``hardware_backend.hpu.moe_bf16``) against ``moe_forward_native``.

Both forms (gathered weights for a few tokens, every expert for many) are reformulations of the per-expert loop;
these cases pin them to it. Set ``SGLANG_TEST_DEVICE=hpu`` to run on a Gaudi card.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.hpu import moe_bf16
from sglang.srt.layers.moe.fused_moe_native import moe_forward_native
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

DEVICE = os.environ.get("SGLANG_TEST_DEVICE", "cpu")
if DEVICE == "hpu":
    import habana_frameworks.torch  # noqa: F401

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 24, 4, 48, 20
_CONFIG = SimpleNamespace(
    activation="silu",
    apply_router_weight_on_input=False,
    gemm1_alpha=None,
    gemm1_clamp_limit=None,
)


def _case(tokens: int, dtype: torch.dtype, seed: int):
    generator = torch.Generator().manual_seed(seed)
    w13 = torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator) / HIDDEN**0.5
    w2 = torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator) / INTERMEDIATE**0.5
    x = torch.randn(tokens, HIDDEN, generator=generator)
    logits = torch.randn(tokens, EXPERTS, generator=generator)
    topk_weights, topk_ids = logits.softmax(dim=-1).topk(TOP_K, dim=-1)
    return x.to(dtype), w13.to(dtype), w2.to(dtype), topk_ids.int(), topk_weights


def _reference(x, w13, w2, topk_ids, topk_weights):
    layer = SimpleNamespace(num_experts=EXPERTS, w13_weight=w13, w2_weight=w2)
    return moe_forward_native(layer, x, (topk_weights, topk_ids, None), _CONFIG)


def _routed(x, w13, w2, topk_ids, topk_weights):
    out = moe_bf16.routed_experts(
        hidden_states=x.to(DEVICE),
        w13=w13.to(DEVICE),
        w2=w2.to(DEVICE),
        topk_ids=topk_ids.to(DEVICE),
        topk_weights=topk_weights.to(DEVICE),
    )
    return out.cpu()


class TestRoutedExperts(unittest.TestCase):
    def test_both_forms_match_the_expert_loop(self):
        """1 and GATHER_MAX_TOKENS tokens gather; one more, and a count past one block, run every expert."""
        for tokens in (
            1,
            moe_bf16.GATHER_MAX_TOKENS,
            moe_bf16.GATHER_MAX_TOKENS + 1,
            moe_bf16.DENSE_BLOCK_TOKENS + 37,
        ):
            case = _case(tokens, torch.float32, seed=tokens)
            expected = _reference(*case)
            actual = _routed(*case)
            self.assertEqual(actual.shape, expected.shape)
            self.assertLess((actual - expected).abs().max().item(), 2e-5, f"{tokens=}")

    def test_bfloat16_stays_within_rounding_of_the_expert_loop(self):
        for tokens in (3, moe_bf16.GATHER_MAX_TOKENS + 5):
            case = _case(tokens, torch.bfloat16, seed=100 + tokens)
            expected = _reference(*case).float()
            actual = _routed(*case).float()
            self.assertEqual(actual.dtype, expected.dtype)
            error = (actual - expected).abs().max().item()
            self.assertLess(error, 0.02 * expected.abs().max().item(), f"{tokens=}")

    def test_an_unrouted_expert_that_overflows_does_not_reach_the_output(self):
        """Running every expert computes products for experts a token did not route to; those may be inf."""
        tokens = moe_bf16.GATHER_MAX_TOKENS + 8
        x, w13, w2, _, topk_weights = _case(tokens, torch.bfloat16, seed=7)
        unrouted = EXPERTS - 1
        topk_ids = torch.stack([torch.randperm(unrouted)[:TOP_K] for _ in range(tokens)]).int()
        w13[unrouted] = 1e30
        w2[unrouted] = 1e30
        actual = _routed(x, w13, w2, topk_ids, topk_weights).float()
        self.assertTrue(torch.isfinite(actual).all().item())
        expected = _reference(x, w13, w2, topk_ids, topk_weights).float()
        self.assertLess((actual - expected).abs().max().item(), 0.02 * expected.abs().max().item())

    def test_the_traced_route_leaves_host_tensors_to_the_dispatcher(self):
        """A CPU reference run on a Gaudi host must keep ``moe_forward_native``: it is what the card is checked
        against, so the route bound for compiled decode parts declines tensors that are not on a card."""
        layer = SimpleNamespace(moe_runner_config=_CONFIG, moe_ep_size=1, moe_tp_size=1, hpu_table_moe=None)
        moe_bf16.bind(layer)
        x, _, _, topk_ids, topk_weights = _case(2, torch.bfloat16, seed=3)
        self.assertIsNone(layer.hpu_table_moe(x, (topk_weights, topk_ids, None)))


if __name__ == "__main__":
    unittest.main()
