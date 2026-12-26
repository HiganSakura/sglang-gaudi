"""CPU tests for the Gaudi DeepSeek-V4.1 per-rank expert window.

The served EP8 path masks: every expert this rank does not own is rewritten to
expert 0 with a zero routing weight and *computed anyway*, so all eight ranks
run six full-width experts per token instead of the ~0.75 each owns.  The
window replaces that with the mechanism the vendor operator already has --
global routing ids plus ``experts_min``/``experts_max`` -- so an unowned expert
costs nothing.

What a CPU can check is the arithmetic, and the one property the whole scheme
rests on: that the eight per-rank windows partition the routing table, and that
summing each rank's windowed contribution reproduces the dense result.  Whether
the Gaudi kernel *skips* an out-of-window id rather than clamping it is a device
question, which is why ``CLAMP`` exists as the arm that is correct either way.
"""

from __future__ import annotations

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.hpu import moe
from sglang.srt.hardware_backend.hpu.ep_window import (
    ExpertWindowMode,
    expert_window,
    to_local_expert_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

GLOBAL_EXPERTS = 384
EP_SIZE = 8
LOCAL_EXPERTS = GLOBAL_EXPERTS // EP_SIZE
TOP_K = 6
HIDDEN = 8


def _fake_layer(num_experts: int, ep_size, ep_rank: int = 0) -> torch.nn.Module:
    """One rank's routed experts, small enough for a CPU test."""
    layer = torch.nn.Module()
    layer.moe_ep_size = ep_size
    layer.moe_ep_rank = ep_rank
    layer.w13_weight = torch.randint(0, 256, (num_experts, 4, 8), dtype=torch.uint8)
    layer.w2_weight = torch.randint(0, 256, (num_experts, 3, 8), dtype=torch.uint8)
    layer.w13_weight_scale_inv = torch.randint(
        2, 255, (num_experts, 4, 1), dtype=torch.uint8
    )
    layer.w2_weight_scale_inv = torch.randint(
        2, 255, (num_experts, 3, 1), dtype=torch.uint8
    )
    return layer


def _weights(mode: ExpertWindowMode, ep_rank: int = 0, ep_size=EP_SIZE):
    """Build one rank's operand block under a given window mode."""
    prepared = moe._PREPARED_MOE
    saved_mode = moe.EXPERT_WINDOW_MODE
    moe._PREPARED_MOE = False
    moe.EXPERT_WINDOW_MODE = mode
    try:
        return moe.HpuMxfp4MoeWeights(_fake_layer(LOCAL_EXPERTS, ep_size, ep_rank))
    finally:
        moe._PREPARED_MOE = prepared
        moe.EXPERT_WINDOW_MODE = saved_mode


class TestExpertWindowArithmetic(unittest.TestCase):
    def test_the_eight_windows_partition_the_routing_table(self):
        # The property the scheme rests on: every global expert is owned by
        # exactly one rank.  An off-by-one here silently drops or double-counts
        # an expert, and the all-reduce sum would still be finite.
        covered = []
        for rank in range(EP_SIZE):
            low, high = expert_window(
                ep_rank=rank, num_local_experts=LOCAL_EXPERTS, global_ids=True
            )
            self.assertEqual(low, rank * LOCAL_EXPERTS)
            self.assertEqual(high, low + LOCAL_EXPERTS - 1)
            covered.extend(range(low, high + 1))
        self.assertEqual(sorted(covered), list(range(GLOBAL_EXPERTS)))

    def test_window_off_is_the_call_this_tree_has_always_made(self):
        # The default path must present the operator with exactly the arguments
        # it saw before the window existed: experts_min 0, experts_max E-1.
        self.assertEqual(
            expert_window(
                ep_rank=3, num_local_experts=LOCAL_EXPERTS, global_ids=False
            ),
            (0, LOCAL_EXPERTS - 1),
        )

    def test_local_ids_from_a_real_window_subtract_the_offset(self):
        # 144 and 191 are rank 3's first and last; 0 is below the window and
        # 383 above it.  Which local slot an out-of-window id lands on is
        # arbitrary - it is clamped to the ends and its weight is zero, so it
        # contributes nothing - but the zeroing is the part that must hold.
        ids = torch.tensor([[144, 191, 0, 383]], dtype=torch.int64)
        weights = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
        local, routed = to_local_expert_ids(
            ids, weights, experts_min=144, num_local_experts=LOCAL_EXPERTS
        )
        self.assertEqual(local.tolist(), [[0, 47, 0, 47]])
        self.assertTrue((local >= 0).all() and (local < LOCAL_EXPERTS).all())
        self.assertEqual(routed.tolist(), [[1.0, 2.0, 0.0, 0.0]])

    def test_the_minus_one_sentinel_still_lands_on_a_zero_weighted_expert_zero(self):
        # experts_min 0 plus the dispatcher's -1 is the masking path, and it has
        # to keep behaving exactly as it did: the same arithmetic serves both.
        ids = torch.tensor([[0, -1, 47, -1]], dtype=torch.int64)
        weights = torch.tensor([[1.0, 0.5, 0.25, 0.125]])
        local, routed = to_local_expert_ids(
            ids, weights, experts_min=0, num_local_experts=LOCAL_EXPERTS
        )
        self.assertEqual(local.tolist(), [[0, 0, 47, 0]])
        self.assertEqual(routed.tolist(), [[1.0, 0.0, 0.25, 0.0]])

    def test_dtype_and_device_survive_the_rewrite(self):
        ids = torch.tensor([[144, 400]], dtype=torch.int32)
        weights = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
        local, routed = to_local_expert_ids(
            ids, weights, experts_min=144, num_local_experts=LOCAL_EXPERTS
        )
        self.assertEqual(local.dtype, torch.int32)
        self.assertEqual(routed.dtype, torch.bfloat16)
        self.assertEqual(local.device, ids.device)

    def test_inputs_are_not_mutated(self):
        ids = torch.tensor([[144, 383]], dtype=torch.int64)
        weights = torch.tensor([[1.0, 2.0]])
        before = (ids.clone(), weights.clone())
        local, routed = to_local_expert_ids(
            ids, weights, experts_min=144, num_local_experts=LOCAL_EXPERTS
        )
        self.assertIsNot(local, ids)
        self.assertIsNot(routed, weights)
        self.assertTrue(torch.equal(ids, before[0]))
        self.assertTrue(torch.equal(weights, before[1]))


class TestWindowedSumIdentity(unittest.TestCase):
    """Eight windowed ranks must sum to the dense result.

    This is the assertion that makes the change meaningful without a device: it
    models what the operator does with ``experts_min``/``experts_max`` and
    checks the all-reduce identity the EP serve depends on.  A wrong
    ``experts_min`` convention -- an offset applied twice, or not at all --
    fails here and nowhere else on a CPU.
    """

    @staticmethod
    def _expert(eid: int, x: torch.Tensor) -> torch.Tensor:
        # Deterministic per-expert map, distinct for every global id.
        return x * (eid + 1)

    def _windowed(self, x, ids, weights, *, experts_min, experts_max):
        """What the operator computes for one rank: in-window slots only."""
        out = torch.zeros_like(x)
        for token in range(ids.shape[0]):
            for slot in range(ids.shape[1]):
                eid = int(ids[token, slot])
                if experts_min <= eid <= experts_max:
                    out[token] += weights[token, slot] * self._expert(eid, x[token])
        return out

    def test_eight_windows_sum_to_the_dense_result(self):
        torch.manual_seed(0)
        tokens = 6  # a speculative verify's width, where the mask costs most
        x = torch.randn(tokens, HIDDEN)
        ids = torch.randint(0, GLOBAL_EXPERTS, (tokens, TOP_K))
        weights = torch.rand(tokens, TOP_K)

        dense = torch.zeros_like(x)
        for token in range(tokens):
            for slot in range(TOP_K):
                dense[token] += weights[token, slot] * self._expert(
                    int(ids[token, slot]), x[token]
                )

        summed = torch.zeros_like(x)
        for rank in range(EP_SIZE):
            low, high = expert_window(
                ep_rank=rank, num_local_experts=LOCAL_EXPERTS, global_ids=True
            )
            summed += self._windowed(x, ids, weights, experts_min=low, experts_max=high)

        torch.testing.assert_close(summed, dense)

    def test_clamp_and_window_agree_when_the_kernel_skips(self):
        # CLAMP re-adds experts_min so its ids stay global and in-window; a
        # kernel that honours the window must then see the same contribution as
        # WINDOW.  If this ever diverges, CLAMP is not the safe arm it claims.
        torch.manual_seed(1)
        tokens = 6
        x = torch.randn(tokens, HIDDEN)
        ids = torch.randint(0, GLOBAL_EXPERTS, (tokens, TOP_K))
        weights = torch.rand(tokens, TOP_K)
        rank = 3
        low, high = expert_window(
            ep_rank=rank, num_local_experts=LOCAL_EXPERTS, global_ids=True
        )

        local, routed = to_local_expert_ids(
            ids, weights, experts_min=low, num_local_experts=LOCAL_EXPERTS
        )
        clamp_ids = local + low

        window_out = self._windowed(x, ids, weights, experts_min=low, experts_max=high)
        clamp_out = self._windowed(
            x, clamp_ids, routed, experts_min=low, experts_max=high
        )
        torch.testing.assert_close(clamp_out, window_out)


class TestOperatorArguments(unittest.TestCase):
    """What actually reaches the operator, which nothing asserted before."""

    def _record(self, mode: ExpertWindowMode, ep_rank: int):
        weights = _weights(mode, ep_rank=ep_rank)
        seen = {}

        def recorder(*args, **kwargs):
            seen["experts_min"] = args[-2]
            seen["experts_max"] = args[-1]
            seen["ids"] = args[1]
            return torch.zeros(1, HIDDEN)

        fused, lazy = moe._fused_mxfp4_moe, moe._lazy_mode
        moe._fused_mxfp4_moe, moe._lazy_mode = recorder, lambda: True
        try:
            ids = torch.tensor([[144, 191, 0, 383, 145, 146]], dtype=torch.int64)
            routing = torch.ones(1, TOP_K)
            ids, routing = weights.route_for_generic_op(ids, routing)
            moe.mxfp4_moe(torch.zeros(1, HIDDEN), routing, ids, weights)
        finally:
            moe._fused_mxfp4_moe, moe._lazy_mode = fused, lazy
        return seen

    def test_window_mode_passes_this_ranks_window_and_global_ids(self):
        seen = self._record(ExpertWindowMode.WINDOW, ep_rank=3)
        self.assertEqual(seen["experts_min"], 144)
        self.assertEqual(seen["experts_max"], 191)
        # Global ids reach the operator untouched; that is the whole point.
        self.assertEqual(seen["ids"].tolist(), [[144, 191, 0, 383, 145, 146]])

    def test_off_mode_passes_the_arguments_it_always_did(self):
        seen = self._record(ExpertWindowMode.OFF, ep_rank=3)
        self.assertEqual(seen["experts_min"], 0)
        self.assertEqual(seen["experts_max"], LOCAL_EXPERTS - 1)
        self.assertTrue((seen["ids"] < LOCAL_EXPERTS).all())

    def test_clamp_mode_keeps_every_id_inside_the_window(self):
        seen = self._record(ExpertWindowMode.CLAMP, ep_rank=3)
        self.assertEqual((seen["experts_min"], seen["experts_max"]), (144, 191))
        self.assertTrue((seen["ids"] >= 144).all())
        self.assertTrue((seen["ids"] <= 191).all())


class TestSeam(unittest.TestCase):
    def test_a_single_rank_serve_is_untouched_by_the_mode(self):
        # ep_size 1 owns every expert, so no mode may rewrite its routing.
        weights = _weights(ExpertWindowMode.WINDOW, ep_size=1)
        self.assertIs(weights.window_mode, ExpertWindowMode.OFF)
        ids = torch.tensor([[0, 7, 47]], dtype=torch.int64)
        routing = torch.tensor([[0.5, 0.25, 1.0]])
        out_ids, out_routing = weights.route_for_generic_op(ids, routing)
        self.assertIs(out_ids, ids)
        self.assertIs(out_routing, routing)

    def test_the_prepared_path_still_receives_local_ids(self):
        # The prepared operator indexes its stacked expert dim with the id and
        # has no window argument, so the window must not reach it.
        weights = _weights(ExpertWindowMode.WINDOW, ep_rank=3)
        ids = torch.tensor([[144, 191, 0]], dtype=torch.int64)
        routing = torch.ones(1, 3)
        local, routed = weights.localize(ids, routing)
        self.assertEqual(local.tolist(), [[0, 47, 0]])
        self.assertEqual(routed.tolist(), [[1.0, 1.0, 0.0]])

    def test_the_dispatcher_and_the_operator_read_one_predicate(self):
        # Both halves have to flip together: a dispatcher still localizing while
        # moe.py expects global ids computes the wrong experts silently.
        import inspect

        from sglang.srt.layers.moe.token_dispatcher import standard

        source = inspect.getsource(standard.StandardDispatcher.__init__)
        self.assertIn("consumes_global_expert_ids()", source)

    def test_the_env_default_keeps_the_masking_path(self):
        self.assertEqual(envs.SGLANG_HPU_MOE_EXPERT_WINDOW.get(), ExpertWindowMode.OFF)


if __name__ == "__main__":
    unittest.main()
