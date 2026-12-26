"""CPU tests for Gaudi DeepSeek-V4.1 expert-parallel localisation.

With ``moe_ep_size > 1`` and ``moe_a2a_backend=none`` the standard dispatcher
translates the global routing table into this rank's local ids and marks every
expert the rank does not own with ``-1``; the missing experts are contributed
by the other ranks and summed by ``post_experts_all_reduce``.  Both Gaudi MXFP4
operators index their weight tensors with the routing ids and have no drop
sentinel, so ``HpuMxfp4MoeWeights.localize`` rewrites an unowned slot to expert
0 with a routing weight of exactly zero, which leaves the summed partial output
unchanged.  That rewrite is pure tensor bookkeeping and is exercised here on
the CPU; whether the ``-1`` substitution, the E=48 operator geometry and the
all-reduce sum identity survive on silicon is a device probe, not a unit test.
"""

from __future__ import annotations

import unittest

import torch

from sglang.srt.hardware_backend.hpu import moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

# The checkpoint's routed-expert table and the width the plan targets.  The
# per-rank slice is 384 / 8 = 48, the contiguous range ``StandardDispatcher``
# maps to local ids ``[0, 48)``.
GLOBAL_EXPERTS = 384
EP_SIZE = 8
LOCAL_EXPERTS = GLOBAL_EXPERTS // EP_SIZE


def _fake_layer(num_experts: int, ep_size) -> torch.nn.Module:
    """One layer's routed experts as tensors small enough for a CPU test.

    Only the shapes the operator-ABI builder reads matter, so the expert
    matrices are miniature; the class under test does not validate geometry on
    the per-expert path and the prepared path is pinned off in ``_weights``.
    """
    layer = torch.nn.Module()
    layer.moe_ep_size = ep_size
    layer.w13_weight = torch.randint(0, 256, (num_experts, 4, 8), dtype=torch.uint8)
    layer.w2_weight = torch.randint(0, 256, (num_experts, 3, 8), dtype=torch.uint8)
    layer.w13_weight_scale_inv = torch.randint(
        2, 255, (num_experts, 4, 1), dtype=torch.uint8
    )
    layer.w2_weight_scale_inv = torch.randint(
        2, 255, (num_experts, 3, 1), dtype=torch.uint8
    )
    return layer


def _weights(num_experts: int = LOCAL_EXPERTS, ep_size=EP_SIZE):
    """Build the operator-ABI weights for one rank without a device.

    The prepared layout is a separate, opt-in path with its own tests and it
    needs the served tensor shapes, so it is pinned off here; only the routing
    bookkeeping is under test.
    """
    prepared = moe._PREPARED_MOE
    moe._PREPARED_MOE = False
    try:
        return moe.HpuMxfp4MoeWeights(_fake_layer(num_experts, ep_size))
    finally:
        moe._PREPARED_MOE = prepared


class TestExpertLocalisation(unittest.TestCase):
    def test_one_rank_passes_the_routing_through(self):
        # A single expert-parallel rank owns every global expert, so the
        # dispatcher leaves no ``-1`` behind and the inputs come back as the
        # very same tensors that were handed in.
        weights = _weights(ep_size=1)
        ids = torch.tensor([[0, 7, 47], [3, 3, 1]], dtype=torch.int64)
        router = torch.tensor([[0.5, 0.25, 1.0], [0.125, 0.75, 2.0]])
        local_ids, local_router = weights.localize(ids, router)
        self.assertIs(local_ids, ids)
        self.assertIs(local_router, router)
        self.assertTrue(torch.equal(local_ids, ids))
        self.assertTrue(torch.equal(local_router, router))

    def test_missing_ep_size_is_read_as_one_rank(self):
        # ``getattr(layer, "moe_ep_size", 1) or 1`` treats a missing or unset
        # attribute as a non-expert-parallel serve, so both spellings keep the
        # pass-through.
        absent = _fake_layer(LOCAL_EXPERTS, None)
        del absent.moe_ep_size
        self.assertEqual(moe.HpuMxfp4MoeWeights(absent).ep_size, 1)
        self.assertEqual(
            moe.HpuMxfp4MoeWeights(_fake_layer(LOCAL_EXPERTS, None)).ep_size, 1
        )

    def test_unowned_slots_get_a_zero_weighted_local_expert(self):
        weights = _weights()
        ids = torch.tensor([[0, -1, 47, -1], [5, 6, -1, 6]], dtype=torch.int64)
        router = torch.tensor([[1.0, 0.5, 0.25, 0.125], [0.75, 2.0, 4.0, 8.0]])
        local_ids, local_router = weights.localize(ids, router)
        # Expert 0 always exists locally, so an unowned slot lands on it.
        self.assertEqual(local_ids.tolist(), [[0, 0, 47, 0], [5, 6, 0, 6]])
        self.assertTrue((local_ids >= 0).all())
        self.assertTrue((local_ids < weights.num_local_experts).all())
        # Exactly the unowned slots are zeroed, and they are zeroed exactly:
        # a contribution of 0.0 leaves the all-reduce sum unchanged.
        unowned = ids < 0
        self.assertTrue((local_router[unowned] == 0.0).all())
        # An owned slot keeps its routing weight bit for bit.
        self.assertTrue(torch.equal(local_router[~unowned], router[~unowned]))

    def test_dtype_and_device_are_preserved(self):
        # The operator ABI is int32 ids and bf16 router weights; a rewrite must
        # not silently promote either.
        weights = _weights()
        ids = torch.tensor([[0, -1]], dtype=torch.int32)
        router = torch.tensor([[1.0, 1.0]], dtype=torch.bfloat16)
        local_ids, local_router = weights.localize(ids, router)
        self.assertEqual(local_ids.dtype, torch.int32)
        self.assertEqual(local_router.dtype, torch.bfloat16)
        self.assertEqual(local_ids.device, ids.device)
        self.assertEqual(local_router.device, router.device)

    def test_fully_unowned_row_is_finite_and_zero_weighted(self):
        # A rank that owns none of a token's routed experts still computes the
        # row through expert 0; the zero weights make its partial contribution
        # exactly nothing instead of the out-of-range indexing a raw ``-1``
        # would produce.
        weights = _weights()
        ids = torch.full((1, 6), -1, dtype=torch.int64)
        router = torch.tensor([[1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]])
        local_ids, local_router = weights.localize(ids, router)
        self.assertEqual(local_ids.tolist(), [[0, 0, 0, 0, 0, 0]])
        self.assertTrue((local_router == 0.0).all())
        self.assertTrue(torch.isfinite(local_router).all())

    def test_inputs_are_not_mutated_in_place(self):
        # The dispatcher's tensors may be reused by the caller, so the rewrite
        # must return fresh tensors and leave both arguments untouched.
        weights = _weights()
        ids = torch.tensor([[0, -1, 47]], dtype=torch.int64)
        router = torch.tensor([[1.0, 0.5, 0.25]])
        ids_before, router_before = ids.clone(), router.clone()
        local_ids, local_router = weights.localize(ids, router)
        self.assertIsNot(local_ids, ids)
        self.assertIsNot(local_router, router)
        self.assertTrue(torch.equal(ids, ids_before))
        self.assertTrue(torch.equal(router, router_before))
        self.assertTrue((ids == -1).any())


class TestExpertParallelShardContract(unittest.TestCase):
    def test_shard_reads_the_layer_ep_size(self):
        weights = _weights()
        self.assertEqual(weights.ep_size, EP_SIZE)
        self.assertEqual(weights.num_local_experts, LOCAL_EXPERTS)

    def test_local_ids_stay_inside_the_shard(self):
        # The local id space the dispatcher produces is the per-rank slice, so
        # every id ``localize`` hands the operator is bounded by it.
        weights = _weights()
        ids = torch.tensor([[0, 17, 47, -1]], dtype=torch.int64)
        router = torch.ones(1, 4)
        local_ids, _ = weights.localize(ids, router)
        self.assertTrue((local_ids < weights.num_local_experts).all())
        self.assertTrue((local_ids >= 0).all())

    def test_eight_way_split_divides_the_routing_table(self):
        # The 384/8 = 48 slice is the load-time arithmetic in ``FusedMoE``
        # (``layer.py:397-398``) and the ``StandardDispatcher`` mapping
        # (``standard.py:184-212``).  Neither is constructible on the CPU
        # because both read the distributed runtime, so this asserts only the
        # divisor identity and the module-level shard is left a documented
        # gap rather than re-derived by a new API.
        self.assertEqual(GLOBAL_EXPERTS % EP_SIZE, 0)
        self.assertEqual(GLOBAL_EXPERTS // EP_SIZE, LOCAL_EXPERTS)


if __name__ == "__main__":
    unittest.main()
