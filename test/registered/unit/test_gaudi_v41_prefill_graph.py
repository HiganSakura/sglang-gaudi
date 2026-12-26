"""CPU pins for the V4.1 Gaudi prefill capture's attention output projection.

``SGLANG_HPU_DSV4_PREFILL_GRAPH=1`` compiles the prefill layer loop with
``torch.compile(backend="hpu_backend", dynamic=True)`` (``dsv4/capture.py``).
Its first run on a 193-row prompt used to die inside the Habana runtime:

    Reshape doesnt support change in number of elements:
    [193, 1, 1, 4096] Size of output: [193, 1, 1024]

The graph that raised is the ``_finish_output`` region - the one that ends in
the tensor-parallel ``all_reduce`` (``dsv4/attention.py:768`` ->
``tensor_model_parallel_all_reduce``).  The only op in that region that lowers
into an ``unsqueeze``/``permute``/``view`` chain is the ``torch.einsum`` that
``project_output`` used, and the difference between the two captures is exactly
``dynamic``:

* under ``dynamic=False`` (the decode capture) AOTAutograd folds the einsum into
  views with *literal* targets - ``view(bmm, [193, 1, 1, 1024])`` - and the
  first trace is the trace of that shape, so the recipe is consistent;
* under ``dynamic=True`` (the prefill capture) the same views keep the operand
  sizes as *graph SymInts* - ``view(..., [1, arg2_1, arg0_1])`` - and the
  Habana recipe builder folds the ``permute``+``view`` pair into one ``Reshape``
  whose target resolves to a different element count than its input.

The replacement projects one output group at a time with ``matmul``: no
``permute`` anywhere, and the only reshape left is the constant weight's
``reshape(groups, 1024, -1)``, whose target is ``-1`` rather than a SymInt.  The
column order is unchanged and the arithmetic is the same reduction, but it is a
different kernel, so the rewrite agrees with the einsum only to within a bf16
ulp or two - measured on the device build at ``max|diff| = 1.0`` for
``groups=1, rows=193``, one ulp of that magnitude.  The plan's gate is "
prepared vs generic <= ~2 bf16 ulp", so that is what is asserted; decode and
prefill still agree with each other exactly, because they run the same kernel.

CPU-only; nothing here proves the device-side capture now runs.  What it pins
is (1) the arithmetic, and (2) that the projection no longer traces an
``einsum``/``permute`` chain - the property the Habana failure depends on.
"""

from __future__ import annotations

import math
import unittest

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import attention
from sglang.srt.hardware_backend.hpu.dsv4.state import Dsv41SharedState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, stage="base-a", runner_config="cpu")

HIDDEN = 16
HEAD_DIM = 512
INDEX_HEADS = 4
INDEX_DIM = 128


def _config(ratio: int):
    return {
        "kv_source_layer_ids": [2, 3],
        "compress_ratios": [0, 0, ratio, ratio],
        "index_source_layer_ids": [2],
        "candidate_source_layer_id": 2,
        "candidate_topk_blocks": 4,
        "qk_rope_head_dim": 64,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 0,
            "factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    }


def _layer(
    *, heads: int, groups: int, index_heads: int
) -> attention.PagedCSA2Attention:
    """One ratio-1 attention layer with ``heads``/``groups`` TP shards."""
    generator = torch.Generator().manual_seed(0)
    rand = lambda *shape: torch.randn(  # noqa: E731 - local fixture helper
        *shape, generator=generator, dtype=torch.bfloat16
    )
    weights = attention.HpuDsv41LayerWeights(
        wq_a=rand(8, HIDDEN),
        wkv=rand(512, HIDDEN),
        q_norm=torch.ones(8, dtype=torch.bfloat16),
        wq_b=rand(heads * HEAD_DIM, 8),
        kv_norm=torch.ones(512, dtype=torch.bfloat16),
        wo_a=rand(groups * 1024, heads // groups * HEAD_DIM),
        wo_b=rand(HIDDEN, groups * 1024),
        attn_sink=torch.zeros(heads, dtype=torch.float32),
        compressor_wkv=rand(512, HIDDEN),
        compressor_wgate=rand(512, HIDDEN),
        compressor_norm=torch.ones(512, dtype=torch.bfloat16),
        indexer_wk=rand(INDEX_DIM, 512),
        indexer_k_norm=torch.ones(INDEX_DIM, dtype=torch.bfloat16),
        indexer_wq_b=rand(index_heads * INDEX_DIM, 8),
        indexer_weights_proj=rand(index_heads, HIDDEN),
    )
    shared = Dsv41SharedState(
        _config(1),
        layer_start=0,
        layer_stop=4,
        device=torch.device("cpu"),
        max_length=1024,
    )
    shared.runtime_indexer = False
    shared.length = 1024
    return attention.PagedCSA2Attention(
        weights=weights,
        layer=2,
        ratio=1,
        heads=heads,
        groups=groups,
        index_heads=index_heads,
        window=4,
        eps=1e-6,
        shared=shared,
        candidate_source=2,
        kv_source=2,
        index_source=2,
        search_length=512,
    )


def _einsum_reference(layer: attention.PagedCSA2Attention, value: torch.Tensor):
    """The projection the layer shipped before the per-group rewrite."""
    grouped = layer.weights.wo_a.reshape(layer.groups, 1024, -1)
    return torch.einsum("tgd,grd->tgr", value, grouped).flatten(1)


def _capture_graphs(fn, *args):
    """Trace ``fn`` with ``dynamic=True`` and return the captured graph text."""
    graphs = []

    def backend(graph_module, _example_inputs):
        graphs.append(graph_module.print_readable(print_output=False))
        return graph_module

    compiled = torch.compile(fn, backend=backend, dynamic=True, fullgraph=False)
    compiled(*args)
    return graphs


def _bf16_ulp_budget(reference: torch.Tensor, ulps: int) -> float:
    """``ulps`` bf16 ulp of ``reference``'s own scale, as an absolute bound.

    A bf16 carries a 1-bit implicit plus 7 explicit significand bits, so the gap
    between neighbours of a value with exponent ``e`` is ``2 ** (e - 7)``, and
    the budget is that gap at the tensor's largest magnitude.

    A *per-element* ulp budget is the wrong shape here.  The projection reduces
    over 4096 terms, so an output that lands near zero - cancellation - has a
    vanishing ulp while the two summations still differ by the rounding of the
    terms that cancelled.  The scale of the tensor is the meaningful unit, and
    it is what the plan's "<= ~2 bf16 ulp" gate means for a reduction this wide.
    """
    scale = float(reference.float().abs().max())
    if scale == 0.0:
        return 0.0
    return ulps * math.pow(2.0, math.floor(math.log2(scale)) - 7)


BF16_ULP_GATE = 2


class TestProjectionParity(unittest.TestCase):
    """The per-group matmul must be the einsum, within the plan's ulp gate."""

    def test_matches_einsum_within_bf16_ulps_for_decode_and_prefill(self):
        for groups, heads in ((1, 8), (2, 4)):
            layer = _layer(heads=heads, groups=groups, index_heads=INDEX_HEADS)
            for rows in (1, 193):
                value = torch.randn(
                    rows, groups, heads // groups * HEAD_DIM, dtype=torch.bfloat16
                )
                projected = layer.project_output(value)
                reference = _einsum_reference(layer, value)
                self.assertEqual(tuple(projected.shape), (rows, groups * 1024))
                # The rewrite swaps the einsum's batch-1 ``bmm`` for a 2-D
                # ``mm``, which blocks the 1024-wide reduction differently.  The
                # arithmetic is the same reduction, so the values agree up to
                # rounding - but not bit for bit, and the device build really
                # does differ (``max|diff| = 1.0`` at ``groups=1, rows=193``,
                # one ulp of that magnitude).
                difference = float((projected.float() - reference.float()).abs().max())
                budget = _bf16_ulp_budget(reference, BF16_ULP_GATE)
                self.assertTrue(
                    difference <= budget,
                    f"groups={groups} rows={rows}: "
                    f"max|diff|={difference} against a {BF16_ULP_GATE}-ulp "
                    f"budget of {budget}",
                )

    def test_groups_stay_major(self):
        """Row layout is group-major, exactly as ``einsum(...).flatten(1)``."""
        layer = _layer(heads=4, groups=2, index_heads=INDEX_HEADS)
        value = torch.randn(3, 2, 4 // 2 * HEAD_DIM, dtype=torch.bfloat16)
        grouped = layer.weights.wo_a.reshape(2, 1024, -1)
        projected = layer.project_output(value)
        for group in range(2):
            expected = value[:, group] @ grouped[group].transpose(0, 1)
            self.assertTrue(
                torch.equal(projected[:, group * 1024 : (group + 1) * 1024], expected)
            )

    def test_two_groups_equal_a_cat_of_the_single_group_form(self):
        """The ``groups == 1`` fast path and the general path agree."""
        layer = _layer(heads=4, groups=2, index_heads=INDEX_HEADS)
        value = torch.randn(5, 2, 4 // 2 * HEAD_DIM, dtype=torch.bfloat16)
        grouped = layer.weights.wo_a.reshape(2, 1024, -1)
        fast = layer._grouped_projection(value, grouped)
        general = torch.cat(
            [value[:, group] @ grouped[group].transpose(0, 1) for group in range(2)],
            dim=1,
        )
        self.assertTrue(torch.equal(fast, general))


class TestProjectionTraceShape(unittest.TestCase):
    """The projection must not lower to the einsum permute/view chain.

    This is the property the Habana ``Reshape`` failure depends on: the
    ``dynamic=True`` trace of ``torch.einsum`` carries graph SymInts in the
    ``aten.view`` targets.  A literal-shape CPU check cannot see those SymInts,
    so the test pins their *source* instead - the einsum, and the permute chain
    it decomposes into.
    """

    def test_projection_traces_without_einsum_or_permute(self):
        for groups, heads in ((1, 8), (2, 4)):
            layer = _layer(heads=heads, groups=groups, index_heads=INDEX_HEADS)
            value = torch.randn(
                193, groups, heads // groups * HEAD_DIM, dtype=torch.bfloat16
            )
            graphs = _capture_graphs(layer.project_output, value)
            self.assertTrue(graphs, "the projection produced no traced graph")
            trace = "\n".join(graphs)
            self.assertNotIn("einsum", trace)
            self.assertNotIn("permute", trace)

    def test_the_removed_expression_decomposes_into_a_permute_chain(self):
        """The counter-example: the einsum expands into ``permute`` nodes.

        ``aot_function`` is the AOTAutograd entry the Dynamo backends
        (``aot_eager``, and through it ``hpu_backend``) run, so its forward
        graph is the shape the Habana recipe is built from.  The expression the
        layer used expands into ``unsqueeze``/``permute`` pairs; the per-group
        matmul that replaced it expands into none.
        """
        try:
            from torch._functorch.aot_autograd import aot_function
        except ImportError:  # pragma: no cover - depends on the torch build
            self.skipTest("torch._functorch.aot_autograd is unavailable")

        def einsum_projection(value, weight):
            grouped = weight.reshape(1, 1024, -1)
            return torch.einsum("tgd,grd->tgr", value, grouped).flatten(1)

        def grouped_projection(value, weight):
            grouped = weight.reshape(1, 1024, -1)
            return value[:, 0] @ grouped[0].transpose(0, 1)

        value = torch.randn(193, 1, HEAD_DIM, dtype=torch.bfloat16)
        weight = torch.randn(1024, HEAD_DIM, dtype=torch.bfloat16)
        for projection, expected in (
            (einsum_projection, True),
            (grouped_projection, False),
        ):
            graphs = []

            def compiler(graph_module, _example_inputs, _graphs=graphs):
                _graphs.append(graph_module)
                return graph_module

            aot_function(projection, fw_compiler=compiler)(value.clone(), weight)
            targets = [
                getattr(node.target, "__name__", "")
                for graph in graphs
                for node in graph.graph.nodes
                if node.op == "call_function"
            ]
            self.assertEqual(
                any("permute" in target for target in targets),
                expected,
                f"{projection.__name__} decomposed into {targets}",
            )


class TestPrefillForwardTraces(unittest.TestCase):
    """The prefill branch runs under ``dynamic=True`` with this projection."""

    def test_prefill_rows_match_eager(self):
        layer = _layer(heads=8, groups=1, index_heads=INDEX_HEADS)
        positions = torch.arange(193, dtype=torch.int32)
        compiled = torch.compile(
            layer._finish_output, backend="aot_eager", dynamic=True, fullgraph=False
        )
        output = torch.randn(193, 8, HEAD_DIM, dtype=torch.bfloat16)
        eager = layer._finish_output(output, positions, prefill=True)
        traced = compiled(output, positions, prefill=True)
        self.assertEqual(tuple(traced.shape), tuple(eager.shape))
        self.assertTrue(torch.equal(traced, eager))


if __name__ == "__main__":
    unittest.main()
