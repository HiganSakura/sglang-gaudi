"""CPU tests for the Gaudi DeepSeek-V4.1 paged CSA2 attention orchestration."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.hardware_backend.hpu.dsv4 import attention, ops
from sglang.srt.hardware_backend.hpu.dsv4.state import Dsv41SharedState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

HIDDEN = 16
Q_LORA = 8
HEADS = 2
GROUPS = 1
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


def _weights(ratio: int, *, fused_qkv: bool = False):
    generator = torch.Generator().manual_seed(0)
    rand = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.bfloat16)
    wq_a, wkv = rand(Q_LORA, HIDDEN), rand(512, HIDDEN)
    if fused_qkv:
        fused = torch.cat((wq_a, wkv), 0).contiguous()
        wq_a, wkv = fused[:Q_LORA], fused[Q_LORA:]
    else:
        fused = None
    return attention.HpuDsv41LayerWeights(
        wq_a=wq_a,
        wkv=wkv,
        q_norm=torch.ones(Q_LORA, dtype=torch.bfloat16),
        wq_b=rand(HEADS * 512, Q_LORA),
        kv_norm=torch.ones(512, dtype=torch.bfloat16),
        wo_a=rand(GROUPS * 1024, HEADS // GROUPS * 512),
        wo_b=rand(GROUPS * 1024, GROUPS * 1024),
        attn_sink=torch.zeros(HEADS, dtype=torch.float32),
        fused_qkv=fused,
        compressor_wkv=rand(512, HIDDEN),
        compressor_wgate=rand(512, HIDDEN),
        compressor_norm=torch.ones(512, dtype=torch.bfloat16),
        indexer_wk=rand(INDEX_DIM, 512),
        indexer_k_norm=torch.ones(INDEX_DIM, dtype=torch.bfloat16),
        indexer_wq_b=rand(INDEX_HEADS * INDEX_DIM, Q_LORA),
        indexer_weights_proj=rand(INDEX_HEADS, HIDDEN),
    )


def _layer(ratio: int, *, fused_qkv: bool = False, decoded: bool = False):
    # Ratio-0 layers share the state that ratio-1 sources allocate.
    shared = Dsv41SharedState(
        _config(ratio or 1),
        layer_start=0,
        layer_stop=4,
        device=torch.device("cpu"),
        max_length=1024,
        decoded_kv_state=decoded,
    )
    shared.runtime_indexer = False
    shared.length = 1024
    layer = attention.PagedCSA2Attention(
        weights=_weights(ratio, fused_qkv=fused_qkv),
        layer=2,
        ratio=ratio,
        heads=HEADS,
        groups=GROUPS,
        index_heads=INDEX_HEADS,
        window=4,
        eps=1e-6,
        shared=shared,
        candidate_source=2,
        kv_source=2 if ratio else None,
        index_source=2 if ratio else None,
        search_length=8,
    )
    return layer, shared


class TestGeometry(unittest.TestCase):
    def test_buffers_and_offsets(self):
        layer, _ = _layer(1)
        self.assertEqual(tuple(layer.swa.shape), (256, 528))
        self.assertEqual(layer.window_offsets.tolist(), [0, 1, 2, 3])
        self.assertEqual(layer.swa_offsets.numel(), 256)
        self.assertAlmostEqual(float(layer.scale), 512**-0.5)
        self.assertEqual(layer.rotary_name, "compressed_rotary")

    def test_ratio_zero_uses_swa_rope(self):
        layer, _ = _layer(0)
        self.assertEqual(layer.rotary_name, "swa_rotary")
        self.assertIsNone(layer.cache)

    def test_rotary_length_follows_the_search_bucket(self):
        layer, _ = _layer(1)
        layer.search_length = 2048
        self.assertEqual(layer._rotary_length(), 2048)

    def test_rotary_length_keeps_the_context_for_the_runtime_indexer(self):
        layer, _ = _layer(1)
        layer.runtime_indexer = True
        layer.search_length = 512
        self.assertEqual(layer._rotary_length(), layer.length)


class TestContainers(unittest.TestCase):
    def test_layer_weights_are_a_frozen_struct(self):
        self.assertTrue(issubclass(attention.HpuDsv41LayerWeights, msgspec.Struct))
        with self.assertRaises(AttributeError):
            _weights(1).wq_a = None

    def test_orchestrator_is_a_struct(self):
        self.assertTrue(issubclass(attention.PagedCSA2Attention, msgspec.Struct))


class TestMergeTopk(unittest.TestCase):
    def test_merges_disjoint_candidates(self):
        scores = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])
        rows = torch.arange(5, dtype=torch.int32)
        values, selected = attention.PagedCSA2Attention._merge_topk(
            None, None, scores, rows, 3
        )
        self.assertEqual(sorted(selected[0].tolist()), [1, 3, 4])
        self.assertEqual(selected.shape, values.shape)

    def test_second_pass_keeps_global_best(self):
        best_values = torch.tensor([[9.0, 8.0]])
        best_rows = torch.tensor([[7, 6]], dtype=torch.int32)
        scores = torch.tensor([[10.0, 1.0]])
        rows = torch.tensor([[3, 4]], dtype=torch.int32)
        values, selected = attention.PagedCSA2Attention._merge_topk(
            best_values, best_rows, scores, rows, 2
        )
        self.assertEqual(sorted(selected[0].tolist()), [3, 7])


class TestSelectShortContext(unittest.TestCase):
    def test_offsets_are_bounded_by_causal_count(self):
        layer, _ = _layer(1)
        value = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1, 2], dtype=torch.int32)
        indices = layer._select(value, value, positions)
        # The short-context selection publishes the fixed 512-row window and
        # masks everything beyond the causal compressed count.
        self.assertEqual(tuple(indices.shape), (3, 512))
        self.assertEqual(indices[0, :2].tolist(), [0, -1])
        self.assertEqual(indices[2, :4].tolist(), [0, 1, 2, -1])
        self.assertTrue(torch.equal(indices, layer.selection.indices[:3]))

    def test_candidate_source_publishes_visible_blocks(self):
        layer, shared = _layer(1)
        value = torch.randn(2, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([0, 8], dtype=torch.int32)
        layer._select(value, value, positions)
        # The source layer publishes the blocks its downstream Reindex layers
        # consume even while its own selection stays on the static window.
        self.assertEqual(shared.candidate_pool[0].tolist(), [0, -1, -1, -1])
        self.assertEqual(shared.candidate_pool[1].tolist(), [0, 1, -1, -1])


class TestCompress(unittest.TestCase):
    def test_ratio_one_writes_packed_rows(self):
        layer, shared = _layer(1)
        value = torch.randn(2, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1], dtype=torch.int32)
        layer._compress(value, positions)
        self.assertTrue(torch.any(shared.sources["2"].main))
        self.assertTrue(torch.any(shared.sources["2"].index))

    def test_ratio_two_pools_pairs_and_uses_null_page(self):
        layer, shared = _layer(2)
        value = torch.randn(2, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1], dtype=torch.int32)
        layer._compress(value, positions)
        main = shared.sources["2"].main
        # Token 1 completes the pair and takes its block row; token 0's
        # incomplete pair stays in the reserved null page.
        self.assertTrue(torch.any(main[64]))
        self.assertTrue(torch.any(main[0]))


class TestForwardPrefill(unittest.TestCase):
    def _run(self, ratio, fused_qkv):
        layer, _ = _layer(ratio, fused_qkv=fused_qkv)
        # More than six tokens is the C1 prefill branch.
        value = torch.randn(8, HIDDEN, dtype=torch.bfloat16)
        positions = torch.arange(8, dtype=torch.int32)
        captured = {}

        def fake_sparse_mla(query, cache, indices, sink, scale):
            captured["query"] = query
            captured["cache"] = cache
            captured["indices"] = indices
            return torch.zeros(query.shape[0], HEADS, 512, dtype=torch.bfloat16)

        with patch.object(ops, "sparse_mla", side_effect=fake_sparse_mla):
            output = layer.forward(value, positions)
        return output, captured

    def test_ratio_one_builds_swa_and_main_workspace(self):
        output, captured = self._run(1, False)
        self.assertEqual(tuple(output.shape), (8, GROUPS * 1024))
        # Window-1 prefix rows, the prompt rows, and the 8 logical main rows.
        self.assertEqual(tuple(captured["cache"].shape), (3 + 8 + 8, 512))
        # Selections keep the fixed 512-row short-context window, offset past
        # the workspace cache.
        self.assertEqual(tuple(captured["indices"].shape), (8, 4 + 512))

    def test_fused_qkv_matches_split_projection(self):
        fused, _ = self._run(1, True)
        split, _ = self._run(1, False)
        self.assertTrue(torch.allclose(fused.float(), split.float(), atol=1e-2))

    def test_ratio_zero_uses_only_swa(self):
        output, captured = self._run(0, False)
        self.assertEqual(tuple(output.shape), (8, GROUPS * 1024))
        self.assertEqual(tuple(captured["cache"].shape), (3 + 8, 512))
        self.assertEqual(tuple(captured["indices"].shape), (8, 4))


class TestForwardDecode(unittest.TestCase):
    def test_packs_ring_and_selected_rows(self):
        layer, _ = _layer(1)
        value = torch.randn(1, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([3], dtype=torch.int32)
        captured = {}

        def fake_kv_norm(value, weight, positions, table, eps):
            return torch.randn(value.shape[0], 512, dtype=torch.bfloat16)

        def fake_sparse_mla(query, cache, indices, sink, scale):
            captured["cache"] = cache
            captured["indices"] = indices
            return torch.zeros(query.shape[0], HEADS, 512, dtype=torch.bfloat16)

        with (
            patch.object(ops, "kv_norm_rope", side_effect=fake_kv_norm),
            patch.object(ops, "sparse_mla", side_effect=fake_sparse_mla),
        ):
            output = layer.forward(value, positions)
        self.assertEqual(tuple(output.shape), (1, GROUPS * 1024))
        # The full 256-row SWA ring plus the fixed 512-row selected window.
        self.assertEqual(tuple(captured["cache"].shape), (256 + 512, 512))
        self.assertEqual(tuple(captured["indices"].shape), (1, 4 + 512))


class TestForwardBatch(unittest.TestCase):
    def test_fails_closed(self):
        layer, _ = _layer(1)
        with self.assertRaises(NotImplementedError):
            layer.forward_batch()


if __name__ == "__main__":
    unittest.main()
