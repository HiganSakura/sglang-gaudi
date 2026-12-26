"""CPU tests for the Gaudi V4.1 QKV fusion and shared CSA2 state."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import qkv
from sglang.srt.hardware_backend.hpu.dsv4.state import Dsv41SharedState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestQkvFusion(unittest.TestCase):
    def test_concatenate_static_weights(self):
        a = torch.randn(2, 4)
        b = torch.randn(3, 4)
        fused = qkv.concatenate_static_weights(a, b)
        self.assertEqual(fused.shape, (5, 4))
        self.assertTrue(torch.equal(fused[:2], a))

    def test_fuse_and_project_qkv(self):
        q_weight = torch.randn(2, 4, dtype=torch.bfloat16)
        kv_weight = torch.randn(1, 4, dtype=torch.bfloat16)
        fused = qkv.fuse_qkv_input_weights(
            q_weight, kv_weight, q_quantized=False, kv_quantized=False
        )
        self.assertEqual(fused.shape, (3, 4))
        value = torch.randn(5, 4, dtype=torch.bfloat16)
        query, kv = qkv.project_qkv_input(value, fused, 2, quantized=False)
        self.assertEqual(query.shape, (5, 2))
        self.assertEqual(kv.shape, (5, 1))

    def test_qkv_fusion_rejects_dtype_mismatch(self):
        with self.assertRaises(ValueError):
            qkv.fuse_qkv_input_weights(
                torch.randn(2, 4),
                torch.randn(1, 4, dtype=torch.bfloat16),
                q_quantized=False,
                kv_quantized=False,
            )

    def test_fuse_compressor_requires_fp32(self):
        with self.assertRaises(ValueError):
            qkv.fuse_compressor_input_weights(
                torch.randn(2, 4, dtype=torch.bfloat16),
                torch.randn(2, 4, dtype=torch.bfloat16),
            )

    def test_project_compressor_input(self):
        kv_weight = torch.randn(4, 8)
        gate_weight = torch.randn(4, 8)
        fused = qkv.fuse_compressor_input_weights(kv_weight, gate_weight)
        kv, score = qkv.project_compressor_input(torch.randn(3, 8), fused, 4)
        self.assertEqual(kv.shape, (3, 4))
        self.assertEqual(score.shape, (3, 4))


def _config():
    return {
        "kv_source_layer_ids": [2, 3],
        "compress_ratios": [0, 0, 2, 2],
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


class TestSharedState(unittest.TestCase):
    def _state(self, **kwargs):
        return Dsv41SharedState(
            _config(),
            layer_start=0,
            layer_stop=4,
            device=torch.device("cpu"),
            max_length=256,
            **kwargs,
        )

    def test_buffer_shapes(self):
        state = self._state()
        self.assertEqual(tuple(state.sources["2"].main.shape), (128, 288))
        self.assertEqual(tuple(state.sources["2"].index.shape), (128, 68))
        self.assertEqual(tuple(state.topk["2"].indices.shape), (8192, 512))
        self.assertEqual(tuple(state.candidate_pool.shape), (8192, 4))
        self.assertEqual(tuple(state.block_table.shape), (2,))
        self.assertEqual(int(state.block_table[0]), 1)

    def test_physical_rows_uses_block_table(self):
        state = self._state()
        rows = torch.tensor([0, 1, 2])
        physical = state.physical_rows(rows, ratio=2)
        self.assertEqual(physical.tolist(), [64, 65, 66])

    def test_rotary_bucket_native_layout(self):
        state = self._state()
        interleaved = state.rotary_bucket("swa_rotary", 4)
        native = state.rotary_bucket("swa_rotary_native", 4)
        self.assertEqual(tuple(interleaved.shape), (4, 32, 2))
        self.assertEqual(tuple(native.shape), (4, 64))
        self.assertTrue(torch.equal(native[..., :32], interleaved[..., 0]))
        self.assertTrue(torch.equal(native[..., 32:], interleaved[..., 1]))

    def test_owner_of_the_candidate_source_allocates_the_pool(self):
        state = self._state(runtime_indexer=True)
        self.assertIsNotNone(state.candidate_pool)
        self.assertEqual(tuple(state.candidate_pool.shape), (8192, 4))
        self.assertFalse(hasattr(state, "index_candidates_unused"))

    def test_decoded_index_hot_tracks_the_runtime_indexer(self):
        # Registered unconditionally so readers use a None check, not hasattr.
        self.assertIsNone(self._state().sources["2"].decoded_index_hot)
        hot = self._state(runtime_indexer=True).sources["2"].decoded_index_hot
        self.assertEqual(tuple(hot.shape), (1280, 128))

    def test_non_owner_stage_allocates_the_unused_candidate_mirror(self):
        # The fixed native ABI always consumes candidate IDs, so a stage that
        # does not own the candidate source still needs one persistent input.
        state = Dsv41SharedState(
            _config(),
            layer_start=3,
            layer_stop=4,
            device=torch.device("cpu"),
            max_length=256,
            runtime_indexer=True,
        )
        self.assertIsNone(state.candidate_pool)
        self.assertEqual(tuple(state.index_candidates_unused.shape), (1, 4))
        self.assertTrue((state.index_candidates_unused == -1).all())


if __name__ == "__main__":
    unittest.main()
