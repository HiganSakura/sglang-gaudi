"""CPU tests for the Gaudi DeepSeek-V4.1 prepared MXFP4 routed experts.

The prepared layout is a pure byte permutation, so its contract - block
geometry, the two pads, the E8M0 round trip and the operator's shape checks -
is exercised here without a device; the numeric equivalence against the
per-expert operator is a hardware probe, not a unit test.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.hpu import moe, native
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

# The served 8-way tensor-parallel shard of one V4.1 expert.
HIDDEN = 5120
INTERMEDIATE = 288
PADDED = 384
EXPERTS = 5
PAGE_ROWS = moe._PREPARED_BLOCK_ROWS


def _packed_weights(dtype=torch.uint8):
    return (
        torch.randint(0, 256, (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2), dtype=dtype),
        torch.randint(0, 256, (EXPERTS, HIDDEN, INTERMEDIATE // 2), dtype=dtype),
    )


def _scales(low=2, high=255):
    return (
        torch.randint(
            low, high, (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32), dtype=torch.uint8
        ),
        torch.randint(
            low, high, (EXPERTS, HIDDEN, INTERMEDIATE // 32), dtype=torch.uint8
        ),
    )


def _fake_layer(scale_low=2, scale_high=255):
    layer = torch.nn.Module()
    w13, w2 = _packed_weights()
    s13, s2 = _scales(scale_low, scale_high)
    layer.w13_weight = w13
    layer.w2_weight = w2
    layer.w13_weight_scale_inv = s13
    layer.w2_weight_scale_inv = s2
    return layer, (w13, w2, s13, s2)


class TestPreparedMxfp4Layout(unittest.TestCase):
    def setUp(self):
        self.layer, self.source = _fake_layer()
        self.weights = moe.HpuPreparedMxfp4ExpertWeights(self.layer)

    def test_block_geometry(self):
        prepared = self.weights
        self.assertEqual(prepared.intermediate, INTERMEDIATE)
        self.assertEqual(prepared.padded_intermediate, PADDED)
        # [experts, blocks, stream] with (N / 128) blocks and (K / 2) * 64
        # int16 words, the layout the operator's decode_shape derives HIDDEN
        # and the intermediate width from.
        self.assertEqual(tuple(prepared.q13.shape), (EXPERTS, 6, HIDDEN // 2 * 64))
        self.assertEqual(tuple(prepared.q2.shape), (EXPERTS, 40, PADDED // 2 * 64))
        self.assertEqual(tuple(prepared.s13.shape), (EXPERTS, 6, HIDDEN // 32 * 128))
        self.assertEqual(tuple(prepared.s2.shape), (EXPERTS, 40, PADDED // 32 * 128))
        self.assertEqual(tuple(prepared.lookup.shape), (128,))
        self.assertEqual(prepared.lookup.dtype, torch.bfloat16)

    def test_q16_round_trip(self):
        w13, w2, _, _ = self.source
        restored13 = moe._restore_q16(self.weights.q13)
        restored2 = moe._restore_q16(self.weights.q2)
        self.assertTrue(
            torch.equal(restored13, moe._pad_split_rows(w13, 2 * PADDED, 0))
        )
        self.assertTrue(torch.equal(restored2, moe._pad_reduction(w2, PADDED // 2, 0)))

    def test_s16_round_trip_preserves_every_code(self):
        _, _, s13, s2 = self.source
        # Codes 0 and 1 decode as BF16 subnormals and 255 is NaN, but all of
        # them are recoverable from the stored bytes.
        s13 = s13.clone()
        s13[0, 0, 0], s13[0, 0, 1], s13[0, 0, 2] = 0, 1, 255
        layer = torch.nn.Module()
        w13, w2 = _packed_weights()
        layer.w13_weight, layer.w2_weight = w13, w2
        layer.w13_weight_scale_inv, layer.w2_weight_scale_inv = s13, s2
        prepared = moe.HpuPreparedMxfp4ExpertWeights(layer)
        self.assertTrue(
            torch.equal(
                moe._restore_s16(prepared.s13),
                moe._pad_split_rows(s13, 2 * PADDED, moe._PAD_SCALE_BYTE),
            )
        )
        self.assertTrue(
            torch.equal(
                moe._restore_s16(prepared.s2),
                moe._pad_reduction(s2, PADDED // 32, moe._PAD_SCALE_BYTE),
            )
        )

    def test_pad_contributes_nothing(self):
        restored13 = moe._restore_q16(self.weights.q13)
        restored2 = moe._restore_q16(self.weights.q2)
        # The gate half ends at 288, then its pad, then the up half, then the
        # up pad; the down matrix pads its reduction axis.  Weight code 0 with
        # scale 1.0 is exactly 0.0, so a padded channel adds nothing.
        self.assertFalse(restored13[:, INTERMEDIATE:PADDED].any())
        self.assertFalse(restored13[:, INTERMEDIATE + PADDED : 2 * PADDED].any())
        self.assertFalse(restored2[:, :, INTERMEDIATE // 2 :].any())
        scales13 = moe._restore_s16(self.weights.s13)
        scales2 = moe._restore_s16(self.weights.s2)
        self.assertTrue((scales13[:, INTERMEDIATE:PADDED] == moe._PAD_SCALE_BYTE).all())
        self.assertTrue(
            (
                scales13[:, INTERMEDIATE + PADDED : 2 * PADDED] == moe._PAD_SCALE_BYTE
            ).all()
        )
        self.assertTrue(
            (scales2[:, :, INTERMEDIATE // 32 :] == moe._PAD_SCALE_BYTE).all()
        )

    def test_normal_scale_hint(self):
        layer, _ = _fake_layer(2, 255)
        self.assertTrue(moe.HpuPreparedMxfp4ExpertWeights(layer).normal)
        layer, _ = _fake_layer(3, 255)
        layer.w2_weight_scale_inv[0, 0, 0] = 1
        self.assertFalse(moe.HpuPreparedMxfp4ExpertWeights(layer).normal)

    def test_validate_rejects_off_geometry(self):
        lookup = self.weights.lookup
        with self.assertRaises(ValueError):
            # 39 output blocks is 4992, not the 5120 the Q13 stream reduces to.
            moe._validate_prepared(
                self.weights.q13,
                torch.empty(EXPERTS, 39, 12288, dtype=torch.int16),
                self.weights.s13,
                self.weights.s2,
                lookup,
            )
        with self.assertRaises(ValueError):
            moe._validate_prepared(
                self.weights.q13,
                self.weights.q2,
                self.weights.s13,
                torch.empty(EXPERTS, 40, 512, dtype=torch.bfloat16),
                lookup,
            )
        with self.assertRaises(ValueError):
            moe._validate_prepared(
                self.weights.q13,
                self.weights.q2,
                self.weights.s13,
                self.weights.s2,
                torch.empty(64, dtype=torch.bfloat16),
            )

    def test_unpadded_shard_is_rejected(self):
        # The 8-way split leaves 576 gate/up rows, which is not a whole number
        # of 128-row blocks: the padding is what makes the shard addressable.
        with self.assertRaises(ValueError):
            moe._prepare_q16(
                torch.randint(0, 256, (EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2))
            )


class TestPreparedMoeWeights(unittest.TestCase):
    def test_prepared_layout_is_opt_in(self):
        # A serve that used the prepared operator was incoherent on this model,
        # and it is slower and heavier than the per-expert one, so the shipped
        # default is the per-expert operator and the prepared layout has to be
        # asked for by name.
        layer, (w13, _, _, _) = _fake_layer(2, 255)
        weights = moe.HpuMxfp4MoeWeights(layer)
        self.assertIsNone(weights.prepared)
        self.assertIn("views w12=", weights.describe())
        self.assertIs(layer.w13_weight, w13)
        self.assertEqual(len(weights.expert_views()[0]), EXPERTS)

    def test_prepared_replaces_and_releases_the_source(self):
        original = moe._PREPARED_MOE
        moe._PREPARED_MOE = True
        try:
            layer, _ = _fake_layer(2, 255)
            weights = moe.HpuMxfp4MoeWeights(layer)
        finally:
            moe._PREPARED_MOE = original
        self.assertIsNotNone(weights.prepared)
        self.assertIn("prepared q13=", weights.describe())
        self.assertIsNone(layer.w13_weight)
        self.assertIsNone(layer.w2_weight_scale_inv)
        # The views pin storage the layer no longer owns, so they are not
        # bound and the generic operator cannot be asked for them.
        with self.assertRaises(ValueError):
            weights.expert_views()

    def test_views_survive_when_the_source_is_kept(self):
        original, release = moe._PREPARED_MOE, moe._RELEASE_SOURCE
        moe._PREPARED_MOE = True
        moe._RELEASE_SOURCE = False
        try:
            layer, (w13, w2, _, _) = _fake_layer(2, 255)
            weights = moe.HpuMxfp4MoeWeights(layer)
        finally:
            moe._PREPARED_MOE, moe._RELEASE_SOURCE = original, release
        self.assertIsNotNone(weights.prepared)
        self.assertIs(layer.w13_weight, w13)
        w12, w3, s12, s3 = weights.expert_views()
        self.assertEqual(len(w12), EXPERTS)
        self.assertTrue(torch.equal(w12[0], w13[0]))
        self.assertTrue(torch.equal(w3[4], w2[4]))
        self.assertEqual(tuple(s12[2].shape), (2 * INTERMEDIATE, HIDDEN // 32))
        self.assertEqual(tuple(s3[1].shape), (HIDDEN, INTERMEDIATE // 32))


class TestRoutingOrder(unittest.TestCase):
    def test_tile_plan(self):
        self.assertEqual(moe._prepared_tiles(1, 128), [(0, 1)])
        self.assertEqual(moe._prepared_tiles(128, 128), [(0, 128)])
        self.assertEqual(
            moe._prepared_tiles(300, 128), [(0, 128), (128, 256), (256, 300)]
        )
        with self.assertRaises(ValueError):
            moe._prepared_tiles(0, 128)
        with self.assertRaises(ValueError):
            moe._prepared_tiles(8, 0)

    def test_ids_and_weights_are_permuted_together(self):
        ids = torch.tensor([[5, 2, 9], [1, 1, 0]], dtype=torch.int64)
        weights = torch.tensor([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]])
        ordered_ids, ordered_weights = moe._ordered_routing(ids, weights)
        self.assertEqual(ordered_ids.tolist(), [[2, 5, 9], [0, 1, 1]])
        self.assertEqual(ordered_weights.tolist(), [[2.0, 1.0, 4.0], [32.0, 8.0, 16.0]])

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            moe._ordered_routing(
                torch.zeros(2, 6, dtype=torch.int64), torch.zeros(2, 3)
            )


class TestLoadTimeMoeBinding(unittest.TestCase):
    """The routed-expert ABI is built by the loader path, not the first token.

    ``build_hpu_mxfp4_moe`` used to be reached only from
    ``hpu_mxfp4_moe_apply``, i.e. from the first forward, which runs after the
    KV pool has been sized; these pin the load-time pass over the model.
    """

    @staticmethod
    def _fp4_moe():
        layer, source = _fake_layer()
        layer.quant_method = SimpleNamespace(is_fp4_expert=True)
        return layer, source

    def test_preload_binds_every_fp4_expert_moe(self):
        layers = [self._fp4_moe()[0] for _ in range(2)]
        not_fp4 = torch.nn.Module()
        not_fp4.quant_method = SimpleNamespace(is_fp4_expert=False)
        no_quant_method = torch.nn.Module()
        model = torch.nn.ModuleList([*layers, not_fp4, no_quant_method])
        self.assertEqual(moe.preload_hpu_mxfp4_moe(model), 2)
        for layer in layers:
            self.assertIsInstance(
                layer.quant_method._hpu_moe_weights, moe.HpuMxfp4MoeWeights
            )
        self.assertFalse(hasattr(not_fp4.quant_method, "_hpu_moe_weights"))

    def test_the_forward_entry_point_reuses_the_bind(self):
        layer, _ = self._fp4_moe()
        moe.preload_hpu_mxfp4_moe(torch.nn.ModuleList([layer]))
        with patch.object(
            moe, "HpuMxfp4MoeWeights", side_effect=AssertionError("rebuilt")
        ):
            weights = moe.build_hpu_mxfp4_moe(layer.quant_method, layer)
        self.assertIs(weights, layer.quant_method._hpu_moe_weights)

    def test_prepared_preload_fails_closed_on_a_missing_operator(self):
        # The prepared layout is the one path that calls a native extension
        # operator, so the missing install has to fail here, at load time, and
        # not on the first decoded token.
        layer, _ = self._fp4_moe()
        original = moe._PREPARED_MOE
        moe._PREPARED_MOE = True
        try:
            with patch.object(
                moe,
                "_prepared_moe_op",
                side_effect=native.NativeGaudiUnavailable("missing"),
            ):
                with self.assertRaises(native.NativeGaudiUnavailable):
                    moe.preload_hpu_mxfp4_moe(torch.nn.ModuleList([layer]))
        finally:
            moe._PREPARED_MOE = original


if __name__ == "__main__":
    unittest.main()
