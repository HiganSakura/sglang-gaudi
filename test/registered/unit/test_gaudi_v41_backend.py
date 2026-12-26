"""CPU tests for the Gaudi DeepSeek-V4.1 attention backend integration.

Also pins the load-time weight bind (see ``preload_dsv41_attention``): the
orchestrators and the shared CSA2 state are built from the loader path so the
KV pool, sized after it, is charged for them.
"""

from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.hardware_backend.hpu import moe, native
from sglang.srt.hardware_backend.hpu.attention import dsv4_backend
from sglang.srt.hardware_backend.hpu.dsv4 import ops, weights
from sglang.srt.model_executor import model_runner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

HIDDEN = 16
Q_LORA = 8
HEADS = 2
GROUPS = 1
INDEX_HEADS = 4
INDEX_DIM = 128


class _Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))


class _FakeLayer(nn.Module):
    def __init__(self, ratio):
        super().__init__()
        self.layer_id = 0
        self.compress_ratio = ratio
        self.n_local_heads = HEADS
        self.n_local_groups = GROUPS
        self.attn_tp_size = 1
        self.eps = 1e-6
        self.q_lora_rank = Q_LORA
        self.fuse_wqa_wkv = False
        self.wq_a = nn.Linear(HIDDEN, Q_LORA, bias=False)
        self.wkv = nn.Linear(HIDDEN, 512, bias=False)
        self.q_norm = _Norm(Q_LORA)
        self.wq_b = nn.Linear(Q_LORA, HEADS * 512, bias=False)
        self.kv_norm = _Norm(512)
        self.wo_a = nn.Linear(HEADS * 512 // GROUPS, GROUPS * 1024, bias=False)
        self.wo_b = nn.Linear(GROUPS * 1024, HIDDEN, bias=False)
        self.attn_sink = nn.Parameter(torch.zeros(HEADS))
        if ratio:
            self.compressor = SimpleNamespace(
                wkv=nn.Linear(HIDDEN, 512, bias=False, dtype=torch.float32),
                wgate=nn.Linear(HIDDEN, 512, bias=False, dtype=torch.float32),
                norm=_Norm(512),
            )
            self.indexer = SimpleNamespace(
                n_local_heads=INDEX_HEADS,
                wk=nn.Linear(512, INDEX_DIM, bias=False),
                k_norm=_Norm(INDEX_DIM),
                wq_b=nn.Linear(Q_LORA, INDEX_HEADS * INDEX_DIM, bias=False),
                weights_proj=nn.Linear(HIDDEN, INDEX_HEADS, bias=False),
            )
        else:
            self.compressor = None
            self.indexer = None
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, 0.05)


def _hf_config(ratio):
    # Ratio-1/2 layers own their compressed source; ratio-0 layers never do.
    compressed = ratio in (1, 2)
    return SimpleNamespace(
        hidden_size=5120,
        kv_source_layer_ids=[0] if compressed else [],
        compress_ratios=[ratio, ratio],
        index_source_layer_ids=[0] if compressed else [],
        candidate_source_layer_id=0 if compressed else -1,
        candidate_topk_blocks=4,
        qk_rope_head_dim=64,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_scaling={
            "original_max_position_embeddings": 0,
            "factor": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        num_hidden_layers=2,
        num_attention_heads=HEADS,
        o_groups=GROUPS,
        index_n_heads=INDEX_HEADS,
        rms_norm_eps=1e-6,
        sliding_window=4,
    )


def _runner(ratio):
    return SimpleNamespace(
        device="cpu",
        page_size=128,
        model_config=SimpleNamespace(
            head_dim=512,
            context_len=1024,
            hf_text_config=_hf_config(ratio),
            hf_config=_hf_config(ratio),
        ),
    )


def _backend(ratio):
    with patch.object(native, "load", return_value="fake-extension"):
        return dsv4_backend.DeepseekV4HpuAttnBackend(_runner(ratio))


class TestConfigExtraction(unittest.TestCase):
    def test_builds_csa2_config(self):
        config = dsv4_backend._dsv41_config(_runner(1).model_config)
        self.assertEqual(config["kv_source_layer_ids"], [0])
        self.assertEqual(config["compress_ratios"], [1, 1])
        self.assertEqual(config["candidate_source_layer_id"], 0)
        self.assertEqual(config["rope_scaling"]["beta_slow"], 1)

    def test_ratio_zero_config_has_no_compressed_source(self):
        config = dsv4_backend._dsv41_config(_runner(0).model_config)
        self.assertEqual(config["kv_source_layer_ids"], [])
        self.assertEqual(config["candidate_source_layer_id"], -1)


class TestSearchBucket(unittest.TestCase):
    def test_short_prefix_keeps_the_static_window(self):
        self.assertEqual(dsv4_backend._search_bucket(1, 4096), 512)
        self.assertEqual(dsv4_backend._search_bucket(512, 4096), 512)

    def test_longer_prefix_steps_through_powers_of_two(self):
        self.assertEqual(dsv4_backend._search_bucket(513, 4096), 1024)
        self.assertEqual(dsv4_backend._search_bucket(1024, 4096), 1024)
        self.assertEqual(dsv4_backend._search_bucket(1025, 4096), 2048)

    def test_bucket_is_clamped_to_the_context(self):
        self.assertEqual(dsv4_backend._search_bucket(1000, 1000), 1000)

    def test_out_of_range_prefix_fails_closed(self):
        with self.assertRaises(ValueError):
            dsv4_backend._search_bucket(0, 1024)
        with self.assertRaises(ValueError):
            dsv4_backend._search_bucket(1025, 1024)


class TestGeometryValidation(unittest.TestCase):
    def _validated(self):
        model_config = _runner(1).model_config
        config = dsv4_backend._dsv41_config(model_config)
        dsv4_backend.validate_geometry(model_config.hf_text_config, 512, config)
        return model_config, config

    def test_accepts_the_native_shape(self):
        self._validated()

    def test_rejects_a_foreign_head_dim(self):
        _, config = self._validated()
        with self.assertRaises(ValueError):
            dsv4_backend.validate_geometry(
                _runner(1).model_config.hf_text_config, 128, config
            )

    def test_rejects_a_foreign_hidden_width(self):
        model_config, config = self._validated()
        model_config.hf_text_config.hidden_size = 4096
        with self.assertRaises(ValueError):
            dsv4_backend.validate_geometry(model_config.hf_text_config, 512, config)

    def test_rejects_a_foreign_rope_width(self):
        model_config, config = self._validated()
        config["qk_rope_head_dim"] = 32
        with self.assertRaises(ValueError):
            dsv4_backend.validate_geometry(model_config.hf_text_config, 512, config)

    def test_rejects_an_unsupported_compression_ratio(self):
        model_config, config = self._validated()
        config["compress_ratios"] = [4, 4]
        with self.assertRaises(ValueError):
            dsv4_backend.validate_geometry(model_config.hf_text_config, 512, config)


class TestBlockDequant(unittest.TestCase):
    def test_block_scales_expand_row_major(self):
        weight = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).to(torch.float8_e4m3fn)
        scale = torch.tensor([[0.5, 2.0]])
        out = weights.dequantize_block_fp8(weight, scale, [1, 2])
        expected = torch.tensor([[0.5, 1.0, 6.0, 8.0]])
        self.assertTrue(torch.equal(out, expected.to(torch.bfloat16)))

    def test_module_weight_dequantizes_fp8(self):
        module = nn.Module()
        module.weight = nn.Parameter(
            torch.ones(2, 4).to(torch.float8_e4m3fn), requires_grad=False
        )
        module.weight_scale_inv = nn.Parameter(
            torch.full((2, 2), 0.5), requires_grad=False
        )
        module.quant_method = SimpleNamespace(
            quant_config=SimpleNamespace(weight_block_size=[1, 2])
        )
        out = weights.module_weight(module)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, torch.full((2, 4), 0.5, dtype=torch.bfloat16)))

    def test_bf16_module_passes_through(self):
        module = SimpleNamespace(weight=torch.ones(2, 4, dtype=torch.bfloat16))
        self.assertTrue(torch.equal(weights.module_weight(module), module.weight))


class TestLayerWeights(unittest.TestCase):
    def test_binds_every_projection(self):
        prepared = weights.layer_weights_from_module(_FakeLayer(1))
        self.assertEqual(tuple(prepared.wq_a.shape), (Q_LORA, HIDDEN))
        self.assertEqual(tuple(prepared.wq_b.shape), (HEADS * 512, Q_LORA))
        self.assertEqual(
            tuple(prepared.indexer_wq_b.shape), (INDEX_HEADS * INDEX_DIM, Q_LORA)
        )
        self.assertIsNone(prepared.fused_qkv)

    def test_ratio_zero_has_no_compressor(self):
        prepared = weights.layer_weights_from_module(_FakeLayer(0))
        self.assertIsNone(prepared.compressor_wkv)
        self.assertIsNone(prepared.indexer_wq_b)


class TestBackendForward(unittest.TestCase):
    def _run_prefill(self, ratio):
        backend = _backend(ratio)
        layer = _FakeLayer(ratio)
        value = torch.randn(8, HIDDEN, dtype=torch.bfloat16)
        positions = torch.arange(8, dtype=torch.int64)
        captured = {}

        def fake_sparse_mla(query, cache, indices, sink, scale):
            captured["cache"] = cache
            captured["indices"] = indices
            return torch.zeros(query.shape[0], HEADS, 512, dtype=torch.bfloat16)

        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_idle=lambda: False,
                is_decode=lambda: False,
                is_extend_or_draft_extend_or_mixed=lambda: True,
            ),
            # ``needs_cpu_seq_lens=True`` keeps this host mirror available; the
            # search bucket is derived from it instead of a device read.
            seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
        )
        with patch.object(ops, "sparse_mla", side_effect=fake_sparse_mla):
            output = backend.forward_dsv41_layer(layer, value, positions, forward_batch)
        return output, captured, backend, layer

    def test_prefill_ratio_one(self):
        output, captured, backend, layer = self._run_prefill(1)
        self.assertEqual(tuple(output.shape), (8, HIDDEN))
        # Window-1 prefix rows, the prompt rows, and the bucketed compressed
        # workspace that carries the fixed 512-row search window.
        self.assertEqual(tuple(captured["cache"].shape), (3 + 8 + 512, 512))
        attention = backend.dsv41_attention(layer)
        self.assertIs(attention, backend._dsv41_attention[0])
        self.assertEqual(attention.search_length, 512)

    def test_prefill_ratio_zero(self):
        output, captured, backend, layer = self._run_prefill(0)
        self.assertEqual(tuple(output.shape), (8, HIDDEN))
        self.assertEqual(tuple(captured["cache"].shape), (3 + 8, 512))
        self.assertEqual(backend.dsv41_attention(layer).search_length, 512)

    def test_decode_ratio_one(self):
        backend = _backend(1)
        layer = _FakeLayer(1)
        value = torch.randn(1, HIDDEN, dtype=torch.bfloat16)
        positions = torch.tensor([3], dtype=torch.int64)
        captured = {}

        def fake_kv(*args, **kwargs):
            return torch.randn(1, 512, dtype=torch.bfloat16)

        def fake_sparse_mla(query, cache, indices, sink, scale):
            captured["cache"] = cache
            return torch.zeros(query.shape[0], HEADS, 512, dtype=torch.bfloat16)

        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_idle=lambda: False,
                is_decode=lambda: True,
                is_extend_or_draft_extend_or_mixed=lambda: False,
            ),
            seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        )
        with (
            patch.object(ops, "kv_norm_rope", side_effect=fake_kv),
            patch.object(ops, "sparse_mla", side_effect=fake_sparse_mla),
        ):
            output = backend.forward_dsv41_layer(layer, value, positions, forward_batch)
        self.assertEqual(tuple(output.shape), (1, HIDDEN))
        self.assertEqual(tuple(captured["cache"].shape), (256 + 512, 512))

    def test_generic_forward_fails_closed(self):
        backend = _backend(1)
        with self.assertRaises(NotImplementedError):
            backend.forward(None, None, None, None, None)

    def test_idle_returns_zeros(self):
        backend = _backend(1)
        value = torch.randn(1, HIDDEN, dtype=torch.bfloat16)
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: True)
        )
        out = backend.forward_dsv41_layer(
            _FakeLayer(1), value, torch.tensor([0]), forward_batch
        )
        self.assertTrue(torch.equal(out, torch.zeros_like(value)))


class TestBackendStartup(unittest.TestCase):
    def test_missing_native_extension_fails_closed(self):
        self.assertFalse(native.is_loaded())
        with patch.object(native, "resolve_extension_path", return_value=None):
            with self.assertRaises(native.NativeGaudiUnavailable):
                dsv4_backend.DeepseekV4HpuAttnBackend(_runner(1))

    def test_rejects_foreign_head_dim(self):
        runner = _runner(1)
        runner.model_config.head_dim = 128
        with patch.object(native, "load", return_value="fake-extension"):
            with self.assertRaises(ValueError):
                dsv4_backend.DeepseekV4HpuAttnBackend(runner)


def _preloadable_model(*ratios):
    """A model of V4.1 attention layers, as the load-time pass finds them."""
    layers = [_FakeLayer(ratio) for ratio in ratios]
    for layer_id, layer in enumerate(layers):
        layer.layer_id = layer_id
    return nn.ModuleList(layers), layers


def _prefill_batch(rows):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: False,
            is_extend_or_draft_extend_or_mixed=lambda: True,
        ),
        seq_lens_cpu=torch.tensor([rows], dtype=torch.int32),
    )


class TestLoadTimeBinding(unittest.TestCase):
    """The bind runs in the loader path, not on the first forward.

    ``dsv41_attention`` binds lazily, and the first forward runs after
    ``init_memory_pools`` has sized the KV pool, so the orchestrators and the
    CSA2 state used to be allocated out of the pool's budget.  These pin the
    load-time pass, the adoption that keeps the backend from allocating a
    second copy, and the lazy fallback that still serves without one.
    """

    def test_preload_binds_every_layer(self):
        runner = _runner(1)
        runner.model, _ = _preloadable_model(1, 1)
        with patch.object(native, "load", return_value="fake-extension"):
            bound = dsv4_backend.preload_dsv41_attention(runner)
        self.assertEqual(bound, 2)
        bindings = getattr(runner, dsv4_backend._PRELOAD_ATTR)
        self.assertEqual(set(bindings.orchestrators), {0, 1})
        self.assertIsNotNone(bindings.state)

    def test_backend_adopts_the_preload_instead_of_allocating_again(self):
        runner = _runner(1)
        runner.model, layers = _preloadable_model(1, 1)
        with patch.object(native, "load", return_value="fake-extension"):
            dsv4_backend.preload_dsv41_attention(runner)
            backend = dsv4_backend.DeepseekV4HpuAttnBackend(runner)
        bindings = getattr(runner, dsv4_backend._PRELOAD_ATTR)
        self.assertIs(backend.shared_state(), bindings.state)
        for layer in layers:
            self.assertIs(
                backend.dsv41_attention(layer),
                bindings.orchestrators[layer.layer_id],
            )

    def test_forward_does_not_bind(self):
        runner = _runner(1)
        runner.model, layers = _preloadable_model(1)
        with patch.object(native, "load", return_value="fake-extension"):
            dsv4_backend.preload_dsv41_attention(runner)
            backend = dsv4_backend.DeepseekV4HpuAttnBackend(runner)
        bound = backend.dsv41_attention(layers[0])

        def fake_sparse_mla(query, cache, indices, sink, scale):
            return torch.zeros(query.shape[0], HEADS, 512, dtype=torch.bfloat16)

        with (
            patch.object(
                dsv4_backend,
                "PagedCSA2Attention",
                side_effect=AssertionError("bound on the forward path"),
            ),
            patch.object(ops, "sparse_mla", side_effect=fake_sparse_mla),
        ):
            output = backend.forward_dsv41_layer(
                layers[0],
                torch.randn(8, HIDDEN, dtype=torch.bfloat16),
                torch.arange(8, dtype=torch.int64),
                _prefill_batch(8),
            )
        self.assertEqual(tuple(output.shape), (8, HIDDEN))
        self.assertIs(backend.dsv41_attention(layers[0]), bound)

    def test_the_lazy_fallback_survives(self):
        backend = _backend(1)
        layer = _FakeLayer(1)
        self.assertEqual(backend._dsv41_attention, {})
        self.assertIs(backend.dsv41_attention(layer), backend._dsv41_attention[0])

    def test_wrapper_binds_both_halves_on_the_hpu_v4_1_route(self):
        runner = _runner(1)
        runner.model, _ = _preloadable_model(1, 1)
        with (
            patch.object(dsv4_backend, "is_hpu", return_value=True),
            patch.object(native, "load", return_value="fake-extension"),
            patch.object(moe, "preload_hpu_mxfp4_moe", return_value=2) as bind_moe,
        ):
            dsv4_backend.preload_dsv41_weights(runner)
        bindings = getattr(runner, dsv4_backend._PRELOAD_ATTR)
        self.assertEqual(set(bindings.orchestrators), {0, 1})
        bind_moe.assert_called_once_with(runner.model)

    def test_a_non_hpu_route_is_left_alone(self):
        runner = _runner(1)
        runner.model, _ = _preloadable_model(1)
        with patch.object(dsv4_backend, "is_hpu", return_value=False):
            dsv4_backend.preload_dsv41_weights(runner)
        self.assertIsNone(getattr(runner, dsv4_backend._PRELOAD_ATTR, None))

    def test_a_foreign_checkpoint_is_left_alone(self):
        runner = _runner(1)
        runner.model, _ = _preloadable_model(1)
        runner.model_config.hf_text_config = SimpleNamespace(hidden_size=5120)
        with (
            patch.object(dsv4_backend, "is_hpu", return_value=True),
            patch.object(native, "load", return_value="fake-extension") as load,
        ):
            dsv4_backend.preload_dsv41_weights(runner)
        load.assert_not_called()
        self.assertIsNone(getattr(runner, dsv4_backend._PRELOAD_ATTR, None))


class TestLoadTimeCallSite(unittest.TestCase):
    def test_load_model_drives_the_bind(self):
        """The pass has to run from the loader path, before the KV pool.

        ``init_memory_pools`` sizes the pool between ``load_model`` and
        ``init_attention_backends``, where the backend is built, so the loader
        is the only point that can charge the pool for the bind.  Asserted
        against the source because building a real runner needs a device.
        """
        source = inspect.getsource(model_runner.ModelRunner.load_model)
        self.assertIn("preload_dsv41_weights(self)", source)


if __name__ == "__main__":
    unittest.main()
