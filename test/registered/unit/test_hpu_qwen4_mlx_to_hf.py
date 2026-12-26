"""``devtools/hpu/qwen4_mlx_to_hf.py``: MLX affine dequantization and the MLX -> Hugging Face tensor layout.

The packed format is MLX's, so the cases quantize with a port of ``affine_quantize`` / ``pack_and_quantize``
(ml-explore/mlx ``mlx/ops.cpp``) written bit by bit, independent of the converter's vectorized unpacking.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, stage="base-a", runner_config="cpu")

_PATH = Path(__file__).resolve().parents[3] / "devtools" / "hpu" / "qwen4_mlx_to_hf.py"
_spec = importlib.util.spec_from_file_location("qwen4_mlx_to_hf", _PATH)
assert _spec is not None and _spec.loader is not None
converter = importlib.util.module_from_spec(_spec)
# msgspec resolves a Struct's annotations through sys.modules.
sys.modules[_spec.name] = converter
_spec.loader.exec_module(converter)

GROUP = 64


def _bf16(values: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bit patterns through torch, the dtype's reference rounding."""
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def _from_bf16(raw: np.ndarray) -> np.ndarray:
    return torch.from_numpy(raw.view(np.int16).copy()).view(torch.bfloat16).float().numpy()


def mlx_quantize(w: np.ndarray, bits: int):
    """``mx.quantize(w, 64, bits)`` for a BF16 ``w`` [rows, n]: (uint32 words, BF16 scales, BF16 biases)."""
    rows, n = w.shape
    groups = w.reshape(rows, n // GROUP, GROUP).astype(np.float32)
    w_max, w_min = groups.max(-1, keepdims=True), groups.min(-1, keepdims=True)
    n_bins = np.float32((1 << bits) - 1)
    mask = np.abs(w_min) > np.abs(w_max)
    scales = np.maximum((w_max - w_min) / n_bins, np.float32(1e-7))
    scales = np.where(mask, scales, -scales)
    edge = np.where(mask, w_min, w_max)
    q0 = np.round(edge / scales)
    scales = np.where(q0 != 0, edge / np.where(q0 != 0, q0, 1), scales).astype(np.float32)
    biases = np.where(q0 == 0, np.float32(0), edge).astype(np.float32)
    codes = np.clip(np.round((groups - biases) / scales), 0, n_bins).astype(np.uint32).reshape(rows, n)
    words = np.zeros((rows, n * bits // 32), dtype=np.uint32)
    for row in range(rows):
        for i in range(n):
            for b in range(bits):
                if (int(codes[row, i]) >> b) & 1:
                    position = i * bits + b
                    words[row, position // 32] |= np.uint32(1 << (position % 32))
    return words, _bf16(scales[..., 0]), _bf16(biases[..., 0]), codes


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header, offset = {"__metadata__": {"format": "mlx"}}, 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    encoded = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)) + encoded)
        for _, _, raw in tensors.values():
            fh.write(raw)


class TestMlxDequantize(unittest.TestCase):
    def test_codes_and_values_for_every_width_in_the_checkpoint(self):
        """4/8-bit codes pack whole words, 5/6-bit ones straddle them; all four must come back exactly."""
        rng = np.random.default_rng(0)
        for bits in (4, 5, 6, 8):
            with self.subTest(bits=bits):
                w = _from_bf16(_bf16(rng.standard_normal((3, 4 * GROUP)).astype(np.float32) * 0.05))
                words, scales, biases, codes = mlx_quantize(w, bits)
                np.testing.assert_array_equal(converter.unpack_codes(words, bits), codes)
                scales_f, biases_f = converter.bf16_to_float32(scales), converter.bf16_to_float32(biases)
                np.testing.assert_array_equal(scales_f, _from_bf16(scales))
                values = converter.dequantize(words, scales_f, biases_f, bits=bits, group_size=GROUP)
                expected = codes.reshape(3, 4, GROUP).astype(np.float32) * scales_f[:, :, None] + biases_f[:, :, None]
                np.testing.assert_array_equal(values, expected.reshape(3, -1))
                # Rounding costs half a step; snapping the scale to edge / q0 can clip the far end by about one more.
                step = np.repeat(np.abs(scales_f), GROUP, axis=1)
                self.assertTrue(np.all(np.abs(values - w) <= 1.5 * step + 0.02 * np.abs(w).max()))

    def test_bf16_rounding_is_nearest_even(self):
        rng = np.random.default_rng(1)
        values = np.concatenate(
            [
                rng.standard_normal(4096).astype(np.float32),
                # Exact ties between two BF16 neighbours, with an even and an odd low bit.
                np.array([0x3F808000, 0x3F818000, 0xBF808000, 0x3F80FFFF, 0x00000000], dtype=np.uint32).view(np.float32),
            ]
        )
        np.testing.assert_array_equal(converter.float32_to_bf16(values), _bf16(values))

    def test_words_that_do_not_hold_whole_codes_are_refused(self):
        with self.assertRaises(converter.ConversionError):
            converter.unpack_codes(np.zeros((1, 3), dtype=np.uint32), 5)


class TestConversion(unittest.TestCase):
    """A checkpoint with one tensor of every layout rule, in the released naming."""

    HIDDEN, HC, LOWRANK, EXPERTS, INNER = 64, 2, 4, 3, 64
    TEXT_CONFIG = {
        "hc_count": HC, "ngram_size": 2, "heads_per_ngram": 2, "ngram_vocab_size_base": 50,
        "make_ngram_vocab_size_divisible_by": 40, "split_ngram_parts": 4, "vocab_size": 128, "model_type": "qwen4_moe_text",
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.mlx, self.out, self.reference = root / "mlx", root / "out", root / "reference.json"
        self.mlx.mkdir()
        rng = np.random.default_rng(2)
        self.values: dict[str, np.ndarray] = {}
        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        quantization: dict = {"group_size": GROUP, "bits": 4, "mode": "affine"}

        def quantized(name: str, shape: tuple[int, ...], bits: int) -> None:
            w = _from_bf16(_bf16(rng.standard_normal(shape).astype(np.float32) * 0.05))
            words, scales, biases, codes = mlx_quantize(w.reshape(-1, shape[-1]), bits)
            scales_f, biases_f = _from_bf16(scales), _from_bf16(biases)
            exact = codes.reshape(-1, shape[-1] // GROUP, GROUP).astype(np.float32) * scales_f[:, :, None] + biases_f[:, :, None]
            self.values[name] = _from_bf16(_bf16(exact)).reshape(shape)
            lead = shape[:-1]
            tensors[f"{name}.weight"] = ("U32", lead + (words.shape[-1],), words.tobytes())
            tensors[f"{name}.scales"] = ("BF16", lead + (scales.shape[-1],), scales.tobytes())
            tensors[f"{name}.biases"] = ("BF16", lead + (biases.shape[-1],), biases.tobytes())
            if bits != 4:
                quantization[name] = {"group_size": GROUP, "bits": bits, "mode": "affine"}

        def plain(name: str, shape: tuple[int, ...]) -> None:
            raw = _bf16(rng.standard_normal(shape).astype(np.float32))
            self.values[name] = _from_bf16(raw).reshape(shape)
            tensors[name] = ("BF16", shape, raw.tobytes())

        wide = self.HC * self.HIDDEN
        quantized("lm_head", (128, self.HIDDEN), 6)
        quantized("model.embed_tokens", (128, self.HIDDEN), 6)
        quantized("model.layers.0.self_attn.q_proj", (128, self.HIDDEN), 8)
        quantized("model.layers.0.mlp.switch_mlp.gate_proj", (self.EXPERTS, self.INNER, self.HIDDEN), 6)
        quantized("model.layers.0.mlp.switch_mlp.up_proj", (self.EXPERTS, self.INNER, self.HIDDEN), 6)
        quantized("model.layers.0.mlp.switch_mlp.down_proj", (self.EXPERTS, self.HIDDEN, self.INNER), 4)
        quantized("model.layers.0.attn_hyper_connection.input_mix_weight_down", (self.LOWRANK + self.HC, wide), 8)
        quantized("model.hyper_connection_mixer.input_mix_weight_down", (self.LOWRANK, wide), 8)
        plain("model.layers.0.linear_attn.conv1d.weight", (wide, 4, 1))
        plain("model.layers.0.mlp.gate.weight", (self.EXPERTS, self.HIDDEN))
        plain("model.layers.0.self_attn.q_norm.weight", (16,))
        # ngram_vocab_size_base 50: the two heads' tables hold 53 and 59 rows (the next primes).
        quantized("model.layers.0.ple.ple_embedding.ngram_embedding.0", (53, GROUP), 5)
        quantized("model.layers.0.ple.ple_embedding.ngram_embedding.1", (59, GROUP), 5)
        _write_safetensors(self.mlx / "model-00001-of-00001.safetensors", tensors)
        self.config = {
            "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
            "text_config": self.TEXT_CONFIG, "quantization": quantization, "quantization_config": quantization,
        }
        (self.mlx / "config.json").write_text(json.dumps(self.config))
        (self.mlx / "tokenizer.json").write_text("{}")

        prefix, ple = "model.language_model.", "model.language_model.layers.0.ple.ple_embedding."
        self.expected_shapes = {
            "lm_head.weight": (128, self.HIDDEN),
            prefix + "embed_tokens.weight": (128, self.HIDDEN),
            prefix + "layers.0.self_attn.q_proj.weight": (128, self.HIDDEN),
            prefix + "layers.0.mlp.experts.gate_up_proj": (self.EXPERTS, 2 * self.INNER, self.HIDDEN),
            prefix + "layers.0.mlp.experts.down_proj": (self.EXPERTS, self.HIDDEN, self.INNER),
            prefix + "layers.0.attn_hyper_connection.input_mix_weight_down.weight": (self.LOWRANK, wide),
            prefix + "layers.0.attn_hyper_connection.block_inject_weight.weight": (self.HC, wide),
            prefix + "hyper_connection_mixer.input_mix_weight_down.weight": (self.LOWRANK, wide),
            prefix + "layers.0.linear_attn.conv1d.weight": (wide, 1, 4),
            prefix + "layers.0.mlp.gate.weight": (self.EXPERTS, self.HIDDEN),
            prefix + "layers.0.self_attn.q_norm.weight": (16,),
            **{ple + f"ngram_embedding.shard_{i}.weight": (30, GROUP) for i in range(4)},
        }
        header = {name: {"dtype": "BF16", "shape": list(shape)} for name, shape in self.expected_shapes.items()}
        header[ple + "layer_multipliers"] = {"dtype": "I64", "shape": [2]}
        header[ple + "ngram_heads_offsets"] = {"dtype": "I64", "shape": [2]}
        header[ple + "ngram_heads_vocab_sizes"] = {"dtype": "I64", "shape": [2]}
        header["model.visual.pos_embed.weight"] = {"dtype": "BF16", "shape": [4, 4]}
        header["mtp.fc_hidden.weight"] = {"dtype": "BF16", "shape": [4, 4]}
        self.reference_header = header
        self.reference.write_text(json.dumps({"model-00001-of-00001.safetensors": header}))

    def _convert(self, **overrides) -> None:
        options = {"text_only": True, "jobs": 1, "shard_bytes": 64 << 10}
        options.update(overrides)
        converter.convert(self.mlx, self.out, self.reference, **options)

    def _output(self) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {}
        for shard in sorted(self.out.glob("*.safetensors")):
            tensors.update(load_file(str(shard)))
        return tensors

    def test_layouts_and_values(self):
        self._convert()
        out = self._output()
        self.assertGreater(len(list(self.out.glob("*.safetensors"))), 1)
        prefix, ple = "model.language_model.", "model.language_model.layers.0.ple.ple_embedding."
        self.assertEqual({n: tuple(t.shape) for n, t in out.items() if t.dtype == torch.bfloat16}, self.expected_shapes)

        def assert_equal(name: str, expected: np.ndarray) -> None:
            np.testing.assert_array_equal(out[name].float().numpy(), expected, err_msg=name)

        assert_equal("lm_head.weight", self.values["lm_head"])
        assert_equal(prefix + "layers.0.self_attn.q_proj.weight", self.values["model.layers.0.self_attn.q_proj"])
        gate, up = (self.values[f"model.layers.0.mlp.switch_mlp.{leaf}_proj"] for leaf in ("gate", "up"))
        assert_equal(prefix + "layers.0.mlp.experts.gate_up_proj", np.concatenate([gate, up], axis=1))
        assert_equal(prefix + "layers.0.mlp.experts.down_proj", self.values["model.layers.0.mlp.switch_mlp.down_proj"])
        mix = self.values["model.layers.0.attn_hyper_connection.input_mix_weight_down"]
        assert_equal(prefix + "layers.0.attn_hyper_connection.input_mix_weight_down.weight", mix[: self.LOWRANK])
        assert_equal(prefix + "layers.0.attn_hyper_connection.block_inject_weight.weight", mix[self.LOWRANK :])
        conv = self.values["model.layers.0.linear_attn.conv1d.weight"]
        assert_equal(prefix + "layers.0.linear_attn.conv1d.weight", conv.transpose(0, 2, 1))
        assert_equal(prefix + "layers.0.mlp.gate.weight", self.values["model.layers.0.mlp.gate.weight"])
        # A zero-centred norm gain is stored as 1 + weight.
        assert_equal(prefix + "layers.0.self_attn.q_norm.weight", _from_bf16(_bf16(self.values["model.layers.0.self_attn.q_norm.weight"] - 1)))
        heads = [self.values[f"model.layers.0.ple.ple_embedding.ngram_embedding.{i}"] for i in range(2)]
        table = np.concatenate(heads + [np.zeros((120 - 53 - 59, GROUP), dtype=np.float32)])
        shards = np.concatenate([out[ple + f"ngram_embedding.shard_{i}.weight"].float().numpy() for i in range(4)])
        np.testing.assert_array_equal(shards, table)
        self.assertEqual(out[ple + "ngram_heads_vocab_sizes"].tolist(), [53, 59])
        self.assertEqual(out[ple + "ngram_heads_offsets"].tolist(), [0, 53])

        config = json.loads((self.out / "config.json").read_text())
        self.assertNotIn("quantization", config)
        self.assertNotIn("quantization_config", config)
        self.assertTrue(config["language_model_only"])
        self.assertTrue((self.out / "tokenizer.json").exists())
        converter.verify(self.out, self.reference, text_only=True, reference_weights=None)
        # Against itself as the unquantized weights the error table is all zeros; it must at least run.
        converter.verify(self.out, self.reference, text_only=True, reference_weights=self.out, jobs=2)

    def test_missing_vision_and_mtp_need_the_explicit_flag(self):
        with self.assertRaisesRegex(converter.ConversionError, "pass --text-only"):
            self._convert(text_only=False)
        self.assertFalse(list(self.out.glob("*.safetensors")) if self.out.exists() else [])

    def test_unmapped_missing_and_misshapen_tensors_stop_the_conversion(self):
        header = dict(self.reference_header)
        header["model.language_model.layers.0.self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [8, 64]}
        self.reference.write_text(json.dumps({"s": header}))
        with self.assertRaisesRegex(converter.ConversionError, "1 reference tensors are missing"):
            self._convert()

        header = dict(self.reference_header)
        header["lm_head.weight"] = {"dtype": "BF16", "shape": [64, 128]}
        self.reference.write_text(json.dumps({"s": header}))
        with self.assertRaisesRegex(converter.ConversionError, "1 dtype/shape mismatches"):
            self._convert()

        header = dict(self.reference_header)
        del header["model.language_model.layers.0.mlp.gate.weight"]
        self.reference.write_text(json.dumps({"s": header}))
        with self.assertRaisesRegex(converter.ConversionError, "1 outputs are not in the reference"):
            self._convert()

    def test_unquantized_tensor_without_a_storage_rule_stops_the_conversion(self):
        """Norm gains are stored as 1 + weight and other tensors as is: a new name must not pick one silently."""
        raw = _bf16(np.ones(16, dtype=np.float32))
        _write_safetensors(self.mlx / "model-extra.safetensors", {"model.layers.0.self_attn.v_norm.weight": ("BF16", (16,), raw.tobytes())})
        with self.assertRaisesRegex(converter.ConversionError, "v_norm.weight: no rule"):
            self._convert()

    def test_bits_that_disagree_with_the_packed_shape_stop_the_conversion(self):
        self.config["quantization"]["lm_head"]["bits"] = 8
        (self.mlx / "config.json").write_text(json.dumps(self.config))
        with self.assertRaisesRegex(converter.ConversionError, "lm_head: packed shape"):
            self._convert()

    def test_rerun_keeps_finished_shards_and_rewrites_a_truncated_one(self):
        self._convert()
        shards = sorted(self.out.glob("*.safetensors"))
        reference = {p.name: p.read_bytes() for p in shards}
        stamps = {p.name: p.stat().st_mtime_ns for p in shards}
        with open(shards[1], "r+b") as fh:
            fh.truncate(shards[1].stat().st_size - 8)
        with self.assertRaisesRegex(converter.ConversionError, "bytes, header says"):
            converter.verify(self.out, self.reference, text_only=True, reference_weights=None)
        self._convert()
        for path in shards:
            self.assertEqual(path.read_bytes(), reference[path.name])
            if path != shards[1]:
                self.assertEqual(path.stat().st_mtime_ns, stamps[path.name])


class TestGraft(unittest.TestCase):
    """``graft``: the base checkpoint's vision tower and MTP head byte-copied into a text-only conversion."""

    TEXT_CONFIG = {"hidden_size": 8, "vocab_size": 16, "model_type": "qwen4_moe_text"}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.base, self.out = root / "base", root / "out"
        self.base.mkdir()
        self.out.mkdir()
        rng = np.random.default_rng(3)

        def tensor(dtype: str, shape: tuple[int, ...]) -> tuple[str, tuple[int, ...], bytes]:
            raw = rng.standard_normal(shape).astype(np.float32)
            return dtype, shape, (_bf16(raw) if dtype == "BF16" else raw).tobytes()

        language = {"lm_head.weight": (16, 8), "model.language_model.embed_tokens.weight": (16, 8)}
        self.grafted = {
            "model.visual.merger.linear_fc2.weight": tensor("BF16", (8, 12)),
            "model.visual.pos_embed.weight": tensor("F32", (4, 12)),
            "mtp.fc_hidden.weight": tensor("BF16", (8, 8)),
        }
        _write_safetensors(
            self.base / "model-00001-of-00001.safetensors",
            {**{n: tensor("BF16", s) for n, s in language.items()}, **self.grafted},
        )
        # The abliterated language model: the same names and shapes, other values.
        _write_safetensors(self.out / "model-00001-of-00001.safetensors", {n: tensor("BF16", s) for n, s in language.items()})
        (self.out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {n: "model-00001-of-00001.safetensors" for n in language}})
        )
        ids = {"image_token_id": 5, "video_token_id": 6, "vision_start_token_id": 3, "vision_end_token_id": 4}
        vision = {"out_hidden_size": 8, "depth": 1}
        (self.base / "config.json").write_text(
            json.dumps({"text_config": self.TEXT_CONFIG, "vision_config": vision, "language_model_only": False, **ids})
        )
        (self.out / "config.json").write_text(json.dumps({"text_config": self.TEXT_CONFIG, "language_model_only": True, **ids}))
        (self.base / "preprocessor_config.json").write_text(
            '{"patch_size": 16, "processor_class": "Qwen4VLProcessor", "auto_map": {"AutoProcessor": "x.Y"}}'
        )

    def test_tower_and_head_are_the_base_bytes(self):
        converter.graft(self.out, self.base)
        converter.graft(self.out, self.base)  # a rerun replaces the graft shard
        produced = converter.index_directory(self.out)
        for name, (dtype, shape, raw) in self.grafted.items():
            entry = produced[name]
            self.assertEqual((entry.dtype, entry.shape), (dtype, shape))
            with open(entry.path, "rb") as fh:
                fh.seek(entry.offset)
                self.assertEqual(fh.read(entry.nbytes), raw, name)
        weight_map = json.loads((self.out / "model.safetensors.index.json").read_text())["weight_map"]
        self.assertEqual(weight_map, {n: Path(e.path).name for n, e in produced.items()})
        config = json.loads((self.out / "config.json").read_text())
        self.assertFalse(config["language_model_only"])
        self.assertEqual(config["vision_config"]["out_hidden_size"], 8)
        processor = json.loads((self.out / "preprocessor_config.json").read_text())
        self.assertEqual(processor, {"patch_size": 16, "processor_class": "Qwen3VLProcessor"})

    def test_a_language_model_that_differs_from_the_base_is_refused(self):
        config = json.loads((self.out / "config.json").read_text())
        config["text_config"] = {**self.TEXT_CONFIG, "hidden_size": 16}
        (self.out / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(converter.ConversionError, "text_config differs"):
            converter.graft(self.out, self.base)
        _write_safetensors(self.out / "model-00001-of-00001.safetensors", {"lm_head.weight": ("BF16", (16, 4), bytes(128))})
        with self.assertRaisesRegex(converter.ConversionError, "lm_head.weight"):
            converter.graft(self.out, self.base)


class TestFp8(unittest.TestCase):
    """``fp8``: experts and projections to E4M3 within Gaudi2's +-240 with per-channel scales; the rest byte-copied."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.src, self.out = root / "bf16", root / "fp8"
        self.src.mkdir()
        gen = torch.Generator().manual_seed(0)
        self.experts = (torch.randn(4, 6, 16, generator=gen) * 0.05).to(torch.bfloat16)
        self.experts[1, 2] = 0  # an all-zero channel
        self.q_proj = (torch.randn(8, 16, generator=gen) * 3).to(torch.bfloat16)
        self.gate = torch.randn(4, 16, generator=gen).to(torch.bfloat16)
        raw = lambda t: t.contiguous().view(torch.int16).numpy().tobytes()  # noqa: E731
        p = "model.language_model.layers.0."
        _write_safetensors(self.src / "model-00001-of-00002.safetensors", {
            p + "mlp.experts.gate_up_proj": ("BF16", tuple(self.experts.shape), raw(self.experts)),
            p + "mlp.gate.weight": ("BF16", tuple(self.gate.shape), raw(self.gate)),
        })
        _write_safetensors(self.src / "model-00002-of-00002.safetensors", {
            p + "self_attn.q_proj.weight": ("BF16", tuple(self.q_proj.shape), raw(self.q_proj)),
            "mtp.layers.0.mlp.experts.gate_up_proj": ("BF16", tuple(self.experts.shape), raw(self.experts)),
        })
        (self.src / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 16}}))
        (self.src / "model.safetensors.index.json").write_text("{}")
        (self.src / "tokenizer.json").write_text("{}")

    def tearDown(self):
        self._tmp.cleanup()

    def test_quantized_copied_and_configured(self):
        converter.fp8(self.src, self.out, jobs=1)
        first = load_file(str(self.out / "model-00001-of-00002.safetensors"))
        second = load_file(str(self.out / "model-00002-of-00002.safetensors"))
        p = "model.language_model.layers.0."
        for name, weight, codes, scale in (
            ("experts", self.experts, first[p + "mlp.experts.gate_up_proj"], first[p + "mlp.experts.gate_up_proj_scale"]),
            ("q_proj", self.q_proj, second[p + "self_attn.q_proj.weight"], second[p + "self_attn.q_proj.weight_scale"]),
        ):
            with self.subTest(name):
                self.assertEqual(codes.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(scale.shape), (*weight.shape[:-1], 1))
                self.assertEqual(scale.dtype, torch.float32)
                self.assertLessEqual(codes.float().abs().max().item(), 240.0)
                self.assertFalse(bool(((codes.view(torch.uint8) & 0x7F) >= 0x78).any()))
                # Each channel's largest value is exactly +-240 times its scale; the rest within E4M3's rounding.
                restored = codes.float() * scale
                torch.testing.assert_close(restored, weight.float(), rtol=1 / 16, atol=1e-30)
        self.assertTrue(bool((first[p + "mlp.experts.gate_up_proj"][1, 2].float() == 0).all()))
        self.assertTrue(torch.equal(first[p + "mlp.gate.weight"], self.gate))
        self.assertTrue(torch.equal(second["mtp.layers.0.mlp.experts.gate_up_proj"], self.experts))
        config = json.loads((self.out / "config.json").read_text())
        self.assertEqual(config["quantization_config"]["quant_method"], "w8a8_fp8")
        self.assertIn("mlp.gate", config["quantization_config"]["ignored_layers"])
        index = json.loads((self.out / "model.safetensors.index.json").read_text())
        self.assertEqual(index["weight_map"][p + "self_attn.q_proj.weight_scale"], "model-00002-of-00002.safetensors")
        self.assertTrue((self.out / "tokenizer.json").is_file())

    def test_experts_only_leaves_the_projections_bf16(self):
        converter.fp8(self.src, self.out, jobs=1, experts_only=True)
        first = load_file(str(self.out / "model-00001-of-00002.safetensors"))
        second = load_file(str(self.out / "model-00002-of-00002.safetensors"))
        p = "model.language_model.layers.0."
        self.assertEqual(first[p + "mlp.experts.gate_up_proj"].dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(second[p + "self_attn.q_proj.weight"], self.q_proj))
        self.assertNotIn(p + "self_attn.q_proj.weight_scale", second)
        ignored = json.loads((self.out / "config.json").read_text())["quantization_config"]["ignored_layers"]
        from sglang.srt.layers.quantization.utils import is_layer_skipped

        for prefix in ("model.layers.3.self_attn.qkv_proj", "model.layers.3.self_attn.o_proj",
                       "model.layers.0.linear_attn.in_proj_qkvz", "model.layers.0.linear_attn.out_proj",
                       "model.layers.0.linear_attn.in_proj_ba", "model.layers.0.mlp.shared_expert.gate_up_proj",
                       "model.layers.0.mlp.shared_expert.down_proj", "model.layers.0.mlp.gate"):
            self.assertTrue(is_layer_skipped(prefix, ignored), prefix)
        self.assertFalse(is_layer_skipped("model.layers.0.mlp.experts", ignored))

    def test_rerun_keeps_shards_and_in_place_is_refused(self):
        converter.fp8(self.src, self.out, jobs=1)
        message, _ = converter._fp8_shard(
            str(self.src / "model-00001-of-00002.safetensors"), str(self.out / "model-00001-of-00002.safetensors")
        )
        self.assertIn("kept", message)
        with self.assertRaisesRegex(converter.ConversionError, "new directory"):
            converter.fp8(self.src, self.src, jobs=1)
        with self.assertRaisesRegex(converter.ConversionError, "already quantized"):
            converter.fp8(self.out, self.out.parent / "again", jobs=1)


if __name__ == "__main__":
    unittest.main()
