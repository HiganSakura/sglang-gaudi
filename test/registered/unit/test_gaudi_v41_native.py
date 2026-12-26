"""Unit coverage for the native Gaudi DeepSeek-V4.1 operator loader."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.hpu import native
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_ENVS = (
    "SGLANG_HPU_DSV4_NATIVE_LIBRARY",
    "SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR",
    "VLLM_HPU_DSV4_TPC_OP_LIBRARY",
    "VLLM_HPU_DSV41_NATIVE_LIBRARY_DIR",
)


class TestNativeResolution(unittest.TestCase):
    def test_no_environment_returns_none(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(native.resolve_extension_path())

    def test_explicit_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "hpu_dsv4_sparse_attn_pt2.so")
            open(path, "w").close()
            with patch.dict(
                os.environ, {"SGLANG_HPU_DSV4_NATIVE_LIBRARY": path}, clear=True
            ):
                self.assertEqual(native.resolve_extension_path(), path)

    def test_missing_explicit_file(self):
        with patch.dict(
            os.environ, {"SGLANG_HPU_DSV4_NATIVE_LIBRARY": "/nope.so"}, clear=True
        ):
            self.assertIsNone(native.resolve_extension_path())

    def test_directory_glob(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(
                directory, "hpu_dsv4_sparse_attn_pt2.cpython-312-x86_64-linux-gnu.so"
            )
            open(path, "w").close()
            with patch.dict(
                os.environ,
                {"SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR": directory},
                clear=True,
            ):
                self.assertEqual(native.resolve_extension_path(), path)

    def test_vllm_directory_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "hpu_dsv4_sparse_attn_pt2.so")
            open(path, "w").close()
            with patch.dict(
                os.environ, {"VLLM_HPU_DSV41_NATIVE_LIBRARY_DIR": directory}, clear=True
            ):
                self.assertEqual(native.resolve_extension_path(), path)


class TestNativeLoader(unittest.TestCase):
    def test_load_fails_closed_without_extension(self):
        with patch.object(native, "resolve_extension_path", return_value=None):
            with self.assertRaises(native.NativeGaudiUnavailable):
                native.load()

    def test_required_ops_cover_prefill_and_decode(self):
        self.assertIn("custom_deepseek_v41_prefill_mla_mme_gaudi2", native.REQUIRED_OPS)
        self.assertIn("custom_deepseek_v41_mla_mme_gaudi2", native.REQUIRED_OPS)
        self.assertIn(
            "custom_deepseek_v41_compressor_pair_bf16_gaudi2", native.REQUIRED_OPS
        )

    def test_required_ops_cover_sparse_attention(self):
        self.assertIn("custom_deepseek_v4_sparse_attn_bf16_gaudi2", native.REQUIRED_OPS)

    def test_profile_tuples_are_declared(self):
        self.assertEqual(len(native.RUNTIME_INDEXER_OPS), 4)
        self.assertEqual(len(native.DECODED_KV_OPS), 4)
        self.assertIn(
            "custom_deepseek_v41_index_emit_gaudi2", native.RUNTIME_INDEXER_OPS
        )
        self.assertIn(
            "custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2",
            native.DECODED_KV_OPS,
        )
        # An operator either belongs to the always-on set or to one optional
        # profile, never both.
        required = set(native.REQUIRED_OPS)
        self.assertFalse(required & set(native.RUNTIME_INDEXER_OPS))
        self.assertFalse(required & set(native.DECODED_KV_OPS))


class TestOwnStorage(unittest.TestCase):
    """A view argument reaches the operator as an empty tensor, so the wrapper
    hands it its own storage.  ``detach()`` clears ``_base`` and ``_is_view()``
    on the result, which is why the predicate also compares the storage size."""

    def test_leaf_tensor_is_passed_through(self):
        value = torch.zeros(8, dtype=torch.float32)
        self.assertIs(native.own_storage(value), value)

    def test_slice_view_is_materialized(self):
        value = torch.zeros(8, dtype=torch.float32)
        view = value[:4]
        self.assertTrue(native._aliases_storage(view))
        materialized = native.own_storage(view)
        self.assertIsNot(materialized, view)
        self.assertEqual(materialized.tolist(), view.tolist())

    def test_detached_slice_view_is_materialized(self):
        value = torch.zeros(64, dtype=torch.float32)
        detached = value[:4].detach().float()
        self.assertIsNone(detached._base)
        self.assertFalse(detached._is_view())
        self.assertTrue(native._aliases_storage(detached))
        materialized = native.own_storage(detached)
        self.assertIsNot(materialized, detached)
        self.assertEqual(materialized.tolist(), detached.tolist())

    def test_whole_storage_view_keeps_its_data(self):
        value = torch.arange(4, dtype=torch.float32)
        reshaped = value.reshape(-1)
        materialized = native.own_storage(reshaped)
        self.assertEqual(materialized.tolist(), value.tolist())


class TestRequireOps(unittest.TestCase):
    def test_missing_profile_op_fails_closed(self):
        missing = native.RUNTIME_INDEXER_OPS[0]

        def registered(name):
            return name != missing

        with (
            patch.object(native, "load", return_value="fake-extension"),
            patch.object(native, "_registered", side_effect=registered),
        ):
            with self.assertRaises(native.NativeGaudiUnavailable) as caught:
                native.require_ops(native.RUNTIME_INDEXER_OPS, "runtime indexer")
        self.assertIn(missing, str(caught.exception))

    def test_complete_profile_passes(self):
        with (
            patch.object(native, "load", return_value="fake-extension"),
            patch.object(native, "_registered", return_value=True),
        ):
            native.require_ops(native.DECODED_KV_OPS, "decoded KV state")

    def test_unknown_op_fails_closed(self):
        with patch.object(native, "load", return_value="fake-extension"):
            with self.assertRaises(native.NativeGaudiUnavailable):
                native.op("custom_deepseek_v41_not_a_registered_op_gaudi2")


if __name__ == "__main__":
    unittest.main()
