"""Unit coverage for the optional Gaudi V4.1 integration seams."""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.hpu.config import (
    GAUDI_V41_CONTRACT,
    build_capability_report,
    runtime_environment_defaults,
    runtime_environment_required,
)
from sglang.srt.hardware_backend.hpu.flashinfer_gaudi import (
    FlashInferGaudiCapabilities,
    FlashInferGaudiUnavailable,
    backend_report,
    capabilities,
    require_package,
    require_v41_mla,
)
from sglang.srt.platforms.hpu import HPUSRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

_ADAPTER = "sglang.srt.hardware_backend.hpu.flashinfer_gaudi.is_available"
_BACKEND_REQUIRE = "sglang.srt.hardware_backend.hpu.attention.dsv4_backend.native.load"


class TestGaudiV41Adapter(unittest.TestCase):
    def test_missing_flashinfer_reports_unavailable_capabilities(self):
        with patch(_ADAPTER, return_value=False):
            self.assertEqual(
                capabilities(), FlashInferGaudiCapabilities(False, False, False, False)
            )

    def test_mla_prefill_probed_from_submodule_when_key_absent(self):
        import sglang.srt.hardware_backend.hpu.flashinfer_gaudi as adapter

        fake = types.ModuleType("flashinfer_gaudi")
        fake.get_capabilities = lambda: {"native": {}}
        with patch.dict(sys.modules, {"flashinfer_gaudi": fake}), patch.object(
            adapter, "is_available", return_value=True
        ), patch.object(adapter, "_has_callable", return_value=True):
            caps = adapter.capabilities()
        self.assertTrue(caps.mla_prefill)

    def test_missing_flashinfer_fails_v41_mla_explicitly(self):
        with patch(_ADAPTER, return_value=False):
            with self.assertRaises(FlashInferGaudiUnavailable):
                require_v41_mla()

    def test_missing_flashinfer_fails_package_explicitly(self):
        with patch(_ADAPTER, return_value=False):
            with self.assertRaises(FlashInferGaudiUnavailable):
                require_package()

    def test_backend_report_marks_package_unavailable(self):
        with patch(_ADAPTER, return_value=False):
            report = backend_report()
        self.assertEqual(report["package"], "flashinfer_gaudi")
        self.assertFalse(report["available"])
        self.assertNotIn("capabilities", report)

    def test_hpu_platform_identity(self):
        platform = HPUSRTPlatform()
        self.assertEqual(platform.device_name, "hpu")
        self.assertEqual(platform.device_type, "hpu")
        self.assertTrue(platform.is_hpu())
        self.assertEqual(platform.get_torch_distributed_backend_str(), "hccl")


class TestGaudiV41Contract(unittest.TestCase):
    def test_contract_is_tp8_only(self):
        # Plain TP8 and nothing else. There is no PP/DP/CP field to assert a
        # constant on: the hook refuses every one of them unless it is 1, and the
        # report lists them under exclusions.
        self.assertEqual(GAUDI_V41_CONTRACT.tp_size, 8)
        exclusions = build_capability_report().exclusions
        self.assertIn("pipeline parallelism (PP>1)", exclusions)
        self.assertIn("speculative decoding (DSpark/DFlash)", exclusions)

    def test_runtime_defaults_are_copies(self):
        first = runtime_environment_defaults()
        first["PT_HPU_POOL_MEM_ACQUIRE_PERC"] = "1"
        self.assertEqual(
            runtime_environment_defaults()["PT_HPU_POOL_MEM_ACQUIRE_PERC"], "95"
        )
        required = runtime_environment_required()
        required["PT_HPU_LAZY_MODE"] = "0"
        self.assertEqual(runtime_environment_required()["PT_HPU_LAZY_MODE"], "1")

    def test_the_two_tables_do_not_overlap(self):
        """A value is either a measured constant or a default, never both.

        Overlap would mean two places to change and one of them silently losing:
        the launcher overrides the required table and ``setdefault``s the other,
        so a key in both would have the override win and the default never apply.
        """
        self.assertFalse(
            set(runtime_environment_defaults()) & set(runtime_environment_required())
        )

    def test_the_measured_constants_are_pinned(self):
        """Both were established by measurement, not preference.

        ``PT_HPU_LAZY_MODE`` is the only frontend - ``HPUGraph`` raises outside
        it and the eager Dynamo backend cannot run inside it.  ``LAZY_COLLECTIVES``
        at 0 died in an attention all-reduce on every lazy boot; at 1 the
        collective completes (``dsv4/STEP_LATENCY_NOTES.md`` 6.42).
        """
        required = runtime_environment_required()
        self.assertEqual(required["PT_HPU_LAZY_MODE"], "1")
        self.assertEqual(required["PT_HPU_ENABLE_LAZY_COLLECTIVES"], "1")

    def test_the_eager_only_knobs_are_gone(self):
        """They configured a frontend that is no longer reachable (6.39, 6.44)."""
        both = set(runtime_environment_defaults()) | set(runtime_environment_required())
        for gone in (
            "PT_HPU_EAGER_PIPELINE_ENABLE",
            "PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE",
            "PT_HPU_ENABLE_EAGER_CACHE",
        ):
            self.assertNotIn(gone, both)

    def test_capability_report_shape(self):
        with patch(_ADAPTER, return_value=False):
            report = build_capability_report()
        as_dict = report.as_dict()
        self.assertIn("hpu_available", as_dict)
        self.assertIn("flashinfer_gaudi", as_dict)
        self.assertEqual(as_dict["contract"]["tp_size"], 8)
        self.assertFalse(as_dict["flashinfer_gaudi_available"])
        self.assertEqual(as_dict["flashinfer_gaudi"]["mla_prefill"], False)


class TestGaudiV41AttentionBackend(unittest.TestCase):
    def _runner(self):
        return SimpleNamespace(
            device="hpu",
            page_size=128,
            model_config=SimpleNamespace(
                head_dim=512,
                context_len=8192,
            ),
        )

    def test_backend_fails_closed_without_native_extension(self):
        from sglang.srt.hardware_backend.hpu.native import NativeGaudiUnavailable

        with patch(_BACKEND_REQUIRE, side_effect=NativeGaudiUnavailable("missing")):
            from sglang.srt.hardware_backend.hpu.attention.dsv4_backend import (
                DeepseekV4HpuAttnBackend,
            )

            with self.assertRaises(NativeGaudiUnavailable):
                DeepseekV4HpuAttnBackend(self._runner())

    def test_registry_routes_dsv4_to_hpu_backend(self):
        import sglang.srt.layers.attention.attention_registry as registry
        from sglang.srt.hardware_backend.hpu.native import NativeGaudiUnavailable

        with patch.object(registry, "_is_hpu", True), patch(
            _BACKEND_REQUIRE, side_effect=NativeGaudiUnavailable("missing")
        ):
            with self.assertRaises(NativeGaudiUnavailable):
                registry.create_dsv4_backend(self._runner())


if __name__ == "__main__":
    unittest.main()
