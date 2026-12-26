"""CPU tests for the Gaudi Triton (TPC) kernel path.

These run without Gaudi hardware and without a Gaudi-enabled Triton build.  The
``@triton.jit`` kernels cannot be compiled here, so what is covered is:

* the device and capability vocabulary the dispatch needs (``DeviceType.HPU``,
  ``CapabilityRequirement.HPU``, ``PlatformInfo.detect``);
* registration of the ``hpu.*`` ops with the Triton backend gated to HPU;
* the pure-``torch`` references, which are the definition of what the TPC
  kernels must compute and which run on any platform;
* the promise that importing ``sglang.kernels`` still does not require Triton.

The kernel launch path itself is exercised on a Gaudi host by
``3rdparty/triton-gaudi/third_party/gaudi/python/test/test_gaudi_backend.py``.
"""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops import hpu
from sglang.kernels.ops.hpu import blocks
from sglang.kernels.registry import registry
from sglang.kernels.spec import (
    CapabilityRequirement,
    DeviceType,
    KernelBackend,
    PlatformInfo,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

HPU_OPS = (
    "hpu.add",
    "hpu.dynamic_quant_fp8",
    "hpu.fused_add_rms_norm",
    "hpu.quant_roundtrip",
    "hpu.rms_norm",
    "hpu.silu_and_mul",
    "hpu.silu_and_mul_dynamic_quant_fp8",
)


class TestPlatformVocabulary(unittest.TestCase):
    def test_hpu_is_a_device_and_a_capability(self):
        self.assertEqual(DeviceType.HPU.value, "hpu")
        self.assertEqual(CapabilityRequirement.HPU.device, DeviceType.HPU)

    def test_platform_info_recognises_hpu(self):
        info = PlatformInfo(device_type="hpu")
        self.assertEqual(info.device, DeviceType.HPU)
        self.assertTrue(info.is_hpu)

    def test_detect_reports_hpu_when_torch_hpu_is_available(self):
        # A Gaudi host has no CUDA device; without the HPU branch ``detect()``
        # would fall through to the CPU default and CPU-gated kernels would
        # look eligible.
        fake_hpu = SimpleNamespace(is_available=lambda: True)
        with (
            patch.object(torch, "hpu", fake_hpu, create=True),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            info = PlatformInfo.detect()
        self.assertEqual(info.device, DeviceType.HPU)

    def test_detect_stays_cpu_without_accelerators(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch, "npu", None, create=True),
        ):
            self.assertEqual(PlatformInfo.detect().device, DeviceType.CPU)


class TestRegistryWiring(unittest.TestCase):
    def test_every_hpu_op_is_registered(self):
        for op in HPU_OPS:
            self.assertIn(op, registry.ops(), f"{op} is not registered")

    def test_triton_backend_is_gated_to_hpu(self):
        for op in HPU_OPS:
            spec = registry.get_backend(op, KernelBackend.TRITON)
            self.assertEqual(
                {cap.device for cap in spec.capabilities},
                {DeviceType.HPU},
                f"{op} triton backend is not HPU-gated",
            )

    def test_torch_reference_is_unrestricted(self):
        spec = registry.get_backend("hpu.add", KernelBackend.TORCH)
        self.assertEqual(spec.capabilities, frozenset())

    def test_triton_backend_does_not_run_on_cpu(self):
        # The eligibility gate, not the launch, is what keeps the HPU kernel
        # off other platforms.
        spec = registry.get_backend("hpu.add", KernelBackend.TRITON)
        self.assertFalse(spec.is_available(PlatformInfo.detect()))
        self.assertTrue(spec.is_available(PlatformInfo(device_type="hpu")))

    def test_importing_the_group_does_not_require_triton(self):
        # ``ops/hpu/__init__.py`` must stay metadata-only; the Triton kernels
        # are imported lazily inside ``forward_triton``.  This is what lets a
        # CPU box import the group and run the torch references.
        self.assertNotIn(
            "sglang.kernels.ops.hpu.triton_kernels",
            sys.modules,
            "importing the group must not import the @triton.jit module",
        )


class TestHpuDispatch(unittest.TestCase):
    def _resolved(self, op):
        op._forward_method = None
        return op._resolve_forward_method()

    def test_hpu_platform_selects_the_triton_backend(self):
        with patch(
            "sglang.kernels.fused_op._platform",
            return_value=PlatformInfo(device_type="hpu"),
        ):
            self.assertIs(hpu._ADD.auto_selected_backend(), KernelBackend.TRITON)
            self.assertEqual(self._resolved(hpu._ADD).__name__, "forward_triton")

    def test_other_platforms_fall_back_to_the_torch_reference(self):
        with patch(
            "sglang.kernels.fused_op._platform",
            return_value=PlatformInfo(device_type="cpu"),
        ):
            self.assertIsNone(hpu._ADD.auto_selected_backend())
            self.assertEqual(self._resolved(hpu._ADD).__name__, "forward_native")


class TestFusedAddRmsNormReference(unittest.TestCase):
    def test_matches_an_independent_derivation(self):
        torch.manual_seed(0)
        hidden = torch.randn(3, 5120, dtype=torch.bfloat16)
        residual = torch.randn(3, 5120, dtype=torch.bfloat16)
        weight = torch.randn(5120, dtype=torch.bfloat16)

        normed, residual_out = hpu.fused_add_rms_norm(hidden, residual, weight, 1e-6)

        summed = (hidden.float() + residual.float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(residual_out, summed))
        summed_f32 = summed.float()
        variance = summed_f32.pow(2).sum(-1, keepdim=True) / 5120
        expected = (summed_f32 * torch.rsqrt(variance + 1e-6) * weight.float()).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(normed, expected))

    def test_the_norm_reads_the_rounded_residual(self):
        # Guards the model semantics the TPC kernel encodes: rounding before
        # the reduction is observable, so an implementation that reduced in
        # FP32 would disagree here.
        torch.manual_seed(1)
        hidden = torch.randn(2, 5120, dtype=torch.bfloat16)
        residual = torch.randn(2, 5120, dtype=torch.bfloat16)
        weight = torch.ones(5120, dtype=torch.bfloat16)
        normed, _ = hpu.fused_add_rms_norm(hidden, residual, weight, 1e-6)
        unrounded = hidden.float() + residual.float()
        variance = unrounded.pow(2).sum(-1, keepdim=True) / 5120
        reference = (unrounded * torch.rsqrt(variance + 1e-6)).to(torch.bfloat16)
        self.assertFalse(torch.equal(normed, reference))


class TestRmsNormReference(unittest.TestCase):
    def test_matches_an_independent_derivation(self):
        torch.manual_seed(0)
        value = torch.randn(3, 5120, dtype=torch.bfloat16)
        weight = torch.randn(5120, dtype=torch.bfloat16)

        actual = hpu.rms_norm(value, weight, 1e-6)

        widened = value.float()
        variance = widened.pow(2).mean(-1, keepdim=True)
        expected = (widened * torch.rsqrt(variance + 1e-6) * weight.float()).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_rejects_a_weight_of_the_wrong_width(self):
        with self.assertRaises(ValueError):
            hpu.rms_norm(
                torch.randn(2, 5120, dtype=torch.bfloat16),
                torch.randn(128, dtype=torch.bfloat16),
                1e-6,
            )


class TestQuantRoundtripReference(unittest.TestCase):
    def test_round_trips_through_e4m3(self):
        torch.manual_seed(0)
        value = torch.randn(4, 5120, dtype=torch.bfloat16)

        actual = hpu.quant_roundtrip(value)

        self.assertEqual(actual.shape, value.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        # The reference must match the kernel's own arithmetic exactly.
        widened = value.float()
        scale = (widened.abs().amax(dim=-1, keepdim=True) + 1.0e-8) / 240.0
        expected = ((widened / scale).to(torch.float8_e4m3fn).float() * scale).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_is_lossy_but_bounded(self):
        # Whatever the round trip does, it must stay within one E4M3 step.
        torch.manual_seed(0)
        value = torch.randn(2, 5120, dtype=torch.bfloat16)
        error = (hpu.quant_roundtrip(value).float() - value.float()).abs()
        # E4M3 keeps three mantissa bits, so an ulp is 1/16 of the magnitude;
        # the per-row scale contributes at most one scale step on top.
        scale = (value.float().abs().amax(dim=-1, keepdim=True) + 1.0e-8) / 240.0
        bound = value.float().abs() * 0.0625 + scale
        self.assertTrue(bool((error <= bound).all()))


class TestSiluAndMulReference(unittest.TestCase):
    def test_matches_silu_times_up(self):
        torch.manual_seed(0)
        value = torch.randn(4, 3584, dtype=torch.bfloat16)
        paired = torch.cat([value, value * 0.5], dim=-1)
        gate, up = value.float(), (value * 0.5).float()
        expected = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
        self.assertTrue(torch.equal(hpu.silu_and_mul(paired), expected))

    def test_rejects_an_odd_width(self):
        with self.assertRaises(ValueError):
            hpu.silu_and_mul(torch.randn(2, 7, dtype=torch.bfloat16))


class TestDynamicQuantReference(unittest.TestCase):
    def test_round_trips_within_the_quantisation_step(self):
        torch.manual_seed(0)
        value = torch.randn(4, 5120, dtype=torch.bfloat16)
        quantized, scale = hpu.dynamic_quant_fp8(value)
        self.assertEqual(quantized.dtype, torch.float8_e4m3fn)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue(bool((scale > 0).all()))

        values = value.float()
        expected_scale = (values.abs().amax(-1, keepdim=True) + 1e-8) / 240.0
        self.assertTrue(torch.allclose(scale, expected_scale.squeeze(-1)))
        # The scale is chosen so the largest magnitude lands just inside range.
        self.assertLessEqual((values / expected_scale).abs().max().item(), 240.0 + 1e-3)

    def test_fused_silu_quant_rounds_through_bfloat16_first(self):
        torch.manual_seed(0)
        value = torch.randn(4, 3584, dtype=torch.bfloat16)
        paired = torch.cat([value, value * 0.5], dim=-1)
        quantized, scale = hpu.silu_and_mul_dynamic_quant_fp8(paired)
        self.assertEqual(quantized.shape, (4, 3584))
        gate, up = value.float(), (value * 0.5).float()
        rounded = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16).float()
        expected_scale = (rounded.abs().amax(-1) + 1e-8) / 240.0
        self.assertTrue(torch.allclose(scale, expected_scale))

    def test_fused_silu_quant_rejects_rows_past_the_vlm_fast_path(self):
        # The bound belongs to the fused TPC kernel, not the operation, so it
        # is enforced on the Triton path -- and before the backend import, so
        # the error is a ValueError even on a box with no Triton build.
        wide = torch.randn(1, 2 * 8192, dtype=torch.bfloat16)
        with self.assertRaises(ValueError) as caught:
            hpu._SILU_AND_MUL_DYNAMIC_QUANT_FP8.forward_triton(wide)
        self.assertIn("VLM", str(caught.exception))

    def test_fused_silu_quant_accepts_wide_rows_on_the_torch_path(self):
        # The reference must not inherit the backend's VLM bound.
        wide = torch.randn(1, 2 * 8192, dtype=torch.bfloat16)
        quantized, scale = hpu.silu_and_mul_dynamic_quant_fp8(wide)
        self.assertEqual(quantized.shape, (1, 8192))
        self.assertEqual(scale.shape, (1,))


class TestAddReference(unittest.TestCase):
    def test_adds_elementwise(self):
        lhs = torch.randn(5, 7, dtype=torch.bfloat16)
        rhs = torch.randn(5, 7, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(hpu.add(lhs, rhs), lhs + rhs))

    def test_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            hpu.add(
                torch.randn(2, 3, dtype=torch.bfloat16),
                torch.randn(3, 2, dtype=torch.bfloat16),
            )


class TestRowBlockSizing(unittest.TestCase):
    def test_block_rounds_up_to_a_vector_multiple(self):
        self.assertEqual(blocks.row_block_size(1), 128)
        self.assertEqual(blocks.row_block_size(128), 128)
        self.assertEqual(blocks.row_block_size(129), 256)
        self.assertEqual(blocks.row_block_size(5120), 8192)

    def test_block_respects_the_backend_limit(self):
        with self.assertRaises(ValueError):
            blocks.row_block_size(5120, limit=4096)

    def test_cdiv(self):
        self.assertEqual(blocks.cdiv(0, 128), 0)
        self.assertEqual(blocks.cdiv(128, 128), 1)
        self.assertEqual(blocks.cdiv(129, 128), 2)


if __name__ == "__main__":
    unittest.main()
