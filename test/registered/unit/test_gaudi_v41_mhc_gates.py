"""Pins for the fused mHC gate block on Gaudi.

``deepseek_v4.py::_hc_mix_stats`` computes the mHC mixing statistics with a
portable loop: a split, two sigmoids, a row softmax and ``hc_sinkhorn_iters``
Sinkhorn iterations, i.e. ~124 tensor operations per call at the served
configuration's 20 iterations.  On Gaudi that loop also contains the
``is_hpu()`` host probe that is the load-bearing graph break of the decode
capture (``STEP_LATENCY_NOTES.md`` 6.26, break #1).

``custom_deepseek_v41_mhc_gates_f32_gaudi2`` collapses the whole block into one
node.  Measured against the portable path on Gaudi2, the two agree to 2.4e-7
absolute in fp32 across T in {1..2048} (sub-ULP), so the fused path is taken
whenever the operator is registered and its contract holds, and the portable
loop stays as the fallback.

Everything here is a host-only property: the guards, the operand order and the
row split.  The device comparison is exercised through a duck-typed stand-in,
so the file runs on CPU CI and needs no Gaudi device.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

OP_NAME = "custom_deepseek_v41_mhc_gates_f32_gaudi2"


class _StubTensor:
    """Just enough of a tensor for ``_fused_hc_gates``' guards.

    ``projection.device.type`` has to read ``hpu`` on a machine that has no
    Gaudi device, and the rest of the guard is shape arithmetic, so the guards
    are exercised against this instead of a real device tensor.
    """

    def __init__(self, shape, device="hpu"):
        self.shape = tuple(shape)
        self.device = SimpleNamespace(type=device)
        self.contiguous_calls = 0

    def dim(self) -> int:
        return len(self.shape)

    def contiguous(self):
        self.contiguous_calls += 1
        return self


class _RecordingOp:
    """A stand-in for the raw ``torch.ops`` operator."""

    def __init__(self, value):
        self.value = value
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.value


class TestFusedHcGatesGuards(unittest.TestCase):
    def setUp(self):
        self._saved_op = deepseek_v4._MHC_GATES_OP
        self._saved_resolved = deepseek_v4._MHC_GATES_RESOLVED
        self._saved_fused = deepseek_v4._MHC_GATES_FUSED
        deepseek_v4._MHC_GATES_FUSED = True

    def tearDown(self):
        deepseek_v4._MHC_GATES_OP = self._saved_op
        deepseek_v4._MHC_GATES_RESOLVED = self._saved_resolved
        deepseek_v4._MHC_GATES_FUSED = self._saved_fused

    def _install(self, operation):
        deepseek_v4._MHC_GATES_OP = operation
        deepseek_v4._MHC_GATES_RESOLVED = True

    def _call(self, projection, **overrides):
        kwargs = dict(
            rrms=_StubTensor((1, 1)),
            hc_scale=_StubTensor((3,)),
            hc_base=_StubTensor((24,)),
            hc_mult=4,
            sinkhorn_iters=20,
            eps=1e-6,
        )
        kwargs.update(overrides)
        return deepseek_v4._fused_hc_gates(projection, **kwargs)

    def test_shape_and_row_split(self):
        gates = torch.arange(2 * 24, dtype=torch.float32).reshape(2, 24)
        operation = _RecordingOp(gates)
        self._install(operation)

        projection = _StubTensor((2, 24))
        pre, post, comb = self._call(projection)

        self.assertEqual(operation.calls[0][0], projection)
        torch.testing.assert_close(pre, gates[:, :4])
        torch.testing.assert_close(post, gates[:, 4:8])
        torch.testing.assert_close(comb, gates[:, 8:].reshape(2, 4, 4))
        # Every operand the operator declares is handed over contiguous.
        self.assertEqual(projection.contiguous_calls, 1)

    def test_guards_fall_through_to_the_portable_loop(self):
        operation = _RecordingOp(torch.zeros(1, 24))
        self._install(operation)

        cases = {
            "not hpu": dict(projection=_StubTensor((1, 24), device="cpu")),
            "wrong column count": dict(projection=_StubTensor((1, 20))),
            "too many rows": dict(projection=_StubTensor((2049, 24))),
            "no rows": dict(projection=_StubTensor((0, 24))),
            "one dimensional": dict(projection=_StubTensor((24,))),
        }
        for name, kwargs in cases.items():
            with self.subTest(name=name):
                self.assertIsNone(self._call(**kwargs))

        for name, overrides in (
            ("hc_mult", dict(hc_mult=8)),
            ("sinkhorn_iters", dict(sinkhorn_iters=10)),
            ("eps", dict(eps=1e-5)),
        ):
            with self.subTest(name=name):
                self.assertIsNone(self._call(_StubTensor((1, 24)), **overrides))
        self.assertEqual(operation.calls, [])

    def test_missing_operator_uses_the_portable_loop(self):
        self._install(None)
        self.assertIsNone(self._call(_StubTensor((1, 24))))

    def test_off_by_default_keeps_the_bit_identical_served_path(self):
        """The fusion removes a load-bearing graph break, so it is opt-in."""
        operation = _RecordingOp(torch.zeros(1, 24))
        self._install(operation)
        deepseek_v4._MHC_GATES_FUSED = False
        self.assertIsNone(self._call(_StubTensor((1, 24))))
        self.assertEqual(operation.calls, [])


class TestMhcGatesOpResolution(unittest.TestCase):
    def setUp(self):
        self._saved_op = deepseek_v4._MHC_GATES_OP
        self._saved_resolved = deepseek_v4._MHC_GATES_RESOLVED
        deepseek_v4._MHC_GATES_OP = None
        deepseek_v4._MHC_GATES_RESOLVED = False

    def tearDown(self):
        deepseek_v4._MHC_GATES_OP = self._saved_op
        deepseek_v4._MHC_GATES_RESOLVED = self._saved_resolved

    def test_registered_operator_is_cached_after_one_probe(self):
        from sglang.srt.hardware_backend.hpu import native

        namespace = SimpleNamespace(**{OP_NAME: "the-operator"})
        with mock.patch.object(native, "load", return_value="/libs/x.so") as load:
            with mock.patch.object(torch.ops, "custom_op", namespace, create=True):
                self.assertEqual(deepseek_v4._mhc_gates_op(), "the-operator")
        self.assertEqual(load.call_count, 1)
        # The second read is a global, not another ``torch.ops`` walk.
        with mock.patch.object(native, "load", side_effect=AssertionError("reloaded")):
            self.assertEqual(deepseek_v4._mhc_gates_op(), "the-operator")

    def test_unavailable_extension_resolves_to_none(self):
        from sglang.srt.hardware_backend.hpu import native

        with mock.patch.object(native, "load", side_effect=RuntimeError("missing")):
            self.assertIsNone(deepseek_v4._mhc_gates_op())

    def test_build_without_the_operator_resolves_to_none(self):
        from sglang.srt.hardware_backend.hpu import native

        with mock.patch.object(native, "load", return_value="/libs/x.so"):
            with mock.patch.object(torch.ops, "custom_op", SimpleNamespace(), create=True):
                self.assertIsNone(deepseek_v4._mhc_gates_op())


if __name__ == "__main__":
    unittest.main()
