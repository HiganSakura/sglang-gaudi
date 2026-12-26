"""Regression pins for per-layer decode graph-break removals.

The decode step capture traces the whole 40-layer loop as one program
(``dsv4/capture.py``), but ``torch._dynamo.utils.counters`` reports one
``graph_break`` per host construct left inside the loop body, and each break is
re-entered once (or twice) per decoder layer at run time.  Measured on
``gaudi-host`` (``~/E79``): ~900 compiled-region entries per step, ~32 per
layer, against 34 distinct break sites.  ``TRACE_RISK_SWEEP.md`` ranks the sites;
the ones below are the per-layer host reads this change set removes or pins out
of the served eager path.

Everything here is a host-only property, so it runs on CPU CI and needs no
Gaudi device.  The two files that own the removed sites are ``hpu/lazy.py``
(``flush_lazy_graph`` is the loop tail, ``models/deepseek_v4.py:4618``) and
``hpu/native.py`` (the per-argument view/storage probe that must stay gated to
the lazy frontend).
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.hpu import lazy, native
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class _CountingIsHpu:
    """Stand-in for ``is_hpu`` that records how many times it is probed."""

    def __init__(self, answer: bool = True):
        self.answer = answer
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        return self.answer


class TestLazyModeResolvedOnce(unittest.TestCase):
    """``lazy_mode_enabled`` must not re-probe the host per layer.

    ``flush_lazy_graph`` calls it once per decoder layer inside the traced loop,
    so an unresolved body (``is_hpu`` inlined past Dynamo's ``lru_cache``, plus
    the ``os.environ`` read) is a graph break per layer.  The value is a process
    invariant, so resolving it on the first call and reading the cached bool
    afterwards is equivalent.
    """

    def setUp(self):
        self._saved = lazy._LAZY_MODE
        lazy._LAZY_MODE = None

    def tearDown(self):
        lazy._LAZY_MODE = self._saved

    def test_device_probe_runs_once_for_many_calls(self):
        probe = _CountingIsHpu(True)
        with (
            mock.patch.object(lazy, "is_hpu", probe),
            mock.patch.dict(os.environ, {lazy._LAZY_MODE_ENV: "1"}),
        ):
            for _ in range(64):
                self.assertTrue(lazy.lazy_mode_enabled())
        self.assertEqual(probe.calls, 1)

    def test_environ_probe_runs_once(self):
        """A change to the env after the first call cannot re-enter the trace."""
        with (
            mock.patch.object(lazy, "is_hpu", lambda: True),
            mock.patch.dict(os.environ, {lazy._LAZY_MODE_ENV: "1"}),
        ):
            self.assertTrue(lazy.lazy_mode_enabled())
            os.environ[lazy._LAZY_MODE_ENV] = "0"
            self.assertTrue(lazy.lazy_mode_enabled())

    def test_resolved_answer_is_a_plain_global_read(self):
        """After resolution the body returns the global, not a fresh probe."""
        with mock.patch.dict(os.environ, {lazy._LAZY_MODE_ENV: "0"}):
            with mock.patch.object(lazy, "is_hpu", lambda: True):
                self.assertFalse(lazy.lazy_mode_enabled())
            # If the cached value were re-probed, this stub would answer True.
            probe = _CountingIsHpu(True)
            with mock.patch.object(lazy, "is_hpu", probe):
                self.assertFalse(lazy.lazy_mode_enabled())
            self.assertEqual(probe.calls, 0)

    def test_served_eager_default_is_false(self):
        with (
            mock.patch.object(lazy, "is_hpu", lambda: True),
            mock.patch.dict(os.environ, {lazy._LAZY_MODE_ENV: "0"}),
        ):
            self.assertFalse(lazy.lazy_mode_enabled())

    def test_non_hpu_is_false(self):
        probe = _CountingIsHpu(False)
        with mock.patch.object(lazy, "is_hpu", probe):
            self.assertFalse(lazy.lazy_mode_enabled())
        self.assertEqual(probe.calls, 1)

    def test_flush_is_a_noop_when_not_lazy(self):
        """The eager contract's loop tail must not touch the Habana bridge."""
        with mock.patch.object(lazy, "lazy_mode_enabled", lambda: False):
            with mock.patch.dict("sys.modules", {"habana_frameworks": None}):
                self.assertIsNone(lazy.flush_lazy_graph("test"))


class TestNativeWrapperStaysGatedToLazy(unittest.TestCase):
    """The per-argument view/storage probe must not run on the eager path.

    ``native._materialized`` builds a closure that calls ``Tensor._is_view`` and
    ``untyped_storage().nbytes()`` per argument - exactly the calls Dynamo
    cannot trace.  On the served eager contract ``op()`` hands Dynamo the raw
    operator instead (TRACE_RISK_SWEEP R9/R10), and that gate is what makes the
    decode capture compile at all (``dsv4/capture.py`` module docstring).
    """

    def test_eager_returns_the_raw_operator(self):
        operation = mock.Mock()
        with mock.patch.object(native, "_lazy_frontend_enabled", lambda: False):
            self.assertIs(native._materialized(operation), operation)

    def test_eager_never_calls_the_storage_probe(self):
        operation = mock.Mock(return_value="out")
        tensor = torch.zeros(1)
        with mock.patch.object(native, "_lazy_frontend_enabled", lambda: False):
            wrapped = native._materialized(operation)
        with mock.patch.object(
            native, "own_storage", side_effect=AssertionError("eager must not probe")
        ):
            self.assertEqual(wrapped(tensor), "out")

    def test_lazy_still_wraps(self):
        operation = mock.Mock(return_value="out")
        with mock.patch.object(native, "_lazy_frontend_enabled", lambda: True):
            with mock.patch.object(
                native, "_writable_arguments", lambda op: (frozenset(), frozenset())
            ):
                wrapped = native._materialized(operation)
        self.assertIsNot(wrapped, operation)
        self.assertEqual(wrapped(torch.zeros(1)), "out")

    def test_writable_schema_arguments_are_reported(self):
        """In-place targets are reported so lazy mode keeps the caller's tensor."""
        schema_argument = SimpleNamespace(
            name="out", alias_info=SimpleNamespace(is_write=True)
        )
        overload = SimpleNamespace(_schema=SimpleNamespace(arguments=[schema_argument]))
        operation = SimpleNamespace(default=overload)
        positions, names = native._writable_arguments(operation)
        self.assertEqual(positions, frozenset({0}))
        self.assertEqual(names, frozenset({"out"}))


if __name__ == "__main__":
    unittest.main()
