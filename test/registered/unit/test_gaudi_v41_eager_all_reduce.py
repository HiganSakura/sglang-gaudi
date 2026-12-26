"""Pins for the opaque eager-collective all-reduce.

``GroupCoordinator.all_reduce`` is not one function.  Under
``torch.compiler.is_compiling()`` it deliberately hands off to the
``inplace_all_reduce`` / ``outplace_all_reduce`` custom ops (or, with no
accelerated communicator at all, to ``inplace_all_reduce``); compiled and
uncompiled are not bit-identical.  That is why the DeepSeek-V4.1 Gaudi attention
output reduce went through the deprecated
``tensor_model_parallel_all_reduce`` getter: the getter's ``sys._getframe`` walk
is a graph break, and the break is what kept the reduce out of the step capture
(``~/E98`` vs ``~/E99``: 2 of 24 coherence prompts moved).

``parallel_state.eager_all_reduce`` keeps the arithmetic and drops the break.  It
is a registered custom op, so Dynamo sees one opaque node; its body runs eagerly
when the graph replays, where ``is_compiling()`` is false, and therefore makes
exactly the selection an uncompiled step makes.  The in-place schema is what the
call site needs, so a group whose eager path returns a fresh tensor has it copied
back - a copy is exact.

Everything here is host-only: a stand-in group is registered under a test name,
so no distributed state and no device is needed.
"""

from __future__ import annotations

import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed import parallel_state
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")

GROUP_NAME = "test-eager-all-reduce:0"


class _StandInGroup:
    """Mimics the two shapes a group's eager ``all_reduce`` can take."""

    def __init__(self, *, outplace: bool = False):
        self.outplace = outplace
        self.calls: list = []

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        self.calls.append(tensor)
        if self.outplace:
            return tensor + 1.0
        tensor.add_(1.0)
        return tensor


class TestEagerAllReduce(unittest.TestCase):
    def setUp(self):
        parallel_state._groups.pop(GROUP_NAME, None)

    def tearDown(self):
        parallel_state._groups.pop(GROUP_NAME, None)

    def _install(self, group: _StandInGroup) -> _StandInGroup:
        parallel_state._groups[GROUP_NAME] = weakref.ref(group)
        return group

    def test_in_place_group_needs_no_copy(self):
        group = self._install(_StandInGroup())
        value = torch.zeros(4)
        result = parallel_state._eager_all_reduce_body(value, GROUP_NAME)
        self.assertIsNone(result)
        self.assertEqual(len(group.calls), 1)
        self.assertIs(group.calls[0], value)
        torch.testing.assert_close(value, torch.ones(4))

    def test_out_place_group_is_copied_back_exactly(self):
        group = self._install(_StandInGroup(outplace=True))
        value = torch.zeros(4)
        parallel_state._eager_all_reduce_body(value, GROUP_NAME)
        self.assertEqual(len(group.calls), 1)
        torch.testing.assert_close(value, torch.ones(4))

    def test_the_callable_is_the_registered_opaque_operator(self):
        """Opacity is the point: a ``custom_op``, not a traceable body.

        It also has to be that namespace specifically - the in-repo
        ``register_custom_op`` helper registers a CUDA-only kernel, which an HPU
        tensor reaches through the bridge's CPU fallback and fails on.
        """
        self.assertTrue(hasattr(torch.ops.custom_op, "eager_all_reduce"))
        self.assertIsNot(
            parallel_state.eager_all_reduce, parallel_state._eager_all_reduce_body
        )
        self.assertFalse(hasattr(torch.ops.sglang, "eager_all_reduce"))

    def test_unknown_group_fails_closed(self):
        with self.assertRaises(AssertionError):
            parallel_state._eager_all_reduce_body(torch.zeros(2), "not-a-group:0")


class TestDsv41ReduceBinding(unittest.TestCase):
    """The call site resolves the group name outside the capture."""

    def setUp(self):
        from sglang.srt.hardware_backend.hpu.attention import dsv4_backend

        self.backend = dsv4_backend
        self._saved = dsv4_backend._TP_GROUP_NAME
        dsv4_backend._TP_GROUP_NAME = None

    def tearDown(self):
        self.backend._TP_GROUP_NAME = self._saved

    def test_group_name_is_read_once(self):
        seen: list = []

        def fake_get_tp_group():
            seen.append(1)
            return SimpleNamespace(unique_name="tp:7")

        with mock.patch.object(self.backend, "get_tp_group", fake_get_tp_group):
            self.assertEqual(self.backend._tp_group_name(), "tp:7")
            self.assertEqual(self.backend._tp_group_name(), "tp:7")
        self.assertEqual(len(seen), 1)

    def test_warm_is_best_effort_without_a_parallel_context(self):
        """The load-time warm runs in the CPU tests too, with no TP group.

        ``preload_dsv41_attention`` is exercised by
        ``test_gaudi_v41_backend.py`` against a fake runner, and there
        ``get_tp_group()`` raises ("parallel name 'tp_group' has not been
        written in this process").  The warm is an optimisation, so absence is
        tolerated rather than turned into a load-time failure.
        """
        with mock.patch.object(
            self.backend, "get_tp_group", side_effect=RuntimeError("no group")
        ):
            self.backend.warm_tp_group_name()
        self.assertIsNone(self.backend._TP_GROUP_NAME)

    def test_warm_resolves_the_name_when_a_context_exists(self):
        seen: list = []

        def fake_get_tp_group():
            seen.append(1)
            return SimpleNamespace(unique_name="tp:9")

        with mock.patch.object(self.backend, "get_tp_group", fake_get_tp_group):
            self.backend.warm_tp_group_name()
            self.backend.warm_tp_group_name()
        self.assertEqual(self.backend._TP_GROUP_NAME, "tp:9")
        self.assertEqual(len(seen), 1)

    def test_the_lazy_read_still_fails_closed(self):
        """Tolerating absence in the warm must not make the read forgiving.

        ``_eager_tp_all_reduce`` passes the name to a custom op; a process that
        resolves it without a group has to raise, not reduce over a guess.
        """
        with mock.patch.object(
            self.backend, "get_tp_group", side_effect=RuntimeError("no group")
        ):
            with self.assertRaises(RuntimeError):
                self.backend._tp_group_name()

    def test_reduce_returns_its_input_and_passes_the_name(self):
        """``_eager_tp_all_reduce`` calls the body directly, not the custom op.

        It used to dispatch through ``custom_op::eager_all_reduce``, whose
        ``mutates_args=("tensor",)`` schema exists to keep a Dynamo-*traced*
        region from breaking on the collective.  Under the lazy frontend - the
        only frontend this tree runs - there is no traced region and the
        indirection bought nothing, so the body is called directly
        (``dsv4/STEP_LATENCY_NOTES.md`` 6.41, and the branch deletion in
        ``dsv4_backend.py``).  Pinned here so the op is not reintroduced as a
        "simplification": its schema is the thing being avoided.
        """
        seen: list = []

        def fake_body(value, group_name):
            seen.append((value, group_name))

        self.backend._TP_GROUP_NAME = "tp:3"
        value = torch.zeros(2, 3)
        with mock.patch(
            "sglang.srt.distributed.parallel_state._eager_all_reduce_body", fake_body
        ):
            self.assertIs(self.backend._eager_tp_all_reduce(value), value)
        self.assertEqual(seen, [(value, "tp:3")])


if __name__ == "__main__":
    unittest.main()
