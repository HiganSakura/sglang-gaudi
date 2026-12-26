"""The V4.1 Gaudi captures are per-mode, and the broken pair is refused.

Two findings, both from ``gaudi-host``.

**The captures do not share a trace body.**  ``compiled_step_loop`` and
``compiled_prefill_loop`` used to compile the same bound method
(``model._forward_layers_hc_pre_from_prev``) with different ``dynamic``
settings.  Dynamo keys its frame cache - guards, and through the backend the
``hpu_backend`` recipe - on the code object it traces, so one code object for
two modes is at best ambiguous.  One private module-level body per mode removes
the question, and pinning it here keeps a later "why not just pass the bound
method" from re-introducing it.

**The pair is refused, because together they cost 7x.**  ``~/E75``
(step+layer+prefill), ``~/E76`` and ``~/E77`` (step+prefill) all ran the served
decode on the *eager* layer loop: 1.12 s of dispatch against the step capture's
0.25 s (``~/E72``), while the client path stayed coherent (``~/E75`` is 21/24
on the sweep, the same as the ``~/E68`` reference).  The order is the point -
``~/E76``/``~/E77``: prefill bound 00:53:08, failed 00:53:24; step bound
00:53:27, failed 00:53:30 - the prefill program fails first, on the boot's
first extend, and the step program bound afterwards in the same process fails
on its own first run (``RuntimeError: KV norm/RoPE requires BF16 weight
[512]``; the prefill one dies at ``Reshape doesnt support change in number of
elements: [193, 1, 1, 4096]``).  Both captures fail *safe*, so a flag
combination silently degraded the deployment.  ``_require_isolated_captures``
turns that into a refused boot; the prefill flag is still allowed alone, which
is how the trace is being fixed.
"""

from __future__ import annotations

import dataclasses
import inspect
import unittest
from pathlib import Path
from unittest import mock

import torch

from sglang.srt.hardware_backend.hpu import lazy as capture_lazy
from sglang.srt.hardware_backend.hpu.dsv4 import capture
from sglang.srt.hardware_backend.hpu.dsv4.geometry import NATIVE_WORK_TOKENS
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class _Recorder:
    """Stands in for the model: records what the trace body was handed."""

    def __init__(self):
        self.calls = []

    def _forward_layers_hc_pre_from_prev(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return ("out", args, kwargs)


class TestTraceBodiesArePrivate(unittest.TestCase):
    def test_each_capture_has_its_own_code_object(self):
        self.assertIsNot(
            capture._step_loop_body.__code__,
            capture._prefill_loop_body.__code__,
        )

    def test_the_bodies_are_not_the_bound_method(self):
        """A bound method would put both modes back on one code object."""
        for body in (capture._step_loop_body, capture._prefill_loop_body):
            parameters = list(inspect.signature(body).parameters)
            self.assertEqual(parameters[0], "model")
            self.assertNotIn("self", parameters)

    def test_the_step_body_delegates_to_the_eager_loop(self):
        model = _Recorder()
        result = capture._step_loop_body(model, 1, 2, flag=True)
        self.assertEqual(result, ("out", (1, 2), {"flag": True}))
        self.assertEqual(model.calls, [((1, 2), {"flag": True})])

    def test_the_prefill_body_delegates_to_the_eager_loop(self):
        model = _Recorder()
        result = capture._prefill_loop_body(model, "x")
        self.assertEqual(result, ("out", ("x",), {}))
        self.assertEqual(model.calls, [(("x",), {})])


class TestStepGraphDynamo(unittest.TestCase):
    def test_the_stock_limit_is_raised_to_the_capture_budget(self):
        cache, accumulated = capture.step_dynamo_cache_limits(8, 256)
        self.assertEqual(cache, capture._STEP_DYNAMO_CACHE_LIMIT)
        self.assertEqual(accumulated, capture._STEP_DYNAMO_ACCUMULATED_LIMIT)

    def test_a_larger_existing_limit_is_kept(self):
        """A floor, not a ceiling: clamping is what caused the recompile loop."""
        cache, accumulated = capture.step_dynamo_cache_limits(4096, 32768)
        self.assertEqual(cache, 4096)
        self.assertEqual(accumulated, 32768)

    def test_the_budget_covers_one_entry_per_layer_and_site(self):
        """40 layers x several resume sites has to fit, or the limit evicts."""
        self.assertGreater(capture._STEP_DYNAMO_CACHE_LIMIT, 40 * 4)

    def test_step_capture_applies_the_dynamo_configuration(self):
        source = inspect.getsource(capture.compiled_step_loop)
        self.assertIn("_configure_step_dynamo()", source)

    def test_the_layer_id_guard_is_unspecialised(self):
        """``layer_id`` is the guard torch names as the recompile cause."""
        source = inspect.getsource(capture._configure_step_dynamo)
        self.assertIn("allow_unspec_int_on_nn_module = True", source)


class TestCaptureWiring(unittest.TestCase):
    def test_each_capture_compiles_its_own_body(self):
        for name, body in (
            ("compiled_step_loop", "_step_loop_body"),
            ("compiled_prefill_loop", "_prefill_loop_body"),
        ):
            source = inspect.getsource(getattr(capture, name))
            self.assertIn(f"torch.compile(\n                {body},", source)

    def test_each_program_passes_the_model_explicitly(self):
        """The body takes ``model`` first, so the call has to supply it."""
        for name in ("compiled_step_loop", "compiled_prefill_loop"):
            source = inspect.getsource(getattr(capture, name))
            self.assertIn("return inner(model, *args, **kwargs)", source)

    def test_no_capture_compiles_the_bound_method_directly(self):
        """The bug was ``torch.compile(eager, ...)``; keep it out of the file."""
        self.assertNotIn(
            "torch.compile(\n                eager,", inspect.getsource(capture)
        )


class TestStepCaptureOwnsTheLoop(unittest.TestCase):
    def test_the_per_layer_capture_stands_down_inside_the_step_capture(self):
        """Nesting 40 opaque per-layer programs back into the loop capture.

        ``capture_this_layer`` documents this rule; pin it, because the
        tempting "why not both" change re-creates the very regions the step
        capture exists to collapse.
        """
        with mock.patch.object(capture, "_STEP_ENABLED", True):
            with mock.patch.object(capture, "_ENABLED", True):
                self.assertFalse(capture.capture_this_layer(0))
                self.assertFalse(capture.capture_this_layer(1))


class TestTheBrokenPairIsRefused(unittest.TestCase):
    """``_require_isolated_captures`` is the guard; pin what it refuses."""

    def _call(self, prefill, step, layer):
        with mock.patch.object(capture, "_PREFILL_ENABLED", prefill):
            with mock.patch.object(capture, "_STEP_ENABLED", step):
                with mock.patch.object(capture, "_ENABLED", layer):
                    capture._require_isolated_captures()

    def test_prefill_with_the_step_capture_is_refused(self):
        with self.assertRaises(ValueError) as raised:
            self._call(prefill=True, step=True, layer=False)
        message = str(raised.exception)
        self.assertIn("SGLANG_HPU_DSV4_PREFILL_GRAPH", message)
        self.assertIn("SGLANG_HPU_DSV4_STEP_GRAPH", message)

    def test_prefill_with_the_layer_capture_is_refused(self):
        with self.assertRaises(ValueError):
            self._call(prefill=True, step=False, layer=True)

    def test_prefill_alone_is_allowed(self):
        """The flag is under development, so it has to stay runnable alone."""
        self.assertIsNone(self._call(prefill=True, step=False, layer=False))

    def test_the_decode_captures_are_allowed(self):
        self.assertIsNone(self._call(prefill=False, step=True, layer=False))
        self.assertIsNone(self._call(prefill=False, step=False, layer=True))
        self.assertIsNone(self._call(prefill=False, step=False, layer=False))

    def test_the_guard_runs_at_import(self):
        """A refused boot, not a slow one: it has to run on module import."""
        source = inspect.getsource(capture)
        self.assertIn("\n_require_isolated_captures()\n", source)


class TestPrefillEligibility(unittest.TestCase):
    """A short extend must not enter the prefill capture.

    The capture is routed on the forward *mode* but the attention body inside
    it splits on the *row count* (``attention.py``: ``prefill_step =
    value.shape[0] > NATIVE_WORK_TOKENS``).  Where the two disagree - an extend
    of ``NATIVE_WORK_TOKENS`` rows or fewer - the program traces the decode
    body, and because it is ``dynamic=True`` it then keeps that graph for a
    longer extend: ``~/E84`` failed on the native sparse-attention node with
    ``synStatus 26`` and dropped the whole loop back to eager.
    """

    def test_only_extends_over_the_native_row_threshold_qualify(self):
        with mock.patch.object(capture, "_PREFILL_ENABLED", True):
            for rows in range(NATIVE_WORK_TOKENS + 1):
                self.assertFalse(capture.prefill_graph_eligible(rows), rows)
            self.assertTrue(capture.prefill_graph_eligible(NATIVE_WORK_TOKENS + 1))
            self.assertTrue(capture.prefill_graph_eligible(4096))

    def test_the_flag_still_gates_it(self):
        with mock.patch.object(capture, "_PREFILL_ENABLED", False):
            self.assertFalse(capture.prefill_graph_eligible(4096))

    def test_the_model_routes_through_the_guard(self):
        """The guard only helps if the loop consults it; a mode-only test does not."""
        model = Path(capture.__file__).parents[3] / "models" / "deepseek_v4.py"
        self.assertIn(
            "hpu_dsv4_capture.prefill_graph_eligible(hidden_states.shape[0])",
            model.read_text(),
        )


class TestMoeCaptureBoundary(unittest.TestCase):
    def test_routed_experts_go_through_the_opaque_shim_unconditionally(self):
        """One call site, no mode gate: the shim is a pass-through in eager."""
        model = Path(capture.__file__).parents[3] / "models" / "deepseek_v4.py"
        source = model.read_text()
        self.assertIn("hpu_dsv4_capture.moe_forward(", source)
        # The gated form let the eager path call self.mlp directly, i.e. a
        # second call site that had to agree with this one.
        self.assertNotIn("and hpu_dsv4_capture.layer_graph_enabled()", source)


class _Event:
    """One profiler event, reduced to the fields the census reads."""

    def __init__(self, name: str, self_us: float, stack: list[str]) -> None:
        self.name = name
        self.self_cpu_time_total = self_us
        self.stack = stack


class _Profiler:
    def __init__(self, events: list[_Event]) -> None:
        self._events = events

    def events(self) -> list[_Event]:
        return self._events


class TestCensusRegionAttribution(unittest.TestCase):
    """The census has to name the call site, not just the region id.

    Region ids are Dynamo's ``frame_id/compile_id`` counter, so a row like
    ``Torch-Compiled Region: 35/0`` cannot be acted on until the frame that
    enters it is known.  ``with_stack`` alone leaves ``event.stack`` empty on
    this build; the profiler's ``verbose`` flag is what records the frames.
    """

    def test_regions_are_grouped_by_call_site_and_ranked_by_self_time(self):
        prof = _Profiler(
            [
                _Event("Torch-Compiled Region: 35/0", 3000.0, ["a.py(1): f"]),
                _Event("Torch-Compiled Region: 35/0", 1000.0, ["b.py(2): g"]),
                _Event("aten::mm", 9000.0, ["c.py(3): h"]),
                _Event("Torch-Compiled Region: 2/0", 500.0, ["a.py(1): f"]),
            ]
        )
        lines = capture.region_call_sites(prof).splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("35/0 3.00ms self  a.py(1): f", lines[0])
        self.assertIn("35/0 1.00ms self  b.py(2): g", lines[1])
        self.assertIn("2/0 0.50ms self  a.py(1): f", lines[2])

    def test_non_region_events_are_ignored(self):
        prof = _Profiler([_Event("aten::mm", 9000.0, ["c.py(3): h"])])
        self.assertEqual(capture.region_call_sites(prof), "  (no compiled regions)")

    def test_the_census_enables_the_python_stack(self):
        source = inspect.getsource(capture.op_census)
        self.assertIn("_ExperimentalConfig(verbose=True)", source)


class TestDecodeIsCompileOnly(unittest.TestCase):
    """No decode path quietly stands in for the one being measured.

    The eager compiled loop was measured at 0.49 s/token against the plain
    loop's 2.42 s, so a change that reintroduced a gate -- or an ``except``
    that quietly served the plain loop -- would be a silent multiple-x
    regression of exactly the kind that hid the ``GC_KERNEL_PATH`` bug for
    several rounds.  The selection now has more than one *mode* (eager compiled,
    lazy HPU graph, AOT recipes), which is not the same thing: each mode has
    exactly one path, and the lazy one refuses rather than falling back.
    Pinned here so it has to be argued for rather than merged by accident.
    """

    def test_the_step_capture_is_not_behind_a_switch(self):
        self.assertIs(capture._STEP_ENABLED, True)
        # Naming the old switch in a comment is fine; reading it is not.
        self.assertNotIn(
            'os.environ.get("SGLANG_HPU_DSV4_STEP_GRAPH"', inspect.getsource(capture)
        )

    def test_decode_calls_the_compiled_loop_without_a_condition(self):
        """The compiled loop is still unconditional *in eager mode*.

        The selection grew a mode test and a replay branch, so this can no
        longer assert that the call site has no condition at all - but the
        property the old form protected is asserted here directly: the compiled
        loop is reached by default under the eager frontend and never under the
        lazy one.  What must not come back is the *silent* fallback, and that
        is now a refusal instead (see
        ``test_the_lazy_decode_probe_has_to_be_asked_for``).
        """
        from sglang.srt.models import deepseek_v4

        source = inspect.getsource(deepseek_v4.DeepseekV4Model.forward)
        self.assertIn("compiled_step_loop(self)", source)
        self.assertIn("compiled_step_available()", source)
        self.assertIn("hpu_dsv4_capture.lazy_decode_probe(", source)
        # The old eager switch stays gone.  The replay switch is a different
        # thing and is spelled ``step_hpu_graph_enabled``.
        self.assertNotIn("SGLANG_HPU_DSV4_STEP_GRAPH", source.lstrip())

    def test_the_lazy_decode_probe_has_to_be_asked_for(self):
        with mock.patch.object(capture, "_LAZY_PLAIN_LOOP", False):
            with self.assertRaises(RuntimeError) as raised:
                capture.lazy_decode_probe(object(), lambda: None)
        self.assertIn("SGLANG_HPU_DSV4_LAZY_PLAIN_LOOP", str(raised.exception))

    def test_the_lazy_decode_probe_returns_the_loop_when_asked(self):
        loop = lambda: "ran"  # noqa: E731
        with mock.patch.object(capture, "_LAZY_PLAIN_LOOP", True):
            self.assertIs(capture.lazy_decode_probe(object(), loop), loop)

    def test_no_capture_path_falls_back_to_eager(self):
        source = inspect.getsource(capture)
        self.assertNotIn("return eager(", source)
        self.assertNotIn("_DISABLED: set", source)


class TestCompiledStepAvailability(unittest.TestCase):
    """The compiled step loop is refused under the lazy frontend.

    ``hpu_backend`` resolves in *both* modes - measured on the host - so the
    Dynamo registry cannot decide this and the frontend has to.
    """

    def _available(self, lazy: bool) -> bool:
        with mock.patch.object(capture_lazy, "lazy_mode_enabled", return_value=lazy):
            return capture.compiled_step_available()

    def test_available_under_the_eager_frontend(self):
        self.assertTrue(self._available(False))

    def test_refused_under_the_lazy_frontend(self):
        self.assertFalse(self._available(True))


class TestTheReplayGuard(unittest.TestCase):
    """``_StepGraphReplay`` refuses a step it did not capture.

    ``copy_to`` walks with ``zip(..., strict=False)`` and copies tensors only,
    so a changed non-tensor argument, a moved shape or a different type would
    otherwise be replayed against whatever the capture happened to see.
    """

    def test_a_tensors_dtype_and_shape_are_seen(self):
        base = capture._arg_signature(torch.zeros(2, 3))
        self.assertEqual(base, capture._arg_signature(torch.zeros(2, 3)))
        self.assertNotEqual(base, capture._arg_signature(torch.zeros(2, 4)))
        self.assertNotEqual(
            base, capture._arg_signature(torch.zeros(2, 3, dtype=torch.bfloat16))
        )

    def test_a_scalar_is_seen(self):
        """The case ``copy_to`` cannot see at all."""
        self.assertNotEqual(
            capture._arg_signature({"flag": False}),
            capture._arg_signature({"flag": True}),
        )

    def test_containers_are_seen(self):
        self.assertNotEqual(
            capture._arg_signature([torch.zeros(1)]),
            capture._arg_signature([torch.zeros(1), torch.zeros(1)]),
        )
        self.assertNotEqual(
            capture._arg_signature({"a": 1}), capture._arg_signature({"b": 1})
        )

    def test_a_dataclass_is_seen_through_its_fields(self):
        @dataclasses.dataclass
        class Batch:
            rows: int = 0
            t: torch.Tensor = None

        self.assertEqual(
            capture._arg_signature(Batch(0, torch.zeros(1))),
            capture._arg_signature(Batch(0, torch.zeros(1))),
        )
        self.assertNotEqual(
            capture._arg_signature(Batch(0, torch.zeros(1))),
            capture._arg_signature(Batch(1, torch.zeros(1))),
        )

    def test_the_replay_refuses_a_moved_signature(self):
        replay = capture._StepGraphReplay(lambda *a, **k: None)
        replay._graph = object()  # stands in for a captured graph
        replay._signature = capture._arg_signature((1,))
        with self.assertRaises(RuntimeError) as raised:
            replay(2)
        self.assertIn("argument tree changed", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
