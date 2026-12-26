"""Native replay of compiled TP2 decode groups through 1Cat's bridge.

With every TP reduction on the bridge (``tp2_bridge``), the partitioned decode
graph is a chain of compiled recipes (``HabanaGraphModule``) and reductions,
and Python dispatches it one recipe at a time.  1Cat removes that host work
with two passes (``vllm_gaudi/ops/tp2_prepared_plan.py``), mirrored here:

* before placement, each reduction becomes a peer exchange of the flattened
  partial plus an add, which lands in the consumer recipe -- the bridge's
  prepared plans exchange at any width but all-reduce only at 1Cat's V4 width
  ("Unsupported prepared TP2 hidden width");
* after partitioning, the first call of a static graph runs it once while
  recording every recipe and exchange into a ``PreparedGroupPlan``, and later
  calls with the same input layout replay the plan in the bridge.

Every buffer a plan writes is owned by the plan and reused on each replay, so
a graph's outputs are valid until that graph runs again.  The bridge replays on
the default compute stream only, so the scheduler runs the forward there
(:func:`forward_stream`).
"""

from __future__ import annotations

import copy
import logging
import operator
import os
import time
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.hardware_backend.hpu.dsv4.geometry import NATIVE_WORK_TOKENS

logger = logging.getLogger(__name__)

_registered = False


@dataclass
class _Slot:
    index: int
    warm: object
    # The tensor the plan binds at this slot: its own buffer, a constant, or a stage input.
    bound: object = None
    group: int = 0
    kind: str = "buffer"  # "buffer" (a plan writes it), "const" or "input"
    stage_input: Optional[int] = None


def _exchange_op():
    return torch.ops.sglang_hpu.tp2_exchange_peer.default


def _is_reduce(node) -> bool:
    return (
        node.op == "call_function"
        and node.target is torch.ops.higher_order.auto_functionalized_v2
        and bool(node.args)
        and node.args[0] is torch.ops.sglang_hpu.tp2_all_reduce_.default
    )


def _is_exchange(node) -> bool:
    return node.op == "call_function" and node.target is _exchange_op()


def _is_view(node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.as_strided.default,
    )


def _is_clear(target) -> bool:
    return getattr(target, "__name__", "") == "list_clear" or (
        getattr(target, "__qualname__", "") == "pass_make_boxed_graph.<locals>.<lambda>"
        and getattr(target, "__module__", "")
        == "habana_frameworks.torch.dynamo.compile_backend.passes"
    )


def _is_static_scalar(node) -> bool:
    return (
        node.op == "call_function"
        and node.target is torch.ops.aten.scalar_tensor.default
        and len(node.args) == 1
        and type(node.args[0]) in (bool, int, float)
        and not any(isinstance(v, torch.fx.Node) for v in node.kwargs.values())
    )


def _is_output_view(node) -> bool:
    # A slice whose every user is the graph output is applied after replay.
    return (
        node.op == "call_function"
        and node.target is torch.ops.aten.slice.Tensor
        and all(user.op == "output" for user in node.users)
    )


def _lower_reductions(ctx) -> bool:
    """Rewrite each bridge reduction as ``x + exchange_peer(x)`` on the flat partial."""
    if ctx.is_dynamic or ctx.is_submod:
        return False
    graph = ctx.graph_module.graph
    reductions = [node for node in graph.nodes if _is_reduce(node)]
    if len(reductions) < 2:
        return False
    if any(
        not isinstance(node.kwargs.get("_all_bases"), (list, tuple))
        or not node.kwargs["_all_bases"]
        or node.kwargs["_all_bases"][0].meta["val"].shape[0] > NATIVE_WORK_TOKENS
        for node in reductions
    ):
        # Prepared plans serve decode partials - one row per request, up to NATIVE_WORK_TOKENS with the slotted state
        # (SERVING_PERFORMANCE.md 457); a static prefill program keeps its bridge reduces.
        return False
    for node in reductions:
        bases = node.kwargs.get("_all_bases")
        if (
            not isinstance(bases, (list, tuple))
            or len(bases) != 1
            or node.kwargs.get("_x_base_index") != 0
            or node.kwargs.get("_x_size") is not None
        ):
            raise RuntimeError(
                f"TP2 prepared lowering expects one whole-base input: {sorted(node.kwargs)}"
            )
        base = bases[0]
        shape = list(base.meta["val"].shape)
        with graph.inserting_before(node):
            flat = graph.call_function(torch.ops.aten.view.default, (base, [1, -1]))
            peer = graph.call_function(_exchange_op(), (flat,))
            summed = graph.call_function(torch.ops.aten.add.Tensor, (flat, peer))
            reduced = graph.call_function(torch.ops.aten.view.default, (summed, shape))
        for new in (flat, peer, summed, reduced):
            new.meta = copy.copy(node.meta)
            new.meta.pop("placement", None)
            new.meta.pop("val", None)
            # The reduce's cached output metadata describes its own outputs; the flat view of anything but a
            # [1, width] partial has another shape, and fake propagation refuses a stale one.
            for key in [key for key in new.meta if key.startswith("output_")]:
                new.meta.pop(key)
        for user in list(node.users):
            if user.op != "call_function" or user.target is not operator.getitem:
                raise RuntimeError("TP2 prepared lowering expects getitem users")
            if user.users and not isinstance(user.meta.get("val"), torch.Tensor):
                raise RuntimeError("TP2 prepared lowering: the reduce's non-tensor output is used")
            if isinstance(user.meta.get("val"), torch.Tensor):
                user.replace_all_uses_with(reduced)
            graph.erase_node(user)
        graph.erase_node(node)
    graph.lint()
    ctx.graph_module.recompile()
    from habana_frameworks.torch.dynamo.compile_backend.passes import (
        pass_fake_propagation,
        pass_mark_placement,
    )

    pass_fake_propagation(ctx)
    pass_mark_placement(ctx)
    logger.info("TP2 prepared groups: lowered %d reductions to peer exchanges", len(reductions))
    return True


def _eligible(graph_module) -> bool:
    exchanges = 0
    for node in graph_module.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        if node.op == "call_module":
            module = graph_module.get_submodule(node.target)
            if (
                type(module).__name__ != "HabanaGraphModule"
                or module.is_dynamic
                or module._has_randoms
            ):
                return False
            continue
        if _is_exchange(node):
            exchanges += 1
            continue
        if node.op == "call_function" and (
            node.target is operator.getitem or _is_clear(node.target)
        ):
            continue
        if _is_view(node) or _is_static_scalar(node) or _is_output_view(node):
            continue
        logger.info("TP2 prepared group: graph not eligible (%s %s)", node.op, node.target)
        return False
    return exchanges >= 2


# 1Cat's V4.1 stage graph is five groups of four layers (``DecoderTopology`` in ``ops/tp2_model_adapter.py``), and
# its bridge schedules explicit TP dependencies -- an exchange waits only for its producer, and only its consumer
# waits for it -- for that topology alone: five plans holding 40 or 42-50 collectives (``supportsV41Dependencies``
# in ``tp2_native_graph_topology.h``).  Without them every exchange drains the compute stream, ~16 us of idle device
# per exchange against 1Cat's ~4 us, 43 exchanges a stage (SERVING_PERFORMANCE.md 430).
_DEPENDENCY_GROUPS = 5
_DEPENDENCY_COLLECTIVES = (40,) + tuple(range(42, 51))


def _dependencies_enabled() -> bool:
    from sglang.srt.hardware_backend.hpu.dsv4 import mhc_overlap

    # The bridge refuses a dependency graph with no independent compute between an exchange's producer and
    # consumer, which the TP/mHC overlap pass creates.
    return mhc_overlap.enabled() and _native_graph_enabled()


def _dependency_layout(exchanges: int) -> Optional[tuple]:
    """(exchanges per graph group, graph exchanges) for a stage of ``exchanges``, or None to keep one plan.

    Exchanges past the graph's replay as a tail plan right after it, as 1Cat runs its stage head outside the
    graph: PP1's 41st exchange is the vocab-parallel argmax reduction (``dsv4/step_head.py``).
    """
    if not _dependencies_enabled() or exchanges < _DEPENDENCY_COLLECTIVES[0]:
        return None
    graph = max(c for c in _DEPENDENCY_COLLECTIVES if c <= exchanges)
    base, extra = divmod(graph, _DEPENDENCY_GROUPS)
    return tuple(base + (i < extra) for i in range(_DEPENDENCY_GROUPS)), graph


class _GroupedPlan:
    """A static graph's prepared plan, as consecutive bridge plans (one, unless dependencies are on).

    Group ``g`` binds the stage inputs it reads and the buffers of earlier groups' values it reads, and each such
    value is an output of the group that writes it, so the bridge sees the groups as one chain of buffers.  The
    first ``graph_groups`` plans form the native graph; a later one (the tail) replays after it on the same stream.

    A stage input that later groups read is bound in each of them, but the graph's input update copies a changed
    input into its captured address once per binding and refuses overlapping copies; so later groups bind the
    tensor the graph captured for it (``pin``), which the update into group 0 refreshes.
    """

    def __init__(self, natives, feeds, output_refs, graph_groups, graph_exchanges, dependent):
        self.natives = natives
        self.feeds = feeds  # per group: a stage input index, ("pinned", index), or the tensor bound there
        self.output_refs = output_refs  # per stage output: (group, plan output index)
        self.graph_groups = graph_groups
        self.graph_exchanges = graph_exchanges
        self.dependent = dependent
        self.pinned = None
        # The replay's bookkeeping cache (SERVING_PERFORMANCE.md 475): the bridge's input match and output fetch
        # cost ~5 ms of host a step for an answer that is the same every step.
        self._match_signature = None
        self._match_inputs = None
        self._match_agreements = 0
        # Signatures the bridge accepted, with their agreement counts: a few step inputs alternate between a few
        # addresses (a ring), so one signature alone missed every launch.
        self._accepted: dict = {}
        self._outputs_cache = None
        self._outputs_pointers = None
        self._outputs_agreements = 0

    def pin(self, inputs: list) -> None:
        self.pinned = list(inputs)

    @staticmethod
    def _entry(value) -> tuple:
        if isinstance(value, torch.Tensor):
            return (value.data_ptr(), tuple(value.shape), value.dtype, value.device.type)
        return (type(value), value)

    def _same_inputs(self, inputs: list) -> bool:
        """The inputs match the signature: the same objects as last time, or equal entries where they differ."""
        last, signature = self._match_inputs, self._match_signature
        if last is None or len(last) != len(inputs):
            return False
        for index, (value, previous, entry) in enumerate(zip(inputs, last, signature)):
            if value is not previous and self._entry(value) != entry:
                if _replay_timing["on"] and not self.__dict__.get("_reported_miss"):
                    self._reported_miss = True
                    changed = [
                        (i, self._entry(v)[:2], e[:2])
                        for i, (v, e) in enumerate(zip(inputs, signature))
                        if isinstance(v, torch.Tensor) and self._entry(v) != e
                    ]
                    logger.info(
                        "[plan-cache] signature miss: %d of %d inputs changed; first: %s",
                        len(changed), len(inputs), changed[:8],
                    )
                return False
        return True

    def matches_inputs(self, inputs: list, stacks: list) -> bool:
        """``matches(stacks)``, answered from the inputs' signature once the bridge agreed with it 16 times."""
        if not _plan_cache_enabled():
            return self.matches(stacks)
        same = self._same_inputs(inputs)
        if same and self._match_agreements >= _PLAN_CACHE_AGREEMENTS:
            return True
        signature = None
        if not same:
            signature = tuple(self._entry(value) for value in inputs)
            agreements = self._accepted.get(signature)
            if agreements is not None and agreements >= _PLAN_CACHE_AGREEMENTS:
                self._match_signature, self._match_inputs, self._match_agreements = signature, list(inputs), agreements
                return True
        matched = self.matches(stacks)
        if matched:
            if same:
                self._match_agreements += 1
                self._accepted[self._match_signature] = self._match_agreements
            else:
                self._match_signature = signature
                self._match_agreements = self._accepted.get(signature, 0) + 1
                self._accepted[signature] = self._match_agreements
                if len(self._accepted) > 8:
                    self._accepted.pop(next(iter(self._accepted)))
            self._match_inputs = list(inputs)
        elif same:
            raise RuntimeError("TP2 prepared plan: the bridge rejected inputs whose signature it had accepted")
        elif signature in self._accepted:
            raise RuntimeError("TP2 prepared plan: the bridge rejected a signature it had accepted")
        return matched

    def cached_outputs(self) -> list:
        """``outputs()``, reused once the bridge returned the same addresses 16 times."""
        if not _plan_cache_enabled():
            return self.outputs()
        if self._outputs_cache is not None and self._outputs_agreements >= _PLAN_CACHE_AGREEMENTS:
            return self._outputs_cache
        outputs = self.outputs()
        pointers = tuple(
            (value.data_ptr(), tuple(value.shape), value.dtype) if isinstance(value, torch.Tensor) else None
            for value in outputs
        )
        if self._outputs_pointers is None:
            self._outputs_pointers = pointers
            self._outputs_cache = outputs
            self._outputs_agreements = 1
        elif pointers == self._outputs_pointers:
            self._outputs_agreements += 1
            self._outputs_cache = outputs
        else:
            raise RuntimeError("TP2 prepared plan: the plan's outputs moved between replays")
        return outputs

    def stacks(self, inputs: list) -> list:
        pinned = inputs if self.pinned is None else self.pinned
        return [
            [inputs[f] if isinstance(f, int) else pinned[f[1]] if isinstance(f, tuple) else f for f in feed]
            for feed in self.feeds
        ]

    def matches(self, stacks: list) -> bool:
        return all(native.matches(stack) for native, stack in zip(self.natives, stacks))

    def outputs(self) -> list:
        per = [native.outputs() for native in self.natives]
        return [per[group][index] for group, index in self.output_refs]


_PLAN_CACHE_AGREEMENTS = 16


def _fixed_replay_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_TP2_FIXED_REPLAY.get()


def _dynamic_feed_indices(plan) -> list:
    """The stage-input indices the graph groups read (their captured tensors are the fixed destinations)."""
    seen = []
    for feed in plan.feeds[: plan.graph_groups]:
        for entry in feed:
            if isinstance(entry, int) and entry not in seen:
                seen.append(entry)
    return seen


def _fixed_pairs(plan, inputs: list) -> tuple:
    """(sources, destinations) of this step's inputs that are not the captured tensors."""
    sources, destinations = [], []
    for index in _dynamic_feed_indices(plan):
        current, captured = inputs[index], plan.pinned[index]
        if current is captured or not isinstance(current, torch.Tensor) or not isinstance(captured, torch.Tensor):
            continue
        if current.data_ptr() == captured.data_ptr() and current.stride() == captured.stride():
            # The same memory under a new view object (a slice taken per step): already in place.
            continue
        if current.device.type != "hpu":
            raise RuntimeError(f"TP2 fixed replay: stage input {index} is on {current.device}, not on HPU")
        if current.shape != captured.shape or current.dtype != captured.dtype:
            raise RuntimeError(
                f"TP2 fixed replay: stage input {index} changed layout ({tuple(current.shape)} {current.dtype} vs "
                f"captured {tuple(captured.shape)} {captured.dtype})"
            )
        sources.append(current)
        destinations.append(captured)
    return sources, destinations

_replay_timing = {"on": os.environ.get("SGLANG_HPU_DSV41_PP_TIMING") == "4", "n": 0, "t": {}}


def _rt(name: str, start: float) -> None:
    """Accumulate ``name``'s time since ``start`` (replay-path timers)."""
    t = _replay_timing["t"]
    t[name] = t.get(name, 0.0) + (time.perf_counter() - start)


def _rt_tick(plan) -> None:
    _replay_timing["n"] += 1
    if _replay_timing["n"] % 32 == 0:
        parts = " ".join(f"{k}={1e3 * v / 32:.2f}" for k, v in _replay_timing["t"].items())
        logger.info(
            "[replay-timing] per call ms: %s | match_agreements=%d outputs_agreements=%d",
            parts,
            plan._match_agreements,
            plan._outputs_agreements,
        )
        _replay_timing["t"] = {}


def _plan_cache_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_TP2_PLAN_CACHE.get()


_previous_step_event = None


def _serial_steps() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_TP2_SERIAL_STEPS.get() > 0


def wait_previous_step_at_launch() -> None:
    """``SGLANG_HPU_TP2_SERIAL_STEPS=2``: the whole launch waits for the previous step (diagnostic)."""
    from sglang.srt.environ import envs

    if envs.SGLANG_HPU_TP2_SERIAL_STEPS.get() >= 2:
        _wait_previous_step()


_between_steps_hooks: list = []


def register_between_steps(hook) -> None:
    """``hook()`` runs when no native step is in flight on this rank: inside the replay gate, after the previous
    step completed and before the next step's commands go out.  A collective posted while a step is in flight can
    land ahead of that step's exchanges on the shared HCL stream and wait for the step: a device deadlock
    (SERVING_PERFORMANCE.md 474), so stage hand-off sends are posted from here."""
    _between_steps_hooks.append(hook)


def wait_previous_step() -> None:
    """Block the host until the last submitted native step on this rank completed (nothing in flight after): the
    replay's completion ticket under the fixed path, else the step event."""
    global _previous_step_event
    if _previous_step_event is not None:
        from sglang.srt.hardware_backend.hpu import decode_pull

        decode_pull.trace("previous step wait begin")
        _previous_step_event.synchronize()
        decode_pull.trace("previous step wait end")
        _previous_step_event = None


def _wait_previous_step() -> None:
    """The replay gate (``SGLANG_HPU_TP2_SERIAL_STEPS``): one native step in flight per rank, and the between-steps
    hooks run before the new step's commands go out.  The launch's torch glue still overlaps the previous step."""
    if _serial_steps():
        wait_previous_step()
    for hook in _between_steps_hooks:
        hook()


_step_device_times: list = []


def _mark_step_submitted(plan=None, ticket=None) -> None:
    """Record the step's completion handle: the bridge's ticket under the fixed path (a device event recorded after
    the replay's commands), else a torch event recorded after a read of a step output, which the eager pipeline
    orders behind the native producer (479)."""
    global _previous_step_event
    if ticket is not None:
        _previous_step_event = ticket
        return
    if _serial_steps():
        outputs = getattr(plan, "_outputs_cache", None) if plan is not None else None
        if outputs:
            first = next((value for value in outputs if isinstance(value, torch.Tensor)), None)
            if first is not None:
                _step_touch = first.view(-1)[:1] + 0
                from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

                device_clock.mark("step_done")
        event = torch.hpu.Event()
        event.record(torch.hpu.current_stream())
        _previous_step_event = event


def stream_wait_previous_step() -> None:
    """Order the current stream's later work behind the last submitted native step, without blocking the host (479).
    Under the fixed path the handle is a completion ticket with no stream wait; the bound state addresses order the
    replay behind the host's refills instead, so nothing is done here."""
    if _previous_step_event is not None and isinstance(_previous_step_event, torch.hpu.Event):
        torch.hpu.current_stream().wait_event(_previous_step_event)


def _copy_out_mutated(plan: "_GroupedPlan", inputs: list) -> None:
    """After a replay, give every fed input that is not the captured tensor the captured tensor's bytes.

    The graph wrote its captured tensors (``update_inputs`` copies a changed input *in* before the replay); an input
    the step mutates in place - the slotted state's ring, histories and decoded mirrors, fed per request through
    ``forward_batch.hpu_slot_state`` - must get those writes back, or the request's own tensors keep the state of
    before the step while the captured row's tensors take the writes (SERVING_PERFORMANCE.md 467).  A read-only
    input takes back the bytes it was copied in from: harmless.  Same stream as the replay, so ordered after it.
    """
    if plan.pinned is None:
        return
    for current, captured in zip(inputs, plan.pinned):
        if (
            current is not captured
            and isinstance(current, torch.Tensor)
            and isinstance(captured, torch.Tensor)
            and current.shape == captured.shape
            and current.dtype == captured.dtype
        ):
            current.copy_(captured)


class _PreparedGroupModule(torch.nn.Module):
    def __init__(self, original: torch.fx.GraphModule):
        super().__init__()
        self.original = original
        self.plans = []
        # One NativeDecodeGraph per plan, when native replay is on.
        self.graphs = {}
        self.exchanges = sum(_is_exchange(node) for node in original.graph.nodes)

    def forward(self, input_list):
        from sglang.srt.hardware_backend.hpu import tp2_bridge

        inputs = list(input_list)
        input_list.clear()
        for index, (plan, assemble) in enumerate(self.plans):
            stacks = plan.stacks(inputs)
            if not plan.matches_inputs(inputs, stacks):
                continue
            graph = self.graphs.get(index)
            if graph is not None:
                self._replay(graph, plan, stacks, inputs)
                outputs = assemble(plan.cached_outputs())
                _record_call(self, index, inputs, outputs)
                return outputs
            # A capture, or an eager run of the prepared groups, runs the plan itself: nothing else may be in
            # flight on this rank (a step in flight while a plan was captured faulted the device, 474), and the
            # between-steps hooks run first (the held stage hand-off goes out before a capture of ~1 min).
            _wait_previous_step()
            # With dependencies on, the bridge captures only the dependency topology.
            if _native_graph_enabled() and (plan.dependent or not _dependencies_enabled()):
                # Capturing runs the plan, as 1Cat's first native call does; later
                # steps rebind the inputs and replay the captured graph.
                graph = tp2_bridge._bridge.NativeDecodeGraph()
                # The unified command plan the bridge captures is configured by topology: groups captured
                # together, collectives among them, and whether an external producer's exchange leads.
                head = plan.graph_groups
                phases = [time.perf_counter()]
                plan.pin(inputs)
                graph.configure_topology(head, plan.graph_exchanges, False)
                phases.append(time.perf_counter())
                graph.capture(plan.natives[:head], stacks[:head])
                phases.append(time.perf_counter())
                graph.instantiate()
                phases.append(time.perf_counter())
                logger.info(
                    "TP2 native decode graph capture phases: pin+topology %.1f s, capture %.1f s, instantiate %.1f s",
                    phases[1] - phases[0], phases[2] - phases[1], phases[3] - phases[2],
                )
                if _fixed_replay_enabled():
                    # The fixed-input contract (W1): the captured tensors of the stage inputs are the destinations
                    # a step stages its changed inputs into (one D2D copy each, issued with the replay), and every
                    # captured input tensor is a state dependency the replay waits on and keeps in place.
                    destinations = [
                        plan.pinned[i] for i in _dynamic_feed_indices(plan) if isinstance(plan.pinned[i], torch.Tensor)
                    ]
                    graph.bind_dynamic_inputs(destinations)
                    graph.bind_state_tensors(destinations)
                if head < len(plan.natives):
                    tp2_bridge._bridge.replay_prepared_groups(plan.natives[head:], stacks[head:])
                _mark_step_submitted()
                self.graphs[index] = graph
                logger.info(
                    "TP2 native decode graph captured (%d commands, %d collectives, %d groups%s, %.1f MiB workspace; "
                    "per replay: %s HCL submissions, %s HCL command bytes, %s input copies / %s bytes)",
                    graph.captured_command_count(),
                    graph.collective_count(),
                    head,
                    ", explicit dependencies" if plan.dependent else "",
                    graph.workspace_bytes() / 2**20,
                    graph.hcl_submission_count(),
                    graph.hcl_command_bytes_per_replay(),
                    graph.input_update_copies(),
                    graph.input_update_bytes(),
                )
            else:
                tp2_bridge._bridge.replay_prepared_groups(plan.natives, stacks)
                _mark_step_submitted()
            return assemble(plan.outputs())
        # A new shape: the preparation runs the plan eagerly and takes ~1 min, so the held stage hand-off goes
        # out first and nothing else is in flight on this rank.
        _wait_previous_step()
        return self._prepare(inputs)

    @staticmethod
    def _replay(graph, plan: _GroupedPlan, stacks: list, inputs: Optional[list] = None) -> None:
        from sglang.srt.hardware_backend.hpu import tp2_bridge

        head = plan.graph_groups
        timing = _replay_timing["on"]
        t0 = time.perf_counter() if timing else 0.0
        _wait_previous_step()
        from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

        device_clock.mark("replay_in")
        if timing:
            _rt("gate", t0)
            t0 = time.perf_counter()
            step_start = torch.hpu.Event(enable_timing=True)
            step_start.record(torch.hpu.current_stream())
        ticket = None
        if _fixed_replay_enabled():
            if inputs is None:
                raise RuntimeError("TP2 fixed replay needs the stage inputs")
            sources, destinations = _fixed_pairs(plan, inputs)
            if sources:
                graph.stage_fixed_inputs(sources, destinations)
            if timing:
                _rt("stage_fixed_inputs", t0)
                t0 = time.perf_counter()
            ticket = graph.replay_fixed_with_completion()
            if timing:
                _rt("replay_fixed", t0)
                t0 = time.perf_counter()
        else:
            graph.update_inputs(plan.natives[:head], stacks[:head])
            if timing:
                _rt("update_inputs", t0)
                t0 = time.perf_counter()
            graph.replay()
            if timing:
                _rt("replay", t0)
                t0 = time.perf_counter()
                graph.captured_command_count()
                _rt("bridge_query_after_replay", t0)
                t0 = time.perf_counter()
        # Where the step's device time goes between the captured head graph and the plan's tail groups (516).
        device_clock.mark("head_submitted")
        if head < len(plan.natives):
            tp2_bridge._bridge.replay_prepared_groups(plan.natives[head:], stacks[head:])
        device_clock.mark("replay_submitted")
        if timing:
            _rt("tail_groups", t0)
            t0 = time.perf_counter()
        _mark_step_submitted(plan, ticket)
        if timing:
            _rt("mark_step", t0)
            t0 = time.perf_counter()
            step_end = torch.hpu.Event(enable_timing=True)
            step_end.record(torch.hpu.current_stream())
            first = next((x for x in (inputs or []) if isinstance(x, torch.Tensor) and x.dim() > 0), None)
            _step_device_times.append((int(first.shape[0]) if first is not None else -1, step_start, step_end))
            if len(_step_device_times) >= 64:
                step_end.synchronize()
                by_rows: dict = {}
                for rows_n, begin, end in _step_device_times:
                    by_rows.setdefault(rows_n, []).append(begin.elapsed_time(end))
                print(
                    "[step-device] gate-to-done ms: "
                    + " ".join(f"first_dim={k}:{sum(v) / len(v):.2f}(n={len(v)})" for k, v in sorted(by_rows.items())),
                    flush=True,
                )
                _step_device_times.clear()
        if inputs is not None:
            _copy_out_mutated(plan, inputs)
        if timing:
            _rt("copy_out_mutated", t0)

    def native_outputs(self, index: int, inputs: list):
        """Plan ``index``'s outputs if its captured graph can replay ``inputs``, else None; nothing runs."""
        graph = self.graphs.get(index)
        plan, assemble = self.plans[index]
        timing = _replay_timing["on"]
        t0 = time.perf_counter() if timing else 0.0
        stacks = plan.stacks(inputs)
        if timing:
            _rt("stacks", t0)
            t0 = time.perf_counter()
        if graph is None or not plan.matches_inputs(inputs, stacks):
            return None
        if timing:
            _rt("match", t0)
            t0 = time.perf_counter()
        outputs = plan.cached_outputs()
        if timing:
            _rt("outputs", t0)
            t0 = time.perf_counter()
        result = assemble(outputs)
        if timing:
            _rt("assemble", t0)
            _rt_tick(plan)
        return result

    def replay_graph(self, index: int, inputs: list) -> None:
        """Replay plan ``index``'s captured graph on ``inputs`` (checked by :meth:`native_outputs`)."""
        plan = self.plans[index][0]
        self._replay(self.graphs[index], plan, plan.stacks(inputs), inputs)

    def _prepare(self, inputs):
        from habana_frameworks.torch.dynamo.compile_backend._recipe_compiler_C import (
            batch_empty,
        )

        from sglang.srt.hardware_backend.hpu import tp2_bridge

        layout = _dependency_layout(self.exchanges)
        quotas, graph_exchanges = layout or ((self.exchanges,), self.exchanges)
        natives, feeds, exported = [], [], []
        imports = {}
        env = {}

        def open_group():
            natives.append(tp2_bridge._bridge.PreparedGroupPlan())
            feeds.append([])
            exported.append([])

        def slot(warm, *, planned=None, external=False, kind="buffer", stage_input=None, owner=None, view_of=None):
            bound = warm if planned is None else planned
            new = _Slot(natives[-1].add_slot(bound, external), warm, bound, len(natives) - 1, kind, stage_input)
            new.owner = owner or new
            new.view_of = view_of
            return new

        def reshape_view(source, actual):
            new = _Slot(natives[-1].add_reshape_view(source.index, list(actual.shape)), actual,
                        source.bound.view(actual.shape), len(natives) - 1, source.kind, None)
            new.owner, new.view_of = source.owner, (source, actual)
            return new

        def export(value) -> tuple:
            if value.index not in exported[value.group]:
                exported[value.group].append(value.index)
            return value.group, exported[value.group].index(value.index)

        def local(value):
            """``value`` bound in the current group: earlier groups' values are imported once per group."""
            if not isinstance(value, _Slot) or value.group == len(natives) - 1:
                return value
            key = (id(value), len(natives) - 1)
            if key not in imports:
                if value.view_of is not None:
                    source, actual = value.view_of
                    new = reshape_view(local(source), actual)
                elif value.kind == "const":
                    new = slot(value.bound, kind="const")
                elif value.kind == "input":
                    new = slot(value.warm, external=True, kind="input", stage_input=value.stage_input)
                    feeds[-1].append(("pinned", value.stage_input))
                else:
                    export(value.owner)
                    new = slot(value.warm, planned=value.bound, external=True, owner=value.owner)
                    feeds[-1].append(value.bound)
                imports[key] = new
            return imports[key]

        def resolve(value):
            if isinstance(value, torch.fx.Node):
                return env[value]
            if isinstance(value, (tuple, list)):
                return type(value)(resolve(x) for x in value)
            return value

        def warm(value):
            if isinstance(value, _Slot):
                return value.warm
            if isinstance(value, (tuple, list)):
                return type(value)(warm(x) for x in value)
            return value

        def as_slot(value):
            return local(value) if isinstance(value, _Slot) else slot(value, kind="const")

        open_group()
        output_args = None
        group_exchanges = seen_exchanges = 0
        for node in self.original.graph.nodes:
            if node.op == "call_module" and len(natives) < len(quotas) and group_exchanges >= quotas[len(natives) - 1]:
                open_group()
                group_exchanges = 0
            elif _is_exchange(node) and seen_exchanges == graph_exchanges and len(natives) == len(quotas):
                open_group()  # the tail
            if node.op == "placeholder":
                env[node] = [slot(value, external=True, kind="input", stage_input=i) for i, value in enumerate(inputs)]
                feeds[0].extend(range(len(inputs)))
            elif node.op == "get_attr":
                value = self.original
                for part in node.target.split("."):
                    value = getattr(value, part)
                env[node] = slot(value, kind="const")
            elif node.op == "call_function" and _is_clear(node.target):
                env[node] = None
            elif node.op == "call_function" and node.target is operator.getitem:
                value, index = resolve(node.args)
                env[node] = value[index]
            elif _is_static_scalar(node):
                env[node] = slot(node.target(*node.args, **node.kwargs), kind="const")
            elif _is_output_view(node):
                env[node] = ("view", node, resolve(node.args), node.kwargs)
            elif _is_view(node):
                arguments = resolve(node.args)
                source = as_slot(arguments[0])
                actual = node.target(source.warm, *arguments[1:])
                same_storage = (
                    actual.untyped_storage().data_ptr() == source.warm.untyped_storage().data_ptr()
                    and actual.storage_offset() == source.warm.storage_offset()
                )
                if not same_storage:
                    raise RuntimeError("TP2 prepared view must alias its source from the same offset")
                if tuple(actual.shape) == tuple(source.warm.shape) and actual.stride() == source.warm.stride():
                    env[node] = source
                elif source.warm.is_contiguous() and actual.is_contiguous():
                    env[node] = reshape_view(source, actual)
                else:
                    raise RuntimeError("TP2 prepared view must be a contiguous reshape")
            elif node.op == "call_module":
                child = self.original.get_submodule(node.target)
                if node.kwargs:
                    raise RuntimeError("TP2 prepared compute expects positional bindings")
                arguments = [as_slot(x) for x in resolve(node.args)]
                observed = child(*warm(arguments))
                visible = list(observed) if isinstance(observed, (list, tuple)) else [observed]
                allocations = iter(batch_empty(child._outputs_batch_data))
                duplicates = {out: inp for inp, out in (child._in_to_out_dups or {}).items()}
                visible_slots, allocated = [], []
                for index, actual in enumerate(visible):
                    if index in duplicates:
                        current = arguments[duplicates[index]]
                    else:
                        current = slot(actual, planned=next(allocations))
                        allocated.append(current.index)
                    visible_slots.append(current)
                natives[-1].add_compute(child._recipe_id, [x.index for x in arguments], allocated)
                if isinstance(observed, tuple):
                    env[node] = tuple(visible_slots)
                elif isinstance(observed, list):
                    env[node] = visible_slots
                else:
                    env[node] = visible_slots[0]
            elif _is_exchange(node):
                source = as_slot(resolve(node.args[0]))
                actual = node.target(source.warm)
                result = slot(actual, planned=torch.empty_like(actual))
                natives[-1].add_peer_exchange(source.index, result.index)
                env[node] = result
                group_exchanges += 1
                seen_exchanges += 1
            elif node.op == "output":
                output_args = node.args[0]
            else:
                raise RuntimeError(f"TP2 prepared group: unsupported node {node.op} {node.target}")

        # Plan outputs are the slots the graph returns; output slices and
        # constants are rebuilt around them after each replay.
        output_refs, warm_outputs, recipe = [], [], []
        flat = output_args if isinstance(output_args, (list, tuple)) else [output_args]
        for value in flat:
            item = resolve(value)
            if isinstance(item, _Slot):
                recipe.append(("slot", len(output_refs)))
                output_refs.append(export(item))
                warm_outputs.append(item.warm)
            elif isinstance(item, tuple) and item and item[0] == "view":
                _, view_node, view_args, view_kwargs = item
                if not isinstance(view_args[0], _Slot):
                    raise RuntimeError("TP2 prepared output slice needs a slot source")
                recipe.append(("view", len(output_refs), view_node.target, tuple(view_args[1:]), view_kwargs))
                output_refs.append(export(view_args[0]))
                warm_outputs.append(view_args[0].warm)
            else:
                recipe.append(("const", item))
        for native, outputs in zip(natives, exported):
            native.prepare(tp2_bridge._backend, outputs)

        def assemble(tensors):
            out = []
            for entry in recipe:
                if entry[0] == "slot":
                    out.append(tensors[entry[1]])
                elif entry[0] == "view":
                    _, i, target, rest, kw = entry
                    out.append(target(tensors[i], *rest, **kw))
                else:
                    out.append(entry[1])
            return tuple(out) if isinstance(output_args, (list, tuple)) else out[0]

        plan = _GroupedPlan(natives, feeds, output_refs, len(quotas), graph_exchanges, layout is not None)
        self.plans.append((plan, assemble))
        logger.info(
            "TP2 prepared group: plan %d recorded (%d recipes, %d exchanges, %d groups + %d tail)",
            len(self.plans),
            sum(n.op == "call_module" for n in self.original.graph.nodes),
            self.exchanges,
            len(quotas),
            len(natives) - len(quotas),
        )
        # This first call ran warm; its values are the real outputs.
        return assemble(warm_outputs)


def _native_graph_enabled() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.hpu import tp2_bridge

    return envs.SGLANG_HPU_TP2_NATIVE_GRAPH.get() and tp2_bridge._bridge.native_decode_graph_available()


# ---------------------------------------------------------------------------
# Decode steps without Dynamo (SGLANG_HPU_TP2_FAST_REPLAY)
# ---------------------------------------------------------------------------

# Calls into a prepared group during the current step program call, recorded so the step wrapper can learn which
# inputs the step's arguments feed; None outside an observed call.
_OBSERVED: Optional[list] = None


def _record_call(module: "_PreparedGroupModule", index: int, inputs: list, outputs) -> None:
    if _OBSERVED is not None:
        _OBSERVED.append((module, index, inputs, outputs))


def _tensor_leaves(value, path=()):
    """(path, tensor) for every tensor in nested tuples/lists of a call's arguments or result.

    A forward batch's ``hpu_slot_state`` counts too: the slotted DSV4.1 state tensors the step reads are fed through
    it, and a replay must rebind them like any argument tensor (SERVING_PERFORMANCE.md 467).
    """
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            yield from _tensor_leaves(item, path + (i,))
    elif getattr(value, "hpu_slot_state", None) is not None:
        yield from _tensor_leaves(value.hpu_slot_state, path + ("hpu_slot_state",))


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
    )


def _at(value, path):
    for i in path:
        value = getattr(value, i) if isinstance(i, str) else value[i]
    return value


@dataclass
class _FastEntry:
    module: "_PreparedGroupModule"
    index: int
    template: list
    feeds: list  # (input index, argument path)
    result: object
    result_map: list  # (result path, plan output index)
    confirmed: bool = False


class FastStepReplay:
    """Replay a decode step's captured native graph without entering Dynamo.

    Once a step program's plan is a captured ``NativeDecodeGraph``, nearly every one of its ~600 inputs is the same
    tensor every step - weights, KV caches and the runner's persistent metadata buffers; only the step's own
    argument tensors change (hidden state, engram rows: 3 on stage 0, 2 on stage 1).  Dynamo still evaluates its
    guards over all of them and AOT's wrapper walks them, ~2.3 ms a stage (SERVING_PERFORMANCE.md 396).  1Cat
    replays its native graph from the model entry without the compiled wrappers; this does the same once two
    normal calls under one ``key`` have shown that: exactly one plan ran, every changing input is an argument
    tensor, every other input kept its identity, and every returned tensor is one of the plan's outputs.  Any
    mismatch drops the entry and the step keeps the normal path.
    """

    def __init__(self):
        self.entries: dict = {}

    def replay(self, key, args):
        entry = self.entries.get(key)
        if entry is None or not entry.confirmed:
            return None
        inputs = list(entry.template)
        for index, path in entry.feeds:
            value = _at(args, path)
            if value.shape != inputs[index].shape or value.dtype != inputs[index].dtype:
                self.entries.pop(key, None)
                return None
            inputs[index] = value
        # Everything is checked before the graph runs: a step that fails a check must still run exactly once,
        # through the normal path.
        outputs = entry.module.native_outputs(entry.index, inputs)
        if outputs is None:
            self.entries.pop(key, None)
            return None
        flat = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        for path, out_index in entry.result_map:
            # The plan writes the same output storage every replay (its tensors may be fresh wrappers), so the
            # previous call's result tensors alias what this replay writes.
            if not _same_storage(_at(entry.result, path), flat[out_index]):
                self.entries.pop(key, None)
                return None
        from sglang.srt.hardware_backend.hpu import decode_pull

        decode_pull.trace(f"replay key={key[0] if isinstance(key, tuple) else key} plan={entry.index}")
        entry.module.replay_graph(entry.index, inputs)
        return entry.result

    def observe(self, key, args, result, calls) -> None:
        if len(calls) != 1:
            self.entries.pop(key, None)
            return
        module, index, inputs, outputs = calls[0]
        if module.graphs.get(index) is None:
            return
        flat = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        by_id = {id(t): i for i, t in enumerate(flat) if isinstance(t, torch.Tensor)}
        result_map = []
        for path, tensor in _tensor_leaves(result):
            if id(tensor) not in by_id:
                self.entries.pop(key, None)
                return
            result_map.append((path, by_id[id(tensor)]))
        arg_paths = {id(t): path for path, t in _tensor_leaves(args)}
        feeds = [(i, arg_paths[id(x)]) for i, x in enumerate(inputs) if id(x) in arg_paths]
        entry = self.entries.get(key)
        if entry is None or entry.module is not module or entry.index != index or len(entry.template) != len(inputs):
            self.entries[key] = _FastEntry(module, index, list(inputs), feeds, result, result_map)
            return
        fed = {i for i, _ in feeds}
        stable = all(a is b for i, (a, b) in enumerate(zip(entry.template, inputs)) if i not in fed)
        if not stable or feeds != entry.feeds or result_map != entry.result_map:
            self.entries[key] = _FastEntry(module, index, list(inputs), feeds, result, result_map)
            return
        entry.template, entry.result, entry.confirmed = list(inputs), result, True
        logger.info("TP2 fast step replay confirmed for %s (%d inputs, %d fed by the step)", key, len(inputs), len(feeds))


def fast_replay_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_TP2_FAST_REPLAY.get() and _native_graph_enabled()


class observe_calls:
    """Context manager collecting the prepared-group calls made inside it."""

    def __enter__(self):
        global _OBSERVED
        self.previous, _OBSERVED = _OBSERVED, []
        return _OBSERVED

    def __exit__(self, *exc):
        global _OBSERVED
        _OBSERVED = self.previous
        return False


def forward_on_default_stream() -> bool:
    """Whether :func:`forward_stream` moves the scheduler's forward onto the default stream."""
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_TP2_PREPARED_GROUPS.get()


def forward_stream(stream):
    """The stream the scheduler runs the forward on.

    The bridge replays prepared plans on the default compute stream only
    ("Prepared v1 supports the default compute stream"), and 1Cat runs its
    forward there; sglang's PP loop otherwise uses the runner's own stream.
    """
    from sglang.srt.environ import envs

    if envs.SGLANG_HPU_TP2_PREPARED_GROUPS.get():
        return torch.hpu.default_stream()
    return stream


def register_tp2_prepared_group_pass() -> None:
    global _registered
    if _registered:
        return
    from habana_frameworks.torch.dynamo.compile_backend.passes import (
        OptimizationPassPlacement,
        register_pass_at_optimization_pass,
    )

    def prepare_group_pass(ctx):
        graph_module = ctx.graph_module
        if ctx.is_dynamic or ctx.is_submod or not _eligible(graph_module):
            return False
        original = torch.fx.GraphModule(graph_module, copy.deepcopy(graph_module.graph))
        graph_module.add_module("_tp2_prepared_group", _PreparedGroupModule(original))
        replacement = torch.fx.Graph()
        inputs = replacement.placeholder("input_list")
        replacement.output(replacement.call_module("_tp2_prepared_group", (inputs,)))
        graph_module.graph = replacement
        graph_module.delete_all_unused_submodules()
        graph_module.recompile()
        return True

    register_pass_at_optimization_pass(_lower_reductions, OptimizationPassPlacement.PRE_PLACEMENT)
    from sglang.srt.hardware_backend.hpu.dsv4 import mhc_overlap

    if mhc_overlap.enabled():
        # Between the lowering (which creates the peer exchanges) and the plan capture below.
        register_pass_at_optimization_pass(mhc_overlap.transform, OptimizationPassPlacement.PARTITIONER)
        # The bridge reads 1Cat's switch for its explicit TP dependencies (``mhcOverlapEnabled``).
        os.environ["VLLM_HPU_DSV41_TP_MHC_OVERLAP"] = "1"
        logger.info("TP2 prepared groups: TP/mHC overlap pass registered")
    register_pass_at_optimization_pass(prepare_group_pass, OptimizationPassPlacement.POST_PARTITIONER)
    _registered = True
    logger.info("TP2 prepared groups: lowering and post-partitioner passes registered")

