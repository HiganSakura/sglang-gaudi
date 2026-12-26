"""A compiled program's graphs launched again from Rust: one ``synLaunch`` at the bridge's recorded bindings.

Dynamo's transformed code calls each graph's compiled function with the graph's inputs and runs the program's Python
side effects around it. The bridge behind that function walks every input - IValue conversion, wrapping and address
patching of ~1500 tensors - before one ``synLaunch`` whose bindings barely change from call to call
(SERVING_PERFORMANCE.md, "The decode engine in Rust").

:func:`replay_backend` is a ``torch.compile`` backend: ``hpu_backend`` compiles each graph, and the result is wrapped
in a :class:`GraphReplay`, wherever Dynamo places the graph (graph breaks, nested frames). A wrapper records two calls
through the bridge's launch recorder, maps every binding to the graph input or output at its address, and from then
on launches the recipe itself (``_native_moe.RecipeReplay``): an input that is a different tensor object than last
call is re-pointed, outputs land in held tensors and are returned as clones. Guards, recompiles and side effects
stay Dynamo's. Fails closed: a graph that is not one launch, a binding that moves and is neither an input nor an
output, an input that cannot be re-pointed, or a new tensor for an input with no binding at its address raises
instead of replaying something that is not the program. A launch is never re-run through the bridge to check it: the
step's in-graph host exchange (publish, then wait for the host's answer to that sequence) is not idempotent.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import time
import weakref
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)

_RECORDINGS_TO_BUILD = 2
# Replayed calls between two timing lines; arbitrary.
_REPORT_EVERY = 500
# Longer than any step: a gap this long between two calls is the scheduler idle between requests.
_IDLE_GAP = 0.2

# When the program around the current graph call was entered (``program_entered``), for the host time Dynamo spends
# before the graph and after it - the share of a call that is neither the graph's own launch nor the caller's.
_PROGRAM = {"entered": 0.0, "before": 0.0, "after": 0.0, "graph_returned": 0.0}


def program_entered() -> None:
    _PROGRAM["entered"] = time.perf_counter()


def program_returned() -> None:
    if _PROGRAM["graph_returned"]:
        _PROGRAM["after"] += time.perf_counter() - _PROGRAM["graph_returned"]
        _PROGRAM["graph_returned"] = 0.0


class StepReplayError(RuntimeError):
    pass


_ADDRESS_OP = []


def _fixed_address(tensor: torch.Tensor) -> int:
    if not _ADDRESS_OP:
        # csrc/hpu/runtime registers hpu_fixed_address; DeepSeek's op module (its existing builds) dsv41_fixed_address.
        try:
            _ADDRESS_OP.append(torch.ops.custom_op.hpu_fixed_address)
        except AttributeError:
            _ADDRESS_OP.append(torch.ops.custom_op.dsv41_fixed_address)
    return int(_ADDRESS_OP[0](tensor))


def _addresses(values) -> dict[int, int]:
    """Device address -> index, for the contiguous HPU tensors among ``values``."""
    found: dict[int, int] = {}
    for index, value in enumerate(values):
        if isinstance(value, torch.Tensor) and value.device.type == "hpu" and value.numel() > 0 and value.is_contiguous():
            found.setdefault(_fixed_address(value), index)
    return found


def _storage_range(tensor: torch.Tensor) -> tuple[int, int]:
    base = _fixed_address(torch.as_strided(tensor, (1,), (1,), 0))
    return base, base + tensor.untyped_storage().nbytes()


def _holders(replays, moved, inputs) -> list:
    """For each moved binding, the graph inputs whose storage contains its address: (index, shape, stride, offset)."""
    found = []
    for launch, binding, _ in moved[:4]:
        address = replays[launch].bindings()[binding][1]
        for index, tensor in enumerate(inputs):
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "hpu" and tensor.numel() > 0:
                start, end = _storage_range(tensor)
                if start <= address < end:
                    found.append((launch, binding, index, tuple(tensor.shape), tensor.stride(), tensor.storage_offset()))
    return found


def _output_addresses(outputs: list) -> set[int]:
    """Where the graph's outputs are bound: a view's binding is its whole storage, at the storage's start."""
    found = set(_addresses(outputs))
    for value in outputs:
        if isinstance(value, torch.Tensor) and value.device.type == "hpu" and value.numel() > 0:
            found.add(_storage_range(value)[0])
    return found


def _per_sample(before: list, after: list) -> float:
    """Seconds a call on the device, from the timed launches between two readings: one sample a launch, summed."""
    total = 0.0
    for (samples_before, seconds_before), (samples_after, seconds_after) in zip(before, after):
        if samples_after > samples_before:
            total += (seconds_after - seconds_before) / (samples_after - samples_before)
    return total


def _flatten(value) -> list:
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _flatten(item)]
    return [value]


def _megabytes(values) -> float:
    return sum(v.numel() * v.element_size() for v in values if isinstance(v, torch.Tensor)) / 2**20


def _clone_tensors(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, (list, tuple)):
        cloned = [_clone_tensors(item) for item in value]
        return cloned if isinstance(value, list) else type(value)(cloned)
    return value


class GraphReplay:
    """One Dynamo graph function: through the bridge until recorded twice, then its launches made from Rust."""

    def __init__(self, name: str, original: Callable):
        self.name = name
        self.original = original
        self.recordings: list = []
        # The graph's recipe launches, in order (most graphs are one; an in-place write can be a launch of its own).
        self.replays: list = []
        # Per graph input: the (launch, binding) pairs at its address, and the tensor object bound there last. A live
        # tensor's storage does not move, so the same object means the same address; a new object is re-pointed.
        # Equal addresses in two recorded calls prove nothing - a fresh tensor can land where the last one was.
        self.input_bindings: list[tuple[int, list[tuple[int, int]]]] = []
        # Graph inputs on the card with no binding at their address: there is nothing to re-point, so a new object
        # there is refused - the recipe may read it at an address the mapping did not find.
        self.unbound_inputs: list[int] = []
        self.bound: list = []
        self.outputs = None
        self.calls = 0
        # A graph with no device work (views and metadata between graph breaks) launches nothing: nothing to replay.
        self.launchless = False
        # The timing window: its first call's wall time and the device seconds the launches had reached by then.
        self.window = (0, 0.0, 0.0)
        self.host_seconds = 0.0
        # Back-to-back calls only (a gap over ``_IDLE_GAP`` is time between requests, not a step's).
        self.last_call = 0.0
        self.busy_seconds = 0.0
        self.busy_calls = 0

    # Dynamo's transformed code calls this with its frame hook still active: without the disable, Dynamo compiles
    # this function's frames (the recorder calls, the clones) into graphs of their own.
    @torch.compiler.disable
    def __call__(self, *inputs):
        self.calls += 1
        if self.launchless:
            return self.original(*inputs)
        if self.replays:
            entered = time.perf_counter()
            if _PROGRAM["entered"]:
                _PROGRAM["before"] += entered - _PROGRAM["entered"]
                _PROGRAM["entered"] = 0.0
            bound = self.bound
            for index, bindings in self.input_bindings:
                tensor = inputs[index]
                if tensor is not bound[index]:
                    address = _fixed_address(tensor)
                    for launch, binding in bindings:
                        self.replays[launch].set_address(binding, address)
                    bound[index] = tensor
            for index in self.unbound_inputs:
                if inputs[index] is not bound[index]:
                    raise StepReplayError(
                        f"{self.name}: graph input {index} is a new tensor but no binding is at its address"
                    )
            for replay in self.replays:
                replay.launch()
            self._report()
            outputs = _clone_tensors(self.outputs)
            self.host_seconds += time.perf_counter() - entered
            _PROGRAM["graph_returned"] = time.perf_counter()
            return outputs
        from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay

        RecipeReplay.arm("")
        outputs = self.original(*inputs)
        launches = RecipeReplay.disarm()
        if launches == 0:
            self.launchless = True
            logger.info("DeepSeek-V4.1 Gaudi replay: %s launches nothing; it stays a plain call", self.name)
            return outputs
        self.recordings.append(([RecipeReplay.take(0, index) for index in range(launches)], inputs, outputs))
        if len(self.recordings) < _RECORDINGS_TO_BUILD:
            return outputs
        self._build()
        # The replay now owns these tensors as its output buffers; the caller gets its own copy.
        return _clone_tensors(self.outputs)

    def _report(self) -> None:
        """Every ``_REPORT_EVERY`` calls: device time a call (sampled; the in-graph host waits included) against wall time."""
        now = time.perf_counter()
        if self.last_call and now - self.last_call < _IDLE_GAP:
            self.busy_seconds += now - self.last_call
            self.busy_calls += 1
        self.last_call = now
        calls, started, device_before = self.window
        if calls == 0:
            self.window = (1, time.perf_counter(), self._device_times())
            return
        if calls < _REPORT_EVERY:
            self.window = (calls + 1, started, device_before)
            return
        now, device = time.perf_counter(), self._device_times()
        logger.info(
            "DeepSeek-V4.1 Gaudi replay timing: %s on the device %.2f ms a call, back to back every %.2f ms (%d calls); "
            "host: the replay %.2f ms a call, Dynamo before the graph %.2f ms and after it %.2f ms; "
            "launched on the bridge's compute stream: %s",
            self.name,
            _per_sample(device_before, device) * 1e3,
            self.busy_seconds * 1e3 / max(self.busy_calls, 1),
            calls,
            self.host_seconds * 1e3 / calls,
            _PROGRAM["before"] * 1e3 / calls,
            _PROGRAM["after"] * 1e3 / calls,
            [replay.on_compute_stream() for replay in self.replays],
        )
        self.window = (1, now, device)
        self.host_seconds = 0.0
        self.busy_seconds, self.busy_calls = 0.0, 0
        _PROGRAM["before"] = _PROGRAM["after"] = 0.0

    def _device_times(self) -> list:
        """Each launch's ``(samples, seconds)`` so far: one launch in 256 is timed (``replay.rs``)."""
        return [replay.device_time() for replay in self.replays]

    def _build(self) -> None:
        (first, first_inputs, _), (second, inputs, outputs) = self.recordings
        self.recordings = []
        names = [replay.recipe_name for replay in second]
        if [replay.recipe_name for replay in first] != names:
            raise StepReplayError(f"{self.name} launched different recipes in two calls: {len(first)} vs {len(names)}")
        input_addresses = _addresses(inputs)
        flat_outputs = _flatten(outputs)
        output_addresses = _output_addresses(flat_outputs)
        by_input: dict[int, list[tuple[int, int]]] = {}
        moved_elsewhere = []
        # A binding that is no input or output must be the recipe's own (a constant): one in two launches is an
        # intermediate the bridge allocates per call, and its address is not the replay's to keep.
        launches_at: dict[int, set[int]] = {}
        for launch, (a_replay, b_replay) in enumerate(zip(first, second)):
            for binding, (a, b) in enumerate(zip(a_replay.bindings(), b_replay.bindings())):
                if b[1] in input_addresses:
                    by_input.setdefault(input_addresses[b[1]], []).append((launch, binding))
                elif b[1] not in output_addresses:
                    launches_at.setdefault(b[1], set()).add(launch)
                    if a[1] != b[1]:
                        moved_elsewhere.append((launch, binding, b[0]))
        if moved_elsewhere:
            raise StepReplayError(
                f"{self.name}: bindings move and are no input or output: {moved_elsewhere[:4]}; "
                f"inputs whose storage holds them: {_holders(second, moved_elsewhere, inputs)}; "
                f"outputs whose storage holds them: {_holders(second, moved_elsewhere, flat_outputs)}"
            )
        shared = [address for address, launches in launches_at.items() if len(launches) > 1]
        if shared:
            raise StepReplayError(f"{self.name}: {len(shared)} intermediate buffers pass between its {len(names)} launches")
        unbound = []
        for index, tensor in enumerate(inputs):
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "hpu" and index not in by_input:
                if tensor.numel() > 0 and not tensor.is_contiguous():
                    raise StepReplayError(f"{self.name}: graph input {index} is not contiguous; it cannot be re-pointed")
                unbound.append(index)
        self.input_bindings = sorted(by_input.items())
        self.unbound_inputs = unbound
        self.bound = list(inputs)
        self.replays = second
        self.outputs = outputs
        logger.info(
            "DeepSeek-V4.1 Gaudi step replay bound: %s (%s), %d bindings, %d of %d graph inputs bound by address, "
            "%d unbound, %d outputs; held between calls: %.1f MB of per-call inputs, %.1f MB of outputs",
            self.name,
            ", ".join(name.rsplit("/", 1)[-1] for name in names),
            sum(len(replay.bindings()) for replay in second),
            len(self.input_bindings),
            len(inputs),
            len(unbound),
            len(flat_outputs),
            _megabytes(t for t, f in zip(inputs, first_inputs) if t is not f),
            _megabytes(flat_outputs),
        )


def replay_backend(name: str) -> Callable:
    """A ``torch.compile`` backend: each graph compiled by ``hpu_backend``, wrapped in a :class:`GraphReplay`."""
    hpu_backend = torch._dynamo.lookup_backend("hpu_backend")
    graphs = itertools.count()

    def backend(graph_module, example_inputs):
        return GraphReplay(f"{name}:graph{next(graphs)}", hpu_backend(graph_module, example_inputs))

    return backend


# Guards on a program's structure: no method overridden on an instance, no module hooks, the objects' types, which
# inputs alias. A serving process does not patch modules or register hooks after the load, and the replayed program's
# inputs are fixed tensors, so none of these can change while it runs.
_STRUCTURAL_GUARDS = frozenset(
    {"NOT_PRESENT_IN_GENERIC_DICT", "EMPTY_NN_MODULE_HOOKS_DICT", "TYPE_MATCH", "DUPLICATE_INPUT"}
)


def program_guard_filter(entries) -> list[bool]:
    """A ``guard_filter_fn`` for a replayed program: keeps the guards that choose a graph, drops the rest.

    Kept: values (``CONSTANT_MATCH`` - the search bucket, module flags - ``EQUALS_MATCH``, ``DICT_CONTAINS``, ids) and
    the tensor guards on everything but parameters. Dropped: the tensor guards on parameters - the replay is bound to
    their addresses - and the structural guards (``_STRUCTURAL_GUARDS``).
    """
    keep = [
        entry.guard_type not in _STRUCTURAL_GUARDS
        and not (entry.guard_type == "TENSOR_MATCH" and isinstance(entry.value, torch.nn.Parameter))
        for entry in entries
    ]
    logger.info("DeepSeek-V4.1 Gaudi replay guards: %d of %d kept", sum(keep), len(keep))
    return keep



# A step's intermediates are a few tens of MB (15 MB for the 40-layer 4-card step); more means a tensor that outlives
# the step was taken for one, which an owned copy would silently detach.
_MAX_OWNED_BYTES = 2 << 30

# The attention state's per-step completion handshake (``attention._compress`` publishes it, the layers reusing that
# cache read it in the same step): a saved program may bind one before this boot made it.
_STEP_HANDSHAKE = "._hpu_shared_state.main_completion."

# Recordings of one step variant before a program that never repeats is refused.
_PROGRAM_RECORDINGS = 8

# ``synTensorType``'s DATA_TENSOR (``synapse_common_types.h``): the only binding type whose address is device memory.
_DATA_TENSOR = 0

# How deep the per-step tensor walk goes into the step's arguments (``forward_batch`` and the objects it holds).
_PATH_DEPTH = 3


def _tensor_paths(value, path: tuple, depth: int, found: dict, seen: set) -> None:
    """Every card tensor reachable from ``value`` by attributes, items and indices, keyed by its path."""
    if isinstance(value, torch.Tensor):
        if value.device.type == "hpu" and value.numel() > 0:
            found.setdefault(path, value)
        return
    if depth == 0 or id(value) in seen or isinstance(value, (torch.nn.Module, str, bytes, int, float, bool, type)):
        return
    seen.add(id(value))
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _tensor_paths(item, path + (index,), depth - 1, found, seen)
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, (str, int)):
                _tensor_paths(item, path + (key,), depth - 1, found, seen)
    else:
        fields = getattr(value, "__dict__", None)
        if fields is None and hasattr(type(value), "__slots__"):
            fields = {name: getattr(value, name, None) for name in type(value).__slots__}
        for name, item in (fields or {}).items():
            _tensor_paths(item, path + (name,), depth - 1, found, seen)


def _resolve(root, path: tuple):
    value = root
    for step in path:
        value = value[step] if isinstance(step, int) or isinstance(value, dict) else getattr(value, step)
    return value


@contextlib.contextmanager
def gc_visible():
    """Every object the collector tracks, frozen ones included, visible to ``gc.get_objects``/``get_referrers``.

    The server freezes the collector after its warm-up request (``/freeze_gc``), before programs are recorded; frozen
    objects (the KV pools, the weights) are invisible to both calls, so a scan saw a cache only while some later view
    of it happened to be alive (a production warm-up failed 3 times on "not live" KV pools). The window is thawed
    with collection off and frozen again after."""
    import gc

    frozen = gc.get_freeze_count()
    enabled = gc.isenabled()
    if frozen:
        gc.disable()
        gc.unfreeze()
    try:
        yield
    finally:
        if frozen:
            gc.freeze()
            if enabled:
                gc.enable()


def _live_tensors() -> list[tuple[int, int, torch.Tensor]]:
    """``(start, end, tensor)`` of every card tensor alive now, by storage, sorted: the weights, caches and state a
    step leaves behind."""
    import gc

    found = {}
    with gc_visible():
        objects = gc.get_objects()
    for value in objects:
        try:
            # A dead weak proxy among the objects raises on any attribute access, isinstance's included.
            if not (isinstance(value, torch.Tensor) and value.device.type == "hpu" and value.numel() > 0):
                continue
            found.setdefault(_storage_range(value), value)
        except (ReferenceError, RuntimeError):
            continue
    del objects
    return sorted((start, end, tensor) for (start, end), tensor in found.items())


def _owner(tensors: list[tuple[int, int, torch.Tensor]], address: int) -> Optional[torch.Tensor]:
    """The tensor of ``tensors`` (as :func:`_live_tensors` returns them) whose storage holds ``address``."""
    import bisect

    position = bisect.bisect_right(tensors, (address, float("inf"))) - 1
    # Several storages can start below the address; the one that holds it is among the nearest.
    for start, end, tensor in reversed(tensors[max(0, position - 64) : position + 1]):
        if start <= address < end:
            return tensor
    return None


def _within(regions: list[tuple[int, int]], address: int) -> bool:
    """Whether ``address`` lies in one of ``regions`` (disjoint and sorted, as :func:`_regions` returns them)."""
    import bisect

    index = bisect.bisect_right(regions, (address, float("inf"))) - 1
    return index >= 0 and regions[index][0] <= address < regions[index][1]


def _own_workspace(program) -> torch.Tensor:
    """A workspace of the program's own: the bridge's is used by launches on other streams (the scheduler's, under
    overlap scheduling) and freed when it grows, neither ordered with the program's stream."""
    buffer = torch.empty(max(program.workspace_size(), 1), dtype=torch.uint8, device="hpu")
    program.set_workspace(_fixed_address(buffer))
    return buffer


def _exact_bytes(program, item: int, slot: int, kind: str, size: int, name: str) -> int:
    """A binding's exact bytes: a collective's as recorded, a launch's from its recipe (fails closed without one)."""
    if kind != "launch":
        return size
    try:
        return program.exact_bytes(item, slot)
    except RuntimeError as error:
        raise StepReplayError(f"{name}: item {item} binding {slot}: {error}") from error


def _fits_regions(regions: list[tuple[int, int]], address: int, size: int) -> bool:
    """Whether ``[address, address + size)`` lies inside one of ``regions`` (disjoint and sorted). A step output can be
    allocated where an intermediate of the same step was freed (a cast's FP32 result under its BF16 output)."""
    import bisect

    index = bisect.bisect_right(regions, (address, float("inf"))) - 1
    return index >= 0 and regions[index][0] <= address and address + max(size, 1) <= regions[index][1]


def _fits_live(tensors: list, names, address: int, size: int) -> bool:
    """Whether ``[address, address + size)`` lies inside one live tensor's storage, named or not. A per-step
    intermediate can start where a live tensor sits at build time (a handshake a Python step just made there) and run
    past it; bound to that tensor, the buffers placed after it overlap the binding (``synFailedSectionValidation``)."""
    from sglang.srt.hardware_backend.hpu.dsv4 import program_store

    end = address + max(size, 1)
    named = program_store.lookup(names, address)
    if named is not None:
        _, offset, storage = named
        return address - offset + storage >= end
    owner = _owner(tensors, address)
    return owner is not None and _storage_range(owner)[1] >= end


def _regions(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``(start, end)`` spans merged where they overlap."""
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


class ProgramReplay:
    """A multi-card step program, launched from Rust as one ``StepProgram``: its recipe launches, the collectives
    between them and its device copies, with no Python and no bridge between two of them.

    Recorded through Python twice per variant (the step's shapes and search bucket). Every address the program uses is
    then one of: a tensor reachable from the step's arguments (re-pointed each call by its path), a tensor of the
    program's outputs (held, written in place, returned as clones), a tensor still alive after the step at the same
    address in both recordings (weights, caches, state), or a per-step intermediate, which moves into a buffer the
    replay owns. Fails closed: a host copy inside the step, an intermediate of unknown size, or an argument path that
    cannot be resolved raises instead of replaying something that is not the step.
    """

    def __init__(
        self,
        name: str,
        program: Callable,
        key: Callable,
        model: torch.nn.Module,
        *,
        store: bool = True,
        report: Optional[Callable[[], str]] = None,
    ):
        """``store``: save bound programs and load them at the next boot (``program_store``, whose code identity
        covers only the DeepSeek sources, so other models pass False). ``report``: a line appended to the periodic
        timing log; DeepSeek's default is its routes dropped over capacity."""
        self.name = name
        self.program = program
        self.key = key
        self.model = model
        self.store = store
        self.report = report if report is not None else _route_drop_report
        self.variants: dict = {}

    @torch.compiler.disable
    def __call__(self, *args):
        return self._variant(args)(self.program, args)

    @torch.compiler.disable
    def prepare(self, *args) -> Callable[..., Any]:
        """``__call__`` in two halves: the arguments are bound now and the step launches when the returned function
        is called, so the binding is off the path between an input's arrival and the launch. Between the two, the
        arguments' tensors may change contents only. The launch takes ``host_copies``, ``(pinned host tensor, card
        tensor)`` pairs copied on the program's stream ahead of it. A variant still being recorded runs whole at the
        launch, after the copies."""
        return self._variant(args).prepare(self.program, args)

    def _variant(self, args) -> "_ProgramVariant":
        from sglang.srt.hardware_backend.hpu.dsv4 import program_store

        # Before any variant: the probe's collective needs every rank, and every rank is in this first step. Only a
        # stored program's load uses the handles.
        if self.store:
            program_store.handles()
        key = self.key(args)
        variant = self.variants.get(key)
        if variant is None:
            variant = self.variants[key] = _ProgramVariant(
                f"{self.name}{key}", self.model, store=self.store, report=self.report
            )
            logger.info("DeepSeek-V4.1 Gaudi program replay: variant %d, key tail %s", len(self.variants), key[2:])
        return variant


# Every variant of the process, for :func:`bindings_overlapping`.
_VARIANTS: "weakref.WeakSet" = weakref.WeakSet()


def bindings_overlapping(start: int, end: int) -> list[str]:
    """The bound step programs' device bindings and owned buffers that overlap ``[start, end)``: a diagnosis for memory
    found overwritten."""
    found = []
    world = torch.distributed.get_world_size()
    for variant in list(_VARIANTS):
        if variant.program is None:
            continue
        for item, slot, address, size, kind, tensor_type in variant.program.uses(world):
            if tensor_type == _DATA_TENSOR and address < end and address + max(size, 1) > start:
                found.append(f"{variant.name[:48]} item {item} slot {slot} {kind} {address:#x}+{size}")
        for index, buffer in enumerate(variant.arena):
            low, high = _storage_range(buffer)
            if low < end and high > start:
                found.append(f"{variant.name[:48]} owned buffer {index} {low:#x}-{high:#x}")
    return found[:16]


def _route_drop_report() -> str:
    from sglang.srt.hardware_backend.hpu.moe import route_drops

    dropped, layers = route_drops()
    return f"routes dropped over capacity since boot: {dropped} in {layers} layers"


class _ProgramVariant:
    def __init__(self, name: str, model: torch.nn.Module, *, store: bool, report: Callable[[], str]):
        _VARIANTS.add(self)
        self.name = name
        self.model = model
        self.store = store
        self.report = report
        self.recordings: list = []
        self.program = None
        self.inputs: list = []  # (path, offset, [(item, slot)])
        self.bound: dict = {}
        self.arena: list = []
        # The long-lived tensors the program binds by address: held, so their memory is never handed out again while
        # the program writes it, and checked against their names (``_check_held``).
        self.held: dict = {}
        # What each binding is (``_save``'s roles), for a launch failure's report; None when not known.
        self.roles: Optional[list] = None
        self.outputs = None
        self.calls = 0
        self.host_seconds = 0.0
        # Host seconds between one replayed call's return and the next call, and that return.
        self.outside_seconds = 0.0
        self.last_return = None
        self.load_tried = False
        # Whether the program holds host copies from the last launch (``_launch_bound``).
        self.host_copies = False

    def prepare(self, program, args) -> Callable[..., Any]:
        if self.program is None:

            def record(host_copies=()):
                for source, target in host_copies:
                    target.copy_(source)
                return self(program, args)

            return record
        self._bind(args)
        return self._launch_bound

    def __call__(self, program, args):
        if self.program is None and not self.load_tried:
            self.load_tried = True
            if self.store:
                self._load()
        if self.program is not None:
            self._bind(args)
            return self._launch_bound()
        self.calls += 1
        return self._record(program, args)

    def _launch_bound(self, host_copies=()):
        """``host_copies``: ``(pinned host tensor, card tensor)`` pairs copied on the program's stream ahead of it."""
        self.calls += 1
        started = time.perf_counter()
        if self.last_return is not None:
            self.outside_seconds += started - self.last_return
        copies = []
        for source, target in host_copies:
            if (
                source.nbytes != target.nbytes or source.device.type != "cpu" or target.device.type != "hpu"
                or not target.is_contiguous() or not source.is_contiguous()
            ):
                raise StepReplayError(f"{self.name}: a host copy of {source.nbytes} bytes into {target.nbytes}")
            # A card tensor's data_ptr is not its device address.
            copies.append((source.data_ptr(), _fixed_address(target), source.nbytes))
        if copies or self.host_copies:
            self.program.set_host_copies(copies)
            self.host_copies = bool(copies)
        try:
            self.program.launch()
        except RuntimeError as error:
            raise StepReplayError(f"{self.name}: {error}; roles: {self._roles_of(str(error))}") from error
        self.last_return = time.perf_counter()
        self.host_seconds += self.last_return - started
        if self.calls % _REPORT_EVERY == 0:
            self._check_held()
            samples, seconds = self.program.device_time()
            join, fence, launch = self.program.take_host_split()
            logger.info(
                "Gaudi program replay %s: host %.2f ms a call (join %.2f, fence %.2f, launch %.2f; "
                "between calls %.2f), device %.2f ms (%d samples); %s",
                self.name, self.host_seconds * 1e3 / _REPORT_EVERY, join * 1e3 / _REPORT_EVERY,
                fence * 1e3 / _REPORT_EVERY, launch * 1e3 / _REPORT_EVERY,
                self.outside_seconds * 1e3 / max(_REPORT_EVERY - 1, 1), seconds * 1e3 / max(samples, 1), samples,
                self.report(),
            )
            self.host_seconds = 0.0
            self.outside_seconds = 0.0
        return _clone_tensors(self.outputs)

    def _record(self, program, args):
        from sglang.srt.hardware_backend.hpu._native_moe import RecipeReplay, StepProgram

        paths: dict = {}
        _tensor_paths(args, (), _PATH_DEPTH, paths, set())
        spans = {path: _storage_range(tensor) for path, tensor in paths.items()}
        RecipeReplay.arm("")
        outputs = program(*args)
        RecipeReplay.disarm()
        recorded = StepProgram.take(0)
        self.recordings.append((recorded, spans, outputs))
        logger.info("DeepSeek-V4.1 Gaudi program replay: recording %d of a variant, key tail %s",
                    len(self.recordings), self.name[-80:])
        if len(self.recordings) < _RECORDINGS_TO_BUILD:
            return outputs
        first, second = self.recordings[-2][0].signature(), self.recordings[-1][0].signature()
        if first != second:
            # A step's first calls still do one-time work (first launches of its graphs); the program is the sequence
            # two consecutive steps agree on.
            if len(self.recordings) >= _PROGRAM_RECORDINGS:
                at = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))
                names = self.recordings[-1][0].names()
                self._dump_difference(first, second)
                raise StepReplayError(
                    f"{self.name}: {len(self.recordings)} recordings never repeated: {len(first)} vs {len(second)} "
                    f"items, first difference at {at} ({names[at] if at < len(names) else 'end'}): "
                    f"{first[at - 2 : at + 3]} vs {second[at - 2 : at + 3]}"
                )
            return outputs
        self.recordings = self.recordings[-2:]
        self._build()
        return _clone_tensors(self.outputs)

    def _dump_difference(self, first, second) -> None:
        """Every item of the last recording, marking those whose recipe changed, with their bindings, to a file."""
        import os

        program = self.recordings[-1][0]
        uses: dict = {}
        for use in program.uses(torch.distributed.get_world_size()):
            uses.setdefault(use[0], []).append(use)
        path = f"/tmp/dsv41_program_difference_{os.getpid()}.txt"
        with open(path, "w") as handle:
            for index, (name, a, b) in enumerate(zip(program.names(), first, second)):
                mark = "CHANGED" if a != b else ""
                bindings = [(slot, hex(address), size, kind, tensor_type) for _, slot, address, size, kind, tensor_type in uses.get(index, [])]
                handle.write(f"{index} {mark} {name} {b} {bindings}\n")
        logger.info("DeepSeek-V4.1 Gaudi program replay: the recordings' difference is in %s", path)

    def _build(self) -> None:
        (first, first_spans, _), (second, spans, outputs) = self.recordings
        self.recordings = []
        world = torch.distributed.get_world_size()
        first_uses, uses = first.uses(world), second.uses(world)
        flat_outputs = [value for value in _flatten(outputs) if isinstance(value, torch.Tensor)]
        output_ranges = _regions([_storage_range(value) for value in flat_outputs if value.device.type == "hpu"])
        from sglang.srt.hardware_backend.hpu.dsv4 import program_store

        # Live: what the garbage collector holds and every tensor with a stable name. The collector's scan alone missed
        # a layer's expert planes now and then (a 540 MB "intermediate" a binding).
        names = program_store.name_index(self.model)
        live_tensors = _live_tensors()
        live = _regions([(start, end) for start, end, _ in live_tensors] + [(start, end) for start, end, _ in names[1]])
        named_tensors = program_store.named_tensors(self.model)
        inputs: dict = {}
        intermediates: list = []
        # What every address is, for a later boot (program_store): None once one has no stable name.
        roles: Optional[list] = []
        unnamed: set = set()
        output_starts = [_storage_range(value)[0] if value.device.type == "hpu" else -1 for value in flat_outputs]
        section_offsets = {(item, slot): offset for item, slot, offset in second.section_offsets()}
        for (item, slot, address, size, kind, tensor_type), first_use in zip(uses, first_uses):
            first_address = first_use[2]
            if address == 0:
                continue
            if tensor_type != _DATA_TENSOR:
                # A shape or host-to-device tensor: not device memory; replayed as recorded, so it must not move.
                if address != first_address:
                    raise StepReplayError(
                        f"{self.name}: item {item} binding {slot} (synTensorType {tensor_type}) moved between recordings"
                    )
                roles = None
                continue
            path = next((p for p, (start, end) in spans.items() if start <= address < end), None)
            if path is not None:
                inputs.setdefault((path, address - spans[path][0]), []).append((item, slot))
                if roles is not None:
                    roles.append([item, slot, "arg", list(path), address - spans[path][0]])
            elif _within(output_ranges, address) and _fits_regions(
                output_ranges, address, _exact_bytes(second, item, slot, kind, size, self.name)
            ):
                if roles is not None:
                    index = max(
                        (i for i, start in enumerate(output_starts) if 0 <= start <= address), key=lambda i: output_starts[i]
                    )
                    roles.append([item, slot, "out", index, address - output_starts[index]])
            elif address == first_address and _within(live, address) and _fits_live(
                live_tensors, names, address, _exact_bytes(second, item, slot, kind, size, self.name)
            ):
                named = program_store.lookup(names, address)
                if named is None:
                    unnamed.add(address)
                    owner = _owner(live_tensors, address)
                    self.held[f"unnamed {hex(address)}"] = owner
                else:
                    self.held[named[0]] = named_tensors[named[0]]
                    if roles is not None:
                        roles.append([item, slot, "named", *named])
            else:
                if size <= 0:
                    raise StepReplayError(f"{self.name}: intermediate at item {item} slot {slot} ({kind}) has no size")
                # A launch binding's size is an upper bound (program.rs ``binding_bytes``); a collective's is exact.
                intermediates.append((address, size, item, slot, first_address))
        # Intermediates move into buffers the replay owns: each overlapping group of spans is one buffer. A span starts
        # at its recipe section's start: Synapse validates the section there, and a buffer of the replay's own placed
        # inside those bytes failed the launch (synStatus 30, an input 80 KiB into its section on the step's output).
        regions = _regions([
            (address - section_offsets.get((item, slot), 0), address + size)
            for address, size, item, slot, _ in intermediates
        ])
        total = sum(end - start for start, end in regions)
        if total > _MAX_OWNED_BYTES:
            names = second.names()
            largest = sorted(intermediates, key=lambda entry: -entry[1])[:6]
            raise StepReplayError(
                f"{self.name}: {len(intermediates)} intermediates would take {total / 2**30:.1f} GiB; largest: "
                + ", ".join(
                    f"{size / 2**20:.0f} MiB at {hex(address)} ({names[item]} slot {slot}; first recording "
                    f"{'same address' if first == address else hex(first)}, "
                    f"{'live' if _within(live, address) else 'not live'})"
                    for address, size, item, slot, first in largest
                )
            )
        remap = []
        for start, end in regions:
            buffer = torch.empty(end - start, dtype=torch.uint8, device="hpu")
            self.arena.append(buffer)
            remap.append((start, end, _fixed_address(buffer)))
        for address, _, item, slot, _ in intermediates:
            region, (start, _, base) = next((i, r) for i, r in enumerate(remap) if r[0] <= address < r[1])
            second.set_address(item, slot, base + address - start)
            if roles is not None:
                roles.append([item, slot, "arena", region, address - start])
        self.inputs = [(path, offset, sites) for (path, offset), sites in inputs.items()]
        self.arena.append(_own_workspace(second))
        self.program = second
        self.outputs = outputs
        if unnamed and roles is not None:
            described = {program_store.describe(address) for address in sorted(unnamed)[:32]}
            logger.info("DeepSeek-V4.1 Gaudi program replay %s: %d addresses have no stable name, not saved: %s",
                        self.name, len(unnamed), sorted(described)[:8])
            roles = None
        self.roles = roles
        if roles is not None and self.store:
            self._save(roles, [end - start for start, end, _ in remap], outputs)
        launches, collectives, copies = second.counts()
        logger.info(
            "DeepSeek-V4.1 Gaudi program replay bound: %s, %d launches, %d collectives, %d copies; %d argument tensors "
            "re-pointed each call, %d intermediates in %d owned buffers (%.1f MB)",
            self.name, launches, collectives, copies, len(self.inputs), len(intermediates), len(self.arena),
            sum(buffer.numel() for buffer in self.arena) / 2**20,
        )

    def _save(self, roles: list, arena: list, outputs) -> None:
        from sglang.srt.hardware_backend.hpu.dsv4 import program_store

        directory = program_store.variant_dir(self.name)
        if directory is None:
            return
        try:
            program_store.save(directory, self.program, {
                "name": self.name, "roles": roles, "arena": arena, "outputs": program_store.output_spec(outputs),
            })
        except (OSError, RuntimeError, TypeError) as error:
            logger.warning("DeepSeek-V4.1 Gaudi program replay %s: not saved: %s", self.name, error)
            return
        logger.info("DeepSeek-V4.1 Gaudi program replay %s: saved to %s", self.name, directory)

    def _load(self) -> None:
        """The variant's program from an earlier boot (``program_store``), bound to this process's tensors."""
        from sglang.srt.hardware_backend.hpu._native_moe import StepProgram
        from sglang.srt.hardware_backend.hpu.dsv4 import program_store

        directory = program_store.variant_dir(self.name)
        manifest = program_store.read(directory) if directory is not None else None
        if manifest is None:
            return
        try:
            stream, comm = program_store.handles()
            loaded = StepProgram.load(0, str(directory), json.dumps(manifest["program"]), stream, comm)
            names = program_store.named_tensors(self.model)
            arena = [torch.empty(size, dtype=torch.uint8, device="hpu") for size in manifest["arena"]]
            held: dict = {}
            arena_bases = [_fixed_address(buffer) for buffer in arena]
            outputs = program_store.build_outputs(manifest["outputs"])
            output_bases = [_storage_range(value)[0] for value in program_store.flatten_outputs(outputs)]
            inputs: dict = {}
            for item, slot, role, where, offset, *size in manifest["roles"]:
                if role == "arg":
                    inputs.setdefault((tuple(where), offset), []).append((item, slot))
                    continue
                if role == "out":
                    address = output_bases[where] + offset
                elif role == "arena":
                    address = arena_bases[where] + offset
                elif where not in names and _STEP_HANDSHAKE in where:
                    # A completion the owning layer publishes and the reusing layers read within the same step, made
                    # lazily on a first step: before it exists, a buffer of its size serves (the step writes it first).
                    buffer = torch.empty(size[0], dtype=torch.uint8, device="hpu")
                    names[where] = buffer
                    arena.append(buffer)
                    address = _fixed_address(buffer) + offset
                else:
                    start, end = _storage_range(names[where])
                    if end - start != size[0]:
                        raise ValueError(f"{where} is {end - start} bytes here, {size[0]} when saved")
                    address = start + offset
                    held[where] = names[where]
                loaded.set_address(item, slot, address)
        except (KeyError, IndexError, RuntimeError, ValueError) as error:
            logger.warning("DeepSeek-V4.1 Gaudi program replay %s: the saved program at %s does not load (%s); "
                           "recording it", self.name, directory, error)
            return
        self.inputs = [(path, offset, sites) for (path, offset), sites in inputs.items()]
        arena.append(_own_workspace(loaded))
        self.roles = manifest["roles"]
        self.arena = arena
        self.held = held
        self.outputs = outputs
        self.program = loaded
        launches, collectives, copies = loaded.counts()
        logger.info("DeepSeek-V4.1 Gaudi program replay %s: loaded from %s, %d launches, %d collectives",
                    self.name, directory, launches, collectives)

    def _roles_of(self, error: str) -> list:
        """The roles of the bindings of the item a launch error names (``item N (...)``)."""
        import re

        found = re.match(r"item (\d+) ", error)
        if found is None or self.roles is None:
            return []
        item = int(found.group(1))
        return [role[1:] for role in self.roles if role[0] == item]

    def _check_held(self) -> None:
        """Fail closed when a named tensor the program binds was replaced: the program would read and write the old
        one, which ``held`` keeps alive, while the model has moved on to the new one. A step handshake is exempt: a
        step run through Python publishes a new one each time, and the program writes its own before reading it."""
        from sglang.srt.hardware_backend.hpu.dsv4 import program_store

        current = program_store.named_tensors(self.model)
        replaced = [
            name for name, tensor in self.held.items()
            if not name.startswith("unnamed ") and _STEP_HANDSHAKE not in name and (
                name not in current or _storage_range(current[name]) != _storage_range(tensor)
            )
        ]
        if replaced:
            raise StepReplayError(f"{self.name}: bound tensors replaced since the program was built: {replaced[:8]}")

    def _bind(self, args) -> None:
        for path, offset, sites in self.inputs:
            try:
                tensor = _resolve(args, path)
            except (AttributeError, IndexError, KeyError, TypeError) as error:
                raise StepReplayError(f"{self.name}: argument path {path} is gone: {error}") from error
            if self.bound.get(path) is tensor:
                continue
            address = _storage_range(tensor)[0] + offset
            for item, slot in sites:
                self.program.set_address(item, slot, address)
            self.bound[path] = tensor
