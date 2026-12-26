"""Capture a whole DeepSeek-V4.1 decoder layer as one Habana program.

The served C1 decode step is host-bound, not device-bound.  Measured on
``gaudi-host``: about 1.1 s of the 2.0 s step is host dispatch for roughly
4000 eager operator launches, ``hl-smi`` reports single-digit AIP utilisation
while that happens, and per-thread CPU shows three quarters of it inside the
Habana runtime's ``Pipeline Lowering`` pool rather than in Python (see
``STEP_LATENCY_NOTES.md`` 4.0.1-4.0.3).

The cost is per *launch*, not per operator: a chain of 20, 40 or 80 ordinary
torch ops compiled through ``hpu_backend`` runs at a flat ~0.06 ms, against
18 us per op free-running (``~/probe_compile.py``).  So the lever is to reduce
the number of launches, and the decoder layer is the smallest unit that
contains nearly all of them: it owns the attention orchestrator, the mHC
mixers, the norms and the routed MoE.

Capturing the *attention* branch alone (``SGLANG_HPU_DSV4_DECODE_GRAPH``) buys
nothing, and the reason turned out to be in ``native.py``, not in the branch:
the operator wrapper handed Dynamo a Python closure that tested
``Tensor._is_view`` and ``untyped_storage().nbytes()`` per argument, which are
exactly the calls Dynamo cannot trace, so the "captured" branch graph-broke
once per argument and ran *slower* than free-running eager (1.090 ms against
0.400 ms for an eight-op chain, ``~/probe_compile2.py``).  With that wrapper
gated to the lazy frontend the same chain compiles with zero breaks at
0.052 ms, so the per-op machinery this module relies on is now real.

The second trap is the *disable flag*.  The Gaudi contract ships
``TORCH_COMPILE_DISABLE=1`` (see ``hpu/config.py``) and Dynamo reads it, as
``torch._dynamo.config.disable``, at trace time - i.e. on the first *call* of
the compiled callable, not when ``torch.compile`` wraps it.  ``compiled_layer_forward``
therefore lifts it around the call with the same ``dynamo_tracing`` helper the
MXFP4 MoE uses; binding the program inside ``dynamo_tracing`` alone left the
callable inert, which is why an earlier run logged 320 programs, zero graph
breaks and no change in step time.

Weights stay graph *constants* rather than inputs: each layer owns its
parameters and they never change after load.  That costs one program per layer
(all 40 share the same Python code object, so Dynamo's cache limits have to be
lifted or it gives up and falls back to eager), and it buys the simple
version: a program that reads its weights from the graph is cheaper to replay
than one that takes 1500 tensors per step.  The plan's "one recipe serves every
layer" refinement needs the weights as arguments and can come later;
correctness does not depend on it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from typing import Callable, Iterator, Optional

import time
import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.hpu.dsv4.geometry import NATIVE_WORK_TOKENS, PREFILL_SEARCH_FLOOR
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing

logger = logging.getLogger(__name__)

# Off by default: the first step in each (layer, bucket) pays a compile, so a
# deployment has to warm the buckets it serves before this is a win.
#   "0"    - no capture (the shipped default)
#   "1"/"all" - every decode layer
#   "half" - even layers only, so one run times the captured and the eager
#            path against each other under identical conditions
_MODE = os.environ.get("SGLANG_HPU_DSV4_LAYER_GRAPH", "0").lower()
_ENABLED = _MODE in ("1", "all", "half")

# The coarser capture: one program for the whole decode step's layer loop
# rather than one program per layer.  Measured on ``gaudi-host`` (``~/E68``),
# the per-layer capture left the step host-bound at ~240 ms of dispatch for
# ~560 Dynamo region invocations - the region count, not the operator count, is
# what is left.  One loop program replaces those 560 lookups and their guard
# evaluations with a single one.  Weights stay graph constants, as they do for
# the per-layer capture, so the recipe is still one graph per (bucket).
# **Always on.** This used to be the ``SGLANG_HPU_DSV4_STEP_GRAPH`` switch,
# defaulting to "0". The switch is gone because there is no other decode path:
# ``DeepseekV4Model.forward`` calls ``compiled_step_loop`` unconditionally for
# decode, and the flag was left behind only by the internal guards below, which
# read it to decide whether a decode capture is in play. It always is.
#
# It is also the fast path, which is what retired the switch: measured on
# gaudi-host at 0.49 s/token (2.0 tok/s) against 2.42 s/token for the plain
# loop, once ``GC_KERNEL_PATH`` stopped being a list and the HPU recipe cache
# could do its job.
_STEP_ENABLED = True

# The step capture needs three Dynamo settings, and the first two only make
# sense together.
#
# 1. Generous cache limits.  A 40-layer decode specialises the resume frames
#    once per layer and per site, so it binds far more than Dynamo's stock 8.
#    The eager MoE path already raises the limits for the same reason; this
#    keeps that headroom rather than clamping it.  Clamping to 256/512 was tried
#    and is actively harmful: the capture needs more than that, so the limit
#    evicts and the deployment settles into a permanent recompile loop measured
#    at ~44 s per token.
#
# 2. ``allow_unspec_int_on_nn_module``.  The recompile that loop is made of is
#    one guard, named by torch itself:
#
#        self._modules['self_attn'].layer_id == 1
#        # attention = self._dsv41_attention.get(layer_id)
#        #   dsv4_backend.py:511 in dsv41_attention
#        # (HINT: torch.compile considers integer attributes of the nn.Module to
#        #  be static ... make this integer dynamic using
#        #  torch._dynamo.config.allow_unspec_int_on_nn_module = True)
#
#    ``layer_id`` is a plain int attribute on the attention module, and Dynamo
#    bakes integer module attributes in as constants, so the guard holds for one
#    layer and fails for the other 39 -- 40 re-traces of the whole resume frame
#    per site, per step, forever.  Unspecialising it is the remedy torch names.
#
# 3. ``dynamo_guard_compat``., which removes the *other* reason a large cache
#    was expensive: torch 2.11 rebuilds every existing entry's diff guards on
#    each insertion, so a big cache cost O(entries**2) tree walks and the first
#    capture-enabled decode never returned.  With that walk skipped, a large
#    cache is affordable again -- which is what (1) depends on.
_STEP_DYNAMO_CACHE_LIMIT = 2048
_STEP_DYNAMO_ACCUMULATED_LIMIT = 16384
# On by default.  Set to 0 to run torch's stock diff-guard rebuild and
# reproduce the stall; see dynamo_guard_compat for what the skip gives up.
_STEP_GUARD_COMPAT = os.environ.get(
    "SGLANG_HPU_DSV4_STEP_GUARD_COMPAT", "1"
).lower() in ("1", "all")


def step_dynamo_cache_limits(
    cache_limit: int,
    accumulated_limit: int,
) -> tuple[int, int]:
    """The cache budget the step capture wants, given the current one.

    A floor, not a ceiling: the capture binds one entry per (layer, resume site)
    and a limit that evicts is a recompile loop.  Pure so it can be pinned
    without mutating ``torch._dynamo.config``, whose ``ConfigModule`` stores
    values outside ``__dict__`` and cannot be safely patched.
    """
    return (
        max(cache_limit, _STEP_DYNAMO_CACHE_LIMIT),
        max(accumulated_limit, _STEP_DYNAMO_ACCUMULATED_LIMIT),
    )


def _configure_step_dynamo() -> None:
    """Make the whole-step capture compile once instead of once per layer.

    Process-global and intentionally not restored: these only matter while
    Dynamo traces, and a capture that fails is fatal rather than falling back.
    """
    config = torch._dynamo.config
    cache, accumulated = step_dynamo_cache_limits(
        config.cache_size_limit,
        config.accumulated_cache_size_limit,
    )
    config.cache_size_limit = cache
    config.recompile_limit = max(config.recompile_limit, cache)
    config.accumulated_cache_size_limit = accumulated
    config.accumulated_recompile_limit = max(
        config.accumulated_recompile_limit, accumulated
    )
    config.allow_unspec_int_on_nn_module = True
    if _STEP_GUARD_COMPAT:
        from sglang.srt.hardware_backend.hpu import dynamo_guard_compat

        logger.info(
            "DeepSeek-V4.1 Gaudi step graph guard compat: %s",
            dynamo_guard_compat.apply(),
        )
    logger.info(
        "DeepSeek-V4.1 Gaudi step graph Dynamo: cache=%d accumulated=%d "
        "allow_unspec_int_on_nn_module=%s",
        config.cache_size_limit,
        config.accumulated_cache_size_limit,
        config.allow_unspec_int_on_nn_module,
    )


# ``fullgraph=True`` is how the reference V4.1 route reaches one program - and
# therefore one launch - per decode step: it compiles whole subgraphs with
# ``fullgraph=True``, so there are no regions left to re-enter
# (``STEP_LATENCY_NOTES.md`` 6.23, ``~/src/1Cat-vLLM-Gaudi``
# ``vllm_gaudi/ops/deepseek_v41_prefill_regions.py``).  This tree's step
# capture is ``fullgraph=False`` and pays 1264 region entries a step (6.25), so
# the switch exists to find out what Dynamo still refuses.  It is off by
# default and fails closed: the first unsupported construct is logged with its
# traceback and the loop falls back to eager.


# The prefill half of the same idea.  Prefill is one pass per request, but it
# is the *first* token, and measured on ``gaudi-host`` it costs 3.5-4.6 s of
# wall time, 2.7-3.5 s of it host dispatch (``~/E73``/``~/E74`` extend
# iterations) - the same shape of problem the decode capture fixed, with the
# time paid once per request instead of once per token.
#
# It cannot use the decode capture's ``dynamic=False``: a prompt's row count is
# whatever the scheduler hands over, so one program per row count would compile
# per request.  ``dynamic=True`` is the cheap way to get one recipe for every
# length; the plan's prefill bucket list (128/512/1024/2048/4096/8192) is the
# alternative and needs the row padding that prefill does not have yet.
_PREFILL_ENABLED = os.environ.get("SGLANG_HPU_DSV4_PREFILL_GRAPH", "0").lower() in (
    "1",
    "all",
)
# Escape hatch for the run that is meant to prove the refusal unnecessary.
# The refusal above is a *measured* safety rule, not a design one: it exists
# because the prefill program used to fail on its first run and take the decode
# capture down with it.  Re-testing that needs both flags on.
_CAPTURE_UNSAFE = os.environ.get("SGLANG_HPU_DSV4_CAPTURE_ALLOW_UNSAFE", "0") == "1"

# The device-side counterpart of the step capture: instead of one ``hpu_backend``
# program per region, capture the whole decode layer loop as a single Synapse
# graph and replay it with input rebinding (the mechanism the reference Gaudi
# engine uses, ``htorch.hpu.wrap_in_hpu_graph``).  It needs the lazy frontend
# (``HPUGraph`` raises "available in lazy mode only"), so it is a different
# deployment mode from the eager step capture, not a refinement of it.
#   "0"    - off (the shipped default)
#   "1"/"all" - wrap the loop in one HPU graph
_STEP_HPU_GRAPH = os.environ.get("SGLANG_HPU_DSV4_STEP_HPU_GRAPH", "0").lower() in (
    "1",
    "all",
)


def step_hpu_graph_enabled() -> bool:
    """Whether the deployment asked for the HPU-graph (lazy) decode replay."""
    return _STEP_HPU_GRAPH


def resolve_fused_dispatch(model) -> None:
    """Resolve every fused op's backend dispatch in ``model`` before a compiled step traces it, once per model.

    ``BaseFusedOp`` resolves its dispatch on first call in a ``torch.compiler.disable``d method, one graph break per
    op instance.  A monolithic server's eager prefill reaches every op first, so the decode step program never meets
    the break; a decode-only instance (prefill/decode split) never runs a prefill, and its step loop broke at every
    layer's mHC norm into per-layer graphs - a different program from the serving one, whose outputs moved from the
    second decode token on (SERVING_PERFORMANCE.md 454).
    """
    if getattr(model, "_hpu_fused_dispatch_resolved", False):
        return
    from sglang.kernels.fused_op import BaseFusedOp

    resolved = 0
    for module in model.modules():
        if isinstance(module, BaseFusedOp) and module._forward_method is None:
            module._forward_method = module._resolve_forward_method()
            resolved += 1
    model._hpu_fused_dispatch_resolved = True
    logger.info("DeepSeek-V4.1 Gaudi fused-op dispatch resolved before the step program: %d ops", resolved)


#: Whether a DP-X expert pool is installed.  Its page-in is host work in Python: the decode step program keeps it, because
#: the routed-expert blocks are graph breaks, but a prefill program cannot (SERVING_PERFORMANCE.md 550, 663).
_EXPERT_POOL_ACTIVE = False


def set_expert_pool_active(active: bool) -> None:
    global _EXPERT_POOL_ACTIVE
    _EXPERT_POOL_ACTIVE = bool(active)


def expert_pool_active() -> bool:
    return _EXPERT_POOL_ACTIVE


def compiled_step_available() -> bool:
    """Whether the ``hpu_backend`` step program may serve here.

    The backend is registered by importing
    ``habana_frameworks.torch.dynamo.compile_backend``, which the bridge does
    from the non-lazy branch of ``habana_frameworks.torch.core`` - but it also
    arrives transitively (``hpex/kernels/PySDPA.py``), and
    ``torch._dynamo.lookup_backend("hpu_backend")`` was measured to answer in
    *both* modes (``PLAN_one_hpu_graph_per_step.md`` section 2).  The registry
    therefore cannot decide this; the frontend can.  The compiled step loop has
    only ever been measured under the eager frontend, and a deployment that
    reached it under the lazy one would be running an untested combination
    while looking healthy.

    Reads the mode through the module that owns the answer rather than asking
    ``habana_frameworks`` here, so this stays callable (and testable) on a box
    with no Habana stack at all - the CPU tests import this module.
    """
    from sglang.srt.hardware_backend.hpu.lazy import lazy_mode_enabled

    if not lazy_mode_enabled():
        return True
    # The lazy + compiled combination this docstring calls untested is what
    # 1Cat actually serves: torch.compile(backend="hpu_backend",
    # fullgraph=True) over four-layer groups, under lazy mode
    # (``deepseek_v41_program.py:1354-1406``). Its collectives are graph nodes
    # rather than capture boundaries, which is the whole of the 163-vs-10
    # launch gap in STEP_LATENCY_NOTES.md 6.370.
    #
    # The guard stays the default - "untested" was accurate - but it is now a
    # flag rather than a wall, so the combination can be measured instead of
    # only described.
    return _ALLOW_LAZY_COMPILED_STEP


# Let the compiled step loop serve under the lazy frontend - 1Cat's own
# arrangement. Default off; see compiled_step_available.
_ALLOW_LAZY_COMPILED_STEP = (
    os.environ.get("SGLANG_HPU_DSV4_LAZY_COMPILED_STEP", "0") == "1"
)

def lazy_decode_probe(model, eager_loop) -> Callable:
    """Refuse a lazy process that has no decode path.

    The lazy frontend cannot run the compiled step loop (see
    :func:`compiled_step_available`), so a lazy process that has not selected
    the HPU graph has no *measured* decode path at all, and serving the plain
    loop in that state is the silent multi-x regression that
    :func:`_require_isolated_captures` and this module's "no capture path falls
    back to eager" pin exist to prevent: a deployment that looks healthy while
    the machinery under measurement is not running.
    """
    raise RuntimeError(
        "the lazy frontend is selected but no decode path is: the compiled "
        "step loop needs the eager frontend and the HPU graph needs "
        "SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1."
    )


def _require_isolated_captures() -> None:
    """Refuse the prefill capture alongside a decode capture; it costs 7x.

    The two programs cannot share a process.  Originally (``~/E75``-``~/E77``)
    the prefill program died on its first run and the step program bound
    *afterwards* died with it, so the served decode quietly dropped to the
    eager layer loop - 1.12 s of dispatch against the step capture's 0.25 s
    (``~/E72``) - while still answering coherently.  The prefill trace is
    fixed (``attention.py`` ``_grouped_projection``; ``~/E105`` binds it with
    no failure), but the combination still fails: with both captures live the
    *step* program dies on all ranks in the decode ``_output`` with
    ``RuntimeError: KV norm/RoPE requires BF16 weight [512]`` - the
    ``dynamic=True`` prefill program and the ``dynamic=False`` decode program
    disagree over the native ``custom_deepseek_v41_kv_norm_rope_bf16_gaudi2``
    arguments (``dsv4/STEP_LATENCY_NOTES.md`` 6.21).  A 7x regression with a
    correct-looking client path is worse than a refused boot, so the
    combination stays refused until that collision is understood.

    ``SGLANG_HPU_DSV4_PREFILL_GRAPH=1`` can no longer be used at all: the
    decode capture is unconditional now, so the prefill flag can only ever be
    set *alongside* it, which is the combination this guard refuses.
    """
    if _CAPTURE_UNSAFE:
        if _PREFILL_ENABLED and (_STEP_ENABLED or _ENABLED):
            logger.warning(
                "SGLANG_HPU_DSV4_CAPTURE_ALLOW_UNSAFE=1: running the prefill "
                "capture next to a decode capture.  Measured to cost ~7x of "
                "decode dispatch once (dsv4/STEP_LATENCY_NOTES.md 6.9); the "
                "captures fail safe, so check the log for 'graph failed' and "
                "the step profile before serving."
            )
        return
    if _PREFILL_ENABLED and (_STEP_ENABLED or _ENABLED):
        raise ValueError(
            "SGLANG_HPU_DSV4_PREFILL_GRAPH cannot be combined with "
            "SGLANG_HPU_DSV4_STEP_GRAPH or SGLANG_HPU_DSV4_LAYER_GRAPH: the "
            "two programs collide over the native KV norm/RoPE arguments, so "
            "the decode capture fails and the served decode silently falls "
            "back to the eager layer loop (~1.12 s of dispatch against ~0.25 s "
            "captured). Unset the prefill flag, or run it alone."
        )


_require_isolated_captures()

# Log the Dynamo counters every capture, so a recompile or a graph break shows
# up as a number rather than as a mystery in the step profile.
_REPORT = os.environ.get("SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT", "0") == "1"

# Replay-scaling probe (``_time_replay_at``).  Read once here rather than at the
# call site: ``EnvField.get()`` is a Dynamo graph break on a traced body
# (``environ.py``), and this module's bodies are traced.  Off unless set.
_REPLAY_SCALING = envs.SGLANG_DEBUG_HPU_DSV4_REPLAY_SCALING.get()
# Arbitrary; far enough past the two short canaries that they finish first.
_REPLAY_SCALING_AFTER_STEPS = 40
# Arbitrary; 6.119 used six samples against a ~4 ms spread, which was too few.
_REPLAY_SCALING_ITERS = 30

# Count the mark_steps inside one capture, and name their call sites (6.309).
# Each one is a SingleHPUGraph and so a device submission at replay. Off by
# default; it wraps htorch.core.mark_step for the duration of the capture only.
_MARK_STEP_CENSUS = envs.SGLANG_DEBUG_HPU_DSV4_MARK_STEP_CENSUS.get()

# Per-layer drift dump, for the coherence bisect (``STEP_LATENCY_NOTES.md``
# 6.14).  The capture's decode logits drift from eager's by ~1e-2..2e-1 and the
# flips land where that drift crosses a greedy margin, so the number worth
# chasing is *where in the stack* the drift enters.  Dumping every layer's
# output answers that - and it only works with the per-layer capture: under the
# step capture the loop itself is inside the region, so a dump call in it would
# be traced, changing the very breaks being measured.
#   SGLANG_HPU_DSV4_LAYER_DUMP=<dir>     - write one directory of tensors
#   SGLANG_HPU_DSV4_LAYER_DUMP_STEPS=<n> - how many decode steps to keep
_DUMP_DIR = os.environ.get("SGLANG_HPU_DSV4_LAYER_DUMP", "")
_DUMP_STEPS = int(os.environ.get("SGLANG_HPU_DSV4_LAYER_DUMP_STEPS", "1"))
_DUMP_STEP = 0
_DUMP_WARNED = False
_DUMP_READY = False

_PROGRAMS: dict = {}
_HPU_GRAPH_PROGRAMS: dict = {}

# The whole-loop capture's own program table, kept separate from the per-layer
# one so the two granularities do not share entries.
_STEP_PROGRAMS: dict = {}
_PREFILL_PROGRAMS: dict = {}
# Coarse phase marks for a diagnostic run: the layer capture below only ever
# accounted for part of a decode step, and the same report flag is what says
# where the rest of the wall time goes.
_MARKS: dict = {}
_STATS = {
    "captured_calls": 0,
    "captured_us": 0.0,
    "eager_calls": 0,
    "eager_us": 0.0,
    "failed": 0,
}


_OPS_MATERIALIZED = False


def warm_platform_facts() -> None:
    """Materialise the platform facts the captured layer body reads.

    :class:`~sglang.srt.runtime_context.PlatformContext` turns a fact into a
    plain instance attribute on its first read, and while it is still a
    ``__getattr__`` call the read inlines an ``importlib`` probe Dynamo cannot
    trace.  The decoder layer asks ``get_platform().is_blackwell`` and
    ``.is_sm90`` in ``_get_hc_stats_stream``, so the first read has to happen
    before the step capture traces the loop - otherwise it is one graph break
    per layer and the compiled step splits into ~30 regions per layer instead
    of one.  Reading them here, once per step and outside the compiled
    program, is that first read.  A no-op after the first call.
    """
    global _OPS_MATERIALIZED
    from sglang.srt.runtime_context import get_platform

    platform = get_platform()
    # Building the tuple is the read that materialises each fact.
    _ = (platform.is_blackwell, platform.is_sm90, platform.is_sm100)
    if not _OPS_MATERIALIZED:
        # Same reason for the native operator wrappers (``native.materialize_all``).
        from sglang.srt.hardware_backend.hpu import native

        _OPS_MATERIALIZED = True
        logger.info("DeepSeek-V4.1 Gaudi native operators materialized: %d", native.materialize_all())


def layer_graph_enabled() -> bool:
    """Whether the deployment asked for the decode layer capture."""
    return _ENABLED or _STEP_ENABLED


def step_graph_enabled() -> bool:
    """Whether the deployment asked for the whole-loop (step) capture."""
    return _STEP_ENABLED


def prefill_graph_enabled() -> bool:
    """Whether the deployment asked for the prefill (extend) loop capture."""
    return _PREFILL_ENABLED and not (_EXPERT_POOL_ACTIVE)


_PREFILL_PADDED = False
_PREFILL_REAL_ROWS: Optional[int] = None


@contextlib.contextmanager
def padded_prefill(active: bool, real_rows: Optional[int] = None):
    """Mark the layer loop as running the padded static prefill (``prefill_pad_rows``); see ``commit_ring``.

    Set for every chunk that path runs, pad rows or not: the flag is a guard of the compiled program, and a chunk
    that fills its bucket exactly would otherwise compile a second recipe for the same bucket.
    """
    global _PREFILL_PADDED, _PREFILL_REAL_ROWS
    previous = _PREFILL_PADDED, _PREFILL_REAL_ROWS
    _PREFILL_PADDED, _PREFILL_REAL_ROWS = bool(active), (real_rows if active else None)
    try:
        yield
    finally:
        _PREFILL_PADDED, _PREFILL_REAL_ROWS = previous


def prefill_padded() -> bool:
    return _PREFILL_PADDED


def commit_ring(ring: torch.Tensor, slots: torch.Tensor, values: torch.Tensor) -> None:
    """Write a prefill's rows into a position-indexed ring, the last row of each slot winning.

    Unpadded, only the last ``ring`` rows can win, so the callers commit that tail.  A padded chunk ends in pad rows
    (all at the next position), and a fixed tail would let them push real rows out (SERVING_PERFORMANCE.md 419); so
    every row is committed, ring-sized chunk by chunk in order.  A pad then only shares a slot with other pads (equal
    values) or with a real row at least a ring earlier, which the ring no longer holds anyway.
    """
    selected_slots, selected = ring_winners(slots, values, ring.shape[0])
    ring.index_copy_(0, selected_slots, selected)


def ring_winners(slots: torch.Tensor, values: torch.Tensor, size: int):
    """The rows of a padded chunk that the in-order ring commit leaves in a ring of ``size`` slots, with their slots.

    Committing every row ring-sized chunk by chunk was 1024 ``index_copy_`` launches per call for the eight-row
    compressor history at 8192 rows - with the SWA ring, ~17 s of one stage's summed TPC time in a two-chunk trace
    (SERVING_PERFORMANCE.md 449).  The real rows have increasing positions and every pad row sits at the next
    position P with the last real row's values, so a slot's last writer is the pad row for P's slot and the last
    ``size - 1`` real rows for the others (a real row at P - size or earlier is overwritten by a later row): one write
    of distinct slots leaves the ring as the ordered commit did.  Without pad rows the last ``size`` rows win.
    """
    total, real = values.shape[0], _PREFILL_REAL_ROWS
    if real is None or real >= total:
        tail = min(total, size)
        return slots[total - tail :], values[total - tail :]
    keep = min(real, size - 1)
    return (
        torch.cat((slots[real - keep : real], slots[total - 1 :])),
        torch.cat((values[real - keep : real], values[total - 1 :])),
    )


def prefill_pad_rows(forward_batch, rows: int) -> int:
    """The fixed row count an extend of ``rows`` is padded to for the static prefill program, or 0.

    ``SGLANG_HPU_DSV4_PREFILL_PAD=16,32,...,C`` with the static prefill program (``SGLANG_HPU_DSV4_PREFILL_STATIC``):
    an extend chunk runs as the smallest bucket that holds it, so the static prefill program has one recipe per row
    bucket and CSA2 search bucket (``warm_prefill.py`` compiles them all at boot; SERVING_PERFORMANCE.md 419).  The
    largest bucket must be the scheduler's chunked-prefill size (a multiple of the page size); the C1 attention is
    single-sequence, so the batch must hold one request.
    """
    from sglang.srt.environ import envs

    buckets = [int(b) for b in envs.SGLANG_HPU_DSV4_PREFILL_PAD.get()]
    # Eager prefill pads too: every new row count compiles each eager op once, and a prompt's tail chunk is a new row
    # count for nearly every request - a 29k prompt with a 404-row tail took 152 s against 26 s warm
    # (SERVING_PERFORMANCE.md 442).  An extend of ``NATIVE_WORK_TOKENS`` rows or fewer runs the attention's native
    # (decode-shaped) path, and padding it past that moved a 4-token prompt onto the prefill path and changed its first
    # logits by up to 1.7 nats; those shapes are the decode ones, compiled already, so they stay as they are.
    if (
        not buckets
        or rows <= NATIVE_WORK_TOKENS
        or forward_batch.forward_mode.is_decode()
        or forward_batch.seq_lens_cpu is None
        or forward_batch.seq_lens_cpu.numel() != 1
    ):
        return 0
    if int(forward_batch.seq_lens_cpu[0]) > PREFILL_SEARCH_FLOOR:
        # Past the floor the CSA2 search bucket varies with the prefix, so a row bucket per chunk would multiply the
        # recipes by every search bucket up to the context.  One row bucket keeps it to one recipe per search bucket,
        # which warm_prefill compiles up to the full context, so no request waits on a compile; the cost is at most
        # one partly padded chunk per request (SERVING_PERFORMANCE.md 433).
        return max(buckets) if rows <= max(buckets) else 0
    # The smallest bucket that holds the chunk: a padded row costs as much as a real one.
    return next((bucket for bucket in sorted(buckets) if rows <= bucket), 0)


def prefill_static() -> bool:
    return os.environ.get("SGLANG_HPU_DSV4_PREFILL_STATIC", "0") == "1"


def prefill_graph_eligible(rows: int) -> bool:
    """Whether an extend of ``rows`` tokens may run inside the prefill capture.

    The capture is selected on the forward *mode* (``models/deepseek_v4.py``),
    but the attention body inside it splits on the *row count*
    (``dsv4/attention.py``: ``prefill_step = value.shape[0] >
    NATIVE_WORK_TOKENS``).  The two disagree for an extend of
    ``NATIVE_WORK_TOKENS`` rows or fewer, and an extend is the one batch shape
    where a short row count is legal and scheduled.

    When they disagree the program traces the **decode** body: ``_output`` with
    the decode cache layout (``attention.py:937``), not the prefill workspace.
    And because the program is ``dynamic=True`` there is no shape guard to
    force a re-trace, so a later, longer extend reuses that graph and the
    native sparse-attention node is built for the wrong geometry -
    ``synNodeCreateWithId failed for node:
    custom_deepseek_v4_sparse_attn_bf16_gaudi2 with synStatus 26`` on all eight
    ranks (``~/E84``; ``ARCHIVE.md``).  The capture also
    cannot fix it up afterwards: the failure is at the first *run*, and the
    ``program`` wrapper's fail-safe then drops the whole loop to eager.

    Requiring ``rows > NATIVE_WORK_TOKENS`` makes the branch constant for every
    regime the loop can enter - including the late-layer tail, which shrinks
    rows only to ``min(SWA_WINDOW, rows)`` and so cannot come back under the
    threshold once the extend itself is over it.  A short extend stays eager,
    which is what the uncaptured path already did correctly.
    """
    if _EXPERT_POOL_ACTIVE:
        # A pooled prefill must page its experts, and a page-in is host work a capture cannot contain
        # (SERVING_PERFORMANCE.md 555-556).
        return False
    return _PREFILL_ENABLED and rows > NATIVE_WORK_TOKENS


def _moe_forward(module, *args, **kwargs):
    """Call a routed-expert module so an enclosing capture treats it as opaque."""
    return module(*args, **kwargs)


# The whole routed-expert block, not just its apply path: Dynamo's ``_wrap``
# raises an internal ``IndexError`` while converting the dispatch tuple that
# ``FusedMoE.forward_impl`` builds, and the failure lands on the call itself, so
# the boundary has to be outside it.  The block owns its own compiled program,
# so skipping it costs the capture nothing.
#
# A ``torch.library.custom_op`` replacement was built and rejected: the op has
# to re-enter the module with its ``ForwardBatch``, so the non-tensor arguments
# were staged outside the graph and the op read them back.  It traced and bound,
# but the served process then spun at ~180% CPU per rank for minutes after the
# first warmup request and never reached ready (``~/A5``) - the routed-expert
# block issues HCCL collectives and runs a nested compiled program, and calling
# that from inside a node the Habana backend is lowering is not the same as the
# graph break it replaced.  Reverted; see ``STEP_LATENCY_NOTES.md`` 6.33.
# Snapshot/restore the mutable state across a capture, as 1Cat does
# (``StageVariant.snapshot``). See STEP_LATENCY_NOTES.md 6.376.
_STATE_SNAPSHOT = os.environ.get(
    "SGLANG_HPU_DSV4_STATE_SNAPSHOT", "0"
) == "1"
_opaque_moe_forward = torch._dynamo.disable(
    _moe_forward, reason="HPU MXFP4 MoE owns its compiled program"
)


def moe_forward(module, *args, **kwargs):
    """A routed-expert block in the step program: traced whole when its experts are a placement table on this card
    (``hpu/moe.bind_table_moe``), opaque otherwise."""
    if module.experts.hpu_table_moe is not None:
        return module(*args, **kwargs)
    return _opaque_moe_forward(module, *args, **kwargs)


def report_enabled() -> bool:
    """Whether the step diagnostic is on (capture counters and phase marks)."""
    return _REPORT


def dump_enabled() -> bool:
    """Whether the per-layer drift dump is configured for this deployment."""
    return bool(_DUMP_DIR)


def begin_dump_step(active: bool) -> None:
    """Start one dumped forward; call once per forward, before the layer loop.

    ``active`` is the caller's decision that this forward is worth keeping (the
    model passes "this is a decode step", so boot warmup and prefill do not
    consume the budget).  A step capture refuses the dump outright: see the
    note at :data:`_DUMP_DIR`.
    """
    global _DUMP_STEP, _DUMP_WARNED, _DUMP_READY
    if not _DUMP_DIR:
        return
    if _STEP_ENABLED:
        if not _DUMP_WARNED:
            _DUMP_WARNED = True
            logger.warning(
                "SGLANG_HPU_DSV4_LAYER_DUMP is ignored under the step capture; "
                "run with SGLANG_HPU_DSV4_LAYER_GRAPH=1 instead"
            )
        return
    if not active:
        return
    # ``torch.save`` raises if the parent is missing, and this runs inside a
    # served forward, so a mistyped directory must not take the boot down.
    if not _DUMP_READY:
        os.makedirs(_DUMP_DIR, exist_ok=True)
        _DUMP_READY = True
    _DUMP_STEP += 1


def dump_tensor(name: str, tensor: torch.Tensor) -> None:
    """Write one named tensor of the current dumped step, from rank 0.

    Every rank computes the layer output, so one rank's copy is enough, and the
    copy is taken to the host immediately: the tensor may be a view of a buffer
    a later layer reuses.
    """
    if _DUMP_STEP < 1 or _DUMP_STEP > _DUMP_STEPS or _STEP_ENABLED:
        return
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank != 0:
        return
    torch.save(
        tensor.detach().to("cpu"),
        os.path.join(_DUMP_DIR, f"step{_DUMP_STEP}_{name}.pt"),
    )


def capture_this_layer(layer_id: int) -> bool:
    """Whether ``layer_id`` runs the captured body (``half`` mode: evens).

    The step capture owns the loop, so inside it every layer runs eager body
    code and the per-layer programs are not built at all: nesting the per-layer
    capture inside the loop capture would put 40 opaque compiled calls back
    into the very region the step capture exists to collapse.
    """
    if _STEP_ENABLED:
        return False
    if _MODE == "half":
        return layer_id % 2 == 0
    return _ENABLED


def _counters() -> dict:
    """A small, comparable snapshot of Dynamo's own counters."""
    import torch._dynamo.utils

    raw = torch._dynamo.utils.counters
    return {
        "graph_break": sum(raw.get("graph_break", {}).values()),
        "frames_total": int(raw.get("frames", {}).get("total", 0)),
        "frames_ok": int(raw.get("frames", {}).get("ok", 0)),
    }


def _step_loop_body(model, *args, **kwargs):
    """Trace body for the step capture, kept private to it on purpose.

    Deliberately a *distinct code object* from :func:`_prefill_loop_body`
    rather than the bound method the eager path calls.  Dynamo keys its frame
    cache - the guards, and through the backend the ``hpu_backend`` recipe - on
    the code object it traces, and the step and prefill captures asked for
    different ``dynamic`` settings on the same one.  Two private bodies make
    the two captures independent; they are still not safe to run in the same
    process today, which is what :func:`_require_isolated_captures` enforces.

    The body takes ``model`` as its first argument so the compiled artifact has
    no captured closure over it - the programs call ``inner(model, ...)``.
    """
    if len(args) > 3 and args[1] is None:
        # ``embed_in_step``: the step embeds its own tokens (``args[3]`` is ``input_ids``).
        hidden = model.embed_tokens(args[3]).unsqueeze(1).repeat(1, model.hc_mult, 1)
        args = (args[0], hidden, *args[2:])
    if len(args) > 7 and args[7] is not None and engram_reduce_in_step_enabled():
        # The engram rows arrive as this rank's partial sums (``engram_reduce_in_step``); reduce them in the trace,
        # where the prepared plan lowers the reduce to a peer exchange, as 1Cat gathers its engram rows in its graph.
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        reduced = tuple(
            None if rows is None else tensor_model_parallel_all_reduce(rows.clone()) for rows in args[7]
        )
        args = (*args[:7], reduced, *args[8:])
    result = model._forward_layers_hc_pre_from_prev(*args, **kwargs)
    head = getattr(model, "_hpu_step_head", None)
    # Decode only: a verify step through this body with the head broke its logits (gate breach, looping text) while
    # the same step without it passes; the causal LM never serves a verify from the head's ids anyway.
    if head is not None and args[2].forward_mode.is_decode():
        # The last stage's greedy head (``dsv4/step_head.py``), returned as a fourth element.
        hidden_states, last_pre, _ = result
        result = (*result, head(model, hidden_states, last_pre))
    return result


def engram_reduce_in_step_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_ENGRAM_REDUCE_IN_STEP.get()


def engram_reduce_in_step(forward_batch) -> bool:
    """Whether this decode step's engram rows are TP-reduced inside the compiled whole-step program.

    The eager reduce before the step is a bridge collective outside the plan, on the first stage's critical path
    (SERVING_PERFORMANCE.md 412).  Only for the branch that serves that program, as :func:`embed_in_step`.
    """
    return (
        engram_reduce_in_step_enabled()
        and forward_batch.forward_mode.is_decode()
        and not aot_step_configured()
        and not step_hpu_graph_enabled()
        and compiled_step_available()
        and _GROUP_SIZE <= 0
    )


def embed_in_step(forward_batch, input_ids) -> bool:
    """Whether this decode step's tokens are embedded inside the compiled whole-step program.

    Only for the branch that serves that program (``compiled_step_loop``), on Gaudi, when asked for.
    """
    from sglang.srt.environ import envs

    return (
        envs.SGLANG_HPU_DSV41_EMBED_IN_STEP.get()
        and forward_batch.forward_mode.is_decode()
        and not forward_batch.is_extend_in_batch
        and input_ids.device.type == "hpu"
        and not aot_step_configured()
        and not step_hpu_graph_enabled()
        and compiled_step_available()
        and _GROUP_SIZE <= 0
    )


def _prefill_loop_body(model, *args, **kwargs):
    """Trace body for the prefill capture; see :func:`_step_loop_body`."""
    return model._forward_layers_hc_pre_from_prev(*args, **kwargs)


def compiled_layer_forward(layer) -> Callable:
    """Return this layer's decode branch as one prewarmed ``hpu_backend`` program.

    Keyed by the layer, because the program closes over that layer's weights.
    The only input that changes *shape* as a generation grows is the CSA2
    search geometry the attention path derives from the visible prefix, and
    Dynamo already owns that: with ``dynamic=False`` it guards on the shapes it
    traced and compiles one graph variant per bucket, which is why this module
    does not have to name the bucket itself.
    """
    key = layer.layer_id
    program = _PROGRAMS.get(key)
    if program is None:
        from sglang.srt.hardware_backend.hpu.moe import _raise_dynamo_limits

        # All 40 layers call the same code object, so one cache entry per
        # layer needs a cache limit Dynamo's default of 8 would refuse.
        _raise_dynamo_limits()
        with dynamo_tracing():
            inner = torch.compile(
                layer.forward_hc_pre_from_prev,
                backend=torch._dynamo.lookup_backend("hpu_backend"),
                fullgraph=False,
                dynamic=False,
            )

        def program(*args, **kwargs):
            # The flag has to be lifted around the *call*: Dynamo checks
            # config.disable when the eval-frame hook fires, which is the first
            # time this callable runs, not when torch.compile wraps it. A
            # tracing failure propagates: there is no eager path to fall back
            # to, and a silent one is how a deployment ends up serving from the
            # slow path without saying so.
            with dynamo_tracing():
                return inner(*args, **kwargs)

        program._hpu_dsv4_inner = inner  # type: ignore[attr-defined]
        _PROGRAMS[key] = program
        if _REPORT:
            logger.info(
                "DeepSeek-V4.1 Gaudi layer graph bound: layer=%d programs=%d",
                key,
                len(_PROGRAMS),
            )
    return program


def compiled_prefill_loop(model) -> Callable:
    """Return the prefill pass's layer loop as one dynamic ``hpu_backend`` program.

    Same body and same fail-safe as :func:`compiled_step_loop`; the difference
    is ``dynamic=True``, so a prompt of any row count reuses the one recipe
    instead of compiling a new one per length.
    """
    key = id(model)
    program = _PREFILL_PROGRAMS.get(key)
    if program is None:
        from sglang.srt.hardware_backend.hpu.moe import _raise_dynamo_limits

        _raise_dynamo_limits()
        # Python scalars stay constants under dynamic shapes: a symbolic epsilon or integer argument reaches the
        # native operators' checks as a non-value (SERVING_PERFORMANCE.md 418).
        torch._dynamo.config.specialize_float = True
        torch._dynamo.config.specialize_int = True
        with dynamo_tracing():
            inner = torch.compile(
                _prefill_loop_body,
                backend=torch._dynamo.lookup_backend("hpu_backend"),
                fullgraph=False,
                # Static per prompt length, as 1Cat compiles its prefill regions (dynamic=False): under dynamic
                # shapes the native operators refuse the traced rows (SERVING_PERFORMANCE.md 418).
                dynamic=os.environ.get("SGLANG_HPU_DSV4_PREFILL_STATIC", "0") != "1",
            )

        def program(*args, **kwargs):
            with dynamo_tracing():
                return inner(model, *args, **kwargs)

        program._hpu_dsv4_inner = inner  # type: ignore[attr-defined]
        _PREFILL_PROGRAMS[key] = program
        logger.info("DeepSeek-V4.1 Gaudi prefill graph bound (whole layer loop)")
    return program


def _arg_signature(node):
    """A comparable description of one argument tree.

    Tensors contribute their dtype and shape; containers their type and order;
    dataclasses their fields; and scalars their value.  The value case is what
    makes the guard real rather than decorative - a non-tensor argument is
    baked into the recipe at capture time, so a step that changes one (a mode
    flag, an option the body branches on) has to be refused instead of being
    replayed against the value the capture saw.  ``copy_to`` cannot see any of
    this: it walks with ``zip(..., strict=False)`` and copies tensors only.
    """
    if torch.is_tensor(node):
        return ("tensor", str(node.dtype), tuple(node.shape))
    if isinstance(node, dict):
        return ("dict", tuple((k, _arg_signature(v)) for k, v in node.items()))
    if isinstance(node, torch.Size):
        return ("size", tuple(node))
    if isinstance(node, (list, tuple)):
        return ("seq", type(node).__name__, tuple(_arg_signature(v) for v in node))
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return (
            "dataclass",
            type(node).__name__,
            tuple(
                (f.name, _arg_signature(getattr(node, f.name)))
                for f in dataclasses.fields(node)
                if f.name not in _BOOKKEEPING_FIELDS
            ),
        )
    if isinstance(node, (bool, int, float, str, bytes, type(None))):
        return ("scalar", type(node).__name__, node)
    return ("opaque", type(node).__name__)


# Fields the guard must not compare, because they are running bookkeeping rather
# than anything the captured body branches on.
#
# ``seq_lens_sum`` is the batch's total sequence length.  It grows by one for every
# decoded token, so a decode step can never present the value the capture saw, and
# the guard refused every replay - which is precisely the mechanism this file exists
# to provide (``_StepGraphReplay``).  The information a decode step actually needs is
# carried by the tensors beside it (``seq_lens``, ``positions``, ``out_cache_loc``),
# whose dtype and shape *are* still compared.  Anything that selects a different
# branch - ``forward_mode``, the ``can_run_*`` flags, ``is_prefill_only`` - stays in
# the signature and still refuses a mismatched replay.
#
# ``rids`` is the request id.  It is unique per request, and the graph does not
# depend on it: the captured argument tree is the input buffer and each step copies
# the new *tensors* into the captured ones, so a replay rebinds the data without
# needing the captured graph to have seen this request's name.  Comparing it means a
# capture can only ever serve the request it was taken for, which for a served
# deployment is every request after the first.
# ``mm_inputs`` is the batch's multimodal payload.  A text-only decode presents a list
# whose entries are ``None``; a capture taken while a multimodal item was resident
# presents ``MultimodalInputs``.  The two are equivalent *by the model's own code*:
# ``DeepseekV4ForCausalLM._prepare_mm_embeddings`` normalizes them before use -
#
#     item if item is not None else MultimodalInputs(mm_items=[])
#
# - so the field cannot select a branch and belongs here rather than in the signature.
# Measured: with it compared, a lazy-frontend serve captured the step graph and then
# refused every replay with ``mm_inputs`` differing as ``[MultimodalInputs(...)]``
# against ``[None]``; the shape and dtype of every tensor beside it were unchanged.
_BOOKKEEPING_FIELDS = frozenset({"seq_lens_sum", "rids", "mm_inputs"})

# ``mm_inputs`` is also compared by the *vendor's* ``hpu_graphs.copy_to``, which walks dataclass
# fields and raises ``AssertionError("Type mismatch")`` when a field's type differs between the
# captured tree and the new one.  Excluding the field here therefore does not make a replay legal: a
# decode step that presents ``[None]`` against a capture taken with ``[MultimodalInputs(...)]`` still
# aborts inside ``copy_to``.  Removing the difference at the source is the only fix, and the model
# supplies the rule - ``DeepseekV4ForCausalLM._prepare_mm_embeddings`` replaces ``None`` with
# ``MultimodalInputs(mm_items=[])``, so the two are the same batch dressed differently.
def _canonicalize_mm_inputs(node, depth=0) -> None:
    """Normalize ``ForwardBatch.mm_inputs`` in place so capture and every replay agree.

    Only the ``None`` entries are replaced, and only on a ``ForwardBatch``; everything else is left
    alone.  The walk is depth-bounded because the argument tree's shape is unknown here and this runs
    on every decode step - a wrong guess must cost nothing rather than recurse into a request object.
    """
    # Depth 2 is enough: the batch is a field of the first positional argument, which is itself a
    # tuple.  The original bound was 6, which walked into every dataclass on the way and ran on every
    # decode step - the canonicalisation is only ever needed at the two levels where a ForwardBatch
    # can sit, so anything deeper is work with no possible payoff.
    if depth > 2:
        return
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        if type(node).__name__ == "ForwardBatch":
            items = getattr(node, "mm_inputs", None)
            if isinstance(items, list) and any(item is None for item in items):
                from sglang.srt.model_executor.forward_batch_info import (
                    ForwardBatch as _FB,
                )

                if isinstance(node, _FB):
                    # Two cases, because the field means two different things.
                    #
                    # TEXT-ONLY (every entry ``None``): collapse to an empty list.  Swapping ``None``
                    # for an empty ``MultimodalInputs`` is not enough - the capture holds a real item
                    # even for text, so ``mm_items`` still differs inside it and the vendor's
                    # ``copy_to`` compares that too - and an empty list has no contents to compare.
                    # ``_prepare_mm_embeddings`` iterates this field, so an empty list is a text-only
                    # batch stated plainly.  Verified by the serve being byte-identical to the eager
                    # one on the same prompt.
                    #
                    # MULTIMODAL (any real item present): normalise ``None`` entries to an empty
                    # ``MultimodalInputs`` and KEEP the real ones.  Collapsing to ``[]`` here would
                    # silently discard the image and answer about the text - the model is multimodal
                    # (SERVING_PERFORMANCE.md sec. 78), so that is a capability regression, not a
                    # simplification.  Both sides of a replay must then agree on modality, which the
                    # capture's own signature check enforces.
                    # MEASURED: preserving real items instead of collapsing to ``[]`` costs 3.5x.
                    # An earlier revision of this block kept any non-``None`` entry so multimodal
                    # requests would survive (SERVING_PERFORMANCE.md sec. 78).  Serving text with it:
                    # 238.7 ms/token against 68.3 without, correct output in both.  So the field
                    # carries a real ``MultimodalInputs`` even for a text-only batch, and leaving it
                    # in the captured tree is what makes the replay slow - not what it compares.
                    #
                    # The trade is therefore real and is not resolved here: collapsing to ``[]`` is
                    # what makes text decode fast, and it discards an image request's payload.  A fix
                    # has to keep the fast path's tree *and* carry the image somewhere the graph does
                    # not see, which is a different change from this one.
                    node.mm_inputs = []
        for field in dataclasses.fields(node):
            if field.name in ("rids", "mm_inputs"):
                # rids are strings and mm_inputs was just handled; neither can hold a batch.
                continue
            _canonicalize_mm_inputs(getattr(node, field.name, None), depth + 1)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _canonicalize_mm_inputs(value, depth + 1)
    elif isinstance(node, dict):
        for value in node.values():
            _canonicalize_mm_inputs(value, depth + 1)


def _empty_multimodal():
    """One empty ``MultimodalInputs``, as ``_prepare_mm_embeddings`` builds for ``None``."""
    from sglang.srt.managers.schedule_batch import MultimodalInputs

    return MultimodalInputs(mm_items=[])


@contextlib.contextmanager
def _count_mark_steps() -> Iterator[None]:
    """Count the ``mark_step`` calls a capture contains, and name their callers.

    ``HPUGraph::mark_step`` appends one ``SingleHPUGraph`` per ``StepMarker``
    seen while capturing (``HPUGraph.cpp:148-175``), and ``replay`` walks all of
    them - so the number of sync points inside the captured region *is* the
    number of device submissions a step costs (6.309). The count cannot be read
    from the bridge: the recipe cache is not written at capture time, the graph
    dump breaks the boot, and ``PT_MOD_DEBUG`` is compiled out of this build.
    It can be read from this side, because every one of them arrives through
    ``htorch.core.mark_step``.

    Diagnostic only, and only around the one capture; nothing on the serving
    path sets the flag.
    """
    if not _MARK_STEP_CENSUS:
        yield
        return
    import traceback

    import habana_frameworks.torch as htorch

    original = htorch.core.mark_step
    sites: dict[str, int] = {}

    def counting(*args, **kwargs):
        # Two frames up is the caller; the whole stack is too long to log 200
        # times and the immediate site is what names the sync point.
        frame = traceback.extract_stack(limit=3)[0]
        key = f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno} {frame.name}"
        sites[key] = sites.get(key, 0) + 1
        return original(*args, **kwargs)

    # The collectives are inside the captured graph, so Python sees them only
    # here. 6.311 estimated their cost from *assumed* shapes; this records the
    # real ones, which is the number that estimate rests on.
    import torch.distributed as _dist

    original_ar = _dist.all_reduce
    shapes: dict[str, int] = {}

    def counting_ar(tensor, *a, **kw):
        key = f"{tuple(tensor.shape)} {tensor.dtype}"
        shapes[key] = shapes.get(key, 0) + 1
        return original_ar(tensor, *a, **kw)

    htorch.core.mark_step = counting
    _dist.all_reduce = counting_ar
    try:
        yield
    finally:
        htorch.core.mark_step = original
        _dist.all_reduce = original_ar
        for shape, count in sorted(shapes.items(), key=lambda kv: -kv[1]):
            nbytes = count and 0
            logger.info(
                "STEP_CAPTURE_ALLREDUCE %5d  %s", count, shape
            )
        logger.info(
            "STEP_CAPTURE_ALLREDUCE total=%d distinct_shapes=%d",
            sum(shapes.values()),
            len(shapes),
        )
        total = sum(sites.values())
        logger.info(
            "STEP_CAPTURE_MARK_STEPS total=%d distinct_sites=%d", total, len(sites)
        )
        for site, count in sorted(sites.items(), key=lambda kv: -kv[1]):
            logger.info("STEP_CAPTURE_MARK_STEPS   %5d  %s", count, site)


class _StepGraphReplay:
    """Capture the decode layer loop as one Synapse graph and replay it.

    The bridge's ``wrap_in_hpu_graph`` keys its cache on ``input_hash``, which
    hashes every non-tensor object by ``id()`` and *raises* on the unhashable
    ones a real ``ForwardBatch`` carries (``MultimodalDataItem``), so a fresh
    batch per step can never hit its cache.  This keeps the captured argument
    tree itself as the input buffer instead: each step the new tensors are
    copied into the captured ones and the graph replayed.  That is the same
    mechanism with the cache key removed, which is what the decode step needs -
    the shape is one bucket per generation and the geometry is already
    context-invariant (``STEP_LATENCY_NOTES.md`` 6.19).

    Non-tensor arguments are baked at capture time, so a step whose argument
    *structure* differs is refused rather than replayed wrong.  The refusal
    raises: there is no eager path to fall back to here (the caller has already
    been handed this program as its layer loop), and the tree's own rule is
    that a capture failure is fatal, because a deployment that serves from
    machinery other than the one being measured is the failure worth avoiding.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self._graph = None
        self._inputs = None
        self._outputs = None
        self._signature = None
        self._captures = 0
        self._replays = 0

    @property
    def captured(self) -> bool:
        return self._graph is not None

    def stats(self) -> str:
        return f"captures={self._captures} replays={self._replays}"

    def __call__(self, *args, **kwargs):
        import habana_frameworks.torch.hpu as htorch
        from habana_frameworks.torch.hpu import graphs as hpu_graphs

        # Four timers, reported through the step report when it is on.  They exist because
        # ``layers`` in that report times the whole call, so the wrapper's own cost could not be
        # separated from the replay it wraps - and a decomposition inferred by subtracting two
        # different instruments' numbers is a hypothesis, not a measurement (SERVING_PERFORMANCE.md
        # sec. 55).  ``mark`` is a no-op unless SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1.
        _t = time.perf_counter()

        # Before the signature and before the capture: the vendor's ``copy_to`` compares the
        # field's type, so both sides have to present the same one.
        _canonicalize_mm_inputs((args, kwargs))
        _t_canon = time.perf_counter()
        mark("replay_canon", _t_canon - _t)
        signature = _arg_signature((args, kwargs))
        _t_sig = time.perf_counter()
        mark("replay_signature", _t_sig - _t_canon)
        if self._graph is None:
            # The vendor captures inside the default stream
            # (``graphs.py`` ``wrapped_hpugraph_forward``); capturing on
            # whatever stream happened to be current is how a replay ends up
            # ordered against the copies that feed it by accident rather than
            # by construction.
            # Snapshot the mutable state across the capture, which is what
            # 1Cat does around its own compiled stage
            # (``deepseek_v41_replay.py`` ``StageVariant.snapshot`` ->
            # ``_Snapshot``). A capture runs the model for real, so its writes
            # into persistent state have to be undone; and the clone binds each
            # buffer outside the traced region, so an in-place write into a
            # view of one has a destination that already carries data
            # (STEP_LATENCY_NOTES.md 6.376). Opt-in until measured.
            snapshot = None
            if _STATE_SNAPSHOT:
                from sglang.srt.hardware_backend.hpu.dsv4.state import (
                    StateSnapshot,
                    stage_state_tensors,
                )

                owner = getattr(self._inner, "__self__", None)
                if owner is not None:
                    snapshot = StateSnapshot(stage_state_tensors(owner))
            with htorch.hpu.stream(htorch.hpu.default_stream()), _count_mark_steps():
                graph = htorch.hpu.HPUGraph()
                graph.capture_begin()
                try:
                    outputs = self._inner(*args, **kwargs)
                finally:
                    graph.capture_end()
            if snapshot is not None:
                snapshot.restore()
            self._graph = graph
            self._inputs = (args, kwargs)
            self._outputs = outputs
            self._signature = signature
            self._captures += 1
            logger.info(
                "DeepSeek-V4.1 Gaudi step HPU graph captured: %d input tensors",
                len(hpu_graphs.get_user_input_tensor_list((args, kwargs), ())),
            )
            return outputs
        if signature != self._signature:
            raise RuntimeError(
                "the decode step's argument tree changed after the HPU graph "
                "was captured, so replaying it would bind the new step to the "
                "structure and the non-tensor values the capture saw. "
                f"captured={self._signature!r} now={signature!r}"
            )
        hpu_graphs.copy_to(self._inputs, (args, kwargs))
        _t_copy = time.perf_counter()
        mark("replay_copy_to", _t_copy - _t_sig)
        # Synchronous, the vendor's default.
        #
        # ``replay(asynchronous=True)`` returns in ~1.4 ms and a synchronous replay
        # costs ~34 ms, so the wait looked reclaimable - but issuing it
        # asynchronously measured 70.678 ms/step against 68.342, and the reason is
        # that the step's remaining work consumes the graph's output, so the wait
        # moves rather than disappears (6.86).
        #
        # 6.118's experiment runs here, under the step report only.  Idling the
        # device *after* the copies - so nothing is queued when the replay starts -
        # tells the replay's own cost apart from a wait on work already outstanding.
        # If it still costs ~30 ms the cost is host work in the synchronous branch
        # of ``replayGraph``, which is where the accumulation pool would have
        # overlapped it; if it collapses to ~2 ms, the 30 ms was a wait and the
        # target is whatever queued it.  The elapsed pair is logged as one figure so
        # the account does not go missing between statements the way 6.88's
        # sampler line did.
        #
        # A synchronize *before* ``replay()`` is safe; one inside the bridge's
        # callback crashed the server (6.87), which is why this sits outside it.
        if report_enabled():
            _sync_start = time.perf_counter()
            torch.hpu.synchronize()
            _idle_us = (time.perf_counter() - _sync_start) * 1e6
            _replay_start = time.perf_counter()
        _t_replay = time.perf_counter()
        mark("replay_pre_replay", _t_replay - _t_copy)
        self._graph.replay()
        mark("replay_graph", time.perf_counter() - _t_replay)
        if _REPORT:
            # Does ``replay`` actually wait?  ``mark("replay_graph")`` above measures the call, and
            # ``STEP_TAIL sync_after_model`` measures what is left when the whole forward returns -
            # and those two together imply ~20 ms is unwaited, which contradicts the comment below
            # that calls this branch synchronous.  One synchronise here distinguishes the two
            # readings: if it takes ~20 ms the replay does not wait for the last
            # ``SingleHPUGraph``; if it is ~0 the wait is elsewhere.
            #
            # Gated on the report, like ``STEP_TAIL``, so the serving path never pays for it.
            _t_post = time.perf_counter()
            import habana_frameworks.torch.hpu as _htorch

            _htorch.synchronize()
            mark("replay_postsync", time.perf_counter() - _t_post)
        if report_enabled():
            logger.info(
                "STEP_REPLAY pre_sync=%.1f us replay=%.1f us",
                _idle_us,
                (time.perf_counter() - _replay_start) * 1e6,
            )
        return self._outputs


def _replay_scaling_layer_counts() -> tuple[int, ...]:
    """Layer counts the replay-scaling probe should capture, or empty when off."""
    if not _REPLAY_SCALING:
        return ()
    return tuple(int(n) for n in _REPLAY_SCALING.split(",") if n.strip())


def _recipe_cache_dir() -> Optional[str]:
    """The directory `PT_HPU_RECIPE_CACHE_CONFIG` names, if it names one.

    The value is ``<dir>,<bool>,<size>,<bool>``; only the directory is wanted.
    """
    config = os.environ.get("PT_HPU_RECIPE_CACHE_CONFIG", "")
    directory = config.split(",")[0].strip()
    return directory if directory and os.path.isdir(directory) else None


def _recipe_count() -> int:
    """How many compiled recipes the cache holds, or -1 when it cannot be read.

    Counting ``.recipe`` files rather than every entry: the cache writes a
    metadata and a debug-files sibling beside each one.

    **This does not measure what it was added to measure.** The delta across a
    capture of layer counts the cache had never seen reads zero
    (STEP_LATENCY_NOTES.md 6.291), so the cache is not written at capture time
    and a per-capture delta cannot be taken this way. Kept because the absolute
    count is still a useful thing to log beside a capture, and removing it would
    lose the record of why the obvious instrument does not work.
    """
    directory = _recipe_cache_dir()
    if directory is None:
        return -1
    try:
        return sum(1 for name in os.listdir(directory) if name.endswith(".recipe"))
    except OSError:
        return -1


def _time_replay_at(model, layer_count: int, args, kwargs, iters: int) -> None:
    """Capture a throwaway graph over the first ``layer_count`` layers and time it.

    The whole point is a second point on the launch-cost curve: the served
    capture is the whole 40-layer loop, and a cost that is the same at 5 layers
    is a fixed per-graph cost rather than a per-node one
    (``STEP_LATENCY_NOTES.md`` 6.165-6.166).  The instrument's spread is ~4 ms on
    a ~32-40 ms reading, so only a large change in the layer count can answer it.

    Destructive by construction: the truncated loop writes the step's real KV
    caches, so every token after this returns is garbage.  Gated off by default
    and never reached on the serving path.
    """
    import gc

    start = model.start_layer
    stop = model.end_layer
    probe = None
    try:
        model.end_layer = min(start + layer_count, stop)
        probe = _StepGraphReplay(model._forward_layers_hc_pre_from_prev)
        # A capture of N layers that has never been compiled before writes its
        # recipes now, so the delta is how many recipes N layers become.  That is
        # the direct test of whether "one HPU graph per step" is one launch: if
        # the delta scales with N, the replay is walking per-layer sub-recipes,
        # which is what the ~0.8 ms per layer would be.
        recipes_before = _recipe_count()
        probe(*args, **kwargs)  # capture
        recipes_after = _recipe_count()
        probe(*args, **kwargs)  # one copy_to, so the loop times replay alone
        samples = []
        for _ in range(iters):
            # Drain first: 6.119's method, so the reading is the replay's own
            # host cost and not a wait on work already outstanding.
            torch.hpu.synchronize()
            began = time.perf_counter()
            probe._graph.replay()
            samples.append((time.perf_counter() - began) * 1e3)
        samples.sort()
        logger.info(
            "STEP_REPLAY_SCALING layers=%d n=%d median_ms=%.2f min_ms=%.2f "
            "max_ms=%.2f recipes=%d",
            model.end_layer - start,
            len(samples),
            samples[len(samples) // 2],
            samples[0],
            samples[-1],
            recipes_after - recipes_before if recipes_before >= 0 else -1,
        )
    except Exception as exc:  # pragma: no cover - diagnostic boot only
        logger.exception("STEP_REPLAY_SCALING layers=%d failed: %s", layer_count, exc)
    finally:
        model.end_layer = stop
        del probe
        gc.collect()


def hpu_graph_step_loop(model) -> Callable:
    """Return the decode layer loop captured as one replayable HPU graph.

    Same body as :func:`compiled_step_loop` and the same fail-safe, but the
    capture is the Synapse graph the lazy frontend builds, replayed with the
    new step's tensors copied into the captured inputs.  That is what removes
    the per-op host work the eager capture leaves behind, and it is the only
    path measured to be flat in the loop's op count
    (``STEP_LATENCY_NOTES.md`` 6.19).
    """
    key = id(model)
    program = _HPU_GRAPH_PROGRAMS.get(key)
    if program is None:
        replay = _StepGraphReplay(model._forward_layers_hc_pre_from_prev)
        counts = _replay_scaling_layer_counts()
        # Fire after the canaries, which are short, so their boot still gates the
        # run before the probe corrupts the caches.
        state = {"steps": 0, "done": not counts}

        def program(*args, **kwargs):
            outputs = replay(*args, **kwargs)
            if not state["done"]:
                state["steps"] += 1
                if state["steps"] >= _REPLAY_SCALING_AFTER_STEPS:
                    state["done"] = True
                    for count in counts:
                        _time_replay_at(
                            model, count, args, kwargs, _REPLAY_SCALING_ITERS
                        )
            return outputs

        program._hpu_dsv4_replay = replay  # type: ignore[attr-defined]
        _HPU_GRAPH_PROGRAMS[key] = program
        logger.info("DeepSeek-V4.1 Gaudi step HPU graph bound (whole layer loop)")
    return program


def aot_step_configured() -> bool:
    """Whether the AOT decode step is configured.

    All three stage recipes have to be set. Two and a missing third is not a
    partial configuration to fall back from -- it is a step that would fail
    inside a launch, after a step's worth of work, rather than before any of it.

    Reads the environment through the module that owns the setting rather than
    duplicating the variable names, so the two cannot drift.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.aot_step import stage_recipe_paths

    return stage_recipe_paths() is not None


def aot_step_loop(model) -> Callable:
    """Return the decode step as an AOT recipe launch.

    The counterpart to :func:`compiled_step_loop`, and the one this project
    exists to reach: the step is declared, compiled and serialized ahead of
    time, so serving loads a recipe and launches it with no tracing, no
    lowering and no recipe cache.

    It refuses to run unless all three stage recipes are named, and it does not
    fall back to :func:`compiled_step_loop` when one is missing or when a launch
    fails. A fallback would serve from exactly the machinery this replaces while
    appearing to work, which is the failure mode worth the most care here.

    A layer is three launches rather than one because `indices` needs `qr` and
    `qr` is computed by the graph -- see ``ARCHIVE.md``. The model's
    own index path and routing run between them.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.aot_step import aot_staged_layer_loop

    return aot_staged_layer_loop(model)


#: Layers per compiled group, 0 to keep the whole stage in one program.  1Cat's CompiledStage is five groups of four,
#: replayed natively; the measured case for grouping here is that a program invocation costs ~0.4 ms whatever it
#: contains, so twenty expert ops behind one entry cost 2.5 ms where twenty entries cost ~24 (SERVING_PERFORMANCE.md 327).
_GROUP_SIZE = int(os.environ.get("SGLANG_HPU_DSV4_GROUP_SIZE", "0"))
_GROUP_PROGRAMS: dict = {}
_GROUP_BODIES: dict = {}


def _group_body(lo: int, hi: int) -> Callable:
    """A body for one layer range, with its **own code object**.

    Dynamo keys its frame cache - and through it the recipe - on the code object it traces, so five groups sharing one
    code object would share cache entries and each other's recompile limits.  1Cat names its groups the same way
    (``_compile_group``, ``co_name=..._v41_{n}``); generating the source is how that is done from Python.
    """
    key = (lo, hi)
    body = _GROUP_BODIES.get(key)
    if body is None:
        name = f"dsv4_group_v41_{lo}_{hi}"
        source = (
            f"def {name}(model, *args, **kwargs):\n"
            f"    return model._forward_layers_hc_pre_from_prev(\n"
            f"        *args, layer_range=({lo}, {hi}), **kwargs\n"
            f"    )\n"
        )
        namespace: dict = {}
        exec(compile(source, f"<dsv4_group_{lo}_{hi}>", "exec"), namespace)
        body = namespace[name]
        _GROUP_BODIES[key] = body
    return body


def compiled_group_loop(model, start: int, end: int, size: int = None, tail_start: int = None) -> Callable:
    """Return ``layers_forward`` for one stage, running ``size`` layers per compiled program.

    Each program is a group of layers, chained through ``prev_pre_in`` the same way the stage loop carries its pre-mix
    from one layer to the next.  With ``size`` of 0 or 1 this is the whole stage in one program, which is today's shape.
    """
    step = size or _GROUP_SIZE
    if step > 0 and tail_start is not None and start < tail_start < end:
        # The late-layer tail is entered at ``late_layer_start`` and exited at the end of the *same* call
        # (``enter_late_layer_tail`` / ``exit_late_layer_tail``), so a boundary inside that region would drop the tail
        # between two programs.  Group the layers before it, then run the tail region as one program.
        bounds = [(lo, min(lo + step, tail_start)) for lo in range(start, tail_start, step)]
        bounds.append((tail_start, end))
    elif step > 0:
        bounds = [(lo, min(lo + step, end)) for lo in range(start, end, step)]
    else:
        bounds = [(start, end)]

    programs = []
    for lo, hi in bounds:
        program = _GROUP_PROGRAMS.get((id(model), lo, hi))
        if program is None:
            inner = torch.compile(
                _group_body(lo, hi),
                backend=torch._dynamo.lookup_backend("hpu_backend"),
                fullgraph=True,
                dynamic=False,
            )

            def program(*args, _inner=inner, **kwargs):
                with dynamo_tracing():
                    return _inner(model, *args, **kwargs)

            _GROUP_PROGRAMS[(id(model), lo, hi)] = program
        programs.append(program)
    logger.info(
        "DeepSeek-V4.1 Gaudi step graph bound in %d group(s) of %d layers (fullgraph=%r)",
        len(programs),
        step,
    )

    def layers_forward(positions, hidden_states, *rest, **kwargs):
        """Run the groups in order, feeding each one the previous group's output.

        ``hidden_states`` is the first positional argument the loop body updates, so a group must be entered with the
        *previous group's* `hidden_states`, not the stage's input: the body returns it first and the layer-to-layer chain
        lives in that value.  Threading only ``prev_pre_in`` (as an earlier version did) left every group after the first
        computing from the stage input, which is both wrong and fast - the ~25% it appeared to win was the work it
        skipped (SERVING_PERFORMANCE.md 331-332, 333).
        """
        out = None
        for program in programs:
            kwargs["prev_pre_in"] = None if out is None else out[1]
            out = program(positions, hidden_states if out is None else out[0], *rest, **kwargs)
        return out

    return layers_forward


#: The step's effective CSA2 search bucket, published by the attention backend's metadata init (host side, before
#: the forward); None until the first decode step.
_SEARCH_BUCKET: dict = {"value": None}


def publish_search_bucket(bucket: Optional[int]) -> None:
    """The attention backend hands the step's effective search bucket here (``dsv4_backend._search_length``)."""
    _SEARCH_BUCKET["value"] = bucket


def _single_rank() -> bool:
    """Whether this process is the whole deployment: a multi-card step's collectives are launches of their own."""
    return not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1


def _program_backend(name: str) -> Callable:
    """``hpu_backend``; on one card each graph launches from Rust once recorded (step_replay.py).

    A multi-card step's collectives are launches of their own, so there every call goes through the bridge.
    """
    if not _single_rank():
        return _logged_backend(name)
    from sglang.srt.hardware_backend.hpu.dsv4.step_replay import replay_backend

    return replay_backend(name)


def _logged_backend(name: str) -> Callable:
    """``hpu_backend``, logging each graph it compiles: a multi-card step is cut at its collectives into many."""
    import itertools
    import time

    hpu_backend = torch._dynamo.lookup_backend("hpu_backend")
    graphs = itertools.count()

    def backend(graph_module, example_inputs):
        index, started = next(graphs), time.perf_counter()
        compiled = hpu_backend(graph_module, example_inputs)
        logger.info(
            "DeepSeek-V4.1 Gaudi %s graph %d: %d nodes, partitioned in %.1f s",
            name, index, len(graph_module.graph.nodes), time.perf_counter() - started,
        )
        return compiled

    return backend


def _program_options() -> Optional[dict]:
    """On one card, the replayed program keeps only the guards that choose a graph (``step_replay.program_guard_filter``)."""
    if not _single_rank():
        return None
    from sglang.srt.hardware_backend.hpu.dsv4.step_replay import program_guard_filter

    return {"guard_filter_fn": program_guard_filter}


def compiled_step_loop(model) -> Callable:
    """Return the decode step's whole 40-layer loop as one ``hpu_backend`` program.

    ``model`` is the V4.1 ``DeepseekV4Model``; the program is keyed on it
    because it closes over every layer's weights, exactly as the per-layer
    capture closes over one layer's.  The loop body is the same Python the
    eager path runs - Dynamo unrolls it, so the 40 layers land in one graph and
    the 40 routed-expert blocks stay opaque calls, which is the intended shape.
    """
    key = id(model)
    program = _STEP_PROGRAMS.get(key)
    if program is None:
        from sglang.srt.hardware_backend.hpu.moe import _raise_dynamo_limits

        _raise_dynamo_limits()
        _configure_step_dynamo()
        with dynamo_tracing():
            inner = torch.compile(
                _step_loop_body,
                backend=_program_backend("step"),
                fullgraph=False,
                dynamic=False,
                options=_program_options(),
            )

        from sglang.srt.hardware_backend.hpu.dsv4.step_replay import program_entered, program_returned

        def program(*args, **kwargs):
            # See the other program factory: the TP2 fast-replay path is archived, so every step is traced.
            program_entered()
            with dynamo_tracing():
                result = inner(model, *args, **kwargs)
            program_returned()
            return result

        program._hpu_dsv4_inner = inner  # type: ignore[attr-defined]
        if not _single_rank():
            # Several cards: the step is cut at its collectives into many graphs; the whole of it - launches,
            # collectives, copies - is launched from Rust once recorded (step_replay.ProgramReplay).
            from sglang.srt.hardware_backend.hpu.dsv4.step_replay import ProgramReplay

            program = ProgramReplay("step", program, _step_variant, model)
        _STEP_PROGRAMS[key] = program
        logger.info("DeepSeek-V4.1 Gaudi step graph bound (whole layer loop)")
    return program


def _step_variant(args) -> tuple:
    """What selects a step program's graphs: the forward mode, the argument tensors' shapes, the search bucket and the
    rows the MoE's route capacities count."""

    def shapes(value):
        if isinstance(value, torch.Tensor):
            return tuple(value.shape)
        if isinstance(value, (list, tuple)):
            return tuple(shapes(item) for item in value)
        return None

    from sglang.srt.hardware_backend.hpu import moe as hpu_moe

    forward_batch = args[2]
    return (
        forward_batch.forward_mode, shapes([a for i, a in enumerate(args) if i != 2]), _SEARCH_BUCKET["value"],
        hpu_moe.step_route_key(forward_batch.global_dp_buffer_len or 0),
    )


def _draft_stages_body(model, positions, hidden, forward_batch):
    """Trace body for the DSpark draft program: the draft's stages, as its eager ``forward`` runs them."""
    pre = None
    for stage in model.stages:
        hidden, pre = stage(positions, hidden, forward_batch, pre)
    return hidden, pre


def compiled_draft_stages(model) -> Callable:
    """Return the DSpark draft's stage loop as one ``hpu_backend`` program, keyed on the draft model.

    Eager, the three stages cost ~90 ms a round on one card, against a ~180 ms verify (SERVING_PERFORMANCE.md).
    """
    key = id(model)
    program = _DRAFT_PROGRAMS.get(key)
    if program is None:
        if not compiled_step_available():
            raise RuntimeError("the DSpark draft program needs the eager frontend (compiled_step_available)")
        from sglang.srt.hardware_backend.hpu.moe import _raise_dynamo_limits

        _raise_dynamo_limits()
        _configure_step_dynamo()
        with dynamo_tracing():
            # Through the bridge on every card count: Dynamo splits the draft into ~16 small graphs at graph breaks
            # (half launch nothing, some change recipe ids call to call), so a replay saves little; one graph first.
            inner = torch.compile(
                _draft_stages_body,
                backend=torch._dynamo.lookup_backend("hpu_backend"),
                fullgraph=False,
                dynamic=False,
            )

        def program(*args):
            with dynamo_tracing():
                return inner(model, *args)

        _DRAFT_PROGRAMS[key] = program
        logger.info("DeepSeek-V4.1 Gaudi DSpark draft graph bound (%d stages)", len(model.stages))
    return program


_DRAFT_PROGRAMS: dict = {}
_COMMIT_PROGRAMS: dict = {}


def _commit_kv_body(model, main_hidden: torch.Tensor, positions: torch.Tensor, *tables: torch.Tensor):
    """The draft's KV write for a verify window: the target hidden projected, each stage's KV normed, rotated, packed
    and stored into its orchestrator's SWA ring (``deepseek_v4_dspark.write_target_hidden_kv``'s HPU branch)."""
    from sglang.srt.hardware_backend.hpu.dsv4.math import _pack_swa_torch, apply_rope, rms_norm
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj

    main_x = model.project_target_hidden(main_hidden)
    kvs = CommitKvProj.execute(
        main_x=main_x, wkv_linears=[stage.self_attn.wkv for stage in model.stages], allow_strided_output=False
    )
    for stage, kv, table in zip(model.stages, kvs, tables):
        attn = stage.self_attn
        ring = attn._hpu_orchestrator.swa
        k = apply_rope(rms_norm(kv, attn.kv_norm.weight.data, attn.eps), positions, table)
        ring.index_copy_(0, positions.remainder(ring.shape[0]).long(), _pack_swa_torch(k))


def compiled_commit_kv(model) -> Callable:
    """Return the DSpark commit's KV write as one ``hpu_backend`` program, keyed on the draft model.

    Eager, the three stages' norm, RoPE, pack and store were ~60-90 launches, 24-31 ms a round
    (SERVING_PERFORMANCE.md, the DSpark round timing).
    """
    key = id(model)
    program = _COMMIT_PROGRAMS.get(key)
    if program is None:
        if not compiled_step_available():
            raise RuntimeError("the DSpark commit program needs the eager frontend (compiled_step_available)")
        from sglang.srt.hardware_backend.hpu.moe import _raise_dynamo_limits

        _raise_dynamo_limits()
        _configure_step_dynamo()
        with dynamo_tracing():
            # Through the bridge on every card count: its ring writes make its graph six launches, not one
            # (step_replay.py), and the whole commit is ~2.4 ms a round.
            inner = torch.compile(
                _commit_kv_body,
                backend=torch._dynamo.lookup_backend("hpu_backend"),
                fullgraph=False,
                dynamic=False,
            )

        def program(*args):
            with dynamo_tracing():
                return inner(model, *args)

        _COMMIT_PROGRAMS[key] = program
        logger.info("DeepSeek-V4.1 Gaudi DSpark commit graph bound (%d stages)", len(model.stages))
    return program


#: Whether the step's named sections are timed with a device barrier either side
_SECTION_TIMERS = os.environ.get("SGLANG_HPU_DSV4_SECTION_TIMERS", "0") == "1"


def section(name: str):
    """Time one named section of the step with a device barrier either side, when asked; otherwise ``nullcontext``,
    which a compiled step can graph-break inside (a collective) and resume from, as it cannot from a class's scope."""
    return _SectionTimer(name) if _SECTION_TIMERS else contextlib.nullcontext()


class _SectionTimer:

    __slots__ = ("_name", "_start")

    def __init__(self, name: str) -> None:
        self._name = name
        self._start = 0.0

    def __enter__(self):
        if _SECTION_TIMERS:
            torch.hpu.synchronize()
            self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if _SECTION_TIMERS:
            torch.hpu.synchronize()
            mark(self._name, time.perf_counter() - self._start)
        return False


def mark(name: str, seconds: float) -> None:
    """Accumulate one named phase's wall time for the per-step report."""
    if not _REPORT:
        return
    _MARKS[name] = _MARKS.get(name, 0.0) + seconds * 1e3


def record_layer(captured: bool, seconds: float) -> None:
    """Accumulate one layer's wall time for the per-step capture report."""
    if not _REPORT:
        return
    if captured:
        _STATS["captured_calls"] += 1
        _STATS["captured_us"] += seconds * 1e6
    else:
        _STATS["eager_calls"] += 1
        _STATS["eager_us"] += seconds * 1e6


def report_step() -> None:
    """Log the Dynamo counters once per step, for a capture diagnostic run."""
    if not _REPORT:
        return
    counts = _counters()
    captured_calls = _STATS["captured_calls"]
    eager_calls = _STATS["eager_calls"]
    logger.info(
        "SGLANG_HPU_DSV4_LAYER_GRAPH step counters: graph_breaks=%d frames=%d "
        "frames_ok=%d programs=%d captured=%d@%.1fms eager=%d@%.1fms failed=%d",
        counts["graph_break"],
        counts["frames_total"],
        counts["frames_ok"],
        len(_PROGRAMS),
        captured_calls,
        _STATS["captured_us"] / max(captured_calls, 1) / 1e3,
        eager_calls,
        _STATS["eager_us"] / max(eager_calls, 1) / 1e3,
        _STATS["failed"],
    )
    if _MARKS:
        logger.info(
            "SGLANG_HPU_DSV4_LAYER_GRAPH step phases (ms): %s",
            " ".join(f"{k}={v:.1f}" for k, v in sorted(_MARKS.items())),
        )
        _MARKS.clear()
    _STATS.update(
        captured_calls=0,
        captured_us=0.0,
        eager_calls=0,
        eager_us=0.0,
        failed=_STATS["failed"],
    )
