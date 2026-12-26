"""Bounding the Habana lazy-mode graph for the Gaudi backend.

**Which frontend the served deployment runs.** This file used to claim that the
routed-expert path "only exists in the Habana *lazy* frontend" and that "a V4.1
Gaudi server runs with ``PT_HPU_LAZY_MODE=1``".  Both are wrong for the server
that is actually on the host: ``STEP_LATENCY_NOTES.md`` 6.36 reads
``PT_HPU_LAZY_MODE=0`` out of the running process's environ while it serves
coherently at 1.93 tok/s, and ``moe.py`` has a routed-expert path for *each*
frontend - the lazy one calls the fused operator directly, the eager one goes
through ``_compiled_mxfp4_moe`` inside ``dynamo_tracing``.  The
``frontend_blocklist: [eager]`` citation could not be found in the installed
bridge (``habana_frameworks`` 1.24.1) and is dropped rather than repeated.

Lazy mode accumulates every op into one pending graph until something forces a
sync, and the bridge packs that graph's tensor inputs into a
``CompleteArgumentSpec`` with a 16-bit dimension budget
(``torch/csrc/jit/runtime/argument_spec.h``: ``total_dims < 65535``). A V4.1
decoder owns thousands of parameter tensors, so a whole-forward graph exceeds
that budget and the launch thread dies on the first sync after a cold start -
surfacing as ``RuntimeError: The number of dims cannot be packed into
CompleteArgumentSpec:65536`` on an unrelated Python line, or as a bare SIGSEGV.
Flushing before the graph can grow that large keeps every launch inside the
budget.

The helpers gate on the process mode, so an eager deployment never calls into
``habana_frameworks`` from here.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Iterator, Optional

import torch

from sglang.srt.utils import is_hpu

logger = logging.getLogger(__name__)

_LAZY_MODE_ENV = "PT_HPU_LAZY_MODE"
_LAZY_MODE_ON = "1"
_COMPILE_DISABLE_ENV = "TORCH_COMPILE_DISABLE"


# Resolved once rather than per call.  ``lazy_mode_enabled`` is read by
# ``flush_lazy_graph``, by the native-operator wrapper (``native.py``) and by
# the routed-expert frontend choice (``moe.py``), and the decode step capture
# traces bodies that call all three, so every read is inside a capture.  Both
# host constructs here are graph breaks on that path: ``is_hpu`` is
# ``@lru_cache``-d, but Dynamo ignores the cache and inlines the body, so the
# ``find_spec("habana_frameworks")`` probe runs again at trace time; and the
# ``os.environ`` read is untraceable outright (TRACE_RISK_SWEEP R2 and R4).
# Neither answer can change after the process starts - the launcher sets
# ``PT_HPU_LAZY_MODE`` before import and the contract pins it - so a cached
# value is the same value, not a stale one.  Resolving on the first call keeps
# the honest ordering: ``ModelRunner.initialize`` calls ``flush_lazy_graph``
# right after ``load_model``, before any capture traces, so the cache is warm
# by the time the loop body is compiled.
#
# This comment used to say ``flush_lazy_graph`` runs "once per decoder layer
# (``models/deepseek_v4.py``)".  It does not: there is no call in that file.
# The calls are at model load (the attention and MoE weight preloads in
# ``attention/dsv4_backend.py``) and at scheduler/worker boundaries - which is
# also why a flush never lands inside the captured loop.
_LAZY_MODE: Optional[bool] = None


def lazy_mode_enabled() -> bool:
    """Whether this process runs the Habana lazy frontend (resolved once)."""
    global _LAZY_MODE
    if _LAZY_MODE is None:
        _LAZY_MODE = is_hpu() and os.environ.get(_LAZY_MODE_ENV, "0") == _LAZY_MODE_ON
    return _LAZY_MODE


def flush_lazy_graph(label: str = "") -> None:
    """Materialize the pending lazy graph, if this process has one.

    Call often enough that no single launch exceeds the bridge's 16-bit
    argument-spec dimension budget; see the module docstring for why.

    ``mark_step`` only *enqueues* the graph.  Making this block with
    ``htorch.hpu.synchronize()`` cleared the engram wall but surfaced the next
    scope immediately, at forty synchronizations per token
    (``dsv4/STEP_LATENCY_NOTES.md`` 6.81) - so the defect it exposed is real and the
    cure is not here.
    """
    if not lazy_mode_enabled():
        return
    # Diagnostic gate.  Every call is a ``mark_step``, and 6.144 records that the
    # ValidateSync failure surfaces at whichever synchronisation comes first and
    # *moves with the code* - so silencing them separates two different questions
    # that have been conflated: "one of these sync points is placed wrongly" from
    # "the graph contains an unbound ``hpu::input`` and will fail wherever it is
    # synced".  Off by default; nothing on the serving path sets it.
    # The value is a comma-separated list of labels to suppress, so a single
    # sync point can be silenced without the others (an empty value suppresses
    # all of them).  6.145 measured that suppressing all of them removes the
    # pool-on ValidateSync failure but lets the graph grow into an allocation
    # failure, so the next question is *which* one fails.
    _suppress = os.environ.get("SGLANG_HPU_DSV4_FLUSH_OFF")
    if _suppress is not None:
        _labels = [x for x in _suppress.split(",") if x]
        if not _labels or label in _labels:
            return
    import habana_frameworks.torch as htorch

    htorch.core.mark_step()


@contextlib.contextmanager
def dynamo_tracing() -> Iterator[None]:
    """Re-enable dynamo tracing for one capture inside an eager-only process.

    The Gaudi contract pins ``TORCH_COMPILE_DISABLE=1`` because SGLang's
    pointwise ``@torch.compile`` helpers do not survive the Gaudi2 backend, and
    dynamo re-reads both the environment variable and its own ``disable`` flag
    at every trace.  A region that genuinely wants a compiled program (the
    MXFP4 MoE program, the decode graph) lifts them only for its own capture.
    """
    previous_env = os.environ.get(_COMPILE_DISABLE_ENV)
    previous_config = torch._dynamo.config.disable
    os.environ[_COMPILE_DISABLE_ENV] = "0"
    torch._dynamo.config.disable = False
    try:
        yield
    finally:
        torch._dynamo.config.disable = previous_config
        if previous_env is None:
            del os.environ[_COMPILE_DISABLE_ENV]
        else:
            os.environ[_COMPILE_DISABLE_ENV] = previous_env
