"""Scoped handoff of a decoder's HC post operands to deferred MoE finalize."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class MhcPostFusion:
    residual: torch.Tensor
    post: Optional[torch.Tensor]
    comb: Optional[torch.Tensor]
    stats_stream: Optional[torch.cuda.Stream]
    output: Optional[torch.Tensor] = None
    pre: Optional[torch.Tensor] = None
    norm_weight: Optional[torch.Tensor] = None
    norm_eps: float = 0.0
    normalized: Optional[torch.Tensor] = None
    quantized: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    combine_only: bool = False
    combined: Optional[torch.Tensor] = None
    overlap_only: bool = False
    record_stats: Optional[
        Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ] = None

    def start_stats_before_all_reduce(self):
        if self.overlap_only and self.record_stats is not None:
            assert self.stats_stream is not None
            self.stats_stream.wait_stream(torch.cuda.current_stream())
            self.materialize_stats()

    def materialize_stats(self):
        # Record after the main parent; graph replay must keep the join on the
        # main stream.
        if self.record_stats is not None:
            self.pre, self.post, self.comb = self.record_stats()
            self.record_stats = None


_current: ContextVar[Optional[MhcPostFusion]] = ContextVar("moe_mhc_post", default=None)

# True only between a scope's __enter__ and __exit__.  Guarding on it keeps ``ContextVar.get`` out of the traced region
# whenever no scope is open, which is every step of a TP2 x PP2 deployment.
_active = False


def current_mhc_post_fusion():
    """The state for the current scope, or ``None`` when no scope is open.

    The ``ContextVar`` is only consulted while a scope is actually open.  Its default is ``None``, so the two are
    equivalent, and skipping the read when nothing is scoped removes the one call Dynamo cannot trace:

        Unsupported method call
          Explanation: Dynamo does not know how to trace method `get` of class `ContextVar`

    That call was the primary graph break of every decoder layer - ~25 breaks, nearly every break the decode step had
    left (SERVING_PERFORMANCE.md 295-302).  It was also breaking on a constant: both scope sites require
    ``tp_size == 4`` (``deepseek_v4.py:4069``, ``:4085``), so on TP2 x PP2 the answer here is always ``None``.
    """
    if not _active:
        return None
    return _current.get()


class use_mhc_post_fusion:
    """Scoped ContextVar set/reset for the duration of one MoE call.

    Written as a class rather than ``@contextmanager`` on purpose: Dynamo cannot trace a
    generator-based context manager that mutates a ContextVar, and it reports the failure as

        Graph break in user code at mhc_post_fusion.py:48
        Graph break under GenericContextWrappingVariable

    once per decoder layer - which was the entire remaining graph-break count (SERVING_PERFORMANCE.md 295).  A class with
    plain ``__enter__``/``__exit__`` is inlined by Dynamo instead of becoming a boundary, so the scope costs nothing in
    the capture and behaves identically in eager.
    """

    __slots__ = ("_state", "_token", "_previous")

    def __init__(self, state):
        self._state = state
        self._token = None

    def __enter__(self):
        global _active
        self._token = _current.set(self._state)
        _active = True
        return None

    def __exit__(self, exc_type, exc, tb):
        global _active
        if self._token is not None:
            _current.reset(self._token)
            self._token = None
        _active = False
        return False
