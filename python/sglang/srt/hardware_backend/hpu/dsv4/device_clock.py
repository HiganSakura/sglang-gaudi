"""Device events of both PP stages on one clock (``SGLANG_HPU_DSV41_DEVICE_CLOCK``: a path with ``{rank}``).

Each rank records a reference device event, waits for it and notes the host time; a later event's absolute time is
that host time plus the device-measured gap from the reference.  Every rank shares the host clock, so the stages'
device events line up (SERVING_PERFORMANCE.md 500).  Diagnostic only: off unless the variable is set.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import torch

_PATH: Optional[str] = None
_FILE = None
_REF = None
_PENDING: list = []


def enabled() -> bool:
    global _PATH
    if _PATH is None:
        from sglang.srt.environ import envs

        _PATH = envs.SGLANG_HPU_DSV41_DEVICE_CLOCK.get() or ""
    return bool(_PATH)


def _reference():
    event = torch.hpu.Event(enable_timing=True)
    event.record(torch.hpu.current_stream())
    event.synchronize()
    return event, time.time()


def mark(name: str) -> None:
    """Record ``name`` at the current stream's position; resolved in batches of 128."""
    global _REF, _FILE
    if not enabled():
        return
    if _REF is None:
        _REF = _reference()
    event = torch.hpu.Event(enable_timing=True)
    event.record(torch.hpu.current_stream())
    _PENDING.append((name, event))
    if len(_PENDING) >= 128:
        event.synchronize()
        ref_event, ref_time = _REF
        if _FILE is None:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            _FILE = open(_PATH.replace("{rank}", f"pp{parallel.pp_rank}tp{parallel.tp_rank}"), "a")
        for label, pending in _PENDING:
            _FILE.write(f"{ref_time + ref_event.elapsed_time(pending) / 1e3:.6f} {label}\n")
        _FILE.flush()
        _PENDING.clear()
        # A fresh reference each batch keeps the device-to-host drift to one batch's worth.
        _REF = _reference()
