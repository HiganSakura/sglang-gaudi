"""Host phase tracing for V4.1, with percent-encoded phase schemas.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_diagnostics.py`` (63 lines).
See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Small, but it contains two decisions that are easy to get wrong when reimplementing.

**Percent-encoding exists because of a real exporter bug.** Some activity-profiler
builds concatenate phase names into JSON without escaping embedded quotes, and a request
id or phase name containing a quote then produces unparseable output. Encoding every
field value with `safe='._-'` keeps the exporter valid regardless of what the values
contain. The decoder round-trips and re-types the numeric fields, so the schema survives
a round trip rather than being write-only.

**When tracing is disabled it returns the original function object.** Not a wrapper that
checks a flag and calls through — the *original object*, so no timed-path wrapper, no
context lookup, no event and no per-call environment read is introduced. That matters
for a host-bound step: a tracing decorator that always wraps costs a dict merge and a
`record_function` per call even when nobody is looking.

**And it records honestly.** Missing native identifiers stay null, because host context
does not prove ownership of a device stall or completion of a collective. That is the
same discipline this tree arrived at the hard way: a marker firing is not evidence that
the thing it names is the thing that happened.
"""

from __future__ import annotations

import hashlib
import os
from contextvars import ContextVar
from functools import wraps
from urllib.parse import quote, unquote

_PHASE_PREFIX = "dsv41_phase:v1;"
_ENV_TRACE = "SGLANG_HPU_DSV41_PHASE_TRACE"
_TYPED_FIELDS = ("rank", "stage", "generation", "next_packet_slot")

_context: ContextVar[dict | None] = ContextVar("dsv41_diagnostic_context", default=None)


def phase_name(fields: dict) -> str:
    """Encode fields as a phase name an activity profiler can carry safely."""
    return _PHASE_PREFIX + ";".join(
        f"{key}={quote(str(value), safe='._-')}" for key, value in sorted(fields.items())
    )


def phase_fields(name: str) -> dict:
    """Decode a phase name produced by :func:`phase_name`."""
    if not name.startswith(_PHASE_PREFIX):
        raise ValueError("Unsupported host phase schema")
    result = dict(
        field.split("=", 1) for field in name.removeprefix(_PHASE_PREFIX).split(";")
    )
    for key, value in result.items():
        decoded = unquote(value)
        result[key] = None if decoded == "None" else decoded
        if key in _TYPED_FIELDS and result[key] is not None:
            result[key] = int(result[key])
    return result


def trace_phase(function):
    """Wrap ``function`` in a phase span, or return it unchanged when disabled."""
    # Return the original function when disabled: no timed-path wrapper, context
    # lookup, event or per-call environment lookup is introduced.
    if os.environ.get(_ENV_TRACE, "0") != "1":
        return function

    @wraps(function)
    def recorded(self, *args, **kwargs):
        import torch

        if function.__name__ == "execute_model":
            scheduled = args[0] if args else kwargs["scheduled"]
            request = next(iter(scheduled.num_scheduled_tokens), "")
            rank = torch.distributed.get_rank()
            packed = self.pp.packed
            _context.set(
                {
                    "rank": rank,
                    "stage": rank // 2,
                    "generation": self.pp.generation + 1,
                    "request": hashlib.sha256(request.encode()).hexdigest()[:16],
                    "next_packet_slot": (
                        packed.generation % len(packed.packets) if packed else None
                    ),
                }
            )
        fields = dict(
            _context.get() or {},
            phase=function.__qualname__,
            segment=None,
            collective=None,
            completion_event=None,
        )
        # Missing native identifiers stay null; host context does not prove ownership
        # of a device stall or completion of a collective.
        name = phase_name(fields)
        with torch.profiler.record_function(name):
            return function(self, *args, **kwargs)

    return recorded
