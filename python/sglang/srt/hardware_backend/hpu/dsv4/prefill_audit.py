"""Opt-in prefill span tracing and state handoff audit.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_prefill_event_trace.py``
(101 lines) and ``deepseek_v41_state_audit.py`` (69 lines).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Both are diagnostics, and both are written with a discipline this tree spent many rounds
learning: **they state what they do not measure.**  Three claims are recorded in the
output itself rather than left to the reader:

* **`clock_contract`** — HPU event offsets share one rank-local anchor and host
  timestamps use `CLOCK_MONOTONIC`; **cross-rank device clocks are not assumed
  synchronised.**
* **`scope`** — "current-stream Prefill spans; not hardware kernels or a non-profiled
  throughput qualification."  A span is not a kernel, and a trace is not a benchmark.
* **`purpose`/`device_scope`** in the verify timing — "diagnostic markers; not an
  uninstrumented performance qualification."

`verify_timing.py` is **not** ported: it reads the native bridge out of
``torch._vllm_gaudi_tp2_fused_ar_norm_runtime[0]`` and needs its
``verify_phase_marker``/``verify_synchronize_phases`` API, which this tree does not have.

**The tracing is off unless explicitly enabled** (`SGLANG_HPU_DSV41_PREFILL_EVENT_TRACE`),
requires 8192+ tokens to arm, and is capped by a record limit — so a steady-state timing
window never pays for it.  The audit likewise runs only when explicitly enabled and its
host copies and file writes are stated to be outside such a window.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

_ENV_TRACE = "SGLANG_HPU_DSV41_PREFILL_EVENT_TRACE"
_ENV_LIMIT = "SGLANG_HPU_DSV41_PREFILL_EVENT_TRACE_LIMIT"
_ENV_EVIDENCE = "SGLANG_HPU_DSV41_RUN_EVIDENCE"
_ARM_TOKENS = 8192

_active = None
_completed = 0


def begin(request_id, generation, tokens, pp_rank, tp_rank) -> bool:
    """Arm a trace for this worker, or return False without side effects."""
    global _active
    if not os.environ.get(_ENV_TRACE) or tokens < _ARM_TOKENS:
        return False
    if _active is not None:
        raise RuntimeError("A Prefill event trace already owns this worker")
    limit = int(os.environ.get(_ENV_LIMIT, "1"))
    if _completed >= limit:
        return False
    anchor = torch.hpu.Event(enable_timing=True)
    anchor_host_before = time.perf_counter_ns()
    anchor.record()
    anchor_host_after = time.perf_counter_ns()
    _active = dict(
        request_id=request_id,
        generation=generation,
        tokens=tokens,
        pp_rank=pp_rank,
        tp_rank=tp_rank,
        anchor=anchor,
        anchor_host_before_ns=anchor_host_before,
        anchor_host_after_ns=anchor_host_after,
        spans=[],
        started_ns=anchor_host_before,
    )
    return True


@contextmanager
def span(name, layer=None, rows=None):
    trace = _active
    if trace is None:
        yield
        return
    start = torch.hpu.Event(enable_timing=True)
    end = torch.hpu.Event(enable_timing=True)
    host_start = time.perf_counter_ns()
    start.record()
    item = dict(
        name=name, layer=layer, rows=rows, start=start, end=end, host_start_ns=host_start
    )
    trace["spans"].append(item)
    try:
        yield
    finally:
        end.record()
        item["host_end_ns"] = time.perf_counter_ns()


def finish() -> None:
    """Close the trace and write it, stating what the numbers do and do not mean."""
    global _active, _completed
    trace, _active = _active, None
    if trace is None:
        return
    end = torch.hpu.Event(enable_timing=True)
    end.record()
    end.synchronize()
    anchor = trace.pop("anchor")
    rows = trace.pop("spans")
    trace["device_ms"] = anchor.elapsed_time(end)
    trace["finished_ns"] = time.perf_counter_ns()
    trace["schema"] = 1
    trace["clock_contract"] = (
        "HPU event offsets share one rank-local anchor; host timestamps use "
        "CLOCK_MONOTONIC. Cross-rank device clocks are not assumed synchronized."
    )
    trace["scope"] = (
        "Diagnostic current-stream Prefill spans; not hardware kernels or a "
        "non-profiled throughput qualification"
    )
    trace["spans"] = []
    for item in rows:
        start = item.pop("start")
        stop = item.pop("end")
        item["device_start_ms"] = anchor.elapsed_time(start)
        item["device_end_ms"] = anchor.elapsed_time(stop)
        item["device_duration_ms"] = item["device_end_ms"] - item["device_start_ms"]
        trace["spans"].append(item)
    destination = os.environ[_ENV_TRACE]
    directory = (
        Path(os.environ[_ENV_EVIDENCE]) / "prefill-event-trace"
        if destination == "1"
        else Path(destination)
    )
    path = directory / (
        f"prefill-events-pp{trace['pp_rank']}-tp{trace['tp_rank']}-g{trace['generation']}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
    _completed += 1


def abort() -> None:
    global _active
    _active = None


def save_single_handoff(
    bank, slot, position, request_id, directory, *, engram_history=None
):
    """Persist the bounded, reconstructed state before the native handoff consumes it.

    This runs only when explicitly enabled for diagnosis.  Its host copies and file
    writes are outside a steady decode timing window.  Decoded mirrors are rebuilt from
    canonical packed pages by the caller immediately beforehand.  No additional device
    graph or state mutation is introduced by the audit.
    """
    if bank.single_owner != slot or bank.pending is not None:
        raise RuntimeError("State audit requires the completed native handoff")
    program, shared = bank.program, bank.program.shared
    tensors = {}

    def save(name, value):
        tensors[name] = value.detach().to(device="cpu", copy=True)

    save("block_table", shared.block_table)
    for layer in program.layers:
        attention = layer.attention
        for name in ("swa", "kv_history", "score_history"):
            value = getattr(attention, name, None)
            if value is not None:
                save(f"layer{layer.layer}.{name}", value)
        if hasattr(shared, "decoded_swa"):
            offset = attention.decoded_swa_offset
            save(
                f"layer{layer.layer}.decoded_swa",
                shared.decoded_swa[offset : offset + 256],
            )
    mirrors_complete = True
    for source, cache in shared.sources.items():
        count = position // cache.ratio
        for name in ("decoded_main", "decoded_index_hot"):
            value = getattr(cache, name, None)
            if value is None or count > value.shape[0]:
                mirrors_complete = False
                continue
            save(f"source{source}.{name}", value[:count])
    import hashlib

    fingerprint = hashlib.sha256(request_id.encode()).hexdigest()[:20]
    path = Path(directory) / (
        f"request-{fingerprint}-pp{program.pp_rank}-tp{program.tp_rank}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "request_id": request_id,
        "position": position,
        "pp_rank": program.pp_rank,
        "tp_rank": program.tp_rank,
        "slot": slot.index,
        "mirrors_complete": mirrors_complete,
        "engram_history": engram_history,
    }
    torch.save({"metadata": metadata, "tensors": tensors}, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
