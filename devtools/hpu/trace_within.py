#!/usr/bin/env python3
"""Attribute self-time inside one span of a chrome trace.

STEP_LATENCY_NOTES.md 6.334 split the step into four spans and found
model_forward holds 45.1 of 51.9 ms. Nothing has broken that span down except
the STEP_REPLAY timer, which 6.332 discredited -- it brackets a host call while
device work is outstanding, and inserts a synchronize the deployment lacks.

A CPU trace already contains the answer: every record_function and every
profiled call, with timestamps. This finds the intervals of a named span and
ranks what runs inside them by *self* time -- wall time minus time attributed
to nested children -- so a parent that merely contains the work does not
outrank the work.

  devtools/hpu/trace_within.py TRACE --span TpModelWorker.model_forward

Reads the trace produced by host_span_probe.py; takes no position on what the
step is made of beyond what the profiler recorded.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics


def load(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        return json.load(fh)


def complete_events(trace: dict) -> list[dict]:
    """Complete ("X") events only: they carry both ts and dur."""
    out = []
    for ev in trace.get("traceEvents", ()):
        if ev.get("ph") == "X" and ev.get("dur") is not None and "ts" in ev:
            out.append(ev)
    return out


def direct_children(
    events: list[dict], lo: float, hi: float, pid: object, tid: object
) -> list[dict]:
    """The outermost events strictly inside [lo, hi] on one thread.

    Only depth-1 children, so the result partitions the span: their durations
    are disjoint and sum to at most its length, and the remainder is the
    parent's own time. An earlier version tried to compute self time for every
    nested event by subtracting children found with a stack; it mis-assigned
    overlapping intervals, produced negative self times, and printed rows that
    summed to more than the total they were printed under. Depth-1 inclusive
    time answers "what is the span made of" without that machinery.
    """
    inside = [
        e
        for e in events
        if e.get("pid") == pid
        and e.get("tid") == tid
        and e["ts"] >= lo
        and e["ts"] + e["dur"] <= hi
        and not (e["ts"] == lo and e["ts"] + e["dur"] == hi)
    ]
    inside.sort(key=lambda e: (e["ts"], -e["dur"]))
    top: list[dict] = []
    covered_to = lo
    for ev in inside:
        if ev["ts"] >= covered_to:
            top.append(ev)
            covered_to = ev["ts"] + ev["dur"]
    return top


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--span", default="TpModelWorker.model_forward")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument(
        "--skip",
        type=int,
        default=1,
        help="leading occurrences to drop; the first pays a recipe compile",
    )
    args = ap.parse_args()

    events = complete_events(load(args.trace))
    spans = sorted(
        (e for e in events if e.get("name") == args.span), key=lambda e: e["ts"]
    )[args.skip :]
    if not spans:
        print(f"span {args.span!r} not found in trace")
        return 1

    durs = [s["dur"] for s in spans]
    print(f"{args.span}: n={len(spans)}  median {statistics.median(durs)/1000:.2f} ms")

    # Per-step lists, reduced with a median to match how the span itself is
    # reported. Means here disagree with the span's median by the cost of the
    # first steps' recipe compiles, which is how an earlier version printed a
    # child larger than its parent.
    per_step: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for s in spans:
        kids = direct_children(
            events, s["ts"], s["ts"] + s["dur"], s.get("pid"), s.get("tid")
        )
        step_tot: dict[str, float] = {}
        for ev in kids:
            name = ev.get("name", "?")
            step_tot[name] = step_tot.get(name, 0.0) + ev["dur"]
            counts[name] = counts.get(name, 0) + 1
        for name, tot in step_tot.items():
            per_step.setdefault(name, []).append(tot)

    n = len(spans)
    print(f"\n{'per step':>9s} {'calls':>7s}  direct child (inclusive)")
    med = {k: statistics.median(v) for k, v in per_step.items()}
    for name, m in sorted(med.items(), key=lambda kv: -kv[1])[: args.top]:
        # Untruncated: these names are what you pass back in as --span to
        # drill another level, so cutting them makes the tool unusable.
        print(f"{m/1000:9.2f}ms {counts[name]/n:7.1f}  {name}")
    acct = sum(med.values()) / 1000
    span_ms = statistics.median(durs) / 1000
    print(f"\n{'accounted':62s} {acct:9.2f}ms")
    print(f"{'unaccounted (the span\'s own time)':62s} {span_ms - acct:9.2f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
