#!/usr/bin/env python3
"""Attribute the host time outside the model, against a server that is already up.

STEP_LATENCY_NOTES.md 6.314 closes the step budget to within ~10 ms: replay 31.9,
engram 3.0, embed/pre_layers/logits 2.0, and a remainder of roughly ten
milliseconds of scheduler, sampler and glue that has never been examined. That
remainder is the largest unmeasured block left in a 51.9 ms step.

The instrumentation for it already exists. managers/tp_worker.py wraps
init_new / model_forward / batch_result / sample in profile_range, and
utils/nvtx_utils.py:84 emits a torch record_function whenever a profiler is
active -- no CUDA required. So a CPU-only torch profiler over a few steady-state
decode steps reads those spans directly.

This drives the server's own /start_profile with activities=["CPU"], then reads
the chrome trace it writes and reports the spans. It never imports sglang and
never touches the serving path; point it at a warmed server.

  devtools/hpu/host_span_probe.py --port 8031 --steps 20

It composes with lazy_probe.sh's AFTER_UP_CMD hook, which runs after the
canaries and before teardown.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import statistics
import time
import urllib.error
import urllib.request

# The spans tp_worker.py declares, plus the model-side phases the capture layer
# marks. Anything else in the trace is reported only in the aggregate table.
NAMED_SPANS = (
    "TpModelWorker.init_new",
    "TpModelWorker.model_forward",
    "TpModelWorker.batch_result",
    "TpModelWorker.sample",
)


def _post(port: int, path: str, payload: dict | None, timeout: float):
    data = json.dumps(payload).encode() if payload is not None else b"{}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode(errors="replace")


def _generate(port: int, tokens: int, timeout: float) -> int:
    body = {
        "text": "Count slowly: one, two, three,",
        "sampling_params": {"max_new_tokens": tokens, "temperature": 0.0},
    }
    out = json.loads(_post(port, "/generate", body, timeout))
    return out.get("meta_info", {}).get("completion_tokens", 0)


def _load_trace(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        return json.load(fh)


def _durations(trace: dict) -> dict[str, list[float]]:
    """Collect complete-event durations (us) by name."""
    by_name: dict[str, list[float]] = {}
    for ev in trace.get("traceEvents", ()):
        # "X" is a complete event: it carries both ts and dur.
        if ev.get("ph") != "X":
            continue
        dur = ev.get("dur")
        if dur is None:
            continue
        by_name.setdefault(ev.get("name", "?"), []).append(float(dur))
    return by_name


def _report(by_name: dict[str, list[float]], top: int) -> None:
    print("\n=== named spans (tp_worker.py) ===")
    print(f"{'span':38s} {'n':>5s} {'median us':>11s} {'total ms':>10s}")
    for name in NAMED_SPANS:
        v = by_name.get(name)
        if not v:
            print(f"{name:38s} {'-':>5s} {'not in trace':>11s}")
            continue
        print(
            f"{name:38s} {len(v):5d} {statistics.median(v):11.0f} {sum(v)/1000:10.1f}"
        )

    print(f"\n=== top {top} by total CPU time ===")
    print(f"{'op':58s} {'n':>6s} {'total ms':>10s}")
    ranked = sorted(by_name.items(), key=lambda kv: -sum(kv[1]))[:top]
    for name, v in ranked:
        print(f"{name[:58]:58s} {len(v):6d} {sum(v)/1000:10.1f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--steps", type=int, default=20, help="decode steps to profile")
    ap.add_argument("--warmup-tokens", type=int, default=48)
    ap.add_argument("--out-dir", default="/tmp/host_span_probe")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Clear prior traces so the newest-file pick below cannot read a stale run.
    for stale in glob.glob(os.path.join(args.out_dir, "*.json*")):
        os.remove(stale)

    # Warm first: the first request pays a recipe compile (~52 s) that would
    # dominate any span it lands in.
    got = _generate(args.port, args.warmup_tokens, args.timeout)
    print(f"warmup produced {got} tokens")

    _post(
        args.port,
        "/start_profile",
        {
            "activities": ["CPU"],
            "num_steps": args.steps,
            "output_dir": args.out_dir,
            "profile_id": "host_span_probe",
        },
        60.0,
    )
    # num_steps stops the profile on its own, so no /stop_profile is needed; the
    # generate has to outlast it or the profiler never sees `steps` decodes.
    got = _generate(args.port, args.steps + 16, args.timeout)
    print(f"profiled run produced {got} tokens")

    deadline = time.time() + 180
    traces: list[str] = []
    while time.time() < deadline:
        traces = sorted(
            glob.glob(os.path.join(args.out_dir, "*.json*")), key=os.path.getmtime
        )
        # The writer appends; wait for the size to settle before parsing.
        if traces and os.path.getsize(traces[-1]) > 0:
            size = os.path.getsize(traces[-1])
            time.sleep(3)
            if os.path.getsize(traces[-1]) == size:
                break
        time.sleep(3)

    if not traces:
        print(f"no trace written under {args.out_dir}")
        return 1

    path = traces[-1]
    print(f"trace: {path}  ({os.path.getsize(path)/1e6:.1f} MB)")
    _report(_durations(_load_trace(path)), args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
