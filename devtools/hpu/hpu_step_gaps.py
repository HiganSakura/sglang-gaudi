"""Where the card idles between two replayed decode steps, from a torch-profiler trace with HPU activities (taken as in
``hpu_step_trace.py``): the device's runs of one recipe from the end of one step's long program run to the start of
the next one's, with every idle gap, and the host's Python calls of at least --min-us in the same window.

    python devtools/hpu/hpu_step_gaps.py /data/qwen4/prof [--boundary 2] [--min-us 20] [--match NAME ...]

A step's program is found by its longest recipe run (--long-us); the boundary is the gap between two of them.
"""

import argparse
import glob
import os

from hpu_step_trace import _load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--boundary", type=int, default=2, help="which step boundary (0 = first)")
    parser.add_argument("--long-us", type=float, default=2000.0, help="a step: device busy this long without a gap")
    parser.add_argument("--min-us", type=float, default=20.0, help="host calls shown from this duration")
    parser.add_argument("--match", nargs="*", default=[], help="show only host calls whose name has one of these")
    args = parser.parse_args()
    path = args.trace
    if os.path.isdir(path):
        path = sorted(glob.glob(os.path.join(path, "*.trace.json*")), key=os.path.getmtime)[-1]
    events = _load(path)
    kernels = sorted(
        (e["ts"], e["ts"] + e["dur"], e["args"].get("recipeId"), e["name"])
        for e in events
        if e.get("cat") == "kernel" and e.get("ph") == "X"
    )
    runs = []
    for start, end, recipe, name in kernels:
        if runs and runs[-1][2] == recipe:
            runs[-1][1] = max(runs[-1][1], end)
            runs[-1][3] += 1
        else:
            runs.append([start, end, recipe, 1, name])
    # Busy stretches (runs closer than 30 us), then the long ones are the step programs.
    stretches = []
    for run in runs:
        if stretches and run[0] - stretches[-1][1] < 30:
            stretches[-1][1] = max(stretches[-1][1], run[1])
        else:
            stretches.append([run[0], run[1]])
    long = [s for s in stretches if s[1] - s[0] >= args.long_us]
    if len(long) < args.boundary + 2:
        raise SystemExit(f"{len(long)} long stretches; no boundary {args.boundary}")
    low, high = long[args.boundary][1] - 1500, long[args.boundary + 1][0] + 1500
    origin = long[args.boundary][0]
    period = long[args.boundary + 1][0] - long[args.boundary][0]
    print(f"step period {period / 1e3:.3f} ms; long stretches {len(long)}")
    last_end = None
    idle = 0.0
    for start, end, recipe, count, name in runs:
        if end < low or start > high:
            continue
        gap = 0.0 if last_end is None else max(0.0, start - last_end)
        idle += gap
        mark = f"  <- idle {gap:.0f} us" if gap >= 20 else ""
        print(f"  dev {(start - origin) / 1e3:8.3f} {(end - start):7.0f} us  r{recipe} x{count} {name[:28]}{mark}")
        last_end = end if last_end is None else max(last_end, end)
    print(f"idle in window {idle / 1e3:.3f} ms")
    for e in sorted(events, key=lambda e: e.get("ts", 0)):
        if e.get("ph") != "X" or e.get("cat") == "kernel" or not (low <= e.get("ts", 0) <= high):
            continue
        if e["dur"] < args.min_us or (args.match and not any(m in e["name"] for m in args.match)):
            continue
        print(f"  host {(e['ts'] - origin) / 1e3:8.3f} {e['dur']:7.0f} us  {e['name'][:90]}")


if __name__ == "__main__":
    main()
