"""Summarize a Gaudi profiler capture (hl-prof-config --invoc json): where a recipe launch's time goes.

  python devtools/hpu/hltrace_summary.py /data/minimax-h3/prof [--file NAME.json] [--top 15]

Picks the invocation with the most MME + TPC spans (or --file), then prints: the span from the first to the last engine
event, MME and TPC busy time and their overlap, per-node time by node name with numbers stripped, and each engine's
idle gaps with the nodes the other engine ran meanwhile. Engine spans pair the trace's B/E events per (pid, tid).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re


def _spans(path: str) -> list[tuple[str, str, float, float]]:
    """(engine, node name, start us, end us) for every paired B/E event."""
    with open(path) as f:
        events = json.load(f)["traceEvents"]
    names = {e["pid"]: e["args"]["name"] for e in events if e.get("name") == "process_name"}
    spans, stack = [], collections.defaultdict(list)
    for e in sorted((e for e in events if e.get("ph") in ("B", "E")), key=lambda e: e["ts"]):
        key = (e["pid"], e["tid"])
        if e["ph"] == "B":
            stack[key].append(e)
        elif stack[key]:
            begin = stack[key].pop()
            engine = names.get(e["pid"], "?").split()[0].lstrip("*")
            spans.append((engine, begin["name"].split("[")[0], begin["ts"], e["ts"]))
    return spans


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _length(intervals) -> float:
    return sum(end - start for start, end in intervals)


def _overlap(a, b) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            total += end - start
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _node_kind(name: str) -> str:
    return re.sub(r"_?\d+", "", name.split("/")[-1])[:60] or name[:60]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("--file", help="one invocation's json (default: the one with the most MME + TPC spans)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    files = [os.path.join(args.directory, args.file)] if args.file else sorted(glob.glob(os.path.join(args.directory, "*.json")))
    best = max(((f, _spans(f)) for f in files), key=lambda fs: sum(1 for s in fs[1] if s[0] in ("MME", "TPC")))
    path, spans = best
    work = [s for s in spans if s[0] in ("MME", "TPC")]
    if not work:
        raise SystemExit(f"{path}: no MME or TPC spans")
    t0 = min(s[2] for s in work)
    t1 = max(s[3] for s in work)
    busy = {engine: _union([(s, e) for g, _, s, e in work if g == engine]) for engine in ("MME", "TPC")}
    print(f"{os.path.basename(path)}: span {(t1 - t0) / 1e3:.3f} ms")
    for engine, intervals in busy.items():
        print(f"  {engine} busy {_length(intervals) / 1e3:.3f} ms in {len(intervals)} runs")
    print(f"  MME and TPC both busy {_overlap(busy['MME'], busy['TPC']) / 1e3:.3f} ms")

    per_kind = collections.defaultdict(lambda: [0, []])
    for engine, name, start, end in work:
        entry = per_kind[(engine, _node_kind(name))]
        entry[0] += 1
        entry[1].append((start, end))
    print(f"  node kinds by busy time (count of engine spans, union):")
    rows = sorted(per_kind.items(), key=lambda kv: -_length(_union(kv[1][1])))
    for (engine, kind), (count, intervals) in rows[: args.top]:
        print(f"    {engine} {kind:60s} x{count:6d} {_length(_union(intervals)) / 1e3:9.3f} ms")

    for engine, other in (("TPC", "MME"), ("MME", "TPC")):
        intervals = busy[engine]
        gaps = [(intervals[k][1], intervals[k + 1][0]) for k in range(len(intervals) - 1)]
        gaps = [(s, e) for s, e in gaps if e > s]
        total = _length(gaps)
        lengths = sorted(e - s for s, e in gaps)
        median = lengths[len(lengths) // 2] if lengths else 0.0
        print(f"  {engine} idle between its runs: {total / 1e3:.3f} ms in {len(gaps)} gaps (median {median:.1f} us)")
        during = collections.Counter()
        for gs, ge in gaps:
            for g, name, s, e in work:
                if g == other:
                    o = min(e, ge) - max(s, gs)
                    if o > 0:
                        during[_node_kind(name)] += o
        for kind, t in during.most_common(5):
            print(f"    while {other} ran {kind}: {t / 1e3:.3f} ms")


if __name__ == "__main__":
    main()
