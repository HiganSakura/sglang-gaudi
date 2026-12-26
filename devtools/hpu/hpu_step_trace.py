"""Where a replayed decode step's device time goes, from a torch-profiler trace with HPU activities.

    # server booted with HABANA_PROFILE=profile_api_light (qwen38_serve.sh passes the environment through); while a
    # request decodes:
    curl -s PORT/start_profile -d '{"output_dir": "/data/qwen4/prof", "activities": ["CPU", "HPU"], "num_steps": 6}'
    python devtools/hpu/hpu_step_trace.py /data/qwen4/prof [--top 40] [--step N]

Splits the device kernels into steps at idle gaps longer than --gap ms, then for one step (the median-length one, or
--step): its span, the busy time of MME, TPC and DMA engines and of any engine, the idle time between nodes, the
recipes (launches) in order with their spans, and per node name (numbers stripped, so the 40 layers' copies of a node
add up) the node count and the wall time during which that node was the only thing (or one of the things) running.
A node is one EventName within a recipe launch; its span runs from its first engine start to its last engine end.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import glob
import gzip
import json
import os
import re
import statistics


def _load(path: str) -> list:
    if os.path.isdir(path):
        path = sorted(glob.glob(os.path.join(path, "*.trace.json*")), key=os.path.getmtime)[-1]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        return json.load(handle)["traceEvents"]


def _union(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            if end > out[-1][1]:
                out[-1][1] = end
        else:
            out.append([start, end])
    return out


def _length(intervals) -> float:
    return sum(end - start for start, end in intervals)


def _kind(engine: str) -> str:
    if "MME" in engine:
        return "MME"
    if "TPC" in engine:
        return "TPC"
    if "DMA" in engine:
        return "DMA"
    return engine


_NUMBERS = re.compile(r"\d+")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", help="a trace file or the directory of the newest one")
    parser.add_argument("--gap", type=float, default=1.0, help="ms of device idle that separates two steps")
    parser.add_argument("--step", type=int, default=None, help="which step to break down (default: the median one)")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--recipes", type=int, default=12, help="how many recipes to list by total span")
    parser.add_argument("--timeline", action="store_true", help="also list the nodes in start order (start/end us)")
    parser.add_argument("--recipe", type=int, default=None,
                        help="break down only the step's first launch of this recipe id (a layer's graph)")
    args = parser.parse_args()

    events = _load(args.trace)
    threads = {(e["pid"], e["tid"]): e["args"].get("name", "") for e in events if e.get("name") == "thread_name"}
    kernels = []
    for e in events:
        if e.get("cat") != "kernel" or e.get("ph") != "X":
            continue
        a = e.get("args", {})
        engine = threads.get((e["pid"], e["tid"]), "?")
        kernels.append((e["ts"], e["ts"] + e["dur"], _kind(engine), engine, a.get("EventName", e["name"]),
                        e["name"], a.get("recipeId"), a.get("recipeHandle")))
    kernels.sort()
    steps, current, last_end = [], [], None
    for k in kernels:
        if last_end is not None and k[0] - last_end > args.gap * 1e3:
            steps.append(current)
            current = []
        current.append(k)
        last_end = k[1] if last_end is None else max(last_end, k[1])
    if current:
        steps.append(current)
    print(f"{len(kernels)} kernel events, {len(steps)} steps; spans ms: "
          + " ".join(f"{(max(k[1] for k in s) - s[0][0]) / 1e3:.2f}" for s in steps))
    if args.step is None:
        lengths = [max(k[1] for k in s) - s[0][0] for s in steps]
        order = sorted(range(len(steps)), key=lambda i: lengths[i])
        index = order[len(order) // 2]
    else:
        index = args.step
    step = steps[index]
    if args.recipe is not None:
        first = next(k for k in step if k[6] == args.recipe)
        run = []
        for k in step[step.index(first):]:
            if k[6] != args.recipe:
                break
            run.append(k)
        step = run
    begin, end = step[0][0], max(k[1] for k in step)
    span = end - begin
    busy = _union([(k[0], k[1]) for k in step])
    print(f"\nstep {index}: span {span / 1e3:.3f} ms, any engine busy {_length(busy) / 1e3:.3f} ms, "
          f"idle {(span - _length(busy)) / 1e3:.3f} ms")
    for kind in ("MME", "TPC", "DMA"):
        u = _union([(k[0], k[1]) for k in step if k[2] == kind])
        print(f"  {kind} busy {_length(u) / 1e3:.3f} ms")

    # Launches: consecutive runs of one recipe handle.
    launches = []
    for k in step:
        if not launches or launches[-1][0] != k[7]:
            launches.append([k[7], k[6], k[0], k[1], 0])
        launches[-1][3] = max(launches[-1][3], k[1])
        launches[-1][4] += 1
    gaps = [launches[i + 1][2] - launches[i][3] for i in range(len(launches) - 1)]
    print(f"  {len(launches)} launches (runs of one recipe); gaps between them: total {sum(g for g in gaps if g > 0) / 1e3:.3f} ms, "
          f"median {statistics.median(gaps) if gaps else 0:.1f} us")
    by_recipe = collections.defaultdict(lambda: [0, 0.0])
    for handle, rid, s, e, n in launches:
        by_recipe[rid][0] += 1
        by_recipe[rid][1] += e - s
    print("  recipes by total span (id: launches, ms):",
          ", ".join(f"{rid}: {n} x, {t / 1e3:.2f}" for rid, (n, t) in sorted(by_recipe.items(), key=lambda x: -x[1][1])[:args.recipes]))

    # Nodes: one EventName within a launch.
    nodes = {}
    launch_index = 0
    for k in step:
        while launch_index + 1 < len(launches) and k[0] >= launches[launch_index + 1][2] and launches[launch_index][0] != k[7]:
            launch_index += 1
        key = (launch_index, k[4])
        node = nodes.get(key)
        if node is None:
            nodes[key] = [k[0], k[1], k[2], k[5], 0.0]
        else:
            node[0] = min(node[0], k[0])
            node[1] = max(node[1], k[1])
        nodes[key][4] += k[1] - k[0]
    print(f"  {len(nodes)} nodes")
    if args.timeline:
        for (li, name), n in sorted(nodes.items(), key=lambda kv: kv[1][0]):
            print(f"    {(n[0] - begin):9.1f} {(n[1] - begin):9.1f}  {n[2]:4} {n[3][:28]:28} {name[:90]}")
    # Wall time attributed to nodes: each instant of the step split equally among the nodes running then.
    points = sorted({p for n in nodes.values() for p in (n[0], n[1])})
    share = collections.defaultdict(float)
    count = collections.Counter()
    kinds = {}
    names = {}
    for (li, name), n in nodes.items():
        label = _NUMBERS.sub("#", name)
        count[label] += 1
        kinds[label] = n[2]
        names[label] = n[3]
    active = sorted(nodes.items(), key=lambda kv: kv[1][0])
    starts = [n[0] for _, n in active]
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        hi = bisect.bisect_right(starts, a)
        running = [kv for kv in active[:hi] if kv[1][1] > a]
        if not running:
            continue
        for (li, name), n in running:
            share[_NUMBERS.sub("#", name)] += (b - a) / len(running)
    total = sum(share.values())
    print(f"\n  wall time by node name ({total / 1e3:.3f} ms attributed):")
    print(f"  {'ms':>7} {'%':>5} {'count':>6}  {'engine':6} {'kernel':28} node")
    for label, t in sorted(share.items(), key=lambda kv: -kv[1])[: args.top]:
        print(f"  {t / 1e3:7.3f} {100 * t / total:5.1f} {count[label]:6d}  {kinds[label]:6} {names[label][:28]:28} {label[:110]}")
    kernel_count = collections.Counter((n[2], n[3]) for n in nodes.values())
    agg = collections.defaultdict(float)
    for (li, name), n in nodes.items():
        agg[(n[2], n[3])] += n[1] - n[0]
    print("\n  node span by kernel (sum of spans, overlapping nodes counted each):")
    for (kind, kname), t in sorted(agg.items(), key=lambda kv: -kv[1])[: args.top]:
        print(f"  {t / 1e3:7.3f} ms {kernel_count[(kind, kname)]:6d}  {kind:6} {kname}")


if __name__ == "__main__":
    main()
