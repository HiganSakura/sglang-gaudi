"""Both stages' device-clock marks (SGLANG_HPU_DSV41_DEVICE_CLOCK files, "time label" lines) merged on one clock:
median period and the median gap between consecutive marks of the cycle in a window, then three cycles verbatim.
argv: dir [fraction of the file to start at, default 0.6] [cycles=3]"""
import sys, glob, statistics, collections
d = sys.argv[1]; frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6; cycles = int(sys.argv[3]) if len(sys.argv) > 3 else 3
events = []
for path in sorted(glob.glob(f"{d}/*pp*tp0*")):
    rank = "pp0" if "pp0" in path else "pp1"
    for line in open(path):
        parts = line.split()
        if len(parts) == 2:
            events.append((float(parts[0]), rank, parts[1]))
events.sort()
anchors = [i for i, (t, r, l) in enumerate(events) if r == "pp0" and l == "replay_in"]
if len(anchors) < 20: sys.exit(f"too few cycles: {len(anchors)}")
start = anchors[int(len(anchors) * frac)]
# periods over the 40 cycles from start
span = anchors[anchors.index(start): anchors.index(start) + 41]
periods = [1e3 * (events[b][0] - events[a][0]) for a, b in zip(span, span[1:])]
print(f"pp0 replay_in period: med {statistics.median(periods):.2f} ms, p90 {sorted(periods)[int(len(periods)*.9)]:.2f}, max {max(periods):.2f} over {len(periods)} cycles")
# median gap per consecutive (rank:label -> rank:label) pair within those cycles
gaps = collections.defaultdict(list)
for a, b in zip(span, span[1:]):
    seg = events[a:b + 1]
    for (t0, r0, l0), (t1, r1, l1) in zip(seg, seg[1:]):
        gaps[f"{r0}:{l0} -> {r1}:{l1}"].append(1e3 * (t1 - t0))
print("gaps (median ms, count) in cycle order of the first cycle:")
seg = events[span[0]:span[1] + 1]
seen = set()
for (t0, r0, l0), (t1, r1, l1) in zip(seg, seg[1:]):
    k = f"{r0}:{l0} -> {r1}:{l1}"
    if k in seen: continue
    seen.add(k); g = gaps[k]
    print(f"  {statistics.median(g):7.2f}  n={len(g):3d}  {k}")
print(f"== {cycles} cycles verbatim (ms from the first pp0 replay_in)")
base = events[span[0]][0]
for t, r, l in events[span[0]:span[cycles] + 1]:
    print(f"  {1e3*(t-base):8.2f}  {r}  {l}")
