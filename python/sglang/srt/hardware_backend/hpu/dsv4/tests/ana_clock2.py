"""Long cycles in a device-clock window: for every pp0 replay_in cycle in [frac0, frac1) of the cycles, the period and,
when it exceeds a threshold, the three largest mark-to-mark gaps.  argv: dir frac0 frac1 [threshold_ms=22]"""
import sys, glob, collections
d, f0, f1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); thr = float(sys.argv[4]) if len(sys.argv) > 4 else 22
events = []
for path in sorted(glob.glob(f"{d}/*pp*tp0*")):
    rank = "pp0" if "pp0" in path else "pp1"
    for line in open(path):
        p = line.split()
        if len(p) == 2: events.append((float(p[0]), rank, p[1]))
events.sort()
anchors = [i for i, (t, r, l) in enumerate(events) if r == "pp0" and l == "replay_in"]
sel = anchors[int(len(anchors) * f0): int(len(anchors) * f1)]
periods = []; longs = []; where = collections.Counter(); lost = collections.Counter()
for a, b in zip(sel, sel[1:]):
    per = 1e3 * (events[b][0] - events[a][0]); periods.append(per)
    seg = events[a:b + 1]
    gaps = sorted(((1e3 * (t1 - t0), f"{r0}:{l0}->{r1}:{l1}") for (t0, r0, l0), (t1, r1, l1) in zip(seg, seg[1:])), reverse=True)
    if per > thr:
        longs.append((per, gaps[:3]))
        where[gaps[0][1]] += 1; lost[gaps[0][1]] += per - 19.5
periods.sort()
print(f"{len(periods)} cycles: median {periods[len(periods)//2]:.2f} ms, mean {sum(periods)/len(periods):.2f}, p90 {periods[int(len(periods)*.9)]:.2f}; {len(longs)} cycles > {thr} ms, total excess over 19.5: {sum(p-19.5 for p in periods if p > thr):.0f} ms of {sum(periods):.0f}")
print("largest gap of the long cycles (count, excess ms):")
for k, n in where.most_common(8): print(f"  {n:4d}  {lost[k]:7.0f}  {k}")
print("examples:")
for per, g in longs[:12]: print(f"  {per:7.2f}: " + "; ".join(f"{v:.2f} {k}" for v, k in g))
