"""Engine time per step by graph node family (args.EventName, digits stripped) and engine kind, one row vs four rows
(argv: trace_r1, trace_r4, steps). Sums engine durations, so a node on 24 TPC engines counts 24 times."""
import json, sys, collections, re
def load(path, steps):
    d = json.load(open(path))
    tot = collections.Counter()
    for e in d["traceEvents"]:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "hpu_op"):
            continue
        a = e.get("args") or {}
        hw = a.get("HW event name", e["name"])
        eng = "TPC" if hw.startswith("TPC") else "MME" if hw.startswith("MME") else "DMA" if "DMA" in hw or "Dma" in e["name"] else hw[:12]
        node = a.get("EventName") or e["name"]
        if node.startswith("H2D"):
            node = "H2D"
        node = re.sub(r"\d+", "#", node)[:70]
        tot[(eng, node)] += e["dur"] / steps
    return tot
steps = float(sys.argv[3])
a, b = load(sys.argv[1], steps), load(sys.argv[2], steps)
eng = collections.defaultdict(lambda: [0.0, 0.0])
for k, v in a.items(): eng[k[0]][0] += v
for k, v in b.items(): eng[k[0]][1] += v
for k, (x, y) in sorted(eng.items(), key=lambda kv: -kv[1][1]):
    print(f"  {k:12s} {x/1e3:8.2f} -> {y/1e3:8.2f} ms engine-time a step")
keys = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0) - a.get(k, 0)))
print("largest growth: 1 row, 4 rows, delta (engine-ms a step)")
for k in keys[:40]:
    print(f"  {a.get(k,0)/1e3:7.3f} {b.get(k,0)/1e3:7.3f} {(b.get(k,0)-a.get(k,0))/1e3:+7.3f}  {k[0]}  {k[1]}")
