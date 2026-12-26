"""Timeline of a native-graph decode step from an HPU trace: per step the wall span, busy union per engine kind, TPC
concurrency (engine-time / busy wall), TPC event size, and the recipe segments.  argv: traces... (steps auto-split)."""
import json, sys, collections, statistics
def union(iv):
    iv.sort(); out = 0.0; cs, ce = None, None
    for s, e in iv:
        if cs is None or s > ce: 
            if cs is not None: out += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: out += ce - cs
    return out
for path in sys.argv[1:]:
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"]
    def kind(e):
        hw = (e.get("args") or {}).get("HW event name", e["name"])
        return "TPC" if hw.startswith("TPC") else "MME" if hw.startswith("MME") else "DMA"
    ev.sort(key=lambda e: e["ts"])
    # steps: gaps > 1.5 ms with no engine busy
    steps, cur, end = [], [], None
    for e in ev:
        if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
        cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
    steps.append(cur)
    steps = [s for s in steps if len(s) > 200]
    mid = steps[len(steps)//2 - 1: len(steps)//2 + 2]
    print(f"== {path.split('/')[-2]}/{path.split('-')[-1][:4]}: {len(steps)} steps; middle {len(mid)}")
    for s in mid:
        t0 = s[0]["ts"]; t1 = max(e["ts"] + e["dur"] for e in s); span = (t1 - t0) / 1e3
        by = collections.defaultdict(list)
        for e in s: by[kind(e)].append((e["ts"], e["ts"] + e["dur"]))
        busy = {k: union(v) / 1e3 for k, v in by.items()}
        allb = union([iv for v in by.values() for iv in v]) / 1e3
        tpc = [e for e in s if kind(e) == "TPC"]; eng = sum(e["dur"] for e in tpc) / 1e3
        durs = sorted(e["dur"] for e in tpc)
        rec = collections.OrderedDict()
        for e in s:
            r = (e.get("args") or {}).get("recipeId", "?"); a = rec.setdefault(r, [e["ts"], 0, 0]); a[1] = max(a[1], e["ts"] + e["dur"]); a[2] += 1
        segs = " ".join(f"{r}:{(a[1]-a[0])/1e3:.1f}ms/{a[2]}ev" for r, a in rec.items())
        print(f"  span {span:6.2f} ms | busy TPC {busy.get('TPC',0):6.2f} MME {busy.get('MME',0):6.2f} DMA {busy.get('DMA',0):6.2f} any {allb:6.2f} idle {span-allb:5.2f}"
              f" | TPC conc {eng/busy.get('TPC',1):4.1f}/24, events {len(tpc)}, dur med {statistics.median(durs):.1f} p90 {durs[int(len(durs)*.9)]:.1f} us")
        print(f"    recipes: {segs[:300]}")
