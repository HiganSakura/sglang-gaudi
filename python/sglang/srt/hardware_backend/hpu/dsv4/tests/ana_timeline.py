"""One decode step's recipe timeline from an HPU trace: recipes in start order with offset, gap before, span, events,
engine kinds and the named nodes they carry.  argv: trace [step index from the middle, default 0]."""
import json, sys, collections, re
path = sys.argv[1]; pick = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"]
ev.sort(key=lambda e: e["ts"])
steps, cur, end = [], [], None
for e in ev:
    if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
    cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
steps.append(cur); steps = [s for s in steps if len(s) > 200]
s = steps[len(steps)//2 + pick]; t0 = s[0]["ts"]
def kind(e):
    hw = (e.get("args") or {}).get("HW event name", e["name"])
    return "TPC" if hw.startswith("TPC") else "MME" if hw.startswith("MME") else "DMA"
rec = collections.OrderedDict()
for e in s:
    r = (e.get("args") or {}).get("recipeId", "?")
    a = rec.setdefault(r, {"s": e["ts"], "e": 0, "n": 0, "k": collections.Counter(), "names": collections.Counter()})
    a["s"] = min(a["s"], e["ts"]); a["e"] = max(a["e"], e["ts"] + e["dur"]); a["n"] += 1; a["k"][kind(e)] += 1
    nm = (e.get("args") or {}).get("EventName", e["name"])
    if not nm.startswith(("TPC_SPU", "MMEH", "DBG_DMA")): a["names"][re.sub(r"\d+", "#", nm)[:28]] += 1
print(f"step span {(max(a['e'] for a in rec.values()) - t0)/1e3:.2f} ms, {len(rec)} recipes")
prev_end = t0
for r, a in sorted(rec.items(), key=lambda kv: kv[1]["s"]):
    gap = (a["s"] - prev_end) / 1e3
    names = " ".join(f"{n}x{c}" for n, c in a["names"].most_common(4))
    print(f"  +{(a['s']-t0)/1e3:6.2f} gap {gap:+5.2f} span {(a['e']-a['s'])/1e3:5.2f} ms  ev {a['n']:5d} {dict(a['k'])}  {names}")
    prev_end = max(prev_end, a["e"])
