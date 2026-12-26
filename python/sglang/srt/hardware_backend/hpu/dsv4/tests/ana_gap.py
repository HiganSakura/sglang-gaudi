"""Host API events (non-kernel) inside the gaps between full device steps of a trace: per gap, the gap span, the host
events' union and the top names; then one gap's event sequence.  argv: trace [min_events=20000]"""
import json, sys, collections
path = sys.argv[1]; big = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
d = json.load(open(path))["traceEvents"]
ker = sorted([e for e in d if e.get("ph") == "X" and e.get("cat") == "kernel"], key=lambda e: e["ts"])
host = sorted([e for e in d if e.get("ph") == "X" and e.get("cat") != "kernel"], key=lambda e: e["ts"])
steps, cur, end = [], [], None
for e in ker:
    if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
    cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
steps.append(cur)
full = [(s[0]["ts"], max(e["ts"] + e["dur"] for e in s)) for s in steps if len(s) > big]
print(f"{len(full)} full steps")
def union(iv):
    iv.sort(); out = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: out += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    return out + ((ce - cs) if cs is not None else 0.0)
worst = None
for (s0, e0), (s1, e1) in zip(full, full[1:]):
    inside = [e for e in host if e0 <= e["ts"] < s1]
    names = collections.Counter(); dur = collections.defaultdict(float)
    for e in inside: names[e["name"][:28]] += 1; dur[e["name"][:28]] += e["dur"]
    top = " ".join(f"{n}x{c}/{dur[n]/1e3:.1f}ms" for n, c in names.most_common(5))
    gap = (s1 - e0) / 1e3
    print(f"gap {gap:6.2f} ms (step {(e0-s0)/1e3:5.2f}): host events {len(inside)}, busy {union([(e['ts'], e['ts']+e['dur']) for e in inside])/1e3:5.2f} ms | {top}")
    if worst is None or gap > worst[0]: worst = (gap, e0, s1)
gap, e0, s1 = worst
print(f"== sequence in the longest gap ({gap:.1f} ms)")
last = e0
for e in [e for e in host if e0 <= e["ts"] < s1][:60]:
    print(f"  +{(e['ts']-e0)/1e3:6.2f} (idle {(e['ts']-last)/1e3:5.2f}) {e['dur']/1e3:6.2f} ms  {e['name'][:60]}")
    last = max(last, e["ts"] + e["dur"])
