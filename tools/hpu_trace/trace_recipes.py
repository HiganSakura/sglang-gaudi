"""Summarize a Synapse HW trace: per-recipe device busy time and the idle gaps between recipes.

usage: trace_recipes.py <accel json> [top]
"""
import collections
import json
import statistics
import sys

d = json.load(open(sys.argv[1]))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 15
ev = d["traceEvents"]
pn = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
open_ = {}
spans = []
for e in sorted((e for e in ev if e.get("name") == "Busy" and pn.get(e["pid"], "").startswith("*Device")),
                key=lambda e: e["ts"]):
    key = (e["pid"], e["tid"])
    if e["ph"] == "B":
        open_[key] = e
    elif e["ph"] == "E" and key in open_:
        b = open_.pop(key)
        a = b.get("args", {})
        spans.append((b["ts"], e["ts"], a.get("recipe id"), a.get("op")))
spans.sort()
print("recipe executions:", len(spans), " distinct recipe ids:", len({s[2] for s in spans}))
durs = [s[1] - s[0] for s in spans]
gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
window = spans[-1][1] - spans[0][0]
print(f"window {window:.0f} us  busy {sum(durs):.0f} us ({100 * sum(durs) / window:.0f}%)  idle {sum(g for g in gaps if g > 0):.0f} us")
print(f"per recipe: busy median {statistics.median(durs):.1f} us   gap median {statistics.median(gaps):.1f} us  p90 {sorted(gaps)[int(len(gaps) * .9)]:.1f}")
by = collections.defaultdict(list)
for s in spans:
    by[s[2]].append(s[1] - s[0])
print("top recipes by total busy:")
for rid, ds in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:top]:
    first_op = next(s[3] for s in spans if s[2] == rid)
    print(f"  id {rid}: n={len(ds)} total {sum(ds):.0f} us  mean {statistics.mean(ds):.1f}  first-op {first_op}")
