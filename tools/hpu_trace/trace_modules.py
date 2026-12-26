"""Aggregate a full-detail Synapse trace: device busy/idle, and engine time by model module (node-name prefix).

usage: trace_modules.py <accel json>
"""
import collections
import json
import re
import sys

d = json.load(open(sys.argv[1]))
ev = d["traceEvents"]
pn = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
spans, open_ = [], {}
for e in sorted((e for e in ev if e.get("ph") in ("B", "E")), key=lambda e: e["ts"]):
    key = (e["pid"], e["tid"])
    if e["ph"] == "B":
        open_[key] = e
    elif key in open_:
        b = open_.pop(key)
        spans.append((pn.get(b["pid"], ""), b.get("name") or "", b["ts"], e["ts"], (b.get("args") or {}).get("op")))
work = sorted(((s[2], s[3]) for s in spans if s[0].startswith(("*TPC", "*MME", "*EDMA", "*KDMA", "*PDMA"))))
window = work[-1][1] - work[0][0]
busy, cur_s, cur_e = 0.0, None, None
for a, b in work:
    if cur_e is None or a > cur_e:
        if cur_e is not None:
            busy += cur_e - cur_s
        cur_s, cur_e = a, b
    else:
        cur_e = max(cur_e, b)
busy += cur_e - cur_s
print(f"engines: window {window / 1e3:.1f} ms, any-engine busy {busy / 1e3:.1f} ms ({100 * busy / window:.0f}%)")


def module(name):
    m = re.match(r"L_model/layers/\d+/(.*)", name)
    if not m:
        return name.split("/")[0][:40] or "<unnamed>"
    parts = m.group(1).split("/")
    return "/".join(parts[:2])


by = collections.defaultdict(float)
eng = collections.defaultdict(float)
for s in spans:
    if s[0].startswith(("*TPC", "*MME", "*EDMA")):
        by[(s[0][:5], module(s[1]))] += s[3] - s[2]
        eng[s[0][:5]] += s[3] - s[2]
print("engine totals (ms):", {k: round(v / 1e3, 1) for k, v in eng.items()})
for (e, m), t in sorted(by.items(), key=lambda kv: -kv[1])[:22]:
    print(f"  {e:6s} {t / 1e3:7.2f} ms  {m}")
