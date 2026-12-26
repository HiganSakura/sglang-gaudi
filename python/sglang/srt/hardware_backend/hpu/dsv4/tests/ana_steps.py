"""Every device step in a trace: start offset, period to the next, span, TPC event count (a proxy for the row count)."""
import json, sys
for path in sys.argv[1:]:
    ker = sorted([e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"], key=lambda e: e["ts"])
    steps, cur, end = [], [], None
    for e in ker:
        if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
        cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
    steps.append(cur); t0 = steps[0][0]["ts"]
    print(f"== {path.split('/')[-2]}/{path.split('-')[-1][:4]}")
    for i, s in enumerate(steps):
        nxt = steps[i + 1][0]["ts"] if i + 1 < len(steps) else None
        span = (max(e["ts"] + e["dur"] for e in s) - s[0]["ts"]) / 1e3
        print(f"  step {i}: +{(s[0]['ts']-t0)/1e3:7.2f} ms  period {((nxt - s[0]['ts'])/1e3 if nxt else float('nan')):6.2f}  span {span:6.2f}  events {len(s):6d}  MME {sum(1 for e in s if (e.get('args') or {}).get('HW event name','').startswith('MME')):5d}")
