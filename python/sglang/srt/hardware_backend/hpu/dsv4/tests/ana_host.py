"""Step period vs device span, and the host-side Synapse API events per step (name: count, ms) from an HPU trace.
argv: traces..."""
import json, sys, collections, statistics
for path in sys.argv[1:]:
    d = json.load(open(path))["traceEvents"]
    ker = sorted([e for e in d if e.get("ph") == "X" and e.get("cat") == "kernel"], key=lambda e: e["ts"])
    host = [e for e in d if e.get("ph") == "X" and e.get("cat") != "kernel"]
    steps, cur, end = [], [], None
    for e in ker:
        if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
        cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
    steps.append(cur); steps = [s for s in steps if len(s) > 200]
    starts = [s[0]["ts"] for s in steps]; spans = [(max(e["ts"] + e["dur"] for e in s) - s[0]["ts"]) / 1e3 for s in steps]
    periods = [(b - a) / 1e3 for a, b in zip(starts, starts[1:])]
    print(f"== {path.split('/')[-2]}/{path.split('-')[-1][:4]}: steps {len(steps)}; period med {statistics.median(periods):.2f} ms; device span med {statistics.median(spans):.2f} ms")
    # host events inside the middle periods
    lo, hi = starts[1], starts[-1]; n = len(starts) - 2
    tot = collections.defaultdict(lambda: [0, 0.0])
    cats = collections.Counter(e.get("cat") for e in host)
    for e in host:
        if lo <= e["ts"] < hi:
            k = e["name"][:40]; tot[k][0] += 1; tot[k][1] += e["dur"]
    print(f"   host cats: {dict(cats)}")
    for k, (c, dur) in sorted(tot.items(), key=lambda kv: -kv[1][1])[:14]:
        print(f"   {dur/n/1e3:7.3f} ms/step  x{c/n:6.1f}  {k}")
