"""The PP hand-off timeline from [pull-trace] lines: per rank (tp0) in a four-row steady window, the replay period and
the waits (previous step wait, proxy data wait, ingest), then three consecutive steps' events with relative times.
argv: log [rows=4]"""
import re, sys, statistics, collections
rows_want = int(sys.argv[2]) if len(sys.argv) > 2 else 4
pat = re.compile(r"\[pull-trace ([0-9.]+) pp([01]) tp([01])\] (.*)")
ev = {0: [], 1: []}
for line in open(sys.argv[1], errors="replace"):
    m = pat.search(line)
    if m and m.group(3) == "0":
        ev[int(m.group(2))].append((float(m.group(1)), m.group(4).rstrip()))
# steady window: between the first and last pp0 "publish ... rows=4" lines, trimmed by 10%
pubs = [t for t, e in ev[0] if e.startswith("publish") and f"rows={rows_want} " in e]
if not pubs: sys.exit(f"no publish rows={rows_want}")
lo, hi = pubs[0] + (pubs[-1] - pubs[0]) * 0.3, pubs[0] + (pubs[-1] - pubs[0]) * 0.7
print(f"window {hi-lo:.1f} s with {sum(lo <= t <= hi for t in pubs)} four-row publishes")
for r in (0, 1):
    es = [(t, e) for t, e in ev[r] if lo <= t <= hi]
    rep = [t for t, e in es if e.startswith("replay key")]
    per = [1e3 * (b - a) for a, b in zip(rep, rep[1:])]
    def spans(begin, end):
        out, t0 = [], None
        for t, e in es:
            if e.startswith(begin): t0 = t
            elif e.startswith(end) and t0 is not None: out.append(1e3 * (t - t0)); t0 = None
        return out
    print(f"== pp{r}: replays {len(rep)}, period med {statistics.median(per):.2f} ms (p90 {sorted(per)[int(len(per)*.9)]:.2f}, max {max(per):.1f})")
    for name, (b, e) in {"previous step wait": ("previous step wait begin", "previous step wait end"),
                         "proxy data wait": ("proxy data wait begin", "proxy data wait end"),
                         "ingest": ("ingest begin", "ingest end"),
                         "deferred proxy wait": ("deferred proxy wait begin", "deferred proxy wait end")}.items():
        s = spans(b, e)
        if s: print(f"   {name:20s} n={len(s):5d} med {statistics.median(s):6.2f} ms  p90 {sorted(s)[int(len(s)*.9)]:6.2f}  max {max(s):7.2f}  sum/step {sum(s)/max(1,len(rep)):6.2f}")
    kinds = collections.Counter(re.sub(r"[0-9]+", "#", e)[:40] for t, e in es)
    print("   events/step: " + ", ".join(f"{k.strip()}={v/len(rep):.1f}" for k, v in kinds.most_common(12)))
# three consecutive steps on each rank, from the same instant
start = ev[0][0][0]
for r in (0, 1):
    es = [(t, e) for t, e in ev[r] if lo <= t <= hi]
    rep = [i for i, (t, e) in enumerate(es) if e.startswith("replay key")]
    i0, i1 = rep[5], rep[8]
    base = es[rep[5]][0]
    print(f"== pp{r} three steps from replay #5 (t0 = {base - start:.4f} s after first event)")
    last = base
    for t, e in es[i0 - 12:i1]:
        print(f"   {1e3*(t-base):8.2f} (+{1e3*(t-last):6.2f}) {e[:110]}")
        last = t
