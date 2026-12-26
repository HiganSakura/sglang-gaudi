"""Step timeline with the DMA engine events included (they carry cat 'hpu_op'): per full step, busy union per kind,
DMA-only time (DMA busy while no TPC/MME runs), and the DMA event sizes/channels.  argv: traces..."""
import json, sys, collections, statistics
def union(iv):
    iv.sort(); out = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None: out += ce - cs
            cs, ce = s, e
        else: ce = max(ce, e)
    return out + ((ce - cs) if cs is not None else 0.0)
def kind(e):
    hw = (e.get("args") or {}).get("HW event name", e["name"]); nm = e["name"]
    if hw.startswith("TPC"): return "TPC"
    if hw.startswith("MME"): return "MME"
    if "DMA" in hw or "DMA" in nm or "pdma" in nm.lower(): return "DMA"
    return None
for path in sys.argv[1:]:
    d = json.load(open(path))["traceEvents"]
    ev = [e for e in d if e.get("ph") == "X" and kind(e) is not None and e.get("cat") in ("kernel", "hpu_op")]
    ev.sort(key=lambda e: e["ts"])
    comp = [e for e in ev if kind(e) != "DMA"]
    steps, cur, end = [], [], None
    for e in comp:
        if end is not None and e["ts"] - end > 1500: steps.append(cur); cur = []
        cur.append(e); end = max(end or 0, e["ts"] + e["dur"])
    steps.append(cur); full = [s for s in steps if len(s) > 20000]
    print(f"== {path.split('/')[-2]}/{path.split('-')[-1][:4]}: {len(full)} full steps")
    rows = []
    for s in full[1:-1]:
        t0, t1 = s[0]["ts"], max(e["ts"] + e["dur"] for e in s)
        # DMA events overlapping [t0 - 3 ms, t1 + 3 ms] belong to this step's neighbourhood
        dma = [e for e in ev if kind(e) == "DMA" and t0 - 3000 <= e["ts"] <= t1 + 3000]
        c_iv = [(e["ts"], e["ts"] + e["dur"]) for e in s]
        d_iv = [(e["ts"], e["ts"] + e["dur"]) for e in dma]
        both = union(c_iv + d_iv); conly = union(c_iv); donly = both - conly
        names = collections.Counter(e["name"].split()[0] + ("" if len(e["name"].split()) < 2 else " ch" + e["name"].split()[-1]) for e in dma)
        rows.append((1e3 * (t1 - t0), 1e3 * conly, 1e3 * union(d_iv), 1e3 * donly, len(dma), sum(e["dur"] for e in dma) / 1e3,
                     1e3 * (min(x[0] for x in d_iv) - t0) if d_iv else 0, 1e3 * (max(x[1] for x in d_iv) - t1) if d_iv else 0))
    med = lambda i: statistics.median(r[i] for r in rows)
    print(f"  compute span {med(0):6.2f} ms | compute busy {med(1):6.2f} | DMA busy {med(2):6.2f} | DMA-only (no TPC/MME) {med(3):6.2f} | DMA events {med(4):.0f}, engine-ms {med(5):.2f} | DMA first at {med(6):+.2f} ms, last ends {med(7):+.2f} ms past compute")
    top = collections.Counter()
    for e in [e for e in ev if kind(e) == "DMA"]: top[e["name"][:34]] += e["dur"]
    print("  DMA names by engine time: " + ", ".join(f"{k}={v/1e3/len(full):.2f}" for k, v in top.most_common(6)))
