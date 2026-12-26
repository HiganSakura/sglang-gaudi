"""For every mixed request in the record: the onset step of any top-1 logit difference vs its alone run, with the
batch's seq_lens at that step.  argv: record dir"""
import glob, sys, torch, collections
d = sys.argv[1]
by = {}
for r in (0, 1):
    e = []
    for f in sorted(glob.glob(f"{d}/tp{r}_*.pt")): e.extend(torch.load(f))
    by[r] = e
e0, e1 = by[0], by[1]
seqs = collections.defaultdict(list)
for k, s in enumerate(e0):
    s1 = e1[k] if k < len(e1) and e1[k]["rids"] == s["rids"] else None
    for i, rid in enumerate(s["rids"]):
        vals = [(float(s["top"][i, j]), int(s["ids"][i, j])) for j in range(2)]
        if s1 is not None: vals += [(float(s1["top"][i, j]), int(s1["ids"][i, j])) for j in range(2)]
        vals.sort(reverse=True)
        seqs[rid].append((len(s["rids"]), int(s["greedy"][i]), vals[0][0], s["seq_lens"], i))
alone, mixed = {}, {}
for rid, st in seqs.items():
    key = tuple(g for _, g, _, _, _ in st[:24])
    (alone if all(n == 1 for n, _, _, _, _ in st) else mixed).setdefault(key, []).append((rid, st))
for key, lst in mixed.items():
    if key not in alone: print(f"  {[r[-6:] for r, _ in lst]}: no alone run"); continue
    ref = alone[key][0][1]
    for rid, st in lst:
        onset = next((k for k, (a, b) in enumerate(zip(st, ref)) if a[2] != b[2]), None)
        flip = next((k for k, (a, b) in enumerate(zip(st, ref)) if a[1] != b[1]), None)
        if onset is None: print(f"request {rid[-6:]}: exact over {min(len(st), len(ref))} steps"); continue
        n, g, v, sl, row = st[onset]
        print(f"request {rid[-6:]}: logit onset at step#{onset} (row {row} of {n}; batch seq_lens {sl}); first greedy flip at {flip}")
