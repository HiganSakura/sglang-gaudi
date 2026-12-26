"""Diff the last stage's logit records: per request (keyed by its first 24 greedy tokens), the mixed-run sequence
against the alone-run sequence; the first step whose greedy token differs, with the merged top-2 margins around it
and the largest top-1 difference before it.  argv: record dir"""
import glob, sys, torch, collections
d = sys.argv[1]
by_rank = {}
for r in (0, 1):
    entries = []
    for f in sorted(glob.glob(f"{d}/tp{r}_*.pt")): entries.extend(torch.load(f))
    by_rank[r] = entries
e0, e1 = by_rank[0], by_rank.get(1, [])
print(f"steps recorded: tp0 {len(e0)}, tp1 {len(e1)}")
seqs = collections.defaultdict(list)   # rid -> [(rows, greedy, merged top values, merged ids)]
for k, s in enumerate(e0):
    s1 = e1[k] if k < len(e1) and e1[k]["rids"] == s["rids"] else None
    for i, rid in enumerate(s["rids"]):
        vals = [(float(s["top"][i, j]), int(s["ids"][i, j])) for j in range(2)]
        if s1 is not None: vals += [(float(s1["top"][i, j]), int(s1["ids"][i, j])) for j in range(2)]
        vals.sort(reverse=True)
        seqs[rid].append((len(s["rids"]), int(s["greedy"][i]), vals[:2]))
alone, mixed = {}, {}
for rid, steps in seqs.items():
    key = tuple(g for _, g, _ in steps[:24])
    (alone if all(n == 1 for n, _, _ in steps) else mixed).setdefault(key, []).append((rid, steps))
print(f"requests: alone {sum(len(v) for v in alone.values())}, mixed {sum(len(v) for v in mixed.values())}; matched prompts {len(set(alone) & set(mixed))}")
for key in mixed:
    if key not in alone: print(f"  mixed request(s) {[r[-6:] for r, _ in mixed[key]]}: no alone run with the same first tokens"); continue
    ref = alone[key][0][1]
    for rid, steps in mixed[key]:
        first = next((k for k, ((n, g, _), (_, ga, _)) in enumerate(zip(steps, ref)) if g != ga), None)
        if first is None:
            dv = max(abs(v[0][0] - a[0][0]) for (_, _, v), (_, _, a) in zip(steps, ref))
            print(f"request {rid[-6:]}: {min(len(steps), len(ref))} steps, greedy identical; max |top-1 logit diff| {dv:.3g}")
            continue
        before = [abs(steps[k][2][0][0] - ref[k][2][0][0]) for k in range(first)]
        print(f"request {rid[-6:]}: first differing greedy at step#{first} of {len(steps)} (rows {steps[first][0]}); max |top-1 diff| before it {max(before) if before else 0:.3g}, first step with any top-1 diff: {next((k for k, b in enumerate(before) if b > 0), None)}")
        for k in range(max(0, first - 3), min(len(steps), first + 2)):
            (n, g, v), (_, ga, a) = steps[k], ref[k]
            print(f"   step#{k}: mixed greedy {g} top2 {v} | alone greedy {ga} top2 {a}")
