"""Compare the last stage's received proxy rows of multi-row steps with the same request state decoded alone."""
import glob, sys, torch, collections
files = sorted(glob.glob(f"{sys.argv[1]}/pp1tp0_*.pt"))
alone, multi = {}, collections.defaultdict(list)
for f in files:
    d = torch.load(f)
    n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i], tuple(d["output_ids"][i]))
        rows = {k: v[i] for k, v in d["tensors"].items()}
        if n == 1:
            alone.setdefault(key, rows)
        else:
            multi[key].append((n, i, rows))
print(f"{len(files)} steps; {len(alone)} alone states, {len(multi)} states seen in multi-row steps")
stats = collections.Counter()
shown = 0
for key, entries in multi.items():
    if key not in alone:
        continue
    for n, i, rows in entries:
        diffs = {k: float((rows[k].float() - alone[key][k].float()).abs().max()) for k in rows if k in alone[key]}
        same = all(v == 0 for v in diffs.values())
        stats[(n, i, same)] += 1
        if not same and shown < 8:
            shown += 1
            print(f"differs: rows {n} position {i} seq {key[1]} {diffs}")
for (n, i, same), c in sorted(stats.items()):
    print(f"rows {n} row {i}: {'equal' if same else 'DIFFERENT'} x{c}")
