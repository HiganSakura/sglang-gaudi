"""For the hit request (and its alone twin): the per-step seq_len deltas (any step whose own seq_len does not advance
by one), and steps 448-456 side by side (seq_len, rows, greedy, top-1).  argv: record dir, rid suffix of the hit"""
import glob, sys, torch, collections
d, suf = sys.argv[1], sys.argv[2]
e0 = []
for f in sorted(glob.glob(f"{d}/tp0_*.pt")): e0.extend(torch.load(f))
seqs = collections.defaultdict(list)
for s in e0:
    for i, rid in enumerate(s["rids"]):
        seqs[rid].append((s["seq_lens"][i], len(s["rids"]), int(s["greedy"][i]), float(s["top"][i, 0]), s["seq_lens"]))
hit = next(r for r in seqs if r.endswith(suf))
key = tuple(g for _, _, g, _, _ in seqs[hit][:24])
twin = next(r for r, st in seqs.items() if r != hit and tuple(g for _, _, g, _, _ in st[:24]) == key and all(n == 1 for _, n, _, _, _ in st))
for name, rid in (("mixed", hit), ("alone", twin)):
    st = seqs[rid]; bad = [(k, st[k-1][0], st[k][0]) for k in range(1, len(st)) if st[k][0] - st[k-1][0] != 1]
    print(f"{name} {rid[-6:]}: {len(st)} steps, seq_len {st[0][0]}..{st[-1][0]}, non-unit advances: {bad[:8]}")
print("step | mixed: seq_len rows greedy top1 (batch) | alone: seq_len greedy top1")
for k in range(448, 457):
    m, a = seqs[hit][k], seqs[twin][k]
    print(f"{k:4d} | {m[0]} {m[1]} {m[2]:6d} {m[3]:7.3f} {m[4]} | {a[0]} {a[2]:6d} {a[3]:7.3f}")
