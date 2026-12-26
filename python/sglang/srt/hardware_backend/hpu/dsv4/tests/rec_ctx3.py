"""At each mixed request's logit onset: whether the proxy fingerprint (the first stage's output) and the normed
fingerprint (this stage's output) already differ from the alone run at that step, and the first step where each
fingerprint differs.  argv: record dir"""
import glob, sys, torch, collections
d = sys.argv[1]
e0 = []
for f in sorted(glob.glob(f"{d}/tp0_*.pt")): e0.extend(torch.load(f))
seqs = collections.defaultdict(list)
for s in e0:
    for i, rid in enumerate(s["rids"]):
        pf = s["proxy_fp"][i] if s.get("proxy_fp") is not None else None
        pp = s["proxy_pre"][i] if s.get("proxy_pre") is not None else None
        seqs[rid].append((len(s["rids"]), int(s["greedy"][i]), float(s["top"][i, 0]), pf, s["normed_fp"][i], s["seq_lens"], i, pp))
alone, mixed = {}, {}
for rid, st in seqs.items():
    key = tuple(g for _, g, *_ in st[:24])
    (alone if all(n == 1 for n, *_ in st) else mixed).setdefault(key, []).append((rid, st))
for key, lst in mixed.items():
    if key not in alone: print(f"  {[r[-6:] for r, _ in lst]}: no alone run"); continue
    ref = alone[key][0][1]
    for rid, st in lst:
        pairs = list(zip(st, ref))
        onset_logit = next((k for k, (a, b) in enumerate(pairs) if a[2] != b[2]), None)
        onset_proxy = next((k for k, (a, b) in enumerate(pairs) if a[3] is not None and b[3] is not None and not torch.equal(a[3], b[3])), None)
        onset_normed = next((k for k, (a, b) in enumerate(pairs) if not torch.equal(a[4], b[4])), None)
        onset_pre = next((k for k, (a, b) in enumerate(pairs) if a[7] is not None and b[7] is not None and not torch.equal(a[7], b[7])), None)
        if onset_logit is None and onset_proxy is None and onset_normed is None and onset_pre is None:
            print(f"request {rid[-6:]}: exact over {len(pairs)} steps (logits, proxy, normed)"); continue
        k = onset_logit if onset_logit is not None else (onset_normed or onset_proxy)
        print(f"request {rid[-6:]}: first diff - logits step#{onset_logit}, proxy hidden step#{onset_proxy}, proxy prev_pre step#{onset_pre}, normed (stage-1 output) step#{onset_normed}; batch at logit onset {st[k][5]} row {st[k][6]}")
        if onset_pre is not None:
            print(f"   prev_pre at onset: mixed {st[onset_pre][7].tolist()} alone {ref[onset_pre][7].tolist()}")
