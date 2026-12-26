"""For each origin (first divergent step of a request): how many attn_out elements differ, in how many ulps, and the
distribution across the 5120 hidden dims."""
import glob, sys, torch, collections
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone, multi = {}, collections.defaultdict(list)
for f in files:
    d = torch.load(f); n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i], tuple(d["output_ids"][i])); layers = d["layers"][:, :, i]
        (alone.setdefault(key, layers) if n == 1 else multi[(d["prompts"][i], d["rids"][i])].append((d["seq_lens"][i], tuple(d["output_ids"][i]), layers)))
seen = set()
for (prompt, rid), steps in multi.items():
    for seq, out, layers in sorted(steps, key=lambda s: s[0]):
        key = (prompt, seq, out)
        if key not in alone: break
        diff = (layers.float() - alone[key].float()).abs().amax(dim=2)
        hits = [(l, s) for l in range(diff.shape[0]) for s in range(diff.shape[1]) if diff[l, s] > 0]
        if not hits: continue
        l, s = hits[0]
        if (prompt, seq) in seen: break
        seen.add((prompt, seq))
        a, b = alone[key][l, s, :5120], layers[l, s, :5120]
        d = (a.float() - b.float()).abs(); idx = (d > 0).nonzero().flatten()
        ulp = torch.where(a.float().abs() > 0, (2.0 ** (torch.floor(torch.log2(a.float().abs().clamp_min(1e-30))) - 7)), torch.tensor(2.0 ** -133))
        ulps = (d / ulp)[idx]
        print(f"seq {seq} L{l} attn_out: {len(idx)} of 5120 differ; ulps: min {float(ulps.min()):.2g} median {float(ulps.median()):.2g} max {float(ulps.max()):.2g}; "
              f"first dims {idx[:8].tolist()}; |alone| max {float(a.float().abs().max()):.3g}; sum of |diff| {float(d.sum()):.3g}")
        break
