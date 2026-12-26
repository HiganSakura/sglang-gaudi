"""At a row's first differing step in the stage-1 dumps: is the differing `selected` (slot 7) a permutation of the
alone run's set?  Prints set equality, the number of entries out of place, and the first few differing positions."""
import glob, sys, torch
files = sorted(glob.glob(f"{sys.argv[1]}/pp1_tp0_*.pt")); alone = {}; found = False
for f in files:
    d = torch.load(f); n = len(d["rids"])
    if n == 1: alone.setdefault((d["prompts"][0], d["seq_lens"][0]), d["layers"][:, :, 0].float()); continue
    for i in range(n):
        ref = alone.get((d["prompts"][i], d["seq_lens"][i]))
        if ref is None: continue
        mine = d["layers"][:, :, i].float()
        for L in range(mine.shape[0]):
            a, b = mine[L, 7, :512], ref[L, 7, :512]
            if not torch.equal(a, b):
                sa, sb = a.sort().values, b.sort().values
                diffpos = (a != b).nonzero().flatten().tolist()
                print(f"row {i} seq_len {d['seq_lens'][i]} stage-layer {L}: selected differs at {len(diffpos)} positions {diffpos[:8]}; same SET: {torch.equal(sa, sb)}; "
                      f"mixed[{diffpos[0]}]={a[diffpos[0]].item():.0f} alone={b[diffpos[0]].item():.0f}; query equal: {torch.equal(mine[L, 6], ref[L, 6])}; attn_in equal: {torch.equal(mine[L, 5], ref[L, 5])}")
                found = True; break
        if found: break
    if found: break
