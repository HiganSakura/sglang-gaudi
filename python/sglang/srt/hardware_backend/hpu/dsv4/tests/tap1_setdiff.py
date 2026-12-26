"""First differing selection in the stage-1 dumps: set difference vs the alone run, with the rows' place relative
to the visible prefix, and whether the selection's ORDER (row-ordered emission) agrees elsewhere."""
import glob, sys, torch
files = sorted(glob.glob(f"{sys.argv[1]}/pp1_tp0_*.pt")); alone = {}
for f in files:
    d = torch.load(f); n = len(d["rids"])
    if n == 1: alone.setdefault((d["prompts"][0], d["seq_lens"][0]), d["layers"][:, :, 0]); continue
    for i in range(n):
        ref = alone.get((d["prompts"][i], d["seq_lens"][i]))
        if ref is None: continue
        mine = d["layers"][:, :, i]
        for L in range(mine.shape[0]):
            a, b = mine[L, 7, :512].long(), ref[L, 7, :512].long()
            if torch.equal(a, b): continue
            sa, sb = set(a.tolist()), set(b.tolist())
            print(f"row {i} seq_len {d['seq_lens'][i]} stage-layer {L}: |mixed-alone|={sorted(sa-sb)} |alone-mixed|={sorted(sb-sa)}; "
                  f"max row mixed {max(sa)} alone {max(sb)}; mixed sorted? {a.tolist()==sorted(a.tolist())}; alone sorted? {b.tolist()==sorted(b.tolist())}")
            print("  mixed tail:", a[485:].tolist()); print("  alone tail:", b[485:].tolist())
            sys.exit()
