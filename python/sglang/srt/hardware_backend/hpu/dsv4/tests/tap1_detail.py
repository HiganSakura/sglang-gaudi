"""Stage-1 window dumps: for every multi-row row with an alone twin at the same (prompt, seq_len), the max diff per
(stage layer, slot) at its first differing seq_len, and a per-seq_len summary (which rows differ) over the window."""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in", 6: "query", 7: "selected", 8: "mla_out"}
files = sorted(glob.glob(f"{sys.argv[1]}/pp1_tp0_*.pt"))
alone = {}; steps = []
for f in files:
    d = torch.load(f); n = len(d["rids"])
    if n == 1: alone.setdefault((d["prompts"][0], d["seq_lens"][0]), d["layers"][:, :, 0].float())
    else: steps.append(d)
print(f"{len(files)} dumps, {len(alone)} alone states, {len(steps)} multi-row dumps")
first = {}
for d in steps:
    n = len(d["rids"]); row_status = []
    for i in range(n):
        ref = alone.get((d["prompts"][i], d["seq_lens"][i]))
        if ref is None: row_status.append("?"); continue
        diff = (d["layers"][:, :, i].float() - ref).abs().amax(dim=2)
        if diff.max() == 0: row_status.append("="); continue
        row_status.append("X")
        rid = d["rids"][i]
        if rid not in first:
            first[rid] = d["seq_lens"][i]
            cells = [(l, NAMES[s], float(diff[l, s])) for l in range(diff.shape[0]) for s in range(diff.shape[1]) if diff[l, s] > 0]
            print(f"first diff: row {i} ({rid[-6:]}) seq_len {d['seq_lens'][i]} batch {d['seq_lens']}: " + ", ".join(f"L{l}/{s}:{v:.2g}" for l, s, v in cells[:10]))
    print(f"  seq_lens {d['seq_lens']} rows {''.join(row_status)}")
