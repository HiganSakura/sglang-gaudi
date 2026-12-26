"""Stage-1 tap origins keyed by (prompt, seq_len) - the last stage's host bookkeeping is current - over the dumped
window: per mixed request, the first seq_len whose layers depart from the alone run, with layer/slot.  argv: dir [prefix=pp1_tp0]"""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in", 6: "query", 7: "selected", 8: "mla_out"}
ORDER = [5, 6, 7, 8, 0, 1, 2, 3, 4]
files = sorted(glob.glob(f"{sys.argv[1]}/{sys.argv[2] if len(sys.argv) > 2 else 'pp1_tp0'}_*.pt"))
alone = {}; multi = collections.defaultdict(list)
for idx, f in enumerate(files):
    d = torch.load(f); n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i]); layers = d["layers"][:, :, i].float()
        if n == 1: alone.setdefault(key, layers)
        else: multi[(d["prompts"][i], d["rids"][i])].append((d["seq_lens"][i], n, idx, layers, d["seq_lens"]))
print(f"{len(files)} dumps; {len(alone)} alone (prompt, seq_len) states; {len(multi)} multi-row requests")
origins = collections.Counter(); clean = missing = inherited = 0
for (prompt, rid), steps in multi.items():
    diverged = False
    for seq, n, idx, layers, batch in sorted(steps):
        ref = alone.get((prompt, seq))
        if ref is None: missing += 1; continue
        diff = (layers - ref).abs().amax(dim=2)
        hits = [(l, s, float(diff[l, s])) for l in range(diff.shape[0]) for s in ORDER if s < diff.shape[1] and diff[l, s] > 0]
        if not hits: clean += 1; continue
        l, s, v = hits[0]
        if not diverged:
            diverged = True; origins[(n, l, NAMES[s])] += 1
            same = [NAMES[q] for q in ORDER if q < diff.shape[1] and diff[l, q] > 0]
            per_layer = [(L, [NAMES[q] for q in ORDER if q < diff.shape[1] and diff[L, q] > 0]) for L in range(diff.shape[0]) if diff[L].max() > 0][:4]
            print(f"ORIGIN request {rid[-6:]} seq_len {seq} rows {n} batch {batch}: L{l}/{NAMES[s]} max {v:.3g}; slots in L{l}: {same}; layers 0..{l-1} identical; next layers {per_layer[1:]}")
        else: inherited += 1
print(f"origins by (rows, stage-layer, slot): {dict(origins)}; inherited: {inherited}; clean: {clean}; no alone state: {missing}")
