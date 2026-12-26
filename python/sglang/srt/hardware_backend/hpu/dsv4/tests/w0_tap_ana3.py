"""Per request, in step order: the first step whose rows depart from the alone run (an origin), with the layer/slot;
later steps of that request inherit through the caches and are listed separately."""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in", 6: "query", 7: "selected", 8: "mla_out", 9: "input_ids", 10: "embed", 11: "engram_or_hash"}
ORDER = [9, 10, 11, 5, 6, 7, 8, 0, 1, 2, 3, 4]
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone, multi = {}, collections.defaultdict(list)   # key -> layers ; (prompt, rid) -> [(seq, i, n, layers)]
for f in files:
    d = torch.load(f)
    n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i], tuple(d["output_ids"][i]))
        layers = d["layers"][:, :, i].float()
        if n == 1:
            alone.setdefault(key, layers)
        else:
            multi[(d["prompts"][i], d["rids"][i])].append((d["seq_lens"][i], tuple(d["output_ids"][i]), n, layers))
print(f"{len(files)} steps; {len(alone)} alone states; {len(multi)} multi-row requests")
origins = collections.Counter(); inherited = 0; clean = 0
for (prompt, rid), steps in multi.items():
    steps.sort(key=lambda s: s[0])
    diverged = False
    for seq, out, n, layers in steps:
        key = (prompt, seq, out)
        if key not in alone:
            print(f"  request {rid[-6:]} seq {seq}: no alone state (tokens differ: {out[-3:]})"); break
        diff = (layers - alone[key]).abs().amax(dim=2)
        hits = [(l, s) for l in range(diff.shape[0]) for s in ORDER if s < diff.shape[1] and diff[l, s] > 0]
        if not hits:
            clean += 1; continue
        l, s = hits[0]
        if not diverged:
            diverged = True; origins[(n, l, NAMES[s])] += 1
            same_layer = [NAMES[k] for k in ORDER if k < diff.shape[1] and diff[l, k] > 0]
            print(f"ORIGIN request {rid[-6:]} seq {seq} rows {n}: L{l}/{NAMES[s]} max {float(diff[l, s]):.3g}; "
                  f"slots differing in L{l}: {same_layer}; layers 0..{l-1} identical in every slot")
        else:
            inherited += 1
print(f"origins by (rows, layer, slot): {dict(origins)}; inherited later steps: {inherited}; clean steps: {clean}")
