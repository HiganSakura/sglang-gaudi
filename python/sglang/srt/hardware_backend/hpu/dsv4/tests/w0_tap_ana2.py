"""First (stage layer, slot) at which a multi-row row departs from the same request state decoded alone.
Slots: 0 attention out, 1 after attn mHC post-mix, 2 MoE input, 3 MoE output, 4 layer output."""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in"}
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone, multi = {}, []
for f in files:
    d = torch.load(f)
    n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i], tuple(d["output_ids"][i]))
        layers = d["layers"][:, :, i].float()  # [layers, slots, width]
        (alone.setdefault(key, layers) if n == 1 else multi.append((n, i, key, layers)))
print(f"{len(files)} steps; {len(alone)} alone states; {len(multi)} multi-row rows")
first = collections.Counter(); shown = 0
for n, i, key, layers in multi:
    if key not in alone:
        continue
    diff = (layers - alone[key]).abs().amax(dim=2)  # [layers, slots]
    hits = [(l, s) for l in range(diff.shape[0]) for s in range(diff.shape[1]) if diff[l, s] > 0]
    label = f"L{hits[0][0]}/{NAMES[hits[0][1]]}" if hits else "none"
    first[(n, label)] += 1
    if hits and shown < 6:
        shown += 1; l, s = hits[0]
        cnt = int(((layers[l, s] - alone[key][l, s]).abs() > 0).sum())
        print(f"rows {n} row {i} seq {key[1]}: first {label} max {float(diff[l, s]):.3g} ({cnt} elements); "
              f"slots of that layer {[round(float(x), 4) for x in diff[l]]}")
for (n, label), c in sorted(first.items(), key=str):
    print(f"rows {n}: first different {label}: x{c}")
