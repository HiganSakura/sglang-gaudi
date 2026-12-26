"""First stage layer at which a multi-row row departs from the same request state decoded alone."""
import glob, sys, torch, collections
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone, multi = {}, []
for f in files:
    d = torch.load(f)
    n = len(d["rids"])
    for i in range(n):
        key = (d["prompts"][i], d["seq_lens"][i], tuple(d["output_ids"][i]))
        layers = d["layers"][:, i].float()
        (alone.setdefault(key, layers) if n == 1 else multi.append((n, i, key, layers)))
print(f"{len(files)} steps; {len(alone)} alone states; {len(multi)} multi-row rows")
first = collections.Counter()
for n, i, key, layers in multi:
    if key not in alone:
        continue
    a = alone[key]
    diff = (layers - a).abs().amax(dim=1)
    bad = [l for l in range(diff.shape[0]) if diff[l] > 0]
    label = bad[0] if bad else "none"
    first[(n, label)] += 1
    if bad and first[(n, label)] <= 2:
        l = bad[0]
        cnt = int(((layers[l] - a[l]).abs() > 0).sum())
        print(f"rows {n} row {i} seq {key[1]}: first different layer {l} (max {float(diff[l]):.3g}, {cnt} elements), "
              f"then {[round(float(x), 3) for x in diff[l:l + 4]]}")
for (n, label), c in sorted(first.items(), key=str):
    print(f"rows {n}: first different stage layer {label}: x{c}")
