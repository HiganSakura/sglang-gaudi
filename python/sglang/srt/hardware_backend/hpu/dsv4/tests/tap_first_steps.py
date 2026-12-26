"""For every multi-row request in a tap directory: its steps up to seq+2 past its first multi-row step - file index,
rows, the fed token (slot 9), the host's last output ids, and whether the step equals the alone state."""
import glob, sys, torch, collections
d = sys.argv[1]; files = sorted(glob.glob(f"{d}/tp0_*.pt"))
alone = {}; multi = collections.defaultdict(list)
for idx, f in enumerate(files):
    t = torch.load(f); n = len(t["rids"])
    for i in range(n):
        key = (t["prompts"][i], t["seq_lens"][i], tuple(t["output_ids"][i]))
        layers = t["layers"][:, :, i].float()
        fed = int(layers[0, 9, 0].item()) if layers.shape[1] > 9 else -1
        if n == 1: alone.setdefault(key, (layers, fed))
        else: multi[t["rids"][i]].append((idx, t["seq_lens"][i], n, fed, tuple(t["output_ids"][i])[-2:], key, layers))
for rid, steps in multi.items():
    steps.sort(key=lambda s: (s[1], s[0])); first = steps[0][1]
    print(f"request {rid[-6:]}: first multi-row seq {first}")
    for idx, seq, n, fed, tail, key, layers in steps:
        if seq > first + 3: break
        a = alone.get(key)
        eq = "no-alone" if a is None else ("EQUAL" if torch.equal(layers, a[0]) else f"DIFF(alone fed {a[1]})")
        print(f"   file {idx:5d} seq {seq} rows {n} fed {fed:7d} host_out_tail {tail} {eq}")
