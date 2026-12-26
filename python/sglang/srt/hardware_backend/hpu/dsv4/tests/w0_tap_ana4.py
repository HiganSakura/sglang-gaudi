"""Origins by ordinal step: a request's k-th tapped decode step in the multi-row run against the same prompt's k-th
step alone (host keys are stale under the device pull: a pulled step is tapped before the host appended its
predecessor).  argv: tap dir"""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in", 6: "query", 7: "selected", 8: "mla_out", 9: "input_ids", 10: "embed", 11: "engram_or_hash"}
ORDER = [9, 10, 11, 5, 6, 7, 8, 0, 1, 2, 3, 4]
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone = collections.defaultdict(list); multi = collections.defaultdict(list)
for idx, f in enumerate(files):
    d = torch.load(f); n = len(d["rids"])
    for i in range(n):
        rec = (idx, n, d["seq_lens"][i], d["layers"][:, :, i].float())
        (alone if n == 1 else multi)[(d["prompts"][i], d["rids"][i] if n > 1 else "alone")].append(rec)
alone_by_prompt = {p: sorted(v) for (p, _), v in alone.items()}
print(f"{len(files)} steps; {len(alone_by_prompt)} alone prompts; {len(multi)} multi-row requests")
origins = collections.Counter(); inherited = clean = 0
for (prompt, rid), steps in multi.items():
    steps.sort(); ref = alone_by_prompt.get(prompt)
    if ref is None: print(f"  request {rid[-6:]}: no alone run for its prompt"); continue
    diverged = False
    for k, (idx, n, seq, layers) in enumerate(steps):
        if k >= len(ref): break
        diff = (layers - ref[k][3]).abs().amax(dim=2)
        hits = [(l, s) for l in range(diff.shape[0]) for s in ORDER if s < diff.shape[1] and diff[l, s] > 0]
        if not hits: clean += 1; continue
        l, s = hits[0]
        if not diverged:
            diverged = True; origins[(n, l, NAMES[s])] += 1
            same = [NAMES[q] for q in ORDER if q < diff.shape[1] and diff[l, q] > 0]
            print(f"ORIGIN request {rid[-6:]} step#{k} (host seq {seq}, file {idx}) rows {n}: L{l}/{NAMES[s]} max {float(diff[l, s]):.3g}; slots in L{l}: {same}; layers 0..{l-1} identical")
        else: inherited += 1
print(f"origins by (rows, layer, slot): {dict(origins)}; inherited later steps: {inherited}; clean steps: {clean}")
