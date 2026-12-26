"""Origins by ordinal step with drop-aware alignment: when a request's step k departs from the alone run only as a
token mismatch at L0 (a dropped speculative step tapped before its relaunch), that step is skipped and the
comparison continues from the relaunch; the first real difference after a drop names its slot.  argv: tap dir"""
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
ref_by_prompt = {p: sorted(v) for (p, _), v in alone.items()}
print(f"{len(files)} steps; {len(ref_by_prompt)} alone prompts; {len(multi)} multi-row requests")
def first_hit(layers, ref):
    diff = (layers - ref).abs().amax(dim=2)
    hits = [(l, s, float(diff[l, s])) for l in range(diff.shape[0]) for s in ORDER if s < diff.shape[1] and diff[l, s] > 0]
    return hits[0] if hits else None, diff
origins = collections.Counter(); inherited = clean = drops = 0
for (prompt, rid), steps in multi.items():
    steps.sort(); ref = ref_by_prompt.get(prompt)
    if ref is None: print(f"  request {rid[-6:]}: no alone run"); continue
    k = 0; diverged = False; m = 0
    while m < len(steps) and k < len(ref):
        idx, n, seq, layers = steps[m]
        hit, diff = first_hit(layers, ref[k][3])
        if hit is None: clean += 1; m += 1; k += 1; continue
        l, s, v = hit
        if l == 0 and s == 9 and m + 1 < len(steps):
            nxt_hit, _ = first_hit(steps[m + 1][3], ref[k][3])
            if nxt_hit is None or nxt_hit[1] != 9:
                drops += 1
                print(f"  drop: request {rid[-6:]} step#{m} (host seq {seq}, file {idx}, rows {n}) is a dropped launch; relaunch at file {steps[m+1][0]}" + ("" if nxt_hit is None else f" differs: L{nxt_hit[0]}/{NAMES[nxt_hit[1]]} max {nxt_hit[2]:.3g}"))
                m += 1; continue
        if not diverged:
            diverged = True; origins[(n, l, NAMES[s])] += 1
            same = [NAMES[q] for q in ORDER if q < diff.shape[1] and diff[l, q] > 0]
            print(f"ORIGIN request {rid[-6:]} step#{m} (host seq {seq}, file {idx}) rows {n}: L{l}/{NAMES[s]} max {v:.3g}; slots in L{l}: {same}; layers 0..{l-1} identical")
        else: inherited += 1
        m += 1; k += 1
print(f"origins by (rows, layer, slot): {dict(origins)}; dropped launches skipped: {drops}; inherited later steps: {inherited}; clean steps: {clean}")
