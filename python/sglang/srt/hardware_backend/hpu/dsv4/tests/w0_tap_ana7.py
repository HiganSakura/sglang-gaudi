"""Origins keyed by the fed-token sequence recorded on the host (``fed`` in the tap files): a request's steps in file
order; a step whose fed token repeats the previous step's is a dropped launch (its relaunch replaces it); each remaining
step is compared with the alone run's step of the same ordinal, whose fed token must agree.  argv: tap dir"""
import glob, sys, torch, collections
NAMES = {0: "attn_out", 1: "attn_mix", 2: "moe_in", 3: "moe_out", 4: "layer_out", 5: "attn_in", 6: "query", 7: "selected", 8: "mla_out"}
ORDER = [5, 6, 7, 8, 0, 1, 2, 3, 4]
files = sorted(glob.glob(f"{sys.argv[1]}/tp0_*.pt"))
alone = collections.defaultdict(list); multi = collections.defaultdict(list)
for idx, f in enumerate(files):
    d = torch.load(f); n = len(d["rids"]); fed = d.get("fed") or [None] * n
    for i in range(n):
        (alone if n == 1 else multi)[(d["prompts"][i], d["rids"][i] if n > 1 else "alone")].append((idx, n, fed[i] if i < len(fed) else None, d["layers"][:, :, i].float()))
def dedupe(steps):
    out, last = [], object()
    for idx, n, fed, layers in sorted(steps):
        if fed == last and fed is not None: out[-1] = (idx, n, fed, layers); continue
        out.append((idx, n, fed, layers)); last = fed
    return out
ref = {p: dedupe(v) for (p, _), v in alone.items()}
print(f"{len(files)} steps; {len(ref)} alone prompts; {len(multi)} multi-row requests")
origins = collections.Counter(); inherited = clean = 0
for (prompt, rid), steps in multi.items():
    seq = dedupe(steps); r = ref.get(prompt)
    if r is None: print(f"  request {rid[-6:]}: no alone run"); continue
    diverged = False
    for k, (idx, n, fed, layers) in enumerate(seq):
        if k >= len(r): break
        if fed != r[k][2]:
            print(f"  request {rid[-6:]} step#{k} (file {idx}, rows {n}): fed {fed} vs alone {r[k][2]} - the token already differs"); break
        diff = (layers - r[k][3]).abs().amax(dim=2)
        hits = [(l, s, float(diff[l, s])) for l in range(diff.shape[0]) for s in ORDER if s < diff.shape[1] and diff[l, s] > 0]
        if not hits: clean += 1; continue
        l, s, v = hits[0]
        if not diverged:
            diverged = True; origins[(n, l, NAMES[s])] += 1
            same = [NAMES[q] for q in ORDER if q < diff.shape[1] and diff[l, q] > 0]
            print(f"ORIGIN request {rid[-6:]} step#{k} (file {idx}) rows {n} fed {fed}: L{l}/{NAMES[s]} max {v:.3g}; slots in L{l}: {same}; layers 0..{l-1} identical")
        else: inherited += 1
print(f"origins by (rows, layer, slot): {dict(origins)}; inherited later steps: {inherited}; clean steps: {clean}")
