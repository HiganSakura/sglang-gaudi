import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4 import streamed_topk as ST, grouped_ops as GO, attention_layouts as AL

# --- ordered_reduce: fixed summation order, BF16 output ---
v = torch.randn(5, 6, dtype=torch.bfloat16)
out = GO.ordered_reduce(v)
assert out.dtype == torch.bfloat16 and out.shape == (5,)
want = v[:, 0].float()
for i in range(1, 6):
    want = want + v[:, i].float()
assert torch.equal(out, want.to(torch.bfloat16)), "must sum left-to-right in FP32"
# the fixed order matters: a different order can differ in the last bits
alt = v.float().sum(-1).to(torch.bfloat16)
print(f"ordered_reduce OK: left-to-right FP32 sum; matches sum(-1) here = {torch.equal(out, alt)}")

# --- expert_owners: dedup across tokens, keep repeats within a token distinct ---
ids = torch.tensor([[3, 3, 5], [3, 5, 3]], dtype=torch.int32)   # 2 tokens x 3 experts
active, rows = GO.expert_owners(ids)
assert active.shape == (1, 6) and rows.shape == (6,)
# token0: (3,3,5) -> the two 3s are separate occurrences; token1: (3,5,3)
# expert 3 appears in both tokens, expert 5 in both, so every route shares an owner
# across tokens but the two 3s inside token0 must not collide.
# rows encode (owner, token), so the same expert in two different tokens needs two
# different rows -- they read different activations.  Distinctness is per (owner, token).
owners = rows.tolist()
assert int(active.sum()) == 3, f"3 (expert, occurrence) owners expected, got {int(active.sum())}"
assert len(set(owners)) == 6, f"one row per (owner, token) pair, got {sorted(set(owners))}"
# the two 3s inside token 0 must NOT share a row: separate occurrence -> separate owner
assert owners[0] != owners[1], "repeated id in one token must not collide"
# same expert, same occurrence number, different token -> different rows
assert owners[0] != owners[3], "same owner in another token must get its own row"
print(f"expert_owners OK: 6 routes -> {int(active.sum())} owners, {len(set(owners))} (owner,token) rows")
# repeated id inside one token keeps a distinct occurrence number
ids2 = torch.tensor([[7, 7, 7]], dtype=torch.int32)
a2, r2 = GO.expert_owners(ids2)
assert int(a2.sum()) == 3, f"three occurrences of one expert in one token must stay distinct, got {int(a2.sum())}"
assert len(set(r2.tolist())) == 3, "each occurrence gets its own row"
print("   repeated id within a single token stays distinct (3 occurrences, 3 owners, 3 rows)")

# --- grouped_gather: gathers rows and zeroes invalid routes' weights ---
value = torch.arange(24, dtype=torch.float32).reshape(6, 4)
routing = torch.arange(12, dtype=torch.float32).reshape(2, 6)
slots = torch.tensor([[0, 6, -1], [1, 7, 2]], dtype=torch.int64)
sel, route = GO.grouped_gather(value, routing, slots)
assert sel.shape == (2, 3, 4) and route.shape == (2, 3)
assert torch.equal(sel[0, 1], value[1]), "slot 6 -> token 1"
assert torch.equal(sel[1, 2], value[0]), "slot 2 -> token 0"
assert float(route[0, 2]) == 0.0, "-1 slot must produce zero routing weight"
print("grouped_gather OK: rows gathered by slot//6, invalid slots zero their weight")

# --- route_batches: every route appears exactly once across the yielded batches ---
ids = np.array([[0, 1, 1], [2, 2, 0], [1, 3, 3]], dtype=np.int64)   # 3 tokens x 6? no: 3 cols
ids = np.array([[0, 1, 1, 2, 2, 0], [1, 3, 3, 0, 1, 2]], dtype=np.int64)  # 2x6
seen = []
for expert_ids, slots, valid in GO.route_batches(ids, experts=4):
    flat = slots.reshape(-1)
    seen.extend(int(x) for x in flat[flat >= 0].tolist())
assert sorted(seen) == sorted(range(ids.size)), f"routes covered {len(seen)} of {ids.size}"
print(f"route_batches OK: all {ids.size} routes yielded exactly once across batches")

# --- prefill_full_selection_step: merged top-k equals the top-k of the concatenation ---
torch.manual_seed(0)
B, N = 2, 16
scores = torch.randn(B, N)
rows = torch.arange(N, dtype=torch.int32)
best_s, best_r, _, _ = ST.prefill_full_selection_step(
    scores, rows, positions=torch.tensor([100]*B), best_scores=None, best_rows=None,
    block_scores=None, block_rows=None, ratio=1, publish_candidates=False)
k = best_s.shape[-1]
assert k == min(ST._BEST_WIDTH, N)
want_v, want_i = scores.topk(k, dim=-1, sorted=False)
# the same SET of values must be selected (order within ties may differ)
assert torch.allclose(best_s.sort(-1).values, want_v.sort(-1).values), "merged top-k values differ"
picked = scores.gather(1, best_r.long())
assert torch.allclose(picked.sort(-1).values, want_v.sort(-1).values), "selected rows must hold the top values"
print(f"prefill_full_selection_step OK: selects the true top-{k} of {N} values")

# a second call must merge with the previous best, not replace it
extra = torch.randn(B, N)
merged, merged_r, _, _ = ST.prefill_full_selection_step(
    extra, rows, positions=torch.tensor([100]*B), best_scores=best_s, best_rows=best_r,
    block_scores=None, block_rows=None, ratio=1, publish_candidates=False)
both = torch.cat((scores, extra), 1)
want_both = both.topk(k, dim=-1, sorted=False).values
# The accumulator is a growing candidate buffer capped at _BEST_WIDTH (512); it does not
# trim to k per call, the final consumer does.  So the property is that its top-k is the
# true top-k of everything seen, not that it holds exactly k rows.
assert merged.shape[-1] == 2 * k, f"accumulator should hold both tiles, got {merged.shape[-1]}"
kbest = merged.topk(k, dim=-1).values
assert torch.allclose(kbest.sort(-1).values, want_both.topk(k, dim=-1).values.sort(-1).values), \
    "the accumulator's top-k must equal the true top-k of both tiles"
print(f"   merging preserves the global top-{k} inside a {merged.shape[-1]}-wide accumulator")

# --- attention layouts: -1 preserved end to end ---
swa = torch.arange(8, dtype=torch.int32)
physical = torch.tensor([[0, 1, 2], [3, -1, 5]], dtype=torch.int32)
selected = torch.tensor([[10, 11, -1], [20, -1, 22]], dtype=torch.int32)
# window shares the query dim with selected: one row of window entries per query
window = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
row_ids, idx = AL.selected_attention_layout(physical, selected, window, swa, torch.arange(6, dtype=torch.int32))
assert row_ids.shape == (1, swa.numel() + physical.numel()), row_ids.shape   # every SWA row once, then the selected rows
assert idx.shape == (2, 5), idx.shape
assert int((idx < -1).sum()) == 0, "indices must never go below -1"
assert int((idx == -1).sum()) >= 2, "invalid selections must stay -1"
r2, i2, l2 = AL.shared_prefix_attention_layout(physical, selected, window, swa)
# the shared layout keeps ONE row per selected column (taken from the last query),
# because consecutive positions make the last prefix contain every earlier query's rows
assert r2.shape == (1, swa.numel() + selected.shape[-1]), r2.shape
assert int((i2 == -1).sum()) >= 1 and int((l2 >= 0).all()) == 1
assert torch.equal(l2, window.shape[-1] + (selected >= 0).sum(-1, dtype=torch.int32)), "lengths must count valid selections"
print("selected/shared_prefix layouts OK: -1 preserved, lengths count only valid selections")
print("\nTOPK + GROUPED + LAYOUT TESTS PASSED")
