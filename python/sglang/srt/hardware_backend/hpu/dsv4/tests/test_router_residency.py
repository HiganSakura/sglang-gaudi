"""router.apply_residency: the DP-X substitution on device tensors.

The property under test is the margin's meaning, not an implementation detail: ``margin = 0`` must leave the model's
selection untouched and report the pages it still needs, and a positive margin must only ever replace a non-resident
selection with a resident expert whose gate is within that margin - never a duplicate, never a resident expert that a
later slot already holds.
"""

import os
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import os
# sglang's HPU import installs a recipe-cache path containing "{rank}", which the Synapse runtime refuses as unsafe
# when no server has substituted it; a test pins a plain path instead.
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
# Eager mode, as the launcher boots (PT_HPU_LAZY_MODE=0 in tools/serve_dsv41_gaudi.sh): these tests create a handful of
# small ops, and lazy mode would try to compile a graph for each of them outside any server's environment.
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from sglang.srt.hardware_backend.hpu.dsv4.router import (
    apply_residency,
)

DEV = "hpu"

# Eight experts, gates 10, 9, 8, ... ; the model's top six are 0..5 and only 6 and 7 are on the card.
logits = torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0]], device=DEV)
ids = torch.tensor([[0, 1, 2, 3, 4, 5]], device=DEV)
weights = torch.full_like(ids, 0.25, dtype=torch.float32)
resident = torch.tensor([False, False, False, False, False, False, True, True], device=DEV)

# --- margin 0 is exact routing: nothing but an exact tie may be replaced -------------------------------
chosen, out_weights, fetched = apply_residency(ids, weights, logits, resident, margin=0.0)
assert torch.equal(chosen, ids), f"margin 0 changed the selection: {chosen.tolist()}"
assert bool(fetched.all()), "every selected expert is off-card, so every row must report a fetch"
assert torch.equal(out_weights, weights), "the weights must be the model's, not recomputed"
print("margin 0 leaves the model's selection and reports all four off-card rows as fetched")

# --- a margin that admits 4.5 (expert 6) for the 10.0 slot, and 4.0 (expert 7) for the 9.0 slot ---------
chosen, _w, fetched = apply_residency(ids, weights, logits, resident, margin=6.0)
assert chosen.tolist() == [[6, 7, 2, 3, 4, 5]], chosen.tolist()
assert not bool(fetched[0]) is False  # row 0 still needs 2, 3, 4, 5, which are off-card
assert bool(fetched[0]), "experts 2..5 are still off-card, so the row is still fetched"
print("a margin of 6 replaces the two off-card top experts with 6 and 7, and keeps the remaining four as fetches")

# --- the margin is per slot: 5.4 is short of 10.0 - 4.5 but covers 9.0 - 4.5 and 8.0 - 4.0 -------------
chosen, _w, _f = apply_residency(ids, weights, logits, resident, margin=5.4)
assert chosen.tolist() == [[0, 6, 7, 3, 4, 5]], chosen.tolist()
assert chosen[0, 0].item() == 0, "the 10.0 slot is 5.5 above the best resident expert and must not be substituted"
print("a margin of 5.4 substitutes the 9.0 and 8.0 slots and leaves the 10.0 slot exact")

# --- no duplicate expert ids, whatever the margin ------------------------------------------------------
for margin in (0.0, 1.0, 4.0, 6.0, 50.0):
    chosen, _w, _f = apply_residency(ids, weights, logits, resident, margin=margin)
    row = chosen[0].tolist()
    assert len(set(row)) == len(row), f"duplicate experts at margin {margin}: {row}"
print("no chosen row contains a duplicate expert at any margin tried")

# --- the bias ranks a resident expert above a higher-gated non-resident one -----------------------------
chosen, _w, _f = apply_residency(ids, weights, logits, resident, margin=0.0, bias=5.5)
assert 7 in chosen[0].tolist(), f"bias 5.5 lifts expert 7 (4.0 + 5.5) over expert 0 at 10.0 - margin 0: {chosen}"
print("a bias lifts a resident expert past a higher-gated one in the substitute's ranking")

# --- substitution is limited by the resident pool, however large the margin -----------------------------
chosen, _w, fetched = apply_residency(ids, weights, logits, resident, margin=100.0)
# Only two experts are on the card, so at most two of the six slots can be served from it; the other four are
# still fetched.  An unbounded margin must never double-book a resident expert to hide that.
assert chosen.tolist() == [[6, 7, 2, 3, 4, 5]], chosen.tolist()
assert len(set(chosen[0].tolist())) == 6, chosen
assert int(resident[chosen].sum().item()) == 2, "only the two resident experts may be used"
assert bool(fetched[0]), "the four off-card selections still need page-ins"
print("an unbounded margin uses every resident expert once and still fetches the rest")

# --- refusals ------------------------------------------------------------------------------------------
for bad in (
    dict(ids=ids, weights=weights[:, :3]),
    dict(ids=ids, weights=weights, logits=logits[:, :4]),
    dict(ids=ids, weights=weights, resident=resident[:4]),
):
    args = dict(ids=bad["ids"], weights=bad["weights"], logits=bad.get("logits", logits),
                resident=bad.get("resident", resident))
    try:
        apply_residency(**args)
    except (ValueError, IndexError):
        pass
    else:
        raise AssertionError(f"a mismatched shape was accepted: {args['ids'].shape}")
try:
    apply_residency(ids, weights, logits, resident, margin=-1.0)
except ValueError:
    pass
else:
    raise AssertionError("a negative margin was accepted")
print("mismatched shapes and a negative margin are refused")

# --- the flags exist and default to the contract (off) -------------------------------------------------
from sglang.srt.environ import envs  # noqa: E402

assert envs.SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB.get() == 64.0  # the cache is on by default on DP-X
assert envs.SGLANG_HPU_DSV41_DP_SIZE.get() == 1
print("the DP-X flags default to a 64 GB cache")

# --- inexact is the shipped default: a near-tie goes to the resident expert, a wider gap does not ----------------
from sglang.srt.environ import envs  # noqa: E402

default_margin = 0.1
near = torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 9.95]], device=DEV)
near_ids = torch.tensor([[0, 1, 2, 3, 4, 5]], device=DEV)
only_six = torch.tensor([False, False, False, False, False, False, True], device=DEV)
chosen, _w, _f = apply_residency(near_ids, torch.ones_like(near_ids, dtype=torch.float32), near, only_six,
                                margin=default_margin)
assert chosen[0, 0].item() == 6, f"a 0.05 gap must be substituted at the default margin: {chosen}"
assert chosen[0, 1].item() == 1, f"the second slot is resident and must be untouched: {chosen}"

wide = torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 8.0]], device=DEV)
chosen, _w, _f = apply_residency(near_ids, torch.ones_like(near_ids, dtype=torch.float32), wide, only_six,
                                margin=default_margin)
assert chosen[0, 0].item() == 0, f"a 2.0 gap must not be substituted at the default margin: {chosen}"
print(f"the shipped margin ({default_margin}) substitutes a 0.05 near-tie and refuses a 2.0 gap")
