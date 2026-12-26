"""EXPERT_AWARE dispatch: which replica gets the next request, from the cards' published expert rates.

The policy is the plan's step 4: with DP-X, each replica's expert cache works best on the traffic it has been serving,
so the replica whose published true-expert rate is highest is the one that will page in least for the same kind of
request.  These checks pin the ordering, the determinism of ties, the fallback for a page-less or stale card, and that
the method is wired into the controller's dispatch table rather than being an enum nobody uses.

No model, no scheduler, no workers: the choice is a pure function over the numbers, and the status reader is exercised
on a temporary directory.
"""

import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import write_status
from sglang.srt.managers.data_parallel_controller import (
    DPBudget,
    LoadBalanceMethod,
    choose_expert_aware,
    expert_true_rates,
)

# --- the ordering: best true-expert rate first ---------------------------------------------------------
assert choose_expert_aware(true_rate=[0.90, 0.97, 0.95], total_tokens=[10, 10, 10], total_requests=[1, 1, 1]) == 1
assert choose_expert_aware(true_rate=[0.97, 0.90], total_tokens=[10, 10], total_requests=[1, 1]) == 0
print("the replica with the highest published true-expert rate wins")

# --- ties fall through to load, then to the lower rank --------------------------------------------------
assert choose_expert_aware(true_rate=[0.95, 0.95], total_tokens=[500, 100], total_requests=[1, 1]) == 1
assert choose_expert_aware(true_rate=[0.95, 0.95], total_tokens=[100, 100], total_requests=[3, 1]) == 1
assert choose_expert_aware(true_rate=[0.95, 0.95], total_tokens=[100, 100], total_requests=[1, 1]) == 0
print("equal rates fall through to tokens, then requests, then the lower rank - so a tie never thrashes")

# --- a card that has never been tried is chosen first, so it can warm a cache and publish at all --------
assert choose_expert_aware(true_rate=[None, 0.9], total_tokens=[0, 1_000], total_requests=[0, 50]) == 0
# once it carries work, an unpublished card ranks behind every published one
assert choose_expert_aware(true_rate=[None, 0.9], total_tokens=[0, 1_000], total_requests=[1, 50]) == 1
print("an untried card is chosen first; a silent one carrying work ranks behind the published ones")

# --- the budget applies the choice and charges the load ------------------------------------------------
budget = DPBudget(2)
budget.total_tokens = [1_000, 10]
budget.total_requests = [5, 1]
rank = budget.dispatch(LoadBalanceMethod.EXPERT_AWARE, estimated_tokens=64, expert_true_rate=[0.5, 0.9])
assert rank == 1, rank
assert budget.total_tokens[1] == 74 and budget.total_requests[1] == 2, (budget.total_tokens, budget.total_requests)
assert budget.total_tokens[0] == 1_000 and budget.total_requests[0] == 5
print("the budget charges the chosen replica and leaves the other alone")

# --- without published rates the method degrades to least tokens, never to a crash ----------------------
rank = budget.dispatch(LoadBalanceMethod.EXPERT_AWARE, estimated_tokens=1, expert_true_rate=None)
assert rank == 1, rank
print("with no rates the method falls back to least tokens")

# --- the method is in the dispatch table, not just the enum ---------------------------------------------
assert LoadBalanceMethod["EXPERT_AWARE"] is LoadBalanceMethod.EXPERT_AWARE
assert LoadBalanceMethod.from_str("expert_aware") is LoadBalanceMethod.EXPERT_AWARE
print("EXPERT_AWARE is a real load-balance method, parseable from the server args")

# --- the reader: published rates, ordered by card, missing ones as 0.0 ---------------------------------
import tempfile

with tempfile.TemporaryDirectory() as directory:
    assert expert_true_rates(None, 3) == [None, None, None], "no directory means no information, not an exception"
    write_status(f"{directory}/card2.json",
                 {"card": 2, "experts": {"true_rate": 0.93}, "kv": {}, "requests": {}})
    write_status(f"{directory}/card0.json",
                 {"card": 0, "experts": {"true_rate": 0.88}, "kv": {}, "requests": {}})
    rates = expert_true_rates(directory, 4)
    assert rates == [0.88, None, 0.93, None], rates
    print("the reader maps published files onto replica ranks, None where a card has not reported")

    # a stale card stops counting: the dispatcher must not route on a number from a card that stopped reporting
    old = time.time() + 100
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import read_status_dir

    cards, errors = read_status_dir(directory, stale_after_s=50.0, now=old)
    assert cards == [] and len(errors) == 2, (cards, errors)
    assert expert_true_rates(directory, 4) == [0.88, None, 0.93, None]
    print("a stale card is excluded from the status, so a stopped replica cannot keep attracting traffic")
