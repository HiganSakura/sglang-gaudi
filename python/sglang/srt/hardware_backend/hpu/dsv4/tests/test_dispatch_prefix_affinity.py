"""PREFIX_AFFINITY dispatch: a request follows its prefix to the replica that served it.

The policy is the cheap one of the plan's step 4: the dispatcher already sees every request's tokens, so it can
remember which replica took a prefix and send the next matching request there, letting that replica's radix tree and
expert pages do the work.  Nothing in the schedulers has to report anything - which is why this is the policy to
prefer over EXPERT_AWARE when both are available.

These checks pin the table (key, lookup, bounded eviction, short requests), the charge-without-dispatch path a hit
takes, and the method's registration.  No scheduler, no model, no device.
"""

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

from sglang.srt.managers.data_parallel_controller import (
    DPBudget,
    LoadBalanceMethod,
    PrefixAffinityTable,
    affinity_table_from_env,
)

PREFIX = 4

# --- a key is the prefix, and two different prefixes are two keys -------------------------------------
table = PrefixAffinityTable(capacity=8, prefix_tokens=PREFIX)
a = table.key([1, 2, 3, 4, 5, 6])
b = table.key([5, 6, 7, 8, 9, 9])
# two requests that share a prefix share the key even when their continuations differ: that is the point of
# affinity - the replica can reuse the prefix - so the key must ignore everything past the prefix.
same = table.key([1, 2, 3, 4, 7, 7])
assert a == (1, 2, 3, 4) == same, (a, same)
assert a != b, (a, b)
assert table.key([1, 2, 3]) is None, "a request shorter than the prefix has no key"
assert table.key(None) is None
print("the key is the first prefix_tokens of the request, and a short request has none")

# --- a recorded prefix is found; a re-record moves it, and capacity evicts the oldest ------------------
assert table.lookup(a) is None
table.record(a, 2)
table.record(b, 0)
assert table.lookup(a) == 2 and table.lookup(b) == 0
table.record(a, 3)  # the same prefix moved to another replica
assert table.lookup(a) == 3 and len(table) == 2

tiny = PrefixAffinityTable(capacity=2, prefix_tokens=PREFIX)
tiny.record((1,), 0)
tiny.record((2,), 1)
tiny.record((3,), 2)  # evicts (1,)
assert tiny.lookup((1,)) is None and tiny.lookup((3,)) == 2, list(tiny._rank)
print("a recorded prefix is found, a re-record replaces the replica, and capacity evicts the oldest")

# --- a hit charges the chosen replica and dispatches nothing; a miss chooses and records --------------
budget = DPBudget(2)
budget.total_tokens, budget.total_requests = [100, 10], [2, 1]
table = PrefixAffinityTable(capacity=8, prefix_tokens=PREFIX)
table.record(a, 1)

# hit
rank = table.lookup(a)
assert rank == 1
budget.charge(rank, estimated_tokens=32)
assert budget.total_tokens[1] == 42 and budget.total_requests[1] == 2
assert budget.total_tokens[0] == 100, "a hit must not charge the other replica"

# miss: least tokens chooses, then the choice is recorded
rank = budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=32)
assert rank == 1, rank
table.record(b, rank)
assert table.lookup(b) == 1
print("a hit charges only its replica; a miss picks least-tokens and records where it went")

# --- the method is registered and parseable ------------------------------------------------------------
assert LoadBalanceMethod["PREFIX_AFFINITY"] is LoadBalanceMethod.PREFIX_AFFINITY
assert LoadBalanceMethod.from_str("prefix_affinity") is LoadBalanceMethod.PREFIX_AFFINITY
print("PREFIX_AFFINITY is a real load-balance method, parseable from the server args")

# --- a table with no capacity or no prefix length is refused rather than silently useless ---------------
for kwargs in ({"capacity": 0, "prefix_tokens": 4}, {"capacity": 4, "prefix_tokens": 0}):
    try:
        PrefixAffinityTable(**kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError(f"PrefixAffinityTable accepted {kwargs}")
print("a table with no capacity or no prefix length is refused")

# --- the table is configured, not guessed: two flags, and the prefix defaults to one state page ----------------
import os as _os

table = affinity_table_from_env()
assert table.capacity == 4096 and table.prefix_tokens == 128, (table.capacity, table.prefix_tokens)
_os.environ["SGLANG_HPU_DSV41_AFFINITY_CAPACITY"] = "8"
_os.environ["SGLANG_HPU_DSV41_AFFINITY_PREFIX_TOKENS"] = "256"
try:
    tuned = affinity_table_from_env()
    assert tuned.capacity == 8 and tuned.prefix_tokens == 256, (tuned.capacity, tuned.prefix_tokens)
finally:
    del _os.environ["SGLANG_HPU_DSV41_AFFINITY_CAPACITY"]
    del _os.environ["SGLANG_HPU_DSV41_AFFINITY_PREFIX_TOKENS"]
print("the affinity table takes its size and prefix length from the two flags, 4096 and one 128-token page by default")
