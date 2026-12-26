import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.engram_hash import (
    EngramHashLayout, EngramTokenHistory, device_engram_parameters, _is_prime, find_next_prime)
from sglang.srt.hardware_backend.hpu.dsv4.flat_batch import (
    Phase, Slot, CompletedConsumer, RequestSlots, QuerySpan, FlatBatch)

# --- primes ---
for n in (2, 3, 97, 65537, 4294967291):
    assert _is_prime(n), n
for n in (0, 1, 4, 100, 4294967295):
    assert not _is_prime(n), n
assert find_next_prime(100, set()) == 101
assert find_next_prime(100, {101}) == 103, "must skip already-used primes"
print("primes OK: deterministic Miller-Rabin, allocation skips used primes")

# --- Engram layout + history ---
# The device ABI is a fixed 47 values: 3 scalars + 2 per multiplier + 3 per head slot
# (prime, offset, inv64).  With TP2 that means 3 + 2*max_ngram + 3*(3*heads/2) == 47,
# i.e. max_ngram=4 and heads=8.  A toy shape does not satisfy it, and the guard saying so
# is correct behaviour rather than an inconvenience.
max_ngram, heads, layers = 4, 8, [1, 2]
primes_needed = (max_ngram - 1) * heads            # per layer
# The table must hold the sum of its primes, and each prime starts above
# engram_vocab_size, so 4 primes need roughly 4 * (500 + a bit).
rows_per_layer = primes_needed * 2000
cfg = dict(engram_layer_ids=layers, engram_num_embeddings=[rows_per_layer] * 2,
           engram_max_ngram_size=max_ngram, engram_n_heads=heads,
           engram_compressed_vocab_size=64, engram_vocab_size=500,
           engram_pad_token_id=0, engram_head_dim=16)
layout = EngramHashLayout.from_config(cfg)
assert layout.primes.shape == (2, primes_needed)
assert layout.multipliers.shape == (2, max_ngram)
assert not layout.primes.flags.writeable and not layout.multipliers.flags.writeable, "arrays must be frozen"
assert len({int(m) for m in layout.multipliers.ravel()}) == layout.multipliers.size, "multipliers must be distinct"
assert all(int(m) % 2 == 1 for m in layout.multipliers.ravel()), "multipliers must be odd"
print(f"layout OK: primes {layout.primes.tolist()}, frozen arrays, distinct odd multipliers")

# There is one prime per (shift, head) pair, so a layer has (max_ngram-1)*heads head
# slots -- 4 here, not 2 -- and TP2 splits them 2/2.
assert layout.primes.shape[1] == (max_ngram - 1) * heads
shard0 = layout.head_shard(1, 0)
shard1 = layout.head_shard(1, 1)
hslots = (max_ngram - 1) * heads // 2          # per TP rank
assert (shard0["head_start"], shard0["head_stop"]) == (0, hslots), shard0
assert (shard1["head_start"], shard1["head_stop"]) == (hslots, 2 * hslots), shard1
assert shard0["row_start"] == 0
assert shard1["row_start"] == int(layout.primes[0, :hslots].sum()), "row_start must follow the head prefix"
assert shard1["row_stop"] <= rows_per_layer
assert shard0["head_sizes"] + shard1["head_sizes"] == layout.primes[0].tolist(), "ranks must partition the primes"
print("head_shard OK: TP ranks split heads and row ranges consistently")

# token map must cover exactly the compressed vocabulary
# The map must span exactly the compressed vocabulary: max + 1 == vocab_size.
# Compression happens in build_compressed_token_map; here the map just has to be valid.
token_map = np.arange(layout.vocab_size, dtype=np.int64)
h = EngramTokenHistory(layout, token_map)
h.reset("req-a")
toks = [5, 9, 12, 7]
b1 = h.prepare("req-a", toks)
assert b1.hash_ids.shape == (4, 2, (max_ngram - 1) * heads), b1.hash_ids.shape
assert b1.active_mask.all()
# prepare must NOT advance committed history
assert h.position == 0 and h.history.size == 0, "prepare must not commit"
# a discarded verification leaves history untouched
h.discard(b1)
assert h.position == 0 and h.history.size == 0, "discard must not advance"
print("engram history OK: prepare does not advance, discard leaves history untouched")

b2 = h.prepare("req-a", toks)
h.commit(b2, 3)
assert h.position == 3, h.position
assert h.history.size == max_ngram - 1, h.history.size
# stale batch must be refused
try:
    h.commit(b2, 1); raise AssertionError("stale batch must not commit")
except RuntimeError as e:
    assert "Stale" in str(e), e
print("engram commit OK: advances by the committed count, refuses a stale batch")

# determinism: the same prefix produces the same hashes
h2 = EngramTokenHistory(layout, token_map); h2.reset("req-b")
hb = h2.prepare("req-b", toks); h2.commit(hb, 3)
assert np.array_equal(b1.hash_ids, hb.hash_ids), "same tokens must hash identically"
print("   hashing is deterministic across histories")

# image rows are inactive and hash as padding
img = h.prepare("req-a", [1, 2], [False, True])
assert img.active_mask.tolist() == [True, False], img.active_mask.tolist()
h.discard(img)
print("   image-masked rows are marked inactive")

# --- device parameter ABI ---
params = device_engram_parameters(layout, 1, 0, pad_id=0)
assert len(params) == 47, len(params)
assert all(isinstance(p, int) and -2**31 <= p < 2**31 for p in params), "all values must fit int32"
assert all(p == int(p) for p in params)
print("device_engram_parameters OK: exactly 47 int32-able values")

# --- flat batch ---
slots = RequestSlots(4)
a = slots.acquire("r1"); b = slots.acquire("r2")
assert a.index != b.index and a.generation == 1
assert slots.acquire("r1") is a, "re-acquiring must return the same slot"
slots.submitted(a, CompletedConsumer())
slots.release(a)
assert slots.acquire("r3").index == a.index, "a retired slot may be reused"
print("RequestSlots OK: distinct slots, idempotent acquire, reuse after retire")

spans = [QuerySpan(Slot("r1", 0, 1), 0, (5,), Phase.DECODE, (1,) * 1),
         QuerySpan(Slot("r2", 1, 1), 100, (6,), Phase.DECODE, (1,) * 1)]
fb = FlatBatch.create(spans, maximum=4096, budget=16, capacity=4)
assert fb.token_count == 2 and fb.decode_bucket == 2, (fb.token_count, fb.decode_bucket)
t = fb.tensors()
assert t["token_ids"].tolist() == [5, 6]
assert t["positions"].tolist() == [0, 100]
assert t["request_slots"].tolist() == [0, 1]
print("FlatBatch OK: decode bucket, offsets and metadata tensors")

# decode with more than one token must be refused
try:
    FlatBatch.create([QuerySpan(Slot("r1", 0, 1), 0, (5, 6), Phase.DECODE, (1,))],
                     maximum=4096, budget=16, capacity=4)
    raise AssertionError("multi-token decode must be refused")
except ValueError:
    pass
# unpaged intervals must be refused
try:
    FlatBatch.create([QuerySpan(Slot("r1", 0, 1), 300, (5,), Phase.PREFILL, (1,))],
                     maximum=4096, budget=16, capacity=4)
    raise AssertionError("interval beyond its pages must be refused")
except ValueError:
    pass
# padding is marked unowned
padded = fb.tensors(token_capacity=4)
assert padded["request_slots"].tolist() == [0, 1, -1, -1], padded["request_slots"].tolist()
assert padded["positions"].tolist()[2:] == [-1, -1]
print("FlatBatch validation OK: refuses multi-token decode and unbacked intervals; padding marked -1")
print("\nENGRAM + FLAT BATCH TESTS PASSED")
