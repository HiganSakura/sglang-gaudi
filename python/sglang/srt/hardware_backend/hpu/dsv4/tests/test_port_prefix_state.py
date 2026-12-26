import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4 import prefix_state as PS
from sglang.srt.hardware_backend.hpu.dsv4.flat_batch import Slot, CompletedConsumer, RequestSlots

class Fence:
    def __init__(self, done=True): self.done = done
    def query(self): return self.done
    def synchronize(self): self.done = True

class Layer(torch.nn.Module):
    def __init__(self, capacity, dim=4, extra=None):
        super().__init__()
        self.register_buffer("swa", torch.zeros(capacity * 256, dim))
        self.register_buffer("kv_history", torch.zeros(capacity * 8, dim))
        self.register_buffer("score_history", torch.zeros(capacity * 8, dim))
        if extra: self.register_buffer(extra, torch.zeros(capacity * 8, dim))

class Program:
    pp_rank, tp_rank, generation, precision_fingerprint = 0, 0, 1, "fp-abc"

class Bank:
    def __init__(self, capacity=2, layers=None, extra=None):
        self.capacity = capacity
        self.program = Program()
        self.slots = RequestSlots(capacity)
        self.pending = None
        self.page_versions = {}
        self.layers = layers if layers is not None else {0: Layer(capacity, extra=extra)}
        self.page_versions[0] = (1, list(range(1, 17)))   # 16 pages of 128 tokens

bank = Bank()
slot = bank.slots.acquire("r1")
assert slot.generation == 1

# --- capture: quiescence, hash, page alignment, budget ---
snap = PS.BatchPrefixSnapshot.capture(bank, slot, 256, b"hash-a", Fence(),
                                      record_done=lambda: Fence())
assert snap.num_tokens == 256 and snap.block_ids == (1, 2), snap.block_ids
assert set(snap.tensors) == {(0, "swa"), (0, "kv_history"), (0, "score_history")}, sorted(snap.tensors)
assert snap.allocated_bytes > 0
print(f"capture OK: 3 auxiliary buffers, {snap.num_tokens} tokens, {len(snap.block_ids)} pages, {snap.allocated_bytes} bytes")

# not quiescent
bank.pending = object()
try:
    PS.BatchPrefixSnapshot.capture(bank, slot, 256, b"h", Fence(), record_done=lambda: Fence())
    raise AssertionError("pending producer must block capture")
except RuntimeError: pass
bank.pending = None
try:
    # an UNFINISHED producer fence must block capture
    PS.BatchPrefixSnapshot.capture(bank, slot, 256, b"h", Fence(done=False), record_done=lambda: Fence())
    raise AssertionError("a consumer that has not completed must block capture")
except RuntimeError: pass
print("   pending producer and unfinished consumer both block capture")

for bad_tokens in (0, 100, 255):
    try:
        PS.BatchPrefixSnapshot.capture(bank, slot, bad_tokens, b"h", Fence(), record_done=lambda: Fence())
        raise AssertionError(f"{bad_tokens} must be refused: not a whole 128-page boundary")
    except ValueError: pass
try:
    PS.BatchPrefixSnapshot.capture(bank, slot, 256, "not-bytes", Fence(), record_done=lambda: Fence())
    raise AssertionError("non-bytes hash must be refused")
except ValueError: pass
print("   non-page-aligned token counts and non-bytes hashes refused")

# an unaccounted buffer must be refused
bad_bank = Bank(extra="surprise")
bad_slot = bad_bank.slots.acquire("r9")
try:
    PS.BatchPrefixSnapshot.capture(bad_bank, bad_slot, 256, b"h", Fence(), record_done=lambda: Fence())
    raise AssertionError("an unaccounted auxiliary buffer must be refused")
except ValueError as e:
    assert "surprise" in str(e), e
print("   an unaccounted auxiliary buffer is named and refused")

# pages must belong to the current slot generation
bank.page_versions[0] = (99, list(range(1, 17)))
try:
    PS.BatchPrefixSnapshot.capture(bank, slot, 256, b"h", Fence(), record_done=lambda: Fence())
    raise AssertionError("stale page generation must be refused")
except RuntimeError: pass
bank.page_versions[0] = (1, list(range(1, 17)))
print("   pages from a stale slot generation are refused")

# --- restore: validates every binding before mutating ---
bank.slots.submitted(slot, CompletedConsumer())
bank.layers[0].swa.zero_()
assert torch.count_nonzero(bank.layers[0].swa) == 0
snap.restore(bank, slot, 256, b"hash-a", CompletedConsumer(), record_done=lambda: Fence())
print("restore OK: accepted the matching identity, hash, position and pages")

for kwargs, label in (
    (dict(num_tokens=128), "position"),
    (dict(block_hash=b"other"), "hash"),
):
    try:
        snap.restore(bank, slot, kwargs.get("num_tokens", 256), kwargs.get("block_hash", b"hash-a"),
                     CompletedConsumer(), record_done=lambda: Fence())
        raise AssertionError(f"a changed {label} must be refused")
    except (ValueError, RuntimeError): pass
print("   changed position and changed hash refused")

Program.precision_fingerprint = "fp-different"
try:
    snap.restore(bank, slot, 256, b"hash-a", CompletedConsumer(), record_done=lambda: Fence())
    raise AssertionError("a changed precision fingerprint must be refused")
except ValueError: pass
Program.precision_fingerprint = "fp-abc"
print("   changed precision fingerprint refused")

bank.page_versions[0] = (1, [7, 8])
try:
    snap.restore(bank, slot, 256, b"hash-a", CompletedConsumer(), record_done=lambda: Fence())
    raise AssertionError("different pages must be refused")
except ValueError: pass
bank.page_versions[0] = (1, list(range(1, 17)))
print("   a checkpoint that no longer owns its pages is refused")

# --- a split tail restores only the rows it owns ------------------------------------------------
# The node's SWA covers [span_start, span_stop); a tail split at `split_at` owns [split_at, span_stop), so its row j is
# source row split_at - span_start + j.  Restoring slot for slot would write the head's rows into the tail's slots
# (SERVING_PERFORMANCE.md 470, 540-541, 582, 599).
bank_s = Bank(); slot_s = bank_s.slots.acquire("split")
swa = bank_s.layers[0].swa
source_rows = torch.arange(256, dtype=swa.dtype).unsqueeze(-1).expand(256, swa.shape[1])
swa[slot_s.index * 256:(slot_s.index + 1) * 256] = source_rows
snap_s = PS.BatchPrefixSnapshot.capture(bank_s, slot_s, 256, b"hash-split", Fence(),
                                        record_done=lambda: Fence())
assert (snap_s.span_start, snap_s.span_stop) == (0, 256), (snap_s.span_start, snap_s.span_stop)
swa[slot_s.index * 256:(slot_s.index + 1) * 256] = 0
tail = bank_s.slots.acquire("tail") if False else slot_s  # restore into the same slot window
split_at = 200
snap_s.restore_split(bank_s, tail, 256, b"hash-split", Fence(), split_at=split_at, record_done=lambda: Fence())
restored = swa[slot_s.index * 256:(slot_s.index + 1) * 256]
rows = 256 - split_at
assert torch.equal(restored[:rows, 0], torch.arange(split_at, 256, dtype=swa.dtype)), restored[:4, 0].tolist()
assert torch.count_nonzero(restored[rows:]) == 0, "rows past the node's span must not be invented"
print(f"a split tail restores {rows} rows from source row {split_at}, and leaves the rest of its window alone")

# --- store: generations, publish, discard ---
store = PS.BatchPrefixStore(capacity=2, maximum_bytes=1 << 30)
bank2 = Bank(); slot2 = bank2.slots.acquire("s1")
t = PS.PrefixStateTicket(index=0, generation=1)
# the copy fence is left UNFINISHED so publish must refuse
store.capture(t, bank2, slot2, 256, b"hash-b", Fence(), record_done=lambda: Fence(done=False))
assert store.allocated_bytes > 0
try:   # publish before the copy completes
    store.publish(t); raise AssertionError("must not publish an unfinished copy")
except RuntimeError: pass
# with a completed fence it publishes
store2 = PS.BatchPrefixStore(capacity=2)
bank3 = Bank(); slot3 = bank3.slots.acquire("s2")
t3 = PS.PrefixStateTicket(index=0, generation=1)
class DoneFence:
    def query(self): return True
    def synchronize(self): return None
store2.capture(t3, bank3, slot3, 256, b"hash-c", DoneFence(), record_done=lambda: DoneFence())
h, n, blocks = store2.publish(t3)
assert h == b"hash-c" and n == 256
print("publish OK: refuses an unfinished copy, returns hash/position/pages when ready")

try:   # a capture must advance its generation
    store2.capture(PS.PrefixStateTicket(0, 1), bank3, slot3, 256, b"x", DoneFence(), record_done=lambda: DoneFence())
    raise AssertionError("capture must advance the publication generation")
except RuntimeError: pass
print("   capture must advance its publication generation")

store2.discard(t3)
try:
    store2.publish(t3); raise AssertionError("a discarded ticket must be stale")
except RuntimeError: pass
print("   discard makes the ticket stale")
print("\nPREFIX STATE TESTS PASSED")
