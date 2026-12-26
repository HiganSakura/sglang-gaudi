"""state_rows write / ordered / read: a scatter and a gather."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

R, D = 16, 8
torch.manual_seed(0)
cache = torch.zeros(R, D, dtype=torch.bfloat16)
value = torch.randn(4, D, dtype=torch.bfloat16)
rows = torch.tensor([1, 5, 9, 13], dtype=torch.int32)

out = O.custom_deepseek_v41_state_rows_write_gaudi2(cache, value, rows)
assert out.data_ptr() == cache.data_ptr(), "the write form must alias its input"
assert torch.equal(cache[rows.long()], value), "rows must hold the written values"
left = [r for r in range(R) if r not in rows.tolist()]
assert torch.count_nonzero(cache[torch.tensor(left)]) == 0, "untouched rows must be untouched"
print("state_rows_write OK: in place, aliased, only the named rows change")

# ordered form must NOT mutate the source, and must carry the same values
fresh = torch.zeros(R, D, dtype=torch.bfloat16)
ordered = O.custom_deepseek_v41_state_rows_ordered_gaudi2(fresh, value, rows)
assert ordered.data_ptr() != fresh.data_ptr(), "the ordered form must not alias its input"
assert torch.count_nonzero(fresh) == 0, "the ordered form must leave the source untouched"
assert torch.equal(ordered[rows.long()], value), "the ordered form writes the same rows"
print("   state_rows_ordered returns a new tensor and leaves the source clean")

# read is a gather in the requested order, and is sensitive to that order
gathered = O.custom_deepseek_v41_state_rows_read_gaudi2(out, rows, torch.zeros(1, dtype=torch.int32))
assert torch.equal(gathered, value), "reading the written rows must return them"
rev = torch.tensor([13, 9, 5, 1], dtype=torch.int32)
rev_got = O.custom_deepseek_v41_state_rows_read_gaudi2(out, rev, torch.zeros(1, dtype=torch.int32))
assert torch.equal(rev_got, value.flip(0)), "the gather must respect the requested order"
print("   state_rows_read gathers in the requested order (reversing the rows reverses the output)")

# a duplicate row index must write once, not accumulate
dup = torch.tensor([2, 2], dtype=torch.int32)
d2 = torch.zeros(R, D, dtype=torch.bfloat16)
O.custom_deepseek_v41_state_rows_write_gaudi2(d2, value[:2], dup)
assert torch.equal(d2[2], value[1]), "a duplicate index stores the last value, it does not sum"
print("   a duplicate row index stores once rather than accumulating")
print("\nSTATE ROWS TESTS PASSED")
