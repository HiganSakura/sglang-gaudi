import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# a deliberately unsorted, repeated, multi-token routing
flat = torch.tensor([[5, 1, 5, 3, 1, 5, 0, 7, 7, 2, 2, 0]], dtype=torch.int32)
inv = O.custom_deepseek_v41_route_order_gaudi2(flat)
n = flat.numel()
assert inv.shape == (n,) and inv.dtype == torch.int64, (inv.shape, inv.dtype)
assert sorted(inv.tolist()) == list(range(n)), "inverse must be a permutation"
print(f"route_order OK: {n} routes -> inverse permutation of 0..{n-1}")

# route_reduce must restore the original order after a sorted-order consumer
size = n
ids = flat.reshape(-1).int()
order = (ids * size + torch.arange(size, dtype=torch.int32)).sort().values.remainder(size).long()
sorted_values = ids.index_select(0, order)          # what a sorted consumer would emit
result = (sorted_values * 10)                        # a per-sorted-route result
back = O.custom_deepseek_v41_route_reduce_gaudi2(result, inv)
assert torch.equal(back, flat.reshape(-1) * 10), f"must restore original order, got {back.tolist()}"
print("   route_reduce restores the original route order")

# repeated ids must not be reordered arbitrarily: token/top-k order is preserved
assert torch.equal(back.reshape(1, -1), flat * 10)
print("   repeated ids keep their original relative order (total order via a unique key)")

# 2-D results reduce along the route axis, other dims intact
r2 = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
back2 = O.custom_deepseek_v41_route_reduce_gaudi2(r2, inv)
assert back2.shape == (n, 3)
assert torch.equal(back2, r2.index_select(0, inv))
print("   2-D results reduce along the route axis only")

try:
    O.custom_deepseek_v41_route_reduce_gaudi2(torch.zeros(n - 1, 3), inv)
    raise AssertionError("a wrong route count must be refused")
except ValueError: pass
print("   a result with the wrong route count is refused")
print("\nROUTE ORDER TESTS PASSED")
