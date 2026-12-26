"""Does writing a changing Python scalar into a device tensor recompile every call under the eager pipeline?

Times `table[idx] = k` with a new k each call against the same write with a fixed k and with k held in a device tensor.
A per-call cost in milliseconds for the changing scalar, against microseconds for the other two, means the scalar is
baked into the compiled graph.  Run under the serve's eager settings (PT_HPU_LAZY_MODE=0, PT_HPU_EAGER_PIPELINE_ENABLE=1).
"""
import time

import habana_frameworks.torch.core  # noqa: F401  registers the hpu device
import torch

device = "hpu"
table = torch.zeros(40, 384, dtype=torch.long, device=device)
index = torch.tensor([3, 17, 42, 99, 200, 311], device=device)


def timed(label, body, calls=30):
    torch.hpu.synchronize()
    costs = []
    for call in range(calls):
        start = time.perf_counter()
        body(call)
        torch.hpu.synchronize()
        costs.append((time.perf_counter() - start) * 1e3)
    tail = sorted(costs[5:])
    print(f"{label:34s} first {costs[0]:8.2f} ms   median(after 5) {tail[len(tail) // 2]:8.3f} ms   max {max(costs[5:]):8.2f} ms")


timed("fixed scalar  table[l, idx] = 7", lambda c: table[c % 40].index_put_((index,), torch.tensor(7, device=device)))
timed("changing scalar  table[l, idx] = c", lambda c: table.__setitem__((c % 40, index), 1000 + c))
clock = torch.zeros((), dtype=torch.long, device=device)


def device_clock(call):
    clock.add_(1)
    table[call % 40].index_put_((index,), clock)


timed("device clock  index_put_(clock)", device_clock)
timed("count += 1 (no scalar change)", lambda c: table[c % 40].index_add_(0, index, torch.ones_like(index)))
