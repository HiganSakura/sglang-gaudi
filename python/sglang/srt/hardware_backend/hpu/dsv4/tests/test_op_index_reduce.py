import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

R, Q, C = 3, 32, 64
torch.manual_seed(0)
dots = torch.randn(R, Q, C, dtype=torch.bfloat16)
w = torch.randn(R, Q, dtype=torch.bfloat16)
out = O.custom_deepseek_v41_index_reduce_gaudi2(dots, w)
assert out.shape == (R, C) and out.dtype == dots.dtype, (out.shape, out.dtype)
want = (dots.float() * w.float().unsqueeze(-1)).sum(1).to(dots.dtype)
assert torch.equal(out, want), f"mismatch {(out.float()-want.float()).abs().max()}"
print(f"index_reduce OK: [R,Q,C] with [R,Q] weights -> {(R,C)}, matches the weighted sum")

# selecting one query's weights must return that query's row
for q in (0, 7, 31):
    onehot = torch.zeros(R, Q, dtype=torch.bfloat16); onehot[:, q] = 1.0
    got = O.custom_deepseek_v41_index_reduce_gaudi2(dots, onehot)
    assert torch.equal(got, dots[:, q]), f"one-hot weight {q} must select query {q}"
print("   a one-hot weight selects exactly that query's row")

# zero weights must give zero
zero = O.custom_deepseek_v41_index_reduce_gaudi2(dots, torch.zeros(R, Q, dtype=torch.bfloat16))
assert torch.count_nonzero(zero) == 0
print("   zero weights give zero")

# the reduction must happen above BF16: compare against a stepwise-BF16 sum
stepwise = dots[:, 0].float() * w[:, 0].float().unsqueeze(-1)
for q in range(1, Q):
    stepwise = stepwise + dots[:, q].float() * w[:, q].float().unsqueeze(-1)
assert torch.equal(out.float(), stepwise.to(dots.dtype).float()), "must sum in FP32 then narrow once"
print("   FP32 accumulation confirmed (single narrowing at the end)")

# shape contract enforced
for bad_d, bad_w in ((dots, w[:, :16]), (dots[:, :16], w), (dots[0], w)):
    try:
        O.custom_deepseek_v41_index_reduce_gaudi2(bad_d, bad_w)
        raise AssertionError("mismatched shapes must be refused")
    except (ValueError, RuntimeError): pass
print("   mismatched dots/weights shapes refused")
print("\nINDEX REDUCE TESTS PASSED")
