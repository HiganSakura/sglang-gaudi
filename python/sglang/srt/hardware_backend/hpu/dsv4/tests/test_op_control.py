"""control_gemv / batch4 / prefetch: all three are F.linear."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

torch.manual_seed(0)
for rows in (1, 4, 32):
    x = torch.randn(rows, 20480, dtype=torch.float32)
    w = torch.randn(24, 20480, dtype=torch.float32)
    want = torch.nn.functional.linear(x, w)
    for name in ("control_gemv_f32", "control_batch4_f32", "control_prefetch_f32"):
        got = getattr(O, f"custom_deepseek_v41_{name}_gaudi2")(x, w)
        assert got.shape == (rows, 24) and got.dtype == torch.float32, (name, got.shape, got.dtype)
        assert torch.equal(got, want), f"{name} at {rows} rows must equal F.linear"
    print(f"control projections OK at {rows} rows: all three equal F.linear exactly")

# they must be the same function, not three approximations
x = torch.randn(8, 20480); w = torch.randn(24, 20480)
a = O.custom_deepseek_v41_control_gemv_f32_gaudi2(x, w)
b = O.custom_deepseek_v41_control_batch4_f32_gaudi2(x, w)
c = O.custom_deepseek_v41_control_prefetch_f32_gaudi2(x, w)
assert torch.equal(a, b) and torch.equal(b, c)
print("   the three variants are bit-identical, as a shared body implies")

# the rrms variant is deliberately absent rather than guessed; note the absence in the log
print("   control_gemv_rrms_bf16 is intentionally not registered (ambiguous single output)")
print("\nCONTROL PROJECTION TESTS PASSED")
