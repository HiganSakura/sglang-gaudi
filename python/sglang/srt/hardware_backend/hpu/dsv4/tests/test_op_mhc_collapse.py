"""prefill_mhc_collapse: the four-stream collapse without the norm."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, S, W = 2, 4, 5120
torch.manual_seed(0)
r = torch.randn(B, S, W, dtype=torch.bfloat16)
pre = torch.randn(B, S, dtype=torch.float32)

got = O.custom_deepseek_v41_prefill_mhc_collapse_gaudi2(r, pre)
assert got.shape == (B, W) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
want = (r.float() * pre.unsqueeze(-1)).sum(1).to(r.dtype)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print(f"prefill_mhc_collapse OK: {(B, S, W)} -> {(B, W)} {got.dtype}, equals the fallback verbatim")

# it must be the collapse WITHOUT the norm: compare with final_collapse_norm on a unit weight
w = torch.ones(W, dtype=torch.bfloat16)
normed = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(r, pre, w, 1e-6)
assert not torch.equal(got, normed), "the collapse alone must differ from collapse+norm"
# with a unit weight and eps ~0 the norm is a no-op only if the row already has unit RMS
assert got.shape == normed.shape
print("   differs from final_collapse_norm, so the norm is genuinely absent")

# weights are live and the sum is weighted rather than selecting
p2 = pre.clone(); p2[:, 0] *= 3.0
assert not torch.equal(O.custom_deepseek_v41_prefill_mhc_collapse_gaudi2(r, p2), got)
one = torch.zeros_like(pre); one[:, 2] = pre[:, 2]
solo = O.custom_deepseek_v41_prefill_mhc_collapse_gaudi2(r, one)
solo_want = (r[:, 2, :].float() * pre[:, 2].unsqueeze(-1)).to(r.dtype)
assert torch.equal(solo, solo_want), "a single-stream collapse equals that stream alone"
print("   weights are live and the collapse is a weighted sum, not a pick")
print("\nMHC COLLAPSE TESTS PASSED")
