"""final_collapse_norm: weighted four-stream collapse then RMSNorm."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, S, W = 2, 4, 5120
torch.manual_seed(0)
residual = torch.randn(B, S, W, dtype=torch.bfloat16)
pre_mix = torch.randn(B, S, dtype=torch.float32)
weight = torch.randn(W, dtype=torch.bfloat16)
eps = 1e-6

got = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(residual, pre_mix, weight, eps)
assert got.shape == (B, W) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
assert torch.isfinite(got.float()).all()
print(f"final_collapse_norm OK: {(B, W)} {got.dtype}, finite")

# verbatim reference: collapse in FP32, narrow, then the same RMSNorm
value = (residual.float() * pre_mix.unsqueeze(-1)).sum(1).to(residual.dtype)
want = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(value, weight, eps)
assert torch.equal(got, want), f"must equal collapse + norm, diff {(got.float()-want.float()).abs().max()}"
print("   equals the unfused collapse + attention_norm exactly")

# the pre-mix weights must be live: scaling one stream changes the result
pm = pre_mix.clone(); pm[:, 0] *= 3.0
alt = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(residual, pm, weight, eps)
assert not torch.equal(got, alt), "pre_mix must actually weight the collapse"
print("   altering one pre-mix weight changes the output")

# the collapse is a sum over streams, not a pick: zeroing all but one equals that stream
pm1 = torch.zeros_like(pre_mix); pm1[:, 0] = pre_mix[:, 0]
one = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(residual, pm1, weight, eps)
v1 = (residual[:, 0, :].float() * pre_mix[:, 0].unsqueeze(-1)).to(torch.bfloat16)
w1 = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(v1, weight, eps)
assert torch.equal(one, w1), "a single-stream collapse must equal that stream alone"
print("   a single-stream collapse equals that stream alone, confirming a weighted sum")

# epsilon must matter at the right scale
tiny = residual * 1e-8
a = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(tiny, pre_mix, weight, 1e-6)
b = O.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(tiny, pre_mix, weight, 10.0)
assert not torch.equal(a, b), "epsilon must participate in the norm"
print("   epsilon participates (a larger eps changes a near-zero row)")
print("\nFINAL COLLAPSE TESTS PASSED")
