"""ffn_norm_quant: three outputs, the norm returned as well as consumed.

UNVERIFIED: written in a code-only round. Both halves are verified separately; the claim is that
the op is their composition and that the norm output is returned rather than discarded.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

T, W = 4, 512
torch.manual_seed(0)
value = torch.randn(T, W, dtype=torch.bfloat16)
weight = torch.randn(W, dtype=torch.bfloat16)
eps = 1e-6

normalized, quantized, ascale = O.custom_deepseek_v41_ffn_norm_quant_gaudi2(value, weight, eps)
assert normalized.shape == (T, W) and normalized.dtype == torch.bfloat16, (normalized.shape, normalized.dtype)
assert quantized.dtype == torch.float8_e4m3fn, quantized.dtype
assert ascale.shape == (T,) and ascale.dtype == torch.float32, (ascale.shape, ascale.dtype)
print(f"ffn_norm_quant OK: normalized {tuple(normalized.shape)} {normalized.dtype}, "
      f"quantized {quantized.dtype}, {ascale.numel()} scales")

# the first output is the norm, and it is the SAME norm the separate op returns
want_norm = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(value, weight, eps)
assert torch.equal(normalized, want_norm), "the first output must be the norm"
print("   the first output equals attention_norm exactly")

# the second and third are a quantisation of the FIRST, not of the input
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import _dynamic_quant
q2, s2 = _dynamic_quant(normalized)
assert torch.equal(quantized, q2) and torch.equal(ascale, s2), "must quantise the normalized output"
q_in, _ = _dynamic_quant(value)
assert not torch.equal(quantized, q_in), "quantising the input instead would give a different result"
print("   the quantisation is of the normalized tensor, not of the input")

# dequantising with the returned scale recovers the normalized values approximately
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import _e4m3_decode
back = _e4m3_decode(quantized.view(torch.uint8)) * ascale.reshape(-1, 1).float()
err = (back.float() - normalized.float()).abs().max()
assert err < 1.0, f"round-trip error {err} is implausible for E4M3"
print(f"   dequantising with the returned scale recovers the norm to {err:.4f}")

# the weight is live
other, _, _ = O.custom_deepseek_v41_ffn_norm_quant_gaudi2(value, weight * 2, eps)
assert not torch.equal(other, normalized)
print("   the norm weight is live")
print("\nFFN NORM QUANT TESTS PASSED")
