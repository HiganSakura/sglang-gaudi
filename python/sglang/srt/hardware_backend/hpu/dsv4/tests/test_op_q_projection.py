import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

tokens, out_dim, k, heads = 5, 64, 128, 1
torch.manual_seed(0)
x = torch.randn(tokens, k, dtype=torch.bfloat16)
w = torch.randn(out_dim, k).to(torch.float8_e4m3fn)
cs = torch.rand(out_dim, dtype=torch.float32) + 0.5
pos = torch.tensor([0, 3, 5, 2, 7], dtype=torch.int32)
table = torch.randn(8, 64)

got = O.custom_deepseek_v41_q_projection_rope_gaudi2(x, w, cs, pos, table)
assert got.shape == (tokens, out_dim) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
print(f"q_projection_rope OK: {(tokens, out_dim)} {got.dtype}")

# it must equal rope(dense_fp8(...)) -- composing the two already-verified ops
lin = O.custom_deepseek_v41_dense_fp8_gaudi2(x, w, cs)
want = O.custom_deepseek_v41_rope_bf16_gaudi2(lin, pos, table)
assert torch.equal(got, want), f"must equal rope(dense_fp8(.)), diff {(got.float()-want.float()).abs().max()}"
print("   equals rope_bf16(dense_fp8(.)) exactly -- the composition is the contract")

# the rotation must actually have happened (not a passthrough)
plain = O.custom_deepseek_v41_dense_fp8_gaudi2(x, w, cs)
assert not torch.equal(got, plain), "the rope must change the result"
print("   the rotation is applied, not a passthrough")

# positions genuinely select table rows: two identical inputs at different positions differ
p1 = torch.zeros(tokens, dtype=torch.int32)
p2 = torch.zeros(tokens, dtype=torch.int32); p2[0] = 4
a = O.custom_deepseek_v41_q_projection_rope_gaudi2(x, w, cs, p1, table)
b = O.custom_deepseek_v41_q_projection_rope_gaudi2(x, w, cs, p2, table)
assert torch.equal(a[1:], b[1:]) and not torch.equal(a[0], b[0]), "only the changed position may differ"
print("   position selects the rotation row, per token")

# woa_fp8 narrows to input dtype; the wide variant does not
f = O.custom_deepseek_v41_woa_fp8_gaudi2(x, w, cs)
wide = O.custom_deepseek_v41_woa_fp8_roundtrip_wide_gaudi2(x, w, cs)
assert f.dtype == torch.bfloat16 and wide.dtype == torch.float32
assert torch.equal(f, wide.to(torch.bfloat16)), "the narrow variant is the wide one rounded once"
print("   woa_fp8 is the wide variant narrowed once (same math, different boundary)")
print("\nQ PROJECTION TESTS PASSED")
