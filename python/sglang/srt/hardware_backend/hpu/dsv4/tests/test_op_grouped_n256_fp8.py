"""grouped_n256_fp8: the prequant MoE under different argument names."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K, I = 4, 1, 256, 128
rng = np.random.default_rng(7)

def q_of(n): return torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, n * 64), dtype=np.int16))
def codes_of(n, blocks, k):
    g = k // 32
    r = rng.integers(120, 135, (n, blocks * 256, g), dtype=np.uint8)
    w = np.zeros((n, blocks, k * 8), dtype=np.uint16)
    for b in range(blocks):
        for t in range(2):
            for rr in range(128):
                row = b*256 + t*128 + rr; bi = t*128 + rr
                for gi in range(g):
                    e = gi*256 + bi//2; v = r[:, row, gi].astype(np.uint16)
                    w[:, b, e] = ((w[:, b, e] & 0xFF00) | v) if bi % 2 == 0 else ((w[:, b, e] & 0x00FF) | (v << 8))
    return torch.from_numpy(w.view(np.int16))

q13, s13 = q_of(K), codes_of(E, BLOCKS, K)
q2, s2 = q_of(I), codes_of(E, BLOCKS, I)
lut = torch.zeros(128, dtype=torch.bfloat16)
tokens, topk = 3, 2
ids = torch.tensor([[0, 1], [2, 3], [1, 1]], dtype=torch.int32)
route = torch.rand(tokens, topk)
ch13 = torch.ones(E, 2*I, dtype=torch.bfloat16)
ch2 = torch.ones(E, K, dtype=torch.bfloat16)

xa = torch.randn(tokens, K, dtype=torch.bfloat16)
sx = torch.ones(tokens, 1, dtype=torch.float32)
xq = xa.to(torch.float32).to(torch.float8_e4m3fn)

got = O.custom_deepseek_v41_grouped_n256_fp8_gaudi2(
    xq, sx, ids, route, q13, q2, s13, s2, lut, ch13, ch2)
assert got.shape == (tokens, K) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
assert torch.isfinite(got.float()).all()
print(f"grouped_n256_fp8 OK: {(tokens, K)} {got.dtype}, finite")

# it must equal the generic prequant path with the same inputs
want = O.custom_deepseek_v41_expert_n256_moe_prequant_fused_fp8_gaudi2(
    xq, ids, route, q13, q2, s13, s2, lut, ch13, ch2, xq, sx, True)
assert torch.equal(got, want), f"must equal the prequant path, diff {(got.float()-want.float()).abs().max()}"
print("   equals the prequant family under its own argument names")

# and must equal feeding the dequantized activation to the fp8 path
deq = xq.float() * sx
want2 = O.custom_deepseek_v41_expert_n256_moe_fp8_gaudi2(
    deq, ids, route, q13, q2, s13, s2, lut, ch13, ch2, True)
assert torch.equal(got, want2), "must equal the fp8 path fed x*sx"
print("   equals the fp8 path fed x*sx, so the scale is applied once")

# the activation scale must be live: doubling sx changes the result
got2 = O.custom_deepseek_v41_grouped_n256_fp8_gaudi2(
    xq, sx * 2, ids, route, q13, q2, s13, s2, lut, ch13, ch2)
assert not torch.equal(got, got2), "sx must actually scale the activation"
print("   doubling sx changes the result, so the scale is applied rather than ignored")
print("\nGROUPED N256 FP8 TESTS PASSED")
