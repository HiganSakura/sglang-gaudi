"""expert_n256_moe_bf16: gate/up -> SiLU -> down -> weighted sum, per route."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _expert_n256_bf16
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# N256 requires each output width to be a whole number of 256-row blocks: w13 needs
# N = 2I and w2 needs N = K, so both 2I and K must be multiples of 256.  With K=64 or I=64
# the stream is not a multiple of 8192 and the layout inverse correctly refuses.
E, BLOCKS, K, I = 4, 1, 256, 128
QSTREAM, SSTREAM = K * 64, K * 8
rng = np.random.default_rng(11)

def invalid(nq):                       # [E, BLOCKS, stream] q16 for output width nq*BLOCKS*256
    return torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, nq), dtype=np.int16))

def forward_codes(n, blocks, k):
    g = k // 32
    codes = rng.integers(120, 135, (n, blocks * 256, g), dtype=np.uint8)
    words = np.zeros((n, blocks, k * 8), dtype=np.uint16)
    for b in range(blocks):
        for t in range(2):
            for r in range(128):
                row = b * 256 + t * 128 + r; bi = t * 128 + r
                for gi in range(g):
                    elem = gi * 256 + bi // 2
                    v = codes[:, row, gi].astype(np.uint16)
                    if bi % 2 == 0: words[:, b, elem] = (words[:, b, elem] & 0xFF00) | v
                    else:            words[:, b, elem] = (words[:, b, elem] & 0x00FF) | (v << 8)
    return torch.from_numpy(words.view(np.int16))

# w13 has N = 2I = 128 == N256, w2 has N = K = 128; w13 stream is K*64, w2 stream is I*64
q13 = invalid(K * 64); s13 = forward_codes(E, BLOCKS, K)
q2  = invalid(I * 64); s2  = forward_codes(E, BLOCKS, I)
lut = torch.zeros(128, dtype=torch.bfloat16)

tokens, topk = 3, 2
ids = torch.tensor([[0, 1], [2, 3], [1, 1]], dtype=torch.int32)
router = torch.rand(tokens, topk, dtype=torch.float32)
x = torch.randn(tokens, K, dtype=torch.bfloat16)

out = O.custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(x, ids, router, q13, q2, s13, s2, lut, True)
assert out.shape == (tokens, K) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
assert torch.isfinite(out.float()).all()
print(f"expert_n256_moe_bf16 OK: {(tokens, K)} {out.dtype}, all finite")

# reference: same dequantized weights, same order of operations
w13 = _expert_n256_bf16(torch.arange(E, dtype=torch.int64), q13, s13, lut, True)
w2 = _expert_n256_bf16(torch.arange(E, dtype=torch.int64), q2, s2, lut, True)
assert w13.shape[1:] == (K, 2 * I) and w2.shape[1:] == (I, K), (w13.shape, w2.shape)
ref = torch.zeros((tokens, K), dtype=torch.float32)
for t in range(tokens):
    for s in range(topk):
        e = int(ids[t, s])
        p = x[t].float() @ w13[e].float()
        ref[t] += float(router[t, s]) * ((torch.nn.functional.silu(p[:I]) * p[I:]) @ w2[e].float())
want = ref.to(torch.bfloat16)
assert torch.equal(out, want), f"mismatch {(out.float()-want.float()).abs().max()}"
print("   matches the explicit gate/up -> SiLU -> down reference exactly")

# topk=1 with weight 1 must equal a single expert's output (no accumulation error)
one = O.custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(
    x, torch.tensor([[0], [0], [0]], dtype=torch.int32), torch.ones(3, 1),
    q13, q2, s13, s2, lut, True)
# Per-token, not batched: a 3xK and a 1xK matmul take different BLAS paths and accumulate
# differently in the last bits, so a vectorised reference is flaky rather than exact.
single = torch.stack([
    ((torch.nn.functional.silu((x[t].float() @ w13[0].float())[:I])
      * (x[t].float() @ w13[0].float())[I:]) @ w2[0].float()).to(torch.bfloat16)
    for t in range(tokens)
])
assert torch.equal(one, single), "a single route with weight 1 must be one expert"
print("   topk=1 with weight 1 is exactly one expert")

# zero router weights must give zero, not a rounded-down stray
zero = O.custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(
    x, ids, torch.zeros(tokens, topk), q13, q2, s13, s2, lut, True)
assert torch.count_nonzero(zero) == 0
print("   zero router weights give exactly zero")

try:
    O.custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(
        x, torch.tensor([[9], [9], [9]], dtype=torch.int32), torch.ones(3, 1), q13, q2, s13, s2, lut, True)
    raise AssertionError("an out-of-range expert id must be refused")
except ValueError: pass
print("   an out-of-range expert id is refused rather than silently wrapped")
print("\nEXPERT N256 MOE TESTS PASSED")
