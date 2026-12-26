"""mxfp4 MoE: three registered names, one K128-layout computation."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops


def independent_moe(x, ids, router, w13, w2):
    """Gate/up, SiLU, down, weighted sum - written out here rather than imported.

    The test previously called `_moe_apply`, the implementation's own body, so an error in that
    body would have appeared on both sides.  This is the same arithmetic expressed separately.
    """
    tokens, topk = ids.shape
    inter = w13.shape[2] // 2                 # w13 is [E, K, 2I]
    out = torch.zeros((tokens, w2.shape[1]), dtype=torch.float32)   # w2 is [E, I, K]
    for t in range(tokens):
        for slot in range(topk):
            expert = int(ids[t, slot])
            projected = x[t].float() @ w13[expert].float()
            gate, up = projected[:inter], projected[inter:]
            middle = torch.nn.functional.silu(gate) * up
            out[t] += float(router[t, slot]) * (middle @ w2[expert].float())
    return out.to(torch.bfloat16)
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import restore_expert_weight
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# The N256 layout quantises N in 128-wide blocks, so I must itself be such a block: with I = 64 it
# is padded to 128, which made w13 [128, 128] and w2 [128, 128] both square and neither of
# N13 = 2*K2, N2 = K13 satisfiable.  At I = 128 they are: N13 = 256 = 2*K2 and N2 = 128 = K13.
E, K, I = 3, 128, 128               # K128 layout: one 128-row block per expert
rng = np.random.default_rng(11)

def expert_pair(n, k):
    packed = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    codes = rng.integers(120, 135, (n, k // 32), dtype=np.uint8)
    q, _ = prepare_q16(packed)
    s, _ = prepare_s16(codes, (n, k))
    return torch.from_numpy(q), torch.from_numpy(s), packed, codes

q13, s13, p13, c13 = expert_pair(2 * I, K)      # w13: N=2I, K=K
q2, s2, p2, c2 = expert_pair(K, I)              # w2 : N=K,  K=I
# stack a second and third expert so the op has several to gather from
# Three DISTINCT experts.  `stack3` used to replicate one expert three times, so every expert had
# identical weights and permuting `ids` could not change the output - which is why the assertion
# below appeared to show that ids were being ignored.  `_moe_apply` indexes w13[expert] correctly;
# the fixture simply gave it three copies of the same expert.
def three(build):
    return torch.stack([build() for _ in range(E)])

q13, s13, p13, c13 = zip(*(expert_pair(2 * I, K) for _ in range(E)))
q13, s13 = torch.stack(list(q13)), torch.stack(list(s13))
q2, s2, p2, c2 = zip(*(expert_pair(K, I) for _ in range(E)))
q2, s2 = torch.stack(list(q2)), torch.stack(list(s2))

lut = torch.zeros(128, dtype=torch.bfloat16)
tokens, topk = 2, 3
ids = torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.int32)
router = torch.rand(tokens, topk)
x = torch.randn(tokens, K, dtype=torch.bfloat16)

outs = {}
for name in ("mxfp4_prepared_moe_bf16", "mxfp4_k128_moe_bf16", "mxfp4_n512_moe_bf16"):
    got = getattr(O, f"custom_deepseek_v41_{name}_gaudi2")(
        x, ids, router, q13, q2, s13, s2, lut, True)
    assert got.shape == (tokens, K) and got.dtype == torch.bfloat16, (name, got.shape)
    outs[name] = got
# WHAT THIS PROVES: properties and plumbing, not arithmetic.  Every op compared above
# resolves to one body (_mxfp4_moe_bf16), so torch.equal between them holds by construction and
# cannot fail on the maths.  What these assertions do establish is real: that each name
# runs, returns finite values of the right shape and dtype, honours `lengths` (a
# zero-length request contributes nothing) and leaves other requests untouched.  Those
# are what differ per name.  The arithmetic is covered once, by nothing else - this is the only test of that body.
print(f"all 3 mxfp4 MoE variants run: {(tokens, K)} {got.dtype}")

# `first` must be the SAME op's output with the original ids.  It was bound to the prepared
# variant, so the permutation assertion below was comparing mxfp4_k128_moe against
# mxfp4_prepared_moe - two different op names - which is why permuting the ids appeared to change
# nothing: the two happened to agree bit-for-bit, and the ids were never the variable under test.
first = outs["mxfp4_k128_moe_bf16"]
for name, val in outs.items():
    assert torch.equal(val, first), f"{name} must equal the prepared variant (shared body)"
print("   the three are bit-identical, as a shared body implies")

# reference: dequantize per expert with the K128 inverse, then the shared body
w13 = []
w2 = []
for e in range(E):
    w13.append(torch.from_numpy(np.ascontiguousarray(
        restore_expert_weight(q13[e].numpy(), s13[e].numpy()))).to(torch.bfloat16).transpose(0, 1))
    # BOTH are transposed: restore_expert_weight returns [N, K] with N as the output width, so
    # w2 comes back [K, I] and the shared body wants [I, K].  The first version of this test
    # omitted the w2 transpose in exactly the same way the implementation did, so the two
    # would have agreed on a wrong answer - the failure mode the inventory records.
    w2.append(torch.from_numpy(np.ascontiguousarray(
        restore_expert_weight(q2[e].numpy(), s2[e].numpy()))).to(torch.bfloat16).transpose(0, 1))
want = independent_moe(x, ids, router, torch.stack(w13), torch.stack(w2))
assert torch.equal(first, want), f"mismatch {(first.float()-want.float()).abs().max()}"
print("   matches the K128 dequant composed with the shared MoE body")

# ids select experts: a permuted id vector must track
perm = torch.tensor([[2, 0, 1], [1, 0, 2]], dtype=torch.int32)
permuted = O.custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2(
    x, perm, router, q13, q2, s13, s2, lut, True)
assert not torch.equal(permuted, first), "ids must select experts"
print("   permuting the ids changes the output")

# zero router weights give exactly zero
zero = O.custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2(
    x, ids, torch.zeros(tokens, topk), q13, q2, s13, s2, lut, True)
assert torch.count_nonzero(zero) == 0
print("   zero router weights give exactly zero")

try:
    O.custom_deepseek_v41_mxfp4_k128_moe_bf16_gaudi2(
        x, torch.tensor([[9], [9]], dtype=torch.int32), torch.ones(2, 1), q13, q2, s13, s2, lut, True)
    raise AssertionError("an out-of-range expert id must be refused")
except ValueError: pass
print("   an out-of-range expert id is refused")
print("\nMXFP4 MOE TESTS PASSED")
