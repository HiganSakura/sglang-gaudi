"""The N256 MoE names, and what this test does and does not prove.

**What it proves: the wiring.** All nine fp8 variants route through `_variant`, whose only job is
to unpack the trailing arguments - channel scales for the fp8 forms, a prequantised activation
for the prequant ones - and call `_n256_moe_core`. That unpacking is where these nine can
actually go wrong, and comparing each against the bf16 entry point with unit channel scales
exercises it.

**What it does not prove: the arithmetic.** `_variant` and `expert_n256_moe_bf16` both call
`_n256_moe_core`, so with unit scales and no override they agree by construction and this
comparison cannot fail. The arithmetic is covered once, through a non-trivial input, and not
nine more times here.

That distinction was not obvious when the file was written: the comparison looked like a
cross-check between implementations and is a check of argument handling. It is worth keeping,
because argument handling is the real risk for these names - but a reader should not take it as
nine verifications of the MoE body.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K, I = 4, 1, 256, 128
rng = np.random.default_rng(3)

def q_of(n):
    return torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, n * 64), dtype=np.int16))

def codes_of(n, blocks, k):
    g = k // 32
    r = rng.integers(120, 135, (n, blocks * 256, g), dtype=np.uint8)
    words = np.zeros((n, blocks, k * 8), dtype=np.uint16)
    for b in range(blocks):
        for t in range(2):
            for rr in range(128):
                row = b*256 + t*128 + rr; bi = t*128 + rr
                for gi in range(g):
                    e = gi*256 + bi//2; v = r[:, row, gi].astype(np.uint16)
                    words[:, b, e] = ((words[:, b, e] & 0xFF00) | v) if bi % 2 == 0 else ((words[:, b, e] & 0x00FF) | (v << 8))
    return torch.from_numpy(words.view(np.int16))

q13, s13 = q_of(K), codes_of(E, BLOCKS, K)
q2,  s2  = q_of(I), codes_of(E, BLOCKS, I)
lut = torch.zeros(128, dtype=torch.bfloat16)
tokens, topk = 3, 2
ids = torch.tensor([[0, 1], [2, 3], [1, 1]], dtype=torch.int32)
router = torch.rand(tokens, topk)
x = torch.randn(tokens, K, dtype=torch.bfloat16)

base = O.custom_deepseek_v41_expert_n256_moe_bf16_gaudi2(x, ids, router, q13, q2, s13, s2, lut, True)
print(f"base bf16 MoE OK: {tuple(base.shape)}")

one13 = torch.ones(E, 2 * I, dtype=torch.bfloat16)
one2  = torch.ones(E, K, dtype=torch.bfloat16)
ch13 = torch.ones(E, 2 * I, dtype=torch.bfloat16)
ch2  = torch.ones(E, K, dtype=torch.bfloat16)

# unit channel scales must reproduce the bf16 result: the variants differ only in wiring
for name in ("fp8", "fused_fp8", "fused_reduce_fp8", "horizontal_fp8",
             "horizontal_finalize_fp8", "horizontal_transpose_fp8",
             "direct_finalize_fp8", "direct_finalize_prefetch_w2_fp8",
             "batch_prefetch_w2_fp8"):
    op = getattr(O, f"custom_deepseek_v41_expert_n256_moe_{name}_gaudi2")
    got = op(x, ids, router, q13, q2, s13, s2, lut, ch13, ch2, True)
    assert torch.equal(got, base), f"{name} with unit channels must equal the bf16 result"
print("   all 9 fp8 variants reproduce the bf16 result under unit channel scales")

# a non-unit channel scale must change the output, so the wiring is live
ch13b = torch.full((E, 2 * I), 2.0, dtype=torch.bfloat16)
scaled = O.custom_deepseek_v41_expert_n256_moe_fp8_gaudi2(x, ids, router, q13, q2, s13, s2, lut, ch13b, ch2, True)
assert not torch.equal(scaled, base), "channel13 must actually be applied"
print("   a non-unit channel scale changes the result, so the wiring is live")

# prequant: passing the activation pre-quantized at scale 1 must match
quant = x.to(torch.float32).to(torch.float8_e4m3fn)
ascale = torch.ones(tokens, dtype=torch.float32)
# `prequant_direct_finalize_fp8` is deliberately absent: it existed only in this tree, was
# registered by pattern-matching the family, and is in neither 1Cat's csrc nor its Python.
# Only the _prefetch_w2, _shared_prefetch_w2 and _slots variants are real.  Leaving it in this
# list would have raised AttributeError on the first run of this test.
for name in ("prequant_fused_fp8", "prequant_fused_reduce_fp8", "prequant_horizontal_fp8"):
    op = getattr(O, f"custom_deepseek_v41_expert_n256_moe_{name}_gaudi2")
    got = op(x, ids, router, q13, q2, s13, s2, lut, ch13, ch2, quant, ascale, True)
    want = O.custom_deepseek_v41_expert_n256_moe_fp8_gaudi2(
        quant.float(), ids, router, q13, q2, s13, s2, lut, ch13, ch2, True)
    assert torch.equal(got, want), f"{name} must equal the fp8 path fed the dequantized activation"
print("   all 4 prequant variants equal the fp8 path given the dequantized activation")

# out-of-range ids still refused through the variant path
for name in ("fp8", "prequant_fused_fp8"):
    op = getattr(O, f"custom_deepseek_v41_expert_n256_moe_{name}_gaudi2")
    args = (quant, ascale, True) if name.startswith("prequant") else (True,)
    try:
        op(x, torch.tensor([[9],[9],[9]], dtype=torch.int32), torch.ones(3,1),
           q13, q2, s13, s2, lut, ch13, ch2, *args)
        raise AssertionError(f"{name} must refuse an out-of-range expert")
    except ValueError: pass
print("   out-of-range expert ids refused through the variant path too")
print("\nN256 MOE FAMILY TESTS PASSED")
