"""prefill_weight_bf16: expert_n256_bf16 with two scheduling flags.

UNVERIFIED: written in a code-only round. The fallback is expert_n256_bf16 itself, which is
verified, so the only open question is whether discard_empty is genuinely inert.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import restore_n256_scale_u8
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

E, BLOCKS, K = 3, 1, 128
QSTREAM, SSTREAM = K * 64, K * 8
N = BLOCKS * 256
rng = np.random.default_rng(9)

def forward_codes(codes):
    g = K // 32
    words = np.zeros((codes.shape[0], BLOCKS, K * 8), dtype=np.uint16)
    for b in range(BLOCKS):
        for t in range(2):
            for r in range(128):
                row = b * 256 + t * 128 + r; bi = t * 128 + r
                for gi in range(g):
                    e = gi * 256 + bi // 2; v = codes[:, row, gi].astype(np.uint16)
                    words[:, b, e] = ((words[:, b, e] & 0xFF00) | v) if bi % 2 == 0 else ((words[:, b, e] & 0x00FF) | (v << 8))
    return torch.from_numpy(words.view(np.int16))

q16 = torch.from_numpy(rng.integers(-32768, 32767, (E, BLOCKS, QSTREAM), dtype=np.int16))
s16 = forward_codes(rng.integers(120, 135, (E, N, K // 32), dtype=np.uint8))
lut = torch.zeros(128, dtype=torch.bfloat16)
ids = torch.arange(E, dtype=torch.int32).reshape(1, E)

got = O.custom_deepseek_v41_prefill_weight_bf16_gaudi2(ids, q16, s16, lut, True, False)
ref = O.custom_deepseek_v41_expert_n256_bf16_gaudi2(ids, q16, s16, lut, True)
assert got.shape == ref.shape == (E, K, N), (got.shape, ref.shape)
assert torch.equal(got, ref), "the fast path must equal expert_n256_bf16 exactly"
print(f"prefill_weight_bf16 OK: {(E, K, N)} {got.dtype}, equals expert_n256_bf16")

# discard_empty must be inert, which is the documented substitution
with_flag = O.custom_deepseek_v41_prefill_weight_bf16_gaudi2(ids, q16, s16, lut, True, True)
assert torch.equal(with_flag, got), "discard_empty must not change the decoded weights"
print("   discard_empty changes nothing, as documented (work-skipping, not numerics)")

# ids still gather
sel = torch.tensor([2, 0, 2], dtype=torch.int32).reshape(1, 3)
sel_out = O.custom_deepseek_v41_prefill_weight_bf16_gaudi2(sel, q16, s16, lut, True, False)
assert torch.equal(sel_out[0], got[2]) and torch.equal(sel_out[1], got[0])
print("   ids gather the right experts")
print("\nPREFILL WEIGHT TESTS PASSED")
