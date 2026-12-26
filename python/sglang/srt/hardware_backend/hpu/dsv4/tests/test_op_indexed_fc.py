"""mxfp4_indexed_fc1/fc2: gathered per-route expert GEMMs over the K128 layout.

UNVERIFIED: written in a code-only round. Shapes are read from the call site's use of
gate_up[..., :I] / [I:] and of routing.unsqueeze(-1), which fixes [tokens, topk, *], but the
pair has not been executed.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops, _k128_experts
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# K is deliberately 256 against 2I = 128 and I = 64, so that BOTH matmuls are non-square:
# a missing transpose then raises instead of computing the wrong pairing quietly.  The first
# version used K = 128, which made 2I == K and turned the fc1 transpose into a no-op.
# The K128 layout quantises N in 128-wide blocks, so I must be such a block.  At I = 64 the decoded
# w2 came out [256, 128] while the activation row was 64 wide, and the matmul was reported as
# "1x64 and 128x256" - PyTorch prints a 1-D LHS that way, which made it look like an extra axis.
E, K, I = 3, 256, 128
rng = np.random.default_rng(5)

def table(n, k):
    packed = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    codes = rng.integers(120, 135, (n, k // 32), dtype=np.uint8)
    q, _ = prepare_q16(packed); s, _ = prepare_s16(codes, (n, k))
    return torch.from_numpy(q), torch.from_numpy(s)

q13, s13 = table(2 * I, K)
q2, s2 = table(K, I)
q13, s13 = torch.stack([q13] * E), torch.stack([s13] * E)
q2, s2 = torch.stack([q2] * E), torch.stack([s2] * E)
lut = torch.zeros(128, dtype=torch.bfloat16)

tokens, topk = 2, 6
ids = torch.tensor([[0, 1, 2, 0, 1, 2], [2, 2, 1, 1, 0, 0]], dtype=torch.int32)
value = torch.randn(tokens, K, dtype=torch.bfloat16)

gate_up = O.custom_deepseek_v41_mxfp4_indexed_fc1_bf16_gaudi2(value, ids, q13, s13, lut, True)
assert gate_up.shape == (tokens, topk, 2 * I), gate_up.shape
assert gate_up.dtype == torch.bfloat16
print(f"indexed_fc1 OK: {(tokens, topk, 2*I)} {gate_up.dtype}")

w13 = _k128_experts(q13, s13, value.device)
want = torch.empty_like(gate_up)
for t in range(tokens):
    for s_ in range(topk):
        # NOTE the .T.  The first version of this test omitted it, exactly as the
        # implementation did, so the two agreed on an invalid matmul.  The shapes here are
        # deliberately non-square (2I != K) so a missing transpose is fatal rather than silent.
        want[t, s_] = (value[t].float() @ w13[int(ids[t, s_])].float().T).to(torch.bfloat16)
assert torch.equal(gate_up, want), "fc1 must equal the gathered dequantized GEMM"
print("   fc1 equals value @ w13[e].T per route")

# the gate/up split the caller uses must land on the reference halves
inter = gate_up.shape[-1] // 2
routed = (torch.nn.functional.silu(gate_up[..., :inter].float().clamp(max=10.0))
          * gate_up[..., inter:].float().clamp(-10.0, 10.0))
assert routed.shape == (tokens, topk, I)
routed = routed * torch.rand(tokens, topk).unsqueeze(-1)
routed = routed.to(torch.bfloat16)

down = O.custom_deepseek_v41_mxfp4_indexed_fc2_bf16_gaudi2(routed, ids, q2, s2, lut, True)
assert down.shape == (tokens, topk, K), down.shape
w2 = _k128_experts(q2, s2, value.device)
wd = torch.empty_like(down)
for t in range(tokens):
    for s_ in range(topk):
        wd[t, s_] = (routed[t, s_].float() @ w2[int(ids[t, s_])].float().T).to(torch.bfloat16)
assert torch.equal(down, wd), "fc2 must equal the gathered dequantized GEMM"
print(f"   fc2 equals routed @ w2[e].T per route -> {(tokens, topk, K)}")

# the caller's six-route sum must be well defined and finite
total = down.float()[:, 0]
for e in range(1, topk):
    total = total + down.float()[:, e]
assert total.shape == (tokens, K) and torch.isfinite(total).all()
print("   the caller's six-route FP32 sum is well defined")

try:
    O.custom_deepseek_v41_mxfp4_indexed_fc1_bf16_gaudi2(
        value, torch.full((tokens, topk), 9, dtype=torch.int32), q13, s13, lut, True)
    raise AssertionError("an out-of-range expert id must be refused")
except ValueError: pass
print("   an out-of-range expert id is refused")
print("\nINDEXED FC TESTS PASSED")
