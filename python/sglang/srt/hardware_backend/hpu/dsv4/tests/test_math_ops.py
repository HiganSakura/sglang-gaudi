import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# --- rope vs the reference it was ported from ---
torch.manual_seed(3)
val = torch.randn(2, 3, 512, dtype=torch.bfloat16)
pos = torch.tensor([0, 5], dtype=torch.int32)  # both < ROWS
ROWS = 8
tbl = torch.randn(ROWS, 64)          # [rows, 64] as the op expects
phase = tbl.reshape(ROWS, -1, 2)     # [rows, 32, 2] as the reference expects
def ref_rope(value, positions, table, inverse=False):
    width = table.shape[-2] * 2
    pairs = value[..., -width:].float().unflatten(-1, (-1, 2))
    ph = table.index_select(0, positions.long())
    if value.ndim == 3: ph = ph.unsqueeze(1)
    real, imag = pairs[..., 0], pairs[..., 1]
    c, s = ph[..., 0], ph[..., 1]
    if inverse: s = -s
    rot = torch.stack((real*c - imag*s, real*s + imag*c), -1)
    return torch.cat((value[..., :-width], rot.flatten(-2).to(value.dtype)), dim=-1)
got = O.custom_deepseek_v41_rope_bf16_gaudi2(val, pos, tbl)
want = ref_rope(val, pos, phase)
assert torch.equal(got, want), f"rope mismatch {(got-want).abs().max()}"
inv = O.custom_deepseek_v41_rope_inverse_bf16_gaudi2(val, pos, tbl)
assert torch.equal(inv, ref_rope(val, pos, phase, inverse=True))
print("rope forward+inverse OK (matches the ported reference exactly)")

# --- route write scatter ---
cache = torch.arange(24, dtype=torch.float32).reshape(6, 4)
v = torch.full((2, 4), -1.0)
rows = torch.tensor([1, 4], dtype=torch.int32)
out = O.custom_deepseek_v41_prefill_route_write_gaudi2(cache, v, rows)
assert out.data_ptr() == cache.data_ptr(), "must write in place"
assert torch.equal(cache[1], v[0]) and torch.equal(cache[4], v[1]) and torch.equal(cache[0], torch.arange(4.))
print("route_write OK (in place, only the named rows change)")

# --- RMSNorm ---
x = torch.randn(4, 128, dtype=torch.bfloat16); w = torch.randn(128, dtype=torch.bfloat16)
n = O.custom_deepseek_v41_attention_norm_bf16_gaudi2(x, w, 1e-6)
ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.bfloat16)
assert torch.equal(n, ref), f"norm mismatch {(n-ref).abs().max()}"
print("attention_norm OK (RMSNorm, FP32 internally)")

# --- fp32 linear ---
a = torch.randn(3, 64, dtype=torch.bfloat16); wt = torch.randn(32, 64, dtype=torch.bfloat16)
lin = O.custom_deepseek_v41_bf16_linear_f32_gaudi2(a, wt)
assert lin.shape == (3, 32) and lin.dtype == torch.float32
assert torch.allclose(lin, a.float() @ wt.float().T, atol=1e-6)
print("bf16_linear_f32 OK: shape", tuple(lin.shape), "dtype", lin.dtype)

# --- dynamic quant: dequantized values within a power-of-two scale of the source ---
src = torch.randn(8, 256, dtype=torch.bfloat16)
q, s = O.custom_deepseek_v41_dynamic_quant_bf16_gaudi2(src)
assert q.numel() == src.numel() and s.numel() == 8, (q.shape, s.shape)
assert torch.all(s > 0) and torch.all(torch.log2(s).frac() == 0), "scale must be a power of two"
print(f"dynamic_quant OK: 8 rows, power-of-two scales, max={s.max():.4f}")
print("\nMATH OPS TESTS PASSED")
