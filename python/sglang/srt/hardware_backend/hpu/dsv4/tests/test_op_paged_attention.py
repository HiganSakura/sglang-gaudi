import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

torch.manual_seed(0)
T, H, W = 3, 2, 8          # tokens, heads, width
S, M = 4, 3                # swa rows, main rows
q = torch.randn(T, H, W, dtype=torch.bfloat16)
swa = torch.randn(S, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
row_ids = torch.arange(S + M, dtype=torch.int32).reshape(1, -1)   # row list = all rows
indices = torch.tensor([[0, 1, 2, -1], [3, 4, -1, -1], [5, 0, 6, -1]], dtype=torch.int32)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)

out = O.custom_deepseek_v41_paged_attention_bf16_gaudi2(q, swa, main, row_ids, indices, sink, scale)
assert out.shape == (T, H, W) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
assert torch.isfinite(out.float()).all()
print(f"paged_attention OK: shape {(T,H,W)} dtype {out.dtype}")

# reference, written straight from the ported recipe
def ref(q, swa, main, row_ids, indices, sink, scale):
    kv = torch.cat((swa, main), 0)
    row_kv = kv.index_select(0, row_ids.reshape(-1).long())
    cols = indices.shape[1]
    zero = row_kv.shape[0]
    padded = torch.cat((row_kv, row_kv.new_zeros((1, W))), 0)
    valid = indices >= 0
    safe = torch.where(valid, indices, zero).long()
    v = padded.index_select(0, safe.reshape(-1)).reshape(T, cols, W)
    sq = (q.float() * float(scale)).to(torch.bfloat16)
    lg = torch.bmm(sq.float(), v.float().transpose(1, 2)).masked_fill(~valid[:, None, :], -torch.inf)
    lg = torch.cat((lg, sink.reshape(1, H, 1).expand(T, H, 1)), -1)
    p = torch.softmax(lg, -1)[..., :cols].to(torch.bfloat16)
    return torch.bmm(p.float(), v.float()).to(torch.bfloat16)
assert torch.equal(out, ref(q, swa, main, row_ids, indices, sink, scale)), "must match the recipe exactly"
print("   matches the sparse_prefill_mla recipe exactly")

# the sink must LOWER attention weights without contributing a value
sink0 = torch.full((H,), -1e9, dtype=torch.float32)   # effectively no sink
no_sink = O.custom_deepseek_v41_paged_attention_bf16_gaudi2(q, swa, main, row_ids, indices, sink0, scale)
def ref_nosink(q, swa, main, row_ids, indices, scale):
    kv = torch.cat((swa, main), 0); rk = kv.index_select(0, row_ids.reshape(-1).long())
    cols = indices.shape[1]; zero = rk.shape[0]
    padded = torch.cat((rk, rk.new_zeros((1, W))), 0)
    valid = indices >= 0; safe = torch.where(valid, indices, zero).long()
    v = padded.index_select(0, safe.reshape(-1)).reshape(T, cols, W)
    sq = (q.float() * float(scale)).to(torch.bfloat16)
    lg = torch.bmm(sq.float(), v.float().transpose(1, 2)).masked_fill(~valid[:, None, :], -torch.inf)
    p = torch.softmax(lg, -1)[..., :cols].to(torch.bfloat16)
    return torch.bmm(p.float(), v.float()).to(torch.bfloat16)
assert torch.equal(no_sink, ref_nosink(q, swa, main, row_ids, indices, scale)), "a dominated sink must vanish"
print("   a dominated sink reproduces plain attention (it is a denominator term, not a value)")

# a dominant sink must drive the output toward zero: weights shrink, values unchanged
big = torch.full((H,), 1e9, dtype=torch.float32)
dominated = O.custom_deepseek_v41_paged_attention_bf16_gaudi2(q, swa, main, row_ids, indices, big, scale)
assert dominated.float().abs().max() < 1e-6, f"dominant sink must zero the output, got {dominated.float().abs().max()}"
print("   a dominant sink drives the output to ~0 (weights vanish, values do not)")

# all-invalid indices must not produce NaN (softmax over sink only -> dropped -> zeros)
allbad = torch.full((T, 3), -1, dtype=torch.int32)
nan_test = O.custom_deepseek_v41_paged_attention_bf16_gaudi2(q, swa, main, row_ids, allbad, sink, scale)
assert torch.isfinite(nan_test.float()).all(), "all-invalid rows must stay finite"
assert nan_test.float().abs().max() < 1e-6, "no valid keys means zero attention output"
print("   all-invalid indices give finite zeros rather than NaN")

# row_ids selects the row list: a permuted list must produce the same result for
# equivalent indices
perm = torch.tensor([3, 0, 5, 1, 6, 2, 4], dtype=torch.int32).reshape(1, -1)
inv = torch.empty_like(perm)
for new_pos, old in enumerate(perm.reshape(-1).tolist()):
    inv[0, old] = new_pos
perm_idx = torch.where(indices >= 0, inv[0][indices.clamp_min(0).long()], torch.tensor(-1, dtype=torch.int32))
permuted = O.custom_deepseek_v41_paged_attention_bf16_gaudi2(q, swa, main, perm, perm_idx, sink, scale)
assert torch.allclose(permuted.float(), out.float(), atol=1e-2), "a permuted row list with matching indices must agree"
print("   a permuted row list with remapped indices gives the same result")
print("\nPAGED ATTENTION TESTS PASSED")
