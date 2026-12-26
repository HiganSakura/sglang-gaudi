import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

T, H, W, R, C = 4, 3, 512, 40, 16
torch.manual_seed(0)
q = torch.randn(T, H, W, dtype=torch.bfloat16)
cache = torch.randn(R, W, dtype=torch.bfloat16)
indices = torch.randint(-1, R, (T, C), dtype=torch.int32)
lengths = torch.full((T,), C, dtype=torch.int32)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(W ** -0.5, dtype=torch.float32)

out = O.custom_deepseek_v41_prefill_mla_mme_gaudi2(q, cache, indices, sink, scale, lengths)
assert out.shape == (T, H, W) and out.dtype == torch.bfloat16, (out.shape, out.dtype)
assert torch.isfinite(out.float()).all()
print(f"prefill_mla_mme OK: {(T,H,W)} {out.dtype}, all finite")

# verbatim reference, transcribed from sparse_prefill_mla
def ref(q, cache, indices, sink, scale, lengths):
    tokens, heads, width = q.shape
    columns, zero_row = indices.shape[1], cache.shape[0]
    padded = torch.cat((cache, cache.new_zeros((1, width))), 0)
    offsets = torch.arange(columns)[None, :]
    valid = (indices >= 0) & (indices < zero_row) & (offsets < lengths[:, None])
    safe = torch.where(valid, indices, zero_row).long()
    keys = padded.index_select(0, safe.flatten()).reshape(tokens, columns, width)
    sq = (q.float() * float(scale)).to(torch.bfloat16)
    lg = torch.bmm(sq.float(), keys.float().transpose(1, 2)).masked_fill(~valid[:, None, :], -torch.inf)
    lg = torch.cat((lg, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    p = torch.softmax(lg, -1)[..., :columns].to(torch.bfloat16)
    vals = padded.index_select(0, safe.flatten()).reshape(tokens, columns, width)
    return torch.bmm(p.float(), vals.float()).to(torch.bfloat16)
assert torch.equal(out, ref(q, cache, indices, sink, scale, lengths)), "must match the reference exactly"
print("   matches sparse_prefill_mla verbatim")

# lengths masks trailing columns, not just negative ids
short = torch.tensor([C, C // 2, 1, 0], dtype=torch.int32)
masked = O.custom_deepseek_v41_prefill_mla_mme_gaudi2(q, cache, indices, sink, scale, short)
assert torch.equal(masked, ref(q, cache, indices, sink, scale, short)), "lengths masking must match"
assert torch.isfinite(masked.float()).all(), "a zero length must not produce NaN"
print("   per-query lengths mask trailing columns; length 0 stays finite")

# a dominated sink reproduces plain attention
nosit = torch.full((H,), -1e9, dtype=torch.float32)
plain = O.custom_deepseek_v41_prefill_mla_mme_gaudi2(q, cache, indices, nosit, scale, lengths)
def ref_plain(q, cache, indices, scale, lengths):
    tokens, heads, width = q.shape
    columns, zero_row = indices.shape[1], cache.shape[0]
    padded = torch.cat((cache, cache.new_zeros((1, width))), 0)
    offsets = torch.arange(columns)[None, :]
    valid = (indices >= 0) & (indices < zero_row) & (offsets < lengths[:, None])
    safe = torch.where(valid, indices, zero_row).long()
    keys = padded.index_select(0, safe.flatten()).reshape(tokens, columns, width)
    sq = (q.float() * float(scale)).to(torch.bfloat16)
    lg = torch.bmm(sq.float(), keys.float().transpose(1, 2)).masked_fill(~valid[:, None, :], -torch.inf)
    p = torch.softmax(lg, -1)[..., :columns].to(torch.bfloat16)
    return torch.bmm(p.float(), keys.float()).to(torch.bfloat16)
assert torch.equal(plain, ref_plain(q, cache, indices, scale, lengths))
print("   a dominated sink reduces to plain softmax attention")

# out-of-range ids are invalid, exactly like negatives
oob = torch.full((T, C), R + 5, dtype=torch.int32)
oob_out = O.custom_deepseek_v41_prefill_mla_mme_gaudi2(q, cache, oob, nosit, scale, lengths)
assert torch.isfinite(oob_out.float()).all() and oob_out.float().abs().max() < 1e-6, "OOB ids must be invalid"
print("   ids past the cache are treated as invalid, not clamped into a real row")
print("\nPREFILL MLA TESTS PASSED")
