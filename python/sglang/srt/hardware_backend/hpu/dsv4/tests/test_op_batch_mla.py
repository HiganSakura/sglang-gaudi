"""batch_*_mla_mme: one batched attention, four gather strategies."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, H, W, S, M, COLS = 3, 2, 16, 5, 4, 8
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
swa = torch.randn(S, W, dtype=torch.bfloat16)
main = torch.randn(M, W, dtype=torch.bfloat16)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)

# the call-site wiring, reproduced
rows = torch.tensor([[0, 1, -1, 2, -1, 3, 4, -1],
                     [1, 2, 3, 4, 5, -1, -1, -1],
                     [0, 1, 2, -1, -1, -1, -1, -1]], dtype=torch.int32)
row_ids = rows.reshape(1, -1)
local = torch.arange(B * COLS, dtype=torch.int32).reshape(B, COLS)
indices = torch.where(rows >= 0, local, -1).contiguous()
lengths = torch.tensor([COLS, COLS, 3], dtype=torch.int32)

outs = {}
for name in ("batch_paged_mla_mme", "batch_packed_mla_mme",
             "batch_packed_sram_mla_mme", "batch_packed_vector_mla_mme"):
    op = getattr(O, f"custom_deepseek_v41_{name}_gaudi2")
    got = op(q, swa, main, row_ids, indices, sink, scale, lengths)
    assert got.shape == (B, H, W) and got.dtype == torch.bfloat16, (name, got.shape)
    assert torch.isfinite(got.float()).all()
    outs[name] = got
print(f"all 4 gather variants run: {(B,H,W)} {got.dtype}, finite")

first = outs["batch_paged_mla_mme"]
for name, val in outs.items():
    assert torch.equal(val, first), f"{name} must equal the paged variant (shared body)"
print("   the four strategies are bit-identical, as a shared body implies")

# reference: the same recipe written out
kv = torch.cat((swa, main), 0)
row_kv = kv.index_select(0, row_ids.reshape(-1).clamp_min(0).long())
zero = row_kv.shape[0]
padded = torch.cat((row_kv, row_kv.new_zeros((1, W))), 0)
off = torch.arange(COLS)[None, :]
valid = (indices >= 0) & (off < lengths[:, None])
safe = torch.where(valid, indices, zero).long()
vals = padded.index_select(0, safe.reshape(-1)).reshape(B, COLS, W)
sq = (q.float() * float(scale)).to(torch.bfloat16)
lg = torch.bmm(sq.float(), vals.float().transpose(1, 2)).masked_fill(~valid[:, None, :], -torch.inf)
lg = torch.cat((lg, sink.reshape(1, H, 1).expand(B, H, 1)), -1)
p = torch.softmax(lg, -1)[..., :COLS].to(torch.bfloat16)
want = torch.bmm(p.float(), vals.float()).to(torch.bfloat16)
assert torch.equal(first, want), f"mismatch {(first.float()-want.float()).abs().max()}"
print("   matches the explicit recipe exactly")

# lengths must gate: request 2 with length 3 must ignore columns 3.. of its row
short_third = first[2].clone()
len0 = torch.tensor([COLS, COLS, 0], dtype=torch.int32)
zero_len = O.custom_deepseek_v41_batch_paged_mla_mme_gaudi2(q, swa, main, row_ids, indices, sink, scale, len0)
assert torch.isfinite(zero_len.float()).all(), "length 0 must not produce NaN"
# only request 2 has length 0; 0 and 1 still have full length and are legitimately non-zero
assert zero_len[2].float().abs().max() < 1e-6, "the zero-length request must contribute nothing"
assert torch.equal(zero_len[:2], first[:2]), "full-length requests must be unchanged"
print("   a request with length 0 contributes nothing and stays finite")

# a shorter length must actually change that request's output
len3 = torch.tensor([COLS, COLS, 1], dtype=torch.int32)
cut = O.custom_deepseek_v41_batch_paged_mla_mme_gaudi2(q, swa, main, row_ids, indices, sink, scale, len3)
# request 2 has three real rows, so cutting its length to 1 must change it
assert not torch.equal(cut[2], first[2]), "lengths must gate columns, not be advisory"
assert torch.equal(cut[:2], first[:2]), "other requests must be untouched"
print("   lengths gate columns per request without affecting other requests")
print("\nBATCH MLA TESTS PASSED")
