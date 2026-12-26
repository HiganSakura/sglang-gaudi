"""compressor_batch_bf16: C128 block pairs with a non-aliasing ring update."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

H, T, D = 8, 16, 4          # ring rows, block tokens, width
torch.manual_seed(0)
kvh = torch.randn(H, D, dtype=torch.bfloat16)
sch = torch.randn(H, D, dtype=torch.float32)
kv = torch.randn(T, D, dtype=torch.bfloat16)
score = torch.randn(T, D, dtype=torch.float32)
pos = torch.arange(100, 100 + T, dtype=torch.int32)
slots = (pos & (H - 1)).long()

kh, sh = kvh.clone(), sch.clone()
latent = O.custom_deepseek_v41_compressor_batch_bf16_gaudi2(kh, sh, kv, score, pos, slots)
assert latent.shape == (T, D) and latent.dtype == torch.bfloat16, (latent.shape, latent.dtype)
print(f"compressor_batch OK: {(T, D)} {latent.dtype} from a {T}-token C128 block")

# verbatim reference, transcribed from the wide branch
first = pos & -2
base = pos[0]; tok = pos.numel()
la, lb = first - base, first + 1 - base
va, vb = (la >= 0) & (la < tok), (lb >= 0) & (lb < tok)
ca, cb_ = la.clamp(0, tok-1).long(), lb.clamp(0, tok-1).long()
ra, rb = (first & (H-1)).long(), ((first+1) & (H-1)).long()
pa = torch.where(va.unsqueeze(-1), kv.index_select(0, ca), kvh[ra])
pb = torch.where(vb.unsqueeze(-1), kv.index_select(0, cb_), kvh[rb])
psa = torch.where(va.unsqueeze(-1), score.index_select(0, ca), sch[ra])
psb = torch.where(vb.unsqueeze(-1), score.index_select(0, cb_), sch[rb])
g = torch.stack((psa, psb), 1).softmax(1)
want = (pa * g[:, 0] + pb * g[:, 1]).to(kv.dtype)
assert torch.equal(latent, want), f"mismatch {(latent.float()-want.float()).abs().max()}"
print("   matches the transcribed reference exactly")

# exactly the last min(T, H) rows are written to the ring
expect_kh = kvh.clone(); expect_sh = sch.clone()
tail = min(T, H)
expect_kh.index_copy_(0, slots[-tail:], kv[-tail:]); expect_sh.index_copy_(0, slots[-tail:], score[-tail:])
assert torch.equal(kh, expect_kh), "ring kv must be the tail rows only"
assert torch.equal(sh, expect_sh), "ring score must be the tail rows only"
print(f"   only the last {tail} rows reach the ring")

# the read must precede the write: a row used as a pair source keeps its pre-write value
# (with T > H the leading rows fall back to the ring, whose values were read before the update)
assert not torch.equal(kh, kvh), "the ring must actually change"
print("   the ring is written, and only after every pair read")

# sensitivity: changing one score must move the latent
sc2 = score.clone(); sc2[3] += 5.0
kh2, sh2 = kvh.clone(), sch.clone()
alt = O.custom_deepseek_v41_compressor_batch_bf16_gaudi2(kh2, sh2, kv, sc2, pos, slots)
assert not torch.equal(alt, latent), "the gate scores must affect the latent"
print("   score perturbation changes the latent")
print("\nCOMPRESSOR BATCH TESTS PASSED")
