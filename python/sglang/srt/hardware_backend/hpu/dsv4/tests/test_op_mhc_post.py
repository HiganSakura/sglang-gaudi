"""prefill_mhc_post: re-expand the collapsed stream."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, S, W = 2, 4, 64
torch.manual_seed(0)
# The shapes are fixed by the expression's own broadcasting rather than chosen:
#   comb.unsqueeze(-1)      must broadcast against residual.unsqueeze(2) -> [B,S,1,W]
#                           so comb is [B,S,1]
#   value.float().unsqueeze(1) must add to mixed [B,1,W], so value is [B,W]
#   post.unsqueeze(-1)      must broadcast against [B,1,W], so post is [B,1]
value = torch.randn(B, W, dtype=torch.bfloat16)
residual = torch.randn(B, S, W, dtype=torch.bfloat16)
comb = torch.rand(B, S, 1, dtype=torch.float32)
post = torch.rand(B, 1, dtype=torch.float32)

got = O.custom_deepseek_v41_prefill_mhc_post_gaudi2(value, residual, post, comb)
assert got.shape == (B, 1, W) and got.dtype == torch.bfloat16, (got.shape, got.dtype)
want = (value.float().unsqueeze(1) * post.unsqueeze(-1)
        + (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)).to(value.dtype)
assert torch.equal(got, want), f"mismatch {(got.float()-want.float()).abs().max()}"
print(f"prefill_mhc_post OK: {(B,1,W)} {got.dtype}, equals hc_post verbatim")

# comb must mix the streams: zeroing it leaves only value * post
zero = torch.zeros_like(comb)
solo = O.custom_deepseek_v41_prefill_mhc_post_gaudi2(value, residual, post, zero)
expect = (value.float().unsqueeze(1) * post.unsqueeze(-1)).to(value.dtype)
assert torch.equal(solo, expect), "with comb zero the result must be value*post alone"
print("   zero comb reduces to value*post, so the residual term is the mix")

# and the mix must depend on comb, not be a constant multiple of the residual sum
c2 = comb.clone(); c2[:, 0] *= 4.0
assert not torch.equal(O.custom_deepseek_v41_prefill_mhc_post_gaudi2(value, residual, post, c2), got)
print("   reweighting one comb entry changes the result")

# value and post are both live
v2 = value * 2.0
assert not torch.equal(O.custom_deepseek_v41_prefill_mhc_post_gaudi2(v2, residual, post, comb), got)
p2 = post * 3.0
assert not torch.equal(O.custom_deepseek_v41_prefill_mhc_post_gaudi2(value, residual, p2, comb), got)
print("   value and post are both live inputs")
print("\nMHC POST TESTS PASSED")
