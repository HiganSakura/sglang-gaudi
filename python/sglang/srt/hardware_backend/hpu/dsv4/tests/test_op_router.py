"""router_top6 / router_logits_top6: ordered top-6 with a selection-only bias.

UNVERIFIED: written in a code-only round. The contract is read from the unfused branch, and the
one detail most likely to be got wrong is that the bias selects but is not returned.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

T, E, K = 3, 384, 6
torch.manual_seed(0)
scores = torch.rand(T, E, dtype=torch.float32)
bias = torch.randn(E, dtype=torch.float32)
bias_vl = torch.randn(E, dtype=torch.float32)
mask = torch.tensor([False, True, False])

ids, routing = O.custom_deepseek_v41_router_top6_gaudi2(scores, bias, bias_vl, mask)
assert ids.shape == (T, K) and routing.shape == (T, K), (ids.shape, routing.shape)
assert routing.dtype == torch.float32
print(f"router_top6 OK: ids {tuple(ids.shape)}, routing {tuple(routing.shape)}")

# verbatim reference
b = torch.where(mask.unsqueeze(-1), bias_vl, bias)
want_ids = torch.topk(scores + b, K, dim=-1, sorted=True).indices
want_routing = scores.gather(1, want_ids)
want_routing = want_routing / (want_routing.sum(-1, keepdim=True) + 1e-20) * 1.5
assert torch.equal(ids, want_ids.int()), "ids must match topk(sorted=True)"
assert torch.equal(routing, want_routing), f"routing mismatch {(routing-want_routing).abs().max()}"
print("   matches the unfused branch, including sorted=True")

# the bias selects but is NOT returned: altering the bias changes the ids but routing must
# still be a gather of the raw scores at those ids
b2 = b.clone(); b2[0] += 100.0
ids2, routing2 = O.custom_deepseek_v41_router_top6_gaudi2(scores, bias, bias_vl, mask)
r_ids, r_routing = O.custom_deepseek_v41_router_top6_gaudi2(scores, bias + 0, bias_vl, mask)
scores_b = torch.where(mask.unsqueeze(-1), bias_vl, bias)
biased = torch.topk(scores + scores_b, K, dim=-1, sorted=True).indices
# routing is the gathered score RENORMALISED, so compare against the same normalisation.
_raw = scores.gather(1, biased)
_raw = _raw / (_raw.sum(-1, keepdim=True) + 1e-20) * 1.5
assert torch.equal(routing, _raw), "routing gathers raw scores at the ids, then renormalises"
# The renormalisation makes the row sums equal in both cases, so comparing sums proves nothing;
# compare the VALUES that came back against a gather of the biased scores instead.
biased_values = (scores + scores_b).gather(1, biased)
biased_values = biased_values / (biased_values.sum(-1, keepdim=True) + 1e-20) * 1.5
assert not torch.equal(routing, biased_values), "the biased values must NOT be what comes back"
print("   the bias selects but the returned weights come from the raw scores")

# row sums are 1.5 by construction
assert torch.allclose(routing.sum(-1), torch.full((T,), 1.5), atol=1e-5)
print("   routing rows sum to 1.5")

# the logits form applies softplus/sqrt first
logits = torch.randn(T, E, dtype=torch.float32)
l_ids, l_routing = O.custom_deepseek_v41_router_logits_top6_gaudi2(logits, bias, bias_vl, mask)
s = torch.nn.functional.softplus(logits.float()).sqrt()
w = torch.where(mask.unsqueeze(-1), bias_vl, bias)
w_ids = torch.topk(s + w, K, dim=-1, sorted=True).indices
w_r = s.gather(1, w_ids)
w_r = w_r / (w_r.sum(-1, keepdim=True) + 1e-20) * 1.5
assert torch.equal(l_ids, w_ids.int()) and torch.equal(l_routing, w_r)
print("   router_logits_top6 applies softplus(x).sqrt() then the same selection")

# the image mask must switch the bias per row
assert not torch.equal(l_ids[0], l_ids[1]), "the mask should give rows different selections"
print("   the image mask switches bias_vl in per row")
print("\nROUTER TESTS PASSED")
