"""custom_deepseek_v4_sparse_attn_bf16_gaudi2: the one op the tree's own path needs.

UNVERIFIED: written in a code-only round. The contract comes from the kernel header - kv is the
whole row list, indices select into it, topk_width is the visible width, three outputs.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

B, H, W, ROWS, TOPK = 2, 2, 16, 32, 4
torch.manual_seed(0)
q = torch.randn(B, H, W, dtype=torch.bfloat16)
kv = torch.randn(ROWS, W, dtype=torch.bfloat16)
sink = torch.randn(H, dtype=torch.float32)
scale = torch.tensor(0.5, dtype=torch.float32)
indices = torch.tensor([[0, 3, -1, 5], [1, 2, 7, -1]], dtype=torch.int32)

out, mx, lse = O.custom_deepseek_v4_sparse_attn_bf16_gaudi2(q, kv, indices, sink, scale)
assert out.shape == (B, H, W) and mx.shape == (B, H) and lse.shape == (B, H), (out.shape, mx.shape)
assert out.dtype == torch.bfloat16 and mx.dtype == torch.float32
print(f"v4_sparse_attn OK: {(B,H,W)} plus max_logits and lse, from a {ROWS}-row kv and {TOPK} indices")

# the row list is kv itself and the visible width is the full topk_width
want = O.custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2(
    q, kv, kv[:0], indices, sink, scale, torch.full((B,), TOPK, dtype=torch.int32))
assert torch.equal(out, want), f"mismatch {(out.float()-want.float()).abs().max()}"
print("   equals packed attention over kv with an empty long half and full lengths")

# kv feeds the attention: changing a selected row changes the output
kv2 = kv.clone(); kv2[3] += 1.0
out2, _, _ = O.custom_deepseek_v4_sparse_attn_bf16_gaudi2(q, kv2, indices, sink, scale)
assert not torch.equal(out2, out), "a selected row must affect the output"
print("   perturbing a selected kv row changes the output")

# the caller takes element [0], which is the attention output
first = O.custom_deepseek_v4_sparse_attn_bf16_gaudi2(q, kv, indices, sink, scale)[0]
assert torch.equal(first, out)
print("   element [0] is the attention output, as ops.py assumes")
print("\nV4 SPARSE ATTN TESTS PASSED")
