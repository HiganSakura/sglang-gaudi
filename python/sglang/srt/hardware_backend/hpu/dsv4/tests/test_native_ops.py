import os, sys, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[6]))
os.environ.setdefault("SGLANG_HPU_DSV4_TEST", "1")

from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.reindex_compact import compact_reindex_reference

attach_bridge()          # single rank: exchanges are identity
register_dsv41_ops()
print("ops registered OK")

# 1. exchange on a single rank is the identity
p = torch.arange(6, dtype=torch.bfloat16).reshape(1, 6)
assert torch.equal(torch.ops.vllm_gaudi.tp2_exchange_peer(p), p)
assert torch.equal(torch.ops.vllm_gaudi.pp_exchange_peer_graph(p), p)
peer = torch.empty_like(p)
out = torch.ops.vllm_gaudi.pp_exchange_peer(p, peer)
assert out.data_ptr() == peer.data_ptr(), "in-place op must return the caller's buffer"
print("exchange ops OK (single rank = identity, in-place aliasing preserved)")

# 2. allreduce on one rank is a copy
r = torch.ops.vllm_gaudi.tp2_allreduce_plain(p)
assert torch.equal(r, p)
print("allreduce OK")

# 3. bmm matches torch.bmm, in fp32
a = torch.randn(2, 3, 4); b = torch.randn(2, 5, 4)
got = torch.ops.custom_op.custom_deepseek_v41_prefill_bmm_f32_gaudi2(a, b, True)
want = torch.bmm(a.float(), b.float().transpose(1, 2))
assert got.shape == (2, 3, 5) and got.dtype == torch.float32, (got.shape, got.dtype)
assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()
print("prefill_bmm_f32 OK: shape", tuple(got.shape), "dtype", got.dtype)

# 4. reindex_compact vs the ported CPU oracle
torch.manual_seed(0)
B, C = 3, 2048
positions = torch.tensor([1024, 4096, 2000], dtype=torch.int32)
cands = torch.randint(-1, 400, (B, C), dtype=torch.int32)
cands[2, :50] = -1
got_c, got_s, got_n = torch.ops.custom_op.custom_deepseek_v41_reindex_compact_gaudi2(cands, positions, 1)
ref_c, ref_s, ref_n = compact_reindex_reference(cands, positions, 1)
assert torch.equal(got_n, ref_n), (got_n, ref_n)
assert torch.equal(got_c, ref_c), "compact values differ from reference"
assert torch.equal(got_s, ref_s), "source_slots differ from reference"
print("reindex_compact OK: counts", got_n.tolist(), "matches reference exactly")

# 5. bf16 identity
x = torch.randn(4, dtype=torch.float32)
assert torch.ops.custom_op.custom_deepseek_v41_bf16_identity_gaudi2(x).dtype == torch.bfloat16
print("bf16_identity OK")
print("\nALL SMOKE TESTS PASSED")
