"""compressor_batch_gather_f32: read-only, returns the four pair columns."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

H, T, D = 8, 16, 4
torch.manual_seed(0)
kvh = torch.randn(H, D, dtype=torch.bfloat16); sch = torch.randn(H, D, dtype=torch.float32)
kv = torch.randn(T, D, dtype=torch.bfloat16); score = torch.randn(T, D, dtype=torch.float32)
pos = torch.arange(100, 100 + T, dtype=torch.int32)
slots = (pos & (H - 1)).long()

kh0, sh0 = kvh.clone(), sch.clone()
pair = O.custom_deepseek_v41_compressor_batch_gather_f32_gaudi2(kh0, sh0, kv, score, pos, slots)
assert pair.shape == (T, 4, D), pair.shape
assert torch.equal(kh0, kvh) and torch.equal(sh0, sch), "the gather variant must not write"
print(f"compressor_batch_gather OK: {(T, 4, D)}; history untouched (read-only)")

# the caller's composition must reproduce the combined op's latent
gates = torch.stack((pair[:, 2], pair[:, 3]), 1).softmax(1)
latent = (pair[:, 0] * gates[:, 0] + pair[:, 1] * gates[:, 1]).to(kv.dtype)
kh1, sh1 = kvh.clone(), sch.clone()
combined = O.custom_deepseek_v41_compressor_batch_bf16_gaudi2(kh1, sh1, kv, score, pos, slots)
assert torch.equal(latent, combined), f"composition mismatch {(latent.float()-combined.float()).abs().max()}"
print("   caller-side softmax over columns 2,3 equals the combined op's latent")

# columns 0,1 are kv and 2,3 are scores -- proved by perturbing a score only
sc2 = score.clone(); sc2[3] += 5.0
p2 = O.custom_deepseek_v41_compressor_batch_gather_f32_gaudi2(kvh.clone(), sch.clone(), kv, sc2, pos, slots)
assert torch.equal(p2[:, :2], pair[:, :2]), "a score change must not move the kv columns"
assert not torch.equal(p2[:, 2:], pair[:, 2:]), "a score change must move the score columns"
print("   columns 0:2 are kv and 2:4 are score, confirmed by perturbing only the score")

# slots are accepted and unused: a different slot vector must not change the read
other = (slots + 1) % H
p3 = O.custom_deepseek_v41_compressor_batch_gather_f32_gaudi2(kvh.clone(), sch.clone(), kv, score, pos, other)
assert torch.equal(p3, pair), "the gather must ignore slots because it writes nothing"
print("   slots are accepted and ignored, as a read-only op should")
print("\nCOMPRESSOR GATHER TESTS PASSED")
