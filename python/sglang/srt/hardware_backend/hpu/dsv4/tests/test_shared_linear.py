import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np, torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import dequantize_mxfp4, E2M1_VALUES

attach_bridge(); register_dsv41_ops()

E, N, K, T = 2, 256, 4096, 3
rng = np.random.default_rng(11)
packed = rng.integers(0, 256, (E, N, K//2), dtype=np.uint8)
scales = rng.integers(122, 132, (E, N, K//32), dtype=np.uint8)
q = torch.stack([torch.from_numpy(prepare_q16(packed[e])[0]) for e in range(E)])
s = torch.stack([torch.from_numpy(prepare_s16(scales[e], (N, K))[0]) for e in range(E)])
print("prepared q", tuple(q.shape), "s", tuple(s.shape))

x = torch.randn(1, T, K, dtype=torch.bfloat16)
ids = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]], dtype=torch.int32)
active = torch.ones_like(ids)
lut = torch.zeros(128, dtype=torch.bfloat16)

got = torch.ops.custom_op.custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2(
    x, ids, active, q, s, lut)
assert got.shape == (ids.numel(), T, N), got.shape
print("shape OK:", tuple(got.shape), "dtype", got.dtype)

# reference: dequantize expert weights and matmul
for r in range(ids.numel()):
    e = int(ids.reshape(-1)[r])
    W = torch.from_numpy(np.ascontiguousarray(dequantize_mxfp4(packed[e], scales[e])))
    want = (x[0].float() @ W.float().T).to(torch.bfloat16)
    assert torch.equal(got[r], want), f"route {r} (expert {e}) mismatch: {(got[r]-want).abs().max()}"
print(f"ALL {ids.numel()} ROUTES MATCH the reference matmul exactly")

# inactive routes stay zero and are not computed
ids2 = ids.clone(); act2 = active.clone(); act2[0, 3] = 0
out2 = torch.ops.custom_op.custom_deepseek_v41_mxfp4_shared_linear_bf16_gaudi2(
    x, ids2, act2, q, s, lut)
assert torch.count_nonzero(out2[3]) == 0, "inactive route must stay unspecified/zero"
print("inactive route skipped OK")
print("\nSHARED LINEAR TESTS PASSED")
