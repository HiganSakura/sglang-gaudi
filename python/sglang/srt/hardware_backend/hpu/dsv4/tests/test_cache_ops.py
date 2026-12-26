import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import torch
from sglang.srt.hardware_backend.hpu.dsv4.native_bridge import attach_bridge
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4.attention_layouts import batch_physical_rows
attach_bridge(); register_dsv41_ops()
O = torch.ops.custom_op

# --- compressor_pair: ring write then softmax pair, read after write ---
H, R, D = 8, 4, 16
kvh = torch.zeros(H, D, dtype=torch.bfloat16)
sch = torch.zeros(H, D, dtype=torch.float32)   # score_history carries the same trailing dims as kv_history
kv = torch.arange(R*D, dtype=torch.float32).reshape(R, D).to(torch.bfloat16)
sc = torch.arange(R*D, dtype=torch.float32).reshape(R, D) * 0.1
pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
got = O.custom_deepseek_v41_compressor_pair_bf16_gaudi2(kvh, sch, kv, sc, pos)

# reference: same code path 1Cat uses for C1..C6
kvr, scr = torch.zeros(H, D, dtype=torch.bfloat16), torch.zeros(H, D, dtype=torch.float32)
ring = (pos & (H-1)).long(); kvr.index_copy_(0, ring, kv); scr.index_copy_(0, ring, sc)
first = pos & -2; a = (first & (H-1)).long(); b = ((first+1) & (H-1)).long()
g = torch.stack((scr[a], scr[b]), 1).softmax(1)
want = (kvr[a]*g[:,0] + kvr[b]*g[:,1]).to(torch.bfloat16)
assert torch.equal(got, want), f"compressor_pair mismatch {(got-want).abs().max()}"
assert torch.equal(kvh, kvr) and torch.equal(sch, scr), "history state not updated identically"
print("compressor_pair OK: latent matches, history ring written identically")

# --- index_keys: gather via physical rows, -1 and page 0 both invalid ---
C, PAGE_W, ROWS, D = 512, 128, 6, 32   # page ids 1..3 must resolve inside the cache
cache = torch.arange(C*D, dtype=torch.float32).reshape(C, D).to(torch.bfloat16)
pages = torch.tensor([[1, 2, 0], [0, 3, 0]], dtype=torch.int32)   # page 0 = unallocated
rows = torch.tensor([[10, 300, 20, -1, 900, 40],
                     [5, 130, 7, 260, -1, 99999]], dtype=torch.int32)
out = O.custom_deepseek_v41_index_keys_gaudi2(cache, pages, rows, 1)
assert out.shape == (2, ROWS, D), out.shape
phys = batch_physical_rows(rows, pages, 1)
for r in range(2):
    for i in range(ROWS):
        p = int(phys[r, i])
        if p < 0:
            assert torch.count_nonzero(out[r, i]) == 0, f"invalid row {r},{i} should be zero"
        else:
            assert torch.equal(out[r, i], cache[p]), f"row {r},{i} wrong gather"
print("index_keys OK: valid rows gather, -1 and unallocated page 0 both zero-filled")

# --- dense_fp8 ---
x = torch.randn(4, 64, dtype=torch.bfloat16)
w = torch.randn(32, 64).to(torch.float8_e4m3fn)
cs = torch.rand(32, dtype=torch.float32) + 0.5
d = O.custom_deepseek_v41_dense_fp8_gaudi2(x, w, cs)
ref = (x.float() @ (w.float() * cs.reshape(-1,1)).T).to(torch.bfloat16)
assert d.shape == (4, 32) and d.dtype == torch.bfloat16
assert torch.equal(d, ref), f"dense_fp8 mismatch {(d-ref).abs().max()}"
print("dense_fp8 OK: FP8 weight x per-channel scale, FP32 accumulate")

# wide variant keeps FP32
wide = O.custom_deepseek_v41_woa_fp8_roundtrip_wide_gaudi2(x, w, cs)
assert wide.dtype == torch.float32 and torch.equal(wide, x.float() @ (w.float()*cs.reshape(-1,1)).T)
print("woa_fp8_roundtrip_wide OK: FP32 output retained")
print("\nCACHE OPS TESTS PASSED")
