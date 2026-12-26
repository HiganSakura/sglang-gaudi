"""Native RMS norms against the torch composite over many rows (one-row calls), their row invariance at 5120 wide,
the torch norm alone vs inside a 4-row batch of distinct rows, and engram_update's invariance."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import math as M
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(1); H, C = 5120, 4
w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
rms = torch.compile(lambda x: M.rms_norm(x, w, 1e-6), backend="hpu_backend", dynamic=False)
attn = torch.compile(lambda x: O.custom_deepseek_v41_attention_norm_bf16_gaudi2(x, w, 1e-6), backend="hpu_backend", dynamic=False)
ffn = torch.compile(lambda x: O.custom_deepseek_v41_ffn_norm_quant_gaudi2(x, w, 1e-6)[0], backend="hpu_backend", dynamic=False)
for scale in (3.0, 0.3, 30.0):
    rows = (torch.randn(64, H) * scale).to(torch.bfloat16).to(dev)
    r1 = torch.cat([rms(rows[i:i+1]).cpu() for i in range(64)])
    a1 = torch.cat([attn(rows[i:i+1]).cpu() for i in range(64)])
    f1 = torch.cat([ffn(rows[i:i+1]).cpu() for i in range(64)])
    print(f"scale {scale}: one-row attention_norm == rms_norm rows {sum(torch.equal(a1[i], r1[i]) for i in range(64))}/64; "
          f"ffn_norm_quant == rms_norm {sum(torch.equal(f1[i], r1[i]) for i in range(64))}/64", flush=True)
    r4 = torch.cat([rms(rows[i:i+4].contiguous()).cpu() for i in range(0, 64, 4)])
    a4 = torch.cat([attn(rows[i:i+4].contiguous()).cpu() for i in range(0, 64, 4)])
    print(f"   4-row batches of distinct rows: rms_norm rows equal to alone {sum(torch.equal(r4[i], r1[i]) for i in range(64))}/64; "
          f"attention_norm {sum(torch.equal(a4[i], a1[i]) for i in range(64))}/64", flush=True)
qw, kw = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev), (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
eng = torch.compile(lambda r, kv, m: M.engram_update(r, kv, qw, kw, m), backend="hpu_backend", dynamic=False)
res = (torch.randn(8, C, H) * 3).to(torch.bfloat16).to(dev); kv = (torch.randn(8, C * H + H) * 3).to(torch.bfloat16).to(dev)
mask = torch.ones(8, C, dtype=torch.bool, device=dev)
e1 = torch.cat([eng(res[i:i+1], kv[i:i+1], mask[i:i+1]).cpu() for i in range(8)])
for m in (2, 4, 8):
    em = torch.cat([eng(res[i:i+m].contiguous(), kv[i:i+m].contiguous(), mask[i:i+m].contiguous()).cpu() for i in range(0, 8, m)])
    print(f"engram_update {m}-row batches: rows equal to alone {sum(torch.equal(em[i], e1[i]) for i in range(8))}/8", flush=True)
