"""The native attention norm (custom_deepseek_v41_attention_norm_bf16_gaudi2) at 1..6-row batches against one row:
distinct rows, 60 rows in all; rows differing per batch size."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
torch._dynamo.config.cache_size_limit = 256
dev = torch.device("hpu"); torch.manual_seed(7); R, H = 60, 5120
x = (torch.randn(R, H) * 3).to(torch.bfloat16).to(dev); w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
op = torch.ops.custom_op.custom_deepseek_v41_attention_norm_bf16_gaudi2
if True:
    f1 = lambda v: op(v, w, 1e-6)
    one = torch.cat([f1(x[i:i+1]) for i in range(R)]).cpu()
    for m in (2, 3, 4, 5, 6):
        fm = lambda v: op(v, w, 1e-6)
        bat = torch.cat([fm(x[i:i+m].contiguous()) for i in range(0, R, m)]).cpu()
        bad = [i for i in range(R) if not torch.equal(bat[i], one[i])]
        print(f"attention_norm_bf16 {m}-row batches: rows differing {len(bad)}/{R} max {float((bat.float()-one.float()).abs().max()):.3g} {bad[:8]}", flush=True)
