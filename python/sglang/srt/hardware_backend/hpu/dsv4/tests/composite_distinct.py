"""Remaining torch composites of the decode step on 4-row batches of DISTINCT rows against each row alone, 64 rows,
compiled, one card: hc_pre packed (gates native, collapse sum), hc_post, engram_update, inverse rope, a bf16 linear of
the shared expert's shape, and the attention norm kernel as control."""
import torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
register_dsv41_ops()
from sglang.srt.hardware_backend.hpu.dsv4 import math as M
O = torch.ops.custom_op
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("hpu"); torch.manual_seed(5); H, C, R = 5120, 4, 64
def bf(*s, scale=1.0): return (torch.randn(*s) * scale).to(torch.bfloat16).to(dev)
fn = (torch.randn(24, C * H) * 0.02).to(dev); scale3 = torch.ones(3, device=dev); base24 = (torch.randn(24) * 0.1).to(dev)
w = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
qw, kw = (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev), (torch.rand(H) + 0.5).to(torch.bfloat16).to(dev)
res = bf(R, C, H, scale=3); val = bf(R, H, scale=3); post = torch.rand(R, C, device=dev) * 2
comb = torch.softmax(torch.randn(R, C, C, device=dev), -1); kv = bf(R, C * H + H, scale=3); mask = torch.ones(R, dtype=torch.bool, device=dev)
pos = torch.arange(100, 100 + R, dtype=torch.int32, device=dev); phase = torch.randn(4096, 64, device=dev)
rope_in = bf(R, 8, 64, scale=3); w_sh = bf(1152 * 2, H, scale=0.02); x_sh = bf(R, H, scale=3)
cases = {
    "hc_pre packed": (lambda r: M.hc_pre(r, None, fn, scale3, base24, packed_fn=fn)[0], (res,)),
    "hc_pre packed pre/post/comb": (lambda r: torch.cat([t.reshape(r.shape[0], -1) for t in M.hc_pre(r, None, fn, scale3, base24, packed_fn=fn)[1:]], 1), (res,)),
    "hc_post": (lambda v, r, p, c: M.hc_post(v, r, p, c), (val, res, post, comb)),
    "engram_update": (lambda r, k, m: M.engram_update(r, k, qw, kw, m), (res, kv, mask)),
    "rope_inverse": (lambda x, p: O.custom_deepseek_v41_rope_inverse_bf16_gaudi2(x, p, phase), (rope_in, pos)),
    "linear shared 5120->2304": (lambda x: torch.nn.functional.linear(x, w_sh), (x_sh,)),
    "attention_norm (control)": (lambda x: O.custom_deepseek_v41_attention_norm_bf16_gaudi2(x, w, 1e-6), (val,)),
    "torch rms_norm": (lambda x: M.rms_norm(x, w, 1e-6), (val,)),
}
for name, (fn_, args) in cases.items():
    try:
        f = torch.compile(fn_, backend="hpu_backend", dynamic=False)
        def sl(i, j): return [a[i:j].contiguous() for a in args]
        one = torch.cat([f(*sl(i, i + 1)).float().cpu() for i in range(R)])
        four = torch.cat([f(*sl(i, i + 4)).float().cpu() for i in range(0, R, 4)])
        bad = [i for i in range(R) if not torch.equal(four[i], one[i])]
        print(f"{name:30s} rows differing in 4-row batches: {len(bad)}/{R} {bad[:6]} max {float((four - one).abs().max()):.3g}", flush=True)
    except Exception as e:
        print(f"{name:30s} ERR {repr(e)[:160]}", flush=True)
