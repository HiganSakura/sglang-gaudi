"""End to end: a real RMSNorm module on HPU, compiled, before and after the native install; rows of a 4-row call
against the same rows alone, and after == before at one row."""
import os, torch, torch._dynamo
import habana_frameworks.torch as ht  # noqa
torch._dynamo.config.cache_size_limit = 512
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.dsv4 import rms_norm as hpu_rms_norm
dev = torch.device("hpu"); torch.manual_seed(3); H = 5120
norm = RMSNorm(H, eps=1e-6).to(torch.bfloat16).to(dev)
with torch.no_grad():
    norm.weight.copy_((torch.rand(H) + 0.5).to(torch.bfloat16))
rows = (torch.randn(64, H) * 3).to(torch.bfloat16).to(dev)
def run(tag):
    f = torch.compile(lambda x: norm(x), backend="hpu_backend", dynamic=False)
    one = torch.cat([f(rows[i:i+1]).cpu() for i in range(64)])
    four = torch.cat([f(rows[i:i+4].contiguous()).cpu() for i in range(0, 64, 4)])
    print(f"{tag}: 4-row rows equal to alone {sum(torch.equal(four[i], one[i]) for i in range(64))}/64; method={type(norm)._forward_method if hasattr(type(norm), '_forward_method') else norm._forward_method}", flush=True)
    return one
before = run("torch composite")
os.environ["SGLANG_HPU_DSV41_NATIVE_RMS_NORM"] = "1"
register_dsv41_ops()
assert hpu_rms_norm._OP is not None, "install did not run"
norm._forward_method = None  # a fresh resolution, as a module built after the install would have
torch._dynamo.reset()
after = run("native install")
print(f"one-row outputs after == before: {sum(torch.equal(after[i], before[i]) for i in range(64))}/64", flush=True)
