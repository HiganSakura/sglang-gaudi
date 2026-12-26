"""The decode mHC control projection with its reciprocal RMS, one card: a step's 80 calls (two a layer) in one
compiled program at the served shape (BF16 [1, 20480] input, FP32 [24, 20480] weight), device time a call, and a
checksum of the outputs to compare kernel builds.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python bench_control_gemv.py
"""

import time

import torch
import habana_frameworks.torch  # noqa: F401

from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing

register_dsv41_ops()
ops = torch.ops.custom_op
device = torch.device("hpu")
CALLS = 80
generator = torch.Generator().manual_seed(0)
inputs = [torch.randn(1, 20480, generator=generator).to(torch.bfloat16).to(device) for _ in range(CALLS)]
weights = [(torch.randn(24, 20480, generator=generator) * 0.02).to(device) for _ in range(2)]


def step(*xs):
    return [ops.custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2(x, weights[i % 2], 1e-6) for i, x in enumerate(xs)]


with dynamo_tracing():
    program = torch.compile(step, backend="hpu_backend", dynamic=False)
    out = program(*inputs)
    torch.hpu.synchronize()
    reference = torch.stack([o.float().cpu() for o in out])
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(50):
            out = program(*inputs)
        torch.hpu.synchronize()
        best = min(best, (time.perf_counter() - start) / 50)
projection, rrms = reference[:, :, :24], reference[:, :, 24]
print(f"control gemv+rrms: {best / CALLS * 1e6:.2f} us a call ({best * 1e3:.3f} ms for {CALLS}); "
      f"projection sum {float(projection.double().sum()):.9e}, rrms sum {float(rrms.double().sum()):.9e}")
torch.save(reference, "/data/dsv41-1017/control_gemv_out.pt")
