"""The two-bit N256 decoder alone, one card: a decode step's work for its 32 two-bit layers (six routed experts each,
w13 and w2) in one compiled program at the served shapes (``q13=(E, 18, 5120*64)``, ``q2=(E, 20, 2304*64)``), device
time a layer - one program for all 64 decode nodes, so its launch does not dominate. The values are random: the
decoder's cost does not depend on them.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python bench_q2_decode.py
"""

import time

import numpy as np
import torch
import habana_frameworks.torch  # noqa: F401

from sglang.srt.hardware_backend.hpu.dsv4.native_ops import register_dsv41_ops
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing
from sglang.srt.hardware_backend.hpu.moe import _mxfp4_lookup

register_dsv41_ops()
ops = torch.ops.custom_op
device = torch.device("hpu")
EXPERTS, HIDDEN, INTER, ROUTED = 160, 5120, 2304, 6
rng = np.random.default_rng(0)


def planes(blocks: int, k: int) -> tuple:
    q = torch.from_numpy(rng.integers(-128, 128, (EXPERTS, blocks, k * 64), dtype=np.int8)).to(device)
    # Exponent offsets are multiples of 8 plus the grid bit, as the format holds them.
    s = torch.from_numpy((rng.integers(0, 4, (EXPERTS, blocks, k * 8)) * 8 + rng.integers(0, 2, (EXPERTS, blocks, k * 8))).astype(np.int8)).to(device)
    return q, s


q13, s13 = planes(2 * INTER // 256, HIDDEN)
q2, s2 = planes(HIDDEN // 256, INTER)
lookup = _mxfp4_lookup(device)
LAYERS = 32
ids = [
    torch.from_numpy(rng.choice(EXPERTS, ROUTED, replace=False).astype(np.int32)).reshape(1, -1).to(device)
    for _ in range(LAYERS)
]


def decode(*layer_ids):
    outputs = []
    for routed in layer_ids:
        outputs.append(ops.custom_deepseek_v41_expert_n256_fp8_gaudi2(routed, q13, s13, lookup, True))
        outputs.append(ops.custom_deepseek_v41_expert_n256_fp8_gaudi2(routed, q2, s2, lookup, True))
    return outputs


with dynamo_tracing():
    program = torch.compile(decode, backend="hpu_backend", dynamic=False)
    out = program(*ids)
    torch.hpu.synchronize()
    checksum = sum(int(t.view(torch.uint8).to(torch.int64).sum()) for t in out)
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(20):
            out = program(*ids)
        torch.hpu.synchronize()
        best = min(best, (time.perf_counter() - start) / 20 * 1e3)
print(f"q2 decode, {ROUTED} experts w13+w2, {LAYERS} layers in one program: {best / LAYERS:.4f} ms a layer "
      f"({best:.2f} ms a step); checksum {checksum}")
