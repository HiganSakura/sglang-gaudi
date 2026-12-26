"""The two-bit expert GEMV on the card: each live route's row times its expert equals the q2 decoder's FP8 weights
multiplied in FP32 (summation order aside), empty slots are skipped, and the time by live-slot count.

Skips without a card, the native libraries or the checkpoint.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY=<pt2 .so> PT_HPU_LAZY_MODE=0 python test_expert_q2_gemv_device.py
"""

import json
import os
import time

CHECKPOINT = os.environ.get("DSV41_RAW_MODEL", "/data/DeepSeek-v4.1-Flash-1017")
LAYER = 3
EXPERTS = [0, 17, 100, 211, 300, 383]
SLOTS = 48


def _timed(call, repeats: int = 50) -> float:
    import torch

    call()
    torch.hpu.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        call()
    torch.hpu.synchronize()
    return (time.perf_counter() - started) / repeats * 1e3


def test_q2_gemv_matches_decoded_product():
    try:
        from sglang.srt.hardware_backend.hpu import native
    except ImportError as error:
        print(f"skip: {error}")
        return
    if not os.path.exists(os.path.join(CHECKPOINT, "model.safetensors.index.json")):
        print(f"skip: no checkpoint at {CHECKPOINT}")
        return
    native.load()
    import torch
    import habana_frameworks.torch  # noqa: F401

    from sglang.srt.hardware_backend.hpu.dsv4.expert_q2 import window_q2_planes
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards
    from sglang.srt.hardware_backend.hpu.moe import _mxfp4_lookup

    index = json.load(open(os.path.join(CHECKPOINT, "model.safetensors.index.json")))["weight_map"]
    read = MappedShards(CHECKPOINT, index)
    device = torch.device("hpu")
    ops = torch.ops.custom_op
    lookup = _mxfp4_lookup(device)
    planes = {name: value.to(device) for name, value in window_q2_planes(read, LAYER, EXPERTS).items()}
    torch.manual_seed(0)
    for stage, (q, s) in {"w13": ("w13_weight", "w13_weight_scale_inv"), "w2": ("w2_weight", "w2_weight_scale_inv")}.items():
        q, s = planes[q], planes[s]
        k = q.shape[2] // 64
        ids = torch.randint(0, len(EXPERTS), (SLOTS,), dtype=torch.int32)
        ids[SLOTS // 2 :: 3] = -1
        x = torch.randn(SLOTS, 1, k).to(torch.float8_e4m3fn).to(torch.float32)
        product = ops.custom_deepseek_v41_expert_n256_q2_gemv_gaudi2(ids.to(device), x.to(device), q, s).cpu()
        decoded = ops.custom_deepseek_v41_expert_n256_fp8_gaudi2(
            ids.clamp(min=0).reshape(1, -1).to(device), q, s, lookup, True
        ).cpu().to(torch.float32)
        expected = torch.bmm(x, decoded)
        live = ids >= 0
        error = (product[live] - expected[live]).norm() / expected[live].norm()
        print(f"{stage}: K {k} N {product.shape[2]}, {int(live.sum())} live of {SLOTS}: relative error {error:.2e}")
        assert error < 1e-5, f"{stage} differs from the decoded product"
        for count in (1, 8, 24, 48):
            timed_ids = torch.full((SLOTS,), -1, dtype=torch.int32)
            timed_ids[:count] = torch.arange(count) % len(EXPERTS)
            timed_ids = timed_ids.to(device)
            xd = x.to(device)
            gemv = _timed(lambda: ops.custom_deepseek_v41_expert_n256_q2_gemv_gaudi2(timed_ids, xd, q, s))
            dense = timed_ids.clamp(min=0).reshape(1, -1)
            decode = _timed(lambda: ops.custom_deepseek_v41_expert_n256_fp8_gaudi2(dense, q, s, lookup, True))
            print(f"  {stage} {count:2d} live of {SLOTS}: gemv {gemv:.3f} ms; decode alone {decode:.3f} ms")


if __name__ == "__main__":
    test_q2_gemv_matches_decoded_product()
