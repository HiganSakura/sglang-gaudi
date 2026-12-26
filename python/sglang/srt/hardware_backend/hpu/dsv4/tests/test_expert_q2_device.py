"""Two-bit N256 experts on the card: the q2 decoder reproduces the NumPy model byte for byte, and a decode-step MoE
over q2 planes equals the same MoE over MXFP4 planes of the same refit weights (which MXFP4 represents exactly).

Skips without a card, the native libraries or the checkpoint.

usage: SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=<dir> PT_HPU_LAZY_MODE=0 python test_expert_q2_device.py
"""

import json
import os

CHECKPOINT = os.environ.get("DSV41_RAW_MODEL", "/data/DeepSeek-v4.1-Flash-1017")
LAYER = 3
EXPERTS = [0, 17, 100, 211, 300, 383]


def _mxfp4_reference(read, experts):
    """The refit experts as MXFP4 N256 planes (``n256_prepare``), the operator's existing format."""
    import numpy as np
    import torch

    from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
    from sglang.srt.hardware_backend.hpu.dsv4.expert_q2 import Q2_FAMILIES, refit_k128
    from sglang.srt.hardware_backend.hpu.dsv4.n256_prepare import prepare_expert

    def projection(expert, leaves):
        prefix = f"layers.{LAYER}.ffn.experts.{expert}"
        weight = np.concatenate([read(f"{prefix}.{leaf}.weight").view(np.uint8) for leaf in leaves])
        scale = np.concatenate([read(f"{prefix}.{leaf}.scale").view(np.uint8) for leaf in leaves])
        q16, shape = prepare_q16(weight)
        s16, _ = prepare_s16(scale, shape)
        return prepare_expert(*refit_k128(q16, s16, Q2_FAMILIES)[:2])

    planes = [(*projection(e, ("w1", "w3")), *projection(e, ("w2",))) for e in experts]
    stacked = [torch.from_numpy(np.stack([p[i] for p in planes])) for i in range(6)]
    return {
        "w13_weight": stacked[0], "w13_weight_scale_inv": stacked[1],
        "w13_fp8_channel": stacked[2].view(torch.int16).view(torch.bfloat16),
        "w2_weight": stacked[3], "w2_weight_scale_inv": stacked[4],
        "w2_fp8_channel": stacked[5].view(torch.int16).view(torch.bfloat16),
    }


def test_q2_decode_and_moe_match_mxfp4():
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

    from sglang.srt.hardware_backend.hpu.dsv4.expert_q2 import decode_q2_fp8_bytes, window_q2_planes
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards
    from sglang.srt.hardware_backend.hpu.moe import _mxfp4_lookup

    index = json.load(open(os.path.join(CHECKPOINT, "model.safetensors.index.json")))["weight_map"]
    read = MappedShards(CHECKPOINT, index)
    device = torch.device("hpu")
    ops = torch.ops.custom_op
    lookup = _mxfp4_lookup(device)
    two_bit = {name: value.to(device) for name, value in window_q2_planes(read, LAYER, EXPERTS).items()}
    four_bit = {name: value.to(device) for name, value in _mxfp4_reference(read, EXPERTS).items()}
    assert two_bit["w13_weight"].dtype == torch.int8 and four_bit["w13_weight"].dtype == torch.int16

    ids = torch.arange(len(EXPERTS), dtype=torch.int32, device=device).reshape(1, -1)
    decoded = ops.custom_deepseek_v41_expert_n256_fp8_gaudi2(
        ids, two_bit["w13_weight"], two_bit["w13_weight_scale_inv"], lookup, True
    ).cpu().view(torch.uint8)
    for slot in range(len(EXPERTS)):
        expected = decode_q2_fp8_bytes(
            two_bit["w13_weight"][slot].cpu().numpy(), two_bit["w13_weight_scale_inv"][slot].cpu().numpy()
        )
        assert torch.equal(decoded[slot], torch.from_numpy(expected.T.copy())), f"slot {slot} decodes differently"

    torch.manual_seed(0)
    for rows in (1, 6):
        x = torch.randn(rows, 5120, dtype=torch.bfloat16, device=device)
        route = torch.stack([torch.randperm(len(EXPERTS))[:6] for _ in range(rows)]).to(torch.int32).to(device)
        router = torch.rand(rows, 6, dtype=torch.float32, device=device)

        def moe(planes):
            return ops.custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2(
                x, route, router, planes["w13_weight"], planes["w2_weight"], planes["w13_weight_scale_inv"],
                planes["w2_weight_scale_inv"], lookup, planes["w13_fp8_channel"], planes["w2_fp8_channel"], True,
            ).cpu()

        two, four = moe(two_bit), moe(four_bit)
        assert torch.isfinite(two.float()).all()
        assert torch.equal(two, four), f"{rows} rows: max difference {(two.float() - four.float()).abs().max()}"
    print("q2 decode and MoE equal the MXFP4 operator on the refit weights")


if __name__ == "__main__":
    test_q2_decode_and_moe_match_mxfp4()
