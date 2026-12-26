#!/usr/bin/env python3
"""Does VisionSdpaAttention's query blocking change outputs on a Gaudi card, and what does it save?

    HABANA_VISIBLE_MODULES=7 PT_HPU_LAZY_MODE=0 /opt/habana-venv/bin/python devtools/hpu/vision_blocks_check.py [MODE]

MODE "compare" (default) checks that both paths give the same output; "blocked" or "whole" runs only that path in
this process and prints its peak, which then includes its own graphs' workspace and nothing compiled for the other.

Runs one packed image batch through the blocked path (_attend_packed) and the unblocked one (one _attend per image),
on the card, in BF16 at the Qwen3.8 vision tower's shape (16 heads of 72), and prints the largest output difference
and each path's peak device memory. Needs a card with no server on it.
"""

import sys

import torch

import habana_frameworks.torch  # noqa: F401  (registers the hpu device)
from sglang.srt.layers.attention import vision

HEADS = 16
HEAD_DIM = 72
# 640x480 (1200 patches), a 2880x1800 screenshot at the server's pixel cap (5760), and a small one (660).
LENGTHS = [1200, 5760, 660]


def peak_of(mode, att, q, k, v, cu):
    """Peak device memory of one path, run twice in a process that runs nothing else."""
    bounds = cu.tolist()
    torch.hpu.synchronize()
    base = torch.hpu.memory_allocated()
    torch.hpu.reset_peak_memory_stats()
    for _ in range(2):
        if mode == "blocked":
            att._attend_packed(q=q, k=k, v=v, cu_seqlens=cu)
        else:
            torch.cat([att._attend(q=q[:, :, s:e], k=k[:, :, s:e], v=v[:, :, s:e], attention_mask=None)
                       for s, e in zip(bounds[:-1], bounds[1:])], dim=2)
        torch.hpu.synchronize()
    return (torch.hpu.max_memory_allocated() - base) / 2**30


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    torch.manual_seed(0)
    device = torch.device("hpu")
    total = sum(LENGTHS)
    cu = torch.tensor([0] + torch.tensor(LENGTHS).cumsum(0).tolist(), dtype=torch.int32)
    q, k, v = (torch.randn(1, HEADS, total, HEAD_DIM, dtype=torch.bfloat16, device=device) for _ in range(3))
    for single in (False, True):
        att = vision.VisionSdpaAttention(
            head_dim=HEAD_DIM, num_heads=HEADS, num_kv_heads=HEADS, flatten_batch=True,
            softmax_in_single_precision=single,
        )
        if mode != "compare":
            print(f"{mode} softmax_in_single_precision={single}: peak {peak_of(mode, att, q, k, v, cu):.2f} GiB",
                  flush=True)
            continue
        bounds = cu.tolist()

        def whole_path():
            return torch.cat(
                [att._attend(q=q[:, :, s:e], k=k[:, :, s:e], v=v[:, :, s:e], attention_mask=None)
                 for s, e in zip(bounds[:-1], bounds[1:])],
                dim=2,
            )

        # Warm both paths first: a first call's peak is mostly graph compilation, not the attention.
        att._attend_packed(q=q, k=k, v=v, cu_seqlens=cu)
        whole_path()
        torch.hpu.synchronize()
        torch.hpu.reset_peak_memory_stats()
        base = torch.hpu.memory_allocated()
        blocked = att._attend_packed(q=q, k=k, v=v, cu_seqlens=cu)
        torch.hpu.synchronize()
        blocked_peak = torch.hpu.max_memory_allocated() - base
        torch.hpu.reset_peak_memory_stats()
        whole = whole_path()
        torch.hpu.synchronize()
        whole_peak = torch.hpu.max_memory_allocated() - base
        diff = (blocked.float() - whole.float()).abs()
        print(
            f"softmax_in_single_precision={single}: max |diff| {diff.max().item():.3e}, "
            f"mean |diff| {diff.mean().item():.3e}, |out| mean {whole.float().abs().mean().item():.3e}; "
            f"peak blocked {blocked_peak / 2**30:.2f} GiB vs whole {whole_peak / 2**30:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
