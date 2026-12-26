"""FP8 routed experts on Gaudi2 in the in-place layout: decode reads each routed expert by id (csrc/hpu/flashinfer_gaudi
moe_fp8_gemv, no gathered copy); prefill runs only the routed (token, expert) pairs as grouped FP8 GEMMs.

Decode is four nodes a layer: x's row quantization (the graph compiler's), the gate/up GEMV, moe_fp8_act (split
sum, SiLU * up, activation quantization, router weight folded into its scale), the down GEMV, plus the sum of the
down GEMV's splits and routes.

Prefill (:func:`grouped_experts_fp8`) sorts the routes by expert into blocks and gathers each block's expert: at
Qwen4-35B-A3B's shape on one card (devtools/hpu/moe_fp8_probe.py inplace, 4 chained layers) 2048 tokens 1.9 ms a
layer against 15.4 for the all-experts GEMMs it replaced (every token through all 256 experts), 8192 tokens 4.6 ms.

Layout: w13 [E, H, 2I] (expert-major, natural lanes; the gate/up kernel's output comes in sigma order, see the kernel
header, and s13k is s13 in that order); w2 [E * H / 1024, I, 1024] in blocks of 1024 outputs with lanes stored in
sigma's inverse, so the down kernel's output is natural. Both GEMVs are the expert-major kernel; w13 used to be
hidden-major [H, E, 2I] (the all-experts GEMM's [H, E * 2I]), which the kmajor kernel read at the same speed
(1 / 8 / 16 tokens 13.4 / 75.3 / 143.3 us against 12.6 / 75.0 / 143.5, outputs bit-identical).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu.moe_bf16 import GATHER_MAX_TOKENS, _quantize_rows

# K splits of the in-place kernels: 8 routes x 3 splits fill Gaudi2's 24 TPCs at one token (two left 8 idle).
INPLACE_SPLITS = 3
# The kernel's N block: w2's rows are stored in blocks of this many outputs.
INPLACE_BLOCK = 1024


def lane_permutation(n: int, *, inverse: bool = False, device=None) -> torch.Tensor:
    """moe_fp8_gemv's lane order (kernels/moe_fp8_gemv_gaudi2.h): in each 256-wide block, output position 64 q + l
    holds weight lane 4 l + q (sigma); ``inverse`` maps 4 l + q to 64 q + l."""
    o = torch.arange(n, device=device)
    base, r = o - o % 256, o % 256
    return base + ((r % 4) * 64 + r // 4 if inverse else 4 * (r % 64) + r // 64)


def to_inplace_layout(w13, s13, w2, s2):
    """Checkpoint layout (w13 [E, 2I, H], w2 [E, H, I], FP32 scales [E, 2I] / [E, H]) -> the in-place kernels'.

    w13e [E, H, 2I] (:func:`to_expert_major_w13`): natural lanes, so the gate/up kernel's output comes in sigma order;
    s13k is s13 in that order.
    w2b [E * H / 1024, I, 1024]: each expert's H in blocks of 1024 (a kernel point streams one block), lanes stored in
    sigma's inverse so the down kernel's output is natural; its kernel scales are s2 as [E * H / 1024, 1024] and the
    prefill GEMM's (stored lane order) s2b. Returns (w13e, s13k, w2b, s2b)."""
    experts, hidden, inter = w2.shape
    lanes = hidden // INPLACE_BLOCK
    w13e = to_expert_major_w13(w13)
    s13k = s13[:, lane_permutation(2 * inter, device=s13.device)].contiguous()
    stored = lane_permutation(hidden, inverse=True, device=w2.device)
    w2b = (
        w2.view(torch.uint8)[:, stored, :]
        .reshape(experts, lanes, INPLACE_BLOCK, inter)
        .transpose(2, 3)
        .contiguous()
        .reshape(experts * lanes, inter, INPLACE_BLOCK)
        .view(w2.dtype)
    )
    s2b = s2[:, stored].reshape(experts * lanes, INPLACE_BLOCK).contiguous()
    return w13e, s13k, w2b, s2b


def inplace_experts_fp8(x, w13e, w2b, topk_ids, topk_weights, *, s13, s13k, s2, s2b):
    """:func:`routed_experts` for weights in :func:`to_inplace_layout`: decode-sized batches through the in-place
    kernels, larger ones through the grouped GEMMs (:func:`grouped_experts_fp8`)."""
    tokens = x.shape[0]
    if tokens == 0:
        return x
    if tokens <= GATHER_MAX_TOKENS:
        return _inplace_decode(x, w13e, w2b, topk_ids, topk_weights, s13k=s13k, s2=s2)
    return grouped_experts_fp8(x, w13e, w2b, topk_ids, topk_weights, s13=s13, s2b=s2b)


def _inplace_decode(x, w13e, w2b, topk_ids, topk_weights, *, s13k, s2):
    """Each routed expert read in place by id (csrc/hpu/flashinfer_gaudi moe_fp8_gemv); FP8 activations per row
    as the gathered form, FP32 accumulation without its BF16 rounding of the raw products."""
    tokens, top_k = topk_ids.shape
    hidden = x.shape[-1]
    routes = topk_ids.reshape(-1).int()
    xq, xs = _quantize_rows(x)
    h = torch.ops.custom_op.flashinfer_gaudi_moe_fp8_gemv_emajor(xq, xs.reshape(-1), w13e, s13k, routes, INPLACE_SPLITS)
    aq, a_scale = torch.ops.custom_op.flashinfer_gaudi_moe_fp8_act(h, topk_weights.reshape(-1).float())
    out = torch.ops.custom_op.flashinfer_gaudi_moe_fp8_gemv_emajor(aq, a_scale, w2b, s2, routes, INPLACE_SPLITS)
    # Router weights are already in: sum the splits and the routes.
    return out.reshape(INPLACE_SPLITS, tokens, top_k, hidden).sum((0, 2)).to(x.dtype)


def to_expert_major_w13(w13: torch.Tensor) -> torch.Tensor:
    """Checkpoint w13 [E, 2I, H] -> [E, H, 2I] (natural lanes): moe_fp8_gemv_emajor reads it in place for decode (N in
    one block of 2I), and each expert is one contiguous [H, 2I] slab the grouped prefill gathers."""
    return w13.view(torch.uint8).transpose(1, 2).contiguous().view(w13.dtype)


# Rows of a grouped-prefill block: each expert's routes padded to a multiple of this. Smaller wastes fewer padded rows
# (Qwen4-35B-A3B averages 64 routes an expert at 2048 tokens) but makes more, smaller GEMMs: measured (4 chained
# layers) 256 tokens 0.84 / 0.98 ms at 32 / 64, 2048 tokens 2.04 / 1.85 / 2.16 at 32 / 64 / 128, 8192 tokens 5.07 /
# 4.64 at 64 / 128, 16384 tokens 9.52 / 8.14.
def grouped_block(routes: int) -> int:
    # Wider blocks for longer chunks: fewer gathered expert slabs (AOT probe, 4096 tokens: 64 -> 128 rows 4.58 ->
    # 4.45 ms; 8192 tokens: 128 -> 256 rows 6.93 -> 6.66 ms).
    return 32 if routes <= 4096 else 64 if routes <= 16384 else 128 if routes <= 32768 else 256
# Blocks a grouped GEMM takes at once: 512 x 2 MB of gathered gate/up weights (see grouped_experts_fp8).
GROUPED_MAX_BLOCKS = 512


def grouped_experts_fp8(x, w13e, w2b, topk_ids, topk_weights, *, s13, s2b, block: int = 0):
    """Prefill experts for the routed (token, expert) pairs only: the T * top_k routes sorted by expert, each expert's
    padded to blocks of ``block`` rows, one FP8 batched GEMM a projection over the blocks with each block's expert
    gathered. Every shape is a function of T alone (the block count is bounded by routes / block + experts), and
    nothing is read back to the host, so it compiles once a token count.

    x [T, H] BF16; w13e [E, H, 2I] (:func:`to_expert_major_w13`); w2b [E * H / 1024, I, 1024] (:func:`to_inplace_layout`,
    stored lane order); s13 [E, 2I] natural order; s2b [E * H / 1024, 1024] stored order."""
    tokens, hidden = x.shape
    experts, _, gate_up = w13e.shape
    inter = gate_up // 2
    top_k = topk_ids.shape[1]
    lanes = w2b.shape[0] // experts
    routes = tokens * top_k
    block = block or grouped_block(routes)
    blocks = routes // block + experts
    rows = blocks * block
    device = x.device

    flat = topk_ids.reshape(-1).long()
    sorted_experts, order = torch.sort(flat, stable=True)
    counts = torch.zeros(experts, dtype=torch.long, device=device).scatter_add_(0, flat, torch.ones_like(flat))
    block_counts = (counts + block - 1) // block
    block_ends = torch.cumsum(block_counts, 0)
    # Each sorted route's padded row: its expert's first padded row plus its rank among that expert's routes.
    padded_start = (block_ends - block_counts) * block
    route_start = torch.cumsum(counts, 0) - counts
    rank = torch.arange(routes, device=device) - route_start.index_select(0, sorted_experts)
    padded_row = padded_start.index_select(0, sorted_experts) + rank  # [routes] in sorted order
    # Padded row of each route in token order (token * top_k + k).
    route_row = torch.empty_like(padded_row).scatter_(0, order, padded_row)
    # Source token of every padded row (tokens: the zero row) and each block's expert (blocks past the last real
    # one take expert 0; their rows are zero and never read back).
    source = torch.full((rows,), tokens, dtype=torch.long, device=device).scatter_(0, padded_row, order // top_k)
    block_ids = torch.arange(blocks, device=device)
    block_expert = (block_ends.unsqueeze(0) <= block_ids.unsqueeze(1)).sum(1).clamp_max(experts - 1)

    xq, xs = _quantize_rows(x)
    xq = torch.cat([xq, xq.new_zeros((1, hidden))]).index_select(0, source).view(blocks, block, hidden)
    xs = torch.cat([xs, xs.new_zeros((1, 1))]).index_select(0, source).view(blocks, block, 1)
    outs = []
    # Gaudi2's batched FP8 GEMM returns wrong products once an operand passes 2 GiB (measured: [nb, 2048, 1024]
    # E4M3 weights wrong from nb = 1025, right up to 1024), so the blocks go in groups whose gathered weights stay
    # well under it; a group also bounds the gathered copy's memory.
    for first in range(0, blocks, GROUPED_MAX_BLOCKS):
        ids = block_expert[first : first + GROUPED_MAX_BLOCKS]
        count = ids.shape[0]
        h = torch.ops.hpu.fp8_gemm_v2(
            xq[first : first + count], False, w13e.index_select(0, ids), False, None, torch.bfloat16
        )
        h = h.float() * xs[first : first + count] * s13.index_select(0, ids).unsqueeze(1)
        gate, up = h.chunk(2, dim=-1)
        activated = (F.silu(gate) * up).to(x.dtype).reshape(count * block, inter)
        aq, a_scale = _quantize_rows(activated)
        lane_rows = (ids.unsqueeze(1) * lanes + torch.arange(lanes, device=device)).reshape(-1)
        w2g = w2b.index_select(0, lane_rows).view(count, lanes, inter, INPLACE_BLOCK)
        # [count, 1, block, I] x [count, lanes, I, 1024]: the activations broadcast over the lanes.
        out = torch.ops.hpu.fp8_gemm_v2(aq.view(count, 1, block, inter), False, w2g, False, None, torch.bfloat16)
        out = out.float() * a_scale.view(count, 1, block, 1)
        out = out * s2b.index_select(0, lane_rows).view(count, lanes, 1, -1)
        outs.append(out.transpose(1, 2).reshape(count * block, hidden))
    out = outs[0] if len(outs) == 1 else torch.cat(outs)
    # [rows, H] in stored lane order, then each token's routes gathered back and summed by router weight.
    out = out.index_select(0, route_row).view(tokens, top_k, hidden)
    out = (out * topk_weights.float().unsqueeze(-1)).sum(1)
    out = out.reshape(tokens, hidden // 256, 64, 4).transpose(-1, -2)
    return out.reshape(tokens, hidden).to(x.dtype)
