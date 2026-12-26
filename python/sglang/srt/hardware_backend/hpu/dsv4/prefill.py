"""DeepSeek-V4.1 prefill workspaces for Gaudi.

These bind the paged/compressed state and the fused FP8 projections explicitly
so a single compiled recipe serves every layer owner of a prompt.
"""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import ops
from sglang.srt.hardware_backend.hpu.dsv4.math import pack_swa, unpack_fp4, unpack_swa


def prefill_output_projection(
    value: torch.Tensor,
    wo_a: torch.Tensor,
    scale_a: torch.Tensor,
    wo_b: torch.Tensor,
    scale_b: torch.Tensor,
) -> torch.Tensor:
    """wo_a roundtrip followed by the FP8 wo_b GEMM."""
    projected = ops.woa_fp8_roundtrip_wide(value, wo_a, scale_a)
    return ops.dense_fp8(projected, wo_b, scale_b)


def prefill_q_projection(
    value: torch.Tensor,
    weight: torch.Tensor,
    channel_scale: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    """FP8 Q projection with the BF16/RoPE epilogue in one recipe."""
    return ops.prefill_q_projection_rope(
        value, weight, channel_scale, positions, table
    ).reshape(value.shape[0], 32, 512)


# ``prefill_bmm_f32`` takes at most 2048 query rows (1Cat's operator bound); a longer chunk attends in query blocks.
PREFILL_BMM_ROWS = 2048


def sparse_prefill_mla(
    query: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Prefill sparse MLA as two matrix-engine BMMs over gathered rows (1Cat's ``sparse_prefill_mla``).

    The served ``sparse_attn`` TPC kernel walks every query's selected rows; at prefill widths it was ~6 ms a layer
    for a 128-row chunk, nearly all of the prefill attention (SERVING_PERFORMANCE.md 427).  Here each query's
    ``indices`` rows (window plus selected compressed rows, -1 for none) are gathered once and QK and PV run as
    ``prefill_bmm_f32`` BMMs with an FP32 softmax that carries the sink as one more logit, as 1Cat's prompt path
    does: 0.23 ms against 13.9 ms for 128 queries alone, 0.2% relative difference.
    """
    if query.shape[0] > PREFILL_BMM_ROWS:
        # Every query's attention is independent of the others, so the blocks give the same rows.
        return torch.cat(
            [
                sparse_prefill_mla(query[start : start + PREFILL_BMM_ROWS], cache,
                                   indices[start : start + PREFILL_BMM_ROWS], sink, scale)
                for start in range(0, query.shape[0], PREFILL_BMM_ROWS)
            ]
        )
    tokens, heads, width = query.shape
    columns, zero_row = indices.shape[1], cache.shape[0]
    padded = torch.cat((cache, cache.new_zeros((1, width))), 0)
    valid = (indices >= 0) & (indices < zero_row)
    rows = padded.index_select(0, torch.where(valid, indices, zero_row).long().flatten())
    rows = rows.reshape(tokens, columns, width).contiguous()
    scaled = (query.float() * scale).to(torch.bfloat16).contiguous()
    logits = ops.prefill_bmm_f32(scaled, rows, True).masked_fill(~valid[:, None, :], -torch.inf)
    logits = torch.cat((logits, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    probability = torch.softmax(logits, -1)[..., :columns].to(torch.bfloat16).contiguous()
    return ops.prefill_bmm_f32(probability, rows, False).to(torch.bfloat16)



def sparse_prefill_mla_split(
    query: torch.Tensor,
    window: torch.Tensor,
    window_indices: torch.Tensor,
    main: torch.Tensor,
    main_indices: torch.Tensor,
    sink: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """``sparse_prefill_mla`` gathering each query's window rows and selected compressed rows from their own sources.

    ``prefill_main_workspace`` copied the window and every decoded compressed row of the search bucket into one cache
    per layer, and ``sparse_prefill_mla`` copied that again to append a zero row: two context-sized copies per layer
    per chunk, ~0.5 GiB each at a 512k bucket (SERVING_PERFORMANCE.md 441).  A missing row (-1) gathers row 0 instead
    of a zero row; its logit is masked, so its weight is exactly 0.

    The two sources are one table for the layer (the window after the compressed rows), so each query's 640 rows are
    one gather in the old window-then-compressed order: gathering them separately and concatenating copied every
    2048-query block's 1.3 GB of rows a second time, 1.3 of its 6.0 ms (SERVING_PERFORMANCE.md 448).
    """
    valid = torch.cat(
        (
            (window_indices >= 0) & (window_indices < window.shape[0]),
            (main_indices >= 0) & (main_indices < main.shape[0]),
        ),
        -1,
    )
    indices = torch.cat((window_indices.long() + main.shape[0], main_indices.long()), -1)
    indices = torch.where(valid, indices, 0)
    source = torch.cat((main, window), 0)
    return torch.cat(
        [
            _sparse_prefill_mla_rows(
                query[first : first + PREFILL_BMM_ROWS], source, indices[first : first + PREFILL_BMM_ROWS],
                valid[first : first + PREFILL_BMM_ROWS], sink, scale,
            )
            for first in range(0, query.shape[0], PREFILL_BMM_ROWS)
        ]
    )


def _sparse_prefill_mla_rows(query, source, indices, valid, sink, scale) -> torch.Tensor:
    """One query block (at most ``PREFILL_BMM_ROWS``) of ``sparse_prefill_mla_split``."""
    tokens, heads, width = query.shape
    rows = source.index_select(0, indices.flatten()).reshape(tokens, -1, width)
    scaled = (query.float() * scale).to(torch.bfloat16).contiguous()
    logits = ops.prefill_bmm_f32(scaled, rows, True).masked_fill(~valid[:, None, :], -torch.inf)
    logits = torch.cat((logits, sink.reshape(1, heads, 1).expand(tokens, heads, 1)), -1)
    probability = torch.softmax(logits, -1)[..., : rows.shape[1]].to(torch.bfloat16).contiguous()
    return ops.prefill_bmm_f32(probability, rows, False).to(torch.bfloat16)


# The native paged decoder's row limit.
MAIN_DECODE_ROWS = 65536


def prefill_main_decoded(packed: torch.Tensor, table: torch.Tensor, logical: torch.Tensor, ratio: int) -> torch.Tensor:
    """Decode a compressed source's ``logical`` rows to bf16 with the native paged decoder."""
    if logical.numel() <= MAIN_DECODE_ROWS:
        return ops.prefill_main_decode(packed, table, logical, ratio)
    return torch.cat(
        [
            ops.prefill_main_decode(packed, table, logical[start : start + MAIN_DECODE_ROWS], ratio)
            for start in range(0, logical.numel(), MAIN_DECODE_ROWS)
        ],
        0,
    )


def prefill_main_workspace(
    main: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    selected: torch.Tensor,
):
    """Append the decoded compressed rows to the window workspace and offset this layer's selection into them."""
    offset = cache.shape[0]
    return (
        torch.cat((cache, main), 0),
        torch.cat(
            (indices, torch.where(selected >= 0, selected + offset, -1)), -1
        ).int(),
    )


def prefill_window_layout(positions: torch.Tensor, window_offsets: torch.Tensor, ring_rows: int) -> tuple:
    """The prompt window's ring rows for the prefix and each row's window indices.

    Both follow from the positions and the window alone, so every layer of a forward shares them
    (``Dsv41SharedState.prefill_window``; SERVING_PERFORMANCE.md 434).
    """
    window = window_offsets.numel()
    prefix_positions = positions[:1].to(torch.int32) - (window - 1) + window_offsets[:-1]
    local = (
        torch.arange(positions.numel(), device=positions.device, dtype=torch.int32).unsqueeze(-1)
        + window_offsets.unsqueeze(0)
    )
    logical = positions.unsqueeze(-1) - window + 1 + window_offsets.unsqueeze(0)
    return prefix_positions.remainder(ring_rows).long(), torch.where(logical >= 0, local, -1).int()


def prefill_swa_workspace(
    kv: torch.Tensor,
    positions: torch.Tensor,
    swa: torch.Tensor,
    window_offsets: torch.Tensor,
    decoded_swa: torch.Tensor,
    decoded_offset: int,
    window_layout: tuple,
    prefix_rows=None,
):
    """Build the prompt window and commit its unique ring tail.

    Read the prefix before updating the ring; both packed and decoded state keep
    the same last-row ownership.  With ``prefix_rows`` (the ``window - 1`` bf16 rows before the chunk, from the SWA
    row store) the prefix is not read from the ring at all.
    """
    window, ring_rows = window_offsets.numel(), swa.shape[0]
    prefix_ring, indices = window_layout
    if prefix_rows is not None:
        if prefix_rows.shape[0] != window - 1 or prefix_rows.dtype != kv.dtype:
            raise ValueError(
                f"prefix rows {tuple(prefix_rows.shape)} {prefix_rows.dtype} do not fit a {window}-token window of {kv.dtype}"
            )
        prefix = prefix_rows
    elif decoded_swa is not None:
        # The decoded ring is written beside the packed one, row for row, so it already holds this prefix decoded.
        prefix = decoded_swa.index_select(0, prefix_ring + decoded_offset)
    else:
        prefix = unpack_swa(swa.index_select(0, prefix_ring))
    cache = torch.cat((prefix, kv), 0)
    from sglang.srt.hardware_backend.hpu.dsv4 import capture

    if capture.prefill_padded():
        slots = positions.remainder(ring_rows).long()
        packed = pack_swa(kv)
        capture.commit_ring(swa, slots, packed)
        if decoded_swa is not None:
            # The same winners as the packed ring (``capture.ring_winners``), decoded once.
            winner_slots, winners = capture.ring_winners(slots, packed, ring_rows)
            decoded_swa.index_copy_(0, winner_slots + decoded_offset, unpack_swa(winners))
        return cache, indices
    tail = min(positions.numel(), ring_rows)
    tail_positions = positions[-tail:].remainder(ring_rows).long()
    packed_tail = pack_swa(kv[-tail:])
    swa.index_copy_(0, tail_positions, packed_tail)
    if decoded_swa is not None:
        decoded_swa.index_copy_(
            0, tail_positions + decoded_offset, unpack_swa(packed_tail)
        )
    return cache, indices
