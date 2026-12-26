"""Typed wrappers over the native Gaudi DeepSeek-V4.1 operators.

Every function forwards to a ``custom_op.custom_deepseek_v41_*`` operator
registered by the native extension (see
:mod:`sglang.srt.hardware_backend.hpu.native`).  Keeping the operators behind
named wrappers gives the attention backend one place to bind the argument
order and dtypes and makes the native surface greppable.
"""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.hpu import native


def _fn(name: str):
    return native.op(name)


def attention_norm(
    value: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """bf16 RMSNorm used at the attention/KV boundary."""
    return _fn("custom_deepseek_v41_attention_norm_bf16_gaudi2")(
        value.contiguous(), weight, float(epsilon)
    )



def prefill_main_decode(
    packed: torch.Tensor, table: torch.Tensor, logical: torch.Tensor, ratio: int
) -> torch.Tensor:
    """Decode compressed main-KV rows through the page table: ``[rows, 512]`` bf16 (at most 65536 rows)."""
    return _fn("custom_deepseek_v41_prefill_main_decode_gaudi2")(
        packed.contiguous(), table.contiguous(), logical.to(torch.int32).contiguous(), int(ratio)
    )

def kv_norm_rope(
    value: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    phase: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Fused bf16 KV RMSNorm + RoPE for a single decode token."""
    return _fn("custom_deepseek_v41_kv_norm_rope_bf16_gaudi2")(
        value.contiguous(),
        weight,
        positions.to(torch.int32).contiguous(),
        phase,
        float(epsilon),
    )


def q_norm_projection_rope(
    value: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    channel_scale: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Fused bf16/fp8 Q RMSNorm + projection + RoPE."""
    return _fn("custom_deepseek_v41_q_norm_projection_rope_gaudi2")(
        value.contiguous(),
        norm_weight,
        weight,
        channel_scale,
        positions.to(torch.int32).contiguous(),
        table,
        float(epsilon),
    )


def compressor_pair(
    kv_history: torch.Tensor,
    score_history: torch.Tensor,
    kv: torch.Tensor,
    score: torch.Tensor,
    position: torch.Tensor,
) -> torch.Tensor:
    """Softmax-pool a pair of tokens into the compressor history."""
    return _fn("custom_deepseek_v41_compressor_pair_bf16_gaudi2")(
        kv_history, score_history, kv, score, position
    )


def index_keys(
    cache: torch.Tensor,
    pages: torch.Tensor,
    rows: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Emit index keys for the compressed cache."""
    return _fn("custom_deepseek_v41_index_keys_gaudi2")(cache, pages, rows, int(ratio))




def index_reduce(dots: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """ReLU, per-head weight and head sum of [B<=64, 32, columns<=2048] BF16 index products: [B, columns] FP32."""
    return _fn("custom_deepseek_v41_index_reduce_gaudi2")(dots.contiguous(), weights.contiguous())

def prefill_index_reduce(
    product: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    rows: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """The prefill indexer's weighted head reduction of a [T, 32, columns] BF16 Q.K product: [T, columns] FP32."""
    return _fn("custom_deepseek_v41_prefill_index_reduce_gaudi2")(
        product.contiguous(), weights.contiguous(), positions.contiguous(), rows.contiguous(), int(ratio)
    )

def prefill_index_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    positions: torch.Tensor,
    rows: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Score compressed positions during prefill."""
    return _fn("custom_deepseek_v41_prefill_index_scores_gaudi2")(
        query, weights, keys, positions, rows, int(ratio)
    )


def woa_fp8_roundtrip(
    value: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_woa_fp8_roundtrip_gaudi2")(
        value.contiguous(), weight, channel_scale
    )


def woa_fp8_roundtrip_wide(
    value: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_woa_fp8_roundtrip_wide_gaudi2")(
        value.contiguous(), weight, channel_scale
    )


def dense_fp8(
    value: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_dense_fp8_gaudi2")(
        value.contiguous(), weight, channel_scale
    )


def prefill_q_projection_rope(
    value: torch.Tensor,
    weight: torch.Tensor,
    channel_scale: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_prefill_q_projection_rope_gaudi2")(
        value.contiguous(),
        weight,
        channel_scale,
        positions.to(torch.int32).contiguous(),
        table,
    )


def index_reduce_bf16(
    raw_scores: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """ReLU + per-head weight + BF16 shard-sum reduction of index scores."""
    return _fn("custom_deepseek_v41_index_reduce_bf16_gaudi2")(
        raw_scores, weights, positions, int(ratio)
    )


def index_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    positions: torch.Tensor,
    candidates: torch.Tensor,
    ratio: int,
    reindex: int,
    capacity: int,
):
    """Score compressed positions and blocks; returns (scores, block_scores)."""
    return _fn("custom_deepseek_v41_index_scores_gaudi2")(
        query,
        weights,
        cache,
        pages,
        positions,
        candidates,
        int(ratio),
        int(reindex),
        int(capacity),
    )


def index_threshold(
    scores: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
    reindex: int,
    blocks: int,
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_index_threshold_gaudi2")(
        scores, positions, int(ratio), int(reindex), int(blocks)
    )


def index_emit(
    scores: torch.Tensor,
    positions: torch.Tensor,
    candidates: torch.Tensor,
    metadata: torch.Tensor,
    ratio: int,
    reindex: int,
    blocks: int,
) -> torch.Tensor:
    return _fn("custom_deepseek_v41_index_emit_gaudi2")(
        scores, positions, candidates, metadata, int(ratio), int(reindex), int(blocks)
    )


def prefill_mla(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor,
    scale: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Sparse MLA prefill over selected latent-cache rows."""
    return _fn("custom_deepseek_v41_prefill_mla_mme_gaudi2")(
        q, cache, indices, sink, scale, lengths
    )


def mla_rows_op_name(rows: int) -> str:
    """The row-batched decode MLA operator for ``rows`` step rows (one op per 2..6 rows, 515).

    The name is built rather than looked up so the layout is checkable without a device: the operator set is a
    family, one member per row count, and a step asking for a width that was never built has to be visible here.
    """
    if not 2 <= rows <= 6:
        raise ValueError(f"the row-batched MLA operator exists for 2..6 rows, got {rows}")
    return f"custom_deepseek_v41_mla_mme_rows{rows}_gaudi2"


def mla_rows(
    queries, swas, mains, indices, lengths, swa_completions, main_completions,
    sink: torch.Tensor, scale: torch.Tensor, swa_offset: int, main_rows: int, prefix_rows: int,
) -> torch.Tensor:
    """Decode MLA for several step rows in one op, each row's caches read in place (515): ``[rows, heads, 512]``."""
    rows = len(queries)
    args = []
    for row in range(rows):
        args += [
            queries[row].contiguous(), swas[row], mains[row], indices[row].contiguous(), lengths[row].contiguous(),
            swa_completions[row].contiguous(), main_completions[row].contiguous(),
        ]
    return _fn(mla_rows_op_name(rows))(
        *args, sink, scale, int(swa_offset), int(main_rows), int(prefix_rows)
    )


def mla(
    q: torch.Tensor,
    swa: torch.Tensor,
    main: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor,
    scale: torch.Tensor,
    lengths: torch.Tensor,
    swa_completion: torch.Tensor,
    main_completion: torch.Tensor,
    swa_offset: int,
    main_rows: int,
    prefix_rows: int,
) -> torch.Tensor:
    """Decode MLA over the sliding-window and compressed caches."""
    return _fn("custom_deepseek_v41_mla_mme_gaudi2")(
        q,
        swa,
        main,
        indices,
        sink,
        scale,
        lengths,
        swa_completion,
        main_completion,
        int(swa_offset),
        int(main_rows),
        int(prefix_rows),
    )


def sparse_mla(
    query: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    sink: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Packed sparse MLA over a flat SWA+compressed workspace."""
    return _fn("custom_deepseek_v4_sparse_attn_bf16_gaudi2")(
        query.contiguous(), cache.contiguous(), indices.contiguous(), sink, scale
    )[0]


def prefill_bmm_f32(a: torch.Tensor, b: torch.Tensor, transpose_b: bool) -> torch.Tensor:
    """Batched BF16 matmul with an FP32 result (``b`` transposed when asked), on the matrix engine."""
    return _fn("custom_deepseek_v41_prefill_bmm_f32_gaudi2")(a, b, bool(transpose_b))


def swa_paged_decoded_write(
    swa: torch.Tensor,
    kv: torch.Tensor,
    positions: torch.Tensor,
    decoded_swa: torch.Tensor,
    decoded_offset: int,
):
    """Commit one decode token to the SWA ring and its decoded mirror."""
    return _fn("custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2")(
        swa,
        kv.contiguous(),
        positions.to(torch.int32).contiguous(),
        positions.to(torch.int32).contiguous(),
        decoded_swa,
        int(decoded_offset),
    )


def fp4_paged_decoded_write(
    main: torch.Tensor,
    index: torch.Tensor,
    latent: torch.Tensor,
    index_latent: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    decoded_main: torch.Tensor,
):
    """Pack the compressed row into both packed caches and the decoded mirror."""
    return _fn("custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2")(
        main,
        index,
        latent.contiguous(),
        index_latent.contiguous(),
        slots.to(torch.int32).contiguous(),
        rows.to(torch.int32).contiguous(),
        decoded_main,
    )


def prefix_layout(
    selected: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    ratio: int,
):
    """Map selected compressed rows onto the decoded prefix layout.

    Returns ``(row_ids, attention_indices, lengths)`` for the ratio-specific
    native prefix-layout operator.
    """
    if ratio == 1:
        operation = _fn("custom_deepseek_v41_prefix_layout_r1_i32_gaudi2")
    elif ratio == 2:
        operation = _fn("custom_deepseek_v41_prefix_layout_r2_i32_gaudi2")
    else:
        raise ValueError(f"V4.1 prefix layout requires ratio 1 or 2, got {ratio}")
    return operation(
        selected.contiguous(),
        positions.to(torch.int32).contiguous(),
        block_table,
    )
