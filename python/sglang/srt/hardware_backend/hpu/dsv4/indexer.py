"""Fixed-shape native DeepSeek-V4.1 CSA2 index selection for Gaudi.

The paged metadata/custom-op boundary follows the reference V4.1 Gaudi
implementation.  Tensor shapes stay fixed while the native kernels derive the
useful work from ``positions``; padding outside the visible prefix is never
eligible.
"""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import ops
from sglang.srt.hardware_backend.hpu.dsv4.geometry import INDEX_MME_HOT_TOKENS


def mme_hot_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    decoded_keys: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Reproduce the checkpoint's two BF16 TP-shard sum boundaries on MME.

    ``decoded_keys`` follows the compressed row geometry, so ratio-2 Full
    layers execute half as many MME columns as ratio-1 layers while retaining
    the same token-valued visibility boundary in the native reducer.
    """
    raw_scores = torch.einsum("bhd,nd->bhn", query, decoded_keys).contiguous()
    return ops.index_reduce_bf16(raw_scores, weights, positions, ratio)


def runtime_index_select(
    query: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    positions: torch.Tensor,
    candidates: torch.Tensor,
    *,
    ratio: int,
    capacity: int,
    reindex: bool = False,
    publish_candidates: bool = False,
    decoded_hot: torch.Tensor = None,
    ordered_candidates: bool = False,
    completion: torch.Tensor = None,
):
    """Return ordered top-512 rows and, for a Full layer, top-2048 blocks.

    ``completion`` is the compressor's completion token for this step's in-place write of the query's own index
    row.  ``index_scores`` reads the paged index cache with no edge to that write, and a four-row step scored the
    newest row stale - the row the step had just written was missing from the selection, one older row stood in
    for it, and the request diverged hundreds of steps later (SERVING_PERFORMANCE.md 518).  The positions the
    kernels read are made to depend on the completion, which orders the scores after the write.
    """
    if completion is not None:
        # A comparison against a value the completion never takes: a dependency no compiler pass can fold.
        positions = positions + (completion.reshape(-1)[:1].to(torch.int32) == -2147483647).to(positions.dtype)
    if ratio not in (1, 2) or capacity < 512 or capacity > 1048576 or capacity % 64:
        raise ValueError(
            "Runtime indexer requires ratio 1/2 and a bounded aligned capacity"
        )
    if reindex and publish_candidates:
        raise ValueError("A candidate consumer cannot publish a new candidate pool")
    columns = 16384 if reindex else capacity
    if decoded_hot is None:
        scores, block_scores = ops.index_scores(
            query,
            weights,
            cache,
            pages,
            positions,
            candidates,
            ratio,
            int(reindex),
            columns,
        )
    else:
        if query.shape[0] != 1 or pages.ndim != 1:
            raise ValueError(
                "Decoded index hot mirror belongs to one request; batch decode "
                "requires paged state"
            )
        hot_rows = INDEX_MME_HOT_TOKENS // ratio
        if (
            decoded_hot.dtype != torch.bfloat16
            or decoded_hot.ndim != 2
            or decoded_hot.shape != (hot_rows, 128)
        ):
            raise ValueError(
                "MME index hot cache requires the fixed ratio-aware BF16 geometry"
            )
        scores = mme_hot_scores(query, weights, decoded_hot, positions, ratio)
        # Below 16K every visible block survives the candidate publication.
        block_scores = torch.empty(
            (query.shape[0], hot_rows // 8), dtype=torch.float32, device=query.device
        )
    # The decoded hot bucket is a causal prefix shorter than 16K rows, so a
    # Reindex owner can select the same logical rows directly.
    select_reindex = int(reindex and decoded_hot is None)
    stats = ops.index_threshold(scores, positions, ratio, select_reindex, 0)
    selected = ops.index_emit(
        scores, positions, candidates, stats, ratio, select_reindex, 0
    )
    if select_reindex and not ordered_candidates:
        selected = torch.where(selected >= 0, selected, 2147483647).sort(-1).values
        selected = torch.where(selected < 2147483647, selected, -1)
    blocks = None
    if publish_candidates and decoded_hot is None:
        stats = ops.index_threshold(block_scores, positions, ratio, 0, 1)
        blocks = ops.index_emit(block_scores, positions, candidates, stats, ratio, 0, 1)
    return selected, blocks
