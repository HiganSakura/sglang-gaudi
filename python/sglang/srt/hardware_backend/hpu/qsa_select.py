"""Gaudi QSA decode selection: a row's top ``block_topk`` compressed blocks by indexer score and the token positions
they and the open group cover, in two TPC kernels (csrc/hpu/flashinfer_gaudi ``qsa_select_threshold`` /
``qsa_select_emit``) in place of torch.topk over the whole request table (a bitonic sort of every block of the table
width), ``expand_packed_qsa_block_indices`` and the position -> cache row lookup (~50 small integer nodes). The kernels read only a row's complete
groups, so their cost follows the request's length, not the table width; a row of at most ``block_topk`` groups keeps
all of them without a threshold.

The selected set equals torch.topk's except among exactly equal scores at the threshold (the kernel keeps the lowest
block ids). Rows come out grouped by block in index order, not by score; the attention reading them is order-free.
"""

from __future__ import annotations

import torch

RATIO = 4


def decode_scores(q: torch.Tensor, compressed_keys: torch.Tensor, page_table: torch.Tensor) -> torch.Tensor:
    """The indexer's block scores [B, pages * page size] F32, up to its positive scale (selection is all that reads
    them): sum over query heads of relu(q . k) against each compressed key of the row's pages. Columns past a row's
    complete groups hold whatever those cache rows hold; the selection never reads them."""
    batch, _, dim = q.shape
    page_size = compressed_keys.shape[1]
    keys = compressed_keys[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(batch, -1, dim)
    return torch.relu(torch.einsum("bhd,bnd->bnh", q.float(), keys.float())).sum(dim=-1)


def select_decode_slots(
    scores: torch.Tensor,
    compressed_lengths: torch.Tensor,
    logical_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_slot_table: torch.Tensor,
    *,
    block_topk: int,
) -> torch.Tensor:
    """[B, 4 * block_topk + 3] int32 KV cache rows (-1 none) of the kept blocks' tokens, then of the open group's;
    ``token_slot_table`` [B, T] is each row's position -> cache row map."""
    meta = torch.ops.custom_op.flashinfer_gaudi_qsa_select_threshold(scores, compressed_lengths, block_topk)
    return torch.ops.custom_op.flashinfer_gaudi_qsa_select_emit(
        scores, compressed_lengths, logical_positions, sequence_lengths, meta, token_slot_table, block_topk
    )
