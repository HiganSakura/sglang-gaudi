"""Decode batches padded to a fixed set of sizes on Gaudi.

Every graph of the decode step is compiled for static shapes and the Rust step replay keeps one program a shape, so an
unpadded batch compiles and records a new variant the first time each batch size appears (a ~10 s stall mid-serving,
measured). Padded to a bucket, the variants are few and can be built at boot. A padded row writes its KV at slot 0
and its GDN state at slot 0, the targets both allocators reserve for padding, and its output is dropped.
"""

from __future__ import annotations

import bisect
import dataclasses

import torch
import torch.nn.functional as F

# Decode batch sizes a step is padded to. Arbitrary: doublings up to 16, then steps that waste at most a third.
BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512)


def bucket(batch: int) -> int:
    index = bisect.bisect_left(BUCKETS, batch)
    if index == len(BUCKETS):
        raise ValueError(f"decode batch {batch} is above the largest bucket {BUCKETS[-1]}")
    return BUCKETS[index]


def _pad_rows(tensor, extra: int):
    if tensor is None:
        return None
    return F.pad(tensor, (0, 0) * (tensor.dim() - 1) + (0, extra))


def _pad_positions(positions, extra: int):
    """Positions grow along their last axis: [tokens], or [3, tokens] under multimodal RoPE."""
    if positions is None:
        return None
    return F.pad(positions, (0, extra))


def pad(forward_batch, input_ids, positions, input_embeds, *, attn_backend, size: int):
    """The batch, its inputs and the hybrid backend's metadata grown to ``size`` decode rows."""
    extra = size - forward_batch.batch_size
    attn_backend.full_attn_backend.pad_decode(size)
    linear = attn_backend.linear_attn_backend
    linear.forward_metadata = dataclasses.replace(
        linear.forward_metadata,
        mamba_cache_indices=F.pad(linear.forward_metadata.mamba_cache_indices, (0, extra)),
    )
    forward_batch = dataclasses.replace(
        forward_batch,
        batch_size=size,
        input_ids=_pad_rows(forward_batch.input_ids, extra),
        positions=_pad_positions(forward_batch.positions, extra),
        out_cache_loc=_pad_rows(forward_batch.out_cache_loc, extra),
    )
    return forward_batch, _pad_rows(input_ids, extra), _pad_positions(positions, extra), _pad_rows(input_embeds, extra)
