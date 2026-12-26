"""Token-count buckets of a Gaudi prefill forward (Qwen4), so its compiled graphs come from a small fixed set.

A prefill forward's token count is the batch's sum of new tokens, a different number almost every time; a graph
compiled for exactly that count is compiled again for the next one (1.3-1.5 s on Qwen4-35B-A3B, every request's last
chunk). The token-wise parts of a layer (hyper-connection mixes, projections, the MoE block) run on the forward's rows
padded with zero rows to the bucket that holds them; only the parts that read across a sequence (the GDN conv and
chunked rule, the QSA indexer and attention) take the real rows. Padded rows never reach a real one: every op on them
is row-wise.

Buckets: powers of two from 32 to 512, then multiples of 512 (at most 1.5x the real rows past 512, 2x below).
``warm_buckets`` lists the ones a server whose forwards hold at most ``max_tokens`` rows can use, for the boot warm-up.
"""

from __future__ import annotations

import msgspec
import torch
import torch.nn.functional as F

_SMALL = (32, 64, 128, 256, 512)
_STEP = 512


def bucket_rows(tokens: int) -> int:
    for rows in _SMALL:
        if tokens <= rows:
            return rows
    return -(-tokens // _STEP) * _STEP


def warm_buckets(max_tokens: int) -> list[int]:
    rows = [r for r in _SMALL if r < max_tokens] + list(range(_STEP * 2, bucket_rows(max_tokens) + 1, _STEP))
    return sorted(set(rows) | {bucket_rows(max_tokens)})


def pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """``x`` [n, ...] with zero rows appended up to ``rows``."""
    extra = rows - x.shape[0]
    if extra == 0:
        return x
    if extra < 0:
        raise ValueError(f"{x.shape[0]} rows do not fit a bucket of {rows}")
    return F.pad(x, (0, 0) * (x.dim() - 1) + (0, extra))


class PrefillRows(msgspec.Struct, frozen=True):
    """A prefill forward's real token count, its bucket, and the positions padded to the bucket (zeros past the end;
    multimodal RoPE positions [3, T] along T)."""

    tokens: int
    rows: int
    positions: torch.Tensor

    @classmethod
    def of(cls, positions: torch.Tensor) -> "PrefillRows":
        tokens = int(positions.shape[-1])
        rows = bucket_rows(tokens)
        return cls(tokens=tokens, rows=rows, positions=F.pad(positions, (0, rows - tokens)))
