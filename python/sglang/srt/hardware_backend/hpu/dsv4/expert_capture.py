"""Calibration capture for refitting the routed experts (``SGLANG_HPU_DSV41_EXPERT_CAPTURE``, a directory).

During a prefill, every MoE tile on DP rank 0 hands its gathered input rows (the expert input, after the FFN pre-mix
and norm; under expert parallelism every rank sees the same gathered rows, so one rank records every token) with the
rows' top-k global expert ids and routing weights. They accumulate on the host per layer and are written as
``layer{L:02d}_{part:05d}.pt`` (``hidden`` BF16 [T, 5120], ``ids`` I32 [T, k], ``weights`` F32 [T, k]) once a layer
holds ``FLUSH_ROWS`` rows, and at exit. A capture boot runs prefills only; the copies break the step graph.
"""

from __future__ import annotations

import atexit
import os
from typing import Optional

import torch

FLUSH_ROWS = 4096

_DIR: list = [None]
_PENDING: dict = {}
_PARTS: dict = {}


def directory() -> Optional[str]:
    """The capture directory on DP rank 0 when capture is on, else None."""
    if _DIR[0] is None:
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_parallel

        root = envs.SGLANG_HPU_DSV41_EXPERT_CAPTURE.get()
        _DIR[0] = (os.path.join(root, "rank0") if root and get_parallel().attn_dp_rank == 0 else "")
        if _DIR[0]:
            os.makedirs(_DIR[0], exist_ok=True)
            atexit.register(flush_all)
    return _DIR[0] or None


@torch.compiler.disable
def record(layer: int, hidden: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> None:
    """Keep one prefill tile's expert inputs and routing for ``layer``."""
    pending = _PENDING.setdefault(layer, [])
    pending.append((
        hidden.detach().to("cpu", torch.bfloat16),
        topk_ids.detach().to("cpu", torch.int32),
        topk_weights.detach().to("cpu", torch.float32),
    ))
    if sum(part[0].shape[0] for part in pending) >= FLUSH_ROWS:
        _flush(layer)


def _flush(layer: int) -> None:
    pending = _PENDING.pop(layer, [])
    if not pending:
        return
    part = _PARTS.get(layer, 0)
    _PARTS[layer] = part + 1
    torch.save(
        {
            "hidden": torch.cat([p[0] for p in pending]),
            "ids": torch.cat([p[1] for p in pending]),
            "weights": torch.cat([p[2] for p in pending]),
        },
        os.path.join(_DIR[0], f"layer{layer:02d}_{part:05d}.pt"),
    )


def flush_all() -> None:
    for layer in list(_PENDING):
        _flush(layer)
