"""Workarounds for Synapse builds that the stock PyTorch plugin trips over.

1Cat's custom ``libSynapse.so`` (the one its native replay and TP2 bridge link
against) fails ``synGraphCompile`` with "Invalid Node Params" on a dim-0 concat
once any inner-axis concat has compiled in the process; ``stack(dim=0)`` fails
the same way (SERVING_PERFORMANCE.md 387).  Writing each part into a narrowed
slice of one preallocated output is exact on that build, so with
``SGLANG_HPU_CAT_AS_SLICE_WRITES`` the HPU kernels of ``aten::cat`` and
``aten::stack`` are replaced by that.
"""

from __future__ import annotations

import logging
from typing import List

import torch

logger = logging.getLogger(__name__)

_library = None


def _cat_by_slices(tensors: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
    # Legacy cat semantics: 1-D empty tensors are skipped whatever the rank.
    parts = [t for t in tensors if not (t.dim() == 1 and t.numel() == 0)]
    if not parts:
        return tensors[0].new_empty((0,))
    ref = parts[0]
    dim = dim % ref.dim()
    dtype = ref.dtype
    for part in parts[1:]:
        dtype = torch.promote_types(dtype, part.dtype)
    shape = list(ref.shape)
    shape[dim] = sum(part.shape[dim] for part in parts)
    out = torch.empty(shape, dtype=dtype, device=ref.device)
    offset = 0
    for part in parts:
        size = part.shape[dim]
        out.narrow(dim, offset, size).copy_(part)
        offset += size
    return out


def _stack_by_slices(tensors: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
    dim = dim % (tensors[0].dim() + 1)
    return _cat_by_slices([t.unsqueeze(dim) for t in tensors], dim)


def maybe_install_cat_workaround() -> None:
    global _library
    from sglang.srt.environ import envs

    if _library is not None or not envs.SGLANG_HPU_CAT_AS_SLICE_WRITES.get():
        return
    _library = torch.library.Library("aten", "IMPL")
    _library.impl("cat", _cat_by_slices, "HPU")
    _library.impl("stack", _stack_by_slices, "HPU")
    logger.info("HPU aten::cat/stack run as slice writes (SGLANG_HPU_CAT_AS_SLICE_WRITES)")
