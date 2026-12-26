"""Direct-TPC row lists and local attention indices for V4.1 prefill.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_paged_attention.py``:
``_selected_attention_layout`` (17 lines) and ``_shared_prefix_attention_layout``
(14 lines).  See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Both functions convert a *selection* — which rows this query may attend to — into the
two things the attention kernel needs: a **row list** of physical cache rows, and
**local attention indices** pointing into that list with ``-1`` for everything
invalid.  The distinction matters because attention then addresses the row list, not the
cache, so **the same physical row may appear once and be shared by several queries** —
which is the whole reason prefill can reuse rows across the nested prefixes of an
ordered C1–C6 call.

Two invariants are implemented rather than assumed:

* **`-1` is preserved end to end.** Invalid window entries and invalid selections survive
  as ``-1`` in both the row list and the indices, so the kernel masks them instead of
  reading an unrelated row.  A clamp in the wrong place here silently attends to row 0.
* **the two layouts are not interchangeable.** ``_shared_prefix_attention_layout`` is
  only valid for the **non-ranking** bucket: valid selected column *i* must be logical row
  *i*, and consecutive positions make the last prefix contain every earlier query's rows.
  Ranking buckets have to use the general ``_selected_attention_layout``, because their
  selection order does not match position order.  That restriction is stated in the
  original and reproduced here.

``flash_prefill_mla`` from the same module is **not** ported: it calls
``sparse_prefill_mla``, which reaches a native Gaudi2 BMM op this tree does not have.
"""

from __future__ import annotations

import torch


def selected_attention_layout(physical, selected, window, swa_offsets, selected_offsets):
    """Build the direct-TPC row list and local attention indices.

    The row list contains each SWA row once, followed by token-major selected main rows.
    Attention indices point into this list and preserve ``-1`` for invalid
    windows/selections.
    """
    row_ids = torch.cat(
        (
            swa_offsets,
            physical.reshape(-1).clamp_min(0).to(torch.int32) + swa_offsets.numel(),
        ),
        0,
    ).reshape(1, -1).contiguous()
    offset = selected_offsets[: selected.numel()].reshape(selected.shape)
    attention_indices = torch.cat(
        (
            window,
            torch.where(selected >= 0, offset + swa_offsets.numel(), -1),
        ),
        -1,
    ).contiguous()
    return row_ids, attention_indices


def shared_prefix_attention_layout(physical, selected, window, swa_offsets):
    """Reuse decoded rows for the nested prefixes of an ordered C1-C6 call.

    Only the **non-ranking** bucket may use this layout: valid selected column *i* is
    logical row *i*, and consecutive positions make the last prefix contain every
    earlier query's rows.  Full/Reindex/Reuse still retain their own selection and state
    dependencies; **ranking buckets use the general layout.**
    """
    base = swa_offsets.numel()
    main = torch.where(
        selected[-1] >= 0, physical[-1].to(torch.int32) + base, -1
    )
    row_ids = torch.cat((swa_offsets, main)).reshape(1, -1).contiguous()
    indices = (
        torch.cat((window, torch.where(selected >= 0, selected + base, -1)), -1)
        .int()
        .contiguous()
    )
    lengths = (
        window.shape[-1] + (selected >= 0).sum(-1, dtype=torch.int32)
    ).contiguous()
    return row_ids, indices, lengths


def batch_physical_rows(rows: torch.Tensor, pages: torch.Tensor, ratio: int) -> torch.Tensor:
    """Resolve logical batch rows to physical cache rows, ``-1`` when unbacked.

    From ``deepseek_v41_batch_attention.py``.  A row is valid only when it is
    non-negative, inside the paged extent, **and** its page is non-zero — a page id of 0
    means unallocated, so a row that maps into page 0 must not be read.
    """
    width = 128 // ratio
    logical = rows.clamp_min(0)
    page = pages.gather(1, (logical // width).long().clamp_max(pages.shape[1] - 1))
    valid = (rows >= 0) & (logical < pages.shape[1] * width) & (page > 0)
    return torch.where(valid, page * width + logical.remainder(width), -1).int()
