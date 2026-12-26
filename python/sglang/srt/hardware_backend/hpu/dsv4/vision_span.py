"""Gather image encoder rows into the language embedding without host masking.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_vision.py`` (43 lines).
See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

The processor replaces each image with a fixed span of placeholder tokens.  The
embeddings to write into that span are the three special rows (start / newline / end)
plus one row per image token, and they have to be gathered into the placeholder
positions **without device boolean indexing** — a nonzero-plus-scatter would both
introduce a data-dependent shape and read a mask back to the host.

``image_span_indices`` therefore resolves the permutation from the *roles* list, which
is host data known at tokenisation time, and refuses when the image row count disagrees
with the placeholder span the processor declared.  ``assemble_image_span`` gathers with
that fixed index.  ``scatter_image_embeddings`` keeps the upstream placeholder mask
intact and returns ``NaN`` outside it, so **a placeholder that was never filled is
visibly wrong rather than silently zero** — which matters because zero is a plausible
embedding and NaN is not.
"""

from __future__ import annotations

import torch


def image_span_indices(
    roles, *, image, start: int, newline: int, end: int, image_rows: int
) -> list[int]:
    """Index ``[start, newline, end, *image]`` without device boolean indexing."""
    special = {start: 0, newline: 1, end: 2}
    result, count = [], 0
    for role in roles:
        if role == image:
            result.append(count + 3)
            count += 1
        elif role in special:
            result.append(special[role])
        else:
            raise ValueError("Unknown role in the frozen V4.1 image span")
    if count != image_rows:
        raise ValueError(
            "Image encoder rows do not match the processor's placeholder span"
        )
    return result


def assemble_image_span(features: torch.Tensor, special: torch.Tensor, indices) -> torch.Tensor:
    if special.shape != (3, features.shape[-1]):
        raise ValueError(
            "Image special embeddings do not match the language hidden size"
        )
    index = torch.tensor(indices, device="cpu", dtype=torch.int64).to(features.device)
    return torch.cat((special, features), dim=0).index_select(0, index)


def scatter_image_embeddings(output: torch.Tensor, is_embed) -> torch.Tensor:
    """Preserve upstream placeholder masks with a fixed-size index_copy."""
    if is_embed is None:
        return output
    mask = is_embed.detach().to(device="cpu", dtype=torch.bool)
    selected = mask.nonzero().flatten()
    if selected.numel() != output.shape[0]:
        raise ValueError("Image placeholder mask and encoded row count differ")
    if selected.numel() == mask.numel():
        return output
    scattered = output.new_full((mask.numel(), output.shape[-1]), float("nan"))
    scattered.index_copy_(0, selected.to(output.device), output)
    return scattered
