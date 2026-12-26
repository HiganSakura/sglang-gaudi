"""Diagnostic taps inside the decode step (``SGLANG_HPU_DSV41_LAYER_TAP``): each stage layer writes the rows of its
sub-block outputs into one fixed buffer, and the first stage saves the buffer after the step
(``scheduler_pp_mixin._pp_dump_layer_tap``).  Matched row by row against the same request state decoded alone, the
first (layer, slot) that differs names the block whose result depends on the step's row count (511-513).

A prefill fills the same slots with its first ``ROWS`` rows; while ``<dir>/armed`` exists, every rank saves them after
the forward (``save_prefill``), to place a prefill difference between two builds in a layer and a block.

Slots: 0 attention output (after projection and reduce), 1 after the attention mHC post-mix, 2 the MoE input (after
the FFN pre-mix and norm), 3 the MoE output, 4 the layer output (after the FFN post-mix), 5 the attention input
(after the attention pre-mix and the input norm); per row inside a compressed layer's decode attention: 6 the query,
7 the selected indices, 8 the raw MLA output.  fp32, so indices are exact.
"""

from __future__ import annotations

import os

import torch

SLOTS = 9
ROWS = 8
WIDTH = 20480
BUF = None
START_LAYER = 0


def enabled() -> bool:
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_HPU_DSV41_LAYER_TAP.get())


def alloc(layers: int, start_layer: int, device) -> None:
    global BUF, START_LAYER
    if BUF is None:
        BUF = torch.zeros((layers, SLOTS, ROWS, WIDTH), dtype=torch.float32, device=device)
        START_LAYER = start_layer


def write(layer: int, slot: int, value: torch.Tensor) -> None:
    """Copy ``value``'s rows (any trailing shape, flattened, at most ``WIDTH`` wide) into the tap."""
    if BUF is None or value.numel() == 0:
        # An idle rank's forward under DP attention has no rows.
        return
    flat = value.reshape(value.shape[0], -1)
    rows, width = min(flat.shape[0], ROWS), min(flat.shape[1], WIDTH)
    BUF[layer - START_LAYER, slot, :rows, :width].copy_(flat[:rows, :width].to(BUF.dtype))


def write_row(layer: int, slot: int, row: int, value: torch.Tensor) -> None:
    """One step row's value (any shape, flattened, at most ``WIDTH`` wide) into row ``row`` of the slot."""
    if BUF is None or row >= ROWS:
        return
    flat = value.reshape(-1)
    width = min(flat.shape[0], WIDTH)
    BUF[layer - START_LAYER, slot, row, :width].copy_(flat[:width].to(BUF.dtype))


def save_prefill(input_ids: torch.Tensor) -> None:
    """After a prefill forward, with ``<dir>/armed`` present: this rank's tap and its input ids, to
    ``<dir>/prefill-<pid>.pt`` (overwritten by the rank's next prefill)."""
    from sglang.srt.environ import envs

    directory = envs.SGLANG_HPU_DSV41_LAYER_TAP.get()
    if BUF is None or not os.path.exists(os.path.join(directory, "armed")):
        return
    torch.hpu.synchronize()
    torch.save({"tap": BUF.cpu(), "input_ids": input_ids.cpu()}, os.path.join(directory, f"prefill-{os.getpid()}.pt"))
