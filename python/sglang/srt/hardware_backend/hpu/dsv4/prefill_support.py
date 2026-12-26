"""Bounded prefill helpers: decoder halo, position bank, pinned request metadata.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_decoder_halo.py`` (44 lines),
``deepseek_v41_inputs.py`` (47) and ``deepseek_v41_batch_input.py`` (17).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Three small pieces that all exist to keep per-step host work bounded, which is the
concern this tree has measured repeatedly (``STEP_LATENCY_NOTES.md`` 6.335: ~9.5 ms of a
51.9 ms step in in-tree host work).

**Decoder halo.** Each decoder layer has a causal local window, so a prompt block that
only needs global compressed KV can skip the decoder rows entirely — but only when the
block is complete and aligned, and never for the final short block, whose trailing local
caches would then be missing. ``decoder_halo_mode`` decides that **without consulting
device state or tensor data**, which is what makes it usable in a captured graph. The
``4096`` floor at 19 layers is an *operational* bound, not the mathematical one (2414):
two-rank real-weight continuation checks first became bitwise exact at 4096, and the
comment says to keep the larger value until the Reindex row dependency is characterised.
**That is a known imprecision recorded on purpose, not a derivation** — worth preserving
as a comment rather than silently tightening.

**Position bank.** A 1M-context position table is 4 MiB and never changes, so it lives on
the device once and requests take narrow views. Under 512 tokens the views are
pre-materialised to avoid even descriptor construction; above that, materialising them
would create ~6M Python/Tensor objects, so it narrows instead. **No position values cross
PCIe per token.**

**Request metadata.** ``fill_request_metadata`` writes into an existing pinned allocation
through numpy and relies on the caller's existing completion owner and nonblocking DMA —
no per-row Torch operations and no temporary device tensors.
"""

from __future__ import annotations

import torch

_DECODER_LAYERS = 19
_HALO_WINDOW = 128
_HALO_ALIGNMENT = 256
# The mathematical local-window bound at 19x128 is 2414 rows; two-rank real-weight
# continuation checks first become bitwise exact at 4096.  Keep the larger operational
# bound until the Reindex row dependency is fully characterised.
_HALO_OPERATIONAL_MIN = 4096
_PRECOMPUTED_VIEW_LIMIT = 512


def decoder_halo_rows(
    decoder_layers: int, window: int = 128, alignment: int = 256
) -> int:
    """Rows of decoder output that must be retained for a prompt block."""
    if decoder_layers < 1 or window < 1 or alignment < 1:
        raise ValueError("Decoder halo requires positive depth, window and alignment")
    required = window + (decoder_layers - 1) * (window - 1)
    if decoder_layers == _DECODER_LAYERS and window == _HALO_WINDOW:
        required = max(required, _HALO_OPERATIONAL_MIN)
    return ((required + alignment - 1) // alignment) * alignment


def decoder_halo_mode(
    start: int,
    count: int,
    prompt_tokens: int,
    *,
    eligible: bool,
    block_tokens: int = 8192,
) -> str:
    """Choose a request phase without consulting device state or tensor data.

    Returns ``"full"``, ``"final"`` or ``"prefix_only"``.
    """
    if not eligible:
        return "full"
    if start < 0 or count < 1 or prompt_tokens < start + count:
        raise ValueError("Decoder halo requires a bounded prompt chunk")
    retained = decoder_halo_rows(_DECODER_LAYERS)
    # Only a complete, aligned scheduler transaction can omit decoder rows.  The final
    # block may be short; if it contains fewer than the retained rows, execute the
    # preceding full block to rebuild its trailing local caches, while all earlier
    # complete blocks can still publish only global KV.
    if block_tokens <= retained or prompt_tokens <= block_tokens or start % block_tokens:
        return "full"
    tail = (prompt_tokens - 1) % block_tokens + 1
    final_start = prompt_tokens - tail
    if start == final_start and count == tail:
        return "final"
    if count != block_tokens or start + count > final_start:
        return "full"
    if tail < retained and start + count == final_start:
        return "full"
    return "prefix_only"


class PositionBank:
    """One immutable device position table, sliced per request."""

    def __init__(self, length: int, capacity: int, device):
        if not 1 <= capacity <= length <= 1_048_576:
            raise ValueError("V4.1 position bank requires capacity <= context <= 1048576")
        self.length, self.capacity = length, capacity
        self._values = torch.arange(length, dtype=torch.int32, device="cpu").to(device)
        # The bounded C1 profile reuses prepared Tensor objects to avoid even
        # descriptor construction in its steady-state loop.  Materializing that
        # dictionary for a 1M context would create roughly six million Python/Tensor
        # objects, so long-context mode keeps the immutable 4 MiB device table and
        # creates only the requested narrow view.
        self._views = (
            {
                (start, count): self._values[start : start + count]
                for count in range(1, capacity + 1)
                for start in range(length - count + 1)
            }
            if length <= _PRECOMPUTED_VIEW_LIMIT
            else None
        )

    def _view(self, start: int, count: int):
        if not 0 <= start <= self.length - count or not 1 <= count <= self.capacity:
            return None
        if self._views is not None:
            return self._views.get((start, count))
        return self._values.narrow(0, start, count)

    def copy_into(self, destination: torch.Tensor, start: int) -> None:
        if (
            destination.ndim != 1
            or destination.dtype != torch.int32
            or not destination.is_contiguous()
        ):
            raise ValueError("V4.1 positions require a contiguous int32 vector")
        source = self._view(start, destination.numel())
        if source is None or source.device != destination.device:
            raise ValueError(
                "V4.1 position range/device differs from its prepared bank"
            )
        # The runner admits one in-flight batch and completes its previous token
        # before reusing destination.  The source bank is never modified.
        destination.copy_(source)

    def view(self, start: int, count: int) -> torch.Tensor:
        value = self._view(start, count)
        if value is None:
            raise ValueError("V4.1 position range differs from its prepared bank")
        return value


def fill_request_metadata(host, requests, owners, *, input_ids=None) -> None:
    """Populate a pinned metadata buffer in place.

    This aliases the existing pinned allocation.  Its completion owner and subsequent
    nonblocking DMA are unchanged; no per-row Torch operations or temporary device
    tensors are needed to populate host metadata.
    """
    values = host.numpy()
    values[0].fill(0)
    values[1:].fill(-1)
    if input_ids is None:
        input_ids = (
            request.tokens[request.num_computed_tokens] for request in requests
        )
    rows = [
        (token, request.num_computed_tokens, owner.index)
        for token, request, owner in zip(input_ids, requests, owners, strict=True)
    ]
    if rows:
        values[:, : len(rows)] = tuple(zip(*rows))
