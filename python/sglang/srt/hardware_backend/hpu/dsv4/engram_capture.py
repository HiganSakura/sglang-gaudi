"""Direct Engram input capture, prepared-plan keys and a trace switch.

Ported from 1Cat-vLLM-Gaudi ``deepseek_v41_replay.py`` (``capture_engram_inputs``,
``_native_input_precision_compatible``), ``deepseek_v41_trace.py`` (``enable``) and
``deepseek_v41_prefill_plan.py`` (``_key``).  The surrounding classes are not ported —
``StageReplay`` and the prepared-plan executor do not exist in this tree.

**`capture_engram_inputs` is the interesting one.** In the ordinary path it clones the
Engram inputs.  In the **direct** path it does something much stronger: it *refuses* to
copy, and instead proves that every input is an **ordered view of one complete C1 packet**.

* each input must be a contiguous `uint8` `[1, …, K]` view, on the same device, **sharing
  the first input's untyped storage**;
* each must begin exactly where the previous one ended (`storage_offset() == offset`);
* and **the storage must be exactly the total size** — `untyped_storage().nbytes() == offset`.

That last check is the one that matters: without it, an ordered run of views could cover
only a prefix of a larger allocation, and the native consumer would read uninitialised
bytes past the end of the captured region.  **The check is that the views tile the whole
allocation, not merely that they are ordered.**

`device_layer1` is a separate fixed-shape contract — BF16 `[1,12,256]` for layer 1 plus
packed U8 `[1,12,264]` for layer 14, same device, both contiguous — and it validates those
exact shapes rather than accepting whatever it is given, because the device producer is a
compiled graph with a fixed signature.

`native_input_precision_compatible` is a two-line predicate that encodes a real
constraint: **the native input path requires DSpark off, and requires `expert_n256` when
FP8 decode is on** — because without N256 experts the FP8 decode path has no layout the
native input graph can bind.
"""

from __future__ import annotations

import torch

_L1_SHAPE = (1, 12, 256)
_L14_SHAPE = (1, 12, 264)

_active = False


def enable(enabled) -> None:
    """Turn trace emission on or off process-wide."""
    global _active
    _active = bool(enabled)


def plan_key(value):
    """A hashable key for a prepared plan argument.

    Tensors are keyed by **identity of storage and layout** — `data_ptr`, shape, strides,
    dtype — not by value, so a plan is reused for the same buffers and invalidated when
    the buffers change.
    """
    if isinstance(value, torch.Tensor):
        return (
            "tensor",
            value.data_ptr(),
            tuple(value.shape),
            value.stride(),
            value.dtype,
        )
    return type(value), value


def native_input_precision_compatible(program) -> bool:
    """Whether this program's precision settings can bind the native input graph."""
    return not program.dspark and not (
        program.fp8_decode and not getattr(program, "expert_n256", False)
    )


def capture_engram_inputs(engram, *, direct: bool = False, device_layer1: bool = False):
    """Clone the Engram inputs, or prove they are views of one complete packet."""
    if not direct:
        return tuple(value.clone() for value in engram)
    if len(engram) != 2:
        raise ValueError("Direct Engram capture requires both layer inputs")
    if device_layer1:
        first, late = engram
        if (
            first.dtype != torch.bfloat16
            or tuple(first.shape) != _L1_SHAPE
            or not first.is_contiguous()
            or late.dtype != torch.uint8
            or tuple(late.shape) != _L14_SHAPE
            or not late.is_contiguous()
            or first.device != late.device
        ):
            raise ValueError(
                "Device Engram capture requires fixed BF16 layer-1 and packed U8 "
                "layer-14 inputs"
            )
        return tuple(engram)
    first = engram[0]
    offset = 0
    for value in engram:
        if (
            value.dtype != torch.uint8
            or value.ndim != 3
            or value.shape[0] != 1
            or not value.is_contiguous()
            or value.device != first.device
            or value.shape[-1] != first.shape[-1]
            or value.untyped_storage()._cdata != first.untyped_storage()._cdata
            or value.storage_offset() != offset
            or value.numel() == 0
        ):
            raise ValueError(
                "Direct Engram inputs must be ordered views of one complete C1 packet"
            )
        offset += value.numel()
    # The views must tile the whole allocation, not merely be ordered within it:
    # otherwise the consumer would read uninitialised bytes past the captured region.
    if first.untyped_storage().nbytes() != offset:
        raise ValueError("Direct Engram capture requires the complete packet allocation")
    return tuple(engram)
