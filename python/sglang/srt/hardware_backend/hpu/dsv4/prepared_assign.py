"""Assign a prepared rank shard onto a model's parameters.

`prepared_assignment.py` decides where each tensor goes and `prepared_loader.py` knows how to convert the expert
projections; this module does the copying.  It is deliberately small and takes the model by duck type - any object
whose parameters are reachable by dotted path under ``model`` - so the walking and assignment logic can be tested
against a toy module instead of a 311 GB checkpoint.

The property that matters is that assignment is **exact and total**: every planned tensor must find its parameter,
every parameter that a plan claims must receive something, and a shape disagreement must raise rather than be
broadcast.  A loader that silently skips is the failure this whole stack of modules exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assignment import Assignment, plan


class AssignmentError(ValueError):
    """A planned tensor could not be placed, or a parameter was left unclaimed."""


class ShardLike(Protocol):
    """The part of ``PreparedRank`` this module needs: a header and a name->array read."""

    def __call__(self, name: str) -> np.ndarray: ...


@dataclass
class AssignmentReport:
    assigned: int
    skipped_experts: int
    destinations: set[str]
    shared: int = 0

    def describe(self) -> str:
        return (
            f"assigned {self.assigned} tensors onto {len(self.destinations)} destinations, "
            f"deferred {self.skipped_experts} expert tensors, skipped {self.shared} shared"
        )


def _lookup(root: Any, dotted: str) -> Any:
    """Resolve ``model.layers.3.attn.wo_a_weight`` against ``root``.

    ``root`` is the model, and the plan's destinations all begin with ``model.``, so that segment is dropped.  A
    missing attribute raises rather than returning ``None``: a silently absent parameter is the failure this
    module is for.
    """
    parts = dotted.split(".")
    if parts and parts[0] == "model":
        parts = parts[1:]
    node = root
    for part in parts:
        if not hasattr(node, part):
            raise AssignmentError(
                f"{dotted}: {type(node).__name__} has no attribute {part!r}"
            )
        node = getattr(node, part)
    return node


def assign(
    model: Any,
    header: Iterable[str],
    read: Callable[[str], np.ndarray],
    *,
    dequantize: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    decode_scale: Callable[[np.ndarray], np.ndarray] | None = None,
    dry_run: bool = False,
    assign_experts: bool = False,
    shared_segments: frozenset[str] | set[str] = frozenset(),
) -> AssignmentReport:
    """Copy every planned tensor from a shard onto ``model``.

    ``read`` returns one prepared tensor as a numpy array.  ``dequantize`` combines an FP8 weight with its scale;
    when it is ``None`` the weight is assigned as-is, which is what a model that keeps FP8 parameters needs.
    ``decode_scale`` turns a *scale* plane's E8M0 bytes into the float32 powers of two the parameters hold, and is
    applied only to a destination that is a scale (``_is_scale_destination``).

    Expert tensors are counted and deferred rather than assigned: they are stacked per expert by
    ``prepared_loader.stack_experts`` and land on a fused parameter, which is a different operation from the
    per-tensor copy here.  Deferring them explicitly, and reporting the count, is better than a silent skip.
    """
    assignments = plan(list(header))
    # A draft (nextn/MTP) model shares the target's embedding and head, so those attributes are None on it: the destination
    # exists in the checkpoint's plan but has no parameter here to receive it.  Skipping by *destination segment* is the only
    # place this can be decided, because the plan builds ``model.embed_tokens.weight`` as a destination from a different source
    # name, so filtering the sources selects nothing (SERVING_PERFORMANCE.md 648).
    if shared_segments:
        before = len(assignments)
        assignments = [
            item
            for item in assignments
            if not (set(item.destination.split(".")) & set(shared_segments))
        ]
        skipped = before - len(assignments)
    else:
        skipped = 0
    by_dest: dict[str, list[Assignment]] = {}
    for item in assignments:
        by_dest.setdefault(item.destination, []).append(item)

    assigned = 0
    deferred = 0
    destinations: set[str] = set()

    for destination, group in by_dest.items():
        transforms = {g.transform for g in group}
        if transforms == {"n128_stack"} and not assign_experts:
            # Deferred by default.  Since §182 the plan gives each expert source its own destination -
            # w13_weight, w13_weight_scale, w2_weight, w2_weight_scale - so a group is one source and the
            # ordinary copy below applies; a caller that has the fused parameters asks for it explicitly.
            deferred += len(group)
            continue

        if transforms == {"wqkv_q", "wqkv_kv"}:
            # Fused wqkv_a: q rows then kv rows, per _fuse_deepseek_v4_wqkv_a_pair.
            if len(group) != 2:
                raise AssignmentError(
                    f"{destination}: expected the q and kv sources, got {len(group)}"
                )
            by_part = {g.transform: read(g.source) for g in group}
            value = np.concatenate([by_part["wqkv_q"], by_part["wqkv_kv"]], axis=0)
            target = _lookup(model, destination)
            shape = tuple(getattr(target, "shape", ()))
            if tuple(value.shape) != shape:
                raise AssignmentError(
                    f"{destination}: prepared {tuple(value.shape)} but the parameter is {shape}"
                )
            if not dry_run:
                _store(target, value, scale_decoder=_scale_decoder_for(destination, decode_scale))
            assigned += 2
            destinations.add(destination)
            continue

        if transforms == {"gate_up_w1", "gate_up_w3"}:
            # A fused ``gate_up_proj`` holds w1 then w3 along axis 0.  Two sources, one parameter, so the
            # ordinary one-source path cannot express it; the scale plane concatenates the same way.
            if len(group) != 2:
                raise AssignmentError(
                    f"{destination}: expected the w1 and w3 sources, got {len(group)}"
                )
            by_part = {g.transform: read(g.source) for g in group}
            value = np.concatenate(
                [by_part["gate_up_w1"], by_part["gate_up_w3"]], axis=0
            )
            target = _lookup(model, destination)
            shape = tuple(getattr(target, "shape", ()))
            if tuple(value.shape) != shape:
                raise AssignmentError(
                    f"{destination}: prepared {tuple(value.shape)} but the parameter is {shape}"
                )
            if not dry_run:
                _store(target, value, scale_decoder=_scale_decoder_for(destination, decode_scale))
            assigned += 2
            destinations.add(destination)
            continue

        target = _lookup(model, destination)
        shape = tuple(getattr(target, "shape", ()))
        if not shape:
            raise AssignmentError(f"{destination}: target has no shape")

        if transforms == {"fp8_dequant"}:
            weight = next((g for g in group if g.source.endswith(".weight")), None)
            scale = next((g for g in group if g.source.endswith(".scale")), None)
            if weight is None:
                raise AssignmentError(f"{destination}: fp8 destination with no weight in {group}")
            if scale is None:
                raise AssignmentError(f"{destination}: fp8 destination with no scale in {group}")
            if dequantize is None:
                raise AssignmentError(
                    f"{destination}: needs dequantisation but no dequantize function was given"
                )
            value = dequantize(read(weight.source), read(scale.source))
            expected = 2
        else:
            if len(group) != 1:
                raise AssignmentError(f"{destination}: {len(group)} sources but not an fp8 pair")
            value = read(group[0].source)
            expected = 1

        if tuple(value.shape) != shape:
            raise AssignmentError(
                f"{destination}: prepared {tuple(value.shape)} but the parameter is {shape}"
            )

        if not dry_run:
            _store(
                target,
                value,
                scale_decoder=decode_scale
                if decode_scale is not None and _is_scale_destination(destination)
                else None,
            )
        assigned += expected
        destinations.add(destination)

    return AssignmentReport(
        assigned=assigned, skipped_experts=deferred, destinations=destinations, shared=skipped
    )


def _as_target_dtype(value: np.ndarray, dtype, torch):
    """Reinterpret a tensor that was read as raw bits, and convert one that was not.

    numpy has neither bfloat16 nor an 8-bit float, so ``prepared_load.DTYPES`` reads those
    shards as ``"<i2"`` and ``"u1"``: the *bit patterns*, not the values.  ``tensor.to(dtype)``
    then rewrites the number instead of reinterpreting it - 1.0 in bf16 is the int16 16256, so a
    numeric cast turns every bf16 weight into a large integer.  That is not a rounding
    difference: a prepared load wrote ``absmax=20480`` over an embedding whose real ``absmax``
    is 3.22, and the model served noise from it.

    An item-size match *is* the bitcast.  The two shapes of it that occur here are int16 ->
    bfloat16 and uint8 -> an 8-bit float; anything else is a genuine conversion and keeps
    ``.to()``.  The int16 scale planes are already int16 when they arrive and their targets are
    int16, so they fall through to ``.to()`` and are unaffected.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(value))
    # An int16 payload is a bf16 *bit pattern*, so it is reinterpreted before any conversion.  This used to be handled only
    # when the destination was also two bytes wide: a bf16 tensor written into a float32 parameter fell into `.to(dtype)`,
    # which converted the integer bits - 1.0 in bf16 is the int16 16256 - so the parameter held 16256 instead of 1.0.  The
    # ViT's RMSNorms declare `weight_dtype=float32`, and with weights near 1e4 their output left the range the text model
    # can absorb: after block 0 the tower measured 2.4e10 (SERVING_PERFORMANCE.md 589).
    if value.dtype == np.int16 and dtype.is_floating_point:
        return tensor.view(torch.bfloat16).to(dtype)
    if tensor.element_size() != dtype.itemsize:
        return tensor.to(dtype)
    if value.dtype == np.uint8 and str(dtype).startswith("torch.float8"):
        return tensor.view(dtype)
    return tensor.to(dtype)


def _scale_decoder_for(dotted: str, decode_scale):
    """The decoder to use for this destination, or ``None`` when it is not a scale plane."""
    if decode_scale is None or not _is_scale_destination(dotted):
        return None
    return decode_scale


def _is_scale_destination(dotted: str) -> bool:
    """Whether a destination holds a quantisation scale rather than a weight.

    Scales are stored as one E8M0 byte per block (``prepared_load._decode_e8m0``) and the model's parameters hold the
    float32 power of two those bytes encode.  Writing the byte itself - 115.0 instead of 2**-12 - multiplies every
    dequantised weight by ~5e5, which is what made one attention layer turn a 0.43 input into 5.5e6
    (SERVING_PERFORMANCE.md 543).
    """
    tail = dotted.rsplit(".", 1)[-1]
    return tail.endswith("_scale_inv") or tail == "scale" or tail.endswith("_scale")


def _store(target: Any, value: np.ndarray, *, scale_decoder=None) -> None:
    """Write a numpy array into a parameter, matching its dtype.

    The prepared tensors and the model parameters are both already in the target dtype for the direct cases, but a
    dequantised weight is wider, so the cast is explicit and a mismatch in element count has already been rejected
    by the caller.  ``_as_target_dtype`` decides cast-versus-reinterpret, which is the difference between loading a
    weight and loading its bit pattern.
    """
    import torch

    if (
        scale_decoder is not None
        and value.dtype == np.uint8
        and getattr(target.dtype, "is_floating_point", False)
    ):
        # An E8M0 byte becomes the float32 power of two it encodes.
        target.data.copy_(torch.from_numpy(scale_decoder(value)))
        return
    # An 8-bit float is copied as *bytes*, through a uint8 view of the destination.  The CPU-side write was verified
    # byte for byte (test_prepared_assign), yet the same value landed on the device as 29,861 infinities and 24,874
    # NaNs (SERVING_PERFORMANCE.md 533-534): the device copy is the one place where an fp8 element can be reinterpreted,
    # and a uint8 view of the same storage has no fp8 semantics to get wrong.
    if (
        str(target.dtype).startswith("torch.float8")
        and value.dtype == np.uint8
        and hasattr(target, "view")
    ):
        try:
            target.data.view(torch.uint8).copy_(torch.from_numpy(np.ascontiguousarray(value)))
            return
        except RuntimeError:
            pass  # a target whose storage cannot be viewed as bytes falls through to the ordinary cast
    tensor = _as_target_dtype(value, target.dtype, torch)
    if hasattr(target, "copy_"):
        # ``.data``, because a model's parameters still require grad when the loader reaches this - the in-place copy is
        # a weight assignment, not a graph operation, and a plain ``copy_`` on a leaf Variable is refused.  §165 saw this
        # on a stub and mistook it for the stub's own property; the boot shows it is the real model's (§194).
        target.data.copy_(tensor)
    else:
        raise AssignmentError(f"{target!r} is not a parameter this can write to")
