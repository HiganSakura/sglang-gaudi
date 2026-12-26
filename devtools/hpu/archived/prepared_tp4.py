"""Compose a TP4 rank's weights from the TP2 x PP2 prepared directory.

The prepared directory is sharded for 1Cat's topology: four files, `pp{0,1}-tp{0,1}`, each holding half the
intermediate for twenty layers.  A TP4 rank needs all forty layers at a quarter of the intermediate, which is
exactly half of each stage's half - so a rank composes from one quarter of stage 0 and the matching quarter of
stage 1.

`resplit_tp2_to_tp4` already does the quartering and is verified byte-for-byte against the raw checkpoint, so this
module is the composition around it rather than new arithmetic.  The property that matters is that the result is
*complete*: a TP4 rank that silently misses a tensor runs, answers, and is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.prepared_loader import (
    SPLIT_COL,
    SPLIT_NONE,
    SPLIT_ROW,
    resplit_tp2_to_tp4,
)


def _split_last(tensor: np.ndarray, half: int) -> np.ndarray:
    """One half of the last axis, for a projection whose intermediate is axis 2 (w2 is ``[experts, K, I/2]``)."""
    extent = tensor.shape[-1]
    if extent % 2:
        raise ComposeError(f"last axis {extent} is odd and cannot be halved")
    width = extent // 2
    return tensor[..., half * width : (half + 1) * width]


class ComposeError(ValueError):
    """The two stages could not be composed into one TP4 rank."""


@dataclass(frozen=True)
class StageShards:
    """The two TP2 ranks of one pipeline stage, as name -> arrays."""

    tp0: dict[str, np.ndarray]
    tp1: dict[str, np.ndarray]


def split_axis(name: str, tp0: np.ndarray, tp1: np.ndarray, full: np.ndarray) -> str:
    """Classify how one tensor is spread across the two TP2 ranks.

    Measured against the *full* tensor rather than inferred from the name, because the split is not uniform: attention
    ``wo_a`` and ``wq_b`` are row-parallel, ``wo_b`` is column-parallel, and most tensors are replicated.  ``full`` is
    what the two halves concatenate to along the axis under test, so a caller that cannot supply it should use the
    classification in ``prepared_assignment`` instead.
    """
    if tp0.shape == full.shape and np.array_equal(tp0, full):
        return SPLIT_NONE
    for axis, kind in ((0, SPLIT_ROW), (1, SPLIT_COL)):
        if tp0.ndim > axis and tp0.shape[axis] * 2 == full.shape[axis]:
            if np.array_equal(np.concatenate([tp0, tp1], axis=axis), full):
                return kind
    raise ComposeError(f"{name}: neither replicated nor split on axis 0 or 1 against {full.shape}")


def compose_rank(
    stage0: StageShards,
    stage1: StageShards,
    rank: int,
    *,
    split_of: "callable",
    stack_of: "callable | None" = None,
) -> dict[str, np.ndarray]:
    """Return TP4 ``rank``'s tensors, taking quarter ``rank`` of each stage.

    ``split_of`` maps a tensor name to one of ``SPLIT_ROW``, ``SPLIT_COL`` or ``SPLIT_NONE``, or returns ``None`` for a
    tensor it cannot classify against a reference.  Those are the expert transforms, whose reference is
    ``stack_experts``' output rather than the checkpoint (173 of the 1790 - §136).  For them ``stack_of`` is called
    with the two TP2 halves and must return the two stacked tensors, which are then quartered on the intermediate
    axis exactly as the others are.

    Two call orders, one idea: the axis is decided by what the tensor is a shard *of*, and for experts that is the
    stacked form, not the raw weight.

    The two stages hold disjoint layer ranges, so a name appears in exactly one of them.  A name in neither is a
    missing tensor and is reported rather than skipped.
    """
    if rank not in (0, 1, 2, 3):
        raise ComposeError(f"a TP4 rank is 0..3, got {rank}")

    composed: dict[str, np.ndarray] = {}
    for stage in (stage0, stage1):
        common = set(stage.tp0) & set(stage.tp1)
        if set(stage.tp0) != set(stage.tp1):
            only0 = sorted(set(stage.tp0) - set(stage.tp1))[:3]
            only1 = sorted(set(stage.tp1) - set(stage.tp0))[:3]
            raise ComposeError(
                f"the two TP2 ranks of a stage disagree on their tensors: only in tp0 {only0}, only in tp1 {only1}"
            )
        for name in sorted(common):
            kind = split_of(name)
            if kind is None:
                if stack_of is None:
                    raise ComposeError(
                        f"{name}: needs a stacked reference (an expert transform) but no stack_of was given"
                    )
                full0, full1, axis = stack_of(name, stage.tp0[name], stage.tp1[name])
                # Which axis carries the intermediate depends on the projection, and this is the second time it
                # has been got wrong: the stacked form of w13 is [experts, 2*I, K/2] so the intermediate is axis
                # 1, while w2 is [experts, K, I/2] so it is axis 2.  Splitting axis 0 shards the experts instead
                # - (192, 2304, 2560) where (384, 1152, 2560) was wanted - and assuming axis 1 for both gives
                # (384, 2560, 576) for w2 where (384, 5120, 288) is wanted.  So the axis is returned, not guessed.
                if axis == 2:
                    # w2 is [experts, K, I/2]: the intermediate is the last axis, so the four quarters come
                    # from halving it across the two stages rather than from resplitting a middle axis.
                    quarters = [
                        _split_last(full0, 0), _split_last(full0, 1),
                        _split_last(full1, 0), _split_last(full1, 1),
                    ]
                else:
                    kind = SPLIT_ROW if axis == 0 else SPLIT_COL
                    quarters = resplit_tp2_to_tp4(full0, full1, kind)
            else:
                quarters = resplit_tp2_to_tp4(stage.tp0[name], stage.tp1[name], kind)
            quarter = quarters[rank]
            if name in composed:
                raise ComposeError(f"{name} appears in both stages; the layer ranges are not disjoint")
            composed[name] = quarter
    return composed


def check_complete(
    composed: dict[str, np.ndarray], expected_names: Iterable[str], *, where: str = "composed rank"
) -> None:
    """Fail if a composed rank is missing a tensor or carries one nothing expects."""
    expected = set(expected_names)
    missing = sorted(expected - set(composed))[:5]
    extra = sorted(set(composed) - expected)[:5]
    if missing or extra:
        raise ComposeError(f"{where}: missing {missing}, unexpected {extra}")
