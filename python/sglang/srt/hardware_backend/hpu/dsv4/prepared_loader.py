"""Turn a prepared V4.1 shard into the tensors sglang's expert path already consumes.

Why this exists, in one paragraph. The prepared form on disk is 311 GB against the raw checkpoint's
498 GB, and that difference is the only reason the reference topology fits on four Gaudi cards
(``SERVING_PERFORMANCE.md`` sec. 75). The *operator* built around the prepared layout is disabled and
slow (sec. 34) - but the weights are separable from the operator, and they are what makes four cards
possible. This module is the separation: it reads prepared bytes and emits the layout the ordinary
MXFP4 expert path expects, so a deployment can take the 1.6x memory saving without taking the slow
operator with it.

The conversion is memory-neutral and was validated on all 384 experts of layer 0 before this module
existed (sec. 77): a prepared expert restores to ``(2304, 2560)`` uint8 plus ``(2304, 160)`` E8M0, and
the stacked result is byte-for-byte the size of the prepared input.

What it does not do: dense tensors (``dequant_block32_fp8`` in :mod:`prepared_shards`), the vision
tower, or any assignment onto a model's parameters. Those are separate and unimplemented - see
``SERVING_PERFORMANCE.md`` sec. 76 for what remains.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.expert_n256 import expert_fp4_pair

# The projections the routed experts are stored as, and the geometry each carries.
#
# Both are read from ``preparation-plan.json``'s ``original_shape`` rather than derived - deriving
# them is what made an earlier revision of this module raise "Invalid N256/K128 dimensions":
#
#   layers.N.ffn.experts.w13_q16  original_shape [384, 2304, 5120]
#   layers.N.ffn.experts.w2_q16   original_shape [384, 5120, 1152]
#
# And those two shapes explain the model: ``2304 = 2 x 1152``, so **w13 is gate and up stacked on the
# row axis** and the routed experts' intermediate width is **1152**, not 2304.  w2 is the down
# projection, [5120, 1152].  The byte counts agree on both sides - 18*163840*2 and 40*36864*2 are
# 5,898,240 and 2,949,120 - which is what "reading it" rather than "guessing it" buys.
W13_ROWS, W13_COLS = 2304, 5120
W2_ROWS, W2_COLS = 5120, 1152
# w2 is the down projection, and reading its stream showed it needs the ordinary permutation with
# N256 tiling switched off (SERVING_PERFORMANCE.md sec. 86/87): the weight and scale plane both land
# exactly on (5120, 1152) - out = hidden, in = intermediate - once ``restore_expert``'s
# ``stream % 8192`` precondition is dropped, which is stricter than the permutation itself requires.
# Both projections are therefore converted here.
EXPERT_PROJECTIONS = ("w13", "w2")

# `layers.<n>.ffn.experts.<proj>_q16` and its `_s16` sibling.
_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(w13|w2)_(q16|s16)$")

@dataclass(frozen=True)
class PreparedRank:
    """One `ppN-tpM.safetensors` file: its header, and a reader for its bytes."""

    name: str
    path: str
    header: dict
    data_start: int = 0

    def raw(self, tensor: str) -> memoryview:
        """The tensor's bytes, read straight from the file.

        The header is parsed once by :func:`open_rank`; this seeks per call rather than holding a
        300 GB file open with a cursor, so a caller that touches tensors in a different order than
        they are stored does not re-read the file.
        """
        entry = self.header[tensor]
        begin, end = entry["data_offsets"]
        with open(self.path, "rb") as handle:
            handle.seek(self.data_start + begin)
            return memoryview(handle.read(end - begin))

    def array(self, tensor: str) -> np.ndarray:
        entry = self.header[tensor]
        dtype = {
            "I16": "<i2",
            "BF16": "<i2",  # a label on int16 storage; see sec. 13
            "U8": "u1",
            "F8_E4M3": "u1",
        }[entry["dtype"]]
        return np.frombuffer(bytes(self.raw(tensor)), dtype=dtype).reshape(entry["shape"])

    def layers(self) -> list[int]:
        seen = {int(m.group(1)) for k in self.header if (m := re.match(r"layers\.(\d+)\.", k))}
        return sorted(seen)

    def expert_layers(self) -> list[int]:
        seen = {int(m.group(1)) for k in self.header if (m := _EXPERT_RE.match(k))}
        return sorted(seen)


def open_rank(path: str, name: Optional[str] = None) -> PreparedRank:
    """Open one rank file and parse its header.

    The layout is the safetensors one: an 8-byte little-endian header length, then that many bytes of
    JSON, then the tensor data. ``__metadata__`` is dropped so every remaining key is a tensor name.
    """
    with open(path, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    return PreparedRank(
        name=name or path.rsplit("/", 1)[-1],
        path=path,
        header=header,
        data_start=8 + length,
    )


def iter_expert_layers(
    rank: PreparedRank, layer: int
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield ``(projection, weight, scale)`` for every expert of one layer.

    ``weight`` is uint8 ``[rows, cols/2]`` with two nibbles per byte and ``scale`` is uint8
    ``[rows, cols/32]`` E8M0 - the pair ``sglang/srt/layers/quantization/fp8.py`` asserts on. The
    expert axis is iterated and stacked by the caller, because the destination chooses the stacking
    and this module should not guess it.
    """
    for projection in EXPERT_PROJECTIONS:
        q_name = f"layers.{layer}.ffn.experts.{projection}_q16"
        s_name = f"layers.{layer}.ffn.experts.{projection}_s16"
        if q_name not in rank.header or s_name not in rank.header:
            continue
        if projection == "w13":
            rows, cols = W13_ROWS, W13_COLS
        elif projection == "w2":
            rows, cols = W2_ROWS, W2_COLS
        else:  # pragma: no cover - EXPERT_PROJECTIONS is the authority
            raise ValueError(f"{projection}: unknown expert projection")
        q = rank.array(q_name)
        s = rank.array(s_name)
        if q.shape[0] != s.shape[0]:
            raise ValueError(
                f"layers.{layer}.{projection}: {q.shape[0]} q16 experts against "
                f"{s.shape[0]} s16 experts; the two planes must agree"
            )
        for expert in range(q.shape[0]):
            weight, scale = expert_fp4_pair(
                q[expert], s[expert], rows, cols, require_n256_tiling=False
            )
            yield projection, weight, scale


def stack_experts(rank: PreparedRank, layer: int, projection: str) -> tuple[np.ndarray, np.ndarray]:
    """Every expert of one projection of one layer, stacked on a new leading axis.

    Returns ``(weight, scale)`` shaped ``[experts, rows, cols/2]`` and ``[experts, rows, cols/32]``.
    The byte count equals the prepared input's - there is no expansion anywhere in this path - which
    is the property that makes the conversion safe to do at load time (sec. 77).
    """
    weights: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    for found, weight, scale in iter_expert_layers(rank, layer):
        if found != projection:
            continue
        weights.append(weight)
        scales.append(scale)
    if not weights:
        raise ValueError(f"layer {layer} has no {projection} experts in {rank.name}")
    return np.stack(weights), np.stack(scales)


#: How the prepared format spreads a tensor across the two TP ranks.  Measured, not assumed - see
#: ``tests/test_prepared_resplit.py``, which classifies the whole shard against the raw checkpoint:
#: 629 tensors are replicated, 190 split on the row axis, 80 on the column axis, and 80 are the expert
#: transform that ``stack_experts`` handles.
SPLIT_NONE = "replicated"
SPLIT_ROW = "row"
SPLIT_COL = "col"


def resplit_tp2_to_tp4(
    tp0: np.ndarray, tp1: np.ndarray, split: str
) -> list[np.ndarray]:
    """Re-shard two TP2 halves into four TP4 quarters.

    The prepared directory is sharded for TP2 x PP2, which is 1Cat's topology, and sglang cannot express
    pipeline parallelism (``scheduler.py:781``), so the closest reachable configuration is TP4 on four cards.

    ``split`` says which axis the prepared format divides, and it is not uniform: attention ``wo_a``/``wq_b``
    and the shared-expert ``w1`` are row-parallel, ``wo_b`` and the shared-expert ``w2`` are column-parallel,
    and most tensors (norms, the indexer's ``wk``, the compressor, the vision tower) are replicated across TP
    ranks and must not be split at all.  A caller that guesses a single axis will produce a model that loads
    and computes the wrong thing, so the axis is a required argument rather than a default.

    Order is preserved: TP2 rank 0 holds the first half of the raw tensor and rank 1 the second, so TP4 ranks
    0 and 1 come from ``tp0`` and ranks 2 and 3 from ``tp1``.  For replicated tensors all four outputs are the
    same array, which is what a TP4 rank should hold.
    """
    if split == SPLIT_NONE:
        if not np.array_equal(tp0, tp1):
            raise ValueError(
                "a replicated tensor must be identical on both TP ranks, but they differ - "
                "either the split axis is wrong for this tensor or the shard is corrupt"
            )
        return [tp0, tp0, tp0, tp0]

    if split == SPLIT_ROW:
        axis = 0
    elif split == SPLIT_COL:
        axis = 1
    else:
        raise ValueError(f"unknown split axis {split!r}")

    if tp0.ndim <= axis:
        raise ValueError(f"a {split} split needs rank {axis + 1}, got {tp0.shape}")
    if tp0.shape != tp1.shape:
        raise ValueError(f"halves must match: {tp0.shape} against {tp1.shape}")
    length = tp0.shape[axis]
    if length % 2:
        raise ValueError(f"a half must have an even extent on axis {axis} to split again, got {length}")

    half = length // 2
    def quarter(t: np.ndarray, part: int) -> np.ndarray:
        index = [slice(None)] * t.ndim
        index[axis] = slice(part * half, (part + 1) * half)
        return t[tuple(index)]

    return [quarter(tp0, 0), quarter(tp0, 1), quarter(tp1, 0), quarter(tp1, 1)]


def unstack_experts(
    stacked: np.ndarray, projection: str, *, leaf: str = "weight"
) -> list[tuple[str, np.ndarray]]:
    """Split a stacked expert tensor back into per-expert checkpoint tensors.

    The exact mirror of :func:`stack_experts`, and needed to feed prepared weights to a loader that reads the
    checkpoint's naming rather than the prepared one.  For ``w13`` the stacked form is ``[experts, 2I, K/2]`` - gate
    and up concatenated on the row axis - so each expert splits into ``w1`` and ``w3`` at row ``I``.  For ``w2`` it is
    ``[experts, K, I/2]`` and there is nothing to split.

    Returns ``(suffix, array)`` pairs, where the suffix is the checkpoint's leaf name: ``w1.weight``, ``w3.weight`` or
    ``w2.weight``, and the corresponding ``.scale`` names when ``leaf="scale"``.  The caller prefixes
    ``layers.N.ffn.experts.E.``.

    The scales carry the same ``2I`` row structure as the weights - ``w13_s16`` is ``[experts, 2I, 2I/32]`` - so the same
    split applies with the same index.  That is not a coincidence: the scale is per quantisation block along the row
    axis, so it divides where the weight divides.
    """
    if stacked.ndim != 3:
        raise ValueError(f"a stacked expert tensor is rank three, got {stacked.shape}")
    experts = stacked.shape[0]

    if projection == "w2":
        return [(f"w2.{leaf}", stacked[e]) for e in range(experts)]

    if projection != "w13":
        raise ValueError(f"{projection}: unknown expert projection")

    rows = stacked.shape[1]
    if rows % 2:
        raise ValueError(
            f"w13 stacks gate and up on the row axis, so the rows must be even, got {rows}"
        )
    half = rows // 2
    out: list[tuple[str, np.ndarray]] = []
    for expert in range(experts):
        out.append((f"w1.{leaf}", stacked[expert, :half]))
        out.append((f"w3.{leaf}", stacked[expert, half:]))
    return out
