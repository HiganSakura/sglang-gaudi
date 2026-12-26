"""The two-level expert cache's page source: the checkpoint's own per-expert tensors.

The pool asks a source for one expert of one layer at a time (``source[layer][plane][expert]``) and copies the result into
a device slot.  For the prepared artifact that is a byte range of a shard; for the raw checkpoint it is a *transform*: the
checkpoint stores ``w1``/``w3``/``w2`` per expert in the packed fp4 layout, and the operator reads the 128-row blocked
layout that ``_prepare_q16``/``_prepare_s16`` produce.  So this source reads the two (or one) tensors of a page, stacks the
gate and up projections the way the fused plane expects, and runs the same transforms the loader uses to size the planes -
which is what keeps the bytes and the geometry from drifting apart (SERVING_PERFORMANCE.md 575-577).
"""

from __future__ import annotations

import numpy as np

#: The four planes a page holds, in the pool's own order - ``_PLANE_ATTRIBUTES`` pairs them with the model's parameters
#: position by position, so grouping them by projection here would bind a scale plane to a weight buffer and surface as a
#: reshape whose numbers look unrelated to the mistake (SERVING_PERFORMANCE.md 586).
PLANES = (
    "layers.{layer}.ffn.experts.w13_q16",
    "layers.{layer}.ffn.experts.w2_q16",
    "layers.{layer}.ffn.experts.w13_s16",
    "layers.{layer}.ffn.experts.w2_s16",
)

#: The planes whose checkpoint storage is two tensors (the fused gate+up projection).
_STACKED_PLANES = ("w13_q16", "w13_s16")


class RawExpertPages:
    """One checkpoint, read as expert pages.

    ``read`` takes a checkpoint tensor name (``layers.3.ffn.experts.7.w1.weight``) and returns its array, so the source
    is testable without a 476 GB directory and the loader stays the only place that knows how shards are indexed.
    """

    def __init__(self, *, read, layers: int, experts: int, plane_names=PLANES) -> None:
        self.read = read
        self.layers = int(layers)
        self.experts = int(experts)
        self.planes = tuple(plane_names)
        self._geometry = {}

    # -- geometry, from the transforms themselves ---------------------------------------------------------------

    def geometry(self, layer: int = 0) -> tuple[tuple[int, int], ...]:
        """Each plane's shape for an expert, computed once by running the transforms on the checkpoint's own shapes."""
        if not self._geometry:
            shapes = {
                "w13_q16": _stacked_shape(self.read, layer, "w1.weight", "w3.weight"),
                "w2_q16": tuple(np.shape(self.read(_tensor_name(layer, 0, "w2.weight")))),
                "w13_s16": _stacked_shape(self.read, layer, "w1.scale", "w3.scale"),
                "w2_s16": tuple(np.shape(self.read(_tensor_name(layer, 0, "w2.scale")))),
            }
            for key, shape in shapes.items():
                self._geometry[key] = _prepared_shape(key, shape)
        return tuple(self._geometry[plane.rsplit(".", 1)[-1]] for plane in self.planes)

    @property
    def widths(self) -> tuple[int, ...]:
        """The page's bytes per plane, which is what the budget divides and the device buffers are sized by."""
        return tuple(int(np.prod(shape)) * 2 for shape in self.geometry())

    @property
    def expert_bytes(self) -> tuple[int, ...]:
        return self.widths

    def __len__(self) -> int:
        """The number of layers, which is what the page store validates its geometry against."""
        return self.layers

    # -- pages ------------------------------------------------------------------------------------------------

    def __getitem__(self, layer: int):
        # `for row in host_source:` is how the store walks the layers, and a sequence protocol ends at IndexError.  The
        # artifact source happens to terminate because its shard lookup indexes a list; without this guard the raw source
        # never ends the loop and the store's validation spins forever, which looks like a hang with no error at all
        # (SERVING_PERFORMANCE.md 587).
        layer = int(layer)
        if layer < 0 or layer >= self.layers:
            raise IndexError(f"layer {layer} is outside 0..{self.layers - 1}")
        return tuple(
            _RawExpertPage(self, layer, plane, width)
            for plane, width in zip(self.planes, self.widths)
        )


class _RawExpertPage:
    """One plane of one layer: ``page[expert]`` is that expert's prepared rows."""

    def __init__(self, source: RawExpertPages, layer: int, plane: str, width: int) -> None:
        self.source = source
        self.layer = layer
        self.plane = plane
        self.key = plane.rsplit(".", 1)[-1]
        self.width = int(width)

    def __len__(self) -> int:
        return self.source.experts

    @property
    def shape(self) -> tuple[int, int]:
        """``[experts, width]``, which is the shape the store validates a host layer against."""
        return (self.source.experts, self.width)

    def _parts(self, expert: int) -> tuple[np.ndarray, ...]:
        """One expert's checkpoint tensors for this plane, in row order (gate then up for the fused plane), uncopied."""
        layer, expert = self.layer, int(expert)
        leaf = "weight" if self.key.endswith("q16") else "scale"
        projections = ("w1", "w3") if self.key in _STACKED_PLANES else ("w2",)
        return tuple(self.source.read(_tensor_name(layer, expert, f"{name}.{leaf}")) for name in projections)

    def _raw(self, expert: int) -> np.ndarray:
        """One expert's checkpoint rows for this plane, before the operator's transform."""
        return np.concatenate(self._parts(expert), axis=0)

    def __getitem__(self, expert: int):
        # The store copies raw bytes into a [slots, width] uint8 buffer and validates each plane against `shape`, so the
        # page is flat bytes of exactly `width`, not the shaped plane (SERVING_PERFORMANCE.md 586).
        import torch

        flat = _prepared(self.key, self._raw(expert)).view(torch.uint8).reshape(-1)
        if flat.numel() != self.width:
            raise ValueError(
                f"{self.plane}: expert {expert} is {flat.numel()} bytes, the page plane is {self.width}"
            )
        return flat

    def device_rows(self, experts, device):
        """``[len(experts), width]`` uint8 on ``device``: the raw bytes cross the link once and the transform runs there.

        Each tensor is copied once out of the mapping, straight into its place in one array, the copies spread over threads;
        the transform runs on the card in the loader's chunks - one permutation over six whole experts failed to compile
        (synStatus 26, SERVING_PERFORMANCE.md 664).
        """
        import torch

        from sglang.srt.hardware_backend.hpu.moe import _prepare_q16, _prepare_s16

        parts = [self._parts(expert) for expert in experts]
        rows_each = sum(part.shape[0] for part in parts[0])
        raw = np.empty((len(experts), rows_each, parts[0][0].shape[1]), dtype=np.uint8)
        jobs = []
        for target, expert_parts in zip(raw, parts):
            offset = 0
            for part in expert_parts:
                jobs.append((target[offset:offset + part.shape[0]], part.view(np.uint8)))
                offset += part.shape[0]
        list(_copy_pool().map(lambda job: np.copyto(*job), jobs))
        transform = _prepare_q16 if self.key.endswith("q16") else _prepare_s16
        rows = transform(torch.from_numpy(raw).to(device)).view(torch.uint8).reshape(len(experts), -1)
        if rows.shape[1] != self.width:
            raise ValueError(f"{self.plane}: an expert is {rows.shape[1]} bytes, the page plane is {self.width}")
        return rows


_COPY_POOL = None


def _copy_pool():
    """The threads a page-in's host copies run on; one copy at a time is ~3 GB/s out of the page cache."""
    global _COPY_POOL
    if _COPY_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _COPY_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="dsv41-page-copy")  # arbitrary; measured in 664
    return _COPY_POOL


def _tensor_name(layer: int, expert: int, leaf: str) -> str:
    return f"layers.{int(layer)}.ffn.experts.{int(expert)}.{leaf}"


def _stacked_shape(read, layer: int, first: str, second: str) -> tuple[int, int]:
    a = np.shape(read(_tensor_name(layer, 0, first)))
    b = np.shape(read(_tensor_name(layer, 0, second)))
    return (int(a[0]) + int(b[0]), int(a[1]))


def _prepared(key: str, array) -> "np.ndarray":
    """Run the operator's own transform over one expert's rows, on the host, and drop the expert axis again."""
    import torch

    from sglang.srt.hardware_backend.hpu.moe import _prepare_q16, _prepare_s16

    data = np.ascontiguousarray(array)
    packed = torch.from_numpy(data.view(np.uint8) if data.dtype == np.int8 else data)[None]
    transformed = _prepare_q16(packed) if key.endswith("q16") else _prepare_s16(packed)
    return transformed[0]


def _prepared_shape(key: str, shape) -> tuple[int, int]:
    """The plane shape one expert's checkpoint shape implies, computed by running the transform on one block."""
    rows, cols = int(shape[0]), int(shape[1])
    return (rows // 128, _transform_stream(key, cols))


def _transform_stream(key: str, cols: int) -> int:
    """The stream width the transform produces for one block, computed by running it (never hardcoded)."""
    import torch

    from sglang.srt.hardware_backend.hpu.moe import _prepare_q16, _prepare_s16

    dummy = torch.zeros(1, 128, cols, dtype=torch.uint8)
    transform = _prepare_q16 if key.endswith("q16") else _prepare_s16
    return int(transform(dummy).shape[2])
