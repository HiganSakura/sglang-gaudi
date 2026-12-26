"""Place a TP4 rank's weights from the prepared directory onto a built model.

The prepared directory is TP2 x PP2.  A TP4 rank takes half of one shard per stage on each projection's intermediate
axis: ranks 0 and 1 from ``tp0``, ranks 2 and 3 from ``tp1``, first or second half by ``rank % 2``.  So a load reads
152.9 GiB rather than 305.8, and slice arithmetic replaces the compose-then-resplit.

Dense tensors are a different case: 1030 replicated, 415 row and 172 column across the two stages, so they need both
shards compared or concatenated.  Only the expert planes are half-of-one-shard.

This module computes; it does not decide when to run.  The call site belongs after the model is built and before
``process_weights_after_loading``, and that wiring is not present yet.
"""

from __future__ import annotations

import functools
import json
import mmap
import logging
import os
import struct
import threading
import time

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assignment import plan_tensor
from sglang.srt.hardware_backend.hpu.dsv4.prepared_loader import (
    SPLIT_COL,
    SPLIT_NONE,
    SPLIT_ROW,
    stack_experts,
)

logger = logging.getLogger(__name__)

DTYPES = {"F8_E4M3": "u1", "U8": "u1",
    # The scale planes are BF16-*labelled* and carry int16 payload, which expert_n256 asserts; a uint16
    # view is refused ("a BF16-labelled scale plane is int16 payload").  So the label maps to int16.
    "BF16": "<i2", "F32": "<f4", "F8_E8M0": "u1", "I16": "<i2", "I8": "i1"}
# NOTE: BF16 is deliberately absent.  The prepared scale planes are BF16-*labelled* but carry int16
# payload, and expert_n256 refuses a uint16 view - see its "a BF16-labelled scale plane is int16 payload".

#: The intermediate axis per projection: w13 stacks gate and up on rows, w2 keeps it on columns.
EXPERT_AXIS = {"w13": 1, "w2": 2}

#: rank -> (shard index within a stage, half).
RANK_SHARD = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1)}


class PreparedBootError(RuntimeError):
    """The prepared directory could not be turned into a rank."""


@functools.lru_cache(maxsize=16)
def _parsed_header(path: str) -> tuple[int, dict]:
    """(data start, header) of a safetensors file, parsed once per process: the header of an 80 GB shard is
    megabytes of JSON, and ``read_tensor`` was parsing it again for every one of a rank's thousands of tensors."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        payload = json.loads(f.read(size))
    payload.pop("__metadata__", None)
    return 8 + size, payload


def read_header(path: str) -> dict:
    return _parsed_header(path)[1]


def read_tensor(path: str, name: str) -> np.ndarray:
    start, payload = _parsed_header(path)
    entry = payload[name]
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + begin)
        raw = f.read(end - begin)
    return np.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"])


class MappedShards:
    """One persistent, lockable mapping per shard: the plan's host tier for the expert store.

    ``read_tensor`` opens, seeks and reads per page, so every page crosses a syscall, lands in a fresh buffer, and the kernel
    is free to evict it again.  The design (``EXPERT_RESIDENCY_PLAN.md`` section 3) asks for the *artifact itself* to be the RAM
    tier - "there is no second copy: the page cache over the mmap is the RAM copy" - and measures the difference a lock makes:
    9 GB/s pageable against 24 GB/s pinned.  This maps each shard once, hands out zero-copy views, and locks the expert ranges
    on request.

    The mapping is ``ACCESS_READ``: ``mlock`` of a writable private mapping pre-faults it for write, which would copy every
    locked page out of the page cache (SERVING_PERFORMANCE.md 665).
    """

    def __init__(self, root: str, index: dict) -> None:
        self.root = str(root)
        self.index = dict(index)
        self._maps: dict[str, mmap.mmap] = {}
        # The boot pins from a thread while page-ins read: one mapping per shard either way.
        self._lock = threading.Lock()

    def _mapping(self, name: str):
        path = os.path.join(self.root, self.index[name])
        with self._lock:
            mapping = self._maps.get(path)
            if mapping is None:
                with open(path, "rb") as handle:
                    mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                self._maps[path] = mapping
        return path, mapping

    def __call__(self, name: str) -> np.ndarray:
        path, mapping = self._mapping(name)
        start, payload = _parsed_header(path)
        entry = payload[name]
        begin, end = entry["data_offsets"]
        dtype = np.dtype(DTYPES[entry["dtype"]])
        count = (end - begin) // dtype.itemsize
        return np.frombuffer(mapping, dtype=dtype, count=count, offset=start + begin).reshape(entry["shape"])

    def pin(self, names) -> tuple[int, int]:
        """``mlock`` the mapped ranges behind ``names``; returns ``(pinned_bytes, mapped_bytes)``.

        Best effort by design: the process may not hold ``RLIMIT_MEMLOCK`` for the 307 GB a checkpoint's experts occupy, and a
        boot must not fail over a cache hint - so a refusal is counted, not raised, and the loader says what it got.
        """
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        page = mmap.PAGESIZE
        ranges: dict[str, list[tuple[int, int]]] = {}
        for name in names:
            if name not in self.index:
                continue
            path, _mapping = self._mapping(name)
            start, payload = _parsed_header(path)
            begin, end = payload[name]["data_offsets"]
            ranges.setdefault(path, []).append((start + begin, start + end))
        pinned = mapped = 0
        for path, spans in ranges.items():
            mapping = self._maps[path]
            base = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
            spans.sort()
            merged: list[list[int]] = []
            for begin, end in spans:
                if merged and begin <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([begin, end])
            for begin, end in merged:
                low = begin & ~(page - 1)
                high = min((end + page - 1) & ~(page - 1), len(mapping))
                size = high - low
                if size <= 0:
                    continue
                mapped += size
                if libc.mlock(ctypes.c_void_p(base + low), ctypes.c_size_t(size)) == 0:
                    pinned += size
        return pinned, mapped


def expert_layer(shard_path: str, layer: int, projection: str, half: int) -> np.ndarray:
    """One layer's expert weight for this rank: stack the shard, take ``half`` along the intermediate axis.

    That slice is a quarter of the model's full width.  ``resplit_tp2_to_tp4`` reaches the same tensor from the pair,
    because half of each of two shards is a quarter of their union - this path just does not read the other shard.
    """
    axis = EXPERT_AXIS[projection]
    stacked = stack_experts(_Shard(shard_path), layer, projection)[0]
    extent = stacked.shape[axis]
    if extent % 2:
        raise PreparedBootError(f"{projection} intermediate {extent} is odd and cannot be halved")
    width = extent // 2
    return stacked[:, :width, :] if axis == 1 else stacked[:, :, half * width:(half + 1) * width]


def dense_tensor(pair: tuple[str, str], name: str, full: tuple[int, ...] | None) -> np.ndarray:
    """A dense tensor for this rank: one copy if replicated, both halves joined on the axis they split on."""
    half0 = read_tensor(pair[0], name)
    half1 = read_tensor(pair[1], name)
    if np.array_equal(half0, half1):
        return half0
    if full is not None:
        for axis, _kind in ((0, SPLIT_ROW), (1, SPLIT_COL)):
            if half0.ndim > axis and half0.shape[axis] * 2 == full[axis]:
                return np.concatenate([half0, half1], axis=axis)
    raise PreparedBootError(f"{name}: {half0.shape} is neither replicated nor a half of {full}")


class _Shard:
    """Name-keyed view over one prepared shard, which is what ``stack_experts`` expects."""

    def __init__(self, path: str, experts: tuple[int, int] | None = None):
        self._path = path
        self.header = read_header(path)
        # Experts are axis 0 of a [384, blocks, k*64] plane and their bytes are contiguous, so a rank can read and
        # restore only its own quarter.  stack_experts accepts a 96-expert reader (§204), and the result concatenated
        # across both shards is exactly the (96, 4608, 2560) the parameter holds - so this removes work and a
        # transformation at once.
        self._experts = experts

    def __contains__(self, name: str) -> bool:
        return name in self.header

    def keys(self):
        return self.header.keys()

    def array(self, name: str) -> np.ndarray:
        """The interface ``stack_experts`` uses: a header plus a per-name array accessor."""
        return read_tensor(self._path, name)

    def __getitem__(self, name: str) -> np.ndarray:
        return read_tensor(self._path, name)


#: The four prepared files, by stage.  A TP4 rank takes one shard from each stage (§169).
STAGES = (
    ("pp0-tp0.safetensors", "pp0-tp1.safetensors"),
    ("pp1-tp0.safetensors", "pp1-tp1.safetensors"),
)


def rank_dense_tensors(directory: str, tp_rank: int, raw_root: str) -> dict[str, np.ndarray]:
    """Every dense tensor a TP4 rank needs, from the prepared directory.

    Experts are excluded: they are the ``n128_stack`` group, which lands on a fused parameter through
    ``stack_experts`` rather than on a named attribute, so they belong to a different call path.

    ``raw_root`` is the checkpoint directory, used only to learn each tensor's full shape - the prepared shards hold
    halves and a half cannot be told from a replica without it (§136).
    """
    if tp_rank not in RANK_SHARD:
        raise PreparedBootError(f"a TP4 rank is 0..3, got {tp_rank}")
    index = _raw_index(raw_root)
    headers = {}
    out: dict[str, np.ndarray] = {}
    for stage in STAGES:
        pair = tuple(_join(directory, name) for name in stage)
        header = read_header(pair[0])
        headers.update(header)
        for name in header:
            # Experts land on a fused parameter via stack_experts, not on a named attribute.
            if ".experts." in name:
                continue
            # MTP tensors exist only in the last pipeline stage and only for a draft model: deepseek_v4.py:6032
            # gates them on is_nextn, so a non-draft load has no parameter to place them on (§173).
            if name.startswith("mtp."):
                continue
            full = _raw_shape(raw_root, index, headers, name)
            out[name] = dense_tensor(pair, name, full)
    return out


def _join(directory: str, name: str) -> str:
    import os

    path = os.path.join(directory, name)
    if not os.path.exists(path):
        raise PreparedBootError(f"prepared shard missing: {path}")
    return path


def _raw_index(raw_root: str) -> dict:
    import os

    path = os.path.join(raw_root, "model.safetensors.index.json")
    if not os.path.exists(path):
        raise PreparedBootError(
            f"the split axis is classified against the raw checkpoint and {path} is absent"
        )
    return json.load(open(path))["weight_map"]


def _raw_shape(raw_root: str, index: dict, headers: dict, name: str):
    """The checkpoint's shape for ``name``, or ``None`` when it has no raw counterpart."""
    import os

    filename = index.get(name)
    if filename is None:
        return None
    if filename not in headers:
        headers[filename] = read_header(os.path.join(raw_root, filename))
    entry = headers[filename].get(name)
    return tuple(entry["shape"]) if entry else None


#: Set to a prepared directory to load a rank's weights from it.  Off by default: the checkpoint path is untouched.
PREPARED_DIR_ENV = "SGLANG_HPU_DSV41_PREPARED_DIR"

#: The checkpoint, read only to learn each tensor's full shape - a prepared half cannot be told from a replica without it.
RAW_DIR_ENV = "SGLANG_HPU_DSV41_RAW_DIR"
DEFAULT_RAW_DIR = "/data/DeepSeek-V4.1-Flash"


def load_rank(model, tp_rank: int, directory: str, raw_root: str | None = None):
    """Place TP4 ``tp_rank``'s weights from ``directory`` onto ``model``, one layer at a time.

    Streamed rather than batched, because the batched form read each layer's expert plane once per *tensor name* - 160
    stacks a rank where 80 suffice - and held all of them resident.  ``stack_experts`` returns the weight and the scale
    together, so one call per layer per projection produces both, and ``assign`` copies in place, so the layer can be
    freed before the next one is read.
    """
    import os

    from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import assign

    raw_root = raw_root or os.environ.get(RAW_DIR_ENV, DEFAULT_RAW_DIR)

    root = _root_for(model)
    dense = rank_dense_tensors(directory, tp_rank, raw_root)
    # The prepared directory carries the vision tower, but a text-only model builds no such attribute (§191).  Filter
    # by whether the destination resolves - against the SAME root assign will use, because a filter whose predicate
    # disagrees with the writer silently disables it.
    dense = {name: value for name, value in dense.items() if _resolves(root, plan_tensor(name).destination)}
    # Vocabulary-parallel tensors: embed_tokens and head hold the full vocabulary in the prepared directory and a
    # tp_size slice on the device, so a direct copy is wrong for them while it is right for every other dense tensor
    # (§193).  The ratio of prepared to parameter extent IS tp_size, so only the rank is needed to pick the slice.
    for name in list(dense):
        dense[name] = _shard_for_rank(dense[name], _param(root, plan_tensor(name).destination), tp_rank)
    dense_report = assign(
        root,
        list(dense),
        lambda nm: dense[nm],
        dequantize=_dequant_fp8,
        # Scale planes are E8M0 bytes; without this their *codes* land in float32 parameters and every dequantised
        # weight is multiplied by ~5e5 (SERVING_PERFORMANCE.md 543).
        decode_scale=_decode_e8m0,
    )
    _load_output_head(model, root, directory, dense, raw_root)
    expert_report = None
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import dpx_active

    if dpx_active(directory):
        # DP-X: the planes are the card's slot pool, allocated at the pool's width *in the shard's layout* and paged
        # from this same shard on demand (host_tier.install_expert_pool binds them).  Two things are skipped: the
        # checkpoint's 384 experts a layer, which filled the card and failed the boot at 4.32 GB
        # (SERVING_PERFORMANCE.md 522), and the packed layout the quant method allocated - a page is one expert of the
        # shard's ``[blocks, stream]`` int16, not of the checkpoint's ``[2*inter, hidden//2]`` int8
        # (SERVING_PERFORMANCE.md 527).
        from sglang.srt.hardware_backend.hpu.dsv4.host_tier import dpx_plane_experts

        count = 0
        for stage in STAGES:
            pair = tuple(_join(directory, name) for name in stage)
            header = read_header(pair[0])
            experts = int(header[next(name for name in header if name.endswith(".w13_q16"))]["shape"][0])
            dpx = dpx_plane_experts(experts)
            if dpx is None:
                break
            layer_ids = sorted({
                int(name.split(".")[1])
                for name in header
                if ".experts." in name and not name.startswith("mtp.")
            })
            for layer in layer_ids:
                count += _allocate_expert_pool_plane(root, pair[0], layer, int(dpx), joined=_artifact_is_tp_split(pair[0]))
        logger.info(
            "prepared load: DP-X, %d expert planes allocated at the pool's width in the shard's layout", count
        )
        return dense_report, None

    for stage in STAGES:
        pair = tuple(_join(directory, name) for name in stage)
        # BOTH shards, because the model holds the full intermediate and shards the experts (§195) - the opposite of the
        # prepared directory's own layout, which halves the intermediate and keeps all 384 experts.
        header = read_header(pair[0])
        share = _experts_per_rank(header)
        readers = [
            _Shard(pair[0], (tp_rank * share, (tp_rank + 1) * share)),
            _Shard(pair[1], (tp_rank * share, (tp_rank + 1) * share)),
        ]
        layers = sorted(
            {
                int(name.split(".")[1])
                for name in header
                if ".experts." in name and not name.startswith("mtp.")
            }
        )
        for layer in layers:
            for projection in ("w13", "w2"):
                axis = EXPERT_AXIS[projection]
                halves = [
                    stack_experts(reader, layer, projection) for reader in readers
                ]
                planes = {}
                for index, kind in ((0, "q16"), (1, "s16")):
                    full = np.concatenate(
                        [halves[0][index], halves[1][index]], axis=axis
                    )
                    source = f"layers.{layer}.ffn.experts.{projection}_{kind}"
                    planes[source] = _shard_for_rank(
                        full, _param(root, plan_tensor(source).destination), tp_rank
                    )
                report = assign(
                    root, list(planes), lambda nm: planes[nm], assign_experts=True
                )
                expert_report = report if expert_report is None else expert_report
                del halves, planes
    return dense_report, expert_report


def _root_for(model):
    """The module the plan's destinations are relative to.

    ``_lookup`` drops the leading ``model.`` from every destination, so the root must be whatever holds ``layers``.  A
    ``ForCausalLM`` holds the transformer as a child named ``model``, so the root is usually that child rather than the
    wrapper - which is what §191 found by booting and what no amount of reading the plan would have shown.
    """
    if hasattr(model, "layers"):
        return model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    # A wrapper need not name its transformer "model": the DSpark draft model is a `DeepseekV4ForCausalLMDSpark`, and the plan's
    # `model.layers.0...` destinations landed on the wrapper, which has no `layers` at all
    # (`AssignmentError: ... DeepseekV4ForCausalLMDSpark has no attribute 'layers'`, SERVING_PERFORMANCE.md 648).  Find the child
    # that holds the layers instead of assuming its name.
    for child in model.children():
        if hasattr(child, "layers"):
            return child
    return model


def _resolves(model, dotted: str) -> bool:
    """Whether a plan destination exists on ``model``, using ``_lookup``'s own rooting rule."""
    node = model
    parts = dotted.split(".")
    if parts and parts[0] == "model":
        parts = parts[1:]
    for part in parts:
        if not hasattr(node, part):
            return False
        node = getattr(node, part)
    return True


def _param(root, dotted: str):
    """The target parameter for a destination, or ``None`` when it does not resolve."""
    node = root
    parts = dotted.split(".")
    if parts and parts[0] == "model":
        parts = parts[1:]
    for part in parts:
        if not hasattr(node, part):
            return None
        node = getattr(node, part)
    return node


def _shard_for_rank(plane: np.ndarray, param, tp_rank: int) -> np.ndarray:
    """Take this rank's slice when the prepared extent is a multiple of the parameter's on one axis.

    A multiple of one means the tensor is replicas and the copy is right; a multiple of tp_size means it is parallel on
    that axis and this rank wants one share.  Anything else is left alone for ``assign`` to refuse, so a shape it does not
    understand still fails rather than being quietly truncated.
    """
    shape = getattr(param, "shape", None)
    if shape is None or len(shape) != plane.ndim:
        return plane
    for axis, (prepared, wanted) in enumerate(zip(plane.shape, shape)):
        if wanted == prepared:
            continue
        if not wanted or prepared % wanted:
            continue
        ratio = prepared // wanted
        if ratio < 2:
            continue
        # The ratio is the parallel width on that axis, not a constant: it is 4 at TP4 and 2 at TP2, and hardcoding 4 is
        # what made a TP2 boot refuse 384 experts against a 192-expert parameter (§213).
        share = wanted
        if axis == 0:
            return np.take(plane, np.arange(tp_rank * share, (tp_rank + 1) * share), axis=axis)
        if axis == 1:
            return plane[:, tp_rank * share:(tp_rank + 1) * share]
        return np.take(plane, np.arange(tp_rank * share, (tp_rank + 1) * share), axis=axis)
    return plane


def _experts_per_rank(header: dict) -> int:
    """How many experts one TP4 rank keeps, from the shard's own expert extent."""
    for name, entry in header.items():
        if name.endswith("_q16") and ".experts." in name:
            total = entry["shape"][0]
            if total % 4:
                raise PreparedBootError(f"{name}: {total} experts do not divide across four ranks")
            return total // 4
    raise PreparedBootError("no expert plane found to size the per-rank share")


def _dequant_fp8(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """FP8 weight times its block scale, dequantised to float32.

    ``DTYPES`` reads F8_E4M3 as ``u1``, so the weight arrives as raw bytes and becomes float8 only by
    viewing them.  The scale is stored per 128-column block and is expanded to the weight's width.
    The caller's shape check rejects a wrong layout, so a mis-expanded scale fails loudly rather than
    silently scaling the wrong columns.
    """
    import torch

    w = torch.from_numpy(np.ascontiguousarray(weight)).view(torch.float8_e4m3fn).float()
    # The scale is E8M0 - one exponent byte, not an integer and not a float - so it must be VIEWED as
    # float8_e8m0fnu, not cast.  Casting read the byte 117 as 117.0 instead of 2**(117-127), which is
    # ~1.2e5 too large and turned every dequantised weight into noise (SERVING_PERFORMANCE.md 260).
    _s = torch.from_numpy(np.ascontiguousarray(scale))
    if _s.dtype == torch.uint8:
        s = _s.view(torch.float8_e8m0fnu).float()
    else:
        s = _s.float()
    if s.shape != w.shape:
        # Block scaling: (128, 128) of scale covers a (4096, 4096) weight, i.e. 32x32 blocks, so BOTH axes
        # expand.  An earlier revision expanded columns only, which the boot rejected by name.
        if (
            s.ndim == 2
            and w.ndim == 2
            and w.shape[0] % s.shape[0] == 0
            and w.shape[1] % s.shape[1] == 0
        ):
            s = s.repeat_interleave(w.shape[0] // s.shape[0], dim=0)
            s = s.repeat_interleave(w.shape[1] // s.shape[1], dim=1)
        else:
            raise PreparedBootError(
                f"cannot broadcast a scale of {tuple(s.shape)} onto a weight of {tuple(w.shape)}"
            )
    return (w * s).numpy()

def _join_for_param(a: np.ndarray, b: np.ndarray, param, tp_rank: int) -> np.ndarray:
    """Join a prepared pair so that the result, sliced by rank, equals the parameter.

    The axis is decided by trying each one and keeping the candidate that ``_shard_for_rank`` turns into the parameter's
    shape - a search over at most three axes rather than a guess, because §137, §138 and §160 each got this wrong by
    assuming an axis and this module has no other way to know it without the checkpoint.
    """
    shape = getattr(param, "shape", None)
    if shape is None:
        return a if np.array_equal(a, b) else np.concatenate([a, b], axis=0)
    if tuple(a.shape) == tuple(shape) and tuple(b.shape) == tuple(shape):
        # The shard is already this rank's share: pick it, do not join.  `embed.weight` is exactly this - each prepared
        # half is (64640, 5120) and the parameter is (64640, 5120), with the two halves COMPLEMENTARY rather than equal,
        # so the equality test below does not fire and the join produced a 129280-wide tensor (§216).
        return a if tp_rank == 0 else b
    if np.array_equal(a, b) and tuple(a.shape) == tuple(shape):
        return a
    for axis in range(a.ndim):
        try:
            candidate = np.concatenate([a, b], axis=axis)
        except Exception:
            continue
        if tuple(_shard_for_rank(candidate, param, tp_rank).shape) == tuple(shape):
            return candidate
    if tuple(a.shape) == tuple(shape):
        return a
    raise PreparedBootError(
        f"no axis joins {a.shape} and {b.shape} into {tuple(shape)}"
    )


def owned_layers(model) -> list[int]:
    """The layer indices this rank's model actually owns, ignoring PPMissingLayer placeholders."""
    from sglang.srt.layers.utils.common import PPMissingLayer

    root = _root_for(model)
    layers = getattr(root, "layers", None)
    if layers is None:
        return []
    return [i for i, layer in enumerate(layers) if not isinstance(layer, PPMissingLayer)]


def _decode_e8m0(raw: np.ndarray) -> np.ndarray:
    """E8M0 bytes to the float32 power of two they encode, which ``weight_scale_inv`` holds."""
    return np.ldexp(np.float32(1.0), raw.astype(np.int32) - 127).astype(np.float32)


def _read_expert_rows(path: str, name: str, start: int, stop: int) -> np.ndarray:
    """Experts ``start:stop`` of a ``[experts, blocks, stream]`` int16 plane, read without the rest."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        entry = header[name]
        shape = entry["shape"]
        per_expert = int(np.prod(shape[1:])) * 2
        begin = entry["data_offsets"][0]
        f.seek(8 + size + begin + start * per_expert)
        raw = f.read((stop - start) * per_expert)
    return np.frombuffer(raw, dtype="<i2").reshape(stop - start, *shape[1:])


#: Experts restored per step; bounds the host copy of one projection to about 600 MB.
_EXPERT_CHUNK = 32


#: Shard each expert's *intermediate* width across TP, keeping all 384 experts on every rank.  This is 1Cat's
#: arrangement (SERVING_PERFORMANCE.md 313 item A) and it is what the prepared shard already holds on disk:
#: ``layers.N.ffn.experts.w13_q16`` is ``[384, 18, 163840]`` int16 and ``w2_q16`` is ``[384, 40, 36864]``, i.e. all 384
#: experts at half the model's intermediate width.  With the flag off this loader keeps the EP2 arrangement: 192
#: experts per rank restored to checkpoint layout and joined across both TP halves.
_EXPERT_TP_SPLIT = os.environ.get("SGLANG_HPU_DSV41_EXPERT_TP_SPLIT", "0") == "1"


def _cache_param(model, root, name: str):
    """A cached destination's parameter: on the transformer body, else on the wrapper (``lm_head`` lives there)."""
    target = _param(root, name)
    if target is None and model is not root:
        target = _param(model, name)
    return target


def _read_plane(path: str, name: str) -> np.ndarray:
    """One whole prepared plane, ``[experts, blocks, stream]``, straight from the shard."""
    return read_tensor(path, name)


class _PinnedPlanes:
    """Two pinned staging buffers for the expert planes: a plane is read from the shard straight into one while the
    other's device copy drains.  The former path read a plane into Python bytes, copied it again for a writable array
    and copied that to the device from pageable memory, one after the other: ~1 GB/s, 70 GB a rank.  A pinned copy
    runs at ~22 GiB/s and the read at ~4 GiB/s warm, so the read bounds this (SERVING_PERFORMANCE.md 487)."""

    def __init__(self, nbytes: int):
        self.capacity = nbytes
        self.stats = {"planes": 0, "bytes": 0, "read": 0.0, "copy": 0.0, "wait": 0.0}

    def load(self, path: str, name: str, target) -> None:
        """Read plane ``name`` of ``path`` into ``target`` (a device parameter of the plane's shape and byte size)."""
        import torch

        start, header = _parsed_header(path)
        entry = header[name]
        begin, end = entry["data_offsets"]
        nbytes = end - begin
        if nbytes != target.numel() * target.element_size():
            raise PreparedBootError(f"{name}: {nbytes} bytes on disk, the parameter holds {target.numel() * target.element_size()}")
        t0 = time.perf_counter()
        t1 = time.perf_counter()
        # A fresh writable host buffer per plane, never reused: a copy from pinned memory, blocking or not, returned
        # before its transfer finished on this stack and a refilled buffer corrupted the parameters (487).  A pageable
        # copy completes before it returns.
        buffer = bytearray(nbytes)
        view = memoryview(buffer)
        with open(path, "rb", buffering=0) as handle:
            handle.seek(start + begin)
            got = 0
            while got < nbytes:
                count = handle.readinto(view[got:])
                if not count:
                    raise PreparedBootError(f"{name}: short read at {got} of {nbytes} bytes")
                got += count
        t2 = time.perf_counter()
        with torch.no_grad():
            target.data.copy_(torch.frombuffer(buffer, dtype=torch.uint8).view(target.dtype).view(target.shape))
        del view, buffer
        t3 = time.perf_counter()
        stats = self.stats
        stats["planes"] += 1
        stats["bytes"] += nbytes
        stats["wait"] += t1 - t0
        stats["read"] += t2 - t1
        stats["copy"] += t3 - t2

    def finish(self) -> None:
        import torch

        t0 = time.perf_counter()
        torch.hpu.synchronize()
        stats = self.stats
        stats["wait"] += time.perf_counter() - t0
        logger.info(
            "prepared by-layers: staged %d planes, %.1f GiB: read %.1f s, copy issue %.1f s, device waits %.1f s",
            stats["planes"], stats["bytes"] / 2**30, stats["read"], stats["copy"], stats["wait"],
        )
        self.stats = {"planes": 0, "bytes": 0, "read": 0.0, "copy": 0.0, "wait": 0.0}


_PINNED_PLANES = None


def _pinned_planes(shard_path: str) -> "_PinnedPlanes":
    """The process's staging buffers, sized to the largest expert plane of ``shard_path``."""
    global _PINNED_PLANES
    if _PINNED_PLANES is None:
        header = read_header(shard_path)
        largest = max(entry["data_offsets"][1] - entry["data_offsets"][0] for entry in header.values())
        _PINNED_PLANES = _PinnedPlanes(largest)
    return _PINNED_PLANES


_VERIFY_TARGETS: list = []


def _verify_cached(path: str, name: str, target) -> None:
    """Queue (path, name, target) for the post-load readback check, when it is on."""
    if os.environ.get("SGLANG_HPU_DSV41_RANK_CACHE_VERIFY") == "1":
        _VERIFY_TARGETS.append((path, name, target))


def _run_verify() -> None:
    """Read every queued parameter back from the device and compare it with the cache file's bytes."""
    import torch

    if not _VERIFY_TARGETS:
        return
    torch.hpu.synchronize()
    checked = bad = 0
    examples = []
    for path, name, target in _VERIFY_TARGETS:
        start, header = _parsed_header(path)
        begin, end = header[name]["data_offsets"]
        with open(path, "rb") as handle:
            handle.seek(start + begin)
            want = handle.read(end - begin)
        got = target.data.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
        checked += 1
        if got != want:
            bad += 1
            if len(examples) < 6:
                first = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), -1)
                examples.append((name, len(got), len(want), first))
    logger.info("rank cache verify: %d tensors read back, %d differ; first differences: %s", checked, bad, examples)
    _VERIFY_TARGETS.clear()


#: The per-directory manifest cache the two readers below share.  It was referenced but never declared, so the first
#: caller that reached it raised NameError - which only happened once the DP-X allocation started calling it.
_MANIFESTS: dict = {}


def _normal_scales_override() -> bool | None:
    """``SGLANG_HPU_DSV41_NORMAL_SCALES=0|1`` forces the scale decoder, for measuring which one is right.

    The operator has two: the short decoder the manifest can vouch for, and the exact one that is slower but right for
    any code.  If the manifest's verdict disagrees with the artifact the dequantised weights are off by powers of two per
    scale block, which is what a MoE output ~1e3 times its input looks like (SERVING_PERFORMANCE.md 559).
    """
    raw = os.environ.get("SGLANG_HPU_DSV41_NORMAL_SCALES", "").strip()
    if raw not in ("0", "1"):
        return None
    return raw == "1"


def _manifest_normal_scales(directory: str, layer: int, tp_rank: int) -> bool:
    """1Cat's preparation verdict for one layer and rank: whether every E8M0 scale is a short-decoder code.

    The prepared s16 planes no longer hold E8M0 bytes, so the verdict cannot be recomputed here; 1Cat reads it from the
    shard manifest (``manifest["normal_scales"]["layers.N.ffn.experts"][tp_rank]``) and so does this.  A missing entry
    keeps the operator's full decoder, which is exact for any code and only slower.
    """
    override = _normal_scales_override()
    if override is not None:
        return override
    manifest = _MANIFESTS.get(directory)
    if manifest is None:
        try:
            with open(os.path.join(directory, "manifest.json")) as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            manifest = {}
        _MANIFESTS[directory] = manifest
    try:
        return bool(manifest["normal_scales"][f"layers.{layer}.ffn.experts"][tp_rank])
    except (KeyError, IndexError, TypeError):
        return False


def _load_layer_experts_as_is(root, shard_path: str, layer: int, tp_rank: int) -> int:
    """Put one layer's prepared expert planes into the module unchanged.

    ``HpuPreparedMxfp4ExpertWeights`` documents that a prepared source *is* its output layout - "the shard stores int16
    planes at the padded shapes ... this takes the four tensors unchanged" - so this path is a copy and a marker, with no
    restore, no padding and no repack.  It requires the parameters to have been sized for it, which the caller guarantees
    by running with ``--ep-size 1`` so that the expert axis is all 384 and the intermediate axis is the TP half.
    """
    import torch

    module = _param(root, f"layers.{layer}.mlp.experts")
    if module is None:
        raise PreparedBootError(f"layer {layer}: the routed-expert module does not resolve")

    if _n256_at_load() and not _planes_are_n256(layer, shard_path):
        return _load_layer_experts_n256_cached(module, shard_path, layer, tp_rank)

    placed = 0
    # The operator's contract is int16 for the quantised planes and bfloat16 for the scale planes; the prepared shard
    # stores exactly that, so the parameter is allocated to match the shard rather than to one dtype for all four.
    for projection, params in (
        ("w13", ("w13_weight", "w13_weight_scale_inv")),
        ("w2", ("w2_weight", "w2_weight_scale_inv")),
    ):
        for kind, param_name, want_dtype in (
            ("q16", params[0], torch.int16),
            ("s16", params[1], torch.bfloat16),
        ):
            name = f"layers.{layer}.ffn.experts.{projection}_{kind}"
            target = getattr(module, param_name, None)
            if target is None:
                raise PreparedBootError(f"layer {layer}: {param_name} does not resolve")
            want = tuple(read_header(shard_path)[name]["shape"])
            if tuple(target.shape) != want:
                # The quant method sized this parameter from the checkpoint layout (packed uint8 at the rank's
                # expert count); the prepared operator wants the shard's own int16 planes.  Replacing rather than
                # copying keeps the old allocation from surviving alongside the new one.
                device = target.device
                fresh = torch.nn.Parameter(
                    torch.empty(want, dtype=want_dtype, device=device), requires_grad=False
                )
                setattr(module, param_name, fresh)
                target = fresh
            _pinned_planes(shard_path).load(shard_path, name, target)
            placed += 1
    module._dsv41_weights_prepared = True
    module._dsv41_normal_scales = _manifest_normal_scales(os.path.dirname(shard_path), layer, tp_rank)
    # Tell the operator side which layout the planes are in.  The n256 form is recognisable from its stream width
    # alone - a K128 stream is K*64/2*2 = K*64 int16 words over 18 blocks, the n256 stream is K*64 over 9 blocks with
    # N/256 blocks - so detection is a shape test on the shard, never a flag.  A K128 directory therefore cannot take
    # the n256 path by mistake (SERVING_PERFORMANCE.md 353-354).
    module._dsv41_experts_n256 = _planes_are_n256(layer, shard_path)
    return placed


def _n256_at_load() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_N256_AT_LOAD.get()


def _load_layer_experts_n256(module, shard_path: str, layer: int, tp_rank: int) -> int:
    """Load one layer's K128 planes converted to 1Cat's N256 layout with FP8 channel scales.

    1Cat converts while loading (``deepseek_v41_expert_n256.load_projection``); ``n256_prepare`` carries the same
    arithmetic.  Q16 and the scale planes stay int16, as 1Cat's operators take them; the per-output channel scales
    become ``w13_fp8_channel`` / ``w2_fp8_channel`` [experts, N/256, 256] BF16 for the FP8 decode operator.  The tensors
    are the K128 ones' size, so no extra device memory is needed.
    """
    import torch

    from sglang.srt.hardware_backend.hpu.dsv4.n256_prepare import prepare_projection

    for projection in ("w13", "w2"):
        q16 = _read_plane(shard_path, f"layers.{layer}.ffn.experts.{projection}_q16")
        s16 = _read_plane(shard_path, f"layers.{layer}.ffn.experts.{projection}_s16")
        q, planes, channel = prepare_projection(q16, s16)
        device = getattr(module, f"{projection}_weight").device
        for name, value in (
            (f"{projection}_weight", torch.from_numpy(q)),
            (f"{projection}_weight_scale_inv", torch.from_numpy(planes)),
            (f"{projection}_fp8_channel", torch.from_numpy(channel.view("<i2")).view(torch.bfloat16)),
        ):
            setattr(module, name, torch.nn.Parameter(value.to(device), requires_grad=False))
    module._dsv41_weights_prepared = True
    module._dsv41_normal_scales = _manifest_normal_scales(os.path.dirname(shard_path), layer, tp_rank)
    module._dsv41_experts_n256 = True
    return 4


_EXPERT_CACHE_NAMES = ("w13_weight", "w13_weight_scale_inv", "w13_fp8_channel", "w2_weight", "w2_weight_scale_inv", "w2_fp8_channel")


def _expert_cache(directory: str, tp_rank: int, layer: int) -> tuple[str, str]:
    """(path, key) of one layer's cached n256 expert planes for this rank (``SGLANG_HPU_DSV41_RANK_CACHE``)."""
    import hashlib
    from sglang.srt.environ import envs

    manifest = json.loads(open(os.path.join(directory, "manifest.json")).read())
    key = json.dumps(
        {
            "plan_fingerprint": manifest.get("plan_fingerprint"),
            "metadata_sha256": manifest.get("metadata_sha256"),
            "encoding_sha256": manifest.get("encoding_sha256"),
            "model_revision": manifest.get("model_revision"),
            "tp_rank": tp_rank,
            "layer": layer,
            "layout": "n256",
            "format": 1,
        },
        sort_keys=True,
    )
    root = envs.SGLANG_HPU_DSV41_RANK_CACHE.get() or os.path.join(directory, "rank-cache")
    name = f"experts-tp{tp_rank}-layer{layer}-{hashlib.sha1(key.encode()).hexdigest()[:10]}.safetensors"
    return os.path.join(root, name), key


def _load_layer_experts_n256_cached(module, shard_path: str, layer: int, tp_rank: int) -> int:
    """``_load_layer_experts_n256`` from the rank's expert cache when it holds this layer, else the preparation,
    cached afterwards."""
    import torch

    directory = os.path.dirname(shard_path)
    path, key = _expert_cache(directory, tp_rank, layer)
    if os.path.exists(path):
        start, header = _parsed_header(path)
        with open(path, "rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            metadata = json.loads(handle.read(size)).get("__metadata__") or {}
        if metadata.get("key") == key:
            device = getattr(module, "w13_weight").device
            planes = _pinned_planes(path)
            for name in _EXPERT_CACHE_NAMES:
                entry = header.get(name)
                if entry is None:
                    raise PreparedBootError(f"expert cache {path} lacks {name}")
                dtype = {"I16": torch.int16, "BF16": torch.bfloat16}.get(entry["dtype"])
                if dtype is None:
                    raise PreparedBootError(f"expert cache {path}: {name} is {entry['dtype']}, not int16 or bf16")
                param = torch.nn.Parameter(torch.empty(entry["shape"], dtype=dtype, device=device), requires_grad=False)
                setattr(module, name, param)
                planes.load(path, name, param)
                if layer % 4 == 0:
                    _verify_cached(path, name, param)
            module._dsv41_weights_prepared = True
            module._dsv41_normal_scales = _manifest_normal_scales(directory, layer, tp_rank)
            module._dsv41_experts_n256 = True
            return len(_EXPERT_CACHE_NAMES)
        logger.warning("prepared by-layers: %s was written for another configuration; rebuilding it", path)
    placed = _load_layer_experts_n256(module, shard_path, layer, tp_rank)
    from safetensors.torch import save_file

    started = time.time()
    torch.hpu.synchronize()
    tensors = {name: getattr(module, name).data.detach().to("cpu").contiguous() for name in _EXPERT_CACHE_NAMES}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"key": key})
    os.replace(tmp, path)
    logger.info(
        "prepared by-layers: wrote layer %d expert planes (%.1f GiB) to %s in %.0f s",
        layer, sum(t.numel() * t.element_size() for t in tensors.values()) / 2**30, path, time.time() - started,
    )
    return placed


def _planes_are_n256(layer: int, shard_path: str) -> bool:
    """Whether this layer's planes are in the n256 layout.

    Read from the shard rather than inferred: the n256 form addresses ``N/256`` blocks and a stream of ``K*64`` int16
    words, where the K128 form has ``2N/256`` blocks and half that stream.  Both are plain int16 [experts, blocks,
    stream], so only the shape distinguishes them.
    """
    name = f"layers.{layer}.ffn.experts.w13_q16"
    try:
        shape = read_header(shard_path)[name]["shape"]
    except (KeyError, OSError, ValueError):
        return False
    return len(shape) == 3 and shape[1] * 2 * 128 == 2304 and shape[2] == 5120 * 64


def _artifact_is_tp_split(shard_path: str) -> bool:
    """Whether the artifact stores half of each expert per shard, i.e. it has a ``tp0``/``tp1`` sibling.

    The DSV4.1 argument hook refuses ``tp > 1``, so a split artifact always needs its halves joined here
    (SERVING_PERFORMANCE.md 561-562).
    """
    stem = str(shard_path)[: -len(".safetensors")] if str(shard_path).endswith(".safetensors") else str(shard_path)
    if not stem.endswith("tp0") and not stem.endswith("tp1"):
        return False
    pair = (stem[:-1] + "0.safetensors", stem[:-1] + "1.safetensors")
    return all(os.path.exists(path) for path in pair)


def _load_output_head(model, root, directory, dense, raw_root) -> None:
    """Place the artifact's ``head.weight`` on the wrapper's ``lm_head``, or tie it to the embedding if absent.

    The head is its own kind of tensor: it lives on the ``ForCausalLM`` wrapper (``model.lm_head``), not on the transformer
    child every other destination is relative to, and the artifact stores it per TP rank (``[64640, 5120]`` a rank, 129,280
    rows together, in the last stage's shards).  So it is read from the stage that holds it, joined across the ranks the
    same way every other split tensor is, and written to the wrapper.

    Tying it to the embedding - what this did before - is only right when the artifact has no head at all; this one does
    carry it, and tying it is why the served distribution sat below a uniform guess (SERVING_PERFORMANCE.md 572).
    """
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import _store

    target = _param(model, "lm_head.weight")
    value = dense.get("head.weight")
    if value is None:
        for stage in STAGES:
            pair = tuple(_join(directory, name) for name in stage)
            header = read_header(pair[0])
            if "head.weight" not in header:
                continue
            if target is None:
                raise PreparedBootError("the artifact has head.weight but the model has no lm_head.weight")
            index = _raw_index(raw_root)
            value = dense_tensor(pair, "head.weight", _raw_shape(raw_root, index, header, "head.weight"))
            break
    if value is not None and target is not None:
        _store(target, value)
        logger.info("prepared load: head.weight placed on lm_head.weight %s", tuple(target.shape))
        return
    head = getattr(model, "lm_head", None)
    embedding = getattr(root, "embed_tokens", None)
    if head is not None and embedding is not None:
        model.lm_head = embedding
        logger.info("prepared load: the artifact has no head.weight, so the head is the embedding table")


def expert_plane_geometry(
    name: str, shape, *, joined: bool
) -> tuple[tuple[int, ...], str | None]:
    """One expert plane's geometry, given the shard's own shape and whether the artifact is TP-split.

    A ``pp*-tp0``/``pp*-tp1`` artifact stores half of each expert's intermediate width in every shard, so a one-rank serve
    builds the full-width plane: ``w13`` and its scales stack on the 128-row blocks, ``w2`` and its scales append on the
    reduction axis inside each row (SERVING_PERFORMANCE.md 561-562).  Both the pool's host reader and the device plane the
    loader allocates must agree on this, which is why it is one function rather than two copies of the arithmetic.
    """
    shape = tuple(int(value) for value in shape)
    if not joined:
        return shape, None
    axis = "rows" if "w13" in name else "stream"
    if axis == "rows":
        return (shape[0] * 2, *shape[1:]), axis
    if len(shape) < 2:
        raise ValueError(f"{name}: a stream join needs two axes, got {shape}")
    return (shape[0], shape[1] * 2, *shape[2:]), axis


def _allocate_planes(root, layer: int, slots: int, shape_of) -> int:
    """Give one layer expert planes of ``slots`` experts in the prepared operator's layout.

    The quant method allocates the expert plane in the checkpoint's packed layout - w13 is ``[experts, 2*inter,
    hidden//2]`` int8 - and that is not what the operator reads: the prepared layout is ``[experts, blocks, stream]``
    int16, and a page is one expert of *that*.  ``shape_of`` supplies the prepared geometry for a plane name, which is
    the only thing that differs between the sources: a TP-split artifact needs its halves joined, a raw checkpoint does
    not (SERVING_PERFORMANCE.md 561-575).  Nothing is filled here - ``host_tier.install_expert_pool`` binds these planes
    as the pool's buffers.
    """
    import torch

    module = _param(root, f"layers.{layer}.mlp.experts")
    if module is None:
        raise PreparedBootError(f"layer {layer}: the routed-expert module does not resolve")
    placed = 0
    for projection, params in (
        ("w13", ("w13_weight", "w13_weight_scale_inv")),
        ("w2", ("w2_weight", "w2_weight_scale_inv")),
    ):
        for kind, param_name, want_dtype in (
            ("q16", params[0], torch.int16),
            ("s16", params[1], torch.int16),  # the scale planes are int16 payload the operator views as bf16
        ):
            name = f"layers.{layer}.ffn.experts.{projection}_{kind}"
            geometry = shape_of(name)
            want = (int(slots), *geometry)
            target = getattr(module, param_name, None)
            if target is None:
                raise PreparedBootError(f"layer {layer}: {param_name} does not resolve")
            if tuple(target.shape) != want or target.dtype != want_dtype:
                setattr(
                    module,
                    param_name,
                    torch.nn.Parameter(torch.empty(want, dtype=want_dtype, device=target.device), requires_grad=False),
                )
            placed += 1
    return placed


def _allocate_expert_pool_plane(root, shard_path: str, layer: int, dpx: int, *, joined: bool) -> int:
    """``_allocate_planes`` with the geometry of a prepared shard's header."""
    header = read_header(shard_path)

    def shape_of(name: str):
        entry = header.get(name)
        if entry is None:
            raise PreparedBootError(f"layer {layer}: {name} is not in {shard_path}")
        geometry, _axis = expert_plane_geometry(name, entry["shape"][1:], joined=joined)
        return geometry

    return _allocate_planes(root, layer, dpx, shape_of)


def _load_layer_experts(root, pair: tuple[str, str], layer: int, tp_rank: int):
    """Place one layer's routed experts in the checkpoint layout the generic MXFP4 operator reads.

    Each prepared shard holds every expert at half the intermediate width as ``_prepare_q16``/``_prepare_s16``
    planes, and their exact inverses (``moe._restore_q16``/``_restore_s16``) give the checkpoint's packed nibbles
    and E8M0 bytes.  w13 is ``[gate; up]`` per half, so the full matrix is ``[gate0; gate1; up0; up1]``; w2 joins on
    its packed columns.  Weights land as int8 bytes and scales as the decoded float32 the checkpoint path stores.
    """
    import torch

    from sglang.srt.hardware_backend.hpu.moe import _restore_q16, _restore_s16
    from sglang.srt.hardware_backend.hpu.lazy import flush_lazy_graph

    if _EXPERT_TP_SPLIT:
        # 1Cat's sharding: the rank's own TP half carries every expert at half width, so there is nothing to join and
        # nothing to restore (SERVING_PERFORMANCE.md 313 A).
        return _load_layer_experts_as_is(root, pair[tp_rank], layer, tp_rank)

    placed = 0
    for projection in ("w13", "w2"):
        q_name = f"layers.{layer}.ffn.experts.{projection}_q16"
        s_name = f"layers.{layer}.ffn.experts.{projection}_s16"
        weight = _param(root, plan_tensor(q_name).destination)
        scale = _param(root, plan_tensor(s_name).destination)
        if weight is None or scale is None:
            raise PreparedBootError(f"layer {layer} {projection}: the expert parameters do not resolve")
        local = int(weight.shape[0])
        first = tp_rank * local
        for start in range(0, local, _EXPERT_CHUNK):
            stop = min(start + _EXPERT_CHUNK, local)
            halves = []
            for path in pair:
                q = _read_expert_rows(path, q_name, first + start, first + stop)
                s_ = _read_expert_rows(path, s_name, first + start, first + stop)
                halves.append(
                    (
                        _restore_q16(torch.from_numpy(q.copy())),
                        _restore_s16(torch.from_numpy(s_.copy()).view(torch.bfloat16)),
                    )
                )
            if projection == "w13":
                rows = halves[0][0].shape[1] // 2
                w = torch.cat([halves[0][0][:, :rows], halves[1][0][:, :rows],
                               halves[0][0][:, rows:], halves[1][0][:, rows:]], dim=1)
                sc = torch.cat([halves[0][1][:, :rows], halves[1][1][:, :rows],
                                halves[0][1][:, rows:], halves[1][1][:, rows:]], dim=1)
            else:
                w = torch.cat([halves[0][0], halves[1][0]], dim=2)
                sc = torch.cat([halves[0][1], halves[1][1]], dim=2)
            if tuple(w.shape[1:]) != tuple(weight.shape[1:]) or tuple(sc.shape[1:]) != tuple(scale.shape[1:]):
                raise PreparedBootError(
                    f"layer {layer} {projection}: restored {tuple(w.shape)} / {tuple(sc.shape)} but the "
                    f"parameters are {tuple(weight.shape)} / {tuple(scale.shape)}"
                )
            weight.data[start:stop].copy_(w.view(weight.dtype))
            if scale.dtype == torch.float32:
                scale.data[start:stop].copy_(torch.from_numpy(_decode_e8m0(sc.numpy())))
            else:
                scale.data[start:stop].copy_(sc.view(scale.dtype))
            # Under the lazy frontend the copies above are only queued and their staging buffers stay
            # resident until a flush; without one per chunk a layer's worth accumulates (section 239).
            flush_lazy_graph()
            torch.hpu.synchronize()
            placed += stop - start
    return placed


#: Rows copied per step from the raw Engram table; about 1 GiB of fp8, an arbitrary bound on the host transient.
_ENGRAM_CHUNK_ROWS = 4 * 1024 * 1024


