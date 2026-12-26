"""Read-only access to a prepared DeepSeek-V4.1 N256 shard directory.

1Cat ships V4.1 as four rank-local safetensors files plus a manifest and three FP8 sidecars:

    pp0-tp0.safetensors  pp0-tp1.safetensors
    pp1-tp0.safetensors  pp1-tp1.safetensors
    manifest.json   engram-tp1.json
    sidecars/wo_a_fp8   sidecars/attention_dense_fp8   sidecars/engram_fp8

**This module only reads and verifies.** It does not change how sglang loads weights: the model
still consumes the HF checkpoint. That is deliberate - the first step toward four-card serving must
not be able to regress the eight-card path that currently works, so it is a validator plus an
enumerator, and nothing calls it from the model yet.

What is established (see ``SERVING_PERFORMANCE.md`` sections 7 and 8):

* the manifest carries ``pipeline_parallel_size`` and ``rank_files`` keyed ``pp{pp}-tp{tp}``, each
  with ``{bytes, file, inode, mtime_ns, sha256, tensors}``;
* the tensors are named the way an HF module is named - ``aligner.w1.weight``, ``embed.weight`` -
  with only the quantized expert blocks (``*_q16`` and their scale planes) and ``attn_sink``
  outside that convention.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

_RANK_NAME = re.compile(r"^pp(\d+)-tp(\d+)$")

MANIFEST = "manifest.json"
#: The preparation plan.  It declares, per tensor, the dtype, the prepared shape, the **original
#: source shape** and the HF ``source_pattern`` -- everything a loader would otherwise have to
#: reconstruct.  1Cat's consumer validates the plan against the manifest and every rank tensor
#: against the plan, so this module does the same rather than inferring from names.
PLAN = "preparation-plan.json"
SIDECARS = ("wo_a_fp8", "attention_dense_fp8", "engram_fp8")
_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


#: The prepared-directory format versions this module can read.
#:
#: The directory on this host declares ``format_version: 1`` and ``prepared_layout_version: 2``
#: (``manifest.json``), and 1Cat's own build manifest records the same layout version in
#: ``lib/deepseek_v41_build.json``.  Both are checked rather than assumed: a directory written by a
#: later producer may store the same tensor names in a different arrangement, and reading it as if it
#: were the version below produces a model that loads and computes the wrong thing.  That is the one
#: failure mode this module exists to prevent, so an unknown version is refused rather than guessed at.
SUPPORTED_FORMAT_VERSION = 1
SUPPORTED_PREPARED_LAYOUT_VERSION = 2


class PreparedShardError(ValueError):
    """A prepared directory that is not what its manifest claims."""


@dataclass(frozen=True)
class RankShard:
    name: str
    path: Path
    declared_bytes: int
    sha256: str
    declared_tensors: int
    pp_rank: int
    tp_rank: int


@dataclass(frozen=True)
class TensorSpec:
    """What the plan says about one prepared tensor."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    original_shape: tuple[int, ...] | None
    source_pattern: str | None
    layout_version: int | None


def canonical_hash(value) -> str:
    """1Cat's ``canonical_hash``: sha256 over sorted, separator-stripped JSON."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class PreparedDirectory:
    root: Path
    format_version: int
    model_revision: str
    pipeline_parallel_size: int
    ranks: dict[str, RankShard]
    sidecars: dict[str, Path]
    normal_scales: object
    tensor_parallel_size: int = 0
    pp_layer_ranges: tuple = ()
    prepared_layout_version: int = 0
    specs: dict[str, dict[str, TensorSpec]] = None

    def rank_for(self, pp_rank: int, tp_rank: int) -> RankShard:
        name = f"pp{pp_rank}-tp{tp_rank}"
        shard = self.ranks.get(name)
        if shard is None:
            raise PreparedShardError(
                f"prepared directory has no rank {name}; it has {sorted(self.ranks)}"
            )
        return shard


def _read_manifest(root: Path) -> dict:
    path = root / MANIFEST
    if not path.is_file():
        raise PreparedShardError(f"not a prepared directory, no {MANIFEST}: {root}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise PreparedShardError(f"{path} is not valid JSON: {error}") from error


def tensor_header(path: Path) -> dict[str, dict]:
    """The safetensors header of ``path``, without reading the tensor data."""
    with path.open("rb") as stream:
        size = stream.read(8)
        if len(size) != 8:
            raise PreparedShardError(f"{path}: truncated before the header length")
        (length,) = struct.unpack("<Q", size)
        if not 2 <= length <= 100_000_000:
            raise PreparedShardError(f"{path}: implausible header length {length}")
        blob = stream.read(length)
    if len(blob) != length:
        raise PreparedShardError(f"{path}: header truncated")
    try:
        header = json.loads(blob)
    except json.JSONDecodeError as error:
        raise PreparedShardError(f"{path}: header is not JSON: {error}") from error
    header.pop("__metadata__", None)
    return header


def _read_plan(root: Path, manifest: dict) -> dict:
    """Load and cross-check ``preparation-plan.json`` against the manifest.

    The plan is the authoritative statement of what each rank file contains.  It declares per
    tensor the dtype, the prepared shape, the original source shape and the HF ``source_pattern``,
    so a loader that reads it does not have to infer any of that from names or byte counts.
    """
    path = root / PLAN
    if not path.is_file():
        raise PreparedShardError(f"not a prepared directory, no {PLAN}: {root}")
    try:
        plan = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise PreparedShardError(f"{path} is not valid JSON: {error}") from error

    fingerprint = manifest.get("plan_fingerprint")
    if fingerprint is not None:
        actual = canonical_hash(plan)
        if actual != fingerprint:
            raise PreparedShardError(
                "the preparation plan does not match the manifest's plan_fingerprint; "
                f"plan hashes to {actual[:16]}.., manifest says {fingerprint[:16]}.."
            )
    for key in ("model_revision", "quantization_fingerprint"):
        if key in manifest and key in plan and plan[key] != manifest[key]:
            raise PreparedShardError(f"plan and manifest disagree on {key}")
    for key in ("tensor_parallel_size", "pipeline_parallel_size"):
        if key in plan and key in manifest and plan[key] != manifest[key]:
            raise PreparedShardError(
                f"plan says {key}={plan[key]!r}, manifest says {manifest[key]!r}"
            )
    if not isinstance(plan.get("ranks"), dict) or not plan["ranks"]:
        raise PreparedShardError(f"{path} declares no ranks")
    return plan


def verify_against_plan(directory: PreparedDirectory) -> None:
    """Require every rank file's tensors to match the plan in dtype and shape.

    This is the check 1Cat's consumer performs, and it is stronger than anything this module could
    infer: the plan states the prepared shape *and* the original source geometry for each tensor.
    """
    if not directory.specs:
        raise PreparedShardError("no plan specs are loaded; cannot verify")
    if directory.format_version != SUPPORTED_FORMAT_VERSION:
        raise PreparedShardError(
            f"prepared directory format_version is {directory.format_version!r}, "
            f"but this module reads version {SUPPORTED_FORMAT_VERSION}"
        )
    if directory.prepared_layout_version != SUPPORTED_PREPARED_LAYOUT_VERSION:
        raise PreparedShardError(
            f"prepared_layout_version is {directory.prepared_layout_version}, "
            f"but this module reads version {SUPPORTED_PREPARED_LAYOUT_VERSION}"
        )
    for name, shard in sorted(directory.ranks.items()):
        specs = directory.specs.get(name)
        if not specs:
            raise PreparedShardError(f"the plan declares no tensors for rank {name}")
        header = tensor_header(shard.path)
        if set(header) != set(specs):
            missing = sorted(set(specs) - set(header))[:4]
            extra = sorted(set(header) - set(specs))[:4]
            raise PreparedShardError(
                f"{name}: tensor names differ from the plan (missing {missing}, unexpected {extra})"
            )
        for tensor, spec in specs.items():
            entry = header[tensor]
            if entry["dtype"] != spec.dtype:
                raise PreparedShardError(
                    f"{name}/{tensor}: dtype {entry['dtype']} but the plan says {spec.dtype}"
                )
            if tuple(entry["shape"]) != spec.shape:
                raise PreparedShardError(
                    f"{name}/{tensor}: shape {tuple(entry['shape'])} but the plan says {spec.shape}"
                )


def open_prepared(root: str | Path, *, verify: bool = True, deep_hash: bool = False):
    """Read a prepared directory and check it against its manifest.

    ``verify`` checks the cheap identity a manifest can offer - file size, inode and modification
    time. ``deep_hash`` additionally recomputes every rank file's sha256, which is the only check
    that catches a file edited in place with its stat identity preserved; on this checkpoint that
    is ~311 GB of reading, so it is off by default and callers that want it must ask.
    """
    root = Path(root)
    manifest = _read_manifest(root)

    pp = manifest.get("pipeline_parallel_size")
    if not isinstance(pp, int) or pp < 1:
        raise PreparedShardError(f"manifest pipeline_parallel_size is not a positive int: {pp!r}")

    ranks: dict[str, RankShard] = {}
    for name, record in sorted((manifest.get("rank_files") or {}).items()):
        try:
            file_name = record["file"]
            declared = int(record["bytes"])
            sha = record["sha256"]
            tensors = int(record["tensors"])
        except (KeyError, TypeError, ValueError) as error:
            raise PreparedShardError(f"rank {name} record is incomplete: {error}") from error
        match = _RANK_NAME.match(name)
        if match is None:
            raise PreparedShardError(f"rank name {name!r} is not pp<P>-tp<T>")
        pp_rank, tp_rank = int(match.group(1)), int(match.group(2))
        if not 0 <= pp_rank < pp:
            raise PreparedShardError(f"rank {name} names pp_rank {pp_rank} outside [0, {pp})")
        path = root / file_name
        if not path.is_file():
            raise PreparedShardError(f"rank {name} names a file that is not there: {path}")
        ranks[name] = RankShard(name, path, declared, sha, tensors, pp_rank, tp_rank)

    if not ranks:
        raise PreparedShardError(f"{root} declares no rank files")
    # The manifest carries pipeline_parallel_size but not the tensor-parallel size, so infer it
    # from the rank names it does carry rather than assuming 2.
    tp_size = max(shard.tp_rank for shard in ranks.values()) + 1
    expected = {f"pp{p}-tp{t}" for p in range(pp) for t in range(tp_size)}
    missing = expected - set(ranks)
    if missing:
        # Not fatal in principle, but a prepared directory that omits a rank cannot serve the
        # topology it advertises, and silently accepting it would move the failure to first token.
        raise PreparedShardError(f"manifest declares only {sorted(ranks)}; missing {sorted(missing)}")

    sidecars = {}
    for name in SIDECARS:
        path = root / "sidecars" / name
        if path.is_dir():
            sidecars[name] = path

    plan = _read_plan(root, manifest)
    specs = {
        rank_name: {
            tensor: TensorSpec(
                name=tensor,
                dtype=record["dtype"],
                shape=tuple(record["shape"]),
                original_shape=tuple(record["original_shape"]) if record.get("original_shape") else None,
                source_pattern=record.get("source_pattern"),
                layout_version=record.get("layout_version"),
            )
            for tensor, record in sorted(rank_specs.items())
        }
        for rank_name, rank_specs in sorted(plan["ranks"].items())
    }

    directory = PreparedDirectory(
        root=root,
        format_version=manifest.get("format_version"),
        model_revision=str(manifest.get("model_revision")),
        pipeline_parallel_size=pp,
        ranks=ranks,
        sidecars=sidecars,
        normal_scales=manifest.get("normal_scales"),
        tensor_parallel_size=int(manifest.get("tensor_parallel_size") or 0),
        pp_layer_ranges=tuple(tuple(r) for r in (manifest.get("pp_layer_ranges") or ())),
        prepared_layout_version=int(manifest.get("prepared_layout_version") or 0),
        specs=specs,
    )
    if verify:
        verify_prepared(directory, deep_hash=deep_hash)
    return directory


def verify_prepared(directory: PreparedDirectory, *, deep_hash: bool = False) -> None:
    """Check each rank file against the identity its manifest recorded."""
    manifest = _read_manifest(directory.root)
    for name, shard in sorted(directory.ranks.items()):
        record = manifest["rank_files"][name]
        stat = shard.path.stat()
        if stat.st_size != shard.declared_bytes:
            raise PreparedShardError(
                f"{name}: {shard.path.name} is {stat.st_size} bytes, manifest says {shard.declared_bytes}"
            )
        for field, actual in (("inode", stat.st_ino), ("mtime_ns", stat.st_mtime_ns)):
            declared = record.get(field)
            if declared is not None and int(declared) != actual:
                raise PreparedShardError(
                    f"{name}: {field} is {actual}, manifest says {declared}; the file changed "
                    "since preparation"
                )
        if deep_hash:
            digest = hashlib.sha256()
            with shard.path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 24), b""):
                    digest.update(block)
            if digest.hexdigest() != shard.sha256:
                raise PreparedShardError(f"{name}: sha256 does not match the manifest")


def describe_tensors(shard: RankShard) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``name -> (dtype, shape)`` for one rank file, read from its header only.

    Also checks the declared byte span of every tensor against its dtype and shape, which is the
    same arithmetic ``checkpoint_layout.read_header`` applies to an HF file.
    """
    header = tensor_header(shard.path)
    result: dict[str, tuple[str, tuple[int, ...]]] = {}
    spans = []
    for name, entry in header.items():
        dtype = entry["dtype"]
        shape = tuple(entry["shape"])
        if dtype not in _DTYPE_BYTES:
            raise PreparedShardError(f"{shard.name}/{name}: unsupported dtype {dtype}")
        expected = _DTYPE_BYTES[dtype]
        for dim in shape:
            expected *= dim
        begin, end = entry["data_offsets"]
        if end - begin != expected:
            raise PreparedShardError(
                f"{shard.name}/{name}: span {begin}..{end} disagrees with {dtype}{list(shape)}"
            )
        spans.append((begin, end))
        result[name] = (dtype, shape)
    cursor = 0
    for begin, end in sorted(spans):
        if begin != cursor:
            raise PreparedShardError(f"{shard.name}: overlapping or missing tensor data at {begin}")
        cursor = end
    if len(result) != shard.declared_tensors:
        raise PreparedShardError(
            f"{shard.name}: header has {len(result)} tensors, manifest says {shard.declared_tensors}"
        )
    return result


def dequant_block32_fp8(weight: "object", scale: "object") -> "object":
    """Decode a block-32x32 E4M3 matrix to BF16, as 1Cat's ``PreparedV41Shard.dense`` does.

    The specification, read from 1Cat's loader rather than inferred:

    * ``scale`` shape must be ``((n + 31) // 32, (k + 31) // 32)`` - one E8M0 byte per 32x32 block;
    * ``scales = exp2(codes - 127)`` (E8M0), and **code 255 is NaN**;
    * the scale is expanded by 32 on both axes and multiplied into the decoded FP8 values;
    * the product is narrowed to BF16.

    **Decoding happens on CPU on purpose**: E4M3's full 448 range is only supported there, so
    ``fp8.to(float32)`` on the host is the correct place to widen it. Doing this on device would
    either saturate or need a wider path, and 1Cat's loader is explicit that it does not.

    ``weight`` and ``scale`` are torch tensors so this stays testable without a device, but the
    arithmetic below is deliberately device-agnostic.
    """
    import torch

    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"dense dequant needs float8_e4m3fn weights, got {weight.dtype}")
    if scale.dtype != torch.uint8:
        raise ValueError(f"dense dequant needs uint8 E8M0 scales, got {scale.dtype}")
    if weight.dim() != 2:
        raise ValueError(f"dense dequant needs a 2-D weight, got {tuple(weight.shape)}")
    n, k = weight.shape
    expected = ((n + 31) // 32, (k + 31) // 32)
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"dense FP8 scale geometry is not block 32 x 32: weight {tuple(weight.shape)} "
            f"needs {expected}, got {tuple(scale.shape)}"
        )

    codes = scale.float()
    scales = torch.exp2(codes - 127.0)
    # Code 255 is not a number.  Written as a masked fill exactly as 1Cat does, so a saturating
    # block reads as NaN rather than as a huge finite value.
    scales = scales.masked_fill(scale == 255, float("nan"))
    expanded = scales.repeat_interleave(32, 0).repeat_interleave(32, 1)[:n, :k]
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)
