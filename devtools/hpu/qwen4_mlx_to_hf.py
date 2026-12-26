#!/usr/bin/env python3
"""Convert an MLX affine-quantized Qwen4 MoE checkpoint to BF16 Hugging Face safetensors.

    qwen4_mlx_to_hf.py fetch-reference Qwen/Qwen4-35B-A3B REF.json     # safetensors headers only (HTTP ranges)
    qwen4_mlx_to_hf.py convert MLX_DIR OUT_DIR --reference REF.json --text-only [--jobs 8]
    qwen4_mlx_to_hf.py verify OUT_DIR --reference REF.json --text-only [--reference-weights BASE_DIR]
    qwen4_mlx_to_hf.py graft OUT_DIR BASE_DIR     # add the base's vision tower and MTP head to a text-only output
    qwen4_mlx_to_hf.py fp8 BF16_DIR OUT_DIR [--jobs 8] [--experts-only]   # FP8 E4M3 (Gaudi2 range), w8a8_fp8

The reference (the unquantized repo's safetensors headers, or a directory holding its shards) names every tensor the
output must hold and its shape; a source tensor without a rule, an output the source cannot fill, or a shape that
disagrees stops the conversion. Output shards are planned from the headers alone, written to ``*.partial`` and
renamed, so a rerun skips the finished ones.

Dequantization is ``mx.dequantize`` in affine mode (ml-explore/mlx ``mlx/ops.cpp`` ``affine_dequantize`` and
``pack_and_quantize``, main at f581aec): along the last axis the ``bits``-wide codes are a little-endian bit stream
over consecutive uint32 words, a group of ``group_size`` codes shares one scale and bias, and
``w = code * scale + bias``. The product and sum are taken in float32 and rounded to BF16 (nearest even).

Layout differences from the Hugging Face checkpoint, each checked by ``verify --reference-weights``:
  * ``mlp.switch_mlp.{gate,up,down}_proj`` are the routed experts: ``experts.gate_up_proj`` is gate then up along
    dim 1 (the split ``Qwen4ExpForConditionalGeneration.load_weights`` undoes), ``experts.down_proj`` as is.
  * a layer's ``input_mix_weight_down`` carries ``block_inject_weight`` as its last ``hc_count`` rows.
  * ``ple_embedding.ngram_embedding.<head>`` are the per-head tables; the checkpoint stores their concatenation,
    zero-padded to ``make_ngram_vocab_size_divisible_by``, in ``split_ngram_parts`` equal shards.
  * conv weights are channels-last (out, kernel, in) against (out, in, kernel).
  * the zero-centred RMSNorm gains (``GemmaRMSNorm`` multiplies by ``1 + weight``) are stored as ``1 + weight``.
    BF16 keeps 1/128 steps there, so the recovered weights are coarser than the unquantized checkpoint's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

import msgspec
import numpy as np

# Elements dequantized at a time; bounds a worker at a few hundred MB.
_CHUNK_ELEMENTS = 1 << 24
# Arbitrary; the reference repo's shards are 3-4 GB.
_SHARD_BYTES = 4 << 30
_DTYPE_BYTES = {"BF16": 2, "F32": 4, "I64": 8, "U32": 4}
_HF_TEXT_PREFIX = "model.language_model."
_TEXT_ONLY_ABSENT = ("model.visual.", "mtp.")
_NGRAM_SOURCE = re.compile(r"^(model\.layers\.\d+\.ple\.ple_embedding)\.ngram_embedding\.(\d+)$")
_NGRAM_BUFFERS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
# BF16 tensors MLX stores as the checkpoint does (bit-identical in Qwen4-35B-A3B against its abliterated MLX copy).
_PLAIN_SUFFIXES = (
    ".linear_attn.A_log", ".linear_attn.dt_bias", ".linear_attn.norm.weight", ".mlp.gate.weight",
    ".mlp.shared_expert_gate.weight",
)
# Zero-centred norm gains, stored as 1 + weight (max |mlx - 1 - checkpoint| is BF16's rounding of the sum).
_ONE_PLUS_SUFFIXES = (
    ".hc_norm.weight", ".ple.norm_conv.weight", ".ple.norm_key.weight", ".ple.norm_query.weight",
    ".indexer.k_layernorm.weight", ".indexer.q_layernorm.weight", ".self_attn.k_norm.weight",
    ".self_attn.q_norm.weight",
)


class ConversionError(RuntimeError):
    pass


# ===== safetensors files =====


class TensorEntry(msgspec.Struct, frozen=True):
    path: str
    dtype: str
    shape: tuple[int, ...]
    offset: int  # absolute byte offset in ``path``
    nbytes: int


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        (length,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(length)), 8 + length


def index_directory(directory: Path) -> dict[str, TensorEntry]:
    """Every tensor of the ``*.safetensors`` files in ``directory``."""
    entries: dict[str, TensorEntry] = {}
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ConversionError(f"no safetensors files in {directory}")
    for shard in shards:
        header, data_start = read_header(shard)
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if name in entries:
                raise ConversionError(f"{name} appears in {entries[name].path} and {shard}")
            begin, end = info["data_offsets"]
            entries[name] = TensorEntry(
                path=str(shard), dtype=info["dtype"], shape=tuple(info["shape"]), offset=data_start + begin,
                nbytes=end - begin,
            )
    return entries


def load_reference(reference: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (dtype, shape) from a headers JSON (``fetch-reference``) or a directory of shards."""
    if reference.is_dir():
        return {name: (e.dtype, e.shape) for name, e in index_directory(reference).items()}
    headers = json.loads(reference.read_text())
    tensors = {}
    for header in headers.values():
        for name, info in header.items():
            if name != "__metadata__":
                tensors[name] = (info["dtype"], tuple(info["shape"]))
    return tensors


def fetch_reference(repo: str, out: Path) -> None:
    """The safetensors headers of ``repo`` by HTTP range requests; no tensor data is downloaded."""
    import urllib.request

    from huggingface_hub import HfApi, get_token, hf_hub_url

    token = get_token()

    def fetch(url: str, first: int, last: int) -> bytes:
        headers = {"Range": f"bytes={first}-{last}"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
            return response.read()

    headers = {}
    for sibling in HfApi().model_info(repo).siblings:
        if not sibling.rfilename.endswith(".safetensors"):
            continue
        url = hf_hub_url(repo, sibling.rfilename)
        (length,) = struct.unpack("<Q", fetch(url, 0, 7))
        headers[sibling.rfilename] = json.loads(fetch(url, 8, 7 + length))
        print(f"{sibling.rfilename}: {len(headers[sibling.rfilename])} entries", flush=True)
    if not headers:
        raise ConversionError(f"{repo} has no safetensors files")
    out.write_text(json.dumps(headers))


# ===== MLX affine quantization =====


def unpack_codes(words: np.ndarray, bits: int) -> np.ndarray:
    """uint32 ``words`` [..., n] -> codes [..., n * 32 // bits] (uint32), a little-endian bit stream a row."""
    if not 1 <= bits <= 8:
        raise ConversionError(f"unsupported code width {bits}")
    count = words.shape[-1] * 32 // bits
    if count * bits != words.shape[-1] * 32:
        raise ConversionError(f"{words.shape[-1]} words do not hold a whole number of {bits}-bit codes")
    start = np.arange(count, dtype=np.int64) * bits
    word, shift = start >> 5, (start & 31).astype(np.uint64)
    low = words[..., word].astype(np.uint64)
    # A code crosses into the next word when shift + bits > 32; the last code never does.
    high = words[..., np.minimum(word + 1, words.shape[-1] - 1)].astype(np.uint64)
    return (((low | (high << np.uint64(32))) >> shift) & np.uint64((1 << bits) - 1)).astype(np.uint32)


def bf16_to_float32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)


def float32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Round to nearest even; finite inputs only."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def dequantize(words: np.ndarray, scales: np.ndarray, biases: np.ndarray, *, bits: int, group_size: int) -> np.ndarray:
    """``words`` uint32 [rows, n], ``scales``/``biases`` float32 [rows, groups] -> float32 [rows, groups * group_size]."""
    codes = unpack_codes(words, bits)
    rows, groups = scales.shape
    if codes.shape != (rows, groups * group_size):
        raise ConversionError(
            f"{codes.shape[1]} codes a row do not match {groups} groups of {group_size} (bits {bits})"
        )
    values = codes.reshape(rows, groups, group_size).astype(np.float32)
    values *= scales[:, :, None]
    values += biases[:, :, None]
    return values.reshape(rows, groups * group_size)


# ===== sources: MLX tensors as row matrices =====


class Source(msgspec.Struct, frozen=True):
    """An MLX tensor seen as [rows, width] BF16 values: ``weight`` alone when stored BF16, else the packed codes
    with their scales and biases."""

    name: str
    weight: TensorEntry
    scales: Optional[TensorEntry] = None
    biases: Optional[TensorEntry] = None
    bits: int = 0
    group_size: int = 0

    @property
    def shape(self) -> tuple[int, ...]:
        if self.scales is None:
            return self.weight.shape
        return self.scales.shape[:-1] + (self.scales.shape[-1] * self.group_size,)

    @property
    def width(self) -> int:
        return self.shape[-1]

    @property
    def rows(self) -> int:
        return math.prod(self.shape[:-1])


def _memmap(entry: TensorEntry, dtype, width: int) -> np.ndarray:
    return np.memmap(entry.path, dtype=dtype, mode="r", offset=entry.offset, shape=(entry.nbytes // (np.dtype(dtype).itemsize * width), width))


def read_rows(source: Source, first: int, last: int) -> np.ndarray:
    """Rows [first, last) of ``source`` as BF16 bit patterns (uint16) [last - first, width]."""
    if source.scales is None:
        return np.array(_memmap(source.weight, np.uint16, source.width)[first:last])
    groups = source.scales.shape[-1]
    words = np.array(_memmap(source.weight, np.uint32, source.weight.shape[-1])[first:last])
    scales = bf16_to_float32(np.array(_memmap(source.scales, np.uint16, groups)[first:last]))
    biases = bf16_to_float32(np.array(_memmap(source.biases, np.uint16, groups)[first:last]))
    return float32_to_bf16(dequantize(words, scales, biases, bits=source.bits, group_size=source.group_size))


def collect_sources(mlx: dict[str, TensorEntry], quantization: dict) -> dict[str, Source]:
    """Group ``module.{weight,scales,biases}`` into sources named by module; BF16 tensors keep their own name."""
    default_bits, group_size = int(quantization["bits"]), int(quantization["group_size"])
    if quantization.get("mode", "affine") != "affine":
        raise ConversionError(f"unsupported quantization mode {quantization.get('mode')}")
    sources: dict[str, Source] = {}
    for name, entry in mlx.items():
        module, _, leaf = name.rpartition(".")
        if leaf in ("scales", "biases") and f"{module}.weight" in mlx and mlx[f"{module}.weight"].dtype == "U32":
            continue
        if entry.dtype == "BF16":
            sources[name] = Source(name=name, weight=entry)
            continue
        if entry.dtype != "U32" or leaf != "weight":
            raise ConversionError(f"{name}: unexpected {entry.dtype} tensor")
        scales, biases = mlx.get(f"{module}.scales"), mlx.get(f"{module}.biases")
        if scales is None or biases is None:
            raise ConversionError(f"{name}: packed weight without scales and biases")
        override = quantization.get(module)
        bits = int(override["bits"]) if override is not None else default_bits
        if override is not None and (int(override["group_size"]) != group_size or override.get("mode", "affine") != "affine"):
            raise ConversionError(f"{module}: unsupported quantization override {override}")
        if scales.dtype != "BF16" or biases.dtype != "BF16" or scales.shape != biases.shape:
            raise ConversionError(f"{module}: scales/biases must be BF16 of one shape")
        if scales.shape[:-1] != entry.shape[:-1] or entry.shape[-1] * 32 != scales.shape[-1] * group_size * bits:
            raise ConversionError(
                f"{module}: packed shape {entry.shape} does not hold {scales.shape[-1]} groups of {group_size} "
                f"{bits}-bit codes (the config's quantization table says {bits} bits)"
            )
        sources[module] = Source(name=module, weight=entry, scales=scales, biases=biases, bits=bits, group_size=group_size)
    return sources


# ===== outputs =====


class Part(msgspec.Struct, frozen=True):
    """Rows [first, last) of a source; ``source`` None is zero rows."""

    source: Optional[str]
    first: int
    last: int


class Output(msgspec.Struct, frozen=True):
    name: str
    dtype: str
    shape: tuple[int, ...]
    parts: tuple[Part, ...] = ()
    values: Optional[tuple[int, ...]] = None  # I64 buffers
    minus_one: bool = False  # the source holds 1 + weight

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _DTYPE_BYTES[self.dtype]


def _whole(source: Source) -> tuple[Part, ...]:
    return (Part(source=source.name, first=0, last=source.rows),)


def _hf_name(mlx_name: str) -> str:
    if mlx_name.startswith("model."):
        return _HF_TEXT_PREFIX + mlx_name[len("model.") :]
    return mlx_name


def _plan_experts(prefix: str, sources: dict[str, Source], used: set[str]) -> list[Output]:
    gate, up, down = (sources[f"{prefix}.switch_mlp.{leaf}"] for leaf in ("gate_proj", "up_proj", "down_proj"))
    used.update(s.name for s in (gate, up, down))
    if gate.shape != up.shape or len(gate.shape) != 3:
        raise ConversionError(f"{prefix}: gate_proj {gate.shape} and up_proj {up.shape} must be one [E, I, H] shape")
    experts, inner, hidden = gate.shape
    parts = []
    for expert in range(experts):
        rows = (expert * inner, (expert + 1) * inner)
        parts += [Part(gate.name, *rows), Part(up.name, *rows)]
    return [
        Output(name=_hf_name(f"{prefix}.experts.gate_up_proj"), dtype="BF16", shape=(experts, 2 * inner, hidden), parts=tuple(parts)),
        Output(name=_hf_name(f"{prefix}.experts.down_proj"), dtype="BF16", shape=down.shape, parts=_whole(down)),
    ]


def _plan_ngram(module: str, heads: list[Source], text_config: dict, layer_index: int) -> list[Output]:
    """The per-head tables as the checkpoint's shards, and the lookup buffers the loader overwrites from it."""
    from sglang.srt.models.qwen4_exp_ple_table import ple_head_vocab_sizes, ple_layer_multipliers

    expected_heads = (int(text_config["ngram_size"]) - 1) * int(text_config["heads_per_ngram"])
    if len(heads) != expected_heads:
        raise ConversionError(f"{module}: {len(heads)} n-gram head tables, config says {expected_heads}")
    width = heads[0].width
    if any(len(h.shape) != 2 or h.width != width for h in heads):
        raise ConversionError(f"{module}: n-gram head tables must be [vocab, {width}]")
    sizes = [h.rows for h in heads]
    primes = ple_head_vocab_sizes(
        ngram_vocab_size_base=int(text_config["ngram_vocab_size_base"]), first_head=layer_index * expected_heads,
        num_heads=expected_heads,
    )
    if sizes != primes:
        raise ConversionError(f"{module}: head vocab sizes {sizes} are not the model's hash-table primes {primes}")
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    multiple = int(text_config["make_ngram_vocab_size_divisible_by"])
    total = -(-sum(sizes) // multiple) * multiple
    shards = int(text_config["split_ngram_parts"])
    shard_rows = -(-total // shards)
    outputs = []
    for shard in range(shards):
        first, last = shard * shard_rows, min((shard + 1) * shard_rows, total)
        parts = []
        for head, offset in zip(heads, offsets):
            lo, hi = max(first, offset), min(last, offset + head.rows)
            if lo < hi:
                parts.append(Part(head.name, lo - offset, hi - offset))
        covered = sum(p.last - p.first for p in parts)
        if covered < last - first:
            parts.append(Part(None, 0, last - first - covered))
        outputs.append(
            Output(
                name=_hf_name(f"{module}.ngram_embedding.shard_{shard}.weight"), dtype="BF16",
                shape=(last - first, width), parts=tuple(parts),
            )
        )
    multipliers = ple_layer_multipliers(
        # 1234 is Qwen4ExpNGramEmbedding's seed when the config has none.
        seed=int(text_config.get("seed", 1234)), unigram_vocab_size=int(text_config["vocab_size"]),
        ple_layer_index=layer_index, size=int(text_config["ngram_size"]),
    )
    for leaf, values in zip(_NGRAM_BUFFERS, (multipliers, offsets, sizes)):
        outputs.append(Output(name=_hf_name(f"{module}.{leaf}"), dtype="I64", shape=(len(values),), values=tuple(values)))
    return outputs


def _plan_hyper_connection(source: Source, hc_count: int) -> list[Output]:
    """A layer's ``input_mix_weight_down`` is [lowrank + hc_count, hc_count * hidden]: the mix rows, then
    ``block_inject_weight``; the final mixer has no injection rows."""
    hf = _hf_name(source.name)
    if ".layers." not in source.name:
        return [Output(name=f"{hf}.weight", dtype="BF16", shape=source.shape, parts=_whole(source))]
    lowrank = source.rows - hc_count
    return [
        Output(name=f"{hf}.weight", dtype="BF16", shape=(lowrank, source.width), parts=(Part(source.name, 0, lowrank),)),
        Output(
            name=hf.replace("input_mix_weight_down", "block_inject_weight") + ".weight", dtype="BF16",
            shape=(hc_count, source.width), parts=(Part(source.name, lowrank, source.rows),),
        ),
    ]


def plan_outputs(sources: dict[str, Source], text_config: dict) -> list[Output]:
    """Every output tensor; raises on a source no rule consumes."""
    outputs: list[Output] = []
    used: set[str] = set()
    ngram: dict[str, dict[int, Source]] = {}
    for name, source in sources.items():
        if name in used:
            continue
        match = _NGRAM_SOURCE.match(name)
        if match is not None:
            ngram.setdefault(match.group(1), {})[int(match.group(2))] = source
        elif ".switch_mlp." in name:
            outputs += _plan_experts(name.split(".switch_mlp.")[0], sources, used)
            continue
        elif name.endswith(".input_mix_weight_down"):
            outputs += _plan_hyper_connection(source, int(text_config["hc_count"]))
        elif name.endswith(".conv1d.weight"):
            out, kernel, in_per_group = source.shape
            if in_per_group != 1:
                raise ConversionError(f"{name}: only depthwise conv weights are mapped, got {source.shape}")
            outputs.append(Output(name=_hf_name(name), dtype="BF16", shape=(out, 1, kernel), parts=_whole(source)))
        elif source.scales is not None:
            outputs.append(Output(name=_hf_name(name) + ".weight", dtype="BF16", shape=source.shape, parts=_whole(source)))
        elif name.endswith(_PLAIN_SUFFIXES) or name.endswith(_ONE_PLUS_SUFFIXES):
            outputs.append(
                Output(
                    name=_hf_name(name), dtype="BF16", shape=source.shape, parts=_whole(source),
                    minus_one=name.endswith(_ONE_PLUS_SUFFIXES),
                )
            )
        else:
            raise ConversionError(f"{name}: no rule says how this unquantized tensor is stored")
        used.add(name)
    ple_layers = sorted(int(m.split(".")[2]) for m in ngram)
    for module, heads in sorted(ngram.items()):
        if sorted(heads) != list(range(len(heads))):
            raise ConversionError(f"{module}: n-gram head tables are not 0..{len(heads) - 1}: {sorted(heads)}")
        layer_index = ple_layers.index(int(module.split(".")[2]))
        outputs += _plan_ngram(module, [heads[i] for i in range(len(heads))], text_config, layer_index)
    unused = sorted(set(sources) - used)
    if unused:
        raise ConversionError(f"{len(unused)} source tensors have no mapping, e.g. {unused[:5]}")
    return outputs


def check_against_reference(
    outputs: list[Output], reference: dict[str, tuple[str, tuple[int, ...]]], *, text_only: bool
) -> None:
    """Names, dtypes and shapes must equal the reference's; ``text_only`` drops the vision tower and MTP head."""
    expected = {
        name: spec for name, spec in reference.items() if not (text_only and name.startswith(_TEXT_ONLY_ABSENT))
    }
    planned = {o.name: (o.dtype, o.shape) for o in outputs}
    if len(planned) != len(outputs):
        raise ConversionError("two rules produced the same output tensor")
    problems = []
    extra = sorted(set(planned) - set(expected))
    missing = sorted(set(expected) - set(planned))
    if extra:
        problems.append(f"{len(extra)} outputs are not in the reference, e.g. {extra[:5]}")
    if missing:
        absent = sorted({p for p in _TEXT_ONLY_ABSENT for name in missing if name.startswith(p)})
        hint = f" (the source has no {' / '.join(absent)} tensors: pass --text-only to convert without them)" if absent and not text_only else ""
        problems.append(f"{len(missing)} reference tensors are missing, e.g. {missing[:5]}{hint}")
    mismatched = [
        f"{name}: {planned[name]} != reference {expected[name]}"
        for name in sorted(set(planned) & set(expected))
        if planned[name] != expected[name]
    ]
    if mismatched:
        problems.append(f"{len(mismatched)} dtype/shape mismatches, e.g. {mismatched[:5]}")
    if problems:
        raise ConversionError("; ".join(problems))


# ===== writing =====


def assign_shards(outputs: list[Output], shard_bytes: int) -> list[list[Output]]:
    shards: list[list[Output]] = [[]]
    size = 0
    for output in outputs:
        if shards[-1] and size + output.nbytes > shard_bytes:
            shards.append([])
            size = 0
        shards[-1].append(output)
        size += output.nbytes
    return shards


def shard_header(outputs: list[Output]) -> bytes:
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for output in outputs:
        header[output.name] = {"dtype": output.dtype, "shape": list(output.shape), "data_offsets": [offset, offset + output.nbytes]}
        offset += output.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def iter_output_bytes(output: Output, sources: dict[str, Source]) -> Iterator[bytes]:
    if output.values is not None:
        yield np.asarray(output.values, dtype="<i8").tobytes()
        return
    width = output.shape[-1]
    step = max(1, _CHUNK_ELEMENTS // width)
    for part in output.parts:
        for first in range(part.first, part.last, step):
            last = min(first + step, part.last)
            if part.source is None:
                yield bytes((last - first) * width * 2)
                continue
            rows = read_rows(sources[part.source], first, last)
            if output.minus_one:
                rows = float32_to_bf16(bf16_to_float32(rows) - np.float32(1.0))
            yield rows.tobytes()


def write_shard(path: str, outputs: list[Output], sources: dict[str, Source]) -> str:
    """Write one shard unless a complete one is there (same header, full size)."""
    header = shard_header(outputs)
    total = len(header) + sum(o.nbytes for o in outputs)
    if os.path.exists(path) and os.path.getsize(path) == total:
        with open(path, "rb") as fh:
            if fh.read(len(header)) == header:
                return f"{os.path.basename(path)}: kept"
    partial = path + ".partial"
    with open(partial, "wb") as fh:
        fh.write(header)
        for output in outputs:
            written = 0
            for chunk in iter_output_bytes(output, sources):
                fh.write(chunk)
                written += len(chunk)
            if written != output.nbytes:
                raise ConversionError(f"{output.name}: wrote {written} bytes, planned {output.nbytes}")
    os.replace(partial, path)
    return f"{os.path.basename(path)}: written ({total / 2**30:.2f} GiB)"


def output_config(config: dict, *, text_only: bool) -> dict:
    """The source config without MLX's quantization tables; a text-only output says so."""
    config = {k: v for k, v in config.items() if k not in ("quantization", "quantization_config")}
    if text_only:
        config["language_model_only"] = True
    return config


def build_plan(mlx_dir: Path, reference: Path, *, text_only: bool):
    config = json.loads((mlx_dir / "config.json").read_text())
    sources = collect_sources(index_directory(mlx_dir), config["quantization"])
    outputs = plan_outputs(sources, config["text_config"])
    check_against_reference(outputs, load_reference(reference), text_only=text_only)
    return config, sources, outputs


def convert(mlx_dir: Path, out_dir: Path, reference: Path, *, text_only: bool, jobs: int, shard_bytes: int) -> None:
    config, sources, outputs = build_plan(mlx_dir, reference, text_only=text_only)
    shards = assign_shards(outputs, shard_bytes)
    total = sum(o.nbytes for o in outputs)
    free = shutil.disk_usage(out_dir.parent if not out_dir.exists() else out_dir).free
    print(f"{len(outputs)} tensors, {total / 2**30:.1f} GiB in {len(shards)} shards; {free / 2**30:.0f} GiB free", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
    work = [(str(out_dir / name), shard, sources) for name, shard in zip(names, shards)]
    if jobs == 1:
        for item in work:
            print(write_shard(*item), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for future in [pool.submit(write_shard, *item) for item in work]:
                print(future.result(), flush=True)
    index = {"metadata": {"format": "pt"}, "weight_map": {o.name: name for name, shard in zip(names, shards) for o in shard}}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out_dir / "config.json").write_text(json.dumps(output_config(config, text_only=text_only), indent=2))
    for extra in sorted(mlx_dir.iterdir()):
        if extra.is_file() and extra.suffix != ".safetensors" and extra.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(extra, out_dir / extra.name)


# ===== grafting the base model's vision tower and MTP head =====

_GRAFT_SHARD = "model-base-graft.safetensors"
# The base's image and video processor configs, naming transformers' Qwen3VLProcessor instead of the checkpoint's own
# processing_qwen4.Qwen4VLProcessor: that one renders and tokenizes through the tiktoken Qwen4Tokenizer, while a
# converted checkpoint has tokenizer.json and a Jinja chat template that emits the Qwen3-VL vision placeholders.
_GRAFT_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")
_GRAFT_PROCESSOR = "Qwen3VLProcessor"


def graft(out_dir: Path, base_dir: Path) -> None:
    """Add the base checkpoint's ``model.visual.*`` and ``mtp.*`` tensors (byte copies) to a text-only conversion.

    Abliteration edits the language model only, so the tower and the head are the base's. Refused unless every
    tensor of the conversion is in the base under the same name, dtype and shape, the two text configs agree (the
    tower's output width and the head's inputs are read off them), and the tower's output width is the language
    model's hidden size."""
    produced = index_directory(out_dir)
    base = index_directory(base_dir)
    grafted = {n: e for n, e in base.items() if n.startswith(_TEXT_ONLY_ABSENT)}
    if not grafted:
        raise ConversionError(f"{base_dir} has no {_TEXT_ONLY_ABSENT} tensors")
    stale = sorted(n for n in produced if n.startswith(_TEXT_ONLY_ABSENT) and os.path.basename(produced[n].path) != _GRAFT_SHARD)
    if stale:
        raise ConversionError(f"{out_dir} already holds {len(stale)} such tensors outside {_GRAFT_SHARD}: {stale[:3]}")
    for name, entry in produced.items():
        if name in grafted:
            continue
        other = base.get(name)
        if other is None or (other.dtype, other.shape) != (entry.dtype, entry.shape):
            raise ConversionError(f"{name}: {entry.dtype}{entry.shape} here, {other and (other.dtype, other.shape)} in the base")
    missing = sorted(set(base) - set(produced) - set(grafted))
    if missing:
        raise ConversionError(f"the base has language-model tensors the conversion lacks: {missing[:5]}")

    config = json.loads((out_dir / "config.json").read_text())
    base_config = json.loads((base_dir / "config.json").read_text())
    if config["text_config"] != base_config["text_config"]:
        raise ConversionError("text_config differs from the base's")
    vision = base_config["vision_config"]
    if vision["out_hidden_size"] != config["text_config"]["hidden_size"]:
        raise ConversionError(f"vision out_hidden_size {vision['out_hidden_size']} != hidden_size")
    for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        if config.get(key) != base_config.get(key):
            raise ConversionError(f"{key}: {config.get(key)} here, {base_config.get(key)} in the base")

    outputs = [Output(name=n, dtype=e.dtype, shape=e.shape) for n, e in sorted(grafted.items())]
    header = shard_header(outputs)
    partial = out_dir / (_GRAFT_SHARD + ".partial")
    with open(partial, "wb") as fh:
        fh.write(header)
        for output in outputs:
            entry = grafted[output.name]
            with open(entry.path, "rb") as src:
                src.seek(entry.offset)
                data = src.read(entry.nbytes)
            if len(data) != entry.nbytes:
                raise ConversionError(f"{output.name}: read {len(data)} of {entry.nbytes} bytes")
            fh.write(data)
    os.replace(partial, out_dir / _GRAFT_SHARD)

    index_path = out_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"] = {n: s for n, s in index["weight_map"].items() if s != _GRAFT_SHARD}
    index["weight_map"].update({o.name: _GRAFT_SHARD for o in outputs})
    index_path.write_text(json.dumps(index, indent=2))
    config["vision_config"] = vision
    config["language_model_only"] = False
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    for name in _GRAFT_FILES:
        if (base_dir / name).is_file():
            processor = json.loads((base_dir / name).read_text())
            processor.pop("auto_map", None)
            processor["processor_class"] = _GRAFT_PROCESSOR
            (out_dir / name).write_text(json.dumps(processor, indent=2))
    size = sum(o.nbytes for o in outputs)
    print(f"grafted {len(outputs)} tensors ({size / 2**30:.2f} GiB) from {base_dir} into {out_dir / _GRAFT_SHARD}")


# ===== FP8 (w8a8_fp8) =====

# Gaudi2's E4M3 maximum (float8_e4m3fnuz's): the bridge misreads float8_e4m3fn's top binade (bytes 0x78..0x7e).
_FP8_MAX = 240.0
# Quantized: the routed experts and the language model's projections (attention, GDN, shared expert). Per output
# channel (the last axis is the input), one FP32 scale; E4M3 rounded to nearest even from FP32.
_FP8_EXPERTS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
_FP8_LINEARS = (
    ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
    ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.down_proj.weight",
)
# Left BF16 (the quantization config's ignored_layers; dotted module paths): the router and shared-expert gate, the
# GDN decay gates (in_proj_b/a), the sparse-attention indexer, the n-gram layer, the hyper-connection mixers, the
# vision tower and the MTP head. Embeddings, norms, convolutions and the LM head are not linears the config reaches.
_FP8_IGNORED = (
    "mlp.gate", "shared_expert_gate", "in_proj_ba", "indexer", "ple", "attn_hyper_connection",
    "mlp_hyper_connection", "hyper_connection_mixer", "visual", "mtp",
)
# With --experts-only the projections stay BF16 too. Names as is_layer_skipped matches them: a merged layer by its
# shards (q/k/v_proj of qkv_proj), in_proj_qkvz itself (no fallback shard mapping), the shared expert by its module.
_FP8_PROJECTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkvz", "out_proj", "shared_expert")
_FP8_ROWS = 1 << 12  # rows quantized at a time


def _fp8_kind(name: str, experts_only: bool = False) -> Optional[str]:
    if not name.startswith(_HF_TEXT_PREFIX):
        return None
    if name.endswith(_FP8_EXPERTS):
        return "experts"
    if name.endswith(_FP8_LINEARS) and not experts_only:
        return "linear"
    return None


def _fp8_scale_name(name: str, kind: str) -> str:
    # The loaders' names: experts.gate_up_proj_scale -> experts.w13_weight_scale, q_proj.weight_scale -> the merged
    # qkv_proj's weight_scale shard.
    return name + "_scale" if kind == "experts" else name[: -len(".weight")] + ".weight_scale"


def quantize_fp8_rows(rows):
    """BF16/FP32 rows [n, width] (torch) -> (E4M3 [n, width] as uint8, FP32 scales [n], squared error, squared norm)."""
    import torch

    values = rows.float()
    amax = values.abs().amax(-1)
    scale = torch.where(amax > 0, amax / _FP8_MAX, torch.ones_like(amax))
    codes = (values / scale.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    error = (codes.float() * scale.unsqueeze(-1) - values).square().sum().item()
    return codes.view(torch.uint8), scale, error, values.square().sum().item()


def _fp8_outputs(header: dict, experts_only: bool) -> list[tuple[str, str, tuple[int, ...], Optional[str]]]:
    """The output tensors of one shard, in order: (name, dtype, shape, the source tensor quantized or copied)."""
    outputs = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        shape = tuple(info["shape"])
        kind = _fp8_kind(name, experts_only)
        if kind is None:
            outputs.append((name, info["dtype"], shape, name))
            continue
        if info["dtype"] != "BF16":
            raise ConversionError(f"{name}: {info['dtype']}, expected BF16")
        outputs.append((name, "F8_E4M3", shape, name))
        outputs.append((_fp8_scale_name(name, kind), "F32", (*shape[:-1], 1), None))
    return outputs


def _fp8_shard(source: str, out_path: str, experts_only: bool = False) -> tuple[str, dict[str, tuple[float, float]]]:
    """Write one output shard from one source shard; returns a message and the squared error / norm per group."""
    import torch

    torch.set_num_threads(4)
    header, data_start = read_header(Path(source))
    outputs = _fp8_outputs(header, experts_only)
    sizes = {"F8_E4M3": 1, "F32": 4}
    entries = []
    offset = 0
    for name, dtype, shape, _ in outputs:
        nbytes = math.prod(shape) * sizes.get(dtype, _DTYPE_BYTES.get(dtype, 0))
        if dtype not in sizes:
            begin, end = header[name]["data_offsets"]
            nbytes = end - begin
        entries.append({"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]})
        offset += nbytes
    meta = {"__metadata__": {"format": "pt"}}
    meta.update({name: entry for (name, *_), entry in zip(outputs, entries)})
    raw = json.dumps(meta, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    head = struct.pack("<Q", len(raw)) + raw
    total = len(head) + offset
    groups: dict[str, list[float]] = {}
    if os.path.exists(out_path) and os.path.getsize(out_path) == total:
        with open(out_path, "rb") as fh:
            if fh.read(len(head)) == head:
                return f"{os.path.basename(out_path)}: kept", {}
    scales: dict[str, bytes] = {}
    partial = out_path + ".partial"
    with open(source, "rb") as src, open(partial, "wb") as fh:
        fh.write(head)
        for (name, dtype, shape, origin), entry in zip(outputs, entries):
            begin, end = entry["data_offsets"]
            if origin is None:
                data = scales.pop(name)
                if len(data) != end - begin:
                    raise ConversionError(f"{name}: {len(data)} bytes, planned {end - begin}")
                fh.write(data)
                continue
            src_begin, src_end = header[origin]["data_offsets"]
            src.seek(data_start + src_begin)
            if dtype != "F8_E4M3":
                remaining = src_end - src_begin
                while remaining:
                    chunk = src.read(min(remaining, 1 << 28))
                    if not chunk:
                        raise ConversionError(f"{name}: short read")
                    fh.write(chunk)
                    remaining -= len(chunk)
                continue
            width = shape[-1]
            rows_total = math.prod(shape[:-1])
            group = _group(name)
            sums = groups.setdefault(group, [0.0, 0.0])
            scale_parts = []
            for first in range(0, rows_total, _FP8_ROWS):
                count = min(_FP8_ROWS, rows_total - first)
                buffer = bytearray(src.read(count * width * 2))
                if len(buffer) != count * width * 2:
                    raise ConversionError(f"{name}: short read")
                rows = torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(count, width)
                codes, scale, error, norm = quantize_fp8_rows(rows)
                if bool(((codes & 0x7F) >= 0x78).any()):
                    raise ConversionError(f"{name}: an E4M3 code at or above 256")
                fh.write(codes.numpy().tobytes())
                scale_parts.append(scale.numpy().astype("<f4").tobytes())
                sums[0] += error
                sums[1] += norm
            scales[_fp8_scale_name(name, _fp8_kind(name, experts_only))] = b"".join(scale_parts)
    if os.path.getsize(partial) != total:
        raise ConversionError(f"{partial}: {os.path.getsize(partial)} bytes, planned {total}")
    os.replace(partial, out_path)
    return f"{os.path.basename(out_path)}: written ({total / 2**30:.2f} GiB)", {g: tuple(v) for g, v in groups.items()}


def fp8(src_dir: Path, out_dir: Path, *, jobs: int, experts_only: bool = False) -> None:
    """A copy of a BF16 conversion with the experts and projections in FP8 E4M3 (``_FP8_EXPERTS``, ``_FP8_LINEARS``;
    the experts alone with ``experts_only``) and per-channel scales, served as ``w8a8_fp8`` (on Gaudi: hardware_backend/hpu/linear_fp8_online.py and
    moe_bf16.py). Same shard files and names; the other tensors and files byte-copied; the source is only read."""
    if out_dir.resolve() == src_dir.resolve():
        raise ConversionError("the output must be a new directory")
    config = json.loads((src_dir / "config.json").read_text())
    if config.get("quantization_config"):
        raise ConversionError(f"{src_dir} is already quantized: {config['quantization_config']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(src_dir.glob("*.safetensors"))
    totals: dict[str, list[float]] = {}
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(_fp8_shard, str(shard), str(out_dir / shard.name), experts_only) for shard in shards]
        for future in futures:
            message, groups = future.result()
            print(message, flush=True)
            for group, (error, norm) in groups.items():
                sums = totals.setdefault(group, [0.0, 0.0])
                sums[0] += error
                sums[1] += norm
    weight_map = {}
    total_size = 0
    for shard in shards:
        header, data_start = read_header(out_dir / shard.name)
        for name, info in header.items():
            if name != "__metadata__":
                weight_map[name] = shard.name
                total_size += info["data_offsets"][1] - info["data_offsets"][0]
    index = {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    config["quantization_config"] = {
        "quant_method": "w8a8_fp8",
        "fmt": "e4m3",
        "weight_max": _FP8_MAX,
        "weight_granularity": "channel",
        "activation_scheme": "dynamic",
        "ignored_layers": list(_FP8_IGNORED) + (list(_FP8_PROJECTION_MODULES) if experts_only else []),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    for path in sorted(src_dir.iterdir()):
        if path.is_file() and not path.name.endswith(".safetensors") and path.name not in (
            "config.json", "model.safetensors.index.json"
        ):
            shutil.copy2(path, out_dir / path.name)
    for group, (error, norm) in sorted(totals.items()):
        print(f"{group}: relative error {_relative(error, norm):.4f}")
    print(f"wrote {out_dir} ({total_size / 2**30:.2f} GiB of tensors)")


# ===== verification =====


def _group(name: str) -> str:
    return re.sub(r"shard_\d+", "shard_N", re.sub(r"\.\d+\.", ".N.", name))


def verify(
    out_dir: Path, reference: Path, *, text_only: bool, reference_weights: Optional[Path], jobs: int = 8
) -> None:
    """Re-read the output: names, dtypes and shapes against the reference, every shard's size against its header,
    and no ``.partial`` left; with ``reference_weights``, the relative error of each tensor group."""
    leftovers = sorted(p.name for p in out_dir.glob("*.partial"))
    if leftovers:
        raise ConversionError(f"unfinished shards: {leftovers}")
    produced = index_directory(out_dir)
    for shard in sorted({e.path for e in produced.values()}):
        end = max(e.offset + e.nbytes for e in produced.values() if e.path == shard)
        if os.path.getsize(shard) != end:
            raise ConversionError(f"{shard}: {os.path.getsize(shard)} bytes, header says {end}")
    check_against_reference(
        [Output(name=n, dtype=e.dtype, shape=e.shape) for n, e in produced.items()], load_reference(reference),
        text_only=text_only,
    )
    weight_map = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]
    if {n: os.path.basename(e.path) for n, e in produced.items()} != weight_map:
        raise ConversionError("model.safetensors.index.json does not match the shards")
    config = json.loads((out_dir / "config.json").read_text())
    if "quantization" in config or "quantization_config" in config:
        raise ConversionError("config.json still carries the MLX quantization tables")
    print(f"verified {len(produced)} tensors in {len(set(weight_map.values()))} shards against {reference}")
    if reference_weights is not None:
        compare_weights(produced, index_directory(reference_weights), jobs=jobs)


def _squared_error(entry: TensorEntry, other: TensorEntry) -> tuple[float, float]:
    """(sum of squared differences, sum of squares of ``other``) of two BF16 tensors."""
    width = entry.shape[-1]
    ours, theirs = _memmap(entry, np.uint16, width), _memmap(other, np.uint16, width)
    step = max(1, _CHUNK_ELEMENTS // width)
    diff = norm = 0.0
    for first in range(0, ours.shape[0], step):
        a = bf16_to_float32(np.array(ours[first : first + step]))
        b = bf16_to_float32(np.array(theirs[first : first + step]))
        diff += float(np.square(a - b, dtype=np.float64).sum())
        norm += float(np.square(b, dtype=np.float64).sum())
    return diff, norm


def _relative(diff: float, norm: float) -> float:
    if norm:
        return math.sqrt(diff / norm)
    return math.inf if diff else 0.0


def compare_weights(produced: dict[str, TensorEntry], base: dict[str, TensorEntry], *, jobs: int) -> None:
    """Per tensor group: ||converted - base|| / ||base|| over the group, and the worst single tensor."""
    names = sorted(name for name, entry in produced.items() if entry.dtype == "BF16")
    for name in sorted(set(produced) - set(names)):
        entry, other = produced[name], base[name]
        same = np.array_equal(
            np.memmap(entry.path, dtype="<i8", mode="r", offset=entry.offset, shape=entry.shape),
            np.memmap(other.path, dtype="<i8", mode="r", offset=other.offset, shape=other.shape),
        )
        print(f"{name}: {'equal' if same else 'DIFFERENT'}")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        errors = list(pool.map(_squared_error, [produced[n] for n in names], [base[n] for n in names], chunksize=4))
    groups: dict[str, list[float]] = {}
    for name, (diff, norm) in zip(names, errors):
        stats = groups.setdefault(_group(name), [0.0, 0.0, 0.0, 0])
        stats[0] += diff
        stats[1] += norm
        stats[2] = max(stats[2], _relative(diff, norm))
        stats[3] += 1
    print(f"{'tensor group':90s} {'n':>4s} {'rel err':>9s} {'worst':>9s}")
    for group, (diff, norm, worst, count) in sorted(groups.items()):
        print(f"{group:90s} {count:4d} {_relative(diff, norm):9.5f} {worst:9.5f}")
    total_diff, total_norm = sum(g[0] for g in groups.values()), sum(g[1] for g in groups.values())
    print(f"{'all BF16 tensors':90s} {len(names):4d} {_relative(total_diff, total_norm):9.5f}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-reference", help="save a repo's safetensors headers (no weights)")
    fetch.add_argument("repo")
    fetch.add_argument("out", type=Path)
    for name in ("convert", "verify"):
        sub = commands.add_parser(name)
        if name == "convert":
            sub.add_argument("mlx_dir", type=Path)
        sub.add_argument("out_dir", type=Path)
        sub.add_argument("--reference", type=Path, required=True, help="headers JSON or a directory of the unquantized shards")
        sub.add_argument(
            "--text-only", action="store_true",
            help="the source has no vision tower and no MTP head: convert without them and set language_model_only",
        )
    for name in ("convert", "verify"):
        commands.choices[name].add_argument("--jobs", type=int, default=8)
    commands.choices["convert"].add_argument("--shard-bytes", type=int, default=_SHARD_BYTES)
    commands.choices["verify"].add_argument("--reference-weights", type=Path, help="unquantized shards to measure against")
    graft_command = commands.add_parser("graft", help="add the base checkpoint's vision tower and MTP head")
    graft_command.add_argument("out_dir", type=Path)
    graft_command.add_argument("base_dir", type=Path)
    fp8_command = commands.add_parser("fp8", help="FP8 E4M3 experts and projections with per-channel scales (w8a8_fp8)")
    fp8_command.add_argument("src_dir", type=Path)
    fp8_command.add_argument("out_dir", type=Path)
    fp8_command.add_argument("--jobs", type=int, default=8)
    fp8_command.add_argument("--experts-only", action="store_true", help="leave the projections BF16")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-reference":
            fetch_reference(args.repo, args.out)
        elif args.command == "graft":
            graft(args.out_dir, args.base_dir)
        elif args.command == "fp8":
            fp8(args.src_dir, args.out_dir, jobs=args.jobs, experts_only=args.experts_only)
        elif args.command == "convert":
            convert(args.mlx_dir, args.out_dir, args.reference, text_only=args.text_only, jobs=args.jobs, shard_bytes=args.shard_bytes)
        else:
            verify(
                args.out_dir, args.reference, text_only=args.text_only, reference_weights=args.reference_weights,
                jobs=args.jobs,
            )
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
