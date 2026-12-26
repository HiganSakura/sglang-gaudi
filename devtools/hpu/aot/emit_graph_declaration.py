#!/usr/bin/env python3
"""Emit a Synapse graph declaration from a small spec, for json_tests to compile.

`json_tests playback --compilation-mode graph` compiles a JSON graph
declaration, and it is the vendor's own path, so the AOT assembly should be
written against it rather than against a hand-rolled builder. What it needs is
tedious to write by hand and easy to get wrong -- `strides` are ndims + 1 byte
values, `max_shape` and `min_shape` are separate fields, and dimensions are
reversed relative to torch.

The spec is a small text format:

    # tensor   name   torch-shape   dtype   [section]
    tensor  x     1x5120   bf16   4
    tensor  w     5120     bf16   5
    tensor  out   1x32768  bf16   6

    # node   guid   inputs -> outputs   [params]
    node  custom_deepseek_v41_attention_norm_bf16_gaudi2  x,w -> out  f32=1e-20

Shapes are written the way torch reports them; they are reversed on the way
out, which is the rule that took a round to find. Sections default to one per
tensor.

    A tensor's shape is the extent this graph uses. `max=<shape>` raises only
    the declared maximum, which is what the glue checks:

        tensor query 1x4096 bf16 18 max=1x16384

    Synapse's `maxSizes` is a maximum, so a kernel built for 32 heads can be
    given 8 -- but only if the declaration says 32.

    python emit_graph_declaration.py spec.txt > graph.json
"""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass, field

DTYPE_SIZES = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "i16": 2,
    "i8": 1,
    "u8": 1,
    "fp8": 1,
}

# Our dtype names -> the spellings json_tests accepts. These are *not* the
# torch names: it rejects "bfloat16" with "Unknown data type string" and wants
# "bf16", which is how the vendor's own JSON samples write it.
DTYPE_NAMES = {
    "f32": "float32",
    "f16": "float16",
    "bf16": "bf16",
    "i32": "int32",
    "i16": "int16",
    "i8": "int8",
    "u8": "uint8",
    "fp8": "fp8_143_t",
}


@dataclass
class Tensor:
    name: str
    shape: list[int]
    dtype: str
    section: int
    #: The shape the kernel is told it may receive, when that is larger than
    #: the one this graph uses. Synapse declares a maximum and a minimum and
    #: the glue checks the **maximum**, so a kernel supporting 32 heads can
    #: still be given 8 -- but only if the declaration says 32.
    max_shape: list[int] | None = None


@dataclass
class Node:
    guid: str
    inputs: list[str]
    outputs: list[str]
    params: list = field(default_factory=list)


def parse_shape(text: str) -> list[int]:
    return [int(part) for part in text.lower().split("x") if part]


def parse_params(tokens: list[str]) -> list[int]:
    """`f32=1e-20` and `i32=1` pairs become the node's params, as raw bytes.

    **The JSON's `params` is a byte array**, not a list of numbers. The loader
    in `synapse/tests/json_tests/graph_loader.cpp` reads it as

        std::vector<uint8_t> params = json_utils::get(n, "params");

    and hands it to `synNodeCreate` as the user-params blob, so it has to be the
    little-endian bytes of whatever struct the kernel's `GetGcDefinitions`
    casts it to -- for `kv_norm_rope`, two floats; for `gemm`, the two bytes of
    `synGEMMParams`. Writing `[1e-20, 0.00078125]` produces a two-byte blob of
    0 and 0, and a compile failure that names nothing.
    """
    packed = bytearray()
    for token in tokens:
        if "=" not in token:
            raise SystemExit(f"param {token!r} is not type=value")
        kind, _, value = token.partition("=")
        if kind == "f32":
            packed += struct.pack("<f", float(value))
        elif kind == "i32":
            packed += struct.pack("<i", int(value))
        elif kind == "u8":
            packed.append(int(value) & 0xFF)
        else:
            raise SystemExit(f"unknown param type {kind!r}")
    return list(packed)


def strides_for(shape: list[int], element_bytes: int) -> list[int]:
    """ndims + 1 byte values: element size, then the running product."""
    out = [element_bytes]
    running = element_bytes
    for dim in shape:
        running *= dim
        out.append(running)
    return out


def parse(path: str) -> tuple[list[Tensor], list[Node]]:
    tensors: list[Tensor] = []
    nodes: list[Node] = []
    with open(path) as handle:
        for lineno, raw in enumerate(handle, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if parts[0] == "tensor":
                if len(parts) < 4:
                    raise SystemExit(f"{path}:{lineno}: tensor needs name shape dtype")
                section = 4 + len(tensors)
                declared_max = None
                for token in parts[4:]:
                    if token.startswith("max="):
                        declared_max = parse_shape(token[4:])
                    else:
                        section = int(token)
                tensors.append(
                    Tensor(
                        parts[1],
                        parse_shape(parts[2]),
                        parts[3],
                        section,
                        declared_max,
                    )
                )
            elif parts[0] == "node":
                if len(parts) < 4 or "->" not in parts:
                    raise SystemExit(f"{path}:{lineno}: node needs guid in -> out")
                arrow = parts.index("->")
                guid = parts[1]
                inputs = [n for n in ",".join(parts[2:arrow]).split(",") if n]
                # Everything after the arrow is the output list, then params.
                tail = parts[arrow + 1 :]
                outputs = [n for n in tail[0].split(",") if n]
                nodes.append(Node(guid, inputs, outputs, parse_params(tail[1:])))
            else:
                raise SystemExit(f"{path}:{lineno}: unknown directive {parts[0]!r}")
    return tensors, nodes


def emit(tensors: list[Tensor], nodes: list[Node]) -> dict:
    known = {tensor.name: tensor for tensor in tensors}
    for node in nodes:
        for name in node.inputs + node.outputs:
            if name not in known:
                raise SystemExit(f"node {node.guid} names an undeclared tensor {name!r}")

    entries = []
    for tensor in tensors:
        size = DTYPE_SIZES.get(tensor.dtype)
        if size is None:
            raise SystemExit(f"unknown dtype {tensor.dtype!r} on {tensor.name}")
        # Synapse dimensions are innermost-first, the reverse of torch's. The
        # declared shape is the minimum -- the extent this graph actually uses
        # -- and max= raises only the maximum, which is what the glue checks.
        synapse_shape = list(reversed(tensor.shape))
        synapse_max = list(
            reversed(tensor.max_shape if tensor.max_shape else tensor.shape)
        )
        entries.append(
            {
                "allow_permutation": False,
                "dtype": DTYPE_NAMES[tensor.dtype],
                "external": False,
                "graph_index": 0,
                "is_const": False,
                "max_shape": synapse_max,
                "min_shape": synapse_shape,
                "name": tensor.name,
                "permutation": [],
                "persistent": True,
                "rmw_section": False,
                "strides": strides_for(synapse_shape, size),
                "type": "DATA_TENSOR",
                "user_mem_offset": 0,
                "user_mem_section_index": [tensor.section],
            }
        )

    node_entries = []
    for index, node in enumerate(nodes, start=1):
        node_entries.append(
            {
                "blocking_nodes": [],
                "graph_index": 0,
                "guid": node.guid,
                "id": index,
                "input_layouts": [],
                "input_tensors": node.inputs,
                "name": f"/{node.guid}/{index}",
                "output_layouts": [],
                "output_tensors": node.outputs,
                "params": node.params,
            }
        )

    return {
        "graphs": [
            {"group": 0, "name": "aot_decl", "nodes": node_entries, "tensors": entries}
        ],
        "name": "aot",
        "version": 4,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    tensors, nodes = parse(argv[1])
    json.dump(emit(tensors, nodes), sys.stdout, indent=1)
    sys.stdout.write("\n")
    print(
        f"# {len(tensors)} tensors, {len(nodes)} nodes",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
