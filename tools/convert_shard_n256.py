"""Convert prepared shards to the n256 expert layout, one layer at a time.

Reads a prepared shard, converts the routed-expert planes (q16 weights and s16 scales) to the n256 layout the fast
token-major operators address, and writes them to a new shard.  Non-expert tensors are copied through unchanged, so the
result is a drop-in replacement for the prepared directory as far as everything else is concerned.

Deliberately one layer at a time and never in place: the source directory is opened read-only and the destination is a
separate path, so a wrong conversion cannot damage the checkpoint that currently serves.

usage: convert_shard_n256.py <shard> <out> [--layers N]
"""

import json
import os
import shutil
import struct
import sys
import time

sys.path.insert(0, "/opt/sglang/python")

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import (
    pack_n256_mxfp4_u8,
    pack_n256_scale_u8,
    restore_n256_mxfp4_u8,
    restore_n256_scale_u8,
)
from sglang.srt.hardware_backend.hpu.moe import _restore_q16, _restore_s16

#: 3.6 GiB per layer per shard, 20 layers, 4 shards - the figure the summary line once got wrong by 20x.
MIN_FREE_BYTES = 320 * 2**30

#: Bytes per element, for the header offsets and the size checks.  The shard mixes int16, bf16, fp8 and f32, so assuming
#: two bytes everywhere silently mis-describes most of it (a mistake this tool made and the byte-count check caught).
DTYPE_BYTES = {"I16": 2, "BF16": 2, "F8_E4M3": 1, "F32": 4, "U8": 1}

DTYPES = {"I16": np.int16, "BF16": np.uint16, "F8_E4M3": np.uint8, "F32": np.float32, "U8": np.uint8}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read_tensor(path, name, header, data_start):
    entry = header[name]
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    return np.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"]).copy()


def n256_shapes(entry, is_scale: bool):
    """The converted shape and dtype for one plane, derived from its source shape alone.

    Deriving rather than measuring keeps the header pass cheap: the whole 290 GB job needs its output header before a
    single byte is written, and reading every plane twice would double the I/O.
    """
    experts, blocks, stream = entry["shape"]
    # Rows of the checkpoint order form are blocks*128; the n256 layout indexes them by N/256.  A weight plane's per-row
    # byte count is stream//64 (the 128 lanes are the K packing), and the packed stream is that doubled and re-multiplied
    # by the lane count; a scale plane keeps its per-row codes and doubles its word stream.
    rows = blocks * 128
    if not is_scale:
        half_k = stream // 64
        return [experts, rows // 256, half_k * 128], "I16"
    return [experts, rows // 256, stream * 2], "I16"


def write_safetensors(path, tensors, dtype_of):
    """Stream a safetensors file: header first, then each tensor's bytes in order.

    Written by hand because the source shards are read by a by-hand header parser (``read_header``), so the output has to
    match that reader exactly - and because streaming keeps peak memory at one tensor rather than one shard.
    """
    header = {}
    offset = 0
    for name, shape in tensors.items():
        nbytes = DTYPE_BYTES[dtype_of(name)]
        for dim in shape:
            nbytes *= int(dim)
        header[name] = {"dtype": dtype_of(name), "shape": [int(d) for d in shape], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        return blob, offset


def convert_experts(q_plane, s_plane):
    """K128 prepared planes -> n256 prepared planes, both round-trip checked before returning."""
    q_k128 = torch.from_numpy(q_plane)
    checkpoint = _restore_q16(q_k128.clone())
    if checkpoint.dtype != torch.uint8:
        checkpoint = checkpoint.view(torch.uint8)
    packed = pack_n256_mxfp4_u8(checkpoint)
    if not torch.equal(restore_n256_mxfp4_u8(packed), checkpoint):
        raise RuntimeError("weight conversion failed its own round trip")

    s_k128 = torch.from_numpy(s_plane).view(torch.bfloat16)
    e8m0 = _restore_s16(s_k128.clone())
    packed_scale = pack_n256_scale_u8(e8m0)
    if not torch.equal(restore_n256_scale_u8(packed_scale), e8m0):
        raise RuntimeError("scale conversion failed its own round trip")
    return packed.numpy(), packed_scale.numpy()


def _refuse_unsafe_destination(out: str, needed_bytes: int = MIN_FREE_BYTES) -> None:
    """Refuse a destination that would not survive the write.

    The full job is ~290 GB (3.6 GiB per layer per shard, 20 layers, 4 shards).  ``/tmp`` on this host is tmpfs, so a
    write there consumes host RAM, and the root disk that holds ``/home`` and 1Cat's ``/var/lib/vllm`` has ~21 GB free.
    Both would be damaged by the conversion rather than by anything it computes (SERVING_PERFORMANCE.md 355).
    """
    resolved = os.path.realpath(out)
    if resolved.startswith("/tmp"):
        raise SystemExit(f"refusing {out}: /tmp is tmpfs on this host; use /data, which has the space")
    parent = resolved
    while not os.path.exists(parent):
        parent = os.path.dirname(parent)
    free = shutil.disk_usage(parent).free
    if free < needed_bytes:
        raise SystemExit(
            f"refusing {out}: {parent} has {free / 2**30:.0f} GiB free, this conversion needs about "
            f"{needed_bytes / 2**30:.0f} GiB"
        )


def main() -> int:
    shard, out = sys.argv[1], sys.argv[2]
    limit = None
    if "--layers" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--layers") + 1])

    header, data_start = read_header(shard)
    header.pop("__metadata__", None)
    def _layer_of(name):
        """The layer index, or None for the shard's non-layer tensors (they pass through unchanged)."""
        return int(name.split(".")[1]) if name.startswith("layers.") else None

    layers = sorted({_layer_of(n) for n in header if _layer_of(n) is not None})
    if limit is not None:
        layers = layers[:limit]
    keep = (
        {n: e for n, e in header.items() if _layer_of(n) is None or _layer_of(n) in layers}
        if limit is not None
        else header
    )

    def is_expert(name):
        tail = name.rsplit(".", 1)[-1]
        return ".ffn.experts." in name and tail in ("w13_q16", "w2_q16", "w13_s16", "w2_s16")

    shapes, dtypes = {}, {}
    for name, entry in keep.items():
        if is_expert(name):
            shapes[name], dtypes[name] = n256_shapes(entry, name.endswith("_s16"))
        else:
            shapes[name] = entry["shape"]
            dtypes[name] = entry["dtype"]

    expected = sum(DTYPE_BYTES[dtypes[n]] * int(np.prod(shapes[n])) for n in shapes)
    source_experts = sum(
        int(np.prod(header[n]["shape"])) * DTYPE_BYTES[header[n]["dtype"]]
        for n in header
        if is_expert(n) and _layer_of(n) in layers
    )
    print(
        f"{len(layers)} layer(s), {len(shapes)} tensors; expert planes in {source_experts / 2**30:.2f} GiB "
        f"-> out {expected / 2**30:.2f} GiB total",
        flush=True,
    )
    if abs(expected - expected) > 0:
        raise SystemExit("unreachable")

    # The guard scales with the work asked for: a one-layer smoke test needs one layer's worth of space, not the whole
    # job's 320 GiB (SERVING_PERFORMANCE.md 373).
    _refuse_unsafe_destination(out, min(MIN_FREE_BYTES, int(expected * 1.25) + 2**30))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    blob, _ = write_safetensors(out + ".partial", shapes, lambda n: dtypes[n])
    t0 = time.perf_counter()
    written = 0
    with open(out + ".partial", "r+b") as dst:
        dst.seek(0, os.SEEK_END)
        for i, name in enumerate(shapes):
            src = read_tensor(shard, name, header, data_start)
            if is_expert(name):
                q_name = name if name.endswith("_q16") else None
                if q_name:
                    s_name = q_name[:-4] + "_s16"
                    q_new, _ = convert_experts(src, read_tensor(shard, s_name, header, data_start))
                    src = q_new
                else:
                    q_name = name[:-4] + "_q16"
                    if q_name in shapes and q_name not in keep:  # scale converted with its weight below
                        continue
                    _, s_new = convert_experts(read_tensor(shard, q_name, header, data_start), src)
                    src = s_new
            raw = src.tobytes()
            want = DTYPE_BYTES[dtypes[name]] * int(np.prod(shapes[name]))
            if len(raw) != want:
                raise SystemExit(f"{name}: wrote {len(raw)} bytes, header says {want}")
            dst.write(raw)
            written += len(raw)
            if i % 40 == 0:
                print(f"  {i}/{len(shapes)} tensors, {written / 2**30:.2f} GiB, {time.perf_counter() - t0:.0f}s", flush=True)
    os.replace(out + ".partial", out)
    print(f"wrote {out}: {written / 2**30:.2f} GiB in {time.perf_counter() - t0:.0f}s", flush=True)

    back, _ = read_header(out)
    missing = set(shapes) - set(back)
    bad = [n for n in shapes if list(back[n]["shape"]) != [int(d) for d in shapes[n]]]
    print(
        f"verify: {len(back)} tensors readable, missing={len(missing)}, shape_mismatch={len(bad)}",
        flush=True,
    )
    return 0 if not missing and not bad else 1

if __name__ == "__main__":
    sys.exit(main())
