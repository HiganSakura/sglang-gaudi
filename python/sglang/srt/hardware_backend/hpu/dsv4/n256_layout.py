"""N256 nibble/scale permutations and the N256 column split, as device-visible ops.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_prefill_moe.py``
(``_i16_little_endian_bytes``, ``restore_n256_mxfp4_u8``, ``restore_n256_scale_u8``) and
``deepseek_v41_prefill_columns.py`` (``restore_expert_columns``,
``permuted_ordered_reduce``).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

These reverse the resident N256 weight layout back to checkpoint order **inside the
graph**.  The reason they exist is stated in the original and is a real Gaudi2 defect, not
a preference:

**`Synapse can execute `Tensor.view(torch.uint8)` in an isolated recipe, but a large
prefill followed by the native C1 recipe leaves that eager reinterpret node with an
invalid internal dtype (524288).**  So `_i16_little_endian_bytes` expands I16 storage to
its little-endian bytes **with integer masks and shifts instead of a reinterpret-cast
node** — same bytes, expressed as ordinary arithmetic, so the produced U8 tensor stays
explicit in the graph and the eager node never appears.

The permutations themselves are bit-level and reproduced exactly:

* `restore_n256_mxfp4_u8` reverses the nibble permutation: split even/odd K columns,
  recombine the low nibble of one with the low nibble of the other (and high with high),
  interleave the two N128 halves, then undo the K-major Q16 permutation **directly in
  U8** rather than packing back to I16 only to reinterpret it again.
* `restore_n256_scale_u8` extracts the original E8M0 plane retained beside the N256 FP8
  offsets — it is *retained*, not recomputed, which is why it can be recovered exactly.
* `restore_expert_columns` undoes the even/odd column separation independently within
  every N256 tile, and `permuted_ordered_reduce` applies it after the fixed-order top-k
  reduction.
"""

from __future__ import annotations

import numpy as np
import torch

_N256 = 256
_N128 = 128
_MXFP4_K_GROUP = 64
_SCALE_K_GROUP = 32


def i16_little_endian_bytes(value: torch.Tensor) -> torch.Tensor:
    """Expand I16 storage bytes without a dtype reinterpret-cast node.

    Synapse can execute ``Tensor.view(torch.uint8)`` in an isolated recipe, but a large
    prefill followed by the native C1 recipe leaves that eager reinterpret node with an
    invalid internal dtype (524288).  Integer masks express the same little-endian bytes
    as normal arithmetic and keep the produced U8 tensor explicit in the graph.
    """
    if value.dtype != torch.int16:
        raise ValueError("byte expansion requires int16 storage")
    low = torch.bitwise_and(value, 255).to(torch.uint8)
    high = torch.bitwise_right_shift(value, 8).to(torch.uint8)
    return torch.stack((low, high), dim=-1).reshape(
        *value.shape[:-1], value.shape[-1] * 2
    )


def restore_n256_mxfp4_u8(q16: torch.Tensor) -> torch.Tensor:
    """Reverse the resident N256 nibble permutation using graph-visible ops."""
    if q16.dtype != torch.int16 or q16.ndim != 3 or q16.shape[-1] % 8192:
        raise ValueError("N256 weights must be I16 [E,N/256,K*64]")
    experts, blocks, stream = q16.shape
    k = stream // _MXFP4_K_GROUP
    packed = i16_little_endian_bytes(q16).reshape(experts, blocks, k, _N128)
    even, odd = packed[:, :, 0::2], packed[:, :, 1::2]
    halves = []
    for half in range(2):
        lane = slice(half * 64, (half + 1) * 64)
        low = (even[..., lane] & 15) | ((odd[..., lane] & 15) << 4)
        high = (even[..., lane] >> 4) | (odd[..., lane] & 240)
        halves.append(
            torch.stack((low, high), dim=-1).reshape(
                experts, blocks, k // 2, _N128
            )
        )
    # Interleave the two original N128 row blocks, then undo their K-major Q16
    # permutation to recover checkpoint-order [E,N,K/2] bytes.
    raw = torch.stack(halves, dim=2).reshape(experts, blocks * 2, k // 2, _N128)
    # ``raw`` is the byte view of the old N128 Q16 tensor.  Apply the inverse Q16
    # permutation directly in U8 instead of packing it back to I16 only to reinterpret it
    # again in ``restore_mxfp4_u8``.
    byte_stream = raw.reshape(experts, blocks * 2, k // 2, 64, 2)
    return (
        byte_stream.permute(0, 1, 3, 4, 2)
        .reshape(experts, blocks * _N256, k // 2)
        .contiguous()
    )


def pack_n256_mxfp4_u8(checkpoint: torch.Tensor) -> torch.Tensor:
    """Pack checkpoint-order U8 ``[E, N, K/2]`` into the resident N256 I16 layout.

    The exact inverse of :func:`restore_n256_mxfp4_u8`, and the reason it exists: the fast token-major expert operators
    address the n256 layout, while this checkpoint ships K128 planes, so reaching them needs a repack
    (``SERVING_PERFORMANCE.md`` 347).  Each step below undoes the matching step of the restorer - the final
    permute/reshape, the halves interleave, the nibble unpacking, and the even/odd split - and
    ``tests/check_n256_roundtrip.py`` proves ``restore(pack(x)) == x`` on this host without a device.
    """
    if checkpoint.dtype != torch.uint8 or checkpoint.ndim != 3:
        raise ValueError("checkpoint-order N256 planes are U8 [E, N, K/2]")
    experts, n, half_k = checkpoint.shape
    if n % _N256:
        raise ValueError(f"N must be a multiple of {_N256}, got {n}")
    blocks = n // _N256
    k = half_k * 2

    # Undo the restorer's final permute/reshape: [E, N, K/2] -> [E, blocks*2, K/2, 64, 2] -> raw
    byte_stream = checkpoint.reshape(experts, blocks * 2, 64, 2, half_k).permute(0, 1, 4, 2, 3)
    raw = byte_stream.reshape(experts, blocks * 2, half_k, _N128)

    # Undo the halves interleave, then the low/high reshape inside each half, then the nibble merge.
    interleaved = raw.reshape(experts, blocks, 2, half_k, _N128)
    evens, odds = [], []
    for half in range(2):
        block = interleaved[:, :, half]
        low, high = block.reshape(experts, blocks, half_k, _N128 // 2, 2).unbind(-1)
        evens.append((low & 15) | ((high & 15) << 4))
        odds.append((low >> 4) | (high & 240))
    even = torch.cat(evens, dim=-1)
    odd = torch.cat(odds, dim=-1)

    packed = torch.empty(experts, blocks, k, _N128, dtype=torch.uint8)
    packed[:, :, 0::2] = even
    packed[:, :, 1::2] = odd
    # bytes -> int16: reshape to the byte count first, then reinterpret (the view halves the last dim).
    return packed.reshape(experts, blocks, k * _N128).view(torch.int16)


def restore_n256_scale_u8(planes: torch.Tensor) -> torch.Tensor:
    """Extract the original E8M0 plane retained beside N256 FP8 offsets."""
    if planes.dtype != torch.int16 or planes.ndim != 3 or planes.shape[-1] % 1024:
        raise ValueError("N256 scale planes must be I16 [E,N/256,K*8]")
    experts, blocks, stream = planes.shape
    k = stream // 8
    original = i16_little_endian_bytes(planes).reshape(
        experts, blocks, k // _SCALE_K_GROUP, 512
    )[..., :_N256]
    return (
        original.reshape(experts, blocks, k // _SCALE_K_GROUP, 2, _N128)
        .permute(0, 1, 3, 4, 2)
        .reshape(experts, blocks * _N256, k // _SCALE_K_GROUP)
        .contiguous()
    )


def pack_n256_scale_u8(scales: torch.Tensor) -> torch.Tensor:
    """Pack an E8M0 plane ``[E, N, K/32]`` into the resident N256 scale layout.

    The inverse of :func:`restore_n256_scale_u8`, and a *different* conversion from the weight packer because scales are
    not nibble-packed: the n256 form keeps each scale byte in an int16 word beside FP8 offsets, and the restorer only
    reads the first ``N256`` columns of each 512-wide slab (``SERVING_PERFORMANCE.md`` 350).  Those columns are the whole
    payload, so this writes them and leaves the rest zero - which round-trips exactly because the restorer ignores them.
    """
    if scales.dtype != torch.uint8 or scales.ndim != 3:
        raise ValueError("E8M0 scales are U8 [E, N, K/32]")
    experts, n, groups = scales.shape
    if n % _N256:
        raise ValueError(f"N must be a multiple of {_N256}, got {n}")
    blocks = n // _N256

    # [E, N, G] -> [E, blocks, 2, 128, G] -> [E, blocks, G, 2, 128] -> [E, blocks, G, 256]
    per_block = scales.reshape(experts, blocks, 2, _N128, groups).permute(0, 1, 4, 2, 3)
    payload = per_block.reshape(experts, blocks, groups, _N256)

    slab = torch.zeros(experts, blocks, groups, 512, dtype=torch.uint8)
    slab[..., :_N256] = payload
    # Bytes -> int16: the stream is K*8 for the restorer, i.e. groups*_SCALE_K_GROUP*8 int16 words.
    k = groups * _SCALE_K_GROUP
    return slab.reshape(experts, blocks, k * 8 * 2).view(torch.int16)


def restore_expert_columns(value: torch.Tensor) -> torch.Tensor:
    """Undo even/odd column separation independently within every N256 tile."""
    return value.reshape(-1, 2, _N128).transpose(1, 2).reshape(value.shape)


def permuted_ordered_reduce(value: torch.Tensor) -> torch.Tensor:
    """Fixed-order top-k reduction, then undo the N256 column split."""
    from sglang.srt.hardware_backend.hpu.dsv4.grouped_ops import ordered_reduce

    return restore_expert_columns(ordered_reduce(value))


def restore_expert(q, planes):
    """Recover the exact N128 Q16/S16 bytes for compatibility validation (numpy).

    The NumPy counterpart of :func:`restore_n256_mxfp4_u8` and
    :func:`restore_n256_scale_u8` — that pair is the in-graph torch path, this is the
    validation path, so the two can be compared byte for byte.
    """
    if q.dtype != np.dtype("<i2") or planes.dtype != np.dtype("<i2") or q.ndim != 2:
        raise ValueError("N256 storage must use rank-two I16 expert tensors")
    blocks, stream = q.shape
    k = stream // 64
    if stream % 8192 or planes.shape != (blocks, k * 8):
        raise ValueError("Invalid N256/K128 dimensions")
    packed = q.view(np.uint8).reshape(blocks, k, 128)
    raw = np.empty((blocks * 2, k // 2, 128), dtype=np.uint8)
    for half in range(2):
        even = packed[:, 0::2, half * 64 : (half + 1) * 64]
        odd = packed[:, 1::2, half * 64 : (half + 1) * 64]
        raw[half::2, :, 0::2] = (even & 15) | ((odd & 15) << 4)
        raw[half::2, :, 1::2] = (even >> 4) | (odd & 240)
    original = planes.view(np.uint8).reshape(blocks, k // 32, 512)[..., :256]
    codes = (
        original.reshape(blocks, k // 32, 2, 128)
        .transpose(0, 2, 1, 3)
        .reshape(blocks * 2, k // 32 * 128)
    )
    return raw.view("<i2").reshape(blocks * 2, k * 32), (codes.astype("<u2") << 7)


def runtime_specs(shard) -> dict:
    """The runtime N256 layouts implied by a prepared source shard's catalogue.

    ``shard.catalog`` maps tensor names to sources with ``dtype`` and ``shape``.  Only
    mainline expert ``_q16`` tensors produce specs; a shard with none is an error rather
    than an empty plan, because an empty plan would silently disable the N256 path.
    """
    specs = {}
    for name, source in shard.catalog.items():
        if (
            not name.startswith("layers.")
            or ".ffn.experts." not in name
            or not name.endswith("_q16")
        ):
            continue
        prefix = name.removesuffix("_q16")
        experts, blocks, stream = source.shape
        scale = shard.catalog[prefix + "_s16"]
        if (
            blocks % 2
            or stream % 4096
            or source.dtype != "I16"
            or scale.dtype != "BF16"
            or scale.shape != (experts, blocks, stream // 8)
        ):
            raise ValueError("Runtime N256 shard requires the original K128 expert layout")
        specs[name] = {"dtype": "I16", "shape": [experts, blocks // 2, stream * 2]}
        specs[prefix + "_s16"] = {
            "dtype": "I16",
            "shape": [experts, blocks // 2, stream // 4],
        }
        specs[prefix + "_fp8_channel"] = {
            "dtype": "BF16",
            "shape": [experts, blocks // 2, 256],
        }
    if not specs:
        raise ValueError("No mainline experts in the prepared source shard")
    return specs
