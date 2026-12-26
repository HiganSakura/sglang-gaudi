"""Two-bit experts: each MXFP4 group of 32 refitted to four levels, kept inside the MXFP4 encoding.

A 2.25-bit expert is a 2-bit code a weight plus the group's E8M0 byte, which is half an MXFP4 expert's 4.25 bits, so a
card holds twice the experts a layer.  Every grid here is a pair of E2M1 magnitudes ``(m1, m2)`` with a sign, so the
refitted group is still valid MXFP4: the K128 planes keep their shape and every existing operator decodes them, which is
what measures the quality before a 2-bit operator exists.  A group picks its grid family (a selector the 2-bit planes
keep in spare bits of the scale byte) and its exponent shift ``d`` (new code = old code + d) by least squared error over
its 32 values, in the units of the checkpoint's own MXFP4 (no calibration data).

K128 layout (``n256_prepare.channel_scales``): ``q16`` [blocks, stream] int16 viewed as bytes [blocks, groups, 16, 128]
holds, for block ``b``, group ``g`` and column ``c``, the 32 nibbles of one scale group in ``[b, g, :, c]``; ``s16``
[blocks, stream / 8] holds that group's E8M0 code shifted left by 7.
"""

from __future__ import annotations

import json
import os

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import E2M1_VALUES

# (m1, m2) as E2M1 magnitude codes: 0, .5, 1, 1.5, 2, 3, 4, 6 are codes 0..7.  The shift covers every scale, so (1, 3)
# stands for (0.5, 1.5) and (2, 6) as well.
FAMILIES = {
    "r3": (2, 5),  # 1, 3: uniform, the Lloyd-Max ratio for a Gaussian is 3.3
    "r8/3": (3, 6),  # 1.5, 4: a half-octave between r3's scales
    "r2": (2, 4),  # 1, 2
    "r4": (2, 6),  # 1, 4
    "r4h": (3, 7),  # 1.5, 6: a half-octave between r4's scales
    "r6": (1, 5),  # 0.5, 3
    "ternary": (0, 2),  # 0, 1: one of the four codes is spare
}

_SHIFTS = np.arange(-4, 4)
# The FP8 decode operators need every nonzero group within 5 octaves under its row's channel scale
# (``n256_prepare.channel_scales``); a refit may raise the row's scale by one octave.
_FP8_GROUP_FLOOR = -5 - 1


def _tables(families: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per (nibble, choice): squared error and the new nibble; per choice: its shift and family index."""
    magnitude = np.abs(E2M1_VALUES[:16]).astype(np.float64)
    sign = np.arange(16) & 8
    choices = [(f, int(d)) for f in range(len(families)) for d in _SHIFTS]
    error = np.empty((16, len(choices)))
    nibble = np.empty((16, len(choices)), dtype=np.uint8)
    for column, (family, shift) in enumerate(choices):
        low, high = FAMILIES[families[family]]
        levels = np.array([abs(E2M1_VALUES[low]), abs(E2M1_VALUES[high])]) * 2.0**shift
        nearest = np.abs(magnitude[:, None] - levels[None, :]).argmin(1)
        error[:, column] = (magnitude - levels[nearest]) ** 2  # in units of the old scale
        code = np.where(nearest == 0, low, high)
        # A zero level has no sign; every other level keeps the weight's.
        nibble[:, column] = np.where(code == 0, 0, code | sign)
    shifts = np.array([shift for _, shift in choices])
    family_of = np.array([family for family, _ in choices])
    return error, nibble, shifts, family_of


def refit_k128(q16: np.ndarray, s16: np.ndarray, families: tuple[str, ...] = ("r3",)) -> tuple[np.ndarray, np.ndarray, dict]:
    """One expert projection's K128 planes refitted to two bits a weight; returns (q16, s16, stats)."""
    if q16.dtype != np.dtype("<i2") or s16.dtype not in (np.dtype("<u2"), np.dtype("<i2")) or q16.ndim != 2:
        raise ValueError("a two-bit refit takes one K128 Q16/S16 expert projection")
    blocks, stream = q16.shape
    groups = stream // 1024
    raw = q16.view(np.uint8).reshape(blocks, groups, 16, 128)
    codes = (s16.view("<u2").reshape(blocks, groups, 128) >> 7).astype(np.int32)
    nibbles = np.stack((raw & 15, raw >> 4), axis=2).reshape(blocks, groups, 32, 128)
    # Each group's histogram over the 16 nibbles: the error of every choice is one product with the table.
    index = np.moveaxis(nibbles, 2, -1)
    flat = (np.arange(blocks * groups * 128).reshape(blocks, groups, 128)[..., None] * 16 + index).reshape(-1)
    counts = np.bincount(flat, minlength=blocks * groups * 128 * 16).reshape(blocks, groups, 128, 16).astype(np.float64)

    error, new_nibble, shifts, family_of = _tables(tuple(families))
    # Error in the checkpoint's real units: a group's squared error scales with its old scale squared.
    cost = counts @ error * (4.0 ** (codes - 127).astype(np.float64))[..., None]
    new_codes = codes[..., None] + shifts
    floor = _row_floor(nibbles, codes)
    allowed = (new_codes >= 2) & (new_codes <= 254) & (new_codes >= floor[:, None, :, None])
    nonzero = counts[..., 1:8].sum(-1) + counts[..., 9:16].sum(-1) > 0
    allowed |= ~nonzero[..., None] & (new_codes >= 2) & (new_codes <= 254)
    cost = np.where(allowed, cost, np.inf)
    best = cost.argmin(-1)
    if not np.isfinite(np.take_along_axis(cost, best[..., None], -1)).all():
        raise ValueError("a group has no two-bit grid inside the FP8 decoder's range")

    out_nibbles = new_nibble[index, best[..., None]]  # [blocks, groups, 128, 32]
    out_nibbles = np.moveaxis(out_nibbles, -1, 2).reshape(blocks, groups, 2, 16, 128)
    out_raw = (out_nibbles[:, :, 0] | (out_nibbles[:, :, 1] << 4)).astype(np.uint8)
    out_codes = (codes + shifts[best]).astype("<u2") << 7
    stats = {
        "groups": int(best.size),
        "relative_mse": float(
            np.take_along_axis(cost, best[..., None], -1).sum()
            / (counts @ np.abs(E2M1_VALUES[:16].astype(np.float64)) ** 2 * 4.0 ** (codes - 127)).sum()
        ),
        "family_share": np.bincount(family_of[best].reshape(-1), minlength=len(families)) / best.size,
    }
    return out_raw.reshape(blocks, stream * 2).view("<i2"), out_codes.reshape(s16.shape).view(s16.dtype), stats


def _row_floor(nibbles: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """[blocks, 128]: the lowest code a nonzero group of each output row may take (``_FP8_GROUP_FLOOR``)."""
    magnitude = (nibbles & 7).max(2)  # [blocks, groups, 128]
    # ceil(log2(E2M1[code] / 240)), as channel_scales computes the row's channel exponent.
    offsets = np.array([-32000, -8, -7, -7, -6, -6, -5, -5])
    exponent = (codes - 127 + offsets[magnitude]).max(1)
    return exponent + 127 + _FP8_GROUP_FLOOR


#: The grid pair the planes encode in one bit: E2M1 codes (2, 6) = {1, 4} and (3, 7) = {1.5, 6} (the measured choice,
#: within 1% of four families' error).
Q2_FAMILIES = ("r4", "r4h")


def prepare_expert_q2(q16: np.ndarray, s16: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One refit K128 projection (``refit_k128(..., Q2_FAMILIES)``) as the two-bit N256 planes.

    Returns int8 ``q`` [N/256, K*64], int8 ``planes`` [N/256, K*8] and the BF16 channel bits [N/256, 256], the layout
    ``deepseek_v41_expert_n256_q2_fp8_gaudi2.c`` reads.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import restore_q16, restore_s16
    from sglang.srt.hardware_backend.hpu.dsv4.n256_prepare import channel_scales

    blocks, stream = q16.shape
    n, k = blocks * 128, stream // 32
    if n % 256 or k % 32:
        raise ValueError("two-bit N256 planes need N a multiple of 256 and K of 32")
    nibbles = restore_q16(q16, (n, k))
    nibbles = np.stack((nibbles & 15, nibbles >> 4), axis=-1).reshape(n, k)
    magnitude = nibbles & 7
    if not np.isin(magnitude, (2, 3, 6, 7)).all():
        raise ValueError("the planes hold a level outside the two-bit grids; refit them first")
    grid = (magnitude & 1).reshape(n, k // 32, 32)
    if (grid != grid[..., :1]).any():
        raise ValueError("a group mixes the two grids")
    codes = ((magnitude >> 2) & 1) | ((nibbles >> 3) << 1)  # bit 0 magnitude, bit 1 sign
    # [n, k] -> [blocks256, groups, part, t, lane] -> one byte per (block, group, part, lane).
    packed = codes.reshape(n // 256, 256, k // 32, 8, 4).transpose(0, 2, 3, 4, 1).astype(np.uint8)
    packed = packed[:, :, :, 0] | (packed[:, :, :, 1] << 2) | (packed[:, :, :, 2] << 4) | (packed[:, :, :, 3] << 6)
    q = np.ascontiguousarray(packed).reshape(n // 256, k * 64).view(np.int8)

    channel, _ = channel_scales(q16, s16.view("<u2"))
    e8m0 = restore_s16(s16.view("<u2"), (n, k)).astype(np.int16)  # [n, k/32]
    channel_code = (channel.reshape(n) >> 7).astype(np.int16)
    delta = ((e8m0 - channel_code[:, None]) * 8).astype(np.uint8) | grid[..., 0].astype(np.uint8)
    planes = np.ascontiguousarray(delta.reshape(n // 256, 256, k // 32).transpose(0, 2, 1)).reshape(n // 256, k * 8)
    return q, planes.view(np.int8), channel.reshape(n // 256, 256)


def decode_q2_fp8_bytes(q: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """The kernel's arithmetic in NumPy: E4M3 bytes [N, K] (before the channel scale) of one projection's planes."""
    from sglang.srt.hardware_backend.hpu.moe import _MXFP4_FP8_E4M3_BITS

    table = np.array(_MXFP4_FP8_E4M3_BITS[:16], dtype=np.uint8)
    blocks, width = q.shape
    k = width // 64
    packed = q.view(np.uint8).reshape(blocks, k // 32, 8, 256)
    meta = planes.view(np.uint8).reshape(blocks, k // 32, 1, 1, 256)
    codes = np.stack([(packed >> (2 * t)) & 3 for t in range(4)], axis=3)  # [blocks, groups, part, t, lane]
    nibble = (codes << 2) | 2 | (meta & 1)
    encoded = (table[nibble].astype(np.uint16) + (meta & 0xF8)).astype(np.uint8)
    return encoded.transpose(0, 4, 1, 2, 3).reshape(blocks * 256, k)


def _expert_q2(read, layer: int, expert: int) -> tuple[np.ndarray, ...]:
    """One checkpoint expert as two-bit N256 planes: (q13, s13, c13, q2, s2, c2)."""
    from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16

    def projection(leaves: tuple[str, ...]):
        prefix = f"layers.{layer}.ffn.experts.{expert}"
        weight = np.concatenate([read(f"{prefix}.{leaf}.weight").view(np.uint8) for leaf in leaves])
        scale = np.concatenate([read(f"{prefix}.{leaf}.scale").view(np.uint8) for leaf in leaves])
        q16, shape = prepare_q16(weight)
        s16, _ = prepare_s16(scale, shape)
        refit_q, refit_s, _ = refit_k128(q16, s16, Q2_FAMILIES)
        return prepare_expert_q2(refit_q, refit_s)

    # The fused plane stacks gate then up, as the raw pages do (``raw_pages._STACKED_PLANES``).
    return (*projection(("w1", "w3")), *projection(("w2",)))


def _expert_q4(read, layer: int, expert: int) -> tuple[np.ndarray, ...]:
    """One checkpoint expert at its own MXFP4 as N256 planes, the bytes ``moe.n256_planes`` makes on the card."""
    from sglang.srt.hardware_backend.hpu.dsv4.checkpoint_layout import prepare_q16, prepare_s16
    from sglang.srt.hardware_backend.hpu.dsv4.n256_prepare import prepare_expert

    def projection(leaves: tuple[str, ...]):
        prefix = f"layers.{layer}.ffn.experts.{expert}"
        weight = np.concatenate([read(f"{prefix}.{leaf}.weight").view(np.uint8) for leaf in leaves])
        scale = np.concatenate([read(f"{prefix}.{leaf}.scale").view(np.uint8) for leaf in leaves])
        q16, shape = prepare_q16(weight)
        s16, _ = prepare_s16(scale, shape)
        return prepare_expert(q16, s16.view("<u2"))

    return (*projection(("w1", "w3")), *projection(("w2",)))


def window_q2_planes(read, layer: int, experts: list, *, two_bit: bool = True, workers: int = 16) -> dict:
    """A layer's window of checkpoint experts as N256 planes (two-bit, or the checkpoint's four), named as
    ``moe.N256_PLANE_NAMES``."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    convert = _expert_q2 if two_bit else _expert_q4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        converted = list(pool.map(lambda expert: convert(read, layer, expert), experts))

    def stacked(index: int) -> torch.Tensor:
        return torch.from_numpy(np.stack([planes[index] for planes in converted]))

    def channel(index: int) -> torch.Tensor:
        return torch.from_numpy(np.stack([planes[index] for planes in converted]).view(np.int16)).view(torch.bfloat16)

    return {
        "w13_weight": stacked(0),
        "w13_weight_scale_inv": stacked(1),
        "w13_fp8_channel": channel(2),
        "w2_weight": stacked(3),
        "w2_weight_scale_inv": stacked(4),
        "w2_fp8_channel": channel(5),
    }


def _convert_layer(raw_dir: str, layer: int, experts: list, two_bit: bool = True) -> int:
    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
        _short_decoder_scales,
        _window_cache,
        _write_window_cache,
    )
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards

    path, key = _window_cache(raw_dir, layer, experts, two_bit=two_bit)
    if os.path.exists(path):
        return 0
    index = json.load(open(os.path.join(raw_dir, "model.safetensors.index.json")))["weight_map"]
    read = MappedShards(raw_dir, index)
    if not two_bit and not _short_decoder_scales(read, layer, experts):
        raise ValueError(f"layer {layer}: a scale code outside the FP8 operators' short decoder")
    planes = window_q2_planes(read, layer, experts, two_bit=two_bit, workers=4)
    _write_window_cache(path, key, planes, list(experts))
    return len(experts)


def _convert_expert_parallel(raw_dir: str, ranks: int, layers: int, processes: int) -> None:
    """Every card's window under expert parallelism over ``ranks`` cards: card ``r`` holds the contiguous ``r``-th
    share of each layer, two-bit except ``_FOUR_BIT_LAYERS`` (``host_tier.install_expert_windows`` reads these)."""
    from concurrent.futures import ProcessPoolExecutor

    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import _FOUR_BIT_LAYERS, ep_window

    index = json.load(open(os.path.join(raw_dir, "model.safetensors.index.json")))["weight_map"]
    experts = sum(1 for name in index if name.startswith("layers.0.ffn.experts.") and name.endswith(".w1.weight"))
    with ProcessPoolExecutor(max_workers=processes) as pool:
        jobs = {
            (rank, layer): pool.submit(
                _convert_layer, raw_dir, layer, ep_window(rank, ranks, experts), layer not in _FOUR_BIT_LAYERS
            )
            for rank in range(ranks)
            for layer in range(layers)
        }
        for (rank, layer), job in jobs.items():
            print(f"rank {rank} layer {layer}: {job.result()} experts converted", flush=True)


def main() -> None:
    """Fill the two-bit window caches ahead of a boot: one card's frozen windows (``--slots``, the MXFP4 slot count the
    budget buys, the boot log's "buys N of 384 experts a layer"), or every card's under ``--ep`` cards."""
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
        _FOUR_BIT_LAYERS,
        _Q2_EXPERTS_PER_SLOT,
        _demanded_window,
        _read_demand,
        write_frozen_windows,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--ep", type=int)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--processes", type=int, default=20)
    args = parser.parse_args()
    if (args.slots is None) == (args.ep is None):
        parser.error("give one of --slots (one card) and --ep (expert parallelism)")
    if args.ep is not None:
        _convert_expert_parallel(args.raw, args.ep, args.layers, args.processes)
        return
    demand = _read_demand(args.raw)
    width = args.slots * _Q2_EXPERTS_PER_SLOT
    windows = {layer: _demanded_window(demand.get(layer), width) for layer in range(args.layers)}
    four_bit = {layer: _demanded_window(demand.get(layer), args.slots) for layer in sorted(_FOUR_BIT_LAYERS)}
    # Recorded before converting: a boot takes these sets, not the demand ranking of the moment.
    print(f"windows recorded at {write_frozen_windows(args.raw, args.slots, windows, four_bit)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        jobs = {layer: pool.submit(_convert_layer, args.raw, layer, window) for layer, window in windows.items()}
        for layer, job in jobs.items():
            print(f"layer {layer}: {job.result()} experts converted", flush=True)


if __name__ == "__main__":
    main()
