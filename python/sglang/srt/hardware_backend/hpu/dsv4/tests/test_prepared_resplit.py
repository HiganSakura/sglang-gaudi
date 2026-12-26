"""Prove the TP2 -> TP4 resplit against the raw checkpoint, byte for byte.

The prepared directory is sharded for TP2 x PP2.  sglang cannot express pipeline parallelism, so the reachable
configuration is TP4 on four cards, which needs each row-split tensor in four quarters.  The risk in that
reshape is silent mis-ordering: a permutation that is wrong by one rank produces a model that loads, runs, and
gives subtly wrong answers.

So the assertion is not "the shapes line up" but "the quarters concatenate back to the raw checkpoint exactly" -
which is the same property that confirmed the sharding model in the first place.
"""

from __future__ import annotations

import json
import struct

import numpy as np

from sglang.srt.hardware_backend.hpu.dsv4.prepared_loader import (
    SPLIT_COL,
    SPLIT_NONE,
    SPLIT_ROW,
    resplit_tp2_to_tp4,
)

RAW = "/data/DeepSeek-V4.1-Flash/model-00003-of-00048.safetensors"
TP0 = "/var/lib/vllm/models/prepared/pp0-tp0.safetensors"
TP1 = "/var/lib/vllm/models/prepared/pp0-tp1.safetensors"

_DTYPES = {"F8_E4M3": "u1", "U8": "u1", "BF16": "<u2", "F32": "<f4", "F8_E8M0": "u1"}


def header(path: str) -> tuple[object, dict, int]:
    fh = open(path, "rb")
    length = struct.unpack("<Q", fh.read(8))[0]
    tensors = json.loads(fh.read(length))
    tensors.pop("__metadata__", None)
    return fh, tensors, 8 + length


def load(path: str, name: str) -> np.ndarray:
    fh, tensors, base = header(path)
    spec = tensors[name]
    begin, end = spec["data_offsets"]
    fh.seek(base + begin)
    array = np.frombuffer(fh.read(end - begin), dtype=_DTYPES[spec["dtype"]])
    return array.reshape(spec["shape"])


def main() -> int:
    # One tensor per split category, chosen by measuring the shard against the raw checkpoint.
    cases = (
        ("layers.0.attn.wo_a.weight", SPLIT_ROW),
        ("layers.0.attn.wq_b.weight", SPLIT_ROW),
        ("layers.0.attn.attn_sink", SPLIT_ROW),          # one-dimensional, split on the head axis
        ("layers.0.attn.wo_b.weight", SPLIT_COL),
        ("layers.0.ffn.shared_experts.w2.weight", SPLIT_COL),
        ("layers.0.attn.wkv.weight", SPLIT_NONE),
        ("layers.0.attn.wq_a.weight", SPLIT_NONE),
        ("layers.0.attn_norm.weight", SPLIT_NONE),
    )

    for name, split in cases:
        tp0, tp1, raw = load(TP0, name), load(TP1, name), load(RAW, name)
        if split == SPLIT_NONE:
            assert tp0.shape == raw.shape, (name, tp0.shape, raw.shape)
            assert np.array_equal(tp0, raw), name
            quarters = resplit_tp2_to_tp4(tp0, tp1, split)
            assert all(np.array_equal(q, raw) for q in quarters), name
            print(f"{name}: replicated {tp0.shape}, == raw, all four ranks get it whole")
            continue

        axis = 0 if split == SPLIT_ROW else 1
        assert np.array_equal(np.concatenate([tp0, tp1], axis=axis), raw), name
        quarters = resplit_tp2_to_tp4(tp0, tp1, split)
        assert np.array_equal(np.concatenate(quarters, axis=axis), raw), name
        extent = raw.shape[axis] // 4
        for rank, quarter in enumerate(quarters):
            expected = np.take(
                raw, range(rank * extent, (rank + 1) * extent), axis=axis
            )
            assert np.array_equal(quarter, expected), f"{name}: rank {rank} out of order"
        print(f"{name}: {split}-split {tp0.shape} -> 4 quarters, concatenated == raw {raw.shape}")

    # Guard rails rather than guesses.
    zero2 = np.zeros((4, 4), "u1")
    checks = [
        (lambda: resplit_tp2_to_tp4(zero2, np.zeros((4, 6), "u1"), SPLIT_ROW), "mismatched halves"),
        (lambda: resplit_tp2_to_tp4(np.zeros((3, 4), "u1"), np.zeros((3, 4), "u1"), SPLIT_ROW), "odd row count"),
        (lambda: resplit_tp2_to_tp4(np.zeros((4,), "u1"), np.zeros((4,), "u1"), SPLIT_COL), "rank too low"),
        (lambda: resplit_tp2_to_tp4(zero2, zero2, "sideways"), "unknown axis"),
        (
            lambda: resplit_tp2_to_tp4(np.zeros((2, 2), "u1"), np.ones((2, 2), "u1"), SPLIT_NONE),
            "replicated halves that differ",
        ),
    ]
    for call, label in checks:
        try:
            call()
            raise AssertionError(f"{label} must be refused")
        except ValueError:
            pass
    print("mismatched, odd, rank-too-low, unknown-axis and differing-replica inputs are refused")

    print("\nRESPLIT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
