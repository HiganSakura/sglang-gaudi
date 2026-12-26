#!/usr/bin/env python3
"""Fuse the checkpoint's per-expert w1/w3 and run the prepared-MoE preprocessing.

The checkpoint stores experts one at a time -- `experts.N.w1.weight`,
`.w2.weight`, `.w3.weight` -- and `HpuPreparedMxfp4ExpertWeights` wants a fused
`w13_weight` on a layer-like object. So there are two steps: stack the experts,
fuse gate and up, and hand the result to the preprocessing that already exists.

**A rank holds `n_routed_experts / ep_size` of them.** With EP8 that is 48, not
384, which is why a whole-model size estimate was wrong by an order of magnitude.

**And the result is not a weight.** The dequant maps its q tensor's expert axis
to the ids' index space, so the caller hands the kernel only the selected
experts -- the step gathers six out of the forty-eight this file prepares. See
`NOTES_ARCHIVE.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_root = None
for _parent in Path(__file__).resolve().parents:
    if (_parent / "python" / "sglang").is_dir():
        _root = _parent
        break
if _root is not None:
    sys.path.insert(0, str(_root / "python"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

#: The expert-parallel degree, and the model's expert count.
EP = 8
N_EXPERTS = 384


class Layer:
    """The four tensors `HpuPreparedMxfp4ExpertWeights` reads off a layer module."""

    def __init__(self, w13, w2, s13, s2):
        self.w13_weight = w13
        self.w2_weight = w2
        self.w13_weight_scale_inv = s13
        self.w2_weight_scale_inv = s2


def prepare_all(checkpoint: Path, weight_map: dict, layer: int):
    """Every one of the 384 experts, for a single-process whole-model step.

    **The experts are gathered per step**, so only the six selected are ever on the
    device; the rest live in host memory. That is what makes a whole-model MoE
    possible on one device at all: 384 experts are 4.5 GB of packed weights per
    layer, and holding all forty layers is 180 GB of host RAM, not device memory.

    A rank's 48 exists because a real EP8 step splits them across eight processes.
    This driver is one process, so it has to hold all of them or it computes a
    routing that is not the model's -- measured: the model's top-6 for one prompt
    were experts 105, 229, 264, 356, 316 and 60, and a rank's span is 0 to 47.
    """
    return _prepare(checkpoint, weight_map, layer, list(range(N_EXPERTS)))


def prepare_layer(checkpoint: Path, weight_map: dict, layer: int, rank: int):
    """Fuse and pack one layer's experts for this rank.

    The four tensors it returns are indexed by the rank's own expert axis, and
    the step's gather takes six of them. Everything here happens once, at load.
    """
    local = N_EXPERTS // EP
    return _prepare(checkpoint, weight_map, layer,
                    list(range(rank * local, (rank + 1) * local)))


def _prepare(checkpoint: Path, weight_map: dict, layer: int, mine: list):
    from sglang.srt.hardware_backend.hpu.moe import HpuPreparedMxfp4ExpertWeights


    # Group by shard so each file is opened once; a layer's experts are spread
    # across several.
    by_shard: dict = {}
    for e in mine:
        for part in ("w1", "w2", "w3"):
            for suffix in ("weight", "scale"):
                key = f"layers.{layer}.ffn.experts.{e}.{part}.{suffix}"
                by_shard.setdefault(weight_map[key], []).append((e, part, suffix, key))

    got: dict = {}
    for shard, entries in sorted(by_shard.items()):
        with safe_open(f"{checkpoint}/{shard}", framework="pt") as handle:
            for e, part, suffix, key in entries:
                got[(e, part, suffix)] = handle.get_tensor(key)

    def stack(part: str, suffix: str) -> torch.Tensor:
        return torch.stack([got[(e, part, suffix)] for e in mine])

    # The fusion: the operator's W13 is gate and up stacked on the output axis,
    # which is a thing the checkpoint does not do.
    w13 = torch.cat((stack("w1", "weight"), stack("w3", "weight")), dim=1)
    s13 = torch.cat((stack("w1", "scale"), stack("w3", "scale")), dim=1)
    return HpuPreparedMxfp4ExpertWeights(
        Layer(w13, stack("w2", "weight"), s13, stack("w2", "scale"))
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()

    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    prepared = prepare_layer(args.checkpoint, index["weight_map"], args.layer, args.rank)
    print(f"  layer {args.layer}, rank {args.rank}: "
          f"{N_EXPERTS // EP} of {N_EXPERTS} experts")
    print(f"  intermediate {prepared.intermediate}  "
          f"padded {prepared.padded_intermediate}")
    for name in ("q13", "s13", "q2", "s2"):
        tensor = getattr(prepared, name)
        print(f"    {name}: {tuple(tensor.shape)} {tensor.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
