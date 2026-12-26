"""Check that the assignment plan covers every tensor in a real prepared shard.

The failure this guards against is a loader that silently skips a tensor: the model loads, answers, and one
weight is still holding its initialiser.  So the assertion here is coverage, not behaviour - every one of the
shard's tensors must be claimed, and the transform census must match what the shard actually contains.
"""

from __future__ import annotations

import struct
import json
import sys

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assignment import (
    UnmappedTensor,
    duplicates,
    plan,
    plan_tensor,
    summarise,
)

SHARD = "/var/lib/vllm/models/prepared/pp0-tp0.safetensors"


def header(path: str) -> dict:
    with open(path, "rb") as fh:
        length = struct.unpack("<Q", fh.read(8))[0]
        tensors = json.loads(fh.read(length))
    tensors.pop("__metadata__", None)
    return tensors


def main() -> int:
    tensors = header(SHARD)
    names = list(tensors)

    assignments = plan(names)
    assert len(assignments) == len(names), (len(assignments), len(names))
    print(f"{len(names)} tensors, all claimed")

    census = summarise(assignments)
    print("transforms:", census)
    assert set(census) <= {
        "direct",
        "fp8_dequant",
        "n128_stack",
        "vector",
        # Shared experts stay a DeepseekV2MLP under EP, so w1 and w3 are concatenated into the fused
        # gate_up_proj rather than folded into the routed expert plane (SERVING_PERFORMANCE.md 251-252).
        "gate_up_w1",
        "gate_up_w3",
        # wq_a and wkv share the fused wqkv_a parameter, q rows first (fuse is on by default).
        "wqkv_q",
        "wqkv_kv",
    }, census

    # The expert tensors are the ones the loader must stack; there are four per layer per stage.
    layers = sorted(
        {int(a.source.split(".")[1]) for a in assignments if a.source.startswith("layers.")}
    )
    expert = [a for a in assignments if a.transform == "n128_stack"]
    assert expert, "no expert tensors planned"
    assert len(expert) == 4 * len(layers), (len(expert), len(layers))
    print(f"   layers {layers[0]}..{layers[-1]}, {len(expert)} expert tensors = 4 x {len(layers)}")

    # An FP8 weight and its scale share a destination by design; anything else sharing one is a collision.
    shared = duplicates(assignments)
    unexpected = {
        dest: sources
        for dest, sources in shared.items()
        if not all(s.endswith((".weight", ".scale", "_q16", "_s16")) for s in sources)
    }
    assert not unexpected, unexpected
    print(f"   {len(shared)} destinations shared by a weight and its scale")

    # The failure mode: a name nothing claims must raise, not be skipped.
    for bogus in ("layers.0.attn.unexpected.weight", "layers.0.ffn.mystery", "not_a_real_tensor"):
        try:
            plan_tensor(bogus)
            raise AssertionError(f"{bogus} must not be claimed")
        except UnmappedTensor:
            pass
    print("an unclaimed tensor raises rather than being skipped")

    # A vector really does go to a one-dimensional destination, so the census is not just bookkeeping.
    sink = plan_tensor("layers.5.attn.attn_sink")
    assert sink.destination == "model.layers.5.self_attn.attn_sink", sink
    norm = plan_tensor("layers.7.attn_norm.weight")
    assert norm.destination == "model.layers.7.input_layernorm.weight", norm
    gate = plan_tensor("layers.2.ffn.gate.bias_vl")
    assert gate.destination == "model.layers.2.mlp.gate.e_score_correction_bias_vl", gate
    print("   sink, norm and gate map to the expected module paths")

    print("\nASSIGNMENT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
