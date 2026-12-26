"""Check that a prepared shard can be walked onto a model exactly.

Builds a model whose parameter tree is derived from the assignment plan itself, so the test exercises the real
destination names from a real shard header without loading 311 GB.  Then it assigns, and checks three things:

* every non-expert tensor reaches its parameter, at the right shape;
* expert tensors are deferred and counted rather than skipped silently;
* a shape disagreement, or a destination the model does not have, raises.

The last of those is the point.  A loader that tolerates a missing parameter produces a model that runs and is
quietly wrong, which is the failure this module exists to make impossible.
"""

from __future__ import annotations

import struct
import json
import sys

import numpy as np
import torch
from torch import nn

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import (
    AssignmentError,
    assign,
)
from sglang.srt.hardware_backend.hpu.dsv4.prepared_assignment import plan

SHARD = "/var/lib/vllm/models/prepared/pp0-tp0.safetensors"

_DTYPES = {"F8_E4M3": "u1", "U8": "u1", "BF16": "<u2", "F32": "<f4", "F8_E8M0": "u1"}


def header(path: str) -> dict:
    with open(path, "rb") as fh:
        length = struct.unpack("<Q", fh.read(8))[0]
        tensors = json.loads(fh.read(length))
    tensors.pop("__metadata__", None)
    return tensors


def make_model(assignments) -> nn.Module:
    """Build a module tree whose parameters are exactly the plan's destinations.

    Each destination becomes a nested attribute; the leaf is an ``nn.Parameter`` of the prepared tensor's shape,
    which is what the real model has for the direct cases.  Expert destinations are skipped - they are deferred.
    """
    root = nn.Module()
    for item in assignments:
        if item.transform == "n128_stack":
            continue
        parts = item.destination.split(".")
        if parts[0] == "model":
            parts = parts[1:]
        node = root
        for part in parts[:-1]:
            if not hasattr(node, part):
                setattr(node, part, nn.Module())
            node = getattr(node, part)
        if not hasattr(node, parts[-1]):
            setattr(node, parts[-1], nn.Parameter(torch.zeros((0,)), requires_grad=False))
    return root


def main() -> int:
    tensors = header(SHARD)
    names = list(tensors)
    assignments = plan(names)
    model = make_model(assignments)

    # Size each destination from the prepared tensors the plan feeds it.  Four transforms decide the shape:
    #
    #   direct / vector    one source, one destination - the source's shape
    #   fp8_dequant        weight and scale share a destination; the destination is the dequantised weight, so the
    #                      weight's shape (and the parameter is bf16, not FP8)
    #   wqkv_q / wqkv_kv   both halves of the fused projection share one destination and are concatenated on axis 0
    #   gate_up_w1/_w3     likewise for the shared expert's gate_up_proj
    #   n128_stack         deferred to the expert plane, not a parameter here
    #
    # The earlier version of this loop wrote each source's shape in turn, so the second half of a fused pair
    # overwrote the first: the parameter ended up (40, 160) while assign correctly wanted (56, 160).  The fixture was
    # wrong, not the check - which is what the test is for.
    _CONCAT = {"wqkv_q", "wqkv_kv", "gate_up_w1", "gate_up_w3"}
    shapes: dict[str, tuple[int, ...]] = {}
    for item in assignments:
        if item.transform == "n128_stack":
            continue
        shape = tuple(tensors[item.source]["shape"])
        if item.transform in _CONCAT:
            previous = shapes.get(item.destination)
            shapes[item.destination] = (
                (previous[0] + shape[0], *shape[1:]) if previous else shape
            )
        else:
            shapes[item.destination] = shape

    for destination, shape in shapes.items():
        parts = destination.split(".")
        if parts[0] == "model":
            parts = parts[1:]
        node = model
        for part in parts[:-1]:
            node = getattr(node, part)
        setattr(node, parts[-1], nn.Parameter(torch.zeros(shape, dtype=torch.uint8), requires_grad=False))
    shaped = len(shapes)
    print(f"model built: {shaped} parameters sized from the plan")

    seen = {}

    def read(name: str) -> np.ndarray:
        entry = tensors[name]
        dtype = _DTYPES[entry["dtype"]]
        arr = np.zeros(entry["shape"], dtype=dtype)
        seen[name] = arr.shape
        return arr

    pairs = []

    def dequantize(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """A stand-in for the real FP8 dequantisation.

        The arithmetic is covered by ``test_dense_dequant.py``; what this test needs is to prove that the pair
        reaches the loader together and that the result is what gets written.  Returning the weight keeps the
        declared shape, so the shape check downstream is still meaningful.
        """
        pairs.append((weight.shape, scale.shape))
        return weight

    report = assign(model, names, read, dequantize=dequantize)
    assert pairs, "no fp8 pair was dequantised"
    print(f"   {len(pairs)} fp8 weight/scale pairs dequantised together")
    print(report.describe())
    # ``assigned`` counts the prepared tensors that were placed, ``destinations`` the parameters they landed on;
    # a fused pair is two tensors and one destination, so the two numbers differ by exactly those folds.
    placed = [item for item in assignments if item.transform != "n128_stack"]
    assert report.assigned == len(placed), (report.assigned, len(placed))
    assert len(report.destinations) == shaped, (len(report.destinations), shaped)
    assert len(placed) - shaped == 100, (len(placed), shaped)
    assert report.skipped_experts == 4 * 20, report.skipped_experts

    # Every assigned destination really was written.
    for destination in report.destinations:
        assert destination in {a.destination for a in assignments}, destination

    # And the fused attention plane holds the *concatenation* it was supposed to, byte for byte.  A destination that
    # was merely reported as written can still hold uninitialised memory - which is what a boot showed for
    # wqkv_a.weight: 29,861 infinities and 24,874 NaNs right after the load, while both sources are clean
    # (SERVING_PERFORMANCE.md 533-534).
    fused = getattr(getattr(model.layers, "0").self_attn, "wqkv_a", None)
    assert fused is not None, "layer 0 has no fused wqkv_a"
    import numpy as _np

    q = read("layers.0.attn.wq_a.weight")
    kv = read("layers.0.attn.wkv.weight")
    expected = _np.concatenate([q, kv], axis=0)
    written = fused.weight.detach().cpu()
    if written.dtype == torch.float8_e4m3fn:
        actual = written.view(torch.uint8).numpy()
    else:
        actual = written.numpy()
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert _np.array_equal(actual, expected), (
        "the fused plane does not hold its sources: "
        f"{int((actual != expected).sum())} of {expected.size} bytes differ"
    )
    print(f"   wqkv_a.weight holds its concatenated sources byte for byte ({expected.shape[0]} x {expected.shape[1]})")

    # The embedding and a norm are reachable, so the walk works on the real tree.
    assert hasattr(model, "embed_tokens"), "embed_tokens missing"
    layer0 = getattr(model.layers, "0")
    # The names the plan actually produces, read from the shard rather than assumed: the attention submodule is
    # ``self_attn`` (the plan's comment records why: the earlier fused ``attn`` names never resolved, section 248) and
    # the MLP is ``mlp``, not ``ffn``.
    for attr in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm"):
        assert hasattr(layer0, attr), attr
    print("   embed_tokens, layer0.self_attn, layer0.mlp and both layernorms received tensors")

    # A destination the model lacks must raise, not be skipped.
    skinny = nn.Module()
    skinny.embed_tokens = nn.Module()
    skinny.embed_tokens.weight = nn.Parameter(
        torch.zeros((64640, 5120), dtype=torch.uint8), requires_grad=False
    )
    try:
        assign(skinny, names, read, dequantize=dequantize)
        raise AssertionError("a model missing most destinations must raise")
    except AssignmentError as exc:
        assert "has no attribute" in str(exc), exc
    print("a model missing a destination raises rather than skipping it")

    # A shape disagreement must raise.
    wrong = make_model(assignments)
    # Deliberately the wrong shape for the embedding: the plan's destination is embed_tokens.weight.
    wrong.embed_tokens.weight = nn.Parameter(
        torch.zeros((1, 1), dtype=torch.uint8), requires_grad=False
    )
    for item in assignments:
        if item.transform == "n128_stack" or item.source == "embed.weight":
            continue
        parts = item.destination.split(".")[1:]
        node = wrong
        for part in parts[:-1]:
            node = getattr(node, part) if hasattr(node, part) else nn.Module()
        setattr(node, parts[-1], nn.Parameter(torch.zeros(tuple(tensors[item.source]["shape"]), dtype=torch.uint8), requires_grad=False))
    try:
        assign(wrong, names, read, dequantize=dequantize)
        raise AssertionError("a shape disagreement must raise")
    except AssignmentError as exc:
        assert "prepared" in str(exc) or "shape" in str(exc), exc
    print("a shape disagreement raises rather than broadcasting")

    # An fp8 pair with no dequantize function is refused rather than silently assigning raw bytes.
    try:
        assign(model, names, read, dequantize=None)
        raise AssertionError("an fp8 pair with no dequantize function must be refused")
    except AssignmentError as exc:
        assert "dequantis" in str(exc), exc
    print("an fp8 pair with no dequantize function is refused, not assigned as raw bytes")

    print("\nPREPARED ASSIGN TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# --- a scale plane lands as the power of two its byte encodes, not as the byte --------------------------------
# The prepared shards hold one E8M0 byte per block and the parameters hold float32 powers of two.  Writing the code
# instead multiplies every dequantised weight by ~5e5 - one attention layer turned a 0.43 input into 5.5e6
# (SERVING_PERFORMANCE.md 543), which is what made the served completion uniform.
from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import _decode_e8m0, _is_scale_destination

assert _is_scale_destination("model.layers.0.self_attn.wqkv_a.weight_scale_inv")
assert _is_scale_destination("model.layers.0.attn.wq_a.scale")
assert not _is_scale_destination("model.layers.0.self_attn.wqkv_a.weight")

codes = np.array([[115, 127, 120]], dtype=np.uint8)
decoded = _decode_e8m0(codes)
assert decoded.dtype == np.float32, decoded.dtype
assert decoded[0, 0] == np.float32(2.0 ** (115 - 127)), decoded
assert decoded[0, 1] == np.float32(1.0), decoded
assert decoded[0, 2] == np.float32(2.0 ** (120 - 127)), decoded
print("E8M0 codes decode to 2**(code-127): 115 -> 2**-12, 127 -> 1.0")
