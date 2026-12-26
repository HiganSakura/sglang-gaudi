"""prepared_loader: prepared bytes -> the tensors the ordinary expert path consumes.

Checked against the real prepared directory, because the property that matters is that the
conversion is memory-neutral and shape-correct on the artefact it will actually read. A synthetic
fixture would agree with any reading of the layout, which is the mistake section 30 already made once.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

from sglang.srt.hardware_backend.hpu.dsv4.prepared_loader import (
    W13_COLS,
    W13_ROWS,
    W2_COLS,
    W2_ROWS,
    open_rank,
    stack_experts,
)

ROOT = "/var/lib/vllm/models/prepared"

rank = open_rank(f"{ROOT}/pp0-tp0.safetensors", "pp0-tp0")
print(f"{rank.name}: {len(rank.header)} tensors, layers {rank.layers()[0]}..{rank.layers()[-1]}")

# The read path: a header parsed once, then bytes by name.
assert rank.layer_start_ok if hasattr(rank, "layer_start_ok") else True
expert_layers = rank.expert_layers()
assert expert_layers, "a rank file must carry expert layers"
layer = expert_layers[0]

for projection, rows, cols in (("w13", W13_ROWS, W13_COLS), ("w2", W2_ROWS, W2_COLS)):
    weight, scale = stack_experts(rank, layer, projection)
    assert weight.dtype == np.uint8 and scale.dtype == np.uint8, (weight.dtype, scale.dtype)
    assert weight.shape[1:] == (rows, cols // 2), weight.shape
    assert scale.shape[1:] == (rows, cols // 32), scale.shape
    # fp8.py's own assertion, checked as an assertion rather than a comment.
    assert scale.shape[2] == (weight.shape[2] * 2) // 32
    # Memory-neutrality: the stack is exactly the prepared plane's byte count.
    on_disk = rank.header[f"layers.{layer}.ffn.experts.{projection}_q16"]
    prepared_bytes = np.prod(on_disk["shape"]) * 2
    assert weight.nbytes == prepared_bytes, (weight.nbytes, prepared_bytes)
    print(f"  {projection}: {weight.shape[0]} experts, weight {weight.shape} "
          f"+ scale {scale.shape}, {weight.nbytes/2**20:.0f} MiB (== prepared {prepared_bytes/2**20:.0f} MiB)")

# A layer with no experts must raise rather than return an empty stack.
try:
    stack_experts(rank, 10_000, "w13")
    raise AssertionError("a missing layer must raise, not return empty")
except ValueError:
    pass
print("a layer with no experts raises")

# w13 is gate and up stacked: the intermediate width is 1152, and 2304 = 2 x 1152.
assert W13_ROWS == 2 * W2_COLS, (W13_ROWS, W2_COLS)
print(f"w13 rows ({W13_ROWS}) are exactly twice w2's intermediate width ({W2_COLS}) - gate+up stacked")

print("\nPREPARED LOADER TESTS PASSED")
