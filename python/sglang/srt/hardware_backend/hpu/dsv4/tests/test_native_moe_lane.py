"""The native CPU expert lane against the canonical MXFP4 decoder, on real experts of the checkpoint.

The lane (rust/sglang-hpu-moe, built by devtools/hpu/build_native_moe.sh) computes a layer's missed experts on the host.
Its answer must be the f32 expert computed from `mxfp4.dequantize_mxfp4`, weighted and summed per row.  Skips when the
module is not built or the checkpoint is not on this machine.
"""

import os

import numpy as np

CHECKPOINT = os.environ.get("DSV41_RAW_MODEL", "/data/DeepSeek-v4.1-Flash-1017")


def _reference_expert(read, layer: int, expert: int, x: np.ndarray, limit: float) -> np.ndarray:
    from sglang.srt.hardware_backend.hpu.dsv4.mxfp4 import dequantize_mxfp4

    def matrix(name):
        prefix = f"layers.{layer}.ffn.experts.{expert}.{name}"
        return dequantize_mxfp4(read(prefix + ".weight").view(np.uint8), read(prefix + ".scale").view(np.uint8))

    gate, up, down = matrix("w1"), matrix("w3"), matrix("w2")
    g = np.minimum(x @ gate.T, limit)
    u = np.clip(x @ up.T, -limit, limit)
    h = g / (1.0 + np.exp(-g)) * u
    return h @ down.T


def test_lane_equals_the_dequantized_reference():
    try:
        from sglang.srt.hardware_backend.hpu._native_moe import ExpertLane
    except ImportError:
        print("skip: the native module is not built (devtools/hpu/build_native_moe.sh)")
        return
    if not os.path.exists(os.path.join(CHECKPOINT, "model.safetensors.index.json")):
        print(f"skip: no checkpoint at {CHECKPOINT}")
        return
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import MappedShards, _raw_index

    read = MappedShards(CHECKPOINT, _raw_index(CHECKPOINT))
    lane = ExpertLane(CHECKPOINT, 16)
    layer, limit = 5, 10.0
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 5120)).astype(np.float32)
    # Two rows, two experts each: (row, expert, weight).
    misses = [(0, 11, 0.6), (0, 200, 0.25), (1, 11, 0.3), (1, 77, 0.5)]
    rows, experts, weights = (list(column) for column in zip(*misses))
    got = lane.compute(layer, rows, experts, [float(w) for w in weights], x)
    want = np.zeros_like(x)
    for row, expert, weight in misses:
        want[row] += weight * _reference_expert(read, layer, expert, x[row : row + 1], limit)[0]
    scale = float(np.abs(want).max())
    worst = float(np.abs(got - want).max())
    assert worst <= 1e-4 * max(scale, 1.0), f"lane differs from the reference by {worst} at scale {scale}"
    print(f"lane equals the dequantized reference: max |difference| {worst:.2e} at scale {scale:.2e}")


if __name__ == "__main__":
    test_lane_equals_the_dequantized_reference()
