#!/usr/bin/env python3
"""Check the MLA chain's two gemm operand orders against numpy.

`composite_mla_gemms.spec` declares the two built-in gemms of the MLA chain
with the custom kernels around them bypassed -- `mla_shared_kv`, `mla_exp_bf16`
and `mla_normalize_bf16` are kernels whose arithmetic is not restated anywhere
in the sources read so far, but the gemms are a separate question and the one
that is easy to get wrong: both carry `synGEMMParams` and both take `kv0`, in
different orientations.

    logits  = gemm(q, kv0)      {transpose_a=false, transpose_b=true}
    product = gemm(probs0, kv0) {transpose_a=false, transpose_b=false}

With `gemm(a,b)` = `a @ b` for the second and `a @ b.T` for the first, and all
arrays in torch order, the reference is just:

    logits  = q @ kv0.T
    product = probs0 @ kv0

**Every array here is built in torch order**, which is the reverse of the
Synapse dims the glue checks. Building them in Synapse order instead is what
made the first attempt at this check fail against every candidate formula: the
inputs were transposed before they ever reached the device.

    GC_KERNEL_PATH=... /opt/habana-venv/bin/python check_mla_gemms.py <recipe>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner  # noqa: E402

KV, HEADS, WIDTH = 16, 4, 8


def f32_to_bf16(values: np.ndarray) -> bytes:
    flat = values.astype(np.float32).ravel()
    bits = flat.view(np.uint32).astype(np.uint64)
    lsb = (bits >> np.uint64(16)) & np.uint64(1)
    bits = (bits + np.uint64(0x7FFF) + lsb) & np.uint64(0xFFFFFFFF)
    return (bits >> np.uint64(16)).astype(np.uint16).tobytes()


def bf16_to_f32(payload: bytes) -> np.ndarray:
    words = np.frombuffer(payload, dtype=np.uint16).astype(np.uint32)
    return (words << np.uint32(16)).view(np.float32)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    recipe = argv[1]

    rng = np.random.default_rng(20241010)
    # Torch shapes. The spec declares q 4x16, kv0 8x16, probs0 4x8, and the
    # generator reverses them into Synapse [16,4], [16,8], [8,4].
    q = rng.uniform(-1, 1, size=(HEADS, KV)).astype(np.float32)
    kv0 = rng.uniform(-1, 1, size=(WIDTH, KV)).astype(np.float32)
    probs0 = rng.uniform(-1, 1, size=(HEADS, WIDTH)).astype(np.float32)

    # The device receives bf16; take the reference from those values.
    q_b = bf16_to_f32(f32_to_bf16(q)).reshape(q.shape)
    kv0_b = bf16_to_f32(f32_to_bf16(kv0)).reshape(kv0.shape)
    probs0_b = bf16_to_f32(f32_to_bf16(probs0)).reshape(probs0.shape)

    with RecipeRunner(recipe) as runner:
        outputs = runner.launch(
            {
                "q": f32_to_bf16(q),
                "kv0": f32_to_bf16(kv0),
                "probs0": f32_to_bf16(probs0),
            }
        )

    got_logits = np.frombuffer(outputs["logits"], dtype=np.float32).reshape(HEADS, WIDTH)
    got_product = np.frombuffer(outputs["product"], dtype=np.float32).reshape(HEADS, KV)

    want_logits = q_b @ kv0_b.T        # (HEADS, WIDTH)
    want_product = probs0_b @ kv0_b    # (HEADS, KV)

    failures = 0
    for name, got, want in (
        ("logits", got_logits, want_logits),
        ("product", got_product, want_product),
    ):
        if got.shape != want.shape:
            print(f"   {name:<8} SHAPE {got.shape} vs reference {want.shape}")
            failures += 1
            continue
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        scale = np.maximum(1.0, np.abs(want).astype(np.float64))
        bad = np.argwhere(diff > 2e-2 * scale)
        if bad.size:
            i = tuple(bad[0])
            print(f"   {name:<8} MISMATCH at {i}: got {got[i]!r} want {want[i]!r}")
            failures += 1
        else:
            print(f"   {name:<8} ok   shape {got.shape}")

    if failures:
        print(f"\nFAILED: {failures} gemm(s) disagree with the reference")
        return 1
    print("\nOK: both MLA gemms match numpy -- transpose_b=true is a @ b.T and")
    print("    transpose_b=false is a @ b, with everything in torch order")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
