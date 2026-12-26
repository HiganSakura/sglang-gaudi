#!/usr/bin/env python3
"""Check the expert's chain around the fp4 dequant against a numpy reference.

`composite_expert_ref.spec` is the expert's W13 -> SwiGLU -> W2 -> accumulate
chain with the decoded weight matrices supplied as inputs instead of produced
by `k128_dequant`. The dequant's fp4 semantics -- how `i16` packs two fp4
values, how the 128-entry lookup maps them, how the `bf16` scale applies -- are
not documented in the sources read so far, so it cannot be restated here.

Everything downstream of it can be, and that is where a wiring mistake is
invisible to a smoke launch: the `batch_gemm` operand order, the two `reshape`
views, the slice ranges, the second `batch_gemm`, and the accumulation over
experts. Those are what this checks.

Dims: tokens=2, experts=2, intermediate=32, hidden=32. Not smaller because the
`bf16_identity` node needs tokens*experts*intermediate to be a multiple of
kVectorWidth = 128.

    GC_KERNEL_PATH=... /opt/habana-venv/bin/python check_expert_recipe.py <recipe>
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner  # noqa: E402

TOKENS, EXPERTS, INTER, HIDDEN = 2, 2, 32, 32
N = TOKENS * EXPERTS
N13 = INTER * 2


def f32_to_bf16(values: np.ndarray) -> bytes:
    flat = values.astype(np.float32).ravel()
    bits = flat.view(np.uint32).astype(np.uint64)
    lsb = (bits >> np.uint64(16)) & np.uint64(1)
    bits = (bits + np.uint64(0x7FFF) + lsb) & np.uint64(0xFFFFFFFF)
    return ((bits >> np.uint64(16)).astype(np.uint16)).tobytes()


def bf16_to_f32(payload: bytes) -> np.ndarray:
    words = np.frombuffer(payload, dtype=np.uint16).astype(np.uint32)
    return (words << np.uint32(16)).view(np.float32)


def as_f32(payload: bytes, shape) -> np.ndarray:
    return np.frombuffer(payload, dtype=np.float32).reshape(shape)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    recipe = argv[1]

    rng = np.random.default_rng(20241009)
    act = rng.uniform(-2, 2, size=(1, 1, HIDDEN)).astype(np.float32)
    decoded13 = rng.uniform(-1, 1, size=(N, HIDDEN, N13)).astype(np.float32)
    decoded2 = rng.uniform(-1, 1, size=(N, INTER, HIDDEN)).astype(np.float32)
    router = rng.uniform(0.1, 1.0, size=(TOKENS, EXPERTS, 1)).astype(np.float32)

    # The device sees bf16 for the bf16 inputs.
    act_b = bf16_to_f32(f32_to_bf16(act)).reshape(act.shape)
    d13_b = bf16_to_f32(f32_to_bf16(decoded13)).reshape(decoded13.shape)
    d2_b = bf16_to_f32(f32_to_bf16(decoded2)).reshape(decoded2.shape)

    with RecipeRunner(recipe) as runner:
        outputs = runner.launch(
            {
                "act": f32_to_bf16(act),
                "decoded13": f32_to_bf16(decoded13),
                "decoded2": f32_to_bf16(decoded2),
                "router": router.tobytes(),
            }
        )

    def gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Synapse batch_gemm: A[K,M,b] x B[N,K,b] -> C[N,M,b], broadcasting b.

        This is the belief under test. If the declaration's operand order or
        transpose convention differs, the comparison fails here.
        """
        k, m, ab = a.shape
        n, k2, bb = b.shape
        assert k == k2, (a.shape, b.shape)
        batch = max(ab, bb)
        out = np.zeros((n, m, batch), dtype=np.float64)
        for bi in range(batch):
            ai = a[:, :, bi if ab > 1 else 0]
            out[:, :, bi] = b[:, :, bi if bb > 1 else 0] @ ai
        return out.astype(np.float32)

    def bf16_round(a: np.ndarray) -> np.ndarray:
        """Both batch_gemm outputs are declared bf16, so the device rounds."""
        return bf16_to_f32(f32_to_bf16(a)).reshape(a.shape)

    # W13: act [K=32, M=1, b=1] x decoded13 [N=64, K=32, b=4]
    raw = bf16_round(gemm(act_b.transpose(2, 1, 0), d13_b.transpose(2, 1, 0)))
    # The reshape view has to be taken in torch order: raw's buffer is
    # Synapse [64, 1, 4], whose torch layout is (4, 1, 64).
    first = raw.transpose(2, 1, 0).reshape(TOKENS, EXPERTS, N13)
    gate = first[..., :INTER]
    up = first[..., INTER:]
    cgate = np.clip(gate.astype(np.float32), -3.4e38, 10.0)
    cup = np.clip(up.astype(np.float32), -10.0, 10.0)
    silu = (cgate * sigmoid(cgate)).astype(np.float32)
    product = (silu * cup).astype(np.float32)
    weighted = (product * router).astype(np.float32)
    middle = bf16_to_f32(f32_to_bf16(weighted)).reshape(TOKENS, EXPERTS, INTER)

    # middle is (tokens, experts, intermediate); the operator views it as
    # (tokens*experts, 1, k) before the gemm, i.e. [K, M=1, b=4].
    act2 = middle.reshape(N, 1, INTER).transpose(2, 1, 0)
    down_raw = bf16_round(gemm(act2, d2_b.transpose(2, 1, 0)))
    down = down_raw.transpose(2, 1, 0).reshape(TOKENS, EXPERTS, HIDDEN)
    down_f32 = down.astype(np.float32)
    acc = down_f32[:, 0:1, :] + down_f32[:, 1:2, :]

    # Readbacks come back as a flat buffer whose physical order is the torch
    # shape in C order -- Synapse dims are innermost-first, so the torch shape
    # is their reverse. References computed in Synapse order are transposed
    # into torch order here.
    # (name, reference, torch shape, is_bf16) -- the bf16 tensors must be read
    # as bf16; reading them as f32 doubles the element size and reshapes wrong.
    checks = [
        ("raw", raw.transpose(2, 1, 0), (N, 1, N13), True),
        ("first", first, (TOKENS, EXPERTS, N13), True),
        ("gate", gate, (TOKENS, EXPERTS, INTER), True),
        ("up", up, (TOKENS, EXPERTS, INTER), True),
        ("cGate", cgate, (TOKENS, EXPERTS, INTER), False),
        ("cUp", cup, (TOKENS, EXPERTS, INTER), False),
        ("silu", silu, (TOKENS, EXPERTS, INTER), False),
        ("product", product, (TOKENS, EXPERTS, INTER), False),
        ("weighted", weighted, (TOKENS, EXPERTS, INTER), False),
        ("downRaw", down_raw.transpose(2, 1, 0), (N, 1, HIDDEN), True),
        ("downF32", down_f32, (TOKENS, EXPERTS, HIDDEN), False),
        ("acc0", down_f32[:, 0:1, :], (TOKENS, 1, HIDDEN), False),
        ("row1", down_f32[:, 1:2, :], (TOKENS, 1, HIDDEN), False),
        ("acc1", acc, (TOKENS, 1, HIDDEN), False),
    ]

    failures = 0
    for name, want, shape, is_bf16 in checks:
        if name not in outputs:
            print(f"   {name:<9} MISSING from the readback")
            failures += 1
            continue
        got = (
            bf16_to_f32(outputs[name]).reshape(shape)
            if is_bf16
            else as_f32(outputs[name], shape)
        )
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        scale = np.maximum(1.0, np.abs(want).astype(np.float64))
        bad = np.argwhere(diff > 2e-2 * scale)
        if bad.size:
            i = tuple(bad[0])
            print(f"   {name:<9} MISMATCH at {i}: got {got[i]!r} want {want[i]!r}")
            failures += 1
        else:
            print(f"   {name:<9} ok")

    # rounded is bf16; compare it in bf16 terms.
    got_rounded = bf16_to_f32(outputs["rounded"]).reshape(TOKENS, EXPERTS, INTER)
    want_rounded = bf16_to_f32(f32_to_bf16(weighted)).reshape(TOKENS, EXPERTS, INTER)
    if np.allclose(got_rounded, want_rounded, rtol=1e-2, atol=1e-2):
        print(f"   {'rounded':<9} ok")
    else:
        print(f"   {'rounded':<9} MISMATCH")
        failures += 1

    if failures:
        print(f"\nFAILED: {failures} tensor(s) disagree with the reference")
        return 1
    print("\nOK: the expert's chain around the fp4 dequant matches a numpy")
    print("    reference node by node, through sglang's runner")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
