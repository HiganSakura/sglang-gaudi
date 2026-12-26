#!/usr/bin/env python3
"""Check an AOT recipe's arithmetic against an independent reference.

`run_recipe.py --smoke` launches with zeroed inputs, which catches a value that
equals a node's own parameter -- that is how the inverted clamp bounds were
found -- but it cannot check arithmetic. This fills the inputs with known
values and recomputes the expected outputs in numpy, so a declaration that is
wired wrongly, or whose params are encoded wrongly, fails here.

The case it checks is the MoE SwiGLU chain
(`composite_moe_swiglu.spec`), because every node in it is standard arithmetic
that can be restated independently:

    gateF32 = gate                 (bf16 -> f32)
    cGate   = clamp(gateF32, -inf, 10)
    cUp     = clamp(upF32,   -10, 10)
    silu    = cGate * sigmoid(cGate)
    product = silu * cUp
    weighted= product * router
    out     = bf16(weighted)

Every intermediate is checked, not just the final output, so a failure names
the node that is wrong.

    GC_KERNEL_PATH=... /opt/habana-venv/bin/python check_swiglu_recipe.py <recipe>
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner  # noqa: E402

TOKENS, EXPERTS, INTER = 2, 3, 128
COUNT = TOKENS * EXPERTS * INTER
# The router is (tokens, experts, 1) and broadcasts across the intermediate
# axis, so it has one value per expert selection rather than per activation.
ROUTER_COUNT = TOKENS * EXPERTS

GATE_LOWER, GATE_UPPER = -3.4e38, 10.0
UP_LOWER, UP_UPPER = -10.0, 10.0


def f32_to_bf16(values: list[float]) -> bytes:
    """Round-to-nearest-even f32 -> bf16, which is just the top half."""
    out = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
        out += struct.pack("<H", (bits >> 16) & 0xFFFF)
    return bytes(out)


def bf16_to_f32(payload: bytes) -> list[float]:
    count = len(payload) // 2
    words = struct.unpack(f"<{count}H", payload[: count * 2])
    return [
        struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words
    ]


def f32(payload: bytes) -> list[float]:
    count = len(payload) // 4
    return list(struct.unpack(f"<{count}f", payload[: count * 4]))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def close(a: float, b: float, tol: float = 2e-2) -> bool:
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    recipe = argv[1]

    # Inputs chosen to exercise both clamp bounds and the router multiply.
    gate = [((i % 37) - 18) * 0.9 for i in range(COUNT)]         # spans -16..16
    up = [((i % 23) - 11) * 1.4 for i in range(COUNT)]           # spans -15..15
    router = [((i % 7) + 1) * 0.1 for i in range(ROUTER_COUNT)]  # 0.1..0.7

    with RecipeRunner(recipe) as runner:
        outputs = runner.launch(
            {
                "gate": f32_to_bf16(gate),
                "up": f32_to_bf16(up),
                "router": struct.pack(f"<{ROUTER_COUNT}f", *router),
            }
        )

    # Recompute the chain from the bf16-rounded inputs, which is what the
    # device actually received.
    # Round the inputs through bf16 so the reference sees exactly what the
    # device received, not the wider values we asked for.
    gate_in = bf16_to_f32(f32_to_bf16(gate))
    up_in = bf16_to_f32(f32_to_bf16(up))

    expected_gate_f32 = gate_in
    expected_up_f32 = up_in
    expected_cgate = [min(max(v, GATE_LOWER), GATE_UPPER) for v in expected_gate_f32]
    expected_cup = [min(max(v, UP_LOWER), UP_UPPER) for v in expected_up_f32]
    expected_silu = [v * sigmoid(v) for v in expected_cgate]
    expected_product = [a * b for a, b in zip(expected_silu, expected_cup)]
    expected_weighted = [
        value * router[i // INTER] for i, value in enumerate(expected_product)
    ]
    expected_out = bf16_to_f32(f32_to_bf16(expected_weighted))

    checks = [
        ("gateF32", expected_gate_f32),
        ("upF32", expected_up_f32),
        ("cGate", expected_cgate),
        ("cUp", expected_cup),
        ("silu", expected_silu),
        ("product", expected_product),
        ("weighted", expected_weighted),
    ]

    failures = 0
    for name, want in checks:
        if name not in outputs:
            print(f"   {name:<9} MISSING from the readback")
            failures += 1
            continue
        got = f32(outputs[name])
        bad = [i for i in range(len(want)) if not close(got[i], want[i])]
        status = "ok" if not bad else f"MISMATCH at {bad[:3]}"
        print(f"   {name:<9} {status}")
        if bad:
            i = bad[0]
            print(f"             got {got[i]!r} want {want[i]!r}")
            failures += 1

    got_out = bf16_to_f32(outputs["out"])
    bad = [i for i in range(len(expected_out)) if not close(got_out[i], expected_out[i])]
    print(f"   {'out':<9} {'ok' if not bad else f'MISMATCH at {bad[:3]}'}")
    if bad:
        i = bad[0]
        print(f"             got {got_out[i]!r} want {expected_out[i]!r}")
        failures += 1

    if failures:
        print(f"\nFAILED: {failures} tensor(s) disagree with the reference")
        return 1
    print(f"\nOK: {COUNT} elements of the SwiGLU chain match an independent")
    print("    numpy reference, node by node, from a recipe via sglang's runner")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
