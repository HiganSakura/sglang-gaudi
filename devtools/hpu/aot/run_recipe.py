#!/usr/bin/env python3
"""Run an AOT recipe through sglang's own runner and check the arithmetic.

    GC_KERNEL_PATH=... /opt/habana-venv/bin/python devtools/hpu/aot/run_recipe.py add_f32.recipe

The recipe comes from `declared_add --serialize`, which declares
`c = a + b` for 16 f32 elements. Running that is a launch and two copies; no
graph is built, nothing is compiled, and habana_frameworks is never imported.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))

from sglang.srt.hardware_backend.hpu.dsv4.aot_recipe import RecipeRunner  # noqa: E402

ELEMENTS = 16


def smoke(recipe: str) -> int:
    """Load a recipe and launch it once with zeroed inputs, for recipes whose
    arithmetic we have no reference for -- in particular the ones the PyTorch
    bridge writes, which are the real DSv4 shapes."""
    with RecipeRunner(recipe) as runner:
        tensors = runner.tensors
        total = sum(t.bytes for t in tensors)
        print(f"recipe   {recipe}")
        print(f"tensors  {len(tensors)}  declared bytes {total}")
        sections = {t.section for t in tensors}
        print(f"sections {sorted(sections)}")
        for tensor in tensors[:6]:
            print(
                f"   {tensor.name[:38]:<38} shape={tensor.shape} "
                f"bytes={tensor.bytes} in={int(tensor.is_input)}"
            )
        if len(tensors) > 6:
            print(f"   ... and {len(tensors) - 6} more")
        outputs = runner.launch({})
        print(f"launched; {len(outputs)} output tensor(s) read back")
        for name, payload in list(outputs.items())[:3]:
            print(f"   {name}: {len(payload)} bytes, first 8 = {payload[:8].hex()}")
    return 0


def main(argv: list[str]) -> int:
    positional = [arg for arg in argv[1:] if not arg.startswith("-")]
    if len(positional) > 1:
        print("expected at most one recipe path", file=sys.stderr)
        return 2
    recipe = positional[0] if positional else "/tmp/add_f32.recipe"
    if "--smoke" in argv:
        return smoke(recipe)
    a = [float(i + 1) for i in range(ELEMENTS)]
    b = [float(10 * (i + 1)) for i in range(ELEMENTS)]

    with RecipeRunner(recipe) as runner:
        print(f"recipe   {recipe}")
        print(f"tensors  {[(t.name, t.shape, t.bytes, t.is_input) for t in runner.tensors]}")
        outputs = runner.launch(
            {
                "a": struct.pack(f"{ELEMENTS}f", *a),
                "b": struct.pack(f"{ELEMENTS}f", *b),
            }
        )

    c = struct.unpack(f"{ELEMENTS}f", outputs["c"])
    wrong = [i for i in range(ELEMENTS) if abs(c[i] - (a[i] + b[i])) > 1e-4]
    print(f"c[0:4]   {[round(v, 2) for v in c[:4]]}")
    print(f"expected {[round(a[i] + b[i], 2) for i in range(4)]}")
    if wrong:
        print(f"MISMATCH at {wrong[:4]}")
        return 1
    print(f"OK: {ELEMENTS} elements match a + b, from a recipe, via sglang's runner")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
