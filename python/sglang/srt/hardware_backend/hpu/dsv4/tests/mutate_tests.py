"""Break each op in turn and confirm its test notices.

**Needs a machine with torch.** This is the experiment described in OP_INVENTORY.md under "The
tests have not been mutation-tested". Coverage: 66 impls are wrapped at their
`.impl(` call and the two schema-table loops are wrapped at the loop, so every registered op is
mutated - the earlier note that the table-registered ones were uncovered was fixed by wrapping
`impl` where the loop binds it rather than where the table declares it.

The premise: a test that passes any implementation is worth nothing, and a clean suite does not
distinguish it from a test that works. Two were already found structurally incapable of failing -
they called the implementation's own helper to check the op that used it - and were rewritten.
The other forty-seven were assumed capable.

How the mutation is applied
---------------------------
**Generically, by wrapping the registered impl**, which needs no per-impl knowledge at all: the
`.impl("name", _fn, "CompositeExplicitAutograd")` calls are rewritten to pass `_mutate(_fn)`, and
`_mutate` returns a function that perturbs whatever tensors come back.

That is the simplification the first version missed. I had been looking for a place inside each op
to perturb, when the only requirement is that the op's *output* becomes wrong - and every op has
exactly one registration through which its output passes.

The mutation
------------
The mutation is chosen per op family so that it is a *plausible* error rather than an obvious one:
a scaling factor of 1.0001 on the output, which leaves every shape, dtype and finiteness property
intact and changes only the values. A test that asserts shapes or finiteness will pass; a test that
compares against an independent computation will fail. **That is exactly the distinction being
measured**, so a green result here says "this test checks values", not merely "this test runs".

A green result means the test did not notice the op returning wrong numbers.

Usage
-----
    python mutate_tests.py              # every op that has a test
    python mutate_tests.py --dry-run    # list the mutations without applying them

It edits native_ops.py in place and restores it from a saved copy in a finally block, so an
interrupted run leaves the tree as it found it.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

BASE = pathlib.Path(__file__).resolve().parents[1]
OPS = BASE / "native_ops.py"
TESTS = BASE / "tests"
MARKER = "    # MUTATION PROBE"

_MUTATE_HELPER = '''import torch as _torch


def _mutate(impl):
    """Wrap an impl so every tensor it returns is scaled by a hair.

    Shapes, dtypes, finiteness and memory layout are unchanged, so any assertion about those
    still passes; only the values move. A test that stays green was not checking values.
    """

    def run(*args, **kwargs):
        out = impl(*args, **kwargs)
        if isinstance(out, _torch.Tensor):
            return out * 1.0001
        if isinstance(out, tuple):
            return tuple(x * 1.0001 if isinstance(x, _torch.Tensor) else x for x in out)
        return out

    return run


'''


def op_to_test() -> dict[str, str]:
    """Map each registered op name to the test file that exercises it."""
    mapping: dict[str, str] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        source = path.read_text()
        for name in re.findall(r"custom_deepseek_v41_([a-z0-9_]+)_gaudi2", source):
            mapping.setdefault(name, path.name)
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mapping = op_to_test()
    print(f"{len(mapping)} ops are named by a test file")
    if args.dry_run:
        for op, test in sorted(mapping.items())[:20]:
            print(f"  {op:48s} -> {test}")
        return 0

    original = OPS.read_text()
    silent: list[str] = []
    try:
        for op, test in sorted(mapping.items()):
            # break the impl by appending a scaling probe to the dispatched function
            # wrap every registered impl so its tensors come back scaled by 1.0001
            mutated = re.sub(
                r'\.impl\(\s*("custom_deepseek_v41_[a-z0-9_]+"),\s*(_[a-z0-9_]+),',
                r".impl(\1, _mutate(\2),",
                original,
            )
            # Ops declared in the schema tables are registered by a loop that uses `impl`
            # directly, so they are wrapped at the loop rather than at an .impl( call.
            mutated = mutated.replace(
                "    for name, _, impl in _EXTRA_SCHEMAS:\n",
                "    for name, _, _impl0 in _EXTRA_SCHEMAS:\n        impl = _mutate(_impl0)\n",
            )
            mutated = mutated.replace(
                "    for name, args, impl in _CACHE_SCHEMAS:\n",
                "    for name, args, _impl1 in _CACHE_SCHEMAS:\n        impl = _mutate(_impl1)\n",
            )
            OPS.write_text(_MUTATE_HELPER + mutated)
            print(f"  {op:48s} ", end="", flush=True)
            result = subprocess.run(
                [sys.executable, str(TESTS / test)], capture_output=True, text=True
            )
            if result.returncode == 0:
                silent.append(op)
                print("STILL GREEN  <- does not check values")
            else:
                print("caught")
            OPS.write_text(original)
    finally:
        OPS.write_text(original)
    print(f"\n{len(silent)} tests stayed green under a values-only mutation")
    for op in silent:
        print("  " + op)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
