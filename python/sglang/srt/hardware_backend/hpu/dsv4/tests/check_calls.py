"""Every literal op call must match the registered argument count.

An op called with the wrong number of arguments fails at the call, not at registration, so the
schema check cannot see it: `check_schemas.py` compares this tree's schemas against 1Cat's and
says nothing about whether the call sites agree with either.

Both table formats matter. Entries are written multi-line and single-line, and a parser that
expects only one form silently drops the other - which is how `attention_norm_bf16` was reported
missing when it is registered on a single line.
"""
from __future__ import annotations

import ast
import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1]


def schemas() -> dict[str, int]:
    source = (BASE / "native_ops.py").read_text()
    counts: dict[str, int] = {}
    for match in re.finditer(r'\.define\(\s*"custom_deepseek_v41_([a-z0-9_]+)\(([^"]*)\)', source):
        counts[match.group(1).removesuffix("_gaudi2")] = len(
            [a for a in match.group(2).split(",") if a.strip()]
        )
    # table entries, multi-line and single-line alike
    for match in re.finditer(
        r'\(\s*"(custom_deepseek_v41_[a-z0-9_]+)_gaudi2",\s*"([^"]*)"', source
    ):
        name = match.group(1).removeprefix("custom_deepseek_v41_")
        counts[name] = len([a for a in match.group(2).split(",") if a.strip()])
    return counts


def main() -> int:
    counts = schemas()
    problems = []
    checked = 0
    for path in sorted(BASE.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            attr = node.func.attr
            if not (attr.startswith("custom_deepseek_v41_") and attr.endswith("_gaudi2")):
                continue
            key = attr.replace("custom_deepseek_v41_", "").removesuffix("_gaudi2")
            checked += 1
            if key not in counts:
                problems.append(f"{path.name}:{node.lineno} {key} is not registered")
            elif len(node.args) != counts[key]:
                problems.append(
                    f"{path.name}:{node.lineno} {key} called with {len(node.args)} args, "
                    f"schema has {counts[key]}"
                )
    print(f"{len(problems)} call/schema mismatches across {checked} literal op calls, "
          f"{len(counts)} schemas")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
