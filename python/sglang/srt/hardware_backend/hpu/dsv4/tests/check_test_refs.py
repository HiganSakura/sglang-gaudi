"""Every op name a test spells out must be registered, and every import must resolve.

A test that names a removed op fails with AttributeError on its first run - which is fine if
someone runs it, and invisible if the suite has not run since the removal. This is the check that
caught `test_op_n256_moe_family.py` still iterating over the phantom
`expert_n256_moe_prequant_direct_finalize_fp8` long after that registration was deleted.

It checks two things, both statically:

- literal ``custom_deepseek_v41_*_gaudi2`` names in a test must appear in ``native_ops.py``
- ``from ...dsv4.<module> import <name>`` must resolve to something that module defines

Names built with an f-string are skipped, because the prefix is not an op name; the loop that
varies them is covered by the literal names it iterates over.
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys

BASE = pathlib.Path(__file__).resolve().parents[1]
DYNAMIC_PREFIXES = ("custom_deepseek_v41_fp4_pack_g",)


def registered() -> set[str]:
    src = (BASE / "native_ops.py").read_text()
    names = set(re.findall(r'"(custom_deepseek_v41_[a-z0-9_]+)\s*[\(\"]', src))
    names |= set(re.findall(r'\(\s*"(custom_deepseek_v41_[a-z0-9_]+)"', src))
    return names


def module_names() -> dict[str, set[str]]:
    out = {}
    for path in BASE.glob("*.py"):
        tree = ast.parse(path.read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
        out[path.stem] = names
    return out


def main() -> int:
    reg = registered()
    defs = module_names()
    problems = []
    for path in sorted((BASE / "tests").glob("*.py")):
        src = path.read_text()
        for name in re.findall(r"custom_deepseek_v41_[a-z0-9_]+_gaudi2", src):
            if name in reg or name.startswith(DYNAMIC_PREFIXES):
                continue
            problems.append(f"{path.name}: unregistered op {name}")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module.rsplit(".", 1)[-1]
                if mod not in defs:
                    continue
                for alias in node.names:
                    if alias.name != "*" and alias.name not in defs[mod]:
                        problems.append(f"{path.name}: {mod} has no {alias.name}")
    # Denominator as well as failures, for the same reason: a regex that misses cases returns
    # fewer matches rather than raising, so the count of what was checked has to be visible.
    literals = sum(
        len(re.findall(r"custom_deepseek_v41_[a-z0-9_]+_gaudi2", p.read_text()))
        for p in (BASE / "tests").glob("*.py")
    )
    print(f"{len(problems)} broken references in tests, {literals} op literals and "
          f"{len(defs)} modules examined")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
