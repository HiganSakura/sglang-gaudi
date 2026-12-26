"""Module-level names bound more than once, which silently discard the earlier value.

`_CACHE_SCHEMAS` was assigned in three places in `native_ops.py`. Python keeps the last binding,
so thirteen op registrations in the first two tables never ran - and the text looked complete,
the schema checker counted those names as present, and nothing raised anywhere.

That is the general hazard this checks for: a module-level name bound twice is almost always a
merge mistake rather than an intentional override, and every checker that reads the *text* will
report the discarded values as if they existed.

Function and class redefinitions are reported separately, since shadowing an earlier definition
is occasionally deliberate but is worth seeing.
"""
from __future__ import annotations

import ast
import collections
import pathlib

BASE = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    problems = []
    modules = sorted(BASE.glob("*.py"))
    for path in modules:
        tree = ast.parse(path.read_text())
        assigns = collections.defaultdict(list)
        defs = collections.defaultdict(list)
        for node in tree.body:                      # module level only
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigns[target.id].append(node.lineno)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assigns[node.target.id].append(node.lineno)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs[node.name].append(node.lineno)
        for name, linenos in assigns.items():
            if len(linenos) > 1 and name != "__all__":
                problems.append(f"{path.name}:{linenos} {name} assigned {len(linenos)}x")
        for name, linenos in defs.items():
            if len(linenos) > 1:
                problems.append(f"{path.name}:{linenos} {name} defined {len(linenos)}x")
    total = sum(
        len([n for n in ast.parse(p.read_text()).body if isinstance(n, (ast.Assign, ast.AnnAssign))])
        for p in modules
    )
    print(f"{len(problems)} duplicate module-level bindings across {len(modules)} modules, "
          f"{total} assignments examined")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
