"""Every name loaded in these modules must resolve to an import, a local, or a builtin.

This is the check that would have caught `os.fsync` written without `import os`, which survived
several rounds of reading and only failed on the one code path that flushed a file.

The scan is deliberately crude - it unions every binding in the file rather than resolving
scopes - so it under-reports rather than over-reports: a name bound in one function and used in
another will pass. That makes a hit a real undefined name, which is the direction a checker
should err in when it cannot run code.
"""
from __future__ import annotations

import ast
import builtins
import pathlib
import sys

BASE = pathlib.Path(__file__).resolve().parents[1]
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}


def bound_names(tree: ast.AST) -> set[str]:
    bound = set(BUILTINS)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


def main() -> int:
    problems = []
    examined = 0
    files = sorted(BASE.glob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text())
        bound = bound_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                examined += 1
                if node.id not in bound:
                    problems.append((path.name, node.lineno, node.id))
    # Print the denominator as well as the failures.  A scan that silently examines fewer names
    # than it should reports a smaller number rather than an error, which is how a checker in
    # this phase under-reported a fifth of its subjects for several rounds.
    print(f"{len(problems)} undefined names across {len(files)} modules, {examined} names examined")
    for name, line, ident in problems:
        print(f"  {name}:{line} {ident}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
