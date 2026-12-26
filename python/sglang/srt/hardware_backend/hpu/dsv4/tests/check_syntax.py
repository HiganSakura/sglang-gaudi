"""Every Python file in this package must parse.

The four other checkers all start with `ast.parse`, which means an unparseable file is **skipped
rather than reported**: they walk the files that parse, find nothing wrong in them, and print a
clean line. A syntax error therefore removes a file from every check at once, silently.

I found this by breaking three test files while appending to their docstrings - the note ended
with a triple quote, which closed the module docstring early - and every checker stayed green.

This runs first for that reason.
"""
from __future__ import annotations

import ast
import pathlib

BASE = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    paths = sorted(BASE.glob("*.py")) + sorted((BASE / "tests").glob("*.py"))
    problems = []
    for path in paths:
        try:
            ast.parse(path.read_text())
        except SyntaxError as error:
            problems.append(f"{path.name}:{error.lineno} {error.msg}")
    print(f"{len(problems)} unparseable files across {len(paths)} python files")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
