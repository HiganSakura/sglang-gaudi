"""Report which modules and op families this tree actually reaches.

Not a check - nothing here should fail.  It exists because every denominator in
OP_INVENTORY.md has needed the same correction: the figure was produced by counting what was
written rather than what is used, and the two differ by a factor of two for the modules.

Run beside check_all.py so the numbers a reader is likely to quote are visible next to the ones
that are true.
"""
from __future__ import annotations

import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1]
ROOT = BASE.parents[4]


def main() -> int:
    modules = sorted(p.stem for p in BASE.glob("*.py") if p.name != "__init__.py")
    reached: set[str] = set()
    for path in ROOT.rglob("*.py"):
        if "dsv4/tests" in str(path):
            continue
        source = path.read_text()
        for match in re.finditer(r"hardware_backend\.hpu\.dsv4\.([a-z0-9_]+)", source):
            reached.add(match.group(1))
        if path.parent == BASE:
            # A module importing a sibling reaches that sibling.  It does NOT reach itself:
            # counting a file as reaching itself made this report say "0 unreached", which is
            # the opposite of the truth and the exact class of summary error the file this
            # reports on keeps needing corrected.
            for match in re.finditer(r"^from \.([a-z0-9_]+) import", source, re.M):
                if match.group(1) != path.stem:
                    reached.add(match.group(1))
    unreached = [m for m in modules if m not in reached]

    ops = (BASE / "native_ops.py").read_text()
    registered = set(re.findall(r'"(custom_[a-z0-9_]+?)\s*[\(\"]', ops))
    registered |= set(re.findall(r'\(\s*"(custom_[a-z0-9_]+)"', ops))
    used = set()
    for path in BASE.glob("*.py"):
        if path.name == "native_ops.py":
            continue
        used |= set(re.findall(r'"(custom_[a-z0-9_]+)"', path.read_text()))

    print(f"modules: {len(modules)} total, {len(reached)} reached, {len(unreached)} unreached")
    print(f"ops:     {len(registered)} registered, {len(used & registered)} named by this tree")
    if unreached:
        print("unreached: " + ", ".join(unreached))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
