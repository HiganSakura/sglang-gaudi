"""Which registered ops does no test name?

**This is an upper bound on lack of coverage, not a measure of it.** Tests that iterate a tuple
of variant suffixes and index `torch.ops` with an f-string name are invisible here, and most of
this phase's family tests are written that way - so a name reported below is *probably* covered
and only *certainly* covered if it appears literally.

That asymmetry is the reason the number is printed with the caveat rather than acted on: acting
on it produced two real gaps (the ordered SWA variants) and nineteen false ones.
"""
from __future__ import annotations

import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    src = (BASE / "native_ops.py").read_text()
    # Both declaration forms count.  Reading only `.define(` made this checker and two others
    # under-report their subject set, which is invisible because the output stays green.
    defined = set(re.findall(r'\.define\(\s*"(custom_deepseek_v41_[a-z0-9_]+)', src))
    defined |= set(re.findall(r'\("(custom_deepseek_v41_[a-z0-9_]+_gaudi2)",\s*\n', src))
    defined = sorted(defined)
    covered = set()
    for path in (BASE / "tests").glob("test_*.py"):
        covered |= set(re.findall(r"custom_deepseek_v41_[a-z0-9_]+_gaudi2", path.read_text()))
    uncovered = [n for n in defined if n not in covered]
    print(
        f"{len(defined) - len(uncovered)}/{len(defined)} named literally by a test; "
        f"{len(uncovered)} not named (upper bound on gaps)"
    )
    for name in uncovered:
        print("  " + name.replace("custom_deepseek_v41_", "").replace("_gaudi2", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
