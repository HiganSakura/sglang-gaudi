"""Every `.define(` must be paired with an `.impl(`.

An op that is defined but never implemented exists in the namespace and raises when called - it
looks registered, which is worse than being absent. Ops declared in the `(name, args, impl)`
schema tables are excluded, because those are implemented by the loop in `register_dsv41_ops`
rather than by an explicit `.impl(` call.
"""
from __future__ import annotations

import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    source = (BASE / "native_ops.py").read_text()
    defined = set(re.findall(r'\.define\(\s*"(custom_deepseek_v41_[a-z0-9_]+)', source))
    impls = set(re.findall(r'\.impl\(\s*"(custom_deepseek_v41_[a-z0-9_]+)"', source))
    orphans = sorted(defined - impls)
    print(f"{len(orphans)} unpaired defines across {len(defined)} explicit defines, "
          f"{len(impls)} explicit impls")
    for name in orphans:
        print("  " + name.replace("custom_deepseek_v41_", "").replace("_gaudi2", ""))
    return 1 if orphans else 0


if __name__ == "__main__":
    raise SystemExit(main())
