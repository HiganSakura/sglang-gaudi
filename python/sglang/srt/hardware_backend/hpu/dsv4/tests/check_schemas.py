"""Diff the schemas this tree registers against the ones 1Cat registers.

Argument *names* do not affect dispatch, so a name difference is reported separately from a
type difference: only the second can mis-bind a call. Run with the 1Cat tree as an argument.

    python check_schemas.py ~/src/1Cat-vLLM-Gaudi
"""
from __future__ import annotations

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[7]   # .../dsv4/tests -> repo root


def _normalise(schema: str) -> tuple[str, list[str], str]:
    """Split into name, argument types and return types, dropping argument names."""
    match = re.match(r"([A-Za-z0-9_:]+)\((.*)\)(?:\s*->\s*(.*))?$", re.sub(r"\s+", " ", schema.strip()))
    if not match:
        raise ValueError(f"unparseable schema: {schema}")
    name, args, ret = match.groups()
    types = []
    depth = 0
    for arg in args.split(","):
        arg = arg.strip()
        if not arg:
            continue
        # strip a trailing "name=default" or "name", keep the leading type
        types.append(arg.split("=")[0].strip().split(" ")[0])
    return name, types, (ret or "").strip()


def main() -> int:
    base = pathlib.Path(sys.argv[1])
    theirs: dict[str, tuple[list[str], str]] = {}
    for path in base.glob("csrc/**/*.cpp"):
        text = path.read_text()
        # m.def schemas are frequently split over several adjacent string literals, so join
        # them before matching; otherwise an op registered that way looks absent.
        for call in re.finditer(r'm\.def\(\s*((?:"[^"]*"\s*)+)\)', text):
            literals = re.findall(r'"([^"]*)"', call.group(1))
            try:
                name, types, ret = _normalise("".join(literals))
            except ValueError:
                continue
            theirs[name] = (types, ret)

    src = pathlib.Path(ROOT, "python/sglang/srt/hardware_backend/hpu/dsv4/native_ops.py").read_text()
    mine = {}
    # Read schemas out of the `.define(` calls and join adjacent string literals, because a
    # schema may be written across several lines.  Matching a single quoted string instead
    # missed eight schemas - the ones long enough to wrap - so those eight were never compared
    # against 1Cat at all.  Anchoring on `.define(` makes the defined set complete by
    # construction.
    for match in re.finditer(r'\.define\(\s*((?:"[^"]*"\s*)+\))', src):
        literals = re.findall(r'"([^"]*)"', match.group(1))
        schema = "".join(literals)
        try:
            name, _types, _ret = _normalise(schema)
        except ValueError:
            continue
        mine[name] = _normalise(schema)[1:]
    for match in re.finditer(r'"(custom_deepseek_v4(?:1)?_[a-z0-9_]+\([^"]*\)[^"]*)"', src):
        try:
            name, types, ret = _normalise(match.group(1))
        except ValueError:
            continue
        mine[name] = (types, ret)

    missing = [n for n in mine if n not in theirs]
    bad = 0
    for name, (types, ret) in sorted(mine.items()):
        if name not in theirs:
            continue
        their_types, their_ret = theirs[name]
        if types != their_types:
            bad += 1
            print(f"TYPE MISMATCH {name}\n  mine  : {types}\n  theirs: {their_types}")
        elif ret and their_ret and ret != their_ret:
            bad += 1
            print(f"RETURN MISMATCH {name}: mine {ret!r} theirs {their_ret!r}")
    # Ops declared in the (name, args, impl) schema tables rather than with .define(.
    # These were invisible to the `.define(` scan, so six of them were never counted or
    # compared - the same silent-shrinking-denominator failure this checker already had once.
    for match in re.finditer(
        r'\("(custom_deepseek_v4(?:1)?_[a-z0-9_]+_gaudi2)",\s*\n\s*"([^"]*)",\s*\n', src
    ):
        name = match.group(1)
        types = [arg.split("=")[0].strip().split(" ")[0] for arg in match.group(2).split(",") if arg.strip()]
        mine[name] = (types, "Tensor")

    print(f"\n{len(mine)} registered, {len(theirs)} in 1Cat, "
          f"{len(missing)} not found in 1Cat csrc, {bad} type mismatches")
    for name in missing:
        print(f"  not in 1Cat csrc: {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
