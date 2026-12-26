"""Survey the ops this tree does not yet register, and flag which have a visible fallback.

The flag is a heuristic: an op whose call site sits inside an `if` whose surrounding context
contains an `else:` is probably fused-vs-unfused, which has been the single most reliable
predictor of implementability. A `-` means no fallback was found nearby, so the contract has
to come from the kernel or the caller and the op is a likely refusal.

Usage: python survey_remaining.py [path to the 1Cat vllm_gaudi tree]

The 1Cat tree is a separate checkout, so its path is an argument rather than derived: run this
where both trees are visible, which is not the Gaudi box - that has torch but not the source.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[6]


def registered() -> set[str]:
    sys.path.insert(0, str(ROOT))
    from sglang.srt.hardware_backend.hpu.dsv4 import native_ops as N

    names: set[str] = set()
    for pattern in (
        r'"(custom_deepseek_v41_[a-z0-9_]+)\s*\(',
        r'\(\s*"(custom_deepseek_v41_[a-z0-9_]+)[^"]*",\s*_',
    ):
        names |= set(re.findall(pattern, pathlib.Path(N.__file__).read_text()))
    for table in ("_EXTRA_SCHEMAS", "_CACHE_SCHEMAS"):
        block = re.search(table + r"\s*=\s*\((.*?)\n\)", pathlib.Path(N.__file__).read_text(), re.S)
        if block:
            names |= set(re.findall(r'"(custom_deepseek_v41_[a-z0-9_]+)"', block.group(1)))
    return {n.replace("custom_deepseek_v41_", "").replace("_gaudi2", "") for n in names}


def main(vllm_root: str | None = None) -> None:
    done = registered()
    base = pathlib.Path(vllm_root) if vllm_root else ROOT
    referenced: dict[str, tuple[str, int, bool]] = {}
    for path in sorted(base.glob("vllm_gaudi/**/*.py")):
        lines = path.read_text().splitlines()
        for index, line in enumerate(lines):
            for match in re.finditer(r"custom_deepseek_v41_([a-z0-9_]+)", line):
                name = match.group(1).removesuffix("_gaudi2")
                if name in done or name in referenced:
                    continue
                # A bare mention in a required-ops list is not a call site.
                if "required_ops" in line or "hasattr" in line:
                    continue
                context = "\n".join(lines[max(0, index - 6): index + 8])
                referenced[name] = (path.name, index + 1, "else:" in context)
    print(f"{len(referenced)} referenced but unregistered; "
          f"{sum(1 for v in referenced.values() if v[2])} with a nearby fallback\n")
    for name, (file, line, fallback) in sorted(referenced.items()):
        print(f"  {name:56s} {'FALLBACK?' if fallback else '-':10s} {file}:{line}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
