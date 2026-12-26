"""The archive is a boundary, not a folder: nothing under python/ may import an archived module.

Archiving a runtime module (`devtools/hpu/archived/`) only means something if the package cannot grow a dependency on
it again, so this test reads every Python file the server imports and fails on an import of an archived name.  It also
fails on an archived name that no longer exists, so the list cannot rot.

No model, no device: it is a source scan, and it is the check that makes the archival step of the plan enforceable.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[7]  # the repository root
PACKAGE = ROOT / "python"
ARCHIVE = ROOT / "devtools/hpu/archived"

#: Archived modules, by the name an import would use.  Adding a module here is the archival step; restoring one is a
#: `git mv` back and deleting its row.
ARCHIVED = ("prepared_tp4", "pp_wire", "scheduler_pp_mixin", "tp2_prepared")

assert ARCHIVE.is_dir(), ARCHIVE
for name in ARCHIVED:
    assert (ARCHIVE / f"{name}.py").exists(), f"{name} is listed as archived but is not in {ARCHIVE}"
print(f"the archive holds every listed module: {', '.join(ARCHIVED)}")

# --- no package file imports an archived name ----------------------------------------------------------
offenders = []
for path in PACKAGE.rglob("*.py"):
    text = path.read_text(errors="replace")
    for name in ARCHIVED:
        pattern = re.compile(
            rf"^\s*(?:from\s+\S+\s+import\s+[^\n]*\b{name}\b|import\s+[^\n]*\b{name}\b)", re.M
        )
        if pattern.search(text):
            offenders.append((str(path.relative_to(ROOT)), name))
assert not offenders, f"the package still imports archived modules: {offenders}"
print("no file under python/ imports an archived module")

# --- the archive is outside the package, so it cannot be imported by accident --------------------------
assert PACKAGE not in ARCHIVE.parents, "the archive must not live inside the package"
print("the archive lives outside the package, so it is not importable as part of the server")

# --- and the live TP2 x PP2 modules are still where the package expects them ---------------------------
# They are deliberately not archived: the serving path imports them today, and moving them would break the tree
# rather than archive it (devtools/hpu/archived/README.md says which, and why).
LIVE = (
    "python/sglang/srt/hardware_backend/hpu/dsv4/prepared_load.py",
    "python/sglang/srt/hardware_backend/hpu/dsv4/prepared_assignment.py",
)
missing = [path for path in LIVE if not (ROOT / path).exists()]
assert not missing, f"a module the serving path still imports went missing: {missing}"
print("the TP2 x PP2 modules the serving path still imports are in place, not archived")

# --- a TP/PP layout fails with the archive's sentence, not an AttributeError ---------------------------
# The guard is the first statement of Scheduler.__init__, so it can be checked without building a scheduler: a layout
# that asks for pipeline parallelism must be refused before anything else runs.
import sglang.srt.managers.scheduler as _scheduler  # noqa: E402


class _PP2:
    pp_size = 2


_saved = _scheduler.get_parallel
_scheduler.get_parallel = lambda: _PP2()
try:
    try:
        _scheduler.Scheduler.__init__(None, None, None)
    except RuntimeError as exc:
        assert "archived" in str(exc), exc
        assert "DP-X" in str(exc), exc
    else:
        raise AssertionError("a pp_size of 2 was accepted by the scheduler")
finally:
    _scheduler.get_parallel = _saved
print("a pp_size > 1 is refused at the top of the scheduler with the archive's explanation")
