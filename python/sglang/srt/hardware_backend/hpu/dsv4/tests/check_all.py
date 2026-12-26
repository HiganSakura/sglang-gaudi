"""Run every static check in this directory and summarise.

These are the checks that need no GPU, no HPU and no harness. They exist because most of what
went wrong in this port was not arithmetic but reference: a transpose on the wrong axis, a write
returning data where a caller expects a fence, a test naming an op that no longer exists, a
checker quietly examining two thirds of its subjects.

Usage:

    python check_all.py [path to the 1Cat checkout]

The 1Cat path is optional; without it the schema comparison is skipped, since that is the only
check that needs the other tree. Each check prints its own denominator - how many subjects it
examined - because a checker that misses cases returns fewer results rather than raising, and a
clean line with a shrunken denominator looks exactly like success.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# Every checker that exists must be registered below, and this number must match.  A check that
# is written but never appended does not make the run "7 of 8" - it makes it "7 of 7", which
# reads as complete.  That happened while adding check_calls.py.
# Seven checks always run; the schema comparison needs the 1Cat checkout, so the expected total
# depends on whether a path was given.  A fixed number would either fail every run without it or
# hide a check that was never wired in.
EXPECTED_BLOCKING = 7
EXPECTED_BLOCKING_WITH_ONE_CAT = 8


def run(script: str, *args: str) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, str(HERE / script), *args], capture_output=True, text=True
    )
    return result.returncode, (result.stdout + result.stderr).strip()


def main() -> int:
    one_cat = sys.argv[1] if len(sys.argv) > 1 else None
    checks = [
        ("check_syntax.py", ()),
        ("check_names.py", ()),
        ("check_test_refs.py", ()),
        ("check_duplicates.py", ()),
        ("check_registration.py", ()),
        ("check_orphans.py", ()),
        ("check_calls.py", ()),
    ]
    if one_cat:
        checks.append(("check_schemas.py", (one_cat,)))
    failed = 0
    for script, args in checks:
        code, output = run(script, *args)
        label = "PASS" if code == 0 else "FAIL"
        print(f"{label}  {script}")
        for line in output.splitlines():
            print(f"      {line}")
        failed += 0 if code == 0 else 1
    if not one_cat:
        print("SKIP  check_schemas.py (no 1Cat path given)")
    # Coverage is informational: it errs toward reporting gaps that f-string loops already cover.
    code, output = run("check_coverage.py")
    print("INFO  check_coverage.py")
    for line in output.splitlines()[:1]:
        print(f"      {line}")
    code, output = run("report_reach.py")
    print("INFO  report_reach.py")
    for line in output.splitlines():
        print(f"      {line}")
    present = {path.name for path in HERE.glob("check_*.py")} - {"check_all.py", "check_coverage.py"}
    if not one_cat:
        # the schema comparison is the only one that needs the 1Cat tree, so its absence is a
        # precondition of this run rather than a check that was never wired in
        present.discard("check_schemas.py")
    registered = {name for name, _ in checks}
    missing = sorted(present - registered)
    print(f"\n{len(checks) - failed} of {len(checks)} blocking checks passed")
    if missing:
        print(f"  NOT WIRED IN: {missing}")
    expected = EXPECTED_BLOCKING_WITH_ONE_CAT if one_cat else EXPECTED_BLOCKING
    if len(checks) != expected:
        print(f"  expected {expected} blocking checks, ran {len(checks)}")
        return 1
    if missing:
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
