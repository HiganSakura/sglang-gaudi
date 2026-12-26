"""Run every DSV4 op/port test and report a single pass/fail.

Each test file is a self-checking script rather than a pytest module, because the
assertions need real HPU torch and a distributed launch that pytest's process model makes
awkward.  Running them as subprocesses also keeps a segfault in one from hiding the rest.

Usage: python run_all.py [-q]
"""

from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = sorted(p.name for p in HERE.glob("test_*.py"))

# A per-file timeout.  Without one, a single hanging test blocks the whole run and the output so
# far is never printed - which is exactly the failure mode a first execution on unfamiliar
# hardware is most likely to produce.  Generous because a first HPU initialisation is slow.
TIMEOUT_SECONDS = float(os.environ.get("DSV4_TEST_TIMEOUT", "900"))


def main(argv: list[str]) -> int:
    quiet = "-q" in argv
    failures = []
    for name in TESTS:
        try:
            proc = subprocess.run(
                [sys.executable, str(HERE / name)],
                capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            print(f"  HANG  {name}  (>{TIMEOUT_SECONDS:.0f}s)")
            failures.append((name, "", f"timed out after {TIMEOUT_SECONDS:.0f}s"))
            continue
        ok = proc.returncode == 0
        if ok:
            print(f"  PASS  {name}")
            if not quiet:
                for line in proc.stdout.splitlines():
                    if line.strip() and "lazy mode" not in line:
                        print(f"          {line}")
        else:
            # Report *how* it failed.  A test that exits non-zero with empty stdout and stderr has
            # crashed before its first print, and a negative return code says it died on a signal -
            # a different bug from one that printed an assertion and exited 1.  Without this the
            # failure record is a name and two empty strings (round 108).
            how = (
                f"signal {-proc.returncode}"
                if proc.returncode < 0
                else f"exit {proc.returncode}"
            )
            empty = (
                " (no output at all)"
                if not proc.stdout.strip() and not proc.stderr.strip()
                else ""
            )
            print(f"  FAIL  {name}  [{how}]{empty}")
            failures.append((f"{name} [{how}]{empty}", proc.stdout, proc.stderr))
    print()
    if failures:
        print(f"{len(failures)}/{len(TESTS)} FAILED")
        for name, out, err in failures:
            print(f"\n--- {name} ---\n{out}\n{err}")
        return 1
    print(f"ALL {len(TESTS)} TEST FILES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
