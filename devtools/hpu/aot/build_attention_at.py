#!/usr/bin/env python3
"""Widen to N heads, regenerate the stages, **check what was written**, then compile.

    python build_attention_at.py 16

The check is the point. The previous bisection believed it was testing 16 and 32 heads
and was testing 64, because the widening writes four files in two steps and nothing
read back what the last step produced. **A build that does not verify its own input is
a build whose result is about something else.**
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEAD_DIM = 512
GROUPS = 8


def run(cmd: list[str], **kw) -> str:
    result = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, **kw)
    if result.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{result.stderr[-2000:]}")
    return result.stdout


def check(heads: int) -> list[str]:
    """Read the generated specs and confirm they are for `heads` heads."""
    per_group = heads // GROUPS
    problems = []
    stage1 = (HERE / "stage1.spec").read_text()
    stage2 = (HERE / "stage2.spec").read_text()

    want_wq_b = f"tensor weights.wq_b {heads * HEAD_DIM}x1280"
    if want_wq_b not in stage1:
        have = re.search(r"tensor weights\.wq_b (\S+)", stage1)
        problems.append(f"stage1 wq_b is {have.group(1) if have else '?'}, "
                        f"want {heads * HEAD_DIM}x1280")
    want_query = f"tensor a_query 1x{heads}x{HEAD_DIM}"
    if want_query not in stage1:
        have = re.search(r"tensor a_query (\S+)", stage1)
        problems.append(f"stage1 a_query is {have.group(1) if have else '?'}, "
                        f"want 1x{heads}x{HEAD_DIM}")

    # **`query` is a stage-2 boundary tensor the builder declares itself**, so it
    # is the one place the head count can be written twice and disagree.
    want_q = f"tensor query 1x{heads}x{HEAD_DIM}"
    if want_q not in stage2:
        have = re.search(r"tensor query (\S+)", stage2)
        problems.append(f"stage2 query is {have.group(1) if have else '?'}, "
                        f"want 1x{heads}x{HEAD_DIM}")
    want_attn = f"tensor b_attn_out 1x{heads}x{HEAD_DIM}"
    if want_attn not in stage2:
        have = re.search(r"tensor b_attn_out (\S+)", stage2)
        problems.append(f"stage2 b_attn_out is {have.group(1) if have else '?'}, "
                        f"want 1x{heads}x{HEAD_DIM}")
    want_wo_a = f"tensor weights.wo_a {GROUPS * 1024}x{per_group * HEAD_DIM}"
    if want_wo_a not in stage2:
        have = re.search(r"tensor weights\.wo_a (\S+)", stage2)
        problems.append(f"stage2 wo_a is {have.group(1) if have else '?'}, "
                        f"want {GROUPS * 1024}x{per_group * HEAD_DIM}")

    # The slices carry the head count in their parameters, so they are the check
    # that the whole chain agrees rather than just the declarations.
    slice1 = re.search(r"node slice b_grouped -> b_slice1\s+(.*)", stage2)
    if slice1:
        fields = [int(v) for v in re.findall(r"i32=(-?\d+)", slice1.group(1))]
        start, end = fields[6], fields[11]
        if (start, end) != (per_group, 2 * per_group):
            problems.append(f"stage2 b_slice1 takes heads {start}..{end}, "
                            f"want {per_group}..{2 * per_group}")
    else:
        problems.append("stage2 has no b_slice1")
    return problems


def main() -> int:
    heads = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    per_group = heads // GROUPS
    run(["python3", "widen_attention.py", str(heads)])
    for stage in ("1", "2"):
        # The builders print their spec to stdout, so the write *is* the run.
        (HERE / f"stage{stage}.spec").write_text(
            run(["python3", f"build_stage{stage}_spec.py"]))
    print(f"  {heads} heads ({per_group} per group): "
          f"wrote the block, the front, stage1 and stage2")

    problems = check(heads)
    if problems:
        for p in problems:
            print(f"  MISMATCH: {p}", file=sys.stderr)
        return 2
    print(f"  verified: wq_b {heads * HEAD_DIM}x1280, a_query 1x{heads}x{HEAD_DIM}, "
          f"wo_a {GROUPS * 1024}x{per_group * HEAD_DIM}, "
          f"b_slice1 heads {per_group}..{2 * per_group}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
