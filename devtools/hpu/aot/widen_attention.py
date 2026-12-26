#!/usr/bin/env python3
"""Rewrite the attention specs for a different head count, from the originals.

    python widen_attention.py 64 > /dev/null

**The point of starting from the originals is that substituting shapes by hand is a
guess about what each number means.** Widening to 64 by search-and-replace produced
two errors that only the toolchain caught:

  * `b_flat0` stayed `1x512` while the slice feeding it became `1x8x512`, so the
    reshape changed its element count;
  * `cat3` became `1x32768` -- it is four groups of 1024, so 4096 whatever the head
    count, and it only looked like the full query width because both were 4096.

So each shape here is *derived* from the head count and the group count, and the
same script produces 8 (which must reproduce the originals byte for byte), 16, 32
and 64.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: The tensors whose leading extent is the head count, by name. Everything else
#: keeps its shape whatever the widening does.
HEAD_INDEXED = ("query", "attn_out", "rotated", "grouped")

#: One scalar per head, and the kernel checks both against
#: `y.maxSizes[1] != x.maxSizes[1]`. **These are what made a three-node subgraph
#: fail while looking correct**: `b_attn_out` was sixteen wide and
#: `b_maxlogits`/`b_lse` were still eight.
PER_HEAD = ("maxlogits", "lse")
HEAD_DIM = 512
GROUPS = 8
O_RANK = 1024


def heads_per_group(heads: int) -> int:
    if heads % GROUPS:
        raise SystemExit(f"{heads} heads do not divide into {GROUPS} groups")
    return heads // GROUPS


#: The specs as they were when the recipes that currently work were built, kept
#: beside them as `.orig` so the widener depends on no repository state at all.
def original(name: str) -> str:
    """The committed `.orig`, read from disk.

    **Not from git.** The first version of this shelled out to
    `git show <rev>:<path>`, which worked in the checkout it was written in and
    failed in the one it was run in -- the host's repository does not have that
    revision. A tool whose input depends on the working copy of a *different*
    machine is a tool that works where it was tested.
    """
    return (HERE / f"{name}.orig").read_text()


def widen_block(text: str, heads: int) -> str:
    """`recipe_attention_block.spec`: 8 local heads -> `heads`."""
    per_group = heads_per_group(heads)
    out = []
    for line in text.splitlines(keepends=True):
        if line.startswith("tensor "):
            parts = line.split()
            name, shape = parts[1], parts[2]
            if name == "weights.attn_sink":
                # One scalar per head, and the kernel's contract is explicit:
                # `sink.geometry.maxSizes[0] == headCount`. It is the first input
                # `sparse_attn` validates, which is why a three-node prefix of
                # stage2 failed while the same two kernels passed in isolation
                # with a correctly-shaped sink.
                line = line.replace(shape, f"{heads}")
            elif name == "weights.wq_b":
                line = line.replace(shape, f"{heads * HEAD_DIM}x1280")
            elif name == "weights.wo_a":
                # The full checkpoint tensor: 8 groups of (O_RANK, heads_per_group*HEAD_DIM).
                line = line.replace(shape, f"{GROUPS * O_RANK}x{per_group * HEAD_DIM}")
            elif name.startswith("wo_a_g"):
                line = line.replace(shape, f"{O_RANK}x{per_group * HEAD_DIM}")
            elif name != "flat" and name.startswith("flat"):
                # One group's input: its own heads, flattened. **`flat` itself --
                # the eight-group concat, 1x8192 -- is not one of them**, and a
                # prefix test catches it the same way a shape test caught `cat3`.
                line = line.replace(shape, f"1x{per_group * HEAD_DIM}")
            elif name.startswith("slice"):
                # One group's heads, before the flatten.
                line = line.replace(shape, f"1x{per_group}x{HEAD_DIM}")
            elif name in PER_HEAD or name.removeprefix("b_") in PER_HEAD:
                line = line.replace(shape, f"1x{heads}")
            elif name == "cat3":
                # **Four groups of 1024, so 4096 at every head count.** This branch
                # used to sit after a shape test for `1x4096`, which meant it was
                # never reached and `cat3` was written as `1x8192`. A bisection
                # over subgraphs found it: every output up to `b_cat2` compiled and
                # `b_cat3` did not.
                line = line.replace(shape, f"1x{4 * O_RANK}")
            elif name in HEAD_INDEXED:
                # **Named, not inferred from the shape.** A predicate over
                # `1x512` also matches the KV path -- `kv_input` and `kv` are
                # `1x512` and are not head-indexed at all, and a predicate over
                # `1x4096` matches `cat3`.
                line = line.replace(shape, f"1x{heads}x{HEAD_DIM}")
            out.append(line)
            continue
        if "-> slice" in line and line.startswith("node slice"):
            parts = line.split()
            idx = [i for i, t in enumerate(parts) if t.startswith("i32=")]
            starts, ends = idx[5:10], idx[10:15]
            group = int(parts[starts[1]].split("=")[1]) // 1
            # `grouped` is 1x{heads}x512, so group N owns heads per_group*N ..
            parts[starts[1]] = f"i32={per_group * group}"
            parts[ends[1]] = f"i32={per_group * (group + 1)}"
            line = " ".join(parts) + "\n"
        elif "-> wo_a_g" in line and line.startswith("node slice"):
            parts = line.split()
            idx = [i for i, t in enumerate(parts) if t.startswith("i32=")]
            ends = idx[10:15]
            # The last five are the ends; the first of them is the column extent.
            for i in idx[10:15]:
                if parts[i].startswith("i32=") and int(parts[i].split("=")[1]) == 512:
                    parts[i] = f"i32={per_group * HEAD_DIM}"
                    break
            line = " ".join(parts) + "\n"
        out.append(line)
    return "".join(out)


def widen_front(text: str, heads: int) -> str:
    """`recipe_attention_front.spec`: the query path, which is the full width."""
    for old, new in (("4096x1280", f"{heads * HEAD_DIM}x1280"),
                     ("1x4096", f"1x{heads * HEAD_DIM}"),
                     ("1x8x512", f"1x{heads}x{HEAD_DIM}")):
        text = text.replace(old, new)
    return text


def main() -> int:
    heads = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    per_group = heads_per_group(heads)
    print(f"  heads {heads}: {per_group} per group, "
          f"wo_a {GROUPS * O_RANK}x{per_group * HEAD_DIM}, "
          f"wq_b {heads * HEAD_DIM}x1280", file=sys.stderr)
    for name, fn in (("recipe_attention_block.spec", widen_block),
                     ("recipe_attention_front.spec", widen_front)):
        source = original(name)
        (HERE / name).write_text(fn(source, heads))
        print(f"  wrote {name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
