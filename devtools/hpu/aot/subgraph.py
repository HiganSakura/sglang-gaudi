#!/usr/bin/env python3
"""Emit the part of a spec that a chosen output tensor actually depends on.

    python subgraph.py stage2.spec b_grouped > /tmp/sub.spec

Truncating the node list is **not** a subset: an unused tensor is still declared,
still sized, and still allocated, so a declaration can fail on a tensor no surviving
node touches. That is what a three-node prefix of stage2 did.
"""

from __future__ import annotations

import sys
from pathlib import Path


def parse(path: Path):
    tensors, nodes = [], []
    for line in path.read_text().splitlines(keepends=True):
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        parts = stripped.split()
        if parts[0] == "tensor":
            tensors.append((parts[1], line))
        elif parts[0] == "node":
            arrow = parts.index("->")
            inputs = [n for n in ",".join(parts[2:arrow]).split(",") if n]
            outputs = [n for n in parts[arrow + 1].split(",") if n]
            nodes.append((parts[1], inputs, outputs, line))
    return tensors, nodes


def main() -> int:
    spec = Path(sys.argv[1])
    wanted = set(sys.argv[2].split(","))
    tensors, nodes = parse(spec)

    # Walk backwards from the wanted tensors: a node is kept only if it produces
    # something kept, and then its inputs are kept too.
    keep_nodes: list = []
    keep_tensors = set(wanted)
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node in keep_nodes:
                continue
            if any(out in keep_tensors for out in node[2]):
                keep_nodes.append(node)
                for name in node[1]:
                    if name not in keep_tensors:
                        keep_tensors.add(name)
                        changed = True

    # Inputs of the kept nodes that no kept node produces are genuine inputs and
    # must stay declared; everything else reachable is kept.
    declared = {t[0] for t in tensors}
    missing = keep_tensors - declared
    if missing:
        print(f"  undeclared: {sorted(missing)}", file=sys.stderr)
        return 1

    # **A kept node must have every output declared, not only the reachable ones.**
    # `sparse_attn` produces `out`, `maxlogits` and `lse`; the walk above adds
    # `out` because `b_grouped` depends on it and never mentions the other two,
    # so the emitted spec names tensors it does not declare. That is the same
    # class of error as truncating the node list: an artifact that is not the
    # thing it claims to be.
    for _kind, _ins, outs, _line in keep_nodes:
        for name in outs:
            keep_tensors.add(name)

    order = {t[0]: i for i, t in enumerate(tensors)}
    for name, _ in tensors:
        if name in keep_tensors:
            print(dict(tensors)[name], end="")
    for node in sorted(keep_nodes, key=lambda n: order.get(n[2][0], 0)):
        print(node[3], end="")
    print(f"  {len(keep_tensors)} tensors, {len(keep_nodes)} nodes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
