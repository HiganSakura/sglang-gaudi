#!/usr/bin/env python3
"""Check a declaration's gemm operands before compiling it.

Almost every wasted round in this work has been the same shape of mistake:
operands transposed, extents mismatched, or a tensor's dtype assumed. A
compile failure reports none of it -- `synStatus 26`, or at best
`Invalid argument` at node creation -- and a graph that compiles can still be
wrong, because `gemm` accepts any tensor whose K agrees.

This reads a declaration's JSON and checks every `gemm` and `batch_gemm`
against the conventions, which were measured rather than inferred:

    gemm        A[K,M] x B[N,K] -> C[N,M]   transpose_b=false   (= a @ b)
                A[K,M] x B[K,N] -> C[N,M]   transpose_b=true    (= a @ b.T)
    batch_gemm  as gemm, with a trailing batch axis that broadcasts

    python validate_declaration.py graph.json
    python validate_declaration.py --spec spec.txt     (generates first)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

GEMMS = {"gemm", "batch_gemm", "batch_gemm_f32"}


def load(path: str, is_spec: bool) -> dict:
    if is_spec:
        here = Path(__file__).resolve().parent
        out = subprocess.run(
            [sys.executable, str(here / "emit_graph_declaration.py"), path],
            capture_output=True,
            check=True,
        )
        return json.loads(out.stdout)
    return json.loads(Path(path).read_text())


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    is_spec = "--spec" in argv
    if len(args) != 1:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    graph = load(args[0], is_spec)["graphs"][0]
    # Arithmetic uses the extent the graph actually runs at, which is
    # `min_shape`. `max_shape` is the declared maximum the glue checks, and a
    # kernel supporting more than the model uses has max > min.
    shapes = {t["name"]: list(t["min_shape"]) for t in graph["tensors"]}
    maxima = {t["name"]: list(t["max_shape"]) for t in graph["tensors"]}

    failures = 0
    checked = 0
    for node in graph["nodes"]:
        guid = node["guid"]
        if guid not in GEMMS:
            continue
        checked += 1
        inputs = node["input_tensors"]
        outputs = node["output_tensors"]
        params = node.get("params") or []
        if len(inputs) != 2 or len(outputs) != 1:
            print(f"   {guid}: {len(inputs)} in, {len(outputs)} out -- expected 2 and 1")
            failures += 1
            continue
        # synGEMMParams is (transpose_a, transpose_b), two bytes. transpose_a
        # was ignored until it mattered: the mHC comb gemm needs it, and
        # without reading it the check compared the wrong operands and passed.
        transpose_a = bool(params[0]) if len(params) >= 2 else False
        transpose_b = bool(params[1]) if len(params) >= 2 else False
        a, b, c = shapes[inputs[0]], shapes[inputs[1]], shapes[outputs[0]]

        # Rank is decided by the operands, not by A alone: a batched gemm may
        # broadcast a rank-2 activation against a rank-3 weight, which is what
        # the expert's W13 does.
        batched = len(a) == 3 or len(b) == 3 or len(c) == 3
        if batched:
            # A is [M, K, b] when transpose_a is set and [K, M, b] otherwise.
            m, k = (a[0], a[1]) if transpose_a else (a[1], a[0])
            ab = a[2] if len(a) == 3 else 1
            # B is [N, K, b] when transpose_b is clear and [K, N, b] when set.
            k_from_b = b[0] if transpose_b else b[1]
            n_from_b = b[1] if transpose_b else b[0]
            bb = b[2] if len(b) == 3 else 1
            cn, cm = c[0], c[1]
            cb = c[2] if len(c) == 3 else 1
            ok = (
                k == k_from_b
                and (cn, cm) == (n_from_b, m)
                and cb in (ab, bb, 1)
            )
            detail = (
                f"A{a} x B{b} -> C{c}; transpose_b={int(transpose_b)}: "
                f"expected K={k} from B, N,M=({n_from_b},{m}), "
                f"batch in {(ab, bb, 1)}"
            )
        else:
            m, k = (a[0], a[1]) if transpose_a else (a[1], a[0])
            if transpose_b:
                k2, n = b
            else:
                n, k2 = b
            cn, cm = c
            ok = k == k2 and (cn, cm) == (n, m)
            detail = (
                f"A{a} x B{b} -> C{c}; transpose_b={int(transpose_b)}: "
                f"expected K={k} from B and C=({n},{m})"
            )

        status = "ok" if ok else "MISMATCH"
        print(f"   {guid:<12} {status}")
        if not ok:
            print(f"      {detail}")
            failures += 1

    if checked == 0:
        print("no gemm nodes in this declaration")
        return 0
    if failures:
        print(f"\nFAILED: {failures} of {checked} gemm node(s) are inconsistent")
        return 1
    print(f"\nOK: {checked} gemm node(s) consistent with A[K,M] x B -> C[N,M]")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
