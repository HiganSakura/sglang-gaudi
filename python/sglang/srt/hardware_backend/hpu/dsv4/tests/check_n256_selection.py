"""Which expert operator does each tile width select, before and after n256 shards exist?

The n256 path exists so prefill can hand a wide tile to an operator that accepts one - K128 is a C1 kernel, so a
2,000-token prefill against K128 planes is 2,000 sequential calls (SERVING_PERFORMANCE.md 345). The selection is a pure
function of the tile width and one module flag precisely so it can be checked here, with no device: the two earlier
attempts at this choice failed inside the capture, once by mutating state and once by branching on a traced value.

Usage:

    python check_n256_selection.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from sglang.srt.hardware_backend.hpu import moe


def main() -> int:
    cases = [
        # (n256 shards?, tile tokens, expected operator)
        (False, 1, moe._PREPARED_OP),        # the decode path's operator
        (False, 128, moe._PREPARED_OP),      # and the wide tile's
        (True, 1, moe._PREPARED_OP_N256),    # n256 shards hand wide prefill tiles to the token-major operator
        (True, 128, moe._PREPARED_OP_N256),
    ]
    failures = 0
    original_n256 = moe._EXPERTS_N256
    try:
        for n256, tokens, expected in cases:
            moe.set_experts_n256(n256)
            got = moe._select_prepared_op_name(tokens)
            ok = got == expected
            failures += 0 if ok else 1
            print(
                f"n256={str(n256):5s} tokens={tokens:4d} -> {got:58s} {'OK' if ok else 'WRONG, expected ' + expected}",
                flush=True,
            )
    finally:
        moe.set_experts_n256(original_n256)
    print("n256 operator selection:", "PASSED" if not failures else f"FAILED ({failures})")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
