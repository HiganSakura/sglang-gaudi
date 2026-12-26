"""Prove ``pack_n256_mxfp4_u8`` inverts ``restore_n256_mxfp4_u8``.

The n256 repack is what the fast token-major expert operators need, and it is also the step that would quietly corrupt
300 GB of shards if it were wrong.  It needs no device: a permutation of nibbles can be checked on CPU, which is the
point - the packer is proven before it is ever used to write anything.

Usage:

    python check_n256_roundtrip.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch

from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import (
    _MXFP4_K_GROUP,
    _N128,
    _N256,
    pack_n256_mxfp4_u8,
    restore_n256_mxfp4_u8,
)

CASES = [
    (2, 256, 16384),   # one N256 block
    (2, 512, 32768),   # two blocks, wider stream
    (3, 768, 16384),   # odd expert count, three blocks
]


def main() -> int:
    torch.manual_seed(0)
    failures = 0
    for experts, n, stream in CASES:
        planes = torch.randint(0, 255, (experts, n // _N256, stream), dtype=torch.int16)
        restored = restore_n256_mxfp4_u8(planes)
        repacked = pack_n256_mxfp4_u8(restored)
        same = torch.equal(repacked, planes)
        failures += 0 if same else 1
        print(
            f"E={experts} N={n} stream={stream}: {tuple(planes.shape)} -> "
            f"{tuple(restored.shape)} -> {tuple(repacked.shape)}  {'OK' if same else 'MISMATCH'}",
            flush=True,
        )
    print("n256 round trip:", "PASSED" if not failures else f"FAILED ({failures})")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
