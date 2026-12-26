"""Does restore_n256_scale_u8 recover the E8M0 code plane?

The kernel decodes the scale as `codes << 7` reinterpreted as bfloat16 - which is 2^(code-127) -
and restore_n256_scale_u8 returns the plane it indexes.  This builds a forward transform from the
inverse of that function and checks the round trip, the same way the MXFP4 and Q16/S16 transforms
were settled, rather than guessing again.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))
import numpy as np
import torch
from sglang.srt.hardware_backend.hpu.dsv4.n256_layout import restore_n256_scale_u8

E, BLOCKS, K = 2, 3, 128          # int16 stream per block = K*8
G = K // 32                       # scale groups per row

def forward(codes: np.ndarray) -> np.ndarray:
    """Build int16 storage whose first 256 bytes per 512-byte chunk hold `codes`.

    restore_n256_scale_u8 expands int16 to little-endian bytes, takes the first 256 bytes of
    each 512-byte chunk, then maps out[block*256 + t*128 + r, g] from chunk byte (t*128+r).
    Inverting that means placing codes[block*256 + t*128 + r, g] there.  Byte i of a
    little-endian int16 stream belongs to element i//2, half i%2.
    """
    words = np.zeros((E, BLOCKS, K * 8), dtype=np.uint16)
    for block in range(BLOCKS):
        for t in range(2):
            for r in range(128):
                row = block * 256 + t * 128 + r
                byte_index = t * 128 + r
                for g in range(G):
                    elem = g * 256 + byte_index // 2
                    value = codes[:, row, g].astype(np.uint16)
                    if byte_index % 2 == 0:
                        words[:, block, elem] = (words[:, block, elem] & 0xFF00) | value
                    else:
                        words[:, block, elem] = (words[:, block, elem] & 0x00FF) | (value << 8)
    return words.view(np.int16)

codes = np.random.default_rng(0).integers(2, 255, (E, BLOCKS * 256, G), dtype=np.uint8)
planes = forward(codes)
got = restore_n256_scale_u8(torch.from_numpy(planes)).cpu().numpy()
print(f"stored {planes.shape} int16 -> restored {got.shape} uint8")
assert got.shape == codes.shape, (got.shape, codes.shape)
assert got.dtype == np.uint8, got.dtype
if np.array_equal(got, codes):
    print("ROUND TRIP HOLDS: restore_n256_scale_u8 returns the E8M0 code plane")
    print("   so the N256 scale side is code -> (code << 7) as bfloat16 = 2^(code-127)")
else:
    differ = np.count_nonzero(got != codes)
    print(f"ROUND TRIP FAILS: {differ}/{codes.size} entries differ")
    print(f"  got  [0,0,:6] {got[0,0,:6].tolist()}")
    print(f"  want [0,0,:6] {codes[0,0,:6].tolist()}")
    raise SystemExit(1)
print("\nN256 SCALE ROUND TRIP PASSED")
