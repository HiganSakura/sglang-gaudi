"""N256 expert layout: the permutation 1Cat's prepared shards actually use.

**This is not the same layout as** ``checkpoint_layout.prepare_q16`` /
``n256_layout.restore_n256_mxfp4_u8``. Those implement one N256 contract; the prepared directory on
disk was produced by 1Cat's ``deepseek_v41_expert_n256``, and reading it through the other pair yields
bytes that are not a permutation of the source. See ``SERVING_PERFORMANCE.md`` section 13.

Ported from ``vllm_gaudi/ops/deepseek_v41_expert_n256.py`` (Apache-2.0), whose LAYOUT is::

    version 3
    q16    "n256-k-major-adjacent-n-nibbles"
    s16    "group32-original-u8-plane-relative-fp8-exponent-u8-plane"
    decode_partition [256, 128]
    format "gaudi2-e4m3-bias7-normal-results"
    scale  "minimum-covering-channel-power-of-two"

``restore_expert`` is pure numpy and is reproduced here unchanged in behaviour, so this port has no
dependency on the vLLM plugin.
"""

from __future__ import annotations

import numpy as np

LAYOUT = {
    "version": 3,
    "q16": "n256-k-major-adjacent-n-nibbles",
    "s16": "group32-original-u8-plane-relative-fp8-exponent-u8-plane",
    "decode_partition": [256, 128],
    "format": "gaudi2-e4m3-bias7-normal-results",
    "scale": "minimum-covering-channel-power-of-two",
}

#: Bytes of the scale plane that are the original E8M0 codes, then the relative FP8 exponent
#: offsets.  256 of each, interleaved per (block, group).
_SCALE_PLANE = 256

#: ``restore_expert`` returns at most this many bytes per expert, so the caller can bound a read
#: before allocating rather than after.
def restore_expert(
    q: np.ndarray, planes: np.ndarray, *, require_n256_tiling: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Recover the exact N128 Q16/S16 bytes for compatibility validation.

    ``q`` is I16 ``[blocks, k*64]`` and ``planes`` I16 ``[blocks, k*8]``; the scale plane is I16
    storage but its payload is bytes, so a caller must *reinterpret* a BF16-labelled tensor as
    int16 rather than converting it.
    """
    if q.dtype != np.dtype("<i2") or planes.dtype != np.dtype("<i2") or q.ndim != 2:
        raise ValueError("N256 storage must use rank-two I16 expert tensors")
    blocks, stream = q.shape
    k = stream // 64
    # The 8192 test is `k % 128 == 0`, which the up/gate projection satisfies (k = 2560) and the
    # down projection does not (k = 576).  Every slice below needs only `k` even, so the test is
    # stricter than this function's own arithmetic - it exists because the *device kernel* tiles K in
    # 256-element blocks and 1152 = 4.5 x 256.  ``require_n256_tiling=False`` is therefore only for a
    # caller that is doing the weight-side re-layout and not feeding a kernel that assumes the tiling;
    # it is not a general relaxation, and the shape test below still applies in both modes.
    if (require_n256_tiling and stream % 8192) or planes.shape != (blocks, k * 8):
        raise ValueError(
            "Invalid N256/K128 dimensions"
            + ("" if require_n256_tiling else " (planes shape, not tiling)")
        )
    packed = q.view(np.uint8).reshape(blocks, k, 128)
    raw = np.empty((blocks * 2, k // 2, 128), dtype=np.uint8)
    for half in range(2):
        even = packed[:, 0::2, half * 64:(half + 1) * 64]
        odd = packed[:, 1::2, half * 64:(half + 1) * 64]
        raw[half::2, :, 0::2] = (even & 15) | ((odd & 15) << 4)
        raw[half::2, :, 1::2] = (even >> 4) | (odd & 240)
    original = planes.view(np.uint8).reshape(blocks, k // 32, 512)[..., :_SCALE_PLANE]
    codes = original.reshape(blocks, k // 32, 2, 128).transpose(0, 2, 1, 3).reshape(
        blocks * 2, k // 32 * 128
    )
    return raw.view("<i2").reshape(blocks * 2, k * 32), (codes.astype("<u2") << 7)


def nibbles_from_q16(q16: np.ndarray) -> np.ndarray:
    """The raw MXFP4 nibble stream of a restored N128 Q16 tensor.

    ``restore_expert`` hands back I16 words; the codes live in the bytes, so this is the view a
    dequantizer needs rather than the words themselves.
    """
    return q16.view(np.uint8)


def e8m0_codes(s16: np.ndarray) -> np.ndarray:
    """E8M0 exponent bytes of a restored S16 tensor, one per 32-value group.

    ``restore_expert`` returns the codes shifted left by 7 into u16; the byte is the exponent.
    """
    codes = s16.astype("<u2") >> 7
    if np.any(codes > 255):
        raise ValueError("E8M0 code out of range after restore")
    return codes.astype(np.uint8)


def expert_fp4_pair(
    q16: np.ndarray,
    s16: np.ndarray,
    out_dim: int,
    in_dim: int,
    *,
    require_n256_tiling: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """One prepared expert as the ``(weight, scale)`` pair sglang's FP4 path consumes.

    ``fp8.py`` converts a DSV4 FP4 expert to FP8 block-128 with two assertions that *are* its input
    contract (``sglang/srt/layers/quantization/fp8.py``, around line 220)::

        in_dim *= 2                                  # the packed tensor is [out, in/2]
        assert scale.size(1) == in_dim // fp32_block  # one E8M0 byte per 32 K-values

    This returns exactly those two arrays: ``weight`` as uint8 ``[out, in/2]`` (two nibbles per byte)
    and ``scale`` as uint8 ``[out, in/32]``.  The counts are not approximated - they are checked
    against the declared expert geometry, so a mismatched layout raises instead of producing a
    plausible array of the wrong shape.

    **What this does not claim.** The reshape is *shape*-feasible (section 26 of
    ``SERVING_PERFORMANCE.md`` proves the byte and element counts match exactly), but whether the
    restored byte order is already row-major ``[out, in/2]`` - as opposed to needing a transpose,
    which would give the right shape and the wrong weights - is **not established by shape**. It has
    to be settled by decoding one expert through both paths and comparing, or by a model producing
    correct tokens. Until then this function is geometry-correct and order-unverified, and the
    docstring says so rather than implying more.
    """
    if q16.dtype != np.dtype("<i2") or s16.dtype != np.dtype("<i2"):
        raise ValueError("expert storage must be int16; a BF16-labelled scale plane is int16 payload")
    restored_q, restored_s = restore_expert(
        q16, s16, require_n256_tiling=require_n256_tiling
    )

    # The geometry comes from the PLAN (`original_shape`), not from the restored array's shape.
    # Deriving it from the array is what produced a 4608x163840 reading in the first attempt: the
    # restored form is `[blocks, words]` and neither axis is `out_dim`, so any factorization invented
    # here would be a guess dressed as arithmetic.  The caller passes what the plan declares and this
    # function checks the counts against it.
    if out_dim <= 0 or in_dim <= 0:
        raise ValueError(f"expert geometry must be positive, got [{out_dim}, {in_dim}]")

    weight = restored_q.view(np.uint8)
    if weight.size != out_dim * (in_dim // 2):
        raise ValueError(
            f"restored weight has {weight.size} bytes, [out={out_dim}, in/2={in_dim // 2}] needs "
            f"{out_dim * (in_dim // 2)}"
        )
    weight = weight.reshape(out_dim, in_dim // 2)

    codes = (restored_s.astype("<u2") >> 7).astype(np.uint8)
    if codes.size != out_dim * (in_dim // 32):
        raise ValueError(
            f"restored scales have {codes.size} codes, [out={out_dim}, in/32={in_dim // 32}] needs "
            f"{out_dim * (in_dim // 32)}"
        )
    return weight, codes.reshape(out_dim, in_dim // 32)
