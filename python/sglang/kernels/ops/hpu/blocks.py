"""Block geometry for the Gaudi2 TPC row kernels.

Deliberately free of ``triton`` and ``torch`` imports: the kernel launch code
and the CPU tests both need this arithmetic, and ``import sglang.kernels`` must
keep working on a box with no Triton build installed.  The constants are limits
enforced by the Gaudi2 backend's TTIR matchers, not tunables.
"""

from __future__ import annotations

#: TPC vector width is fixed at 2048 bits, i.e. this many bf16 lanes.
VECTOR_LANES = 128
#: Largest ``BLOCK_SIZE`` the backend's row matchers accept.
MAX_ROW_BLOCK = 16384
#: The backend rejects wider rows for the fused residual-add RMSNorm.
MAX_RMS_NORM_BLOCK = 8192
#: The fused SiLU-and-mul + quant kernel keeps its BF16 intermediate in VLM
#: (16 KiB) only up to this width; above it the backend rereads HBM and the
#: fused matcher no longer applies.
SILU_ROW_FAST_PATH_WIDTH = 4096


def row_block_size(n_cols: int, *, limit: int = MAX_ROW_BLOCK) -> int:
    """The smallest vector-multiple block that covers ``n_cols`` columns.

    Raises ``ValueError`` when the required block exceeds ``limit`` rather than
    emitting a kernel the backend would reject.
    """
    n_cols = int(n_cols)
    if n_cols <= 0:
        raise ValueError(f"n_cols must be positive, got {n_cols}")
    block = max(VECTOR_LANES, 1 << (n_cols - 1).bit_length())
    if block > limit:
        raise ValueError(
            f"Gaudi TPC row kernel block {block} exceeds the backend limit {limit} "
            f"for n_cols={n_cols}"
        )
    return block


def cdiv(value: int, divisor: int) -> int:
    """Ceiling division, used for launch grids."""
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    return -(-int(value) // int(divisor))
