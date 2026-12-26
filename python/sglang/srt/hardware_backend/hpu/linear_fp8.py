"""Gaudi implementations of the FP8 block-quantized linears.

The Gaudi2 bridge has neither the Triton/CUTLASS block-FP8 GEMMs nor FP8 tensor
cores, and its ``float8_e4m3fn`` handling is only correct below the top binade:
every byte in ``0x78..0x7e`` (values 256..448) decodes to ``inf``/``NaN`` and
every value encoded from 256 upwards collapses onto ``0x78``.  The checkpoint
does use the whole e4m3 range, so neither side may go through the bridge's own
cast.

What the bridge does execute well is integer gathers, so the checkpoint's byte
patterns are decoded through an exact 256-entry table instead.  The block
scales are then applied with an elementwise multiply while the weight is
expanded, producing a ``bfloat16`` matrix that a plain ``F.linear`` consumes.

The weight is dequantized once and cached: the checkpoint keeps its fp8 weights
in device memory (which is what makes the model fit on eight cards) and only
the expansion is done eagerly.  The activations are *not* quantized -- the
reference Habana block-FP8 path likewise feeds the dequantized weight to a
``linear`` in ``input.dtype``, and bf16 accumulation carries far more mantissa
than one fp8 round trip would.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

FP8_MAX = 448.0

# ``torch.hpu`` keeps a per-device decode table; the table is 1 KiB so it is
# cheap to hold one per device rather than moving it on every call.
_LUT_CACHE: Dict[int, torch.Tensor] = {}

# Dequantized weights, keyed by identity of the fp8 tensors they came from.
# Holding the source tensors keeps the keys alive, so a recycled data pointer
# can never alias a stale entry.
_DEQUANT_CACHE: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_DEQUANT_CACHE_BYTES = 0
_BUDGET_WARNED = False
_CACHE_BUDGET_OVERRIDE: Optional[int] = None


def _fp8_e4m3fn_decode_lut(device: torch.device) -> torch.Tensor:
    """Exact ``float8_e4m3fn`` decode table for the 256 byte patterns."""
    key = device.index if device.index is not None else -1
    lut = _LUT_CACHE.get(key)
    if lut is None:
        values = []
        for byte in range(256):
            sign = -1.0 if byte & 0x80 else 1.0
            exponent = (byte >> 3) & 0xF
            mantissa = byte & 0x7
            if exponent == 0:
                value = mantissa * 2.0**-9
            elif exponent == 0xF and mantissa == 0x7:
                value = float("nan")
            else:
                value = 2.0 ** (exponent - 7) * (1.0 + mantissa / 8.0)
            values.append(sign * value)
        lut = torch.tensor(values, dtype=torch.float32, device=device)
        _LUT_CACHE[key] = lut
    return lut


def decode_fp8_e4m3fn(value: torch.Tensor) -> torch.Tensor:
    """Decode an e4m3 byte tensor to float32 without the bridge's cast."""
    lut = _fp8_e4m3fn_decode_lut(value.device)
    return lut[value.contiguous().view(torch.uint8).long()]


def dequantize_block_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Expand a block-FP8 matrix to ``dtype`` with its per-block scales."""
    block_rows, block_columns = int(block_size[0]), int(block_size[1])
    leading = weight.shape[:-2]
    rows, columns = weight.shape[-2], weight.shape[-1]
    if rows % block_rows or columns % block_columns:
        raise ValueError("FP8 weight is not aligned to its block size")
    scale = scale_inv.reshape(*leading, rows // block_rows, columns // block_columns)
    chunk_rows = _expansion_chunk_rows(rows, columns, block_rows)
    if leading or chunk_rows >= rows:
        return _expand_block_fp8(weight, scale, block_rows, block_columns, dtype)
    # The expansion holds an int64 index, an fp32 decode and an fp32 scale per
    # element, about 10x the bf16 result; done whole, the 6144 x 25600 Engram wkv
    # asks for 2.7 GB at its first forward, which a TP2 x PP2 rank does not have.
    out = torch.empty((rows, columns), dtype=dtype, device=weight.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        out[start:stop] = _expand_block_fp8(
            weight[start:stop],
            scale[start // block_rows : stop // block_rows],
            block_rows,
            block_columns,
            dtype,
        )
    return out


#: Elements expanded per chunk; arbitrary, sized so a chunk's temporaries stay near 128 MiB.
_EXPANSION_CHUNK_ELEMENTS = 8 * 1024 * 1024


def _expansion_chunk_rows(rows: int, columns: int, block_rows: int) -> int:
    """Rows per chunk: a multiple of the block height, at least one block."""
    blocks = max(1, _EXPANSION_CHUNK_ELEMENTS // max(1, columns * block_rows))
    return min(rows, blocks * block_rows)


def _expand_block_fp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_rows: int,
    block_columns: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    scale = scale.float()
    scale = scale.repeat_interleave(block_rows, -2).repeat_interleave(block_columns, -1)
    return (decode_fp8_e4m3fn(weight) * scale).to(dtype)


def dequantize_activation(
    quantized: torch.Tensor, scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Decode an already-quantized fp8 activation with its per-group scales."""
    columns = quantized.shape[-1]
    blocks = decode_fp8_e4m3fn(quantized).reshape(-1, columns // block_size, block_size)
    expanded = scale.reshape(-1, columns // block_size, 1).float()
    return (blocks * expanded).reshape(quantized.shape)


def _cache_budget_bytes() -> int:
    if _CACHE_BUDGET_OVERRIDE is not None:
        return _CACHE_BUDGET_OVERRIDE
    return int(os.environ.get("SGLANG_HPU_FP8_DEQUANT_CACHE_MB", "8192")) * 1024 * 1024


def set_dequant_cache_budget_bytes(limit: Optional[int]) -> None:
    """Override the expansion-cache budget (``None`` restores the env default)."""
    global _CACHE_BUDGET_OVERRIDE
    _CACHE_BUDGET_OVERRIDE = limit


def _dequant_cache_key(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_size, dtype: torch.dtype
) -> tuple:
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.stride(),
        scale_inv.data_ptr(),
        tuple(scale_inv.shape),
        (int(block_size[0]), int(block_size[1])),
        dtype,
        weight.device.type,
        weight.device.index,
    )


def dequantize_block_fp8_cached(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``dequantize_block_fp8`` with the expansion memoized per weight.

    A model's fp8 weights are immutable after loading, so the dequantized
    matrix is a pure function of tensors the module already owns.  The cache is
    bounded: once the budget is exhausted the expansion falls back to being
    recomputed on every call.
    """
    global _DEQUANT_CACHE_BYTES, _BUDGET_WARNED
    key = _dequant_cache_key(weight, scale_inv, block_size, dtype)
    entry = _DEQUANT_CACHE.get(key)
    if entry is not None and entry[0] is weight and entry[1] is scale_inv:
        return entry[2]
    dequantized = dequantize_block_fp8(weight, scale_inv, block_size, dtype)
    nbytes = dequantized.numel() * dequantized.element_size()
    if nbytes <= _cache_budget_bytes() - _DEQUANT_CACHE_BYTES:
        _DEQUANT_CACHE[key] = (weight, scale_inv, dequantized)
        _DEQUANT_CACHE_BYTES += nbytes
    elif not _BUDGET_WARNED:
        _BUDGET_WARNED = True
        logger.warning(
            "HPU FP8 dequant cache budget exhausted (%d MB); larger weights are "
            "now re-expanded on every call.",
            _cache_budget_bytes() // (1024 * 1024),
        )
    return dequantized


def _hpu_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    act_scale_ue8m0: bool = False,
) -> torch.Tensor:
    """Block-FP8 linear for Gaudi, drop-in for the CUDA ``w8a8`` dispatches."""
    block_n, block_k = int(block_size[0]), int(block_size[1])
    if input_scale is None:
        activations = input.reshape(-1, input.shape[-1])
        compute_dtype = input.dtype
    else:
        # A pre-quantized input arrives as fp8 bytes, so the GEMM is emitted in
        # bf16 exactly as the Triton dispatcher does for this branch.
        compute_dtype = torch.bfloat16
        activations = dequantize_activation(
            input.reshape(-1, input.shape[-1]),
            input_scale,
            block_k,
        ).to(compute_dtype)
    dequantized_weight = dequantize_block_fp8_cached(
        weight, weight_scale, (block_n, block_k), dtype=compute_dtype
    )
    output = F.linear(activations, dequantized_weight, bias)
    return output.view(*input.shape[:-1], weight.shape[0])


# Opaque to Dynamo on purpose, and *not* through ``torch.compiler.disable``: a
# disabled call is a graph break, and a break is what stops ``fullgraph=True``
# from collapsing the decode step into one program.  The body is host work plus
# one ``F.linear``: ``dequantize_block_fp8_cached`` is a memoized expansion of an
# immutable weight, and the epilogue is a single ``view``.  Traced, the
# expansion's integer arithmetic (``floordiv``/``mul`` over the block geometry)
# lands in the graph, Habana fuses it with the GEMM into a ``fused_0`` whose
# ``view`` carries a constant shape list, and the recipe build dies with
#
#     RuntimeError: View input is not a ListConstruct, it is: prim::Constant
#
# which is the prefill capture's second failure (``dsv4/STEP_LATENCY_NOTES.md``
# 6.14).
#
# The namespace is load-bearing.  ``custom_op::`` is the Habana KernelRegistry:
# the compile backend tries to lower every node there into a Synapse kernel and
# fails with ``custom_op::hpu_w8a8_block_fp8_linear isn't registered in
# KernelRegistry!`` for a Python op (measured, ``~/A1``).  This tree's own
# namespace is not reserved, so the backend leaves the node to the dispatcher,
# whose registered body runs eagerly at replay - the same shape as an aten op
# the backend declines to fuse.
@torch.library.custom_op("sglang_hpu::w8a8_block_fp8_linear", mutates_args=())
def hpu_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    act_scale_ue8m0: bool = False,
) -> torch.Tensor:
    return _hpu_w8a8_block_fp8_linear(
        input, weight, block_size, weight_scale, input_scale, bias, act_scale_ue8m0
    )


@hpu_w8a8_block_fp8_linear.register_fake
def _(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    act_scale_ue8m0: bool = False,
) -> torch.Tensor:
    dtype = torch.bfloat16 if input_scale is not None else input.dtype
    return input.new_empty((*input.shape[:-1], weight.shape[0]), dtype=dtype)
