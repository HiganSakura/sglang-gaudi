"""Gaudi2 TPC Triton kernels for DeepSeek-V4.1-Flash.

These kernels are written against the *strict* TTIR matchers of the Gaudi2
Triton backend shipped in ``the Gaudi Triton fork (not included)`` (``third_party/gaudi``,
vendored here as ``3rdparty/triton-gaudi``).  That backend does not emulate
CUDA warps, shared memory or barriers: it recognises a small number of exact
TTIR DAGs, lowers them to TPC-C, and compiles the result with ``tpc-clang``.
Anything it does not recognise fails closed with a ``GaudiLoweringError`` --
including a near miss, so an extra operation or a reordered reduction is a
compile-time error rather than a silent miscompile.

The reference programs the matchers were written against live in the backend:

    third_party/gaudi/test/elementwise_add.mlir
    third_party/gaudi/test/elementwise_add_bf16.mlir
    third_party/gaudi/test/fused_add_rms_norm_bf16.mlir
    third_party/gaudi/test/dynamic_quant_bf16_fp8.mlir
    third_party/gaudi/test/silu_and_mul_bf16.mlir
    third_party/gaudi/test/silu_and_mul_dynamic_quant_bf16_fp8.mlir

**Keep every kernel here in lockstep with its ``.mlir`` counterpart.**  The
layout and arithmetic details below are constraints, not style choices:

* row widths must arrive as ``tl.constexpr`` so the backend sees literals;
* ``fused_add_rms_norm`` divides the axis-0 sum by ``n_cols`` and takes
  ``rsqrt`` of it, and it rounds the residual *before* the reduction;
* ``dynamic_quant`` uses Gaudi2's bias-7 E4M3 encoding with ``fp8_max=240``;
* ``silu_and_mul`` requires the up projection to begin exactly ``n_cols`` in,
  and keeps the reduction-free one-row form at width ``<= 4096``.

TPC vector width is fixed at 2048 bits (128 bf16 lanes), which the backend
enforces; ``BLOCK_SIZE`` is a multiple of that or a recognised tail/row chunk.
"""

from __future__ import annotations

import triton
import triton.language as tl

from sglang.kernels.ops.hpu.blocks import (
    MAX_RMS_NORM_BLOCK,
    MAX_ROW_BLOCK,
    SILU_ROW_FAST_PATH_WIDTH,
    VECTOR_LANES,
    row_block_size,
)

__all__ = [
    "MAX_RMS_NORM_BLOCK",
    "MAX_ROW_BLOCK",
    "SILU_ROW_FAST_PATH_WIDTH",
    "VECTOR_LANES",
    "gaudi_add_bf16",
    "gaudi_add_f32",
    "gaudi_dynamic_quant_bf16_fp8",
    "gaudi_fused_add_rms_norm_bf16",
    "gaudi_quant_roundtrip_bf16",
    "gaudi_rms_norm_bf16",
    "gaudi_silu_and_mul_bf16",
    "gaudi_silu_and_mul_clamp_bf16",
    "gaudi_silu_and_mul_dynamic_quant_bf16_fp8",
    "row_block_size",
]


@triton.jit
def gaudi_add_f32(
    lhs_ptr,
    rhs_ptr,
    output_ptr,
    bound,
    BLOCK_SIZE: tl.constexpr,
):
    """FP32 elementwise add over a flat masked index space."""
    program_id = tl.program_id(0)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < bound
    lhs = tl.load(lhs_ptr + offsets, mask=mask, other=0.0)
    rhs = tl.load(rhs_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, lhs + rhs, mask=mask)


@triton.jit
def gaudi_add_bf16(
    lhs_ptr,
    rhs_ptr,
    output_ptr,
    bound,
    BLOCK_SIZE: tl.constexpr,
):
    """BF16 elementwise add over a flat masked index space."""
    program_id = tl.program_id(0)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < bound
    lhs = tl.load(lhs_ptr + offsets, mask=mask, other=0.0)
    rhs = tl.load(rhs_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, lhs + rhs, mask=mask)


@triton.jit
def gaudi_fused_add_rms_norm_bf16(
    hidden_ptr,
    residual_ptr,
    weight_ptr,
    output_ptr,
    residual_output_ptr,
    epsilon,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """BF16 residual add + RMSNorm, emitting both the rounded sum and the norm.

    The residual output is the *BF16-rounded* sum, and the normalisation is
    computed from that rounded value -- matching the reference model, where the
    residual stream is materialised in BF16 before the norm reads it.
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N_COLS
    row_base = row * N_COLS
    offsets = row_base + columns

    hidden = tl.load(hidden_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    summed = hidden + residual
    summed_bf16 = summed.to(tl.bfloat16)
    tl.store(residual_output_ptr + offsets, summed_bf16, mask=mask)

    summed_f32 = summed_bf16.to(tl.float32)
    squared = summed_f32 * summed_f32
    total = tl.sum(squared, axis=0)
    variance = total / N_COLS
    rrms = tl.rsqrt(variance + epsilon)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    normalized = summed_f32 * rrms
    weighted = normalized * weight
    tl.store(output_ptr + offsets, weighted.to(tl.bfloat16), mask=mask)


@triton.jit
def gaudi_rms_norm_bf16(
    input_ptr,
    weight_ptr,
    output_ptr,
    epsilon,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Plain BF16 RMSNorm: one input, a weight, one output, no residual.

    DeepSeek-V4.1 normalises single tensors -- ``q_norm``, ``kv_norm``, the
    compressor's norm, the index norm and the final norm -- so the
    residual-carrying fused kernel above cannot express it. The variance is
    taken from the widened BF16 input directly and divided by ``N_COLS``.
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N_COLS
    offsets = row * N_COLS + columns

    values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    squared = values * values
    total = tl.sum(squared, axis=0)
    variance = total / N_COLS
    rrms = tl.rsqrt(variance + epsilon)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    normalized = values * rrms
    weighted = normalized * weight
    tl.store(output_ptr + offsets, weighted.to(tl.bfloat16), mask=mask)


@triton.jit
def gaudi_quant_roundtrip_bf16(
    input_ptr,
    output_ptr,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr = 240.0,
    SCALE_EPSILON: tl.constexpr = 1.0e-8,
):
    """BF16 -> E4M3 -> BF16 with a per-row scale.

    This is ``math.quantize_activation``: the activation is quantised and
    immediately dequantised, so the result is BF16 and only the intermediate
    values are FP8. The scale is Gaudi2's bias-7 E4M3 with ``FP8_MAX`` 240.
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N_COLS
    offsets = row * N_COLS + columns

    values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    scale = (maximum + SCALE_EPSILON) / FP8_MAX
    quantized = (values / scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    restored = quantized.to(tl.float32) * scale
    tl.store(output_ptr + offsets, restored.to(tl.bfloat16), mask=mask)


@triton.jit
def gaudi_dynamic_quant_bf16_fp8(
    input_ptr,
    output_ptr,
    scale_ptr,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr = 240.0,
    SCALE_EPSILON: tl.constexpr = 1.0e-8,
):
    """Row-wise BF16 -> E4M3 dynamic quantisation with a per-row FP32 scale.

    One output row per program, one FP32 scale per row.  ``FP8_MAX`` is
    Gaudi2's bias-7 E4M3 ceiling and is part of the encoding, not a tuning
    knob -- the backend rejects any other value as a near miss.
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N_COLS
    offsets = row * N_COLS + columns

    values_bf16 = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    values = values_bf16.to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    scale = (maximum + SCALE_EPSILON) / FP8_MAX
    tl.store(scale_ptr + row, scale)

    quantized = (values / scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(output_ptr + offsets, quantized, mask=mask)


@triton.jit
def gaudi_silu_and_mul_dynamic_quant_bf16_fp8(
    input_ptr,
    output_ptr,
    scale_ptr,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr = 240.0,
    SCALE_EPSILON: tl.constexpr = 1.0e-8,
):
    """``silu(gate) * up`` with a BF16 round trip and a row-wise E4M3 quant.

    One program per row; the input row holds ``[gate | up]`` concatenated, so
    the up projection begins exactly ``N_COLS`` into the row.  The BF16
    rounding of the product before the max is required: it is the precision the
    following GEMM's activation actually has, and the backend rejects the
    unrounded form.
    """
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < N_COLS
    input_row = row * (2 * N_COLS)

    gate = tl.load(input_ptr + input_row + columns, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(input_ptr + input_row + N_COLS + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    rounded = (gate * sigmoid * up).to(tl.bfloat16)

    values = rounded.to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    scale = (maximum + SCALE_EPSILON) / FP8_MAX
    tl.store(scale_ptr + row, scale)

    quantized = (values / scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(output_ptr + row * N_COLS + columns, quantized, mask=mask)


@triton.jit
def gaudi_silu_and_mul_clamp_bf16(
    input_ptr,
    output_ptr,
    limit,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """``silu(clamp(gate)) * clamp(up)`` over a ``[gate | up]`` row.

    DeepSeek-V4.1 sets ``swiglu_limit``; the vendor MXFP4 MoE kernel exposes no
    clamp input, so the Gaudi path does not apply it. This kernel is what closes
    that gap. The clamp is a runtime scalar and must be applied to the value
    that feeds the sigmoid, not only to the f32 product.
    """
    chunk = tl.program_id(0)
    row = tl.program_id(1)
    chunk_base = chunk * BLOCK_SIZE
    lanes = tl.arange(0, BLOCK_SIZE)
    columns = chunk_base + lanes
    mask = columns < N_COLS

    input_row = row * (2 * N_COLS)
    gate_offsets = input_row + columns
    gate = tl.load(input_ptr + gate_offsets, mask=mask, other=0.0).to(tl.float32)
    up_offsets = gate_offsets + N_COLS
    up = tl.load(input_ptr + up_offsets, mask=mask, other=0.0).to(tl.float32)

    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)

    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    result = gate * sigmoid * up

    output_offsets = row * N_COLS + columns
    tl.store(output_ptr + output_offsets, result.to(tl.bfloat16), mask=mask)


@triton.jit
def gaudi_silu_and_mul_bf16(
    input_ptr,
    output_ptr,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """``silu(gate) * up`` -> BF16 over chunked rows.

    ``program_id(0)`` walks column chunks and ``program_id(1)`` walks rows; the
    input row stride is ``2 * N_COLS`` because gate and up are concatenated.
    Use this when the result must stay BF16; use the fused quantising kernel
    above when an FP8 activation is wanted.
    """
    chunk = tl.program_id(0)
    row = tl.program_id(1)

    chunk_base = chunk * BLOCK_SIZE
    lanes = tl.arange(0, BLOCK_SIZE)
    columns = chunk_base + lanes
    mask = columns < N_COLS

    input_row = row * (2 * N_COLS)
    gate_offsets = input_row + columns
    gate = tl.load(input_ptr + gate_offsets, mask=mask, other=0.0).to(tl.float32)
    up_offsets = gate_offsets + N_COLS
    up = tl.load(input_ptr + up_offsets, mask=mask, other=0.0).to(tl.float32)

    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    result = gate * sigmoid * up

    output_offsets = row * N_COLS + columns
    tl.store(output_ptr + output_offsets, result.to(tl.bfloat16), mask=mask)
