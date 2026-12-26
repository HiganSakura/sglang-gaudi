"""Native Gaudi MXFP4 routed-expert MoE.

DeepSeek-V4.1 stores the routed experts as packed MXFP4 (two E2M1 codes per
``int8`` byte, low nibble first) with one E8M0 scale per 32 input elements, and
the Gaudi build of the DeepSeek-V4.1 extension registers
``hpu::mixture_of_experts.mxfp4_fused_weights`` - the TPC kernel that
dequantizes those weights while running the fused gate/up/silu/down MoE.  This
module owns the checkpoint-layout -> operator-ABI translation for the in-tree
``Fp8MoEMethod``.

The operator contract, read off the reference Gaudi deployment
(``vllm_gaudi/extension/ops.py``: ``_mxfp4_fused_fwd``):

* ``hidden_states`` ``[T, K]`` bfloat16;
* ``expert_routing_table`` ``[T, top_k]`` int32, local expert ids;
* ``router_weights`` ``[T, top_k]`` bfloat16;
* ``w12`` / ``w3`` per-expert ``[N, K/2]`` / ``[N, K'/2]`` ``uint8`` views of
  the packed weights, gate rows first;
* ``d_scale_w12`` / ``d_scale_w3`` per-expert ``[N, K/32]`` E8M0 ``uint8`` views;
* ``permuted_weights=True`` (checkpoint ``[N, K]`` order), ``activation="silu"``.

The kernel exposes no clamp input, so ``swiglu_limit`` is not applied on this
path; the reference Gaudi V4.1 deployment has the same limitation.

That operator takes one tensor per expert, so a decoded token hands it 1536
arguments and spends most of its host time marshalling them.  The eager
deployment therefore binds ``custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2``
instead: it takes the same experts as four stacked block-layout tensors plus a
lookup table and a scale-decoder hint (see "Prepared routed experts" below), so
a step passes eight tensors.  The generic operator stays for the lazy frontend,
where only it exists.
"""

from __future__ import annotations

import collections
import logging
import math
import os
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.hpu import native
from sglang.srt.hardware_backend.hpu.dsv4 import expert_capture
from sglang.srt.hardware_backend.hpu.ep_window import (
    EXPERT_WINDOW_MODE,
    ExpertWindowMode,
    expert_window,
    to_local_expert_ids,
)
from sglang.srt.hardware_backend.hpu.lazy import dynamo_tracing, lazy_mode_enabled
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

logger = logging.getLogger(__name__)

# The checkpoint block size of the MXFP4 routed experts.
MXFP4_BLOCK_SIZE = 32

# ``torch.compile`` lowers ``mixture_of_experts.mxfp4_fused_weights`` through
# the Habana dynamo backend.  The operator is declared to the compiler only
# (``habana_frameworks.torch.dynamo._custom_op_meta_registrations``), so under
# plain eager dispatch it has no HPU kernel and raises
# ``NotImplementedError: ... with arguments from the 'CPU' backend``.  The
# compiled program is per input shape and wraps a single operator, so it costs
# a fraction of a second to build rather than the minutes a whole decoder layer
# takes in lazy mode.
_COMPILED_MXFP4_MOE: Optional[Callable] = None

# A serving session prefills prompts of many different token counts and this
# program specializes on the shape, so one MoE program is built per length.
# Dynamo's default limits (8 cached, 256 accumulated) turn the tenth length
# into ``FailOnRecompileLimitHit`` under ``fullgraph=True`` rather than a slow
# recompile.  The reference Gaudi deployment lifts the same limits for the same
# reason (``vllm_gaudi/v1/worker/hpu_model_runner.py``).
_DYNAMO_CACHE_LIMIT = 2048
_DYNAMO_ACCUMULATED_LIMIT = 16384

# ``lazy_mode_enabled`` answers by looking the Habana bridge up and asking the
# driver for a device, and the routed-experts path is asked for the frontend
# once per layer for every decoded token.  The frontend is fixed before the
# model is built, so the answer is resolved once, on the first MoE call, which
# runs with the weights already on the device.
_LAZY_MODE: Optional[bool] = None


def _lazy_mode() -> bool:
    """Whether this process runs the Habana lazy frontend, resolved once."""
    global _LAZY_MODE
    if _LAZY_MODE is None:
        _LAZY_MODE = lazy_mode_enabled()
    return _LAZY_MODE


def _fused_mxfp4_moe(
    hidden_states: torch.Tensor,
    expert_routing_table: torch.Tensor,
    router_weights: torch.Tensor,
    w12: list[torch.Tensor],
    w3: list[torch.Tensor],
    d_scale_w12: list[torch.Tensor],
    d_scale_w3: list[torch.Tensor],
    experts_min: int,
    experts_max: int,
) -> torch.Tensor:
    """The single-operator program the Habana dynamo backend captures.

    ``experts_min``/``experts_max`` are plain ints, static per rank and the same
    for all forty layers, so they bake into the capture as constants rather than
    forcing a recipe per layer.
    """
    return torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights(
        hidden_states,
        expert_routing_table,
        router_weights,
        w12,
        w3,
        d_scale_w12,
        d_scale_w3,
        block_size=MXFP4_BLOCK_SIZE,
        permuted_weights=True,
        activation="silu",
        experts_min=experts_min,
        experts_max=experts_max,
        is_fp4=True,
        chunk_size=0,
        total_experts=0,
    )


_LIMITS_RAISED = False


def _raise_dynamo_limits() -> None:
    """Lift dynamo's cache limits before the first traced MoE capture."""
    global _LIMITS_RAISED
    if _LIMITS_RAISED:
        return
    for name, limit in (
        ("cache_size_limit", _DYNAMO_CACHE_LIMIT),
        ("recompile_limit", _DYNAMO_CACHE_LIMIT),
        ("accumulated_cache_size_limit", _DYNAMO_ACCUMULATED_LIMIT),
        ("accumulated_recompile_limit", _DYNAMO_ACCUMULATED_LIMIT),
    ):
        if hasattr(torch._dynamo.config, name):
            setattr(
                torch._dynamo.config,
                name,
                max(limit, getattr(torch._dynamo.config, name)),
            )
    _LIMITS_RAISED = True
    logger.info(
        "Gaudi MXFP4 MoE dynamo limits: cache_size=%d accumulated=%d",
        torch._dynamo.config.cache_size_limit,
        torch._dynamo.config.accumulated_cache_size_limit,
    )


def _compiled_mxfp4_moe() -> Callable:
    global _COMPILED_MXFP4_MOE
    if _COMPILED_MXFP4_MOE is None:
        _raise_dynamo_limits()
        _COMPILED_MXFP4_MOE = torch.compile(
            _fused_mxfp4_moe,
            backend=torch._dynamo.lookup_backend("hpu_backend"),
            fullgraph=True,
            dynamic=False,
        )
    return _COMPILED_MXFP4_MOE


def _packed(weight: torch.Tensor) -> torch.Tensor:
    """``uint8`` view of a packed MXFP4 expert weight."""
    if weight.dtype == torch.uint8:
        return weight
    return weight.view(torch.uint8)


def _e8m0_bytes(scale: torch.Tensor) -> torch.Tensor:
    """``uint8`` E8M0 view of an expert scale tensor.

    Checkpoints ship the scales as ``float8_e8m0fnu``; the loader stores them
    in the parameter dtype, which is float32 off the AITER/XPU paths.  Both
    encode the same power-of-two scale, so the E8M0 byte is either the storage
    byte itself or the float32 exponent field.
    """
    if scale.dtype == torch.uint8:
        return scale
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8)
    if scale.dtype == torch.float32:
        return ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    raise TypeError(f"unsupported MXFP4 scale dtype {scale.dtype}")


# ---------------------------------------------------------------------------
# Prepared routed experts
# ---------------------------------------------------------------------------
#
# The preprocessing operator takes one stacked tensor per weight role, so a
# step hands the device eight arguments instead of the 4 x 384 per-expert views
# the generic fused operator demands.  Its layout is a byte permutation plus a
# dtype view (no FP4 code is ever expanded), and it addresses each matrix in
# 128-row blocks -- which a tensor-parallel shard of a V4.1 expert does not
# have: the served 8-way split leaves 288 intermediate rows, not a multiple of
# the block.
#
# Both matrices are therefore padded up to the next block multiple.  The pad
# carries weight code 0 (0.0) and scale byte 0x7F (1.0), and the matching
# activation columns are exactly zero because they are produced by the pad rows
# above them, so the padded arithmetic contributes nothing while every scale
# byte stays inside [2, 254] and the kernel keeps its short decoder.  The
# reference never needs this because it splits an expert two ways, where 2304 is
# already a block multiple; the 8-way split is what the padding recovers.

# The prepared operator is off by default.  A serve that used it is incoherent
# on this model and a serve that does not is coherent, at the same pool size,
# so the layout itself is the trigger; it need only move a layer by a rounding
# for twenty of them to flip the greedy decode.  See
# ``AUDIT_vs_habana_fork.md`` for the runs.  It is also slower and larger than
# the operator it replaces -- 0.333 ms against 0.199 ms per decoded token,
# 38.1 ms against 0.8 ms for a 512-token tile, and a 16-bit stream that
# doubles every resident expert byte -- and stays in the tree, behind the flag,
# because the layout tests and the equivalence probes are the only description
# of the vendor's stream that this fork has.
_PREPARED_MOE_ENV = "SGLANG_HPU_DSV4_PREPARED_MOE"
_PREPARED_MOE = os.environ.get(_PREPARED_MOE_ENV, "0") == "1"
_RELEASE_SOURCE_ENV = "SGLANG_HPU_DSV4_RELEASE_EXPERT_SOURCE"
_RELEASE_SOURCE = os.environ.get(_RELEASE_SOURCE_ENV, "1") == "1"
# Diagnosis only: ``SGLANG_HPU_DSV4_PREPARED_MOE_LAYERS`` restricts the
# prepared operator to the named decoder layers, so a serve can A/B a slice of
# the model inside one process without holding forty copies of both layouts.
# Unset means every layer, the shipped behaviour.
_PREPARED_MOE_LAYERS_ENV = "SGLANG_HPU_DSV4_PREPARED_MOE_LAYERS"
_PREPARED_MOE_LAYERS = (
    frozenset(
        int(part)
        for part in os.environ.get(_PREPARED_MOE_LAYERS_ENV, "").split(",")
        if part.strip()
    )
    if os.environ.get(_PREPARED_MOE_LAYERS_ENV, "").strip()
    else None
)
_PREPARED_OP = "custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2"
#: The K128 tiling of the same operator, which 1Cat selects for a single-row (C1) decode step:
#:
#:     elif self.expert_k128 and self.topk == 6 and value.shape[0] == 1:
#:         op = custom_deepseek_v41_mxfp4_prepared_moe_k128_bf16_gaudi2
#:
#: It takes the identical argument list against the identical prepared weights, so it is a kernel tiling
#: choice rather than a format change - 1Cat switches on ``shape[0] == 1`` and keeps the plain prepared
#: operator for wider batches.  This port bound only the plain operator, so every single-token decode step
#: has been running the wider-batch tiling.  Selected here by a switch because the operator is captured and
#: the binding has to be fixed before the capture, not chosen per call.

#: The token-major operator the n256 shards address.  Unlike K128 it accepts a wide tile, which is what makes a grouped
#: prefill possible at all: K128 is a C1 kernel, so a 2,000-token prefill against K128 planes is 2,000 sequential calls
#: (SERVING_PERFORMANCE.md 345).
_PREPARED_OP_N256 = "custom_deepseek_v41_expert_n256_moe_bf16_gaudi2"

#: 1Cat's C1 decode operator on N256 planes with FP8 channel scales (``deepseek_v41_program.PreparedMoE``): it decodes
#: the W2 weights of the selected experts before the W13 MME and finishes W2 straight from its FP32 accumulator.
_PREPARED_OP_N256_FP8_C1 = "custom_deepseek_v41_expert_n256_moe_direct_finalize_prefetch_w2_fp8_gaudi2"

#: 1Cat's N256 FP8 operator for a prefill tile (``PreparedMoE.one_tile`` when the tile is wider than C6): token-major,
#: same operands as the C1 operator.  The BF16 N256 operator's decoded-weight workspace for a 128-row tile exhausted
#: the device (``PT_DEVMEM OOM``, SERVING_PERFORMANCE.md 401).
_PREPARED_OP_N256_FP8 = "custom_deepseek_v41_expert_n256_moe_fp8_gaudi2"

#: Tile of an N256 prefill: the operator is token-major, so a prompt is not split one row per call as K128's is.  1Cat
#: uses 128 rows (``N256_PREFILL_TILE``), but a tile's decoded-weight workspace grows with the experts it touches and
#: 128 rows exhausted the device at ``--mem-fraction-static 0.97``; 16 rows touch at most 96 experts.
_N256_TILE_TOKENS = 16

#: Set when the loader finds n256-layout planes.  Detection is in ``prepared_load._planes_are_n256`` and is a shape
#: test on the shard, never a flag, so a K128 directory cannot take this path by accident.
_EXPERTS_N256 = False


#: The most rows the C1 operator takes in one call (each row's output equals its one-row call, SERVING_PERFORMANCE.md 510).
_C1_MAX_ROWS = 64


def _c1_rows() -> int:
    """The most rows a tile may have and take the C1 decode operator: all it accepts.

    It must cover the native router's rows, whose weights carry the routed scale that only the C1 operator accumulates
    right. Wider tiles take it too: it accumulates the generic router's unscaled weights as given. On one card a 16-row
    prefill tile through the token-major operator decoded every expert it touched, ~187 ms a tile: a 600-token prompt
    took 158 s against 28 s through C1, the gate passing and perplexity x1.112 against x1.117 (SERVING_PERFORMANCE.md).
    """
    from sglang.srt.hardware_backend.hpu.dsv4 import router as hpu_dsv4_router

    return max(_C1_MAX_ROWS, hpu_dsv4_router.max_rows())


def set_experts_n256(enabled: bool) -> None:
    """Record that this rank's expert planes are in the n256 layout, and bind its operators (outside any capture)."""
    global _EXPERTS_N256
    _EXPERTS_N256 = bool(enabled)
    if _EXPERTS_N256:
        bind_prepared_moe_ops()


def _select_prepared_op_name(tokens: int) -> str:
    """Which operator a tile of ``tokens`` rows should use, as a name.

    Pure and side-effect free so the choice can be tested without a device.  Decode stays on K128 even for n256 shards -
    the C1 kernel is the one measured at parity with 1Cat (0.127 ms/call, 327), and there is no reason to disturb it while
    changing the prefill path.
    """
    if _EXPERTS_N256:
        # N256 planes are not the K128 operator's layout, so every tile takes an N256 operator: the FP8 C1 decode
        # operator for a decode step's rows (one call for all of them; the operator takes 1-64 rows and each row's
        # output equals its one-row call, SERVING_PERFORMANCE.md 510), the token-major one otherwise.
        return _PREPARED_OP_N256_FP8_C1 if tokens <= _c1_rows() else _PREPARED_OP_N256_FP8
    return _PREPARED_OP
_PREPARED_BLOCK_ROWS = 128
_PREPARED_CHUNK = 4
_PAD_WEIGHT_BYTE = 0x00
_PAD_SCALE_BYTE = 0x7F

# The operator rejects more than 3072 ordered expert ids -- 512 tokens at
# top-6 -- and the decoded-weight workspace it materializes grows with the
# token count, so a longer step is served as tiles of this many tokens.
# The K128 operator is a C1 kernel: its Meta kernel refuses anything but a single token per call
# ("V4.1 K128 MoE requires C1 and top6"), so the prepared path tiles a multi-token batch down to one row per call when
# that tiling is selected.  One kernel launch per token is still far cheaper than the generic operator it replaces
# (SERVING_PERFORMANCE.md 316).
_PREPARED_TILE_TOKENS = envs.SGLANG_HPU_DSV41_MOE_TILE_TOKENS.get()

# The 128-entry table the kernel reads as raw bytes: the sixteen FP4 encodings
# written as E4M3 bytes, repeated.
_MXFP4_FP8_E4M3_BITS = (
    0x00,
    0x30,
    0x38,
    0x3C,
    0x40,
    0x44,
    0x48,
    0x4C,
    0x80,
    0xB0,
    0xB8,
    0xBC,
    0xC0,
    0xC4,
    0xC8,
    0xCC,
)


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _pad_split_rows(value: torch.Tensor, padded_rows: int, fill: int) -> torch.Tensor:
    """Pad a fused gate/up matrix's two halves to ``padded_rows // 2`` each.

    ``w13`` is ``[gate; up]`` as two contiguous halves and the kernel slices
    them at ``intermediate``, so each pad lands at the end of its own half
    rather than at the end of the matrix.
    """
    if value.ndim != 3 or value.shape[1] % 2:
        raise ValueError(
            "a fused gate/up matrix must be [experts, even rows, width], got "
            f"{tuple(value.shape)}"
        )
    # Nothing to pad: return the input rather than a full copy.  At TP2 x PP2 the intermediate is already a multiple of
    # the block, so this is the common case and the copy was a whole extra parameter (§227, §228).
    if padded_rows == value.shape[1]:
        return value
    if padded_rows < value.shape[1] or padded_rows % 2:
        raise ValueError(f"cannot pad {value.shape[1]} rows up to {padded_rows}")
    half, padded_half = value.shape[1] // 2, padded_rows // 2
    padded = value.new_full((value.shape[0], padded_rows, value.shape[2]), fill)
    padded[:, :half] = value[:, :half]
    padded[:, padded_half : padded_half + half] = value[:, half:]
    return padded


def _pad_reduction(value: torch.Tensor, padded_width: int, fill: int) -> torch.Tensor:
    """Pad a matrix's reduction axis; the matching activations are zero."""
    if padded_width < value.shape[-1]:
        raise ValueError(f"cannot pad width {value.shape[-1]} up to {padded_width}")
    # Nothing to pad: return the input rather than a full copy (§228).
    if padded_width == value.shape[-1]:
        return value
    padded = value.new_full((*value.shape[:-1], padded_width), fill)
    padded[..., : value.shape[-1]] = value
    return padded


def _prepare_q16_tensor(packed: torch.Tensor) -> torch.Tensor:
    """``[E, N, K/2]`` uint8 to ``[E, N/128, (K/2)*64]`` int16."""
    experts, rows, k_bytes = packed.shape
    stream = packed.reshape(
        experts, rows // _PREPARED_BLOCK_ROWS, _PREPARED_BLOCK_ROWS // 2, 2, k_bytes
    )
    stream = stream.permute(0, 1, 4, 2, 3).contiguous()
    return stream.view(torch.int16).reshape(
        experts, rows // _PREPARED_BLOCK_ROWS, k_bytes * 64
    )


def _prepare_q16(packed: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Block the packed experts for the hardware 4-to-8 unpacking.

    The destination is allocated once and filled a few experts at a time: the
    permuted transpose of a whole ``w13`` needs a workspace of its own on
    Gaudi, and the source is 755 MB at the served geometry.
    """
    if packed.dtype != torch.uint8 or packed.ndim != 3:
        raise ValueError(
            f"packed MXFP4 must be uint8 [experts, rows, K/2], got {packed.dtype}"
        )
    if packed.shape[-1] % 64 or packed.shape[-2] % _PREPARED_BLOCK_ROWS:
        raise ValueError(
            "the prepared MXFP4 layout needs a 128-row matrix and a K that is a "
            f"multiple of 128, got {tuple(packed.shape)}"
        )
    experts, rows, k_bytes = packed.shape
    blocks, stream = rows // _PREPARED_BLOCK_ROWS, k_bytes * 64
    # ``out`` lets the repack write into storage that already exists.  The packed and prepared forms occupy the same
    # number of bytes per expert, so a parameter can be viewed as the prepared shape and transformed in place - which
    # removes the second full copy that failed to allocate at TP2 x PP2 (SERVING_PERFORMANCE.md 226).  The per-expert
    # transform reads only its own expert, so chunked in-place is safe with one chunk of scratch.
    if out is None:
        out = torch.empty(experts, blocks, stream, dtype=torch.int16, device=packed.device)
    elif out.shape != (experts, blocks, stream) or out.dtype != torch.int16:
        raise ValueError(
            f"repack destination must be int16 {(experts, blocks, stream)}, got {tuple(out.shape)} {out.dtype}"
        )
    scratch = torch.empty(
        min(_PREPARED_CHUNK, experts), blocks, stream, dtype=torch.int16, device=packed.device
    )
    for start in range(0, experts, _PREPARED_CHUNK):
        stop = min(start + _PREPARED_CHUNK, experts)
        span = stop - start
        scratch[:span].copy_(_prepare_q16_tensor(packed[start:stop]))
        out[start:stop].copy_(scratch[:span])
    return out


def _restore_q16(prepared: torch.Tensor) -> torch.Tensor:
    """Invert :func:`_prepare_q16` for the layout tests and equivalence probes."""
    if prepared.dtype != torch.int16 or prepared.ndim != 3 or prepared.shape[-1] % 64:
        raise ValueError("prepared Q16 must be int16 [experts, blocks, (K/2)*64]")
    experts, blocks, stream = prepared.shape
    k_bytes = stream // 64
    byte_stream = prepared.view(torch.uint8).reshape(experts, blocks, k_bytes, 64, 2)
    byte_stream = byte_stream.permute(0, 1, 3, 4, 2)
    return byte_stream.reshape(experts, blocks * _PREPARED_BLOCK_ROWS, k_bytes)


def _prepare_s16_tensor(scales: torch.Tensor) -> torch.Tensor:
    """``[E, N, K/32]`` E8M0 bytes to ``[E, N/128, (K/32)*128]`` bf16."""
    experts, rows, groups = scales.shape
    values = (scales.to(torch.int16) << 7).view(torch.bfloat16)
    return (
        values.reshape(
            experts, rows // _PREPARED_BLOCK_ROWS, _PREPARED_BLOCK_ROWS, groups
        )
        .transpose(-2, -1)
        .flatten(-2)
        .contiguous()
    )


def _prepare_s16(scales: torch.Tensor) -> torch.Tensor:
    """Place each E8M0 byte in a BF16 exponent, block-major over K."""
    if scales.dtype != torch.uint8 or scales.ndim != 3:
        raise ValueError(
            f"MXFP4 scales must be uint8 [experts, rows, K/32], got {scales.dtype}"
        )
    if scales.shape[-2] % _PREPARED_BLOCK_ROWS:
        raise ValueError(
            f"prepared MXFP4 scales need a 128-row matrix, got {tuple(scales.shape)}"
        )
    experts, rows, groups = scales.shape
    prepared = torch.empty(
        experts,
        rows // _PREPARED_BLOCK_ROWS,
        groups * _PREPARED_BLOCK_ROWS,
        dtype=torch.bfloat16,
        device=scales.device,
    )
    for start in range(0, experts, _PREPARED_CHUNK):
        stop = min(start + _PREPARED_CHUNK, experts)
        prepared[start:stop].copy_(_prepare_s16_tensor(scales[start:stop]))
    return prepared


def _restore_s16(prepared: torch.Tensor) -> torch.Tensor:
    """Invert :func:`_prepare_s16`, including codes 0, 1 and 255."""
    if (
        prepared.dtype != torch.bfloat16
        or prepared.ndim != 3
        or prepared.shape[-1] % 128
    ):
        raise ValueError("prepared S16 must be bfloat16 [experts, blocks, (K/32)*128]")
    experts, blocks, stream = prepared.shape
    groups = stream // _PREPARED_BLOCK_ROWS
    values = prepared.reshape(experts, blocks, groups, _PREPARED_BLOCK_ROWS)
    values = values.transpose(-2, -1).reshape(
        experts, blocks * _PREPARED_BLOCK_ROWS, groups
    )
    return ((values.view(torch.int16) >> 7) & 255).to(torch.uint8)


def _mxfp4_lookup(device: torch.device) -> torch.Tensor:
    """Return the operator's 128-entry lookup table on ``device``."""
    source = torch.tensor(_MXFP4_FP8_E4M3_BITS * 16, dtype=torch.uint8).view(
        torch.bfloat16
    )
    return torch.empty(source.shape, dtype=torch.bfloat16, device=device).copy_(source)


def _normal_scales(*scales: torch.Tensor) -> bool:
    """Whether every E8M0 byte is one the short decoder handles.

    Codes 0/1 can produce BF16 subnormals and 255 is NaN; the operator decodes
    both, just slower.  This runs once per layer while the weights are prepared.
    """
    if not scales:
        return False
    for scale in scales:
        if scale.dtype != torch.uint8 or scale.numel() == 0:
            return False
        if int(scale.min().item()) < 2 or int(scale.max().item()) > 254:
            return False
    return True


def _validate_prepared(
    q13: torch.Tensor,
    q2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    lookup: torch.Tensor,
) -> None:
    """Fail closed when the prepared layout is not the operator's contract.

    Mirrors the shape checks the native extension runs before it builds a graph,
    so a geometry that cannot be addressed is rejected at load instead of
    surfacing as a wrong-shape kernel.
    """
    if q13.ndim != 3 or q2.ndim != 3:
        raise ValueError("prepared MXFP4 experts must be 3-D [experts, blocks, stream]")
    if q13.shape[0] != q2.shape[0] or not 0 < q13.shape[0] <= 384:
        raise ValueError(
            f"prepared MXFP4 experts must match and stay within 384, got "
            f"{q13.shape[0]} and {q2.shape[0]}"
        )
    for name, tensor in (("q13", q13), ("q2", q2)):
        if not 0 < tensor.shape[1] <= 40 or tensor.shape[2] % 4096:
            raise ValueError(
                f"prepared {name} must be [experts, <= 40 blocks, 4096-aligned "
                f"stream], got {tuple(tensor.shape)}"
            )
    hidden, intermediate = q2.shape[1] * _PREPARED_BLOCK_ROWS, q2.shape[2] // 32
    if q13.shape[2] // 32 != hidden:
        raise ValueError(
            f"prepared Q13 reduction {q13.shape[2] // 32} must be the hidden "
            f"width {hidden} the Q2 output produces"
        )
    if q13.shape[1] * _PREPARED_BLOCK_ROWS != 2 * intermediate:
        raise ValueError(
            f"prepared Q13 output {q13.shape[1] * _PREPARED_BLOCK_ROWS} must be "
            f"twice the intermediate width {intermediate}"
        )
    for name, scale, quantized in (("s13", s13, q13), ("s2", s2, q2)):
        expected = (quantized.shape[0], quantized.shape[1], quantized.shape[2] // 8)
        if scale.shape != expected:
            raise ValueError(
                f"prepared {name} must be {expected} to preserve the group-32 "
                f"scale encodings, got {tuple(scale.shape)}"
            )
    if lookup.numel() != 128:
        raise ValueError(
            f"the MXFP4 lookup table has 128 entries, got {lookup.numel()}"
        )


#: Whether the model is running the plain (uncaptured) loop right now.  Only then may the routing page: inside a
#: captured program the page-in is host work that a graph cannot contain, and ``torch.compiler.is_compiling()`` is not a
#: reliable signal here - the eager runner also traces, which is why ``[page]`` stayed at zero with the plain loop
#: selected (SERVING_PERFORMANCE.md 556).
_PAGING_ALLOWED = [False]

def set_paging_allowed(allowed: bool) -> None:
    _PAGING_ALLOWED[0] = bool(allowed)


#: Whether the forward running now is a decode step: only a decode compacts its expert-parallel routes. A prefill's
#: chunk is consecutive prompt tokens, which pick the same experts, so a card's share overflows the capacity there
#: (the gate's prompts dropped hundreds of routes and breached).
_DECODE_STEP = [False]


def set_decode_step(decode: bool) -> None:
    _DECODE_STEP[0] = bool(decode)


#: A decode step's real rows per DP rank: ``(host list, device mask of the gathered rows)``, or None. Under DP attention
#: every rank's rows are padded to the largest rank's, an idle rank's to one dummy row, and the gathered MoE tile carries
#: the padding rows; their routes (identical rows, so the same experts) took route slots and pushed real routes out.
_STEP_ROWS: list = [None]


def set_step_rows(forward_batch) -> None:
    """Record the decode step's real rows per DP rank on the host, and which gathered rows are real as a step argument
    on the device (every row of a concatenated or balanced gather, so its graph is the padded one's)."""
    counts = forward_batch.original_global_num_tokens_cpu
    rows = forward_batch.global_dp_buffer_len
    if not (_DECODE_STEP[0] and counts and len(counts) > 1 and rows):
        _STEP_ROWS[0] = None
        forward_batch.hpu_route_counts = None
        return
    _STEP_ROWS[0] = (list(counts), None)
    per = _padded_layout(rows)
    real = [True] * rows if per is None else [row % per < counts[row // per] for row in range(rows)]
    device = forward_batch.input_ids.device
    forward_batch.hpu_route_counts = torch.tensor(real, dtype=torch.bool).to(device, non_blocking=True)
    _STEP_ROWS[0] = (list(counts), forward_batch.hpu_route_counts)


def _padded_layout(rows: int) -> Optional[int]:
    """Rows a rank takes in the gathered tile when the ranks' rows are padded to one length (``MAX_LEN``), or None when
    they are concatenated (``SUM_LEN``: no padding rows) or this is not a padded decode step."""
    if _STEP_ROWS[0] is None:
        return None
    counts = _STEP_ROWS[0][0]
    if rows == sum(counts):
        return None
    if rows % len(counts) or max(counts) > rows // len(counts):
        raise ValueError(f"{rows} gathered rows do not hold the DP ranks' rows {counts}")
    return rows // len(counts)


def _tile_real_rows(rows: int, start: int, stop: int) -> Optional[int]:
    """Real rows among gathered rows ``[start, stop)`` of ``rows``, or None without padding rows."""
    per = _padded_layout(rows)
    if per is None:
        return None
    counts = _STEP_ROWS[0][0]
    return sum(1 for row in range(start, stop) if row % per < counts[row // per])


def _route_rows(rows: int, start: int, stop: int) -> int:
    """The rows a tile's route capacity counts: with one row a rank (1-3 streams on four ranks) and at least half of
    them padding, the real rows rounded up to a power of two (1 or 2); else all of them. Each value is a step program of
    its own, recorded on first use: at more rows a rank the half-padded tiles are transient (streams arriving or
    finishing), seen too seldom to be recorded twice, and every first sight stalled all streams for a trace. Those keep
    the full tile's program; the padding mask needs no key."""
    real = _tile_real_rows(rows, start, stop)
    if real is None or _padded_layout(rows) != 1 or 2 * real > stop - start:
        return stop - start
    return 1 << max(real - 1, 0).bit_length()


def step_route_key(rows: int) -> tuple:
    """What the step's route capacities depend on beyond its shapes (``rows`` gathered), for the step program's key."""
    if _padded_layout(rows) is None:
        return ()
    tile = _N256_TILE_TOKENS if _EXPERTS_N256 else _PREPARED_TILE_TOKENS
    tiles = [(start, min(start + tile, rows)) for start in range(0, rows, tile)]
    counted = tuple(_route_rows(rows, start, stop) for start, stop in tiles)
    # A tile counting all its rows is the unpadded step's program: only a reduced capacity is a variant of its own.
    return () if counted == tuple(stop - start for start, stop in tiles) else counted


def _padding_mask(rows: int, start: int, stop: int) -> Optional[torch.Tensor]:
    """``[stop - start]`` bool on the device: which of gathered rows ``[start, stop)`` are a rank's real rows."""
    if _STEP_ROWS[0] is None:
        return None
    real = _STEP_ROWS[0][1]
    if real.shape[0] != rows:
        raise ValueError(f"{rows} gathered rows against a mask of {real.shape[0]}")
    return real[start:stop]


def bind_expert_pool(layer: torch.nn.Module, views, *, pool, pool_layer: int) -> None:
    """Point a layer's expert planes at the DP-X slot pool instead of its own parameters.

    ``HpuPreparedMxfp4ExpertWeights`` reads the four planes off the layer and then releases them, so binding before the
    operator is built is the whole change: it takes the pool's views as if they were the loaded parameters, and
    ``num_local_experts`` becomes the slot count because that is the views' first dimension.  The routing must emit slot
    ids for this to mean anything (``translate_to_slots``), which is why the two are built together.

    ``views`` is ``(q13, q2, s13, s2)``, in the operator's order.  ``pool`` is the ``ExpertPageStore`` the views belong
    to and ``pool_layer`` this layer's index in it; together they are what ``HpuMxfp4MoeWeights.localize`` pages from.
    """
    if len(views) != 4:
        raise ValueError(f"the expert pool binds four planes, got {len(views)}")
    # The views are the pool's storage; wrapping them in Parameters keeps that storage (a Parameter shares it) while
    # satisfying the module's registration, which refuses a bare tensor.
    layer.w13_weight, layer.w2_weight, layer.w13_weight_scale_inv, layer.w2_weight_scale_inv = (
        torch.nn.Parameter(view, requires_grad=False) for view in views
    )
    # The prepared branch is the one that takes the planes untouched; the flags say how the bytes are laid out, and the
    # pool keeps the same layout as the shard it was read from.
    layer._dsv41_weights_prepared = True
    # What the routing needs to page its selections and emit slots: the store, and this layer's index in it.  Set here,
    # on the module, because the operator that reads them is built later by ``preload_hpu_mxfp4_moe``
    # (SERVING_PERFORMANCE.md 545).
    layer._dsv41_expert_pool = pool
    layer._dsv41_pool_layer = int(pool_layer)


class HpuPreparedMxfp4ExpertWeights:
    """One layer's routed experts in the preprocessing operator's layout."""

    def __init__(self, layer: torch.nn.Module) -> None:
        # FP8 channel scales exist only for N256 planes converted at load (``prepared_load._load_layer_experts_n256``).
        self.pool = getattr(layer, "_dsv41_expert_pool", None)
        self.pool_layer = getattr(layer, "_dsv41_pool_layer", None)
        self.c13: Optional[torch.Tensor] = None
        self.c2: Optional[torch.Tensor] = None
        if getattr(layer, "_dsv41_experts_n256", False):
            # 1Cat's N256 operators take Q16 and the scale planes as int16; a row block is 256 outputs.
            self.q13, self.q2 = layer.w13_weight, layer.w2_weight
            self.s13, self.s2 = layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
            # Two-bit planes are int8 at the MXFP4 planes' element shapes; the operator selects its decoder by dtype.
            plane_dtype = torch.int8 if getattr(layer, "_dsv41_experts_q2", False) else torch.int16
            for attr in ("q13", "q2", "s13", "s2"):
                plane = getattr(self, attr)
                # The parameters may hold the same bytes as an int8 view, as on the K128 path below.
                if plane_dtype == torch.int16 and plane.dtype == torch.int8 and plane.ndim == 3 and plane.shape[2] % 2 == 0:
                    setattr(self, attr, plane.view(torch.int16))
                if getattr(self, attr).dtype != plane_dtype:
                    raise ValueError(f"N256 {attr} must be {plane_dtype}, got {getattr(self, attr).dtype}")
            self.c13 = getattr(layer, "w13_fp8_channel", None)
            self.c2 = getattr(layer, "w2_fp8_channel", None)
            if self.c13 is None or self.c2 is None:
                raise ValueError("N256 experts need their FP8 channel scales for the C1 decode operator")
            self.intermediate = self.q13.shape[1] * 2 * _PREPARED_BLOCK_ROWS // 2
            self.padded_intermediate = self.intermediate
            self.num_local_experts = int(self.q13.shape[0])
            self.lookup = _mxfp4_lookup(self.q13.device)
            self.normal = bool(getattr(layer, "_dsv41_normal_scales", False))
            set_experts_n256(True)
            return
        # A prepared source already *is* this class's output layout: the shard stores int16 planes at the padded shapes,
        # and _prepare_q16 reproduces them byte for byte (SERVING_PERFORMANCE.md 223).  So the loader marks the layer and
        # this takes the four tensors unchanged - no padding, no repack, and none of the 2160 MiB that the repack needed.
        if getattr(layer, "_dsv41_weights_prepared", False):
            self.q13 = layer.w13_weight
            self.q2 = layer.w2_weight
            self.s13 = layer.w13_weight_scale_inv
            self.s2 = layer.w2_weight_scale_inv
            # The parameters may hold the same bytes as an int8 view ([experts, blocks, 2*stream]); the operator
            # reads int16, so view it back rather than demanding a copy (SERVING_PERFORMANCE.md 314).
            for attr, want in (("q13", torch.int16), ("q2", torch.int16),
                               ("s13", torch.bfloat16), ("s2", torch.bfloat16)):
                plane = getattr(self, attr)
                if plane.dtype != want and plane.dtype == torch.int8 and plane.ndim == 3:
                    # The same bytes, viewed as the dtype the operator declares: int16 for the quantised planes,
                    # bfloat16 for the BF16-labelled scale planes.
                    step = 2 if want is torch.int16 else 1
                    if plane.shape[2] % step == 0:
                        setattr(self, attr, plane.view(want) if step == 2 else plane)
            for attr in ("s13", "s2"):
                plane = getattr(self, attr)
                if plane.dtype == torch.int16 and plane.ndim == 3:
                    setattr(self, attr, plane.view(torch.bfloat16))
            if self.q13.dtype != torch.int16 or self.q13.ndim != 3:
                raise ValueError(
                    "a prepared layer must hold int16 [experts, blocks, stream] planes, got "
                    f"{tuple(self.q13.shape)} {self.q13.dtype}"
                )
            # blocks * 128 counts the fused gate+up rows, so the intermediate is half of it.
            self.intermediate = self.q13.shape[1] * _PREPARED_BLOCK_ROWS // 2
            self.padded_intermediate = self.intermediate
            self.num_local_experts = int(self.q13.shape[0])
            self.lookup = _mxfp4_lookup(self.q13.device)
            # ``_normal_scales`` reads raw E8M0 bytes, which this path has already had prepared away - ``_prepare_s16``
            # packs several codes per word - so the verdict comes from the shard manifest, as 1Cat reads it.  It only
            # selects the operator's short decoder: False was exact but cost 0.457 ms per decode call against 0.11 ms
            # (SERVING_PERFORMANCE.md 391).
            self.normal = bool(getattr(layer, "_dsv41_normal_scales", False))
            # The pool these planes belong to, when a DP-X cache installed one: it decides whether the operator may be
            # captured or must be called directly, because the page-in is Python (SERVING_PERFORMANCE.md 550).
            self.pool = getattr(layer, "_dsv41_expert_pool", None)
            self.pool_layer = getattr(layer, "_dsv41_pool_layer", None)
            _validate_prepared(self.q13, self.q2, self.s13, self.s2, self.lookup)
            return
        packed13 = _packed(layer.w13_weight)
        packed2 = _packed(layer.w2_weight)
        scale13 = _e8m0_bytes(layer.w13_weight_scale_inv)
        scale2 = _e8m0_bytes(layer.w2_weight_scale_inv)
        if packed13.ndim != 3 or packed13.shape[1] % 2:
            raise ValueError(
                f"a fused gate/up matrix must be [experts, even rows, K/2], got "
                f"{tuple(packed13.shape)}"
            )
        self.num_local_experts = int(packed13.shape[0])
        self.intermediate = packed13.shape[1] // 2
        if packed2.shape[-1] * 2 != self.intermediate:
            raise ValueError(
                f"the down projection reduces over {packed2.shape[-1] * 2} values "
                f"but the gate/up halves are {self.intermediate} wide"
            )
        self.padded_intermediate = _round_up(self.intermediate, _PREPARED_BLOCK_ROWS)
        padded13 = _pad_split_rows(
            packed13, 2 * self.padded_intermediate, _PAD_WEIGHT_BYTE
        )
        padded2 = _pad_reduction(
            packed2, self.padded_intermediate // 2, _PAD_WEIGHT_BYTE
        )
        padded_s13 = _pad_split_rows(
            scale13, 2 * self.padded_intermediate, _PAD_SCALE_BYTE
        )
        padded_s2 = _pad_reduction(
            scale2, self.padded_intermediate // 32, _PAD_SCALE_BYTE
        )
        # Write the repack into the parameter's own storage when the byte counts allow it, so the conversion costs
        # one chunk of scratch rather than a second full copy (§226).  The packed and prepared forms are the same
        # number of bytes per expert, so the parameter can be viewed as the prepared shape.
        # The prepared plane's shape as _prepare_q16 builds it: [experts, rows / 128, K bytes * 64].
        blocks13, stream13 = padded13.shape[1] // _PREPARED_BLOCK_ROWS, padded13.shape[2] * 64
        blocks2, stream2 = padded2.shape[1] // _PREPARED_BLOCK_ROWS, padded2.shape[2] * 64
        out13 = _destination(layer.w13_weight, blocks13, stream13)
        out2 = _destination(layer.w2_weight, blocks2, stream2)
        self.q13 = _prepare_q16(padded13, out=out13)
        self.q2 = _prepare_q16(padded2, out=out2)
        self.s13 = _prepare_s16(padded_s13)
        self.s2 = _prepare_s16(padded_s2)
        self.lookup = _mxfp4_lookup(self.q13.device)
        # The verdict is read off the E8M0 bytes, not the prepared BF16
        # exponents, and the pad's 0x7F (1.0) is inside the range.
        self.normal = _normal_scales(padded_s13, padded_s2)
        _validate_prepared(self.q13, self.q2, self.s13, self.s2, self.lookup)

    def slots_for(self, ids, weights):
        """This tile's expert ids as slot ids, admitting exactly what the tile needs (SERVING_PERFORMANCE.md 593)."""
        if self.pool is None or self.pool_layer is None:
            return ids, weights
        return translate_to_slots(self.pool, self.pool_layer, ids, weights)

    def release(self, layer: torch.nn.Module) -> None:
        """Drop the checkpoint-layout experts the prepared layout replaces."""
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            if getattr(layer, name, None) is None:
                raise ValueError(f"cannot release {name}: the layer does not own it")
            setattr(layer, name, None)


def translate_to_slots(
    pool, pool_layer, topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate expert ids into the *slot* ids the prepared operator indexes with.

    Called once per **tile**, not once per step: a wide prefill used to translate - and admit - the whole prompt at
    once, which the slot pool cannot hold, so most of its rows fell to slot 0 with weight zero and the completion
    degenerated (SERVING_PERFORMANCE.md 592-593).  Per tile the working set is that tile's experts.

    The ids are read to the host once and everything else is planned there against the store's host tables: on the card
    the same plan cost a decode layer several syncs and a dozen small eager ops.
    """
    ids = topk_ids.reshape(-1).tolist()
    if _PAGING_ALLOWED[0]:
        # Admit by how often the tile routes to each expert, ties by id: in encounter order a tile wider than the pool evicts
        # its own earlier admissions, and the answer then depends on the prompt's order (SERVING_PERFORMANCE.md 613-615).
        counts = collections.Counter(expert for expert in ids if expert >= 0)
        wanted = sorted(counts, key=lambda expert: (-counts[expert], expert))[: pool.slots]
        if wanted:
            pool.fetch(pool_layer, wanted)
    return _slot_operands(pool, pool_layer, ids, topk_ids, topk_weights, computed=frozenset())


def translate_with_lane(pool, pool_layer, topk_ids, topk_weights, hidden_states):
    """A decode step's slots, with the missed experts computed on the host lane instead of paged in.

    Returns the operator's slot ids and weights (a missed selection weighs zero on the card) and ``finish``: called after
    the card's MoE is queued, it runs the lane while the card works and returns the missed experts' part of the output.
    """
    ids = topk_ids.reshape(-1).tolist()
    table = pool.slot_of[pool_layer].tolist()
    missed = [i for i, expert in enumerate(ids) if expert >= 0 and table[expert] < 0]
    slot_ids, weights = _slot_operands(pool, pool_layer, ids, topk_ids, topk_weights, computed=frozenset(missed))
    if not missed:
        return slot_ids, weights, None
    pool.lane_selections += len(missed)
    # The card is idle here (the ids were just read), so these reads do not wait on anything.
    x = hidden_states.to(torch.float32).cpu().numpy()
    routed = topk_weights.reshape(-1).to(torch.float32).cpu().tolist()
    k = topk_ids.shape[1]
    lane = pool.lane

    def finish() -> torch.Tensor:
        out = lane.compute(
            pool_layer, [i // k for i in missed], [ids[i] for i in missed], [routed[i] for i in missed], x
        )
        return torch.from_numpy(out).to(device=hidden_states.device, dtype=hidden_states.dtype)

    return slot_ids, weights, finish


def _slot_operands(pool, pool_layer, ids: list, topk_ids, topk_weights, *, computed: frozenset):
    """The operator's int32 slot ids and its weights with every non-resident selection at zero.

    ``computed`` are the flat indices the host lane serves: they are not dropped, only not on the card.
    """
    table = pool.slot_of[pool_layer].tolist()
    slots = [table[expert] if expert >= 0 else -1 for expert in ids]
    usable = [slot >= 0 for slot in slots]
    pool.note_selection([ok or i in computed for i, ok in enumerate(usable)], topk_ids.shape[0], topk_weights)
    device = topk_ids.device
    # int32 slots and a multiplicative mask: the operator's contract, and the combination its graph build accepts
    # (SERVING_PERFORMANCE.md 554).
    slot_ids = torch.tensor([max(slot, 0) for slot in slots], dtype=torch.int32).reshape(topk_ids.shape).to(device)
    mask = torch.tensor(usable, dtype=topk_weights.dtype).reshape(topk_ids.shape).to(device)
    return slot_ids, topk_weights * mask


class HpuMxfp4MoeWeights:
    """One layer's routed experts in the operator ABI this rank will call.

    ``prepared`` holds the stacked block layout the preprocessing operator
    takes; the per-expert views the generic fused operator takes pin the
    checkpoint's own storage, so they are bound only when that path is in use.
    The prepared operator is a registered Gaudi custom operator and runs in the
    eager frontend the deployment contract pins; the generic one exists only in
    the lazy frontend, so lazy servers keep the view path.

    ``expert_operands`` groups the four view tuples as the argument block the
    generic operator takes, so a decoded token reads one attribute for its
    static arguments instead of calling :meth:`expert_views` and unpacking it.
    """

    def __init__(self, layer: torch.nn.Module) -> None:
        # The DP-X pool this layer's planes belong to, when the loader installed one.  ``bind_expert_pool`` tags the
        # module before this object is built, so the read is valid at construction (SERVING_PERFORMANCE.md 545).
        self.pool = getattr(layer, "_dsv41_expert_pool", None)
        self.pool_layer = getattr(layer, "_dsv41_pool_layer", None)
        self.num_local_experts = int(_packed(layer.w13_weight).shape[0])
        # Expert parallelism hands this rank a contiguous slice of the routing
        # table and marks the experts it does not own with ``-1``.  Both Gaudi
        # MXFP4 operators index their weight tensors with the routing ids and
        # have no drop sentinel (the triton and deep_gemm runners skip a
        # negative id), so the slot is rewritten to a local expert with a zero
        # routing weight instead -- see :meth:`localize`.
        self.ep_size = int(getattr(layer, "moe_ep_size", 1) or 1)
        # The window is static per rank, so it is resolved once here and the
        # decoded token reads two ints.  ``moe_ep_rank`` is only consulted when
        # the window is actually in use, which keeps a single-rank serve and the
        # existing fixtures working without it.
        self.window_mode = (
            EXPERT_WINDOW_MODE if self.ep_size > 1 else ExpertWindowMode.OFF
        )
        self.global_expert_ids = self.window_mode is not ExpertWindowMode.OFF
        ep_rank = int(layer.moe_ep_rank) if self.global_expert_ids else 0
        self.experts_min, self.experts_max = expert_window(
            ep_rank=ep_rank,
            num_local_experts=self.num_local_experts,
            global_ids=self.global_expert_ids,
        )
        layer_id = getattr(layer, "layer_id", None)
        selected = _PREPARED_MOE_LAYERS is None or layer_id in _PREPARED_MOE_LAYERS
        self.prepared = (
            HpuPreparedMxfp4ExpertWeights(layer)
            if _PREPARED_MOE and selected and not _lazy_mode()
            else None
        )
        self.w12 = self.w3 = self.s12 = self.s3 = None
        self.w12_views = self.w3_views = self.s12_views = self.s3_views = None
        self.expert_operands: Optional[tuple] = None
        if self.prepared is None or not _RELEASE_SOURCE:
            self._bind_views(layer)
        if self.prepared is not None and _RELEASE_SOURCE:
            # The prepared tensors replace the checkpoint layout, and the pad
            # makes them larger than their source, so the source is dropped
            # layer by layer rather than held for the whole model.
            self.prepared.release(layer)

    def localize(
        self, topk_ids: torch.Tensor, topk_weights: torch.Tensor, *, defer_mapping: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Point every expert this rank does not own at a zero-weight slot.

        The prepared operator indexes its stacked expert dim with the id and has
        no window argument, so it needs local ids whichever way the dispatcher
        was told to behave.  With the window off the input carries
        ``StandardDispatcher``'s ``-1`` sentinel and ``experts_min`` is 0, so
        this is the original rewrite; with it on the input is global and the
        same arithmetic subtracts the rank's offset.  Either way an unowned slot
        becomes expert 0 with a routing weight of exactly zero, which leaves the
        ``post_experts_all_reduce`` sum unchanged.
        """
        if defer_mapping:
            # The window still applies; the slot mapping belongs to the tile that will use it.
            if self.ep_size <= 1:
                return topk_ids, topk_weights
            return to_local_expert_ids(
                topk_ids,
                topk_weights,
                experts_min=self.experts_min,
                num_local_experts=self.num_local_experts,
            )
        if self.pool is not None and self.pool_layer is not None:
            return translate_to_slots(self.pool, self.pool_layer, topk_ids, topk_weights)
        if self.ep_size <= 1:
            return topk_ids, topk_weights
        return to_local_expert_ids(
            topk_ids,
            topk_weights,
            experts_min=self.experts_min,
            num_local_experts=self.num_local_experts,
        )

    def route_for_generic_op(
        self, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Routing as the generic fused operator wants it for this rank.

        The generic operator takes ``experts_min``/``experts_max``, so in
        :attr:`ExpertWindowMode.WINDOW` the global ids go through untouched and
        the operator skips what this rank does not own -- the whole point.
        :attr:`ExpertWindowMode.CLAMP` keeps the global-id dispatch but still
        clamps into the window, which is correct whatever the kernel does with
        an out-of-window id and is therefore the safe arm to boot first.
        """
        if self.window_mode is ExpertWindowMode.OFF:
            return self.localize(topk_ids, topk_weights)
        if self.window_mode is ExpertWindowMode.CLAMP:
            local, weights = to_local_expert_ids(
                topk_ids,
                topk_weights,
                experts_min=self.experts_min,
                num_local_experts=self.num_local_experts,
            )
            return local + self.experts_min, weights
        return topk_ids, topk_weights

    def _bind_views(self, layer: torch.nn.Module) -> None:
        self.w12 = _packed(layer.w13_weight)
        self.w3 = _packed(layer.w2_weight)
        self.s12 = _e8m0_bytes(layer.w13_weight_scale_inv)
        self.s3 = _e8m0_bytes(layer.w2_weight_scale_inv)
        # The operator ABI takes one tensor per expert, and this object lives
        # for the process lifetime, so build the 4 x 384 views once.  Rebuilding
        # them on every call cost ~2.5 ms of host time per layer, which at forty
        # layers is a tenth of a second per decoded token; the reference caches
        # its lists the same way (vllm_gaudi/extension/ops.py:807).
        experts = range(self.num_local_experts)
        self.w12_views = tuple(self.w12[e] for e in experts)
        self.w3_views = tuple(self.w3[e] for e in experts)
        self.s12_views = tuple(self.s12[e] for e in experts)
        self.s3_views = tuple(self.s3[e] for e in experts)
        # The four lists are one argument block to the generic operator, and
        # nothing about them changes after the weights are bound, so the block
        # is assembled here rather than on every decoded token.
        self.expert_operands = (
            self.w12_views,
            self.w3_views,
            self.s12_views,
            self.s3_views,
        )

    def expert_views(self):
        if self.w12_views is None:
            raise ValueError(
                "the per-expert MXFP4 views were released when the prepared "
                "weights were built"
            )
        return self.w12_views, self.w3_views, self.s12_views, self.s3_views

    def describe(self) -> str:
        """One-line ABI summary for the load log."""
        if self.prepared is not None:
            prepared = self.prepared
            return (
                f"prepared q13={tuple(prepared.q13.shape)} "
                f"q2={tuple(prepared.q2.shape)} intermediate="
                f"{prepared.intermediate}->{prepared.padded_intermediate} "
                f"normal={prepared.normal}"
            )
        return (
            f"views w12={tuple(self.w12.shape[1:])} w3={tuple(self.w3.shape[1:])} "
            f"s12={tuple(self.s12.shape[1:])} s3={tuple(self.s3.shape[1:])} "
            f"experts={self.experts_min}..{self.experts_max} "
            f"window={self.window_mode.name}"
        )


_PREPARED_MOE_OP: Optional[Callable] = None
_PREPARED_MOE_OPS: dict = {}
_COMPILED_PREPARED_MOE: Optional[Callable] = None


def _prepared_moe_op(tokens: int = 1) -> Callable:
    """The raw operator for a tile of ``tokens`` rows.

    This is not :func:`native.op`'s materializing wrapper: the wrapper inspects each argument's storage to decide whether
    to clone it, which dynamo cannot trace through a capture.  The capture's operands are materialized by the caller
    instead.

    All handles are bound by :func:`bind_prepared_moe_ops` at preload, so this stays a dictionary read inside a capture -
    the two earlier attempts at per-tile selection failed precisely because they mutated state or logged while tracing
    (SERVING_PERFORMANCE.md 343-344, 375).
    """
    global _PREPARED_MOE_OP
    if not _PREPARED_MOE_OPS:
        bind_prepared_moe_ops()
    return _PREPARED_MOE_OPS[_select_prepared_op_name(tokens)]


def bind_prepared_moe_ops() -> None:
    """Bind every prepared operator the selector can return.  Called at preload, outside any capture."""
    names = [_PREPARED_OP]
    if _EXPERTS_N256:
        names[:0] = [_PREPARED_OP_N256_FP8, _PREPARED_OP_N256_FP8_C1]
    for name in names:
        if name in _PREPARED_MOE_OPS:
            continue
        native.require_ops((name,), "prepared MXFP4 MoE")
        _PREPARED_MOE_OPS[name] = getattr(torch.ops.custom_op, name)
        logger.info("Gaudi MXFP4 MoE operator: %s", name)


def _prepared_moe_program(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router: torch.Tensor,
    q13: torch.Tensor,
    q2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    lookup: torch.Tensor,
    normal: bool,
) -> torch.Tensor:
    """The tensor-only program the Habana dynamo backend captures, for K128 planes (no FP8 channel scales).

    Always the K128 operator: N256 planes take :func:`_prepared_moe_fp8_program`, and a rank with N256 planes may still
    serve K128 ones (the DSpark draft's experts are never converted).
    """
    if not _PREPARED_MOE_OPS:
        bind_prepared_moe_ops()
    return _PREPARED_MOE_OPS[_PREPARED_OP](hidden_states, expert_ids, router, q13, q2, s13, s2, lookup, normal)


def _prepared_moe_fp8_program(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router: torch.Tensor,
    q13: torch.Tensor,
    q2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    lookup: torch.Tensor,
    c13: torch.Tensor,
    c2: torch.Tensor,
    normal: bool,
) -> torch.Tensor:
    """The tensor-only program of the N256 FP8 operators, as :func:`_prepared_moe_program` is for the others."""
    return _PREPARED_MOE_OPS[_select_prepared_op_name(int(hidden_states.shape[0]))](
        hidden_states, expert_ids, router, q13, q2, s13, s2, lookup, c13, c2, normal
    )


_COMPILED_PREPARED_MOE_FP8 = None


def _compiled_prepared_moe_fp8() -> Callable:
    """Capture the N256 FP8 C1 operator once, for the nested (non-traced) route."""
    global _COMPILED_PREPARED_MOE_FP8
    if _COMPILED_PREPARED_MOE_FP8 is None:
        _raise_dynamo_limits()
        _COMPILED_PREPARED_MOE_FP8 = torch.compile(
            _prepared_moe_fp8_program,
            backend=torch._dynamo.lookup_backend("hpu_backend"),
            fullgraph=True,
            dynamic=False,
        )
    return _COMPILED_PREPARED_MOE_FP8


def _compiled_prepared_moe() -> Callable:
    """Capture the prepared operator once per input shape.

    The operator is a compound node whose eager dispatch rebuilds and
    recompiles its graph on every call -- measured at 73 ms for a decode step
    on ``gaudi-host``, against 0.2 ms for the captured generic operator.  The
    vendor's own tools compile their compound nodes through the Habana backend
    for the same reason (``tools/check_deepseek_v4_mxfp4_mme.py``).
    """
    global _COMPILED_PREPARED_MOE
    if _COMPILED_PREPARED_MOE is None:
        _raise_dynamo_limits()
        # Resolve the operator before the capture: the loader checks the
        # filesystem, which dynamo cannot trace through a full graph.
        _prepared_moe_op()
        _COMPILED_PREPARED_MOE = torch.compile(
            _prepared_moe_program,
            backend=torch._dynamo.lookup_backend("hpu_backend"),
            fullgraph=True,
            dynamic=False,
        )
    return _COMPILED_PREPARED_MOE


def _ordered_routing(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order each token's experts ascending, the prepared contract's order.

    ``noaux_tc`` selects with ``sorted=False`` while the reference deployment
    feeds the operator ids from a sorted ``topk``.  The pair is permuted
    together, so each weight keeps its expert and only the FP32 accumulation
    order changes -- dropping the weights instead would pair them with the
    wrong experts.
    """
    if topk_ids.shape != topk_weights.shape:
        raise ValueError(
            f"routing ids and weights must share a shape, got "
            f"{tuple(topk_ids.shape)} and {tuple(topk_weights.shape)}"
        )
    # Sorted as float32 (expert ids are exact there): Gaudi's eager graph has no int32 gather_elements, so the ids come
    # back from the sort itself and only the weights are gathered.
    ordered, order = topk_ids.to(torch.float32).sort(dim=-1, stable=True)
    return ordered.to(topk_ids.dtype), topk_weights.gather(-1, order)


def _prepared_mxfp4_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: HpuPreparedMxfp4ExpertWeights,
) -> torch.Tensor:
    """The prepared operator's eight tensors plus its scale-decoder hint.

    The weights are arguments rather than graph constants, so one captured
    program serves every layer of a shape; the ids and router are the only
    per-step operands.  A step longer than the operator's token limit is
    served as tiles, which also bounds the decoded-weight workspace it
    materializes.
    """
    # The grouped prefill and the tiles compile one Dynamo graph per tile shape; raised here, before either compiles,
    # so a boot warmup that reaches the grouped path first (prefill_lengths) does not meet the default limit of 8
    # (SERVING_PERFORMANCE.md 513).
    _raise_dynamo_limits()
    if _EXPERTS_N256 and weights.normal and weights.c13 is not None:
        from sglang.srt.hardware_backend.hpu.dsv4 import grouped_prefill

        threshold = grouped_prefill.min_rows()
        if threshold and topk_ids.shape[0] >= threshold:
            # A wide prefill groups its routes by expert, so each expert's weights are decoded once (420).
            return grouped_prefill.grouped_moe(hidden_states, topk_ids, topk_weights, weights)
    # The tile stays the operator's size even when a pool is bound.  Bounding it by the pool instead (``slots // top_k``, 3
    # tokens at 20 slots) did make every tile's experts fit - the warmup measured usable=18/18 - but a vision prompt then became
    # ~127 tiles x 40 layers, the request hung in the scheduler and the process died.  Exact and unusable; the operator's
    # 128-token tile with the pool's per-tile admission keeps 78% of the rows on real slots, which serves
    # (SERVING_PERFORMANCE.md 601).
    tiles = _prepared_tiles(
        int(topk_ids.shape[0]), _N256_TILE_TOKENS if _EXPERTS_N256 else _PREPARED_TILE_TOKENS
    )

    if len(tiles) > 1:
        outputs = [
            _prepared_mxfp4_tile(
                hidden_states[start:stop].contiguous(),
                topk_weights[start:stop],
                topk_ids[start:stop],
                weights,
            )
            for start, stop in tiles
        ]
        return torch.cat(outputs, dim=0)
    return _prepared_mxfp4_tile(hidden_states, topk_weights, topk_ids, weights)


def _prepared_tiles(tokens: int, limit: int) -> list[tuple[int, int]]:
    """Split ``tokens`` into ranges no longer than the operator's limit."""
    if tokens <= 0:
        raise ValueError(f"the prepared MoE needs at least one token, got {tokens}")
    if limit <= 0:
        raise ValueError(f"the prepared MoE tile limit must be positive, got {limit}")
    return [(start, min(start + limit, tokens)) for start in range(0, tokens, limit)]


def _prepared_tile_program(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: HpuPreparedMxfp4ExpertWeights,
) -> tuple[Callable, tuple]:
    """One tile's tensor-only operator program and its operands.

    Every operand is made contiguous before it reaches the raw operator: the
    captured program hands them straight to the kernel, and the tiled path is
    the only one that used to copy.  A decoded step passes a single token's
    row out of the dispatch buffer, so the single-tile path could feed a
    strided activation to a kernel that addresses it as dense.
    """
    if weights.c13 is not None and topk_ids.shape[0] <= _c1_rows():
        # 1Cat's C1 decode operator takes the token's experts in routing order, as its router hands them over;
        # the prefill tile operator, like K128, takes them ascending.
        expert_ids, router = topk_ids, topk_weights
    else:
        expert_ids, router = _ordered_routing(topk_ids, topk_weights)
    operands = (
        native.own_storage(hidden_states.contiguous()),
        native.own_storage(expert_ids.to(torch.int32).contiguous()),
        native.own_storage(router.to(torch.float32).contiguous()),
        weights.q13,
        weights.q2,
        weights.s13,
        weights.s2,
        weights.lookup,
    )
    if weights.c13 is not None:
        # The N256 FP8 operators (C1 and prefill tile) also take the per-output channel scales.
        return _prepared_moe_fp8_program, (*operands, weights.c13, weights.c2, weights.normal)
    return _prepared_moe_program, (*operands, weights.normal)


def _prepared_mxfp4_tile(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: HpuPreparedMxfp4ExpertWeights,
) -> torch.Tensor:
    """One tile through the operator's own captured program (the route outside a step program)."""
    program, operands = _prepared_tile_program(hidden_states, topk_weights, topk_ids, weights)
    compiled = _compiled_prepared_moe_fp8() if program is _prepared_moe_fp8_program else _compiled_prepared_moe()
    # A pooled layer takes this route too: its page-in already ran in `localize`, and calling the compound operator eagerly
    # recompiles its graph on every call (SERVING_PERFORMANCE.md 662).
    with dynamo_tracing():
        return compiled(*operands)


class HostWait:
    """A layer's exchange with the host server (``_native_moe.MissServer``): fixed device tensors the server addresses.

    ``mailbox`` takes the published rows (the layout of ``deepseek_v41_host_publish_gaudi2.c``), ``doorbell`` is the
    layer's row of the doorbells the server polls, ``flag`` holds the last sequence number answered and ``answers`` the
    host's rows. All layers' tensors are views of two allocations, one a dtype (:meth:`for_layers`): the host's
    addresses need them fixed, and a fixed allocation never moves, so a hundred scattered ones left the pool no room for
    a 33 MB workspace at boot. A view reinterpreting another dtype's storage fails the custom node's build.
    """

    HIDDEN = 5120
    MAX_ROWS = 64
    # 64 words of slack after the last row for the publish kernel's trailer (the sequence number), which the host
    # server waits on instead of the stream's completion.
    MAILBOX_WORDS = 896 + MAX_ROWS * HIDDEN // 2 + 64 + MAX_ROWS * 64
    _LAYER_WORDS = MAILBOX_WORDS + 64

    def __init__(self, doorbell: torch.Tensor, words: torch.Tensor, answers: torch.Tensor):
        self.doorbell = doorbell
        self.mailbox = words[: self.MAILBOX_WORDS]
        self.flag = words[self.MAILBOX_WORDS :]
        self.answers = answers

    @classmethod
    def for_layers(cls, count: int, device) -> tuple[torch.Tensor, list["HostWait"]]:
        """The ``[count, 64]`` doorbells, then each layer's mailbox and flag, in one int32 block; the answers in one bf16."""
        words = torch.zeros(count * (64 + cls._LAYER_WORDS), dtype=torch.int32, device=device)
        answers = torch.zeros((count, cls.MAX_ROWS, cls.HIDDEN), dtype=torch.bfloat16, device=device)
        doorbells = words[: count * 64].view(count, 64)
        layers = [
            cls(
                doorbells[index],
                words[count * 64 + index * cls._LAYER_WORDS : count * 64 + (index + 1) * cls._LAYER_WORDS],
                answers[index],
            )
            for index in range(count)
        ]
        return doorbells, layers


#: Pushes an expert this card does not hold below every real router logit; finite, as a masked ``-inf`` does not lower.
_NOT_HELD = 1.0e4


#: What a row does with a routed expert the card does not hold, when nothing computes it (``held_only``):
#: "reselect" takes the next-best held experts by score and renormalizes (:func:`_held_reselection`); "drop_renorm"
#: keeps the held selections and scales their weights to the row's routing total; "drop" keeps them as routed.
#: Judged on the perplexity set (SERVING_PERFORMANCE.md, "two-bit experts").
_MISS_RULE = "reselect"

#: Routed experts a row keeps, by weight, before anything computes (6 is the model's). 5 is Strata's "faster mode": the
#: lightest of the six dropped and the rest renormalized - a small, chosen loss (their KL 0.03) against an arbitrary
#: miss dropped. Judged on the perplexity set.
_ROUTED_EXPERTS = 5


def _keep_heaviest_routed(topk_weights: torch.Tensor, topk_ids: torch.Tensor, keep: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The row's ``keep`` heaviest routed experts, renormalized to its routing total; a dropped slot takes the row's first
    id at weight 0, so neither the card nor the host computes it."""
    if keep >= topk_weights.shape[1]:
        return topk_weights, topk_ids
    weights = topk_weights.to(torch.float32)
    total = weights.sum(-1, keepdim=True)
    dropped = torch.topk(weights, weights.shape[1] - keep, dim=-1, largest=False).indices
    kept = torch.ones_like(weights).scatter(1, dropped, 0.0)
    weights = weights * kept
    weights = weights / weights.sum(-1, keepdim=True).clamp(min=1e-9) * total
    ids = torch.where(kept > 0, topk_ids, topk_ids[:, :1].expand_as(topk_ids))
    return weights.to(topk_weights.dtype), ids


def _held_reselection(
    topk_weights: torch.Tensor, router_logits: torch.Tensor, table: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's top-k among the experts held here (``table >= 0``) by DeepSeek-V4.1's ``sqrt(softplus)`` scores,
    renormalized and scaled to the row's routing total so the caller's scaling convention holds.

    One top-k over masked scores: the slot-by-slot substitution (``router.apply_residency``) cost ~12 ms a token.
    Selecting on the scores plus the router's correction bias, as the router itself does, measured worse (three gate
    breaches against none), so the selection is unbiased.
    """
    scores = torch.nn.functional.softplus(router_logits.to(torch.float32)).sqrt()
    choice = scores - (table < 0).to(torch.float32) * _NOT_HELD
    _, ids = torch.topk(choice, topk_weights.shape[1], dim=-1)
    chosen = scores.gather(1, ids)
    weights = chosen / chosen.sum(-1, keepdim=True) * topk_weights.to(torch.float32).sum(-1, keepdim=True)
    return ids.to(torch.int32), weights.to(topk_weights.dtype)


#: The route slots a card computes under expert parallelism, past its expected share of a tile's routes: this many
#: standard deviations of a binomial count of them. A step whose card holds more routes drops the lightest (inexact
#: routing, counted in ``route_drops``). Twice the expected share (was) left 24 of 48 slots empty at 16 streams, ~20 us
#: each a layer. Arbitrary; the drop count and decode against prefill say whether it holds.
_ROUTE_SIGMAS = 3.0


def _route_capacity(routes: int, share: float) -> int:
    """A tile's route slots on one card: the expected share plus ``_ROUTE_SIGMAS`` deviations. Not rounded: the
    per-route operator takes any count, and each slot over the need is ~20 us a layer."""
    expected = routes * share
    margin = _ROUTE_SIGMAS * math.sqrt(expected * (1.0 - share))
    # At least one: a tile of padding rows only has no routes, and the operator takes no empty tile.
    return max(1, min(routes, math.ceil(expected + margin)))

#: Each expert-parallel layer's dropped routes since boot (``_compacted_routes``): device counters the step adds to.
_ROUTE_DROPS: list = []


def route_drops() -> tuple[int, int]:
    """``(dropped routes, layers)`` summed over every expert-parallel layer since boot (a device read)."""
    if not _ROUTE_DROPS:
        return 0, 0
    return int(torch.stack(_ROUTE_DROPS).sum().item()), len(_ROUTE_DROPS)


def _compacted_routes(
    hidden_states: torch.Tensor,
    held_weights: torch.Tensor,
    slots: torch.Tensor,
    weights: HpuPreparedMxfp4ExpertWeights,
    capacity: int,
    drops: torch.Tensor,
) -> torch.Tensor:
    """A tile's routes this card holds, each through the experts once with its own row, summed back into the rows.

    C1 multiplies all six routes of every gathered row, three in four of them another card's (weight 0) under four-card
    expert parallelism. Here the held routes go first, heaviest first, ``capacity`` of them through the per-route
    operator (one route a row: its activation row, its expert, its routing weight); the rest are ``-1`` (skipped).
    Each route's BF16 output is summed into its row in FP32, as C1's finalize sums a token's six.
    """
    rows, routed = slots.shape
    flat_slots = slots.reshape(-1)
    flat_weights = held_weights.reshape(-1).to(torch.float32)
    held = flat_slots >= 0
    order = torch.argsort(torch.where(held, -flat_weights, torch.full_like(flat_weights, float("inf"))), stable=True)
    order = order[:capacity]
    route_rows = order // routed
    ids = flat_slots[order]
    kept = held[order]
    drops.add_(held.sum() - kept.sum())
    operands = (
        native.own_storage(hidden_states[route_rows].contiguous()),
        native.own_storage(torch.where(kept, ids, -1).to(torch.int32).reshape(capacity, 1).contiguous()),
        native.own_storage(torch.where(kept, flat_weights[order], 0.0).reshape(capacity, 1).contiguous()),
        weights.q13, weights.q2, weights.s13, weights.s2, weights.lookup, weights.c13, weights.c2, weights.normal,
    )
    routes = torch.ops.custom_op.custom_deepseek_v41_expert_n256_moe_fused_fp8_gaudi2(*operands)
    # Each route has its own place in the tile's [rows, routed] grid, so a copy (no atomic add: the index add was
    # ``unsorted_scatter_add``, ~2 ms of TPC a 16-stream step between the products and the next layer) then a sum.
    grid = torch.zeros((rows * routed, hidden_states.shape[1]), dtype=torch.float32, device=hidden_states.device)
    grid.index_copy_(0, order, routes.reshape(capacity, -1).to(torch.float32))
    return grid.view(rows, routed, -1).sum(1).to(hidden_states.dtype)


def _grouped_routes(
    hidden_states: torch.Tensor,
    held_weights: torch.Tensor,
    slots: torch.Tensor,
    weights: HpuPreparedMxfp4ExpertWeights,
    groups: int,
    group_rows: int,
    drops: torch.Tensor,
) -> torch.Tensor:
    """:func:`_compacted_routes` with the held routes grouped by expert: ``groups`` slots of ``group_rows`` routes,
    each slot decoding its expert once for all its rows (``custom_deepseek_v41_expert_n256_moe_grouped_fp8_gaudi2``).

    Within an expert the heaviest routes come first, ``group_rows`` to a group; the groups are ranked by their
    heaviest route and the lightest beyond ``groups`` are dropped (counted in ``drops``). A group's absent rows carry
    id ``-1`` and weight 0, and come back zero.
    """
    rows, routed = slots.shape
    routes_n = rows * routed
    device = hidden_states.device
    flat_slots = slots.reshape(-1)
    flat_weights = held_weights.reshape(-1).to(torch.float32)
    held = flat_slots >= 0
    # Heaviest first, then by expert (stable): each expert's routes are contiguous, heaviest first.
    by_weight = torch.argsort(torch.where(held, -flat_weights, torch.full_like(flat_weights, float("inf"))), stable=True)
    unheld = torch.iinfo(torch.int32).max
    experts_by_weight = torch.where(held[by_weight], flat_slots[by_weight], unheld)
    order = by_weight[torch.argsort(experts_by_weight, stable=True)]
    expert = torch.where(held[order], flat_slots[order], unheld)
    held_sorted = held[order]
    position = torch.arange(routes_n, device=device)
    # Sorted, so a route's run starts after every smaller expert id (an R x R count: R is at most a tile's 96 routes;
    # cummax does not compile here).
    first = (expert.unsqueeze(0) < expert.unsqueeze(1)).sum(1)
    occurrence = position - first
    group_start = (occurrence % group_rows == 0) & held_sorted
    group_first = first + occurrence - occurrence % group_rows
    # A group's rank by its heaviest (first) route; positions that start no group sort last.
    heaviest = torch.where(group_start, flat_weights[order], torch.full_like(flat_weights, float("-inf")))
    ranked = torch.argsort(-heaviest, stable=True)
    rank = torch.empty_like(ranked)
    rank[ranked] = position
    group = rank[group_first]
    kept = held_sorted & (group < groups)
    drops.add_(held.sum() - kept.sum())
    sentinel = groups * group_rows
    grid_position = torch.where(kept, group * group_rows + occurrence % group_rows, sentinel)
    ids = torch.full((sentinel + 1,), -1, dtype=torch.int32, device=device)
    ids.index_copy_(0, grid_position, torch.where(kept, flat_slots[order], -1).to(torch.int32))
    route_weights = torch.zeros(sentinel + 1, dtype=torch.float32, device=device)
    route_weights.index_copy_(0, grid_position, torch.where(kept, flat_weights[order], 0.0))
    activations = torch.zeros((sentinel + 1, hidden_states.shape[1]), dtype=hidden_states.dtype, device=device)
    activations.index_copy_(0, grid_position, hidden_states[order // routed])
    operands = (
        native.own_storage(activations[:sentinel].contiguous()),
        native.own_storage(ids[:sentinel].reshape(groups, group_rows).contiguous()),
        native.own_storage(route_weights[:sentinel].reshape(groups, group_rows).contiguous()),
        weights.q13, weights.q2, weights.s13, weights.s2, weights.lookup, weights.c13, weights.c2, weights.normal,
    )
    products = torch.ops.custom_op.custom_deepseek_v41_expert_n256_moe_grouped_fp8_gaudi2(*operands)
    # Back to the routes' places in the tile's [rows, routed] grid (a dropped route reads the zero sentinel row).
    padded = torch.cat((products.to(torch.float32), products.new_zeros((1, products.shape[1]), dtype=torch.float32)))
    grid = torch.zeros((routes_n, hidden_states.shape[1]), dtype=torch.float32, device=device)
    grid.index_copy_(0, order, padded[grid_position])
    return grid.view(rows, routed, -1).sum(1).to(hidden_states.dtype)


def traced_table_moe(
    hidden_states: torch.Tensor,
    topk_output,
    weights: HpuPreparedMxfp4ExpertWeights,
    table: torch.Tensor,
    host: Optional[HostWait] = None,
    held_only: bool = False,
    compact: Optional[tuple[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """A tile's routed experts as tensor code an enclosing step program traces whole.

    ``table`` is the layer's placement on this card: global expert id -> local slot, or -1 for an expert held elsewhere,
    whose weight becomes 0 (its rank adds it to the post-experts sum). With ``host`` the host computes those: the rows
    are published, and the wait adds the host's answer to the card's once the card's experts ran. With ``held_only``
    nothing computes them (inexact routing): the row re-selects its experts among the held ones, by the router's
    logits, weighted by their scores and scaled to the row's routing total (:func:`_held_reselection`); a layer
    without logits (hash-routed) renormalizes its routing weight onto the held experts it selected.
    """
    topk_weights, topk_ids, router_logits = topk_output
    topk_weights, topk_ids = _keep_heaviest_routed(topk_weights, topk_ids, _ROUTED_EXPERTS)
    if held_only and router_logits is not None and _MISS_RULE == "reselect":
        topk_ids, topk_weights = _held_reselection(topk_weights, router_logits, table)
    slots = table[topk_ids.long()]
    held = slots >= 0
    held_weights = torch.where(held, topk_weights, torch.zeros_like(topk_weights))
    if held_only and (router_logits is None or _MISS_RULE == "drop_renorm"):
        # The row keeps its routing mass; a row with no held expert contributes no routed output.
        held_weights = held_weights * (
            topk_weights.sum(-1, keepdim=True) / held_weights.sum(-1, keepdim=True).clamp(min=1e-9)
        )
    if compact is not None:
        # Expert parallelism: the card's own routes only (``compact``: the card's expected share, its drop counter,
        # the tile's real-row mask and the rows its capacity counts).
        share, drops, real, route_rows = compact
        if real is not None:
            # A padding row's routes are held nowhere: they take no slot, and its output (discarded) is zero.
            slots = torch.where(real.unsqueeze(1), slots, torch.full_like(slots, -1))
        capacity = _route_capacity(route_rows * slots.shape[1], share)
        return _compacted_routes(hidden_states, held_weights, slots, weights, capacity, drops)
    # An expert held elsewhere keeps id -1: the decoders skip it instead of decoding and the scale kernels zero it.
    program, operands = _prepared_tile_program(hidden_states, held_weights, slots, weights)
    card = program(*operands)
    if host is None:
        return card
    ops = torch.ops.custom_op
    # The publish reads the placement too: a tile whose routed experts are all on the card publishes nothing, and the
    # wait passes the card's rows through instead of a round trip to the host for zeros (48% of a step's layers on one
    # card, SERVING_PERFORMANCE.md).
    token = ops.custom_deepseek_v41_host_publish_gaudi2(
        host.mailbox, host.flag, topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(), hidden_states.contiguous(), table,
    )
    # A second kernel rings the doorbell: a kernel's stores are visible to the host's DMA in no particular order, a
    # kernel's completion before its dependent is the ordering the hardware promises.
    token = ops.custom_deepseek_v41_host_ring_gaudi2(token, host.doorbell)
    return ops.custom_deepseek_v41_host_wait_rows_bf16_gaudi2(
        host.flag, token, host.answers[: hidden_states.shape[0]], card.contiguous()
    )


N256_PLANE_NAMES = (
    "w13_weight", "w13_weight_scale_inv", "w13_fp8_channel", "w2_weight", "w2_weight_scale_inv", "w2_fp8_channel"
)


def n256_planes(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    """``layer``'s K128 expert planes converted to 1Cat's N256 layout with FP8 channel scales, as host tensors.

    K128 is a one-row operator that dequantizes its experts' weights on every call (a decode step of 8 DP rows was 8
    calls a layer, ~6 ms); the N256 FP8 C1 operator takes 1-64 rows in one call.  The conversion is ``n256_prepare``'s,
    as ``prepared_load._load_layer_experts_n256`` runs it at load.
    """
    from sglang.srt.hardware_backend.hpu.dsv4.n256_prepare import prepare_projection
    from sglang.srt.hardware_backend.hpu.lazy import flush_lazy_graph

    # Under the lazy frontend the page-ins that filled the planes are still a pending graph; read them once they ran.
    flush_lazy_graph("expert-n256")
    torch.hpu.synchronize()
    planes = {}
    for projection in ("w13", "w2"):
        # Copied to the host first and viewed there: a dtype view of a lazy device tensor does not read back its bytes.
        q, scales, channel = prepare_projection(
            getattr(layer, f"{projection}_weight").data.cpu().view(torch.int16).numpy(),
            getattr(layer, f"{projection}_weight_scale_inv").data.cpu().view(torch.int16).numpy(),
        )
        planes[f"{projection}_weight"] = torch.from_numpy(q)
        planes[f"{projection}_weight_scale_inv"] = torch.from_numpy(scales)
        planes[f"{projection}_fp8_channel"] = torch.from_numpy(channel.view("<i2")).view(torch.bfloat16)
    return planes


def install_n256_planes(layer: torch.nn.Module, planes: dict[str, torch.Tensor]) -> None:
    """Write N256 planes (:func:`n256_planes`, or a cache of them) into ``layer``'s own expert storage.

    The planes keep their bytes' size, so the storage the expert store holds is rewritten rather than duplicated.
    """
    for projection in ("w13", "w2"):
        for suffix in ("_weight", "_weight_scale_inv"):
            parameter, value = getattr(layer, projection + suffix), planes[projection + suffix]
            # Two-bit planes (int8, ``expert_q2``) fill the same bytes with twice the experts.
            storage = parameter.data.view(torch.uint8).reshape(-1)
            if storage.numel() != value.numel() * value.element_size():
                raise ValueError(
                    f"layer {layer.layer_id} {projection}{suffix}: the planes are {value.numel() * value.element_size()} "
                    f"bytes, the storage {storage.numel()}"
                )
            storage.copy_(value.view(torch.uint8).reshape(-1))
            parameter.data = storage.view(value.dtype).view(value.shape)
        channel = planes[f"{projection}_fp8_channel"].to(getattr(layer, f"{projection}_weight").device)
        setattr(layer, f"{projection}_fp8_channel", torch.nn.Parameter(channel, requires_grad=False))
    layer._dsv41_experts_n256 = True
    layer._dsv41_experts_q2 = planes["w13_weight"].dtype == torch.int8
    # Built for the K128 planes at load (``preload_hpu_mxfp4_moe``); the next build takes the N256 operators.
    layer.quant_method._hpu_moe_weights = None


def bind_table_moe(
    layer: torch.nn.Module,
    table: torch.Tensor,
    host: Optional[HostWait] = None,
    held_only: bool = False,
) -> None:
    """Route ``layer``'s decode-sized tiles through :func:`traced_table_moe` (``FusedMoE.hpu_table_moe``).

    A step wider than a tile runs in chunks: a tile's, or with ``host`` (one card, the host computing what the card
    does not hold) a mailbox's rows. ``held_only`` re-selects each row's experts among the held ones.
    """
    weights = build_hpu_mxfp4_moe(layer.quant_method, layer)
    if weights is None or weights.prepared is None:
        raise ValueError(f"layer {layer.layer_id}: a placement table needs the prepared expert planes")
    if layer.reduce_results and (layer.moe_tp_size > 1 or layer.moe_ep_size > 1):
        raise ValueError(f"layer {layer.layer_id}: the table route returns before FusedMoE's own reduce")
    prepared = weights.prepared
    tile = _N256_TILE_TOKENS if _EXPERTS_N256 else _PREPARED_TILE_TOKENS
    bind_prepared_moe_ops()

    # On the layer as well as in the closure: a saved step program names it there (program_store).
    layer._dsv41_route_table = table
    compact = None
    if layer.moe_ep_size > 1 and prepared.c13 is not None:
        drops = torch.zeros((), dtype=torch.int64, device=table.device)
        _ROUTE_DROPS.append(drops)
        compact = (1.0 / layer.moe_ep_size, drops)

    def apply(hidden_states: torch.Tensor, topk_output) -> Optional[torch.Tensor]:
        # Wider than a tile runs in chunks of it: under expert parallelism the gathered rows (a rank's decode rows
        # times the ranks) pass the tile, and the dispatcher's operator cannot be traced (its tuple breaks Dynamo).
        chunk = tile if host is None else min(tile, HostWait.MAX_ROWS)
        rows = hidden_states.shape[0]
        if not _DECODE_STEP[0] and expert_capture.directory() is not None:
            expert_capture.record(layer.layer_id, hidden_states, topk_output[0], topk_output[1])

        def routes(start: int, stop: int):
            if compact is None or not _DECODE_STEP[0]:
                return None
            return (*compact, _padding_mask(rows, start, stop), _route_rows(rows, start, stop))

        if rows <= chunk:
            return traced_table_moe(hidden_states, topk_output, prepared, table, host, held_only, routes(0, rows))
        topk_weights, topk_ids, logits = topk_output
        return torch.cat([
            traced_table_moe(
                hidden_states[start : start + chunk],
                (
                    topk_weights[start : start + chunk], topk_ids[start : start + chunk],
                    None if logits is None else logits[start : start + chunk],
                ),
                prepared, table, host, held_only, routes(start, min(start + chunk, rows)),
            )
            for start in range(0, rows, chunk)
        ])

    layer.hpu_table_moe = apply


def build_hpu_mxfp4_moe(quant_method, layer: torch.nn.Module):
    """Return this layer's operator-ABI weights, or None when it does not apply.

    The MXFP4 kernel only replaces the FP4-expert MoE; every other FP8 MoE
    layout keeps its own runner.
    """
    if not getattr(quant_method, "is_fp4_expert", False):
        return None
    weights = getattr(quant_method, "_hpu_moe_weights", None)
    if weights is None:
        weights = HpuMxfp4MoeWeights(layer)
        quant_method._hpu_moe_weights = weights
        logger.info(
            "Gaudi MXFP4 MoE: experts=%d %s ep_rank=%s ep_size=%s",
            weights.num_local_experts,
            weights.describe(),
            getattr(layer, "moe_ep_rank", None),
            getattr(layer, "moe_ep_size", None),
        )
    return weights


def preload_hpu_mxfp4_moe(model: torch.nn.Module) -> int:
    bind_prepared_moe_ops()
    """Build every layer's routed-expert operator weights at load time.

    The operator ABI is derived from the checkpoint tensors this rank owns: the
    generic frontend pins four tuples of per-expert views, the prepared one
    materialises its stacked block layout.  Building them from the loader path
    -- after the quant method has processed the weights and before the KV pool
    is sized -- keeps the work (and, for the prepared layout, its allocation)
    inside the weight budget the pool is charged against; a lazy build on the
    first forward comes out of the pool's budget instead.

    Returns the number of layers bound.  A module whose quant method is not an
    FP4-expert one is left to :func:`hpu_mxfp4_moe_apply`, which reports the
    same ``None``.  The caller owns the platform gate, exactly as it does for
    that entry point.
    """
    if _PREPARED_MOE:
        # Fail closed here rather than on the first decoded token: the prepared
        # path is the one that calls a native extension operator, and the
        # extension is a separate install from this tree.
        _prepared_moe_op()
    bound = 0
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is None or not getattr(quant_method, "is_fp4_expert", False):
            continue
        if getattr(module, "w13_weight", None) is None:
            continue
        if build_hpu_mxfp4_moe(quant_method, module) is not None:
            bound += 1
    logger.info("Gaudi MXFP4 MoE preload: bound %d layers", bound)
    return bound


def mxfp4_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: HpuMxfp4MoeWeights,
) -> torch.Tensor:
    """Run one layer's routed experts on the operator this rank is bound to."""
    if weights.prepared is not None:
        return _prepared_mxfp4_moe(
            hidden_states, topk_weights, topk_ids, weights.prepared
        )
    # Only the activation and the two routing tensors are per step; the views
    # are the layer's cached operand block and the dtypes are the operator's.
    arguments = (
        hidden_states,
        topk_ids.to(torch.int32),
        topk_weights.to(torch.bfloat16),
        *weights.expert_operands,
        weights.experts_min,
        weights.experts_max,
    )
    if _lazy_mode():
        # The lazy frontend registers the operator itself, and an enclosing
        # capture compiles the node it emits; in both cases the nested program
        # would only re-enter Dynamo (see ``_prepared_mxfp4_tile``).  Gated on
        # the opt-in flag: inside the *disabled* shim ``is_compiling()`` is also
        # true, and swapping the operator there changed the served answer
        # (``ARCHIVE.md`` 6.4).
        return _fused_mxfp4_moe(*arguments)
    with dynamo_tracing():
        return _compiled_mxfp4_moe()(*arguments)


def _substitution_slot_limit() -> int:
    """How many of the six slots the residency substitution may touch: a file first, then the env, else 0 (all six).

    The file is the experiment channel for 655: a new value changes the traced loop length, so the next step compiles a new
    recipe and the same boot can try 1, 2, 3 ... until one fails.
    """
    path = os.environ.get("SGLANG_HPU_DSV41_SUBSTITUTION_SLOTS_FILE", "").strip()
    if path:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return int(handle.read().strip() or 0)
        except (OSError, ValueError):
            return 0
    return envs.SGLANG_HPU_DSV41_SUBSTITUTION_SLOTS.get()


def hpu_mxfp4_moe_apply(
    quant_method, layer: torch.nn.Module, dispatch_output
) -> Optional[StandardCombineInput]:
    """``Fp8MoEMethod.apply`` branch for the Gaudi MXFP4 routed experts."""
    weights = build_hpu_mxfp4_moe(quant_method, layer)
    if weights is None:
        return None
    topk_weights, topk_ids, router_logits = dispatch_output.topk_output
    lane_finish = None
    # The prepared operator has no window argument and must be handed local ids;
    # the generic one takes the window, so it gets whatever the mode asks for.
    if weights.prepared is not None:
        # Mapped once per step, not once per tile.  Per-tile admission raised the share of rows that reach a real slot
        # (41% -> 78% on text), but on a 380-token vision prompt the extra admissions and evictions exhausted the device and
        # the serve died - twice, while the per-step mapping had answered the same prompt (SERVING_PERFORMANCE.md 601).  A
        # routing improvement that kills the serve is not an improvement.
        pool = getattr(weights.prepared, "pool", None)
        pool_layer = getattr(weights.prepared, "pool_layer", None)
        # The substitution runs *before* `localize`, not after it.  `localize` host-synchronises (translate_to_slots asks the
        # pool whether anything is selected, then pages), and any op issued between that sync and the operator makes the eager
        # recipe compiler fail with the generic `synGraphCompile` -> `synFail`: measured with a probe that did nothing but a
        # dtype cast and a comparison in that gap (SERVING_PERFORMANCE.md 655).  Substituting first is also the right order - it
        # decides *what* to page - and it keeps the recipe a single op stream.
        # The margin can also come from a file, so a boot can start with exact routing (no substitution, a clean startup) and
        # switch the substitution on afterwards - the experiment in 655 needs variants tested on a live server, and the startup
        # step would otherwise die on the first variant before the port is ready.
        _margin_file = os.environ.get("SGLANG_HPU_DSV41_SUBSTITUTION_MARGIN_FILE", "").strip()
        _margin = envs.SGLANG_HPU_DSV41_SUBSTITUTION_MARGIN.get()
        if _margin_file:
            try:
                with open(_margin_file, "r", encoding="utf-8") as _handle:
                    _margin = float(_handle.read().strip() or 0.0)
            except (OSError, ValueError):
                _margin = 0.0
        if _margin > 0 and pool is not None and pool_layer is not None and router_logits is not None:
            resident = pool.mask(int(pool_layer))
            if resident is not None:
                from sglang.srt.hardware_backend.hpu.dsv4.router import apply_residency

                # The slot limit is read from a file so one boot can bisect the recipe that fails `synGraphCompile`
                # (SERVING_PERFORMANCE.md 655); absent file/env means every slot, which is the only behaviour the deployment
                # ever sees.
                topk_ids, topk_weights, _ = apply_residency(
                    topk_ids,
                    topk_weights,
                    router_logits,
                    resident,
                    margin=_margin,
                    bias=envs.SGLANG_HPU_DSV41_SUBSTITUTION_BIAS.get(),
                    slot_limit=_substitution_slot_limit(),
                )
        if pool is not None and pool.lane is not None and topk_ids.shape[0] <= pool.lane.max_rows:
            topk_ids, topk_weights, lane_finish = translate_with_lane(
                pool, pool_layer, topk_ids, topk_weights, dispatch_output.hidden_states
            )
        else:
            topk_ids, topk_weights = weights.localize(topk_ids, topk_weights)
        # The card's hot set answers the routing when it can: a resident expert within the margin replaces a selected expert
        # that would otherwise be paged in (EXPERT_RESIDENCY_PLAN.md 4).  Without this the only choice was fetch-or-drop, which
        # is why a decode step paged ~400 experts and cost seconds (SERVING_PERFORMANCE.md 634).
        # Only when a margin is asked for: the substitution runs *inside* the captured decode graph (capture.py's MoE), and a
        # graph that has never compiled it fails with `Graph compile failed ... synStatus 26`.  With margin 0 the exact routing
        # is what the graph was built for, so the call is skipped entirely rather than made and ignored (SERVING_PERFORMANCE.md
        # 634).
    else:
        topk_ids, topk_weights = weights.route_for_generic_op(topk_ids, topk_weights)
    output = mxfp4_moe(dispatch_output.hidden_states, topk_weights, topk_ids, weights)
    if lane_finish is not None:
        output = output + lane_finish()
    return StandardCombineInput(hidden_states=output)


# Keep the routed-expert block opaque to an enclosing capture.  Two reasons, and
# the second one forced it: the block already owns its own compiled program
# (``_compiled_mxfp4_moe`` / ``_compiled_prepared_moe``), so re-tracing it inside
# the decoder-layer graph only duplicates work; and Dynamo's ``_wrap`` raises
# ``IndexError`` while wrapping the dispatch tuple this entry point unpacks,
# which aborts the entire layer trace (observed on ``gaudi-host``).  Marking
# the entry point ``disable`` makes Dynamo take a graph break and call it as
# plain Python, and the nested program still compiles - verified on the host
# with a probe that runs exactly this nesting.
hpu_mxfp4_moe_apply = torch._dynamo.disable(
    hpu_mxfp4_moe_apply, reason="HPU MXFP4 MoE owns its compiled program"
)


def _destination(weight: torch.Tensor, blocks: int, stream: int):
    """A view of ``weight``'s storage shaped as the prepared plane, or ``None`` when it does not fit.

    The prepared form is ``int16`` at four 4-bit values per word and the packed form is ``uint8`` at two per byte, so the
    prepared plane needs exactly half the parameter's *length* (§230) - not the same length in another dtype, which is what
    an earlier version of this check assumed and why the in-place path never ran (§227, §228).
    """
    experts = int(weight.shape[0])
    need = experts * blocks * stream
    available = weight.numel() // weight.element_size()   # int16 elements in the same bytes
    if need > available:
        return None
    return weight.view(torch.int16).reshape(-1)[:need].reshape(experts, blocks, stream)
