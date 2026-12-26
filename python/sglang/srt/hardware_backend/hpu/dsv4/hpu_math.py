"""DSV4 math with op dispatch, in the shape 1Cat uses.

This is the layer that **calls** the ops in :mod:`native_ops` rather than reimplementing them.
Until this module existed, none of the sixty-five op shims had a caller in this tree, so each
was tested against a reference but never exercised through the API a model would use.

Every function follows 1Cat's own shape: dispatch to the fused op when the environment flag is
on and the shape qualifies, otherwise run the unfused path.  **The unfused path is the
specification** — it is what the op must agree with — so the two are deliberately written
differently here: the fallback is the plain-torch statement and the op is a single call.

Two of the dispatches are load-bearing rather than merely faster:

- ``final_collapse_rms_norm`` and ``prefill_hc_input`` narrow to BF16 between the collapse and
  the norm.  Doing the composition in higher precision is a different computation, not a
  tighter one.
- ``apply_rope`` has an ``inverse`` flag whose only effect is the sign of the sine term.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from sglang.srt.hardware_backend.hpu.dsv4 import native_ops as N

_SWA_GROUP = 32


def _enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).lower() in ("1", "true", "yes")


def _has(op: str) -> bool:
    return hasattr(torch.ops.custom_op, op)


def e4m3_decode(code: torch.Tensor) -> torch.Tensor:
    """Decode E4M3 bytes to FP32 (``1.mmm`` exponent form, three mantissa bits)."""
    return N._e4m3_decode(code)


def e4m3_encode(value: torch.Tensor) -> torch.Tensor:
    """Encode to E4M3 with saturation at 448, rounding to nearest even."""
    return N._e4m3_encode(value)


def ue8m0_decode(code: torch.Tensor) -> torch.Tensor:
    """An E8M0 byte is ``2**(code - 127)``; code 255 is a defined NaN, not ``2**128``."""
    return N._ue8m0_decode(code)


def row_mean_square(value: torch.Tensor, *, request_batch: bool = False) -> torch.Tensor:
    """Mean of squares over the last axis, in FP32."""
    squares = value.float().pow(2)
    if request_batch:
        return squares.mean(-1, keepdim=True)
    return squares.mean(-1, keepdim=True)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """Generic RMSNorm; the narrow happens once, at the end."""
    scale = torch.rsqrt(row_mean_square(x) + eps)
    return (x.float() * scale * weight.float()).to(x.dtype)


# --- Shape predicates ---------------------------------------------------------
#
# The guards below decide whether a fused kernel is VALID, not whether it is faster, so they
# are worth testing directly.  As written inline they could only be exercised on HPU, because
# each one also checks `device.type`.  Factoring the shape part out makes the decision testable
# on CPU while leaving the device check where it belongs.
#
# Each takes plain shapes rather than tensors for the same reason: a predicate about shapes
# should not need storage.


def _tail_norm_predicate(dtype, ndim, width, rows) -> bool:
    """1Cat's B1/B2 decoder-tail condition: width 5120 and at most two rows."""
    return dtype == torch.bfloat16 and ndim == 2 and width == 5120 and rows <= 2


def _collapse_norm_predicate(residual_dtype, residual_shape, pre_mix_dtype, pre_mix_shape) -> bool:
    """Four 5120-wide streams, at most two rows, FP32 weights matching the stream count."""
    return (
        residual_dtype == torch.bfloat16
        and len(residual_shape) == 3
        and tuple(residual_shape[1:]) == (4, 5120)
        and residual_shape[0] <= 2
        and pre_mix_dtype == torch.float32
        and tuple(pre_mix_shape) == tuple(residual_shape[:2])
    )


def _kv_codec_predicate(dtype, ndim, rows, limit: int = 8192) -> bool:
    """The KV codecs operate on at most 8192 token rows."""
    return dtype == torch.bfloat16 and ndim >= 2 and rows <= limit


def _mhc_collapse_predicate(dtype, shape, tokens: int = 8192) -> bool:
    return dtype == torch.bfloat16 and tuple(shape[1:]) == (4, 5120) and 1 <= shape[0] <= tokens


def _mhc_gates_predicate(iterations, hc_eps, copies, ndim, width, rows) -> bool:
    """The fused gate path is specialised to 20 iterations, eps 1e-6 and four copies."""
    return (
        iterations == 20
        and hc_eps == 1e-6
        and copies == 4
        and ndim == 2
        and width == 4 * 6
        and rows <= 2048
    )


def final_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """Row norm used at the decoder tail, dispatching to the low-launch-cost kernel.

    1Cat's version prefers ``attention_norm_bf16`` for the B1/B2 decode shapes because the
    kernel is cheaper there, and falls back to the batch-generic norm at B32.  The split is an
    internal shape choice under one request-slot contract, so it is reproduced as-is.
    """
    fused = _has("custom_deepseek_v41_attention_norm_bf16_gaudi2")
    if (
        _enabled("VLLM_HPU_DSV41_FUSED_NORM")
        and fused
        and x.device.type == "hpu"
        and _tail_norm_predicate(x.dtype, x.ndim, x.shape[-1], x.shape[0])
    ):
        return torch.ops.custom_op.custom_deepseek_v41_attention_norm_bf16_gaudi2(
            x.contiguous(), weight, eps
        )
    return rms_norm(x, weight, eps)


def final_collapse_rms_norm(
    residual: torch.Tensor, pre_mix: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20
) -> torch.Tensor:
    """Collapse four streams, narrow, then norm — the decoder tail.

    The narrow between the two steps is part of the contract: composing in FP32 would be a
    different computation, so the fallback states it explicitly rather than leaving it implicit.
    """
    if (
        _enabled("VLLM_HPU_DSV41_FUSED_NORM")
        and _has("custom_deepseek_v41_final_collapse_norm_bf16_gaudi2")
        and residual.device.type == "hpu"
        and _collapse_norm_predicate(
            residual.dtype, residual.shape, pre_mix.dtype, pre_mix.shape
        )
    ):
        return torch.ops.custom_op.custom_deepseek_v41_final_collapse_norm_bf16_gaudi2(
            residual.contiguous(), pre_mix.contiguous(), weight, eps
        )
    value = (residual.float() * pre_mix.unsqueeze(-1)).sum(1).to(residual.dtype)
    return final_rms_norm(value, weight, eps)


def pack_swa(value: torch.Tensor) -> torch.Tensor:
    """Pack to the SWA codec: E4M3 payload plus one E8M0 scale per 32 elements."""
    if (
        _enabled("VLLM_HPU_DSV41_NATIVE_KV_PACK")
        and _has("custom_deepseek_v41_swa_pack_bf16_gaudi2")
        and value.device.type == "hpu"
        and _kv_codec_predicate(value.dtype, value.ndim, value.shape[0])
    ):
        shape = value.shape
        result = torch.ops.custom_op.custom_deepseek_v41_swa_pack_bf16_gaudi2(
            value.reshape(-1, shape[-1]).contiguous()
        )
        return result.reshape(*shape[:-1], shape[-1] + shape[-1] // _SWA_GROUP)
    return N._pack_swa(value)


def unpack_swa(packed: torch.Tensor, width: int = 512) -> torch.Tensor:
    """Inverse of :func:`pack_swa` over the original row width."""
    return N._unpack_swa(packed, width)


def pack_fp4(value: torch.Tensor, group: int = 16) -> torch.Tensor:
    """Pack to MXFP4 at the given group size."""
    name = f"custom_deepseek_v41_fp4_pack_g{group}_bf16_gaudi2"
    if (
        _enabled("VLLM_HPU_DSV41_NATIVE_KV_PACK")
        and _has(name)
        and value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim >= 2
        and value.shape[0] <= 8192
    ):
        shape = value.shape
        result = getattr(torch.ops.custom_op, name)(value.reshape(-1, shape[-1]).contiguous())
        return result.reshape(*shape[:-1], shape[-1] // 2 + shape[-1] // group)
    return N._pack_fp4(value, group)


def unpack_fp4(packed: torch.Tensor, width: int = 512, group: int = 16) -> torch.Tensor:
    """Inverse of :func:`pack_fp4`."""
    return N._unpack_fp4(packed, width, group)


def fp4_roundtrip(value: torch.Tensor, group: int = 32) -> torch.Tensor:
    """What the codec costs, without materialising the packed form."""
    if (
        _enabled("VLLM_HPU_DSV41_NATIVE_KV_PACK")
        and group == 32
        and _has("custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2")
        and value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim >= 2
        and value.numel() // value.shape[-1] <= 8192
    ):
        shape = value.shape
        result = torch.ops.custom_op.custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2(
            value.reshape(-1, shape[-1]).contiguous()
        )
        return result.reshape(shape)
    return unpack_fp4(pack_fp4(value, group), value.shape[-1], group)


def apply_rope(
    value: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Rotary embedding; ``inverse`` flips only the sign of the sine term.

    The table is ``[rows, 2 * pairs]`` interleaved cos/sin, matching the op's ``phase``
    argument so both entry points agree on the form.
    """
    name = (
        "custom_deepseek_v41_rope_inverse_bf16_gaudi2"
        if inverse
        else "custom_deepseek_v41_rope_bf16_gaudi2"
    )
    if (
        _enabled("VLLM_HPU_DSV41_NATIVE_ROPE")
        and _has(name)
        and value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and positions.dtype == torch.int32
    ):
        return getattr(torch.ops.custom_op, name)(
            value.contiguous(), positions.contiguous(), table
        )
    return N._rope_bf16(value, positions, table, inverse=inverse)


def quantize_activation(value: torch.Tensor) -> torch.Tensor:
    """Round-trip a BF16 activation through the KV codec.

    **The name is misleading and the fallback is the specification:**
    ``unpack_swa(pack_swa(value), value.shape[-1])``.  This is the SWA codec round trip — E4M3
    payload with a per-32 E8M0 scale — not a floating-point quantiser.  An earlier version of
    this function used a dynamic per-row FP8 quantiser, which is a different computation and
    would have reported a different error magnitude while looking plausible.

    The wide variant is chosen when ``VLLM_HPU_DSV41_PREFILL_VECTOR_QUANT`` is set and the token
    row count reaches 16; it serves the two B16 lanes of the B32 pipeline.  Counting rows rather
    than treating heads as extra requests is deliberate, and an earlier version of this guard
    used a threshold of two, which was an invention.
    """
    shape = value.shape
    name = (
        "custom_deepseek_v41_quant_roundtrip_wide_bf16_gaudi2"
        if _enabled("VLLM_HPU_DSV41_PREFILL_VECTOR_QUANT", "0") and shape[0] >= 16
        else "custom_deepseek_v41_quant_roundtrip_bf16_gaudi2"
    )
    if (
        _enabled("VLLM_HPU_DSV41_QUANT_ROUNDTRIP")
        and _has(name)
        and value.device.type == "hpu"
        and value.dtype == torch.bfloat16
    ):
        result = getattr(torch.ops.custom_op, name)(
            value.reshape(-1, shape[-1]).contiguous()
        )
        return result.reshape(shape)
    return unpack_swa(pack_swa(value), shape[-1])


def hc_pre(
    residual: torch.Tensor,
    previous_pre: torch.Tensor,
    fn: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    base: torch.Tensor | None = None,
    norm=None,
    eps: float = 1e-20,
    hc_eps: float = 1e-6,
    iterations: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mHC pre-mix: collapse, project, and build the gate trio.

    Only the collapse has a shim here; the projection and Sinkhorn gates need ``fn`` and the
    ``scale``/``base`` tensors, which the caller supplies.  When ``fn`` is absent this returns
    the collapse and ``None`` gates rather than inventing them.
    """
    if (
        _enabled("VLLM_HPU_DSV41_PREFILL_MHC_PRE")
        and _has("custom_deepseek_v41_prefill_mhc_collapse_gaudi2")
        and residual.device.type == "hpu"
        and _mhc_collapse_predicate(residual.dtype, residual.shape)
    ):
        collapsed = torch.ops.custom_op.custom_deepseek_v41_prefill_mhc_collapse_gaudi2(
            residual.contiguous(), previous_pre.contiguous()
        )
    else:
        collapsed = (residual.float() * previous_pre.unsqueeze(-1)).sum(1).to(residual.dtype)
    if fn is None or scale is None or base is None:
        # Fail here rather than returning None gates.  A caller that received None would
        # unpack it and fail at the first use, far from the cause; and a caller that did not
        # inspect it could silently lose the mix.  This module cannot compute the gates
        # without the projection weights, so the honest answer is to say so.
        raise ValueError(
            "hc_pre needs fn, scale and base to build the gates; without them only the "
            "collapse is computable and returning None gates would defer the failure"
        )
    projection = torch.nn.functional.linear(collapsed.reshape(collapsed.shape[0], -1).float(), fn)
    rrms = torch.rsqrt(
        projection.float().pow(2).mean(-1, keepdim=True).reshape(-1, 1) + eps
    )
    copies, width = 4, 24
    if (
        _enabled("VLLM_HPU_DSV41_MHC_GATES_FUSED")
        and _has("custom_deepseek_v41_mhc_gates_f32_gaudi2")
        and _mhc_gates_predicate(
            iterations, hc_eps, copies, projection.ndim, projection.shape[-1], projection.shape[0]
        )
    ):
        gates = torch.ops.custom_op.custom_deepseek_v41_mhc_gates_f32_gaudi2(
            projection.contiguous(), rrms.contiguous(), scale.contiguous(), base.contiguous()
        )
        pre, post = gates[:, :copies], gates[:, copies : 2 * copies]
        comb = gates[:, 2 * copies :].reshape(-1, copies, copies)
        return collapsed, pre, post, comb
    mixes = projection * rrms
    pre = torch.sigmoid(mixes[:, :copies] * scale[0] + base[:copies]) + hc_eps
    post = torch.sigmoid(mixes[:, copies : 2 * copies] * scale[1] + base[copies : 2 * copies]) * 2.0
    comb = torch.softmax(
        mixes[:, 2 * copies :].reshape(-1, copies, copies) * scale[2]
        + base[2 * copies :].reshape(1, copies, copies),
        -1,
    ) + hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    return collapsed, pre, post, comb


def hc_post(
    value: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    """Re-expand the collapsed stream: ``value * post + sum(comb * residual)``.

    The shapes are fixed by the expression's broadcasting: ``comb`` is ``[B, S, 1]``, ``value``
    is ``[B, W]`` and ``post`` is ``[B, 1]``.
    """
    if (
        _enabled("VLLM_HPU_DSV41_PREFILL_MHC_POST")
        and _has("custom_deepseek_v41_prefill_mhc_post_gaudi2")
        and value.device.type == "hpu"
        and residual.dtype == torch.bfloat16
        and residual.shape[1:] == (4, 5120)
    ):
        return torch.ops.custom_op.custom_deepseek_v41_prefill_mhc_post_gaudi2(
            value.contiguous(), residual.contiguous(), post.contiguous(), comb.contiguous()
        )
    mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
    return (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed).to(value.dtype)
