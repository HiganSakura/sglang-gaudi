"""DeepSeek-V4.1 arithmetic for Gaudi with explicit checkpoint encodings.

Ported from the reference V4.1 Gaudi implementation.  On HPU the fused native
operators are used; the explicit byte codecs remain as the definition of the
checkpoint encodings (and run when no native operator applies).  Algorithms
follow DeepSeek-V4.1-Flash ``inference/model.py`` and ``kernel.py``.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu.dsv4.geometry import HC_MULT, HIDDEN_WIDTH

logger = logging.getLogger(__name__)

NATIVE_KV_CODEC_TOKENS = 8192

_native_ready: bool | None = None
_missing_ops: set[str] = set()


def _ensure_native() -> bool:
    """Load the native extension once; False when it is unavailable."""
    global _native_ready
    if _native_ready is None:
        from sglang.srt.hardware_backend.hpu import native

        try:
            native.load()
            _native_ready = True
        except Exception as error:
            # Every codec below keeps a device-agnostic torch implementation, so
            # a host without the extension still runs; say so once rather than
            # degrading without a trace.
            logger.warning(
                "the native Gaudi DeepSeek-V4.1 extension is unavailable (%s); "
                "the V4.1 codecs fall back to their torch implementations",
                error,
            )
            _native_ready = False
    return _native_ready


def _has_op(name: str) -> bool:
    if not _ensure_native():
        return False
    if hasattr(torch.ops.custom_op, name):
        return True
    if name not in _missing_ops:
        _missing_ops.add(name)
        logger.warning(
            "the native Gaudi DeepSeek-V4.1 extension does not register %s; "
            "the torch codec handles it instead",
            name,
        )
    return False


def _op(name: str):
    from sglang.srt.hardware_backend.hpu import native

    return native.op(name)


def row_mean_square(value: torch.Tensor) -> torch.Tensor:
    return value.square().mean(-1, keepdim=True)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    value = x.float()
    return (value * torch.rsqrt(row_mean_square(value) + eps) * weight.float()).to(
        x.dtype
    )


def final_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float):
    if (
        x.device.type == "hpu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[-1] == HIDDEN_WIDTH
        and x.shape[0] <= 2
        and _has_op("custom_deepseek_v41_attention_norm_bf16_gaudi2")
    ):
        return _op("custom_deepseek_v41_attention_norm_bf16_gaudi2")(
            x.contiguous(), weight, eps
        )
    return rms_norm(x, weight, eps)


def final_collapse_rms_norm(
    residual: torch.Tensor, pre_mix: torch.Tensor, weight: torch.Tensor, eps: float
):
    if (
        residual.device.type == "hpu"
        and residual.dtype == torch.bfloat16
        and residual.ndim == 3
        and residual.shape[1:] == (HC_MULT, HIDDEN_WIDTH)
        and residual.shape[0] <= 2
        and pre_mix.dtype == torch.float32
        and pre_mix.shape == residual.shape[:2]
        and _has_op("custom_deepseek_v41_final_collapse_norm_bf16_gaudi2")
    ):
        return _op("custom_deepseek_v41_final_collapse_norm_bf16_gaudi2")(
            residual.contiguous(), pre_mix.contiguous(), weight, eps
        )
    value = (residual.float() * pre_mix.unsqueeze(-1)).sum(1).to(residual.dtype)
    return final_rms_norm(value, weight, eps)


def _nan_like(value: torch.Tensor) -> torch.Tensor:
    """Float32 NaNs shaped like ``value``, from their bit pattern: a NaN *scalar* is a node the Habana graph compiler
    refuses ("Scalar NaN is not supported in graph mode"), so each one split the compiled step into another recipe."""
    return torch.full_like(value, 0x7FC00000, dtype=torch.int32).view(torch.float32)


def e4m3_decode(code: torch.Tensor) -> torch.Tensor:
    bits = code.to(torch.int32)
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    normal = (1.0 + mantissa.float() / 8.0) * torch.exp2(exponent.float() - 7.0)
    value = torch.where(exponent == 0, mantissa.float() * 2**-9, normal)
    value = torch.where((bits & 127) == 127, _nan_like(value), value)
    return torch.where((bits & 128) != 0, -value, value)


def _negative(value: torch.Tensor) -> torch.Tensor:
    # HPU signbit may lower to a floating comparison, losing negative zero.
    dtype = (
        torch.int16 if value.dtype in (torch.bfloat16, torch.float16) else torch.int32
    )
    return value.contiguous().view(dtype) < 0


def e4m3_encode(value: torch.Tensor) -> torch.Tensor:
    """Finite saturating round-to-nearest-even; preserve the sign of zero."""
    magnitude = value.float().abs().clamp(max=448.0)
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2**-6)))
    mantissa = torch.round(magnitude * torch.exp2(3.0 - exponent)).to(torch.int32)
    normal = ((exponent.to(torch.int32) + 7) << 3) + mantissa - 8
    subnormal = torch.round(magnitude * 512.0).to(torch.int32)
    code = torch.where(magnitude < 2**-6, subnormal, normal).clamp(0, 126)
    code = torch.where(torch.isnan(value), 127, code)
    return (code | (_negative(value).to(torch.int32) << 7)).to(torch.uint8)


def ue8m0_decode(code: torch.Tensor) -> torch.Tensor:
    value = torch.exp2(code.float() - 127.0)
    return torch.where(code == 255, _nan_like(value), value)


def fp4_encode(value: torch.Tensor) -> torch.Tensor:
    magnitude = value.float().abs()
    code = torch.zeros_like(magnitude, dtype=torch.int32)
    for index, boundary in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        upper = magnitude >= boundary if index % 2 else magnitude > boundary
        code = code + upper.to(torch.int32)
    return (code | (_negative(value).to(torch.int32) << 3)).to(torch.uint8)


def fp4_decode(code: torch.Tensor) -> torch.Tensor:
    magnitude = code.to(torch.int32) & 7
    value = torch.where(
        magnitude < 4,
        magnitude.float() * 0.5,
        torch.where(
            magnitude < 6, magnitude.float() - 2.0, magnitude.float() * 2.0 - 8.0
        ),
    )
    return torch.where((code.to(torch.int32) & 8) != 0, -value, value)


def pack_swa(value: torch.Tensor) -> torch.Tensor:
    if (
        value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim >= 2
        and value.shape[0] <= NATIVE_KV_CODEC_TOKENS
        and _has_op("custom_deepseek_v41_swa_pack_bf16_gaudi2")
    ):
        shape = value.shape
        result = _op("custom_deepseek_v41_swa_pack_bf16_gaudi2")(
            value.reshape(-1, shape[-1]).contiguous()
        )
        return result.reshape(*shape[:-1], shape[-1] * 33 // 32)
    return _pack_swa_torch(value)


def _pack_swa_torch(value: torch.Tensor) -> torch.Tensor:
    groups = value.float().unflatten(-1, (-1, 32))
    maximum = groups.abs().amax(-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(maximum / 448.0))
    scale = torch.exp2(exponent)
    packed = e4m3_encode(groups / scale.unsqueeze(-1)).flatten(-2)
    packed = (packed & 127) | (_negative(value).to(torch.uint8) << 7)
    return torch.cat((packed, (exponent + 127).to(torch.uint8)), dim=-1)


def unpack_swa(packed: torch.Tensor, width: int = 512) -> torch.Tensor:
    values = e4m3_decode(packed[..., :width]).unflatten(-1, (-1, 32))
    scales = ue8m0_decode(packed[..., width : width + width // 32])
    return (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def quantize_activation(value: torch.Tensor) -> torch.Tensor:
    if (
        value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and _has_op("custom_deepseek_v41_quant_roundtrip_bf16_gaudi2")
    ):
        shape = value.shape
        operation = (
            _op("custom_deepseek_v41_quant_roundtrip_wide_bf16_gaudi2")
            if shape[0] >= 16
            and _has_op("custom_deepseek_v41_quant_roundtrip_wide_bf16_gaudi2")
            else _op("custom_deepseek_v41_quant_roundtrip_bf16_gaudi2")
        )
        result = operation(value.reshape(-1, shape[-1]).contiguous())
        return result.reshape(shape)
    return unpack_swa(pack_swa(value), value.shape[-1])


def pack_fp4(value: torch.Tensor, group: int = 16) -> torch.Tensor:
    if (
        value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim >= 2
        and value.shape[0] <= NATIVE_KV_CODEC_TOKENS
        and group in (16, 32)
    ):
        op_name = (
            "custom_deepseek_v41_fp4_pack_g16_bf16_gaudi2"
            if group == 16
            else "custom_deepseek_v41_fp4_pack_g32_bf16_gaudi2"
        )
        if _has_op(op_name):
            shape = value.shape
            result = _op(op_name)(value.reshape(-1, shape[-1]).contiguous())
            return result.reshape(*shape[:-1], shape[-1] // 2 + shape[-1] // group)
    return _pack_fp4_torch(value, group)


def _pack_fp4_torch(value: torch.Tensor, group: int = 16) -> torch.Tensor:
    groups = value.float().unflatten(-1, (-1, group))
    maximum = groups.abs().amax(-1)
    if group == 16:
        code = e4m3_encode(maximum.clamp_min(6 * 2**-9) / 6.0)
        scale = e4m3_decode(code)
    else:
        exponent = torch.ceil(torch.log2(maximum.clamp_min(6 * 2**-126) / 6.0))
        code, scale = (exponent + 127).to(torch.uint8), torch.exp2(exponent)
    magnitude = groups.abs()
    codes = torch.zeros_like(groups, dtype=torch.int32)
    for index, boundary in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        threshold = scale.unsqueeze(-1) * boundary
        upper = magnitude >= threshold if index % 2 else magnitude > threshold
        codes = codes + upper.to(torch.int32)
    codes = torch.where(magnitude == 0, 0, codes)
    values = codes.to(torch.uint8).flatten(-2) | (_negative(value).to(torch.uint8) << 3)
    packed = values[..., 0::2] | (values[..., 1::2] << 4)
    return torch.cat((packed, code), dim=-1)


def unpack_fp4(packed: torch.Tensor, width: int = 512, group: int = 16) -> torch.Tensor:
    values = packed[..., : width // 2]
    codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
    values = fp4_decode(codes).unflatten(-1, (-1, group))
    scale_codes = packed[..., width // 2 : width // 2 + width // group]
    scales = e4m3_decode(scale_codes) if group == 16 else ue8m0_decode(scale_codes)
    return (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def fp4_roundtrip(value: torch.Tensor, group: int = 32) -> torch.Tensor:
    """Apply the checkpoint FP4 rounding contract without a packed tensor."""
    if (
        value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim >= 2
        and value.numel() // value.shape[-1] <= 8192
        and group == 32
        and _has_op("custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2")
    ):
        shape = value.shape
        result = _op("custom_deepseek_v41_fp4_roundtrip_g32_bf16_gaudi2")(
            value.reshape(-1, shape[-1]).contiguous()
        )
        return result.reshape(shape)
    return unpack_fp4(pack_fp4(value, group), value.shape[-1], group)


def rotary_table(
    width: int,
    length: int,
    base: float,
    original_length: int = 0,
    factor: float = 16,
    beta_fast: float = 32,
    beta_slow: float = 1,
) -> torch.Tensor:
    """Cos/sin table ``[length, width // 2, 2]`` on CPU (adjacent-pair RoPE)."""
    freq = 1.0 / (
        base ** (torch.arange(0, width, 2, dtype=torch.float32, device="cpu") / width)
    )
    if original_length:

        def corrected(rotations):
            return (
                width
                * math.log(original_length / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low, high = (
            max(math.floor(corrected(beta_fast)), 0),
            min(math.ceil(corrected(beta_slow)), width - 1),
        )
        ramp = (
            (torch.arange(width // 2, device="cpu") - low) / max(high - low, 1e-3)
        ).clamp(0, 1)
        freq = freq / factor * ramp + freq * (1 - ramp)
    angles = torch.outer(torch.arange(length, device="cpu"), freq)
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def apply_rope(
    value: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    inverse: bool = False,
    native_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        value.device.type == "hpu"
        and value.dtype == torch.bfloat16
        and value.ndim in (2, 3)
        and (value.ndim == 2 or 1 <= value.shape[1] <= 128)
        and 1 <= value.shape[0] <= 6
        and 128 <= value.shape[-1] <= 512
        and value.shape[-1] % 128 == 0
        and table.shape[-2:] == (32, 2)
    ):
        op_name = (
            "custom_deepseek_v41_rope_inverse_bf16_gaudi2"
            if inverse
            else "custom_deepseek_v41_rope_bf16_gaudi2"
        )
        if _has_op(op_name):
            # The TPC RoPE kernel consumes [cos0..cos31, sin0..sin31], while the
            # checkpoint/reference table is adjacent-pair interleaved
            # [cos0, sin0, ...]. Build the native layout before the call; a
            # reshaped interleaved table rotates every pair with the wrong
            # phase.  A caller that holds the native-layout bucket passes it: built here, the table is
            # rebuilt whole inside every recipe that rotates, and a 1M-position table made each decode
            # attention recipe reserve 640 MiB of workspace (SERVING_PERFORMANCE.md 432).
            if native_table is None:
                native_table = torch.cat((table[..., 0], table[..., 1]), -1).contiguous()
            shaped = value.reshape(value.shape[0], -1, value.shape[-1]).contiguous()
            return _op(op_name)(
                shaped, positions.to(torch.int32).contiguous(), native_table
            ).reshape(value.shape)
    return _apply_rope_torch(value, positions, table, inverse)


def _apply_rope_torch(
    value: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    width = table.shape[-2] * 2
    pairs = value[..., -width:].float().unflatten(-1, (-1, 2))
    phase = table.index_select(0, positions.long())
    if value.ndim == 3:
        phase = phase.unsqueeze(1)
    real, imag = pairs[..., 0], pairs[..., 1]
    cosine, sine = phase[..., 0], phase[..., 1]
    if inverse:
        sine = -sine
    rotated = torch.stack(
        (real * cosine - imag * sine, real * sine + imag * cosine), -1
    )
    return torch.cat((value[..., :-width], rotated.flatten(-2).to(value.dtype)), dim=-1)


def hc_pre(
    residual: torch.Tensor,
    previous_pre: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    eps: float = 1e-20,
    hc_eps: float = 1e-6,
    iterations: int = 20,
    packed_fn: torch.Tensor = None,
    *,
    prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hyper-connections previous-sublayer mixing contract.

    ``previous_pre`` is the mixing weight the previous sublayer's ``hc_pre``
    produced (the fused reference contract). ``None`` collapses the residual
    with the weights this call computes instead, which is the model-level
    ``hc_pre``: it mixes and collapses in one step.
    """
    copies = residual.shape[1]
    flat_bf16 = residual.flatten(1)
    if (
        packed_fn is not None
        and flat_bf16.device.type == "hpu"
        and flat_bf16.dtype == torch.bfloat16
        and 1 <= flat_bf16.shape[0] <= 2048
        and flat_bf16.shape[-1] == 20480
        and packed_fn.shape == (24, 20480)
        and _has_op("custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2")
    ):
        control = _op("custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2")(
            flat_bf16.contiguous(), packed_fn, eps
        )
        projection, rrms = control[:, :24], control[:, 24:]
    else:
        flat = flat_bf16.float()
        if (
            flat.device.type == "hpu"
            and flat.shape[1] == 20480
            and flat.shape[0] == 1
            and fn.shape == (24, 20480)
            and _has_op("custom_deepseek_v41_control_gemv_f32_gaudi2")
        ):
            projection = _op("custom_deepseek_v41_control_gemv_f32_gaudi2")(flat, fn)
        else:
            projection = F.linear(flat, fn)
        rrms = torch.rsqrt(row_mean_square(flat) + eps)
    if (
        residual.device.type == "hpu"
        and iterations == 20
        and hc_eps == 1e-6
        and copies == 4
        and projection.ndim == 2
        and projection.shape[-1] == 24
        and projection.shape[0] <= 2048
        and _has_op("custom_deepseek_v41_mhc_gates_f32_gaudi2")
    ):
        gates = _op("custom_deepseek_v41_mhc_gates_f32_gaudi2")(
            projection.contiguous(),
            rrms.contiguous(),
            scale.contiguous(),
            base.contiguous(),
        )
        pre, post = gates[:, :copies], gates[:, copies : 2 * copies]
        comb = gates[:, 2 * copies :].reshape(-1, copies, copies)
    else:
        mixes = projection * rrms
        pre = torch.sigmoid(mixes[:, :copies] * scale[0] + base[:copies]) + hc_eps
        post = (
            torch.sigmoid(
                mixes[:, copies : 2 * copies] * scale[1] + base[copies : 2 * copies]
            )
            * 2.0
        )
        comb = mixes[:, 2 * copies :].reshape(-1, copies, copies) * scale[2]
        comb = (
            torch.softmax(comb + base[2 * copies :].reshape(1, copies, copies), -1)
            + hc_eps
        )
        if (
            residual.device.type == "hpu"
            and iterations == 20
            and hc_eps == 1e-6
            and copies == 4
            and _has_op("custom_deepseek_v4_sinkhorn4_gaudi2")
        ):
            comb = _op("custom_deepseek_v4_sinkhorn4_gaudi2")(comb.contiguous())
        else:
            comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
            for _ in range(iterations - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
                comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    if previous_pre is None:
        previous_pre = pre
    if (
        prefill
        and residual.device.type == "hpu"
        and residual.dtype == torch.bfloat16
        and residual.shape[1:] == (HC_MULT, HIDDEN_WIDTH)
        and 1 <= residual.shape[0] <= NATIVE_KV_CODEC_TOKENS
        and _has_op("custom_deepseek_v41_prefill_mhc_collapse_gaudi2")
    ):
        collapsed = _op("custom_deepseek_v41_prefill_mhc_collapse_gaudi2")(
            residual.contiguous(), previous_pre.contiguous()
        )
    else:
        collapsed = (
            (residual.float() * previous_pre.unsqueeze(-1)).sum(1).to(residual.dtype)
        )
    return collapsed, pre, post, comb


def hc_post(
    value: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    mixed = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
    return (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed).to(value.dtype)


def prefill_hc_input(
    residual: torch.Tensor,
    previous_pre: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    hc_eps: float,
    iterations: int,
    packed_fn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    value, pre, post, comb = hc_pre(
        residual,
        previous_pre,
        fn,
        scale,
        base,
        eps,
        hc_eps,
        iterations,
        packed_fn=packed_fn,
        prefill=True,
    )
    return value, pre, post, comb, rms_norm(value, norm, eps)


def engram_update(
    residual: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    active_mask: torch.Tensor,
    eps: float = 1e-20,
) -> torch.Tensor:
    copies, width = residual.shape[1:]
    key = kv[:, : copies * width].float().reshape(-1, copies, width)
    value, h = kv[:, copies * width :].float(), residual.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * (q_weight.float() * k_weight.float()) * key).sum(-1) * rstd * width**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    gate = gate.masked_fill(~active_mask.unsqueeze(-1), 0)
    return (h + gate.unsqueeze(-1) * value.unsqueeze(1)).to(residual.dtype)
