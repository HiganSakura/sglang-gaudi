"""Load-time Q/KV and compressor input fusion for DeepSeek-V4.1 on Gaudi.

``wq_a`` and ``wkv`` consume the same activation and each otherwise invokes the
block-quantization helper before its own GEMM.  Fusing the matrices keeps the
original output ordering (Q first, KV second) while allowing one quantization
and one MME launch.  The ratio-2 compressor ``wkv``/``wgate`` pair fuses the
same way.

The join is materialized on the host and uploaded once so a ``torch.cat`` does
not sit in every captured decode graph; the source FP32 bytes are preserved
exactly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu.dsv4.math import quantize_activation


def concatenate_static_weights(*weights: torch.Tensor) -> torch.Tensor:
    """Join immutable matrices without leaving a concat in an HPU graph."""
    if not weights:
        raise ValueError("At least one static weight is required")
    device = weights[0].device
    if any(weight.device != device for weight in weights):
        raise ValueError("Static projection weights must share a device")
    if device.type == "hpu":
        return torch.cat(tuple(weight.cpu() for weight in weights), dim=0).to(device)
    return torch.cat(weights, dim=0)


def fuse_qkv_input_weights(
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    *,
    q_quantized: bool,
    kv_quantized: bool,
) -> torch.Tensor:
    """Return the fused ``[wq_a; wkv]`` BF16 matrix."""
    if (
        q_weight.ndim != 2
        or kv_weight.ndim != 2
        or q_weight.shape[1] != kv_weight.shape[1]
    ):
        raise ValueError("V4.1 QKV fusion requires matching input K dimensions")
    if q_weight.dtype != torch.bfloat16 or kv_weight.dtype != torch.bfloat16:
        raise ValueError("V4.1 QKV fusion requires prepared BF16 input weights")
    if q_quantized != kv_quantized:
        raise ValueError(
            "V4.1 QKV fusion cannot combine mismatched activation contracts"
        )
    return torch.cat((q_weight, kv_weight), dim=0).contiguous()


def project_qkv_input(
    value: torch.Tensor,
    fused_weight: torch.Tensor,
    q_width: int,
    *,
    quantized: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a fused QKV projection into ``(query, kv)``."""
    fused_value = quantize_activation(value) if quantized else value
    projected = F.linear(fused_value, fused_weight)
    return projected[..., :q_width], projected[..., q_width:]


def fuse_compressor_input_weights(
    kv_weight: torch.Tensor,
    gate_weight: torch.Tensor,
) -> torch.Tensor:
    """Return the fused FP32 ``[wkv; wgate]`` compressor matrix."""
    if (
        kv_weight.ndim != 2
        or gate_weight.ndim != 2
        or kv_weight.shape[1] != gate_weight.shape[1]
    ):
        raise ValueError("V4.1 Compressor fusion requires matching input K dimensions")
    if kv_weight.dtype != torch.float32 or gate_weight.dtype != torch.float32:
        raise ValueError("V4.1 ratio-2 Compressor fusion requires FP32 weights")
    return concatenate_static_weights(kv_weight, gate_weight).contiguous()


def project_compressor_input(
    value: torch.Tensor,
    fused_weight: torch.Tensor,
    kv_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a fused compressor projection into ``(kv, score)``."""
    projected = F.linear(value.float(), fused_weight)
    return projected[..., :kv_width], projected[..., kv_width:]
