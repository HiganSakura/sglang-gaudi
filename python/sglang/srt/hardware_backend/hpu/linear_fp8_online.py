"""Per-channel FP8 linears on Gaudi2: FP8 weights with one scale per output channel, FP8 matmuls on the MME.

Two sources of the same weights: BF16 checkpoint weights quantized at load (``HPUOnlineFp8LinearMethod``), or an FP8
checkpoint's weights and scales (``w8a8_fp8``, ``HPUChannelFp8LinearMethod``; e.g. devtools/hpu/qwen4_mlx_to_hf.py
``fp8``). Weights and activations stay in Gaudi2's E4M3 range (240, ``float8_e4m3fnuz``'s maximum; the bridge
mishandles the top binade of ``float8_e4m3fn``); each activation row gets a dynamic scale. The product is
``torch.ops.hpu.fp8_gemm_v2`` with the weight as [out, in] and ``trans_B``. Measured on one card at Qwen3.8's MLP
shape: 1.7x the BF16 matmul at 1, 64 and 2048 rows, half the weight memory. Follows 1Cat's
``HPUFp8OnlineLinearMethod`` (1Cat-vLLM-Gaudi ``vllm_gaudi/ops/hpu_fp8.py``).
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

FP8_MAX = torch.finfo(torch.float8_e4m3fnuz).max


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows with their scales ([rows, 1] FP32)."""
    scale = (x.abs().amax(-1, keepdim=True).float() + 1e-8) / FP8_MAX
    return torch.ops.hpu.cast_to_fp8_v2(x, scale.reciprocal(), False, False, torch.float8_e4m3fn)[0], scale


def _apply(layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    rows = x.reshape(-1, x.shape[-1])
    x_fp8, x_scale = _quantize_rows(rows)
    out = torch.ops.hpu.fp8_gemm_v2(
        A=x_fp8,
        trans_A=False,
        B=layer.weight,
        trans_B=True,
        D=None,
        out_dtype=x.dtype,
        A_scale_inv=x_scale,
        B_scale_inv=layer.weight_scale,
        bias=bias,
        accumulate=False,
    )
    return out.reshape(*x.shape[:-1], out.shape[-1])


def check_fp8_checkpoint(weight: torch.Tensor, scale: torch.Tensor, what: str) -> None:
    """Refuse FP8 checkpoint weights Gaudi2 would misread (a byte of the top binade, |value| >= 256) and scales the
    checkpoint did not fill (created as NaN)."""
    top_binade = (weight.view(torch.uint8) & 0x7F) >= 0x78
    if bool(top_binade.any()):
        raise ValueError(f"{what}: FP8 weights at or above 256, outside Gaudi2's E4M3 range (quantize to +-240)")
    if not bool(torch.isfinite(scale).all()):
        raise ValueError(f"{what}: the checkpoint left weight scales unset or non-finite")


class HPUOnlineFp8LinearMethod(UnquantizedLinearMethod):
    """Creates the BF16 weight like the unquantized method, then replaces it by FP8 with per-channel scales."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight, scale = _quantize_rows(layer.weight.data)
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale.reshape(1, -1), requires_grad=False)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return _apply(layer, x, bias)


class HPUChannelFp8LinearMethod(W8A8Fp8LinearMethod):
    """An FP8 checkpoint's weight [out, in] and per-channel scales [out, 1] (``W8A8Fp8LinearMethod``'s parameters),
    multiplied as the online method does."""

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        layer.weight_scale.data.fill_(float("nan"))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        check_fp8_checkpoint(layer.weight.data, layer.weight_scale.data, type(layer).__name__)
        layer.weight = torch.nn.Parameter(layer.weight.data, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(layer.weight_scale.data.float().reshape(1, -1), requires_grad=False)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return _apply(layer, x, bias)
