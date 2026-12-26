# SPDX-License-Identifier: Apache-2.0
"""Online FP8 linears on Gaudi2 for ``--quantization fp8``: the BF16 checkpoint weight quantized at load to E4M3 with
one scale per output channel (Gaudi2's range, max 240), a dynamic scale per activation row, ``fp8_gemm_v2`` on the
MME. The SRT method (``srt/hardware_backend/hpu/linear_fp8_online.py``) does the math; this adapts it to the
diffusion runtime's linear layers, whose CUDA FP8 path (Triton / CUTLASS kernels) has no Gaudi build.
"""

from __future__ import annotations

import torch

from sglang.multimodal_gen.runtime.layers.linear import LinearMethodBase, UnquantizedLinearMethod
from sglang.srt.hardware_backend.hpu.linear_fp8_online import HPUOnlineFp8LinearMethod as _SrtMethod


class HPUOnlineFp8LinearMethod(LinearMethodBase):
    """BF16 weights created and loaded as unquantized, then replaced by ``weight`` [out, in] E4M3 and
    ``weight_scale`` [1, out] FP32."""

    def __init__(self) -> None:
        self._math = _SrtMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        UnquantizedLinearMethod().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._math.process_weights_after_loading(layer)

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._math.apply(layer, x, bias)
