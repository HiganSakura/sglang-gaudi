"""Gaudi decode form of the gated-residual hyper-connections (``layers/hyperconnection.py`` GatedResidual): TPC
kernels in ``csrc/hpu/flashinfer_gaudi`` around the mix's two GEMMs (its down projection fused with the next
combine's inject gate, and the up projection; 256 wide for Qwen4, so they stay on the matrix unit):

    hc_combine_norm(R, out, projected_prev, w) -> hyper, normed      (hc_norm(hyper, w) with no combine before)
    projected = normed @ [down; inject]^T
    up = silu(projected[:, :L] / S) @ up_weight^T
    hc_mix(up, normed)                         -> mixed              the sigmoid gate and the stream mean

Up to ``MAX_TOKENS`` tokens (decode); more run the tensor ops.
"""

from __future__ import annotations

import torch

MAX_TOKENS = 64


def load() -> None:
    from sglang.srt.hardware_backend.hpu import gdn_native

    gdn_native.load()
    for op in ("flashinfer_gaudi_hc_combine_norm", "flashinfer_gaudi_hc_norm", "flashinfer_gaudi_hc_mix"):
        if not hasattr(torch.ops.custom_op, op):
            raise RuntimeError(f"the native flashinfer_gaudi module does not register custom_op::{op}; rebuild it")


def norm(hyper: torch.Tensor, weight: torch.Tensor, hidden: int, eps: float) -> torch.Tensor:
    return torch.ops.custom_op.flashinfer_gaudi_hc_norm(hyper, weight, hidden, eps)


def combine_norm(
    residual: torch.Tensor, out: torch.Tensor, projected: torch.Tensor, weight: torch.Tensor, hidden: int, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.custom_op.flashinfer_gaudi_hc_combine_norm(residual, out, projected, weight, hidden, eps)


def mix(up: torch.Tensor, normed: torch.Tensor) -> torch.Tensor:
    return torch.ops.custom_op.flashinfer_gaudi_hc_mix(up, normed)
