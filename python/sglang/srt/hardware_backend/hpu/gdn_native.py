"""The native Gaudi GDN decode (``csrc/hpu/flashinfer_gaudi``: ``flashinfer_gaudi::gdn_decode_packed``).

One TPC kernel a layer does the Q/K L2 norm, the grouped-head mapping, the decayed state update and the readout for
every request's slot in place. The op module and its kernel database live in ``SGLANG_HPU_QWEN38_NATIVE_DIR``; Synapse
only finds the kernel when ``GC_KERNEL_PATH`` names that database (it chains to the stock TPC library), so a missing or
mismatched setup fails here instead of as an opaque graph-compile error later.
"""

from __future__ import annotations

import glob
import os

import torch

from sglang.srt.environ import envs

_KERNELS = "libflashinfer_gaudi_kernels.so"
_loaded = False


class GDNNativeUnavailable(RuntimeError):
    pass


def load() -> None:
    global _loaded
    if _loaded:
        return
    directory = envs.SGLANG_HPU_QWEN38_NATIVE_DIR.get()
    if directory is None:
        raise GDNNativeUnavailable("SGLANG_HPU_QWEN38_NATIVE_DIR is not set; it names the built flashinfer_gaudi libraries")
    kernels = os.path.join(directory, _KERNELS)
    if os.environ.get("GC_KERNEL_PATH") != kernels:
        raise GDNNativeUnavailable(
            f"GC_KERNEL_PATH must be {kernels} (set before the Habana bridge loads), got {os.environ.get('GC_KERNEL_PATH')!r}"
        )
    modules = glob.glob(os.path.join(directory, "flashinfer_gaudi_ops*.so"))
    if len(modules) != 1:
        raise GDNNativeUnavailable(f"expected one flashinfer_gaudi_ops module in {directory}, found {modules}")
    torch.ops.load_library(modules[0])
    # csrc/hpu/runtime: the device-address query the Rust step replay binds launches with.
    runtime = glob.glob(os.path.join(directory, "hpu_runtime_pt2*.so"))
    if len(runtime) != 1:
        raise GDNNativeUnavailable(f"expected one hpu_runtime_pt2 module in {directory}, found {runtime}")
    torch.ops.load_library(runtime[0])
    for op in (
        "flashinfer_gaudi_gdn_decode_packed_in_place",
        "flashinfer_gaudi_gdn_state_update_in_place",
        "flashinfer_gaudi_gdn_conv_gate",
        "flashinfer_gaudi_gdn_gated_norm",
    ):
        if not hasattr(torch.ops.custom_op, op):
            raise GDNNativeUnavailable(f"{modules[0]} does not register custom_op::{op}")
    _loaded = True


def decode_in_place(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_pool: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """``mixed_qkv`` [B, (2H + HV) * 128] BF16 after the conv; ``ssm_pool`` the stacked [layers, slots, HV, V, K]
    pool and ``indices`` ``layer * slots + slot`` (int32). Returns [B, HV, 128] and updates those slots in place.

    The schema declares no mutation (see ``csrc/hpu/flashinfer_gaudi/pytorch``): inside a compiled graph the pool is
    passed through instead of copied whole, so nothing in the same graph may read the slots it writes."""
    return torch.ops.custom_op.flashinfer_gaudi_gdn_decode_packed_in_place(ssm_pool, mixed_qkv, decay, beta, indices)


def state_update_in_place(
    key: torch.Tensor,
    delta: torch.Tensor,
    decay: torch.Tensor,
    out: torch.Tensor,
    *,
    ssm_pool: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """``S = decay S + delta key^T`` on the indexed slots of a BF16 stacked [layers, slots, HV, V, K] pool, in place.
    ``key`` [B, HV, K] BF16 (normalized, per value head), ``delta`` and ``out`` [B, HV, V] FP32, ``decay`` [B, HV]
    FP32, ``indices`` ``layer * slots + slot`` (int32). Returns ``out``, copied after the update; the same
    no-mutation contract as ``decode_in_place``."""
    return torch.ops.custom_op.flashinfer_gaudi_gdn_state_update_in_place(ssm_pool, key, delta, decay, indices, out)


def conv_gate(
    qkvz: torch.Tensor,
    conv_pool: torch.Tensor,
    conv_taps: torch.Tensor,
    indices: torch.Tensor,
    ba: torch.Tensor,
    neg_exp_a: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple:
    """The decode front of a GDN layer in one kernel: the conv step (taps ``conv_taps`` [4, W]) with SiLU over the
    first W columns of ``qkvz`` [B, >= W], the shifted window written in place to rows ``indices`` (int32,
    layer * slots + slot) of ``conv_pool`` [layers, slots, 3, W] (the pool itself: a view would reach the kernel as a
    copy), and the gating of ``ba`` [B, 2 HV] (b | a). Returns (mixed_qkv [B, W] BF16, decay
    ``exp(neg_exp_a * softplus(a + dt_bias))`` [B, HV] FP32, beta ``sigmoid(b)`` [B, HV] BF16) - what
    ``decode_in_place`` takes. The same no-mutation contract as ``decode_in_place`` for the conv pool."""
    return torch.ops.custom_op.flashinfer_gaudi_gdn_conv_gate(qkvz, conv_pool, conv_taps, indices, ba, neg_exp_a, dt_bias)


def gated_norm(
    x: torch.Tensor, qkvz: torch.Tensor, weight: torch.Tensor, epsilon: float, z_offset: int, silu_gate: bool
) -> torch.Tensor:
    """The GDN output norm in one kernel: per 128-wide head of ``x`` [B, V], ``rmsnorm(x) * weight * gate(z)`` with
    z the columns of ``qkvz`` from ``z_offset``, gate sigmoid (SiLU with ``silu_gate``), FP32 math, BF16 out."""
    return torch.ops.custom_op.flashinfer_gaudi_gdn_gated_norm(x, qkvz, weight, epsilon, z_offset, silu_gate)
