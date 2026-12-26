"""Gaudi2 (HPU) fused operators, lowered by the Triton TPC backend.

This group holds the DeepSeek-V4.1-Flash operators that the Triton Gaudi2
backend (``3rdparty/triton-gaudi``) can already lower end to end.  Each op is a
:class:`~sglang.kernels.fused_op.BaseFusedOp` with

* ``forward_triton`` -- the real path, gated to
  :data:`~sglang.kernels.spec.CapabilityRequirement.HPU`, launching the
  ``@triton.jit`` kernels in :mod:`sglang.kernels.ops.hpu.triton_kernels`; and
* ``forward_native`` -- a pure-``torch`` reference with the *same* arithmetic,
  which is what makes these ops testable on a CPU box and is the fallback on
  every non-Gaudi platform.

The reference is deliberately bit-faithful about the two things that surprise:
the residual add rounds through BF16 *before* the norm reads it, and the
quantised activation is computed from an already-BF16-rounded value, not from
the FP32 product.  Those are model semantics, not implementation artefacts.

Validation runs before the backend import in every ``forward_triton``, so a
caller shape error surfaces as a domain ``ValueError`` rather than as an
``ImportError`` on a box with no Triton build.

Ops that need backend lowerings which do not exist yet -- MXFP4 weight decode
and dot, MME matmul, paged sparse-MLA/CSA2 attention, the hyper-connection
Sinkhorn block, the Q16 reader -- are **not** here.  See
``srt/hardware_backend/hpu/dsv4/ARCHIVE.md`` for the op-by-op gap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

from sglang.kernels.fused_op import BaseFusedOp, register_fused_op
from sglang.kernels.ops.hpu.blocks import cdiv
from sglang.kernels.spec import (
    CapabilityRequirement,
    FormatSignature,
    KernelBackend,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "add",
    "dynamic_quant_fp8",
    "fused_add_rms_norm",
    "prepare_gaudi_triton_environment",
    "quant_roundtrip",
    "rms_norm",
    "silu_and_mul",
    "silu_and_mul_clamp",
    "silu_and_mul_dynamic_quant_fp8",
]

#: The Triton Gaudi2 backend only ever runs on Habana Gaudi.
_HPU_TRITON = frozenset({CapabilityRequirement.HPU})
#: The Gaudi kernel first, torch reference otherwise.  Listing ``TORCH`` is
#: unnecessary (it is the terminal fallback) but keeps ``priority`` readable.
_TRITON_THEN_TORCH = (KernelBackend.TRITON, KernelBackend.TORCH)

_BF16 = ("bfloat16",)

_prepared = False


def prepare_gaudi_triton_environment() -> None:
    """Idempotently register the Triton Gaudi perf library with the runtime.

    Synapse reads ``GC_KERNEL_PATH`` when the graph compiler initialises, so
    this must run before the first HPU allocation.  The HPU backend calls it
    during setup; the lazy call inside ``forward_triton`` is a safety net for
    standalone use.
    """
    global _prepared
    if _prepared:
        return
    try:
        from triton.backends.gaudi import prepare_environment
    except ImportError as exc:  # triton absent, or a CUDA/ROCm-only triton build
        raise RuntimeError(
            "the Triton Gaudi2 backend is not installed; build and install Triton "
            "from the Gaudi Triton fork (not included) (vendored at 3rdparty/triton-gaudi). "
            "See srt/hardware_backend/hpu/dsv4/ARCHIVE.md."
        ) from exc
    prepare_environment()
    _prepared = True


def _as_2d_contiguous(name: str, value: torch.Tensor) -> torch.Tensor:
    """Validate rank and return a contiguous tensor.

    A Gaudi TPC kernel addresses its operands through a flat index space, so a
    non-contiguous view would be read with the wrong strides rather than
    silently degrading.
    """
    if value.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(value.shape)}")
    return value.contiguous()


def _row_launch(kernel, rows: int, columns: int, *args, block: int) -> None:
    """Launch a one-program-per-row Gaudi row kernel."""
    prepare_gaudi_triton_environment()
    kernel[(rows,)](*args, N_COLS=columns, BLOCK_SIZE=block)


def _split_gate_up(name: str, value: torch.Tensor):
    """Split a ``[gate | up]`` row, rejecting an odd width.

    Shared by the torch reference and the Triton path so the two cannot drift
    on what the op accepts.
    """
    if value.shape[-1] % 2:
        raise ValueError(
            f"{name} must hold [gate|up] concatenated, got width {value.shape[-1]}"
        )
    return value.float().chunk(2, dim=-1)


def _paired_width(name: str, value: torch.Tensor) -> Tuple[int, int]:
    """``(rows, output_width)`` for a ``[gate | up]`` row tensor."""
    rows, total = value.shape
    if total % 2:
        raise ValueError(f"{name} must hold [gate|up] concatenated, got width {total}")
    return rows, total // 2


class _FusedAddRmsNormOp(BaseFusedOp):
    """BF16 residual add + RMSNorm, producing the residual and the norm."""

    op = "hpu.fused_add_rms_norm"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="residual add + RMSNorm, BF16 in and out",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC residual-add RMSNorm (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    @staticmethod
    def _validate(hidden, residual, weight) -> Tuple[int, int]:
        if hidden.shape != residual.shape:
            raise ValueError(
                f"fused_add_rms_norm expects matching hidden/residual shapes, got "
                f"{tuple(hidden.shape)} and {tuple(residual.shape)}"
            )
        n_cols = hidden.shape[-1]
        if weight.numel() != n_cols:
            raise ValueError(
                f"fused_add_rms_norm weight has {weight.numel()} elements for "
                f"n_cols={n_cols}"
            )
        return hidden.shape[0], n_cols

    def forward_native(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ):
        import torch

        self._validate(hidden, residual, weight)
        n_cols = hidden.shape[-1]
        summed = (hidden.float() + residual.float()).to(torch.bfloat16)
        summed_f32 = summed.float()
        variance = summed_f32.pow(2).sum(-1, keepdim=True) / n_cols
        rrms = torch.rsqrt(variance + eps)
        normalized = summed_f32 * rrms * weight.float()
        return normalized.to(torch.bfloat16), summed

    def forward_triton(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ):
        import torch

        from sglang.kernels.ops.hpu.blocks import MAX_RMS_NORM_BLOCK, row_block_size

        rows, n_cols = self._validate(hidden, residual, weight)
        block = row_block_size(n_cols, limit=MAX_RMS_NORM_BLOCK)
        hidden = _as_2d_contiguous("hidden", hidden)
        residual = _as_2d_contiguous("residual", residual)
        weight = weight.contiguous()

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_fused_add_rms_norm_bf16

        output = torch.empty_like(hidden)
        residual_output = torch.empty_like(hidden)
        _row_launch(
            gaudi_fused_add_rms_norm_bf16,
            rows,
            n_cols,
            hidden,
            residual,
            weight,
            output,
            residual_output,
            float(eps),
            block=block,
        )
        return output, residual_output


class _RmsNormOp(BaseFusedOp):
    """Plain BF16 RMSNorm over a single tensor, with no residual add."""

    op = "hpu.rms_norm"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="BF16 RMSNorm over one tensor plus a weight",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC RMSNorm (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    @staticmethod
    def _validate(value, weight, eps) -> tuple[int, int]:
        if value.ndim != 2:
            raise ValueError(
                f"rms_norm input must be 2-D, got shape {tuple(value.shape)}"
            )
        n_cols = value.shape[-1]
        if weight.numel() != n_cols:
            raise ValueError(
                f"rms_norm weight has {weight.numel()} elements for n_cols={n_cols}"
            )
        return value.shape[0], n_cols

    def forward_native(self, value: torch.Tensor, weight: torch.Tensor, eps: float):
        import torch

        self._validate(value, weight, eps)
        widened = value.float()
        variance = widened.pow(2).mean(-1, keepdim=True)
        normalized = widened * torch.rsqrt(variance + eps)
        return (normalized * weight.float()).to(value.dtype)

    def forward_triton(self, value: torch.Tensor, weight: torch.Tensor, eps: float):
        import torch

        from sglang.kernels.ops.hpu.blocks import MAX_RMS_NORM_BLOCK, row_block_size

        rows, n_cols = self._validate(value, weight, eps)
        block = row_block_size(n_cols, limit=MAX_RMS_NORM_BLOCK)
        value = _as_2d_contiguous("value", value)
        weight = weight.contiguous()

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_rms_norm_bf16

        output = torch.empty_like(value)
        _row_launch(
            gaudi_rms_norm_bf16,
            rows,
            n_cols,
            value,
            weight,
            output,
            float(eps),
            block=block,
        )
        return output


class _DynamicQuantFp8Op(BaseFusedOp):
    """Row-wise BF16 -> E4M3 dynamic quantisation with a per-row FP32 scale."""

    op = "hpu.dynamic_quant_fp8"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="BF16 rows -> E4M3 (bias-7) plus an FP32 per-row scale",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC row dynamic quant (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    #: Gaudi2's bias-7 E4M3 ceiling; part of the encoding, not a tunable.
    FP8_MAX = 240.0
    #: Epsilon added to the row max before the division.
    SCALE_EPSILON = 1.0e-8

    def forward_native(self, value: torch.Tensor):
        import torch

        values = value.float()
        maximum = values.abs().amax(dim=-1, keepdim=True)
        scale = (maximum + self.SCALE_EPSILON) / self.FP8_MAX
        quantized = (values / scale).to(torch.float8_e4m3fn)
        return quantized, scale.squeeze(-1)

    def forward_triton(self, value: torch.Tensor):
        import torch

        from sglang.kernels.ops.hpu.blocks import row_block_size

        rows, n_cols = value.shape
        block = row_block_size(n_cols)
        value = _as_2d_contiguous("value", value)

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_dynamic_quant_bf16_fp8

        quantized = torch.empty(
            (rows, n_cols), dtype=torch.float8_e4m3fn, device=value.device
        )
        scale = torch.empty((rows,), dtype=torch.float32, device=value.device)
        _row_launch(
            gaudi_dynamic_quant_bf16_fp8,
            rows,
            n_cols,
            value,
            quantized,
            scale,
            block=block,
        )
        return quantized, scale


class _SiluAndMulOp(BaseFusedOp):
    """``silu(gate) * up`` over a row holding ``[gate | up]`` concatenated."""

    op = "hpu.silu_and_mul"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="silu(gate) * up, BF16, gate and up concatenated per row",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC SiLU-and-mul (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    #: Column chunk the chunked kernel walks; a TPC vector multiple.
    CHUNK = 128

    def forward_native(self, value: torch.Tensor):
        import torch

        gate, up = _split_gate_up("silu_and_mul", value)
        return (gate * torch.sigmoid(gate) * up).to(value.dtype)

    def forward_triton(self, value: torch.Tensor):
        import torch

        rows, n_cols = _paired_width("silu_and_mul", value)
        value = _as_2d_contiguous("value", value)

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_silu_and_mul_bf16

        output = torch.empty((rows, n_cols), dtype=value.dtype, device=value.device)
        prepare_gaudi_triton_environment()
        gaudi_silu_and_mul_bf16[(cdiv(n_cols, self.CHUNK), rows)](
            value, output, N_COLS=n_cols, BLOCK_SIZE=self.CHUNK
        )
        return output


class _SiluAndMulDynamicQuantFp8Op(BaseFusedOp):
    """``silu(gate) * up`` with a BF16 round trip, then row-wise E4M3 quant."""

    op = "hpu.silu_and_mul_dynamic_quant_fp8"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="silu(gate)*up -> BF16 -> E4M3 with an FP32 per-row scale",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC fused SiLU-and-mul + dynamic quant (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    FP8_MAX = 240.0
    SCALE_EPSILON = 1.0e-8

    def _rounded(self, value: torch.Tensor):
        import torch

        gate, up = _split_gate_up("silu_and_mul_dynamic_quant_fp8", value)
        return (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)

    def forward_native(self, value: torch.Tensor):
        import torch

        values = self._rounded(value).float()
        maximum = values.abs().amax(dim=-1, keepdim=True)
        scale = (maximum + self.SCALE_EPSILON) / self.FP8_MAX
        quantized = (values / scale).to(torch.float8_e4m3fn)
        return quantized, scale.squeeze(-1)

    def forward_triton(self, value: torch.Tensor):
        import torch

        from sglang.kernels.ops.hpu.blocks import (
            SILU_ROW_FAST_PATH_WIDTH,
            row_block_size,
        )

        rows, n_cols = _paired_width("silu_and_mul_dynamic_quant_fp8", value)
        if n_cols > SILU_ROW_FAST_PATH_WIDTH:
            # A limit of the fused TPC kernel (its BF16 intermediate must fit
            # the 16 KiB VLM), not of the operation: the torch reference has no
            # such bound, so callers above the limit should run
            # ``silu_and_mul`` followed by ``dynamic_quant_fp8``.
            raise ValueError(
                "the fused SiLU+quant TPC kernel caches its BF16 value in VLM only "
                f"up to {SILU_ROW_FAST_PATH_WIDTH} columns (n_cols={n_cols}); "
                "use hpu.silu_and_mul followed by hpu.dynamic_quant_fp8 instead"
            )
        block = row_block_size(n_cols)
        value = _as_2d_contiguous("value", value)

        from sglang.kernels.ops.hpu.triton_kernels import (
            gaudi_silu_and_mul_dynamic_quant_bf16_fp8,
        )

        quantized = torch.empty(
            (rows, n_cols), dtype=torch.float8_e4m3fn, device=value.device
        )
        scale = torch.empty((rows,), dtype=torch.float32, device=value.device)
        _row_launch(
            gaudi_silu_and_mul_dynamic_quant_bf16_fp8,
            rows,
            n_cols,
            value,
            quantized,
            scale,
            block=block,
        )
        return quantized, scale


class _SiluAndMulClampOp(BaseFusedOp):
    """``silu(gate) * up`` with DeepSeek-V4.1's ``swiglu_limit`` applied."""

    op = "hpu.silu_and_mul_clamp"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="silu(clamp(gate)) * clamp(up), BF16, with a runtime limit",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC clamped SiLU-and-mul (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    CHUNK = 128

    def forward_native(self, value: torch.Tensor, limit: float):
        import torch

        gate, up = _split_gate_up("silu_and_mul_clamp", value)
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        return (gate * torch.sigmoid(gate) * up).to(value.dtype)

    def forward_triton(self, value: torch.Tensor, limit: float):
        import torch

        rows, n_cols = _paired_width("silu_and_mul_clamp", value)
        value = _as_2d_contiguous("value", value)

        from sglang.kernels.ops.hpu.triton_kernels import (
            gaudi_silu_and_mul_clamp_bf16,
        )

        output = torch.empty((rows, n_cols), dtype=value.dtype, device=value.device)
        prepare_gaudi_triton_environment()
        gaudi_silu_and_mul_clamp_bf16[(cdiv(n_cols, self.CHUNK), rows)](
            value, output, float(limit), N_COLS=n_cols, BLOCK_SIZE=self.CHUNK
        )
        return output


class _QuantRoundtripOp(BaseFusedOp):
    """BF16 activation through E4M3 and back, per row.

    DeepSeek-V4.1's ``quantize_activation``: the GEMMs consume the FP8 form, but
    this op returns the dequantised BF16 so the call site is a drop-in.
    """

    op = "hpu.quant_roundtrip"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="BF16 rows -> E4M3 (bias-7) -> BF16, per-row scale",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC FP8 quantise+dequantise round trip (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    FP8_MAX = 240.0
    SCALE_EPSILON = 1.0e-8

    def forward_native(self, value: torch.Tensor):
        import torch

        values = value.float()
        maximum = values.abs().amax(dim=-1, keepdim=True)
        scale = (maximum + self.SCALE_EPSILON) / self.FP8_MAX
        quantized = (values / scale).to(torch.float8_e4m3fn)
        return (quantized.to(torch.float32) * scale).to(value.dtype)

    def forward_triton(self, value: torch.Tensor):
        import torch

        from sglang.kernels.ops.hpu.blocks import row_block_size

        rows, n_cols = value.shape
        block = row_block_size(n_cols)
        value = _as_2d_contiguous("value", value)

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_quant_roundtrip_bf16

        output = torch.empty_like(value)
        _row_launch(
            gaudi_quant_roundtrip_bf16,
            rows,
            n_cols,
            value,
            output,
            block=block,
        )
        return output


class _AddOp(BaseFusedOp):
    """Flat BF16 elementwise add (the residual-stream accumulate)."""

    op = "hpu.add"
    priority = _TRITON_THEN_TORCH
    capabilities = {KernelBackend.TRITON: _HPU_TRITON}
    format_signature = FormatSignature(
        supported_dtypes=_BF16,
        description="flat masked BF16 add over two same-shaped tensors",
    )
    descriptions = {
        KernelBackend.TRITON: "Triton/TPC BF16 elementwise add (Gaudi2)",
        KernelBackend.TORCH: "torch reference for the Gaudi2 TPC kernel",
    }

    #: Flat index-space block; a TPC vector multiple.
    BLOCK = 256

    @staticmethod
    def _validate(lhs: torch.Tensor, rhs: torch.Tensor) -> None:
        if lhs.shape != rhs.shape:
            raise ValueError(
                f"add expects matching shapes, got {tuple(lhs.shape)} and "
                f"{tuple(rhs.shape)}"
            )

    def forward_native(self, lhs: torch.Tensor, rhs: torch.Tensor):
        self._validate(lhs, rhs)
        return lhs + rhs

    def forward_triton(self, lhs: torch.Tensor, rhs: torch.Tensor):
        import torch

        self._validate(lhs, rhs)
        out_shape = lhs.shape
        flat_lhs = lhs.reshape(-1).contiguous()
        flat_rhs = rhs.reshape(-1).contiguous()

        from sglang.kernels.ops.hpu.triton_kernels import gaudi_add_bf16

        output = torch.empty_like(flat_lhs)
        bound = flat_lhs.numel()
        prepare_gaudi_triton_environment()
        gaudi_add_bf16[(cdiv(bound, self.BLOCK),)](
            flat_lhs, flat_rhs, output, bound, BLOCK_SIZE=self.BLOCK
        )
        return output.reshape(out_shape)


_FUSED_ADD_RMS_NORM = register_fused_op(
    _FusedAddRmsNormOp(), __name__, "_FUSED_ADD_RMS_NORM"
)
_RMS_NORM = register_fused_op(_RmsNormOp(), __name__, "_RMS_NORM")
_QUANT_ROUNDTRIP = register_fused_op(_QuantRoundtripOp(), __name__, "_QUANT_ROUNDTRIP")
_DYNAMIC_QUANT_FP8 = register_fused_op(
    _DynamicQuantFp8Op(), __name__, "_DYNAMIC_QUANT_FP8"
)
_SILU_AND_MUL = register_fused_op(_SiluAndMulOp(), __name__, "_SILU_AND_MUL")
_SILU_AND_MUL_CLAMP = register_fused_op(
    _SiluAndMulClampOp(), __name__, "_SILU_AND_MUL_CLAMP"
)
_SILU_AND_MUL_DYNAMIC_QUANT_FP8 = register_fused_op(
    _SiluAndMulDynamicQuantFp8Op(), __name__, "_SILU_AND_MUL_DYNAMIC_QUANT_FP8"
)
_ADD = register_fused_op(_AddOp(), __name__, "_ADD")


def fused_add_rms_norm(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    backend: Optional[KernelBackend] = None,
):
    """Residual add + RMSNorm; returns ``(normed, rounded_residual_sum)``."""
    return _FUSED_ADD_RMS_NORM(hidden, residual, weight, eps, backend=backend)


def rms_norm(
    value: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    backend: Optional[KernelBackend] = None,
):
    """BF16 RMSNorm over one tensor (no residual add)."""
    return _RMS_NORM(value, weight, eps, backend=backend)


def quant_roundtrip(value: torch.Tensor, backend: Optional[KernelBackend] = None):
    """BF16 activation through E4M3 and back, per row."""
    return _QUANT_ROUNDTRIP(value, backend=backend)


def dynamic_quant_fp8(value: torch.Tensor, backend: Optional[KernelBackend] = None):
    """BF16 rows -> ``(E4M3 tensor, per-row FP32 scale)``."""
    return _DYNAMIC_QUANT_FP8(value, backend=backend)


def silu_and_mul(value: torch.Tensor, backend: Optional[KernelBackend] = None):
    """``silu(gate) * up`` over a ``[gate | up]`` row."""
    return _SILU_AND_MUL(value, backend=backend)


def silu_and_mul_clamp(
    value: torch.Tensor,
    limit: float,
    backend: Optional[KernelBackend] = None,
):
    """``silu(gate) * up`` over ``[gate | up]``, with a clamp limit."""
    return _SILU_AND_MUL_CLAMP(value, limit, backend=backend)


def silu_and_mul_dynamic_quant_fp8(
    value: torch.Tensor, backend: Optional[KernelBackend] = None
):
    """Fused ``silu(gate) * up`` -> BF16 -> E4M3, with a per-row FP32 scale."""
    return _SILU_AND_MUL_DYNAMIC_QUANT_FP8(value, backend=backend)


def add(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    backend: Optional[KernelBackend] = None,
):
    """Flat BF16 elementwise add."""
    return _ADD(lhs, rhs, backend=backend)
