"""RMSNorm on Gaudi through the native attention-norm kernel, so a row's norm does not depend on the step's row count.

The torch composite (``RMSNorm.forward_native``: ``x.pow(2).mean(-1)`` in fp32) is compiled by Synapse with a
reduction order that depends on the call's row count: a row normalized in a four-row call differs from the same row
alone in the last bit for one to two rows in a hundred, and the decode step runs it twice a layer on the whole
batch (SERVING_PERFORMANCE.md 513).  ``custom_deepseek_v41_attention_norm_bf16_gaudi2`` keeps one order per row at
1-8192 rows and equals the composite at one row.  Installed as ``RMSNorm``'s HPU forward
(``BaseFusedOp.register_oot_forward``) when ``SGLANG_HPU_DSV41_NATIVE_RMS_NORM`` is on; a call the kernel does not
implement (another dtype, a residual, a third dimension, another width) keeps the composite and is logged once by
shape, so no shape takes the torch path unseen.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

#: The widths the kernel's host check accepts, and its row limit.
_WIDTHS = (512, 1280, 5120)
_MAX_ROWS = 8192
_OP = None
_TORCH_SHAPES: set = set()


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_NATIVE_RMS_NORM.get()


def install() -> None:
    """Resolve the kernel now (walking ``torch.ops`` inside a capture is a graph break) and register the forward."""
    global _OP
    if _OP is not None:
        return
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.srt.hardware_backend.hpu import native
    from sglang.srt.layers.layernorm import RMSNorm

    _OP = native.op("custom_deepseek_v41_attention_norm_bf16_gaudi2")
    # Both dispatch routes: the out-of-tree registry (consulted first when the platform has an OOT key) and the
    # class's platform method (``forward_<key>``, consulted when it has not).
    BaseFusedOp.register_oot_forward(RMSNorm, forward_hpu, "hpu")
    RMSNorm.forward_hpu = forward_hpu
    logger.info("native RMSNorm installed for widths %s", _WIDTHS)


def serves(norm, x: torch.Tensor, residual, post_residual_addition, quant_linear) -> bool:
    """Whether this call has exactly the form the kernel implements."""
    return (
        residual is None
        and post_residual_addition is None
        and quant_linear is None
        and norm.has_weight
        and norm.variance_size_override is None
        and not norm.cast_x_before_out_mul
        and norm.override_orig_dtype is None
        and getattr(norm, "x_pad_to_multiple", 0) == 0
        and x.dtype == torch.bfloat16
        and norm.weight.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == norm.hidden_size
        and x.shape[1] in _WIDTHS
        and 1 <= x.shape[0] <= _MAX_ROWS
    )


def forward_hpu(self, x, residual=None, post_residual_addition=None, quant_linear=None):
    if serves(self, x, residual, post_residual_addition, quant_linear):
        return _OP(x.contiguous(), self.weight.detach(), float(self.variance_epsilon))
    if not torch.compiler.is_compiling():
        key = (tuple(x.shape), str(x.dtype), residual is not None, int(self.hidden_size))
        if key not in _TORCH_SHAPES:
            _TORCH_SHAPES.add(key)
            logger.info("native RMSNorm: torch composite for %s", key)
    return self.forward_native(x, residual, post_residual_addition, quant_linear)
