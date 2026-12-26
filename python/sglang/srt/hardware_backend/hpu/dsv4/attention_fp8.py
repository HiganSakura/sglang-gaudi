"""1Cat's FP8 attention projections, read from its prepared sidecars (Gaudi DSV4.1).

1Cat serves ``wq_b``, ``wo_a`` and ``wo_b`` as per-output-channel FP8 (``VLLM_HPU_DSV41_ATTN_DENSE_FP8`` and
``VLLM_HPU_DSV41_WO_A_FP8``, both in its default fast paths): Gaudi2 E4M3 (bias 7, maximum 240) bytes with an FP32
power-of-two scale per output row, re-quantized once from the checkpoint's E4M3 / UE8M0 block-32 encoding and
stored rank-locally beside the prepared shards::

    sidecars/attention_dense_fp8/pp{P}-tp{T}.safetensors   layers.{L}.attn.wq_b|wo_b.weight|channel_scale
    sidecars/wo_a_fp8/pp{P}-tp{T}.safetensors              layers.{L}.attn.wo_a.weight|channel_scale

The decode step reads those matrices once per token, so in BF16 they are ~0.9 ms of a stage's device time
(SERVING_PERFORMANCE.md 410).  ``layer_weights_from_module`` takes them from here when this is enabled, and the
orchestrator then selects the FP8 operators it already has for them (``q_norm_projection_rope``,
``woa_fp8_roundtrip_wide``, ``dense_fp8``).

The first layer each rank binds is checked against this tree's own BF16 dequantization of the checkpoint: a
sidecar from another layout or TP slice would otherwise serve silently wrong projections.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_DENSE = "attention_dense_fp8"
_WOA = "wo_a_fp8"
# Relative Frobenius error of a per-channel FP8 matrix against its BF16 source: E4M3 rounding is ~2-3%.
_MAX_RELATIVE_ERROR = 0.08

_files: dict = {}
_checked = False


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_ATTN_FP8.get()


def _rank_file(sidecar: str):
    from safetensors import safe_open

    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import PREPARED_DIR_ENV
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    pp_rank, tp_rank = parallel.pp_group.rank_in_group, parallel.tp_rank
    key = (sidecar, pp_rank, tp_rank)
    handle = _files.get(key)
    if handle is None:
        root = os.environ.get(PREPARED_DIR_ENV)
        if not root:
            raise ValueError(f"FP8 attention sidecars need {PREPARED_DIR_ENV}")
        path = Path(root) / "sidecars" / sidecar / f"pp{pp_rank}-tp{tp_rank}.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"FP8 attention sidecar missing: {path}")
        handle = _files[key] = safe_open(str(path), framework="pt")
    return handle


def projections(layer_id: int, device) -> dict:
    """``wq_b``, ``wo_a``, ``wo_b`` and their ``*_scale`` for one layer, on ``device``."""
    dense, woa = _rank_file(_DENSE), _rank_file(_WOA)
    prefix = f"layers.{layer_id}.attn"
    out = {}
    for handle, name in ((dense, "wq_b"), (woa, "wo_a"), (dense, "wo_b")):
        # Stored as U8 bytes; the operators check for the FP8 dtype (Gaudi2 E4M3 under torch's E4M3FN tag).
        out[name] = handle.get_tensor(f"{prefix}.{name}.weight").view(torch.float8_e4m3fn).to(device)
        out[f"{name}_scale"] = handle.get_tensor(f"{prefix}.{name}.channel_scale").to(device)
    return out


def _dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Gaudi2 E4M3 and OCP E4M3FN agree on every code below 256, and the sidecar's maximum is 240.  A dense matrix
    # is [N, K] with its scale stored [1, N]; wo_a is [groups, K, N] with [groups, 1, N], which broadcasts as is.
    values = weight.cpu().view(torch.float8_e4m3fn).float()
    scale = scale.cpu().float()
    if values.dim() == 2:
        scale = scale.reshape(-1, 1)
    return values * scale


def _relative_error(fp8: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.cpu().float()
    return float((fp8 - reference).norm() / reference.norm())


def checked() -> bool:
    return _checked


def check_once(layer_id: int, fp8: dict, bf16: dict) -> None:
    """Compare the first bound layer's FP8 projections with the BF16 ones this tree would have served."""
    global _checked
    if _checked:
        return
    _checked = True
    errors = {
        "wq_b": _relative_error(_dequantize(fp8["wq_b"], fp8["wq_b_scale"]), bf16["wq_b"]),
        "wo_b": _relative_error(_dequantize(fp8["wo_b"], fp8["wo_b_scale"]), bf16["wo_b"]),
    }
    # wo_a is [groups, K, N] (N-K contiguous per group) beside a BF16 [groups * N, K]; its scale is per
    # (group, output column).
    woa = _dequantize(fp8["wo_a"], fp8["wo_a_scale"])
    groups = woa.shape[0]
    reference = bf16["wo_a"].reshape(groups, woa.shape[2], woa.shape[1]).transpose(1, 2)
    errors["wo_a"] = _relative_error(woa, reference)
    logger.info("FP8 attention sidecar check, layer %d: %s", layer_id, {k: round(v, 4) for k, v in errors.items()})
    bad = {name: error for name, error in errors.items() if not error < _MAX_RELATIVE_ERROR}
    if bad:
        raise ValueError(f"FP8 attention sidecar does not match this rank's projections (layer {layer_id}): {bad}")
