"""Prepared DeepSeek-V4.1 attention weights for the Gaudi path.

The V4.1 checkpoint stores the dense attention projections as E4M3 with a
32-wide UE8M0 block scale.  The Gaudi kernels consume either a per-channel FP8
matrix (``weight`` plus ``channel_scale``) or a plain BF16 matrix; SGLang does
not build the per-channel FP8 sidecars yet, so this adapter dequantizes the
checkpoint blocks to BF16 once at load.  The block decode is exact, so the
BF16 tensors carry the checkpoint's values and the orchestrator's BF16
projection paths are used (``*_scale`` stays ``None``).

When a per-channel FP8 sidecar is available later, populate the ``*_scale``
fields and the orchestrator will select the fused FP8 operators instead.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.hpu.dsv4 import attention_fp8
from sglang.srt.hardware_backend.hpu.dsv4.attention import HpuDsv41LayerWeights

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _block_size(module: torch.nn.Module) -> Optional[list]:
    quant_method = getattr(module, "quant_method", None)
    quant_config = getattr(quant_method, "quant_config", None)
    block = getattr(quant_config, "weight_block_size", None)
    return list(block) if block else None


def dequantize_block_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Expand a block-FP8 matrix to ``dtype`` with its per-block scales.

    The expansion runs on the host.  Gaudi's ``float8_e4m3fn`` -> float cast
    is wrong for every encoding of magnitude 256 or more (byte codes
    ``0x78``-``0x7F`` and ``0xF8``-``0xFF`` come back as ``inf``/``nan``, in
    the eager backend and through ``torch.ops.hpu.cast_from_fp8`` alike), and
    the checkpoint's weights use that range.  The CPU cast is exact, and the
    model loader dequantizes its own FP8 ``wo_a`` the same way, so this
    one-time load-time conversion pays a PCIe round trip instead of silently
    corrupting 0.5% of every projection.
    """
    if weight.dtype not in _FP8_DTYPES:
        raise ValueError(f"expected an FP8 weight, got {weight.dtype}")
    if block_size is None:
        raise ValueError("block-FP8 dequantization requires a weight block size")
    rows, columns = weight.shape
    block_rows, block_columns = int(block_size[0]), int(block_size[1])
    if rows % block_rows or columns % block_columns:
        raise ValueError("FP8 weight is not aligned to its block size")
    device = weight.device
    scale = (
        scale_inv.to("cpu")
        .reshape(rows // block_rows, columns // block_columns)
        .float()
    )
    scale = scale.repeat_interleave(block_rows, 0).repeat_interleave(block_columns, 1)
    expanded = weight.to("cpu").float() * scale
    return expanded.to(dtype).to(device)


def prepared_weight(
    weight: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Return a bound parameter as the plain tensor the native ABI expects.

    The TPC kernels reject a ``torch.nn.Parameter`` argument with
    ``... requires BF16 weight``, and ``Tensor.to`` preserves the subclass, so
    every prepared weight is detached.  The orchestrator only reads them.
    """
    return weight.detach().to(dtype)


def module_weight(
    module: torch.nn.Module, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Return a module's matrix in ``dtype``, dequantizing block FP8 if needed."""
    weight = module.weight
    if weight.dtype not in _FP8_DTYPES:
        return prepared_weight(weight, dtype)
    scale_inv = getattr(module, "weight_scale_inv", None)
    if scale_inv is None:
        raise ValueError(
            "an FP8 projection without weight_scale_inv cannot be dequantized; "
            "the checkpoint's block scales are required"
        )
    return dequantize_block_fp8(weight, scale_inv, _block_size(module), dtype)


def _require(module: torch.nn.Module, name: str, scope: str) -> torch.Tensor:
    if module is None:
        raise ValueError(
            f"V4.1 {scope} weights are missing; the layer does not own them"
        )
    return module_weight(getattr(module, name))


def layer_weights_from_module(module: torch.nn.Module) -> HpuDsv41LayerWeights:
    """Bind one SGLang ``MQALayer`` into the orchestrator's tensor contract."""
    q_lora = module.q_lora_rank
    if (
        getattr(module, "fuse_wqa_wkv", False)
        and getattr(module, "wqkv_a", None) is not None
    ):
        fused = module_weight(module.wqkv_a)
        wq_a, wkv = fused[:q_lora], fused[q_lora:]
    else:
        wq_a, wkv = module_weight(module.wq_a), module_weight(module.wkv)
        fused = None

    compressor = getattr(module, "compressor", None)
    indexer = getattr(module, "indexer", None)
    owns_kv = compressor is not None

    if owns_kv:
        compressor_wkv = module_weight(compressor.wkv)
        compressor_wgate = (
            module_weight(compressor.wgate)
            if getattr(compressor, "wgate", None) is not None
            else None
        )
        compressor_norm = prepared_weight(compressor.norm.weight)
    else:
        compressor_wkv = compressor_wgate = compressor_norm = None

    # Only a layer that owns the compressed cache runs ``_compress``, and that
    # path projects the index keys with its own indexer ``wk``/``k_norm``.  The
    # other compressed layers read the cache and the selection the source layer
    # published (``kv_source_layer_ids``/``index_source_layer_ids``), so they
    # legitimately own neither module.
    if owns_kv and indexer is None:
        raise ValueError(
            "a V4.1 compressor owner requires its indexer for the index-key "
            "projection consumed by the compressor"
        )
    if indexer is not None:
        owns_k = getattr(indexer, "wk", None) is not None
        indexer_wk = module_weight(indexer.wk) if owns_k else None
        indexer_k_norm = prepared_weight(indexer.k_norm.weight) if owns_k else None
        indexer_wq_b = module_weight(indexer.wq_b)
        indexer_weights_proj = module_weight(indexer.weights_proj)
    else:
        indexer_wk = indexer_k_norm = indexer_wq_b = indexer_weights_proj = None

    attn_tp_size = getattr(module, "attn_tp_size", 1)
    if attn_tp_size == 1:
        attn_sink = prepared_weight(module.attn_sink, torch.float32)
    else:
        attn_sink = prepared_weight(
            module._local_attn_sink(module.n_local_heads), torch.float32
        )

    if attention_fp8.enabled():
        # 1Cat's per-channel FP8 projections from its sidecars; the orchestrator selects the FP8 operators.
        projections = attention_fp8.projections(module.layer_id, wq_a.device)
        if not attention_fp8.checked():
            attention_fp8.check_once(
                module.layer_id,
                projections,
                {
                    name: module_weight(getattr(module, name))
                    for name in ("wq_b", "wo_a", "wo_b")
                },
            )
    else:
        projections = {
            name: module_weight(getattr(module, name))
            for name in ("wq_b", "wo_a", "wo_b")
        }

    return HpuDsv41LayerWeights(
        wq_a=wq_a,
        wkv=wkv,
        q_norm=prepared_weight(module.q_norm.weight),
        wq_b=projections["wq_b"],
        wq_b_scale=projections.get("wq_b_scale"),
        kv_norm=prepared_weight(module.kv_norm.weight),
        wo_a=projections["wo_a"],
        wo_a_scale=projections.get("wo_a_scale"),
        wo_b=projections["wo_b"],
        wo_b_scale=projections.get("wo_b_scale"),
        attn_sink=attn_sink,
        fused_qkv=fused,
        compressor_wkv=compressor_wkv,
        compressor_wgate=compressor_wgate,
        compressor_norm=compressor_norm,
        indexer_wk=indexer_wk,
        indexer_k_norm=indexer_k_norm,
        indexer_wq_b=indexer_wq_b,
        indexer_weights_proj=indexer_weights_proj,
    )


def _dequantized_projections(module: torch.nn.Module) -> list:
    """The linear modules ``layer_weights_from_module`` reads through ``module_weight``."""
    compressor = getattr(module, "compressor", None)
    indexer = getattr(module, "indexer", None)
    candidates = [
        getattr(module, "wqkv_a", None),
        getattr(module, "wq_a", None),
        getattr(module, "wkv", None),
        module.wq_b,
        module.wo_a,
        module.wo_b,
    ]
    if compressor is not None:
        candidates += [compressor.wkv, getattr(compressor, "wgate", None)]
    if indexer is not None:
        candidates += [getattr(indexer, "wk", None), indexer.wq_b, indexer.weights_proj]
    return [c for c in candidates if c is not None]


def release_dequantized_sources(module: torch.nn.Module) -> int:
    """Drop the block-FP8 projections whose BF16 copies the orchestrator now owns.

    ``module_weight`` dequantizes an FP8 projection into a new tensor, so after the
    bind the module's FP8 weight and scales are a second copy the Gaudi forward never
    reads (``MQALayer.forward`` hands the layer to the orchestrator).  BF16
    projections are bound by reference and are kept.  Returns the bytes released.
    """
    released = 0
    for linear in _dequantized_projections(module):
        weight = getattr(linear, "weight", None)
        if weight is None or weight.dtype not in _FP8_DTYPES:
            continue
        for name in ("weight", "weight_scale_inv"):
            tensor = getattr(linear, name, None)
            if tensor is None:
                continue
            released += tensor.numel() * tensor.element_size()
            setattr(
                linear,
                name,
                torch.nn.Parameter(
                    torch.empty(0, dtype=tensor.dtype, device=tensor.device),
                    requires_grad=False,
                ),
            )
    return released

