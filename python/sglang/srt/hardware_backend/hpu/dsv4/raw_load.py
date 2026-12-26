"""Load the non-MoE part of the raw DeepSeek-V4.1 checkpoint.

The raw checkpoint (``/data/DeepSeek-v4.1-Flash-1017``) is the source of truth: full width, one tensor a name, no TP
halves and no vLLM preparation.  What it cannot give a *one-card* serve is the routed experts - 384 of them in each of 40
layers is 152.9 GB - which is what the two-level pool is for.  So this loader takes the dense half, exactly as the plan
already maps it, and leaves `layers.*.ffn.experts.*` untouched for the pool to page.

It is the loader of 573: the same `assign` plan, a reader over the raw shards, and no joining of anything.
"""

from __future__ import annotations

import os
import re

from sglang.srt.hardware_backend.hpu.dsv4.prepared_assign import _store, assign
from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import (
    _dequant_fp8,
    _decode_e8m0,
    _param,
    _raw_index,
    _root_for,
    read_tensor,
)

#: The families the pool owns, or a separate service: not this loader's business.
_POOL_OR_MODALITY = (".ffn.experts.",)
#: ``engram.embed`` is the engram service's table - 384,006,168 rows, ~98 GB a layer in the raw checkpoint - so it is not a
#: dense parameter of this model and the prepared artifact did not carry it either (SERVING_PERFORMANCE.md 573).
#: The multimodal families.  They are **not** excluded by design: the wrapper creates ``vision``, ``aligner`` and the three
#: ``image_*`` placeholders only when a vision tower is configured (``deepseek_v4.py``, ``if _vision_stage:``), so whether
#: they are loaded is decided by the model in front of us - a vision serve gets them, a text-only serve has nowhere to put
#: them (SERVING_PERFORMANCE.md 573).
_MULTIMODAL_PREFIXES = ("vision.", "aligner.", "image_")
#: Tensors of a model this loader does not build: a draft/MTP head.
_SKIPPED_PREFIXES = ("mtp.",)
_SKIPPED_FAMILIES = (".engram.embed.",)
#: The tensors this loader places itself, because their modules are on the ``ForCausalLM`` wrapper while every plan
#: destination is relative to the transformer child: the head (572), and the vision tower with its aligner and the three
#: image placeholders (574).  ``image_*`` is matched as a prefix, the others as families.
_WRAPPER_LEVEL = ("head.weight",)
_WRAPPER_LEVEL_PREFIXES = ("vision.", "aligner.", "image_")


#: Parameters a model may *share* with another one instead of owning: a draft (nextn/MTP) model borrows the target's embedding
#: and usually its head, so it has the attributes but set to ``None``.  A tensor whose destination is ``None`` is not this
#: model's to receive - assigning it fails on ``None.weight`` (SERVING_PERFORMANCE.md 647-648).
_SHAREABLE = ("embed_tokens", "lm_head")


def dense_names(index, *, vision: bool, engram: bool = True) -> list[str]:
    """Every tensor of the raw checkpoint this loader places, in a stable order.

    ``index`` is the checkpoint's ``name -> shard file`` map.  Experts are excluded because the pool pages them.  The
    multimodal families are included exactly when ``vision`` says the model built a vision tower, so the same loader serves
    a text-only and a vision deployment instead of one of them silently losing its tower.
    """
    return [
        name
        for name in sorted(index)
        if name not in _WRAPPER_LEVEL
        and not name.startswith(_WRAPPER_LEVEL_PREFIXES)
        and not any(part in name for part in _POOL_OR_MODALITY)
        and not any(part in name for part in _SKIPPED_FAMILIES)
        and not name.startswith(_SKIPPED_PREFIXES)
        and (vision or not name.startswith(_MULTIMODAL_PREFIXES))
        and (engram or ".engram." not in name)
    ]


def excluded_names(index, *, vision: bool) -> dict[str, int]:
    """How many tensors each excluded family contributes, so the selection is visible rather than silent."""
    counts: dict[str, int] = {}
    selected = set(dense_names(index, vision=vision))
    for name in index:
        if name in selected:
            continue
        family = next(
            (part for part in _POOL_OR_MODALITY + _SKIPPED_FAMILIES if part in name), None
        ) or next((part for part in _SKIPPED_PREFIXES + _MULTIMODAL_PREFIXES if name.startswith(part)), None) or (
            "wrapper-level" if (name in _WRAPPER_LEVEL or name.startswith(_WRAPPER_LEVEL_PREFIXES)) else "other"
        )
        counts[family] = counts.get(family, 0) + 1
    return counts


#: How the checkpoint's ViT names map onto this port's ``ViT`` (``models/deepseek_v41_vit.py``).  The tower, its norms, the
#: patch embedding, the MLP and the aligner all agree name for name; only the attention projections differ, because this port
#: builds sglang's ``VisionAttention`` with ``use_qkv_parallel`` - ``qkv_proj``/``proj`` instead of ``wqkv``/``wo``.
_VISION_RENAMES = (
    ("attn.wqkv.", "attn.qkv_proj."),
    # The output projection's *weight* is the port's `proj`; its *bias* has no counterpart there, and the wrapper
    # `Attention` holds it as `out_bias` (SERVING_PERFORMANCE.md 588).
    ("attn.wo.bias", "attn.out_bias"),
    ("attn.wo.", "attn.proj."),
)

#: Checkpoint tensors this port's ViT cannot represent.  Empty now: the attention output bias, which used to be dropped here
#: because ``RowParallelLinear`` has no bias, is held by the wrapper `Attention.out_bias` and placed like any other tensor
#: (SERVING_PERFORMANCE.md 588).
_VISION_UNUSED: tuple[str, ...] = ()


def vision_name(name: str) -> str | None:
    """The port's parameter name for a checkpoint ViT tensor, or None when this port cannot represent it."""
    if any(name.endswith(suffix) for suffix in _VISION_UNUSED):
        return None
    for old, new in _VISION_RENAMES:
        if old in name:
            return name.replace(old, new)
    return name


def place_wrapper_level(model, index, read) -> int:
    """Place the tensors whose modules live on the ``ForCausalLM`` wrapper: the vision tower, its aligner, the image
    placeholders and the head.

    The plan's destinations are relative to the transformer child, so ``model.visual.*`` cannot resolve there - the
    wrapper's attributes are ``vision``, ``aligner`` and ``image_*`` (``deepseek_v4.py``, the ``_vision_stage`` block).
    Placing them here keeps one rooting discipline per module owner instead of bending the plan (SERVING_PERFORMANCE.md
    572, 574).
    """
    from sglang.srt.utils import logger

    placed, unused = 0, []
    for name in sorted(index):
        if name not in _WRAPPER_LEVEL and not name.startswith(_WRAPPER_LEVEL_PREFIXES):
            continue
        target_name = vision_name(name) if name.startswith("vision.") else name
        if target_name is None:
            unused.append(name)
            continue
        target = _param(model, target_name)
        if target is None:
            raise ValueError(
                f"{name}: neither its own name nor its mapped name {target_name!r} exists on the model"
            )
        _store(target, read(name))
        placed += 1
    if placed or unused:
        logger.info(
            "raw load: %d wrapper-level tensors placed (vision/aligner/image/head), %d unrepresentable: %s",
            placed, len(unused), unused[:6] or "none",
        )
    return placed


def _fused_13_shape(index, read, layer: int, leaf: str):
    """The checkpoint's shape for the fused ``w13``: ``w1`` and ``w3`` stacked on the row axis (gate then up)."""
    rows = 0
    cols = None
    for source in ("w1", "w3"):
        shape = _expert_shape(index, read, layer, f"{source}.{leaf}")
        rows += shape[0]
        if cols is None:
            cols = shape[1]
        elif cols != shape[1]:
            raise ValueError(f"w1 and w3 disagree on their column count: {cols} vs {shape[1]}")
    return (rows, cols)


def _prepared_geometry(plane: str, raw_shape) -> tuple[int, int]:
    """The prepared operator's plane shape for a checkpoint per-expert shape, computed by the transforms themselves.

    ``expert_plane_geometry`` is the wrong instrument here: it answers "what does this tensor look like after joining two
    TP halves", which is a no-op for a raw checkpoint, whereas the operator's layout is a *repack* - 128-row blocks and a
    widened stream (``[2304, 2560]`` int8 becomes ``[18, 163840]`` int16).  Rather than re-derive that arithmetic, run the
    transform on the smallest input that exercises it (one block) and scale the row count, so the geometry cannot drift
    from the code that produces the bytes (SERVING_PERFORMANCE.md 576).
    """
    import torch

    from sglang.srt.hardware_backend.hpu.moe import _prepare_q16, _prepare_s16

    rows, cols = int(raw_shape[0]), int(raw_shape[1])
    dummy = torch.zeros(1, 128, cols, dtype=torch.uint8)
    transformed = _prepare_q16(dummy) if plane.endswith("q16") else _prepare_s16(dummy)
    return (rows // 128, int(transformed.shape[2]))


def _expert_shape(index, read, layer: int, leaf: str):
    """The checkpoint's per-expert shape of one plane, without the expert axis (``w1.weight`` -> ``[2304, 2560]``)."""
    name = f"layers.{layer}.ffn.experts.0.{leaf}"
    if name not in index:
        raise ValueError(f"{name} is not in the checkpoint; cannot size the expert planes")
    return tuple(read(name).shape)


def load_dense_from_raw(model, directory: str):
    """Place every non-MoE tensor of ``directory``'s checkpoint on ``model``; returns the assignment report."""
    from sglang.srt.utils import logger

    root = _root_for(model)
    index = _raw_index(directory)
    if not index:
        raise ValueError(f"{directory} has no safetensors index; it is not a checkpoint this loader can read")
    vision = getattr(model, "vision", None) is not None
    # Engram is the same kind of question as vision: its projection tensors only have a home if the model built engram
    # modules, and its *tables* are the engram service's in every case.  A model built without engram layers (for a
    # measurement that does not need it) must therefore not have its tensors selected either, or the load fails on
    # destinations that do not exist (SERVING_PERFORMANCE.md 578).
    engram = any(hasattr(layer, "engram") for layer in getattr(root, "layers", []))
    # A model built with fewer layers than the checkpoint (a cut-down iteration profile) takes the checkpoint's first ones.
    model_layers = len(root.layers)
    names = [
        name for name in dense_names(index, vision=vision, engram=engram)
        if not (match := re.match(r"layers\.(\d+)\.", name)) or int(match.group(1)) < model_layers
    ]

    def read(name: str):
        return read_tensor(os.path.join(directory, index[name]), name)

    # One grouped pass: the plan fuses wq_a+wkv into ``wqkv_a`` and w1+w3 into ``gate_up_proj``, so the sources of a fused
    # destination have to be assigned together.  Anything the plan cannot place raises with its name - fail closed, no
    # per-tensor fallback: a family that does not belong to this model is excluded by `dense_names`, and a family the plan
    # does not know is a bug that should stop the load (SERVING_PERFORMANCE.md 573).
    shared = {attribute for attribute in _SHAREABLE if getattr(root, attribute, 1) is None}
    if shared:
        # A draft model borrows the target's embedding and head; those destinations exist in the plan but have no parameter
        # here, so `assign` skips them by segment and reports the count (SERVING_PERFORMANCE.md 648).
        from sglang.srt.utils import logger

        logger.info("DSV4 raw loader: %s is shared with the target, so its destinations are skipped", sorted(shared))
    report = assign(
        root, names, read, dequantize=_dequant_fp8, decode_scale=_decode_e8m0, shared_segments=shared
    )
    # The routed planes, in the prepared operator's layout.  `create_weights` allocates them in the checkpoint's packed
    # layout unless the q16 repack is told otherwise, and `_prepare_q16` then refuses them: "repack destination must be
    # int16 (1, 36, 163840), got (1, 36, 2560)" (SERVING_PERFORMANCE.md 575).  The geometry comes from the raw per-expert
    # shapes, which is the whole difference from the prepared artifact - no halves to join.
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import _allocate_planes
    from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import _param as _param_at

    layers = sorted({int(name.split(".")[1]) for name in index if name.startswith("layers.")} & set(range(model_layers)))
    # Each layer keeps the width `create_weights` already allocated (`dpx_plane_experts` of the layer's own expert count):
    # the pool's slots on one card; under expert parallelism the card's share, in MXFP4 slots, which differs between the
    # four-bit and two-bit layers.  A second computation from the global 384 disagreed with it under EP.
    # w13 is the *fused* gate+up projection, so its rows are w1's and w3's together - 4,608 for this checkpoint, 36
    # blocks of 128.  Taking w1 alone sized the plane at half the operator's expectation, which `_validate_prepared`
    # reported as "Q13 output 2304 must be twice the intermediate width 2304" (SERVING_PERFORMANCE.md 576).
    raw_shapes = {
        "w13_q16": _fused_13_shape(index, read, layers[0], "weight"),
        "w13_s16": _fused_13_shape(index, read, layers[0], "scale"),
        "w2_q16": _expert_shape(index, read, layers[0], "w2.weight"),
        "w2_s16": _expert_shape(index, read, layers[0], "w2.scale"),
    }

    def shape_of(plane_name: str):
        return _prepared_geometry(plane_name.rsplit(".", 1)[-1], raw_shapes[plane_name.rsplit(".", 1)[-1]])

    planes, widths = 0, []
    for layer in layers:
        slots = int(_param_at(root, f"layers.{layer}.mlp.experts").w13_weight.shape[0])
        widths.append(slots)
        planes += _allocate_planes(root, layer, slots, shape_of)
        module = _param_at(root, f"layers.{layer}.mlp.experts")
        # The markers are what make the model take these four planes *unchanged* instead of re-packing the checkpoint's
        # scales: without them the expert path reads the int16 scale plane as if it were E8M0 and stops with
        # "unsupported MXFP4 scale dtype torch.int16" (SERVING_PERFORMANCE.md 575).  The raw checkpoint's scales are E8M0
        # with both normal and extreme exponents, so `normal` stays False, and the planes carry the same n256 layout the
        # prepared artifact does because both come from `_prepare_q16`.
        # Marked on the expert module *and* its parent: the MoE weights object reads the marker off the module it is
        # handed, and which of the two that is must not decide whether the planes are taken unchanged
        # (SERVING_PERFORMANCE.md 575-576).
        for marked in (module, _param_at(root, f"layers.{layer}.mlp")):
            if marked is not None:
                marked._dsv41_weights_prepared = True
                marked._dsv41_normal_scales = False
                marked._dsv41_experts_n256 = False
    first = _param_at(root, "layers.0.mlp.experts")
    logger.info(
        "raw loader: %d expert planes allocated at %d-%d slots from the checkpoint's own geometry; "
        "layer 0 reads back %s (marker=%s)",
        planes, min(widths), max(widths), tuple(first.w13_weight.shape) if first is not None else None,
        getattr(first, "_dsv41_weights_prepared", False) if first is not None else None,
    )

    # Wrapper-level tensors: head, vision tower, aligner, image placeholders.  The head's attribute is ``lm_head``, so it
    # is placed under that name rather than its checkpoint name (SERVING_PERFORMANCE.md 572, 574).
    if "head.weight" in index:
        target = _param(model, "lm_head.weight")
        if target is None:
            raise ValueError("the checkpoint has head.weight but the model has no lm_head.weight")
        _store(target, read("head.weight"))
        logger.info("raw load: head.weight placed on lm_head.weight %s", tuple(target.shape))
    place_wrapper_level(model, {k: v for k, v in index.items() if not k.startswith("head.")}, read)
    logger.info(
        "raw load: %d dense tensors assigned, %d experts left to the pool (from %s)",
        report.assigned, sum(1 for name in index if ".ffn.experts." in name), directory,
    )
    logger.info(
        "raw load: vision tower %s, engram %s; excluded families %s",
        "present" if vision else "absent", "present" if engram else "absent",
        excluded_names(index, vision=vision),
    )
    return report
