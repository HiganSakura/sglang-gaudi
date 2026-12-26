"""Model-free tests for the raw loader's expert-plane allocation (SERVING_PERFORMANCE.md 575-576).

The allocation replaces the quant method's checkpoint-layout expert parameters with the prepared operator's layout, so
what has to hold is: the geometry comes from the checkpoint's own per-expert shapes (no halves to join), the shapes and
dtypes are the operator's, and the module is marked prepared so the model takes the planes unchanged.
"""

import torch
from sglang.srt.hardware_backend.hpu.dsv4.prepared_load import _allocate_planes
from sglang.srt.hardware_backend.hpu.dsv4.raw_load import _prepared_geometry, dense_names, vision_name


class _Experts(torch.nn.Module):
    """The attributes a FusedMoE carries, in the checkpoint's packed layout."""

    def __init__(self):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(torch.zeros(1, 4608, 2560, dtype=torch.int8), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(1, 5120, 1152, dtype=torch.int8), requires_grad=False)
        self.w13_weight_scale_inv = torch.nn.Parameter(torch.zeros(1, 4608, 160, dtype=torch.uint8), requires_grad=False)
        self.w2_weight_scale_inv = torch.nn.Parameter(torch.zeros(1, 5120, 72, dtype=torch.uint8), requires_grad=False)


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.experts = _Experts()


class _Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer()])


def _geometry():
    """The prepared geometry the checkpoint's own per-expert shapes imply, with no halves to join."""
    # w13 is fused w1+w3, so its rows are doubled before the block split
    shapes = {"w13_q16": (4608, 2560), "w13_s16": (4608, 160), "w2_q16": (5120, 1152), "w2_s16": (5120, 72)}
    return {key: _prepared_geometry(key, shape) for key, shape in shapes.items()}


def test_geometry_is_the_prepared_layout():
    geom = _geometry()
    # The prepared operator's own layout: 128 rows a block, and the stream widened by the repack.
    assert geom["w13_q16"] == (36, 163840), geom["w13_q16"]
    assert geom["w13_s16"] == (36, 20480), geom["w13_s16"]
    # The checkpoint's w2 is full width (K = 2304), so its stream is twice the TP-half artifact's 36,864 - and these are
    # the same numbers section 562's joined geometry produced for the two artifact halves, which is the cross-check.
    assert geom["w2_q16"] == (40, 73728), geom["w2_q16"]
    assert geom["w2_s16"] == (40, 9216), geom["w2_s16"]


def test_allocation_replaces_the_planes_and_is_readable():
    root, geom = _Root(), _geometry()

    def shape_of(plane_name: str):
        return geom[plane_name.rsplit(".", 1)[-1]]

    placed = _allocate_planes(root, 0, 1, shape_of)
    assert placed == 4, placed
    experts = root.layers[0].mlp.experts
    assert tuple(experts.w13_weight.shape) == (1, 36, 163840), tuple(experts.w13_weight.shape)
    assert tuple(experts.w2_weight.shape) == (1, 40, 73728), tuple(experts.w2_weight.shape)
    for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
        assert getattr(experts, name).dtype == torch.int16, (name, getattr(experts, name).dtype)


def test_dense_names_excludes_the_pool_modalities_and_the_wrapper():
    index = {
        "embed.weight": "a",
        "head.weight": "a",
        "norm.weight": "a",
        "layers.0.ffn.experts.0.w1.weight": "a",
        "layers.0.engram.embed.weight": "a",
        "layers.0.engram.wkv.weight": "a",
        "layers.0.attn.wq_a.weight": "a",
        "vision.patch_embed.proj.weight": "a",
        "image_end": "a",
        "aligner.w1.weight": "a",
        "mtp.fc.weight": "a",
    }
    text = dense_names(index, vision=False)
    assert "layers.0.attn.wq_a.weight" in text
    # The wrapper-level tensors are placed by `place_wrapper_level`, never by the plan, so they are out of this set in
    # both modes - with a vision tower they are loaded, just not through `assign`.
    for name in ("head.weight", "layers.0.ffn.experts.0.w1.weight", "layers.0.engram.embed.weight",
                 "vision.patch_embed.proj.weight", "image_end", "aligner.w1.weight", "mtp.fc.weight"):
        assert name not in text, name
        assert name not in dense_names(index, vision=True), name
    # Engram projections follow the model: a build without engram layers must not select them
    assert "layers.0.attn.wq_a.weight" in dense_names(index, vision=False, engram=False)
    assert "layers.0.engram.wkv.weight" not in dense_names(index, vision=False, engram=False)
    assert "layers.0.engram.wkv.weight" in dense_names(index, vision=False, engram=True)


def test_vision_names_map_onto_this_ports_vit():
    # sglang's VisionAttention is built with use_qkv_parallel, so the projections are qkv_proj/proj
    assert vision_name("vision.blocks.3.attn.wqkv.weight") == "vision.blocks.3.attn.qkv_proj.weight"
    assert vision_name("vision.blocks.3.attn.wqkv.bias") == "vision.blocks.3.attn.qkv_proj.bias"
    assert vision_name("vision.blocks.3.attn.wo.weight") == "vision.blocks.3.attn.proj.weight"
    # The attention-output bias has no counterpart on the port's projection, so it goes to the wrapper's out_bias
    assert vision_name("vision.blocks.3.attn.wo.bias") == "vision.blocks.3.attn.out_bias"
    # Everything else agrees name for name
    for name in ("vision.patch_embed.proj.weight", "vision.norm.weight", "vision.blocks.0.mlp.w1.weight",
                 "vision.blocks.0.norm1.weight"):
        assert vision_name(name) == name



if __name__ == "__main__":
    test_geometry_is_the_prepared_layout()
    test_allocation_replaces_the_planes_and_is_readable()
    test_dense_names_excludes_the_pool_modalities_and_the_wrapper()
    test_vision_names_map_onto_this_ports_vit()
    print("test_raw_planes: 4 passed")
