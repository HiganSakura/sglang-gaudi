"""install_expert_pool: the DP-X cache built from the shard and bound onto the model's layers.

This is the call the DSV4.1 preload makes between loading the weights and building the MoE operators, so the checks are
about its guards and its one effect: on a DP-X layout it allocates the slot pool, binds every layer with expert planes
to typed views of it, and registers itself; on anything else it returns None and changes nothing.

A synthetic shard in prepared_load's format stands in for the real artifact, and the model is two bare
``nn.Module``s with expert planes - no checkpoint, no card, no operator.
"""

import json
import os
import pathlib
import struct
import sys
import tempfile

# Before torch: the HPU runtime reads these when it initialises, and this test imports moe (which touches the compile
# path), so an in-process setting after `import torch` is too late and the first device op tries to compile a graph.
os.environ["PT_HPU_RECIPE_CACHE_CONFIG"] = "/tmp/hpu_test_recipes,false,16384,false"
os.environ["PT_HPU_LAZY_MODE"] = "0"
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")
sys.path.insert(0, str(pathlib.Path.home() / "Dev/sglang-gaudi/python"))

import torch
from torch import nn

from sglang.srt.hardware_backend.hpu.dsv4.host_tier import (
    EXPERT_PLANE_NAMES,
    dpx_active,
    dpx_plane_experts,
    install_expert_pool,
)

EXPERTS, LAYERS = 4, 2
SHAPES = ((2, 3), (2, 2), (1, 2), (1, 1))  # w13, w2 and the two scale planes, in EXPERT_PLANE_NAMES' order
WIDTHS = tuple(2 * int(torch.tensor(shape).prod().item()) for shape in SHAPES)  # int16 payload


def write_shard(path, *, layers, experts):
    header, payload = {}, b""
    for layer in range(layers):
        for template, shape, width in zip(EXPERT_PLANE_NAMES, SHAPES, WIDTHS):
            name = template.format(layer=layer)
            raw = bytes(((layer * 7 + expert) % 256) for expert in range(experts) for _ in range(width))
            begin = len(payload)
            payload += raw
            header[name] = {"dtype": "I16", "shape": [experts, *shape], "data_offsets": [begin, len(payload)]}
    blob = json.dumps(header).encode()
    pathlib.Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + payload)


class _MoE(nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id
        # placeholders of the shard's shape: what the loader would have written
        self.w13_weight = torch.zeros((EXPERTS, *SHAPES[0]), dtype=torch.int16)
        self.w2_weight = torch.zeros((EXPERTS, *SHAPES[1]), dtype=torch.int16)
        self.w13_weight_scale_inv = torch.zeros((EXPERTS, *SHAPES[2]), dtype=torch.int16)
        self.w2_weight_scale_inv = torch.zeros((EXPERTS, *SHAPES[3]), dtype=torch.int16)


class _Model(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.blocks = nn.ModuleList([_MoE(index) for index in range(layers)])


with tempfile.TemporaryDirectory() as directory:
    shard = f"{directory}/pp0-tp0.safetensors"
    write_shard(shard, layers=LAYERS, experts=EXPERTS)

    # --- the budget, not the replica count, decides ------------------------------------------------
    # A single replica needs the cache as much as eight do (one card cannot hold the checkpoint's planes), so a
    # positive budget installs at any dp_size and a zero budget installs nothing.
    model = _Model(LAYERS)
    before = model.blocks[0].w13_weight
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "0"
    try:
        assert install_expert_pool(model, prepared_dir=directory, dp_size=1) is None
        assert model.blocks[0].w13_weight is before, "a zero budget must not be rebound"
    finally:
        os.environ.pop("SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB", None)
    print("a zero budget installs nothing and changes nothing, whatever the replica count")

    # --- no artifact is a no-op, not a crash -------------------------------------------------------------
    assert install_expert_pool(model, prepared_dir="", dp_size=8) is None
    empty = tempfile.mkdtemp()
    assert install_expert_pool(model, prepared_dir=empty, dp_size=8) is None, "an empty directory has no shard"
    print("a DP-X layout with no shard returns None instead of failing a boot")

    # --- DP-X binds every layer to the pool ---------------------------------------------------------------
    model = _Model(LAYERS)
    runtime = install_expert_pool(model, prepared_dir=directory, dp_size=8, card=0)
    assert runtime is not None
    assert runtime.store.slots >= EXPERTS, runtime.store.slots
    for index, block in enumerate(model.blocks):
        view = block.w13_weight
        assert tuple(view.shape) == (runtime.store.slots, *SHAPES[0]), (index, view.shape)
        assert view.dtype == torch.int16
        # the view the layer holds must be the store's own buffer for that layer, not a copy
        assert view.untyped_storage().data_ptr() == runtime.store.device_buffers[0][index].untyped_storage().data_ptr()
        assert getattr(block, "_dsv41_weights_prepared", False)
    print(f"DP-X binds {LAYERS} layers to a {runtime.store.slots}-slot pool, as typed views of its own storage")

    # admitting an expert writes through to what the layer now reads
    runtime.store.fetch(0, [2])
    slot = int(runtime.store.slot_of[0, 2].item())
    expect = (0 * 7 + 2) % 256
    written = int(model.blocks[0].w13_weight.view(torch.uint8)[slot].reshape(-1)[0])
    assert written == expect, (written, expect)
    print("a page admitted after the install is visible in the layer's plane")

# --- the number create_weights needs, from the shards rather than the model --------------------------------
# create_weights runs before the model exists, so the layer count has to come from the artifact: two stages of two
# layers each is four layers, and a page is the four planes' int16 width.
import shutil

two_stage = tempfile.mkdtemp()
write_shard(f"{two_stage}/pp0-tp0.safetensors", layers=2, experts=EXPERTS)
write_shard(f"{two_stage}/pp1-tp0.safetensors", layers=2, experts=EXPERTS)
os.environ["SGLANG_HPU_DSV41_DP_SIZE"] = "4"
os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "0.000001"  # 1 KB: enough for a few pages over 4 layers
try:
    count = dpx_plane_experts(EXPERTS - 1, directory=two_stage)
    assert count is not None and 1 <= count <= EXPERTS - 1, count
    page = sum(WIDTHS)
    # 1 KB over 4 layers with a page of sum(WIDTHS) bytes: the number the arithmetic gives, and nothing larger
    assert count == max(1, min(int((1e6 / 4) // page), EXPERTS - 1)), count
    print(f"create_weights' number comes from the shards: {count} of {EXPERTS - 1} experts a layer")

    # a zero budget is None, so the checkpoint allocation is untouched (the replica count is not the switch)
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "0"
    assert dpx_plane_experts(EXPERTS, directory=two_stage) is None
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "0.000001"
    # and so is a layout with no artifact
    os.environ["SGLANG_HPU_DSV41_DP_SIZE"] = "4"
    assert dpx_plane_experts(EXPERTS, directory="") is None
    print("a zero budget and a missing artifact both answer None")
finally:
    os.environ.pop("SGLANG_HPU_DSV41_DP_SIZE", None)
    os.environ.pop("SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB", None)
    shutil.rmtree(two_stage, ignore_errors=True)

# --- the two questions the loader and the quant method ask ------------------------------------------------
own_dir = tempfile.mkdtemp()
write_shard(f"{own_dir}/pp0-tp0.safetensors", layers=LAYERS, experts=EXPERTS)
os.environ["SGLANG_HPU_DSV41_DP_SIZE"] = "4"
try:
    assert dpx_active(own_dir) is True, "a DP-X layout with a shard is active"
    assert dpx_active("") is False, "no artifact is not active"
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "0"
    assert dpx_active(own_dir) is False, "a zero budget is not active"
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "1.0"
    print("dpx_active answers the loader's yes/no from the layout and the artifact")

    # the cache must not confuse two expert counts: the same directory with 3 experts and with 300 gives each its own
    os.environ["SGLANG_HPU_DSV41_DP_SIZE"] = "4"
    os.environ["SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB"] = "1.0"
    few = dpx_plane_experts(3, directory=own_dir)
    many = dpx_plane_experts(300, directory=own_dir)
    assert few == 3, few
    assert many == 300, many
    print(f"the same budget over 4 layers answers {few} for 3 experts and {many} for 300: the cache keeps them apart")
finally:
    os.environ.pop("SGLANG_HPU_DSV41_DP_SIZE", None)
    os.environ.pop("SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB", None)
    shutil.rmtree(own_dir, ignore_errors=True)

# --- one allocation: the pool's buffers are the layers' planes -----------------------------------------
# The failure this fixes was two allocations of the same 64 GB (SERVING_PERFORMANCE.md 523): create_weights sized the
# planes, then the store allocated buffers of the same width and viewed over them.  A supplied buffer must be used as
# given - same storage, no copy - and a wrong-shaped one must be refused.
from sglang.srt.hardware_backend.hpu.dsv4.host_tier import ExpertPageStore

PLANE_BYTES = 8
provided = [torch.zeros((EXPERTS, PLANE_BYTES), dtype=torch.uint8) for _ in range(LAYERS)]
store = ExpertPageStore(
    # a host source with real bytes, so "the admit landed" is observable rather than a copy of zeros
    host_source=[torch.full((EXPERTS, 8), 7, dtype=torch.uint8) for _ in range(LAYERS)],
    layers=LAYERS, experts_per_layer=EXPERTS, slots=EXPERTS, expert_bytes=8,
    device_buffers=(provided,),
)
assert store.device_buffers[0][0].data_ptr() == provided[0].data_ptr(), "the store must use the given buffer"
store.fetch(0, [1])
assert store.device_buffers[0][0][0].any(), "an admit must land in the supplied buffer"
print("a supplied buffer is the pool's storage: no second allocation, no copy")

bad = [torch.zeros((EXPERTS, 4), dtype=torch.uint8) for _ in range(LAYERS)]
try:
    ExpertPageStore(host_source=[torch.zeros((EXPERTS, 8), dtype=torch.uint8) for _ in range(LAYERS)],
                    layers=LAYERS, experts_per_layer=EXPERTS, slots=EXPERTS, expert_bytes=8,
                    device_buffers=(bad,))
except ValueError as exc:
    assert "buffer" in str(exc), exc
else:
    raise AssertionError("a buffer of the wrong width was accepted")
print("a buffer that does not match the page width is refused")


# --- a second install keeps the pool that is bound ------------------------------------------------------
# The loader's raw path installs, and the attention backend's preload installs again.  Installing twice used to build a
# second store, rebind the layers to it, and leave `model._dsv41_expert_runtime` pointing at the first - so the tiles filled
# one store while the status publish read the other (SERVING_PERFORMANCE.md 597).
with tempfile.TemporaryDirectory() as directory:
    shard = f"{directory}/pp0-tp0.safetensors"
    write_shard(shard, layers=LAYERS, experts=EXPERTS)
    model = _Model(LAYERS)
    first = install_expert_pool(model, prepared_dir=directory, dp_size=1, card=0)
    assert first is not None
    bound = model.blocks[0].w13_weight
    second = install_expert_pool(model, prepared_dir=directory, dp_size=1, card=0)
    assert second is first, "a second install must keep the pool the layers are bound to"
    assert model._dsv41_expert_runtime is first
    assert model.blocks[0].w13_weight.untyped_storage().data_ptr() == bound.untyped_storage().data_ptr()
print("a second install keeps the pool that is bound")
