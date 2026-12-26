#!/usr/bin/env python3
"""Compile a declaration and launch it, in one process, with no serialization.

Serialization is where this path kept failing: a recipe is only readable by the
Synapse that wrote it (`synRecipeDeSerialize`, status 26), and the installed
`json_tests` will not run against the driver that can launch. So the graph is
built here instead -- `synTensorHandleCreate`, `synNodeCreateWithId`,
`synGraphCompile` -- and launched with whatever `synLaunch` the loaded driver
provides.

Both halves are ctypes, both use the same handle, and nothing crosses a version
boundary.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

_HABANA_DIM_MAX = 25
_DATA_TENSOR = 0
_DRAM_TO_HOST = 1
_HOST_TO_DRAM = 0
_SYN_DEVICE_GAUDI2 = 4
_SUCCESS = 0

# synDataType is bit flags, not a sequence: int8 = 1 << 0, bf16 = 1 << 1,
# f32 = 1 << 2, int16 = 1 << 3, int32 = 1 << 4, uint8 = 1 << 5.
_DT_I8 = 1 << 0
_DT_BF16 = 1 << 1
_DT_F32 = 1 << 2
_DT_I16 = 1 << 3
_DT_I32 = 1 << 4
_DT_U8 = 1 << 5
_DT_FP8_143 = 1 << 13

#: Bytes per element, by the `synDataType` flag the recipe reports.
_DT_WIDTH = {_DT_I8: 1, _DT_BF16: 2, _DT_F32: 4, _DT_I16: 2, _DT_I32: 4,
             _DT_U8: 1, _DT_FP8_143: 1}

def _tensor_bytes(t: dict) -> int:
    """The byte size of a tensor, from its declared max shape."""
    _, width = _DTYPES.get(t["dtype"], (_DT_BF16, 2))
    extent = 1
    for _d in (t.get("max_shape") or [1]):
        extent *= _d
    return extent * width


_DTYPES = {
    "bf16": (_DT_BF16, 2),
    "f32": (_DT_F32, 4),
    "float32": (_DT_F32, 4),
    "i16": (_DT_I16, 2),
    "int16": (_DT_I16, 2),
    "i32": (_DT_I32, 4),
    "int32": (_DT_I32, 4),
    "u8": (_DT_U8, 1),
    "uint8": (_DT_U8, 1),
    "i8": (_DT_I8, 1),
    "int8": (_DT_I8, 1),
    "fp8_143": (_DT_FP8_143, 1),
    "fp8_143_t": (_DT_FP8_143, 1),
}


#: synHostMap and synMemCopyAsync both work in whole pages.
PAGE = 4096

#: `ENQUEUE_TENSOR_NAME_MAX_SIZE` from synapse_common_types.h.
_TENSOR_NAME_MAX = 1024

#: The checkpoint's own name for each recipe tensor, minus the layer prefix.
#: A copy of `load_real_weights.CHECKPOINT_NAMES`, kept here so that nothing in
#: this file imports a sglang module -- **`sglang.srt.hardware_backend.hpu`
#: imports `habana_frameworks.torch`, which acquires the device, and this
#: process has to own it.**
_CHECKPOINT_NAMES = {
    "weights.wq_a": "attn.wq_a.weight", "weights.wq_b": "attn.wq_b.weight",
    "weights.wkv": "attn.wkv.weight", "weights.wo_a": "attn.wo_a.weight",
    "weights.wo_b": "attn.wo_b.weight", "weights.q_norm": "attn.q_norm.weight",
    "weights.kv_norm": "attn.kv_norm.weight", "weights.attn_sink": "attn.attn_sink",
    "hc_attn_fn": "hc_attn_fn", "hc_attn_scale": "hc_attn_scale",
    "hc_attn_base": "hc_attn_base", "hc_ffn_fn": "hc_ffn_fn",
    "hc_ffn_scale": "hc_ffn_scale", "hc_ffn_base": "hc_ffn_base",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate.weight": "ffn.gate.weight",
}
_FP8 = ("float8_e4m3fn", "float8_e5m2")
_ATTN_TP, _HEADS, _HEAD_DIM, _O_GROUPS, _O_RANK = 8, 64, 512, 8, 1024


def _dequant_block_fp8(weight, scale_inv, block_size=(32, 32)):
    """Block-FP8 to bf16, **on the host**.

    Inlined from `dsv4/weights.py` rather than imported, so that this process
    imports no sglang module. The cast is exact on the CPU and wrong on the
    device for every encoding of magnitude 256 or more, which the checkpoint
    uses.
    """
    import torch as _t
    rows, columns = weight.shape
    br, bc = block_size
    if rows % br or columns % bc:
        raise ValueError("FP8 weight is not aligned to its block size")
    scale = (scale_inv.to("cpu").reshape(rows // br, columns // bc).float())
    scale = scale.repeat_interleave(br, 0).repeat_interleave(bc, 1)
    return (weight.to("cpu").float() * scale).to(_t.bfloat16)


def _slice_for_rank(name, weight, rank=0):
    """The whole-model weight, cut to the recipe's per-rank shape."""
    import torch as _t
    local = _HEADS // _ATTN_TP
    if name == "weights.wq_b":
        return weight[rank * local * _HEAD_DIM:(rank + 1) * local * _HEAD_DIM]
    if name == "weights.wo_a":
        blocks = weight.reshape(_O_GROUPS, _O_RANK, _O_GROUPS, _HEAD_DIM)
        kept = _t.stack([blocks[g, :, g, :] for g in range(_O_GROUPS)], dim=0)
        return kept.reshape(_O_GROUPS * _O_RANK, _HEAD_DIM)
    if name == "weights.attn_sink":
        return weight[rank * local:(rank + 1) * local]
    return weight


def _load_layer(checkpoint, weight_map, layer, rank=0):
    """One layer's weights, dequantized and sliced, keyed by recipe name."""
    import torch as _t
    from safetensors import safe_open
    by_shard: dict = {}
    for recipe_name, ckpt_name in _CHECKPOINT_NAMES.items():
        key = f"layers.{layer}.{ckpt_name}"
        by_shard.setdefault(weight_map[key], []).append((recipe_name, key))
    out: dict = {}
    for shard, entries in sorted(by_shard.items()):
        with safe_open(str(checkpoint / shard), framework="pt") as handle:
            for recipe_name, key in entries:
                weight = handle.get_tensor(key)
                if str(weight.dtype).replace("torch.", "") in _FP8:
                    scale = handle.get_tensor(key.replace(".weight", ".scale"))
                    weight = _dequant_block_fp8(weight, scale)
                out[recipe_name] = _slice_for_rank(recipe_name, weight, rank)
    return out

# synGeometryType
_MIN_SIZES, _MAX_SIZES, _DIMS = 0, 1, 2

# synDataType. **These are bit flags, not a sequence**, so the obvious
# small-integer guesses are wrong in a way that reads as a node problem: bf16 is
# 1<<1 and 7 is not a valid encoding at all.



class Geometry(ctypes.Structure):
    _fields_ = [("sizes", ctypes.c_uint64 * _HABANA_DIM_MAX),
                ("dims", ctypes.c_uint32)]


class FullLayout(ctypes.Structure):
    _fields_ = [("strides", ctypes.c_uint32 * _HABANA_DIM_MAX),
                ("deviceDataType", ctypes.c_int)]


class LaunchInfoExt(ctypes.Structure):
    """`synLaunchTensorInfoExt` as the **installed** header declares it.

    ```c
    typedef struct {
        const char*     tensorName;                  // @0
        uint64_t        pTensorAddress;              // @8
        synTensorType   tensorType;                  // @16
        TSize           tensorSize[HABANA_DIM_MAX];   // @24
        uint64_t        tensorId;                    // @224
    } synLaunchTensorInfoExt;                        // 232 bytes
    ```

    Verified with `offsetof` against `/usr/include/habanalabs`: 232 bytes, those
    offsets, and `tensorName` **is a pointer**. An earlier attempt "corrected"
    this to a 1024-byte inline array on the strength of the source checkout's
    header, which is five releases newer and declares the field differently.
    **The installed header is the one that describes the library being called.**
    """

    _fields_ = [
        ("tensorName", ctypes.c_char_p),
        ("pTensorAddress", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorId", ctypes.c_uint64),
    ]


class RetrievedLaunchInfo(ctypes.Structure):
    """`synRetrievedLaunchTensorInfo`, as the installed header declares it.

    **Note this one's `tensorName` is a 1024-byte inline array, while
    `synLaunchTensorInfoExt`'s is a pointer.** Two structs, the same field name,
    declared differently -- and the source checkout's header is not a guide to
    either, being five releases newer. These offsets come from `offsetof`
    against `/usr/include/habanalabs`: name @0, tensorId @1024, tensorType @1032,
    tensorSectionId @1476, tensorOffsetInSection @1480, size 1536.
    """

    _fields_ = [
        ("tensorName", ctypes.c_char * _TENSOR_NAME_MAX),
        ("tensorId", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorDataType", ctypes.c_int),
        ("tensorDims", ctypes.c_uint32),
        ("tensorMaxSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorMinSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorPermutation", ctypes.c_uint8 * _HABANA_DIM_MAX),
        ("tensorSectionId", ctypes.c_uint32),
        ("tensorOffsetInSection", ctypes.c_uint64),
        ("isInput", ctypes.c_uint8),
        ("reserved", ctypes.c_uint32 * 10),
    ]


def _init_bridge(verbose: bool = True):
    """Let the bridge initialise the device, then use raw Synapse on it.

    **This is why the path faulted for fifty rounds.** Raw `synInitialize` plus
    `synDeviceAcquireByDeviceType` leaves a device on which one
    `synMemCopyAsync` succeeds and the second faults. On this same host the
    bridge does sixteen copies and a 13.6 MB transfer without faulting, and
    `synDeviceAcquireByDeviceType` afterwards returns `synDeviceAlreadyAcquired`.

    So the device is not broken and never was: it was initialised by the wrong
    code. The bridge does that setup, this process borrows the device, and the
    buffers are HPU tensors because raw `synDeviceMalloc` against a bridge-owned
    device returns `synFail`.
    """
    import torch
    import habana_frameworks.torch  # noqa: F401

    # **`import` is not initialisation.** The bridge initialises lazily, on the
    # first HPU operation, and it must do so *before* raw Synapse acquires the
    # device -- otherwise it fails with `synStatus=20 [Device already acquired]`
    # at its first tensor. One byte is enough to force it.
    probe = torch.zeros(1, dtype=torch.uint8, device="hpu")
    if verbose:
        print(f"  bridge initialised: torch {torch.__version__}, "
              f"probe at {probe.data_ptr():#x}")
    return torch


def load(path: str):
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    lib.synInitialize.restype = ctypes.c_int
    lib.synInitialize.argtypes = []
    lib.synDeviceAcquireByDeviceType.restype = ctypes.c_int
    lib.synDeviceAcquireByDeviceType.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
    lib.synStreamCreateGeneric.restype = ctypes.c_int
    lib.synStreamCreateGeneric.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.c_uint]
    lib.synGraphCreate.restype = ctypes.c_int
    # The second argument is a synDeviceType, not the acquired device id.
    # Passing the id -- which is 0, synDeviceInvalid -- makes every later
    # synNodeCreateWithId fail with the generic synFail, which reads as a node
    # problem and is not one.
    # **Two arguments.** synGraphCreate takes a handle pointer and a device
    # type, and nothing else; binding it with a third makes it return a null
    # handle while reporting success, after which every node and the compile
    # fail with synFail and no explanation.
    lib.synGraphCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.synTensorHandleCreate.restype = ctypes.c_int
    lib.synTensorHandleCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int,
        ctypes.c_char_p]
    lib.synTensorSetGeometry.restype = ctypes.c_int
    lib.synTensorSetGeometry.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(Geometry), ctypes.c_int]
    # The reference marks its graph inputs and outputs external before setting
    # geometry, and nothing here did.
    lib.synTensorSetExternal.restype = ctypes.c_int
    lib.synTensorSetExternal.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.synTensorSetDeviceFullLayout.restype = ctypes.c_int
    lib.synTensorSetDeviceFullLayout.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(FullLayout)]
    lib.synSectionCreate.restype = ctypes.c_int
    lib.synSectionCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_void_p]
    # **A const tensor needs a const section.** `synTensorSetHostPtr` returns
    # `synObjectAlreadyInitialized` (5) against an ordinary one, because
    # assigning the tensor to a section initialises it. The vendor's launcher
    # has a separate `ConstSectionInfo` path for exactly this, and its tests
    # call `synSectionSetConst(section, isConst)` at section creation.
    # **The recipe carries the const data.** `SECTION_DATA` returns a host
    # pointer to it and `SECTION_SIZE` its length, so the const sections can be
    # copied to the device once, at load, rather than per token.
    #
    # `synSectionProp`: SECTION_SIZE, SECTION_DATA, IS_CONST.
    # **`synFailedSectionValidation` is what the driver returns when two tensors
    # in the same section are given the same or an overlapping address.**
    # `test_recipe.cpp` demonstrates exactly that: it duplicates
    # `launchTensors[3].pTensorAddress = launchTensors[2].pTensorAddress` and
    # expects this status, under `CHECK_SECTION_OVERLAP_CHECK`.
    # **The Ext-shaped launch the system driver actually has.** `synLaunch` is
    # deprecated and allocates recipe memory itself, so a caller cannot hand it
    # the const sections' addresses -- which is what the vendor's own launcher
    # does before launching (`downloadConstSectionDataToDevice`). This variant
    # takes `synLaunchTensorInfoExt*`, and the installed header declares it.
    # **The variant json_tests itself references** (`U synLaunchWithExternalEvents`
    # in its dynamic symbol table). It is the only launch that takes event
    # handles, and `stream_compute_scal.cpp` handles synFailedSectionValidation
    # specially on the compute path -- so an event-carrying launch may be the
    # one that is expected.
    lib.synLaunchWithExternalEvents.restype = ctypes.c_int
    lib.synLaunchWithExternalEvents.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(LaunchInfoExt), ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32, ctypes.c_uint32]
    lib.synEventRecord.restype = ctypes.c_int
    lib.synEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.synStreamWaitEvent.restype = ctypes.c_int
    lib.synStreamWaitEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_uint32]
    lib.synEventCreate.restype = ctypes.c_int
    lib.synEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.c_uint32, ctypes.c_uint32]
    lib.synLaunchWithExternalEventsExt.restype = ctypes.c_int
    lib.synLaunchWithExternalEventsExt.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(LaunchInfoExt), ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32, ctypes.c_uint32]
    lib.synRecipeDeSerialize.restype = ctypes.c_int
    lib.synRecipeDeSerialize.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                         ctypes.c_char_p]
    lib.synRecipeSerialize.restype = ctypes.c_int
    lib.synRecipeSerialize.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.synConfigurationGet.restype = ctypes.c_int
    lib.synConfigurationGet.argtypes = [ctypes.c_char_p, ctypes.c_char_p,
                                        ctypes.c_size_t]
    lib.synConfigurationSet.restype = ctypes.c_int
    lib.synConfigurationSet.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    # **How many tensors the launch array must cover.** `test_recipe.cpp` shows
    # that `synFailedSectionValidation` is what an array covering too few
    # produces, and this is the call that says how many are needed.
    # **The sizes the recipe declares.** This path passed a guessed workspace (a
    # 1 MiB tensor) or zero, and never asked the recipe. `synRecipeAttribute`:
    # WORKSPACE_SIZE, CONST_SECTIONS_SIZE, DEVICE_MEMORY_SIZE.
    # **The real signature, which is not `(recipe, attr, &value)`:**
    #   synRecipeGetAttribute(uint64_t* retVal, const synRecipeAttribute* attrs,
    #                         unsigned querySize, synRecipeHandle recipe)
    # It is a batch query -- `retVal` is an array of `querySize` answers. Calling
    # it the other way round made it write to the recipe handle and segfault.
    lib.synHostFree.restype = ctypes.c_int
    lib.synHostFree.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                                ctypes.c_uint32]
    lib.synHostMalloc.restype = ctypes.c_int
    lib.synHostMalloc.argtypes = [ctypes.c_uint32, ctypes.c_uint64,
                                  ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.synRecipeGetAttribute.restype = ctypes.c_int
    lib.synRecipeGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint32, ctypes.c_void_p]
    lib.synTensorRetrieveIds.restype = ctypes.c_int
    lib.synTensorRetrieveIds.argtypes = [ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_char_p),
                                         ctypes.POINTER(ctypes.c_uint64),
                                         ctypes.c_uint32]
    lib.synTensorRetrieveLaunchAmount.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchAmount.argtypes = [ctypes.c_void_p,
                                                  ctypes.POINTER(ctypes.c_uint32)]
    lib.synTensorRetrieveLaunchIds.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchIds.argtypes = [ctypes.c_void_p,
                                               ctypes.POINTER(ctypes.c_uint64),
                                               ctypes.c_uint32]
    lib.synTensorRetrieveLaunchInfoByIdExt.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchInfoByIdExt.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(RetrievedLaunchInfo)]
    lib.synRecipeSectionGetProp.restype = ctypes.c_int
    lib.synRecipeSectionGetProp.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64)]
    lib.synRecipeSectionHostBuffersClear.restype = ctypes.c_int
    lib.synRecipeSectionHostBuffersClear.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
    lib.synSectionSetPersistent.restype = ctypes.c_int
    lib.synSectionSetPersistent.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.synSectionSetConst.restype = ctypes.c_int
    lib.synSectionSetConst.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.synTensorAssignToSection.restype = ctypes.c_int
    lib.synTensorAssignToSection.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.synNodeCreateWithId.restype = ctypes.c_int
    # Explicit, because without argtypes ctypes marshals by Python type and the
    # tensor lists are the arguments that matter. **Three of the six wrong
    # constants in this path were argument marshalling**; naming every type
    # removes the guesswork.
    lib.synNodeCreateWithId.argtypes = [
        ctypes.c_void_p,                       # graph
        ctypes.POINTER(ctypes.c_void_p),       # inputs
        ctypes.POINTER(ctypes.c_void_p),       # outputs
        ctypes.c_uint32,                       # numberInputs
        ctypes.c_uint32,                       # numberOutputs
        ctypes.c_void_p,                       # pUserParams
        ctypes.c_uint,                         # paramsSize
        ctypes.c_char_p,                       # pGuid
        ctypes.c_char_p,                       # pName
        ctypes.POINTER(ctypes.c_uint64),       # nodeUniqueId
        ctypes.POINTER(ctypes.c_char_p),       # inputLayouts
        ctypes.POINTER(ctypes.c_char_p),       # outputLayouts
    ]
    lib.synGraphCompile.restype = ctypes.c_int
    # The fourth argument is a build-log buffer. Passing NULL loses the reason
    # the compile failed; the buffer is where the compiler writes it.
    lib.synGraphCompile.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
        ctypes.c_char_p]
    # synGraphCompileV2 returns an error object instead of a build log, and the
    # object carries a message. When the first one fails silently, this is the
    # call that says why.
    # **Optional.** The staged runtime is Synapse 1.14.0.2 and does not export
    # V2 at all, while the system driver does. Bind what the library has.
    have_v2 = hasattr(lib, "synGraphCompileV2")
    if have_v2:
        lib.synGraphCompileV2.restype = ctypes.c_int
        lib.synGraphCompileV2.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p)]
    # The error API shipped with V2 and only exists where V2 does, so it is
    # bound only when present.
    if have_v2:
        lib.synErrorGetMessageLength.restype = ctypes.c_int
        lib.synErrorGetMessageLength.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.synErrorGetMessage.restype = ctypes.c_int
        lib.synErrorGetMessage.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.synErrorGetStatus.restype = ctypes.c_int
        lib.synErrorGetStatus.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.synErrorDestroy.restype = ctypes.c_int
        lib.synErrorDestroy.argtypes = [ctypes.c_void_p]
    lib.synDeviceMalloc.restype = ctypes.c_int
    lib.synDeviceMalloc.argtypes = [
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64)]
    lib.synStreamSynchronize.restype = ctypes.c_int
    lib.synMemCopyAsync.restype = ctypes.c_int
    # **`argtypes` is not optional.** Without it ctypes marshals a Python int as
    # a 32-bit C `int`, so a device address like `0x10016001782c8000` is
    # truncated before it reaches the driver, which answers
    # `synMappingNotFound` (34). Every address in this file is a Python int.
    lib.synMemCopyAsync.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                    ctypes.c_uint64, ctypes.c_uint64,
                                    ctypes.c_int]
    # **The upload path.** `synTensorSetHostPtr` sets a tensor as const --
    # "static data, such as weights or an embedding table" -- and Synapse copies
    # it internally, with no user DMA. The vendor's launcher keeps a separate
    # `downloadConstSectionDataToDevice` for exactly this, and `perf_tests.cpp`
    # and `test_recipe_interface.cpp` both call it for any tensor with a host
    # buffer. Everything here went through `synMemCopyAsync` instead, because the
    # declarations mark every tensor `is_const: False`.
    lib.synTensorSetHostPtr.restype = ctypes.c_int
    lib.synTensorSetHostPtr.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_bool]
    lib.synHostMap.restype = ctypes.c_int
    # Pinned host memory. The reference (`perf_tests.cpp`) allocates every tensor
    # that crosses the bus this way rather than mapping a buffer -- and mapping
    # one fails with synMappingNotFound for anything large.
    lib.synHostFree.restype = ctypes.c_int
    lib.synHostFree.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                                ctypes.c_uint32]
    lib.synHostMalloc.restype = ctypes.c_int
    lib.synHostMalloc.argtypes = [
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p)]
    lib.synHostFree.restype = ctypes.c_int
    lib.synHostFree.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
    # The launch. synLaunchExt is the one the vendor's tests use and the one the
    # staged runtime exports; the system driver only has the deprecated call, so
    # both are bound and the better one is preferred.
    for name in ("synLaunchExt", "synLaunch"):
        if hasattr(lib, name):
            fn = getattr(lib, name)
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(LaunchInfoExt), ctypes.c_uint32,
                ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32]
    return lib, have_v2



def launch_only(lib, recipe_path, num_tensors: int,
                use_bridge: bool = True, ext_launch: bool = False,
                num_events: int = 0, zero_sizes: bool = False,
                ext_events: bool = False, event_flags: int = 0,
                launch_flags: int = 0,
                already_initialised: bool = False,
                dump_const: bool = False,
                args_const_chunk: int = 1 << 20,
                arena_chunk: int = 1 << 22,
                host_arena: bool = False,
                hostmalloc_arena: bool = False) -> int:
    """Deserialize a recipe and launch it, holding no live graph.

    **The vendor runner does exactly this** -- it loads a recipe from a file and
    launches it -- and it succeeds where this path fails. This path compiles and
    launches in one process, with live tensors and live sections, and `synLaunch`
    validates against those as much as against the recipe. If this mode
    launches, that is the difference, and it is also the right architecture:
    **the recipe is the artefact, not the graph.**
    """
    # **With every operand const there is no transfer to make**, so the bridge
    # is not needed -- and if the bridge is what rejects the launch, this is
    # where that shows. Raw `synDeviceMalloc` works when the bridge has not
    # taken the device.
    # **Initialise once.** `main` may already have done it; a second
    # `synInitialize` leaves a device on which `synDeviceMalloc` fails outright.
    if use_bridge:
        torch = _init_bridge()
    else:
        torch = None
        if already_initialised:
            print("  device already initialised by the caller")
        else:
            rc_i = lib.synInitialize()
            print(f"  no bridge: raw initialisation, synInitialize {rc_i}")
            if rc_i != _SUCCESS:
                return 1

    recipe2 = ctypes.c_void_p()
    rc_d = lib.synRecipeDeSerialize(ctypes.byref(recipe2), str(recipe_path).encode())
    print(f"  launch-only: deserialize {rc_d}, recipe "
          f"{recipe2.value if recipe2 else None}")
    if rc_d != _SUCCESS:
        return 1
    device = ctypes.c_uint32(0)
    rc_a = lib.synDeviceAcquireByDeviceType(ctypes.byref(device),
                                            _SYN_DEVICE_GAUDI2)
    stream = ctypes.c_void_p()
    lib.synStreamCreateGeneric(ctypes.byref(stream), device, 0)
    print(f"  device {device.value} (acquire {rc_a}), stream {stream.value}")

    # **The baseline, in this process, before anything else happens.** If this
    # copy fails the difference is process state; if it succeeds the difference
    # is later. The C equivalent works.
    def _probe(label, _dev):
        _span = 1 << 20
        _d = ctypes.c_uint64(0)
        _rc_m = lib.synDeviceMalloc(_dev, _span, 0, 0, ctypes.byref(_d))
        _h = ctypes.c_void_p(0)
        _rc_h = lib.synHostMalloc(_dev, _span, 0, ctypes.byref(_h))
        _ps = ctypes.c_void_p()
        lib.synStreamCreateGeneric(ctypes.byref(_ps), _dev, 0)
        _rc_c = lib.synMemCopyAsync(_ps, _h.value, _span, _d.value, 0)
        _rc_s = lib.synStreamSynchronize(_ps)
        print(f"  probe {label}: malloc {_rc_m} hostmalloc {_rc_h} "
              f"copy {_rc_c} sync {_rc_s}")
    _probe("right after acquire", device)

    # **Ask the recipe before assuming.** The count passed on the command line
    # was a guess; this is the recipe's own answer.
    # **The real indices.** `synRecipeAttribute` is
    #   WORKSPACE_SIZE=0, NUM_PERSISTENT_TENSORS=1, HOST_MEM_SIZE=2,
    #   NUM_EXTERNAL_TENSORS=3, PERSISTENT_TENSORS_SIZE=4,
    #   CONST_SECTIONS_SIZE=5, DEVICE_MEMORY_SIZE=6
    # This path used 0/1/2 believing them to be the last three, so it read
    # WORKSPACE_SIZE as PERSISTENT_TENSORS_SIZE and HOST_MEM_SIZE as
    # DEVICE_MEMORY_SIZE -- and never read the workspace size at all.
    _ATTRS = ((0, "WORKSPACE_SIZE"), (4, "PERSISTENT_TENSORS_SIZE"),
              (5, "CONST_SECTIONS_SIZE"), (6, "DEVICE_MEMORY_SIZE"))
    _attr_ids = (ctypes.c_int * len(_ATTRS))(*[a for a, _ in _ATTRS])
    _attr_vals = (ctypes.c_uint64 * len(_ATTRS))(*[0] * len(_ATTRS))
    rc_attr = lib.synRecipeGetAttribute(_attr_vals, _attr_ids, len(_ATTRS),
                                        recipe2)
    for _i, (_a, _an) in enumerate(_ATTRS):
        print(f"  recipe attribute {_an:22} = {_attr_vals[_i]} (rc {rc_attr})")
    # The recipe's own device-memory requirement is the arena size it expects.
    recipe_mem = int(_attr_vals[3]) if rc_attr == _SUCCESS else 0
    recipe_ws = int(_attr_vals[0]) if rc_attr == _SUCCESS else 0
    # **The arena the recipe says it needs**, rather than one sized from the
    # declaration's shapes -- which is what this path had been doing.
    print(f"  recipe wants {recipe_mem} B of device memory and "
          f"{recipe_ws} B of workspace")

    amount = ctypes.c_uint32(0)
    rc_amt = lib.synTensorRetrieveLaunchAmount(recipe2, ctypes.byref(amount))
    print(f"  synTensorRetrieveLaunchAmount -> {rc_amt}, "
          f"recipe wants {amount.value} tensors (asked for {num_tensors})")
    if rc_amt == _SUCCESS and amount.value:
        num_tensors = int(amount.value)

    # **The recipe's own launch ids.** These are sparse and permuted -- stage1's
    # are 0,1,2,3,4,5,6,20,25,26,27,28,29,7,8,... -- and the vendor's array is in
    # that order. This path used `0..n-1`, so `synTensorRetrieveLaunchInfoByIdExt`
    # looked up the wrong tensors for every graph whose ids are not the identity.
    # The arithmetic graph's ids happen to be 0,1,2, which is why it launched and
    # stage1 did not.
    _ids = (ctypes.c_uint64 * num_tensors)(*[0] * num_tensors)
    rc_ids = lib.synTensorRetrieveLaunchIds(recipe2, _ids, num_tensors)
    use_ids = list(_ids) if rc_ids == _SUCCESS and any(_ids) else \
        list(range(num_tensors))
    print(f"  synTensorRetrieveLaunchIds -> {rc_ids}: {use_ids[:10]}"
          f"{' ...' if num_tensors > 10 else ''}")

    _probe("after the arena is allocated", device)

    retrieved = (RetrievedLaunchInfo * num_tensors)()
    for _n in range(num_tensors):
        retrieved[_n].tensorId = use_ids[_n]
    rc_r = lib.synTensorRetrieveLaunchInfoByIdExt(recipe2, num_tensors, retrieved)
    print(f"  synTensorRetrieveLaunchInfoByIdExt({num_tensors}): {rc_r}")

    if dump_const:
        # **Is the weight data actually in the recipe?** `SECTION_DATA` returns
        # the const section's host buffer, so this reads what the compiler baked
        # in rather than what this path thinks it uploaded.
        import numpy as _np
        _PROP_SIZE, _PROP_DATA, _PROP_IS_CONST = 0, 1, 2
        for _n in range(num_tensors):
            _sec = retrieved[_n].tensorSectionId
            _isc = ctypes.c_uint64(0)
            lib.synRecipeSectionGetProp(recipe2, _sec, _PROP_IS_CONST,
                                        ctypes.byref(_isc))
            if _isc.value != 1:
                continue
            _sz = ctypes.c_uint64(0)
            lib.synRecipeSectionGetProp(recipe2, _sec, _PROP_SIZE,
                                        ctypes.byref(_sz))
            _host = ctypes.c_uint64(0)
            lib.synRecipeSectionGetProp(recipe2, _sec, _PROP_DATA,
                                        ctypes.byref(_host))
            _nm = bytes(retrieved[_n].tensorName).split(b"\x00")[0].decode(
                errors="replace")
            if not _host.value:
                print(f"  const sec {_sec:2} {_nm:34} size {_sz.value} "
                      f"host (null)")
                continue
            _buf = (ctypes.c_ubyte * min(int(_sz.value), 64)).from_address(
                _host.value)
            _raw = bytes(_buf)
            _nz = sum(1 for _b in _raw if _b)
            print(f"  const sec {_sec:2} {_nm:34} size {_sz.value:>10} "
                  f"nonzero {_nz:>3}/{len(_raw)}  first8="
                  f"{[int(_b) for _b in _raw[:8]]}")
        return 0


    # **The `tensorId` the launch wants is the one `synTensorRetrieveIds` returns
    # for the tensor's name, not the launch id.** `test_recipe_base` does exactly
    # this, and the vendor's intercepted array confirms it: its ids are
    # 0,1,2,3,4,5,6,20,25,26,27,28,29,7,8,... where
    # `synTensorRetrieveLaunchIds` returns 0,1,2,3,... A by-name lookup is the
    # only call that produces those values.
    _names = [bytes(retrieved[_n].tensorName).split(b"\x00")[0]
              for _n in range(num_tensors)]
    _narr = (ctypes.c_char_p * num_tensors)(*_names)
    _tids = (ctypes.c_uint64 * num_tensors)(*[0] * num_tensors)
    rc_tids = lib.synTensorRetrieveIds(recipe2, _narr, _tids, num_tensors)
    print(f"  synTensorRetrieveIds -> {rc_tids}: {list(_tids)[:10]}"
          f"{' ...' if num_tensors > 10 else ''}")
    if rc_tids == _SUCCESS:
        recipe_tids = list(_tids)
    else:
        recipe_tids = None

    # **Release the const sections' host buffers.** `synRecipeSectionHostBuffersClear`
    # is "Free const-section's host-buffer": a const section whose host buffer is
    # still registered is one the launch expects the caller to supply, and one
    # whose buffers are cleared is one the recipe serves from its own device copy.
    # The vendor's launcher calls it after downloading the const data. This path
    # never did, and the arithmetic graph -- which has no const sections at all --
    # is the only one that launches.
    if rc_r != _SUCCESS:
        return 1

    _PROP_SIZE = 0
    sizes = {}
    for _n in range(num_tensors):
        _sec = retrieved[_n].tensorSectionId
        if _sec in sizes:
            continue
        _sz = ctypes.c_uint64(0)
        lib.synRecipeSectionGetProp(recipe2, _sec, _PROP_SIZE, ctypes.byref(_sz))
        # **`SECTION_SIZE` returns 0 for these sections**, so the extent has to
        # come from the tensors' own shapes. The vendor's launch spaces three
        # `f32[4,4]` sections 128 bytes apart -- 64 bytes of data, rounded up --
        # where this would otherwise place them one byte apart.
        _need = 0
        for _t in range(num_tensors):
            if retrieved[_t].tensorSectionId != _sec:
                continue
            _n = 1
            for _d in range(retrieved[_t].tensorDims):
                _n *= retrieved[_t].tensorMaxSize[_d]
            # **The width from the tensor's own datatype.** This used a fixed
            # bf16 width and then multiplied by two, so every bf16 tensor was
            # sized at 4 bytes per element -- doubled. The addresses showed it:
            # `weights.wq_a`, bf16[5120,1280] = 13,107,200 B, was followed
            # 26,214,400 B later.
            _need += _n * _DT_WIDTH.get(retrieved[_t].tensorDataType, 2)
        sizes[_sec] = max(int(_sz.value), _need, 1)
    # **Contiguous, and NOT page-rounded.** `synLaunch` intercepted in the
    # vendor's runner puts three `f32[4,4]` sections at `...c8000`, `...c8080`
    # and `...c8100` -- 128 bytes apart, their own size -- with the workspace
    # immediately after at `...c8180`. This path rounded every section up to a
    # page, so its addresses were `...8000`, `...9000`, `...a000`, and the
    # recipe rejected the launch with synFailedSectionValidation.
    off, layout = 0, {}
    for _sec in sorted(sizes):
        layout[_sec] = off
        # 128-byte alignment, which is the spacing the vendor's launch uses.
        off += ((sizes[_sec] + 127) // 128) * 128
    off = ((off + 7) // 8) * 8
    _ws_bytes = max(recipe_ws, 1 << 20)
    _total = max(off + _ws_bytes, PAGE)
    # **A host arena, mapped into the device.** `synHostMap` gives host memory a
    # device address, so the whole arena can be host memory: the launch sees a
    # device address it will accept, the const data is a `memmove` from the
    # recipe's own host buffers, and **no transfer happens at all** -- which is
    # the operation this device faults on. It also sidesteps both VA spaces,
    # because nothing is allocated from either.
    _host_arena = None
    if hostmalloc_arena:
        # **`synHostMalloc`, which is what the vendor's tests use.** It returns
        # pinned host memory that the device can reach, and
        # `perf_tests.cpp`/`scal_no_infra_dma_test.cpp` allocate their tensors
        # this way and then launch with those addresses. Unlike `synHostMap` it
        # hands back a pointer the launch may accept, and unlike
        # `synDeviceMalloc` the const data can be `memmove`'d straight into it.
        _hp = ctypes.c_void_p(0)
        rc_hm = lib.synHostMalloc(device, _total, 0, ctypes.byref(_hp))
        print(f"  synHostMalloc({_total}) -> {rc_hm} at "
              f"{_hp.value:#x}" if _hp.value else
              f"  synHostMalloc({_total}) -> {rc_hm} (null)")
        if rc_hm != _SUCCESS or not _hp.value:
            return 1
        _host_arena = _hp
    elif host_arena:
        _host_arena = ctypes.create_string_buffer(_total)
        _mapped = lib.synHostMap(device, _total,
                                 ctypes.cast(_host_arena, ctypes.c_void_p))
        _mapped_addr = ctypes.cast(_host_arena, ctypes.c_void_p).value
        print(f"  host arena: {_total} B at {_mapped_addr:#x}, "
              f"synHostMap {_mapped}")
    # **Allocated in chunks, because one large `synDeviceMalloc` fails.** The
    # 31 MB stage1 arena returns `synFail` (26) and leaves the address at 0 --
    # which this code then used, so every section got a garbage address and the
    # launch failed validation. The 384-byte arithmetic arena allocates fine,
    # which is why only the small graph ever launched.
    #
    # The sections are laid out contiguously in one logical arena; the chunks are
    # an implementation detail of getting that much memory from a driver that
    # will not hand it over in one request.
    _CHUNK = arena_chunk
    _chunks = []
    if _host_arena is not None:
        # **Two different types reach here.** `synHostMalloc` returns a
        # `c_void_p` whose `.value` is an int; the `synHostMap` path uses
        # `create_string_buffer`, whose `.value` is **bytes**. Taking `.value`
        # blindly is why `--host-arena` had never run: `_arena_addr` then did
        # `bytes + int` and raised. Casting to `c_void_p` first gives the address
        # for both, and this is the model `declared_add.py`'s docstring describes
        # -- "no section and no workspace, and the returned tensor is read straight
        # out of the host buffer".
        _chunks = [(ctypes.cast(_host_arena, ctypes.c_void_p).value, _total)]
    elif torch is None:
        _got = 0
        while _got < _total:
            _want = min(_CHUNK, _total - _got)
            _a = ctypes.c_uint64(0)
            _rc = lib.synDeviceMalloc(device, _want, 0, 0, ctypes.byref(_a))
            if _rc != _SUCCESS or not _a.value:
                print(f"  synDeviceMalloc({_want}) -> {_rc} at {_a.value:#x} "
                      f"-- stopping after {_got}/{_total} B")
                break
            _chunks.append((_a.value, _want))
            _got += _want
        print(f"  arena: {_got} B in {len(_chunks)} chunk(s) of <= "
              f"{_CHUNK} B, wanted {_total}")
    else:
        arena_t = torch.zeros(_total, dtype=torch.uint8, device="hpu")
        _chunks = [(arena_t.data_ptr(), _total)]
        print(f"  arena: {_total} B from torch, 1 chunk")
    if not _chunks:
        print("  no arena at all")
        return 1

    def _chunk_room(_byte_off: int) -> int:
        """Bytes available in the arena chunk holding `_byte_off`.

        **A transfer must not cross a chunk boundary.** The chunked arena is
        several `synDeviceMalloc` allocations, and a copy that spans two of them
        returns `synMappingNotFound` on the destination -- which is what the
        40-copy test avoided by allocating one buffer per copy.
        """
        _o = _byte_off
        for _base, _len in _chunks:
            if _o < _len:
                return _len - _o
            _o -= _len
        return 0

    def _arena_addr(_byte_off: int) -> int:
        """The device address of a byte offset in the chunked arena."""
        _o = _byte_off
        for _base, _len in _chunks:
            if _o < _len:
                return _base + _o
            _o -= _len
        return _chunks[-1][0] + _chunks[-1][1]

    arena = _chunks[0][0]
    workspace_addr = _arena_addr(off)
    # **One normalised host-arena address.** `synHostMalloc` hands back a
    # `c_void_p` (int `.value`); the `synHostMap` path uses
    # `create_string_buffer` (bytes `.value`). Every use below wants the
    # address, so it is taken once here instead of at each site.
    _host_arena_addr = (
        ctypes.cast(_host_arena, ctypes.c_void_p).value
        if _host_arena is not None else 0
    )

    _const_ids = []
    for _n in range(num_tensors):
        _sec = retrieved[_n].tensorSectionId
        if _sec in _const_ids:
            continue
        _isc = ctypes.c_uint64(0)
        if lib.synRecipeSectionGetProp(recipe2, _sec, 2, ctypes.byref(_isc)) == _SUCCESS \
                and _isc.value == 1:
            _const_ids.append(_sec)
    if _const_ids:
        # **Copy the const data to the device before clearing the host buffers.**
        # `synRecipeSectionGetProp(SECTION_DATA)` returns the recipe's host copy
        # of a const section's data, and the vendor's launcher has
        # `downloadConstSectionDataToDevice` to put it on the card. Without that
        # step the kernels read whatever the arena holds -- zeros -- and a graph
        # with real weights and a real embedding still produces `a_query = 0`.
        _copy_stream = ctypes.c_void_p()
        lib.synStreamCreateGeneric(ctypes.byref(_copy_stream), device, 0)
        # **One host buffer, allocated once and never freed.** A fresh
        # `synHostMalloc`/`synHostFree` per chunk carried twelve sections and
        # failed on the thirteenth; the working test allocated one buffer and
        # copied forty times from it without freeing.
        _stage = ctypes.c_void_p(0)
        _stage_bytes = ((min(args_const_chunk, 1 << 20) + PAGE - 1) // PAGE) * PAGE
        _rc_st = lib.synHostMalloc(device, _stage_bytes, 0,
                                   ctypes.byref(_stage))
        print(f"  staging: synHostMalloc({_stage_bytes}) -> {_rc_st} at "
              f"{_stage.value:#x}" if _stage.value else
              f"  staging: synHostMalloc({_stage_bytes}) -> {_rc_st}")
        _total_copied = 0
        # **When the bridge is present, let torch do the transfer.** Raw
        # `synMemCopyAsync` faults this device at every chunk size tried, while
        # torch moves 16 buffers and a 13.6 MB tensor without faulting. The
        # recipe holds the const data in host buffers either way; who carries it
        # to the card is the only question.
        _use_torch = torch is not None and arena_t is not None
        for _sec in _const_ids:
            _sz = ctypes.c_uint64(0)
            lib.synRecipeSectionGetProp(recipe2, _sec, 0, ctypes.byref(_sz))
            _host = ctypes.c_uint64(0)
            lib.synRecipeSectionGetProp(recipe2, _sec, 1, ctypes.byref(_host))
            _bytes = int(_sz.value)
            if not _host.value or not _bytes:
                continue
            if _host_arena is not None:
                # **No transfer at all.** The arena is host memory and so is the
                # recipe's copy of the const data, so this is a `memmove` -- and
                # the operation this device faults on never happens.
                ctypes.memmove(_host_arena_addr + layout[_sec],
                               ctypes.c_void_p(_host.value), _bytes)
                _total_copied += _bytes
                continue
            if _use_torch:
                # **The transfer is torch's; the destination is the driver's.**
                # Torch moves the data to a device tensor of its own -- the part
                # it is good at, and the part raw `synMemCopyAsync` faults on --
                # and then a device-to-device copy puts it where the launch
                # expects it. A host-to-device copy faults; whether a
                # device-to-device one does is a different question.
                import numpy as _np2
                _src = (ctypes.c_ubyte * _bytes).from_address(_host.value)
                _np_arr = _np2.frombuffer(bytes(_src), dtype=_np2.uint8)
                _t = torch.from_numpy(_np_arr.copy()).to("hpu")
                _d2d = ctypes.c_void_p()
                lib.synStreamCreateGeneric(ctypes.byref(_d2d), device, 0)
                _rc_d = lib.synMemCopyAsync(
                    _d2d, _t.data_ptr(), _bytes,
                    _arena_addr(layout[_sec]), 3)
                lib.synStreamSynchronize(_d2d)
                print(f"    sec {_sec}: torch->device {_bytes} B, d2d rc {_rc_d}")
                if _rc_d != _SUCCESS:
                    _total_copied += 0
                    continue
                _total_copied += _bytes
                continue
            # **`synHostMalloc`, which is what the vendor's tests use.**
            # Forty consecutive copies from such a buffer into `synDeviceMalloc`
            # memory succeed, where two copies from a `create_string_buffer`
            # plus `synHostMap` fault the device. The fault that shaped this
            # whole stretch was the staging buffer, not the card.
            _off = 0
            _sent = 0
            while _off < _bytes and _stage.value:
                _chunk = min(_bytes - _off, _stage_bytes,
                             _chunk_room(layout[_sec] + _off))
                _cp = ((_chunk + PAGE - 1) // PAGE) * PAGE
                ctypes.memmove(_stage.value,
                               ctypes.c_void_p(_host.value + _off), _chunk)
                _rc_cp = lib.synMemCopyAsync(
                    _copy_stream, _stage.value, _cp,
                    _arena_addr(layout[_sec]) + _off, 0)
                _rc_s = lib.synStreamSynchronize(_copy_stream)
                if _rc_cp != _SUCCESS or _rc_s != _SUCCESS:
                    print(f"  const copy sec {_sec} off {_off} len {_cp} "
                          f"src {_stage.value:#x} dst "
                          f"{_arena_addr(layout[_sec]) + _off:#x} -> {_rc_cp} "
                          f"(sync {_rc_s})")
                    break
                _sent += _chunk
                _off += _chunk
            _total_copied += _sent
        print(f"  const data copied to the device: {_total_copied} B in "
              f"{len(_const_ids)} sections")

        _ids = (ctypes.c_uint32 * len(_const_ids))(*_const_ids)
        rc_c = lib.synRecipeSectionHostBuffersClear(recipe2, _ids, len(_const_ids))
        print(f"  synRecipeSectionHostBuffersClear({len(_const_ids)} const "
              f"sections) -> {rc_c}")
        # **Keep the addresses.** Setting them to 0 makes
        # `_addTensorSectionAddressToDB` treat the section as never given, and
        # the launch then fails for that reason instead. Cleared buffers plus
        # real addresses is the combination the vendor's launcher uses.
    else:
        print("  no const sections in this recipe")
    print(f"  recipe arena: {off} B of sections + workspace at "
          f"{workspace_addr:#x}, {len(sizes)} sections (contiguous)")

    info = (LaunchInfoExt * num_tensors)()
    ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
    names = []
    for _n in range(num_tensors):
        _nname = bytes(retrieved[_n].tensorName).split(b"\x00")[0]
        names.append(_nname)
        info[_n].tensorName = names[-1]
        _sec = retrieved[_n].tensorSectionId
        info[_n].pTensorAddress = _arena_addr(
            layout[_sec] + retrieved[_n].tensorOffsetInSection)
        info[_n].tensorType = retrieved[_n].tensorType
        info[_n].tensorId = retrieved[_n].tensorId
        if not zero_sizes:
            for _d in range(_HABANA_DIM_MAX):
                info[_n].tensorSize[_d] = retrieved[_n].tensorMaxSize[_d]
        print(f"    {names[-1].decode(errors='replace'):>10} "
              f"{info[_n].pTensorAddress:#x} sec {_sec} "
              f"size {list(retrieved[_n].tensorMaxSize)[:4]}")
    if ext_events:
        # **The sequence the vendor's tests use**, and the one part of their
        # recipe this path has never done:
        #   synEventRecord(copyDone, copyInStream);
        #   synStreamWaitEvent(computeStream, copyDone, 0);
        #   ... launch on computeStream ...
        #   synEventRecord(computeDone, computeStream);
        copy_done = ctypes.c_void_p()
        rc_e1 = lib.synEventCreate(ctypes.byref(copy_done), device, 0)
        rc_rec = lib.synEventRecord(copy_done, stream)
        rc_wait = lib.synStreamWaitEvent(stream, copy_done, 0)
        print(f"  event create {rc_e1}, record {rc_rec}, wait {rc_wait}")
        print("  using synLaunchWithExternalEvents with 0 events")
        rc = lib.synLaunchWithExternalEvents(
            stream, info, num_tensors, 0, recipe2, None, 0, 0)
        rc_rec2 = lib.synEventRecord(copy_done, stream)
        print(f"  post-launch record {rc_rec2}")
    elif num_events:
        # Each event needs its own `c_void_p` instance: `byref` on an array
        # element gives the element's value, not a ctypes object.
        _ev = [ctypes.c_void_p() for _ in range(num_events)]
        for _e, _h in enumerate(_ev):
            rc_e = lib.synEventCreate(ctypes.byref(_h), device, event_flags)
            print(f"  synEventCreate({_e}) -> {rc_e}")
        events = (ctypes.c_void_p * num_events)(*[_h.value for _h in _ev])
        # **Record them too.** The vendor's tests record an event on the copy
        # stream and make the compute stream wait on it before launching; the
        # two halves had been tried separately and never together.
        for _e, _h in enumerate(_ev):
            rc_r = lib.synEventRecord(_h, stream)
            rc_w = lib.synStreamWaitEvent(stream, _h, 0)
            print(f"  event {_e}: record {rc_r}, streamWait {rc_w} "
                  f"(handle {_h.value})")
        print(f"  using synLaunchWithExternalEvents with {num_events} events")
        rc = lib.synLaunchWithExternalEvents(
            stream, info, num_tensors, 0, recipe2, events, num_events, 0)
    elif ext_launch:
        print("  using synLaunchWithExternalEventsExt")
        rc = lib.synLaunchWithExternalEventsExt(
            stream, info, num_tensors, 0, recipe2, None, 0, 0)
    else:
        rc_l = (lib.synLaunchExt if hasattr(lib, "synLaunchExt")
                else lib.synLaunch)
        rc = rc_l(stream, info, num_tensors, workspace_addr, recipe2,
                  launch_flags)
    print(f"  launch: {rc}")
    if rc != _SUCCESS:
        return 1

    # **Read the outputs back.** A launch that returns 0 and computes zeros is
    # not a working graph, so this prints the values rather than the status.
    import numpy as _np
    _WANT = ("a_query", "a_kv", "a_qr", "a_projected", "a_projected3")
    _copy = ctypes.c_void_p()
    lib.synStreamCreateGeneric(ctypes.byref(_copy), device, 0)
    for _n in range(num_tensors):
        _name = names[_n].decode(errors="replace")
        if _name not in _WANT:
            continue
        _size = 1
        for _d in range(retrieved[_n].tensorDims):
            _size *= retrieved[_n].tensorMaxSize[_d]
        _w = _DT_WIDTH.get(retrieved[_n].tensorDataType, 2)
        _bytes = _size * _w
        _host = ctypes.create_string_buffer(_bytes + PAGE)
        rc_m = lib.synHostMap(device, _bytes + PAGE,
                              ctypes.cast(_host, ctypes.c_void_p))
        rc_c = lib.synMemCopyAsync(
            _copy, info[_n].pTensorAddress, _bytes,
            ctypes.cast(_host, ctypes.c_void_p).value, 1)
        lib.synStreamSynchronize(_copy)
        if retrieved[_n].tensorDataType == _DT_F32:
            _arr = _np.frombuffer(_host.raw[:_bytes], dtype=_np.float32)
        else:
            _arr = _np.frombuffer(_host.raw[:_bytes], dtype=_np.uint16)
        _vals = ([round(float(x), 5) for x in _arr[:6]]
                 if retrieved[_n].tensorDataType == _DT_F32
                 else [int(x) for x in _arr[:6]])
        print(f"  {_name:14} {_size:>7} elems  map {rc_m} copy {rc_c}  "
              f"first6={_vals}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("declaration", nargs="?", type=Path,
                        help="the graph declaration; optional in --launch-only")
    parser.add_argument("--library", default="/usr/lib/habanalabs/libSynapse.so")
    parser.add_argument("--input", default=None,
                        help="name=value for a float input, before the launch")
    parser.add_argument("--want", default="a_query")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="upload this checkpoint's real weights instead of zeros")
    parser.add_argument("--launch-flags", type=int, default=0,
                        help="the flags argument to the launch call")
    parser.add_argument("--hostmalloc-arena", action="store_true",
                        help="allocate the arena with synHostMalloc: pinned "
                             "host memory the device can reach, which the "
                             "vendor's own tests use for their tensors")
    parser.add_argument("--host-arena", action="store_true",
                        help="build the arena in host memory and synHostMap it, "
                             "so the const copy is a memmove and no device "
                             "transfer is needed at all")
    parser.add_argument("--arena-chunk", type=int, default=1 << 22,
                        help="bytes per synDeviceMalloc when building the arena")
    parser.add_argument("--const-chunk", type=int, default=1 << 20,
                        help="bytes per const-copy transfer")
    parser.add_argument("--dump-const", action="store_true",
                        help="print the first values of each const section's "
                             "data from the recipe")
    parser.add_argument("--no-const", action="store_true",
                        help="treat every tensor as non-const: the "
                             "single-variable test for the 37-tensor launch")
    parser.add_argument("--event-flags", type=int, default=0,
                        help="flags for synEventCreate")
    parser.add_argument("--ext-events", action="store_true",
                        help="synLaunchWithExternalEvents with no events, after "
                             "the record/wait sequence the vendor's tests use")
    parser.add_argument("--zero-sizes", action="store_true",
                        help="leave tensorSize zeroed, as the vendor's tests do")
    parser.add_argument("--events-launch", type=int, default=0,
                        help="use synLaunchWithExternalEvents with N events")
    parser.add_argument("--ext-launch", action="store_true",
                        help="use synLaunchWithExternalEventsExt, the "
                             "Ext-shaped launch the system driver exports")
    parser.add_argument("--no-bridge", action="store_true",
                        help="do not initialise the bridge: with every operand "
                             "const there is no DMA, so it is not needed")
    parser.add_argument("--launch-tensors", type=int, default=3,
                        help="how many tensors the recipe holds (launch-only)")
    parser.add_argument("--launch-only", type=Path, default=None,
                        help="skip graph creation entirely: deserialize this "
                             "recipe and launch it, in a process that holds no "
                             "live graph or sections")
    parser.add_argument("--round-trip", action="store_true",
                        help="serialize and deserialize the recipe before "
                             "launching, the way the vendor runner does")
    parser.add_argument("--launch-stream", choices=("compute", "copy", "null"),
                        default="compute",
                        help="which stream to hand to the launch")
    parser.add_argument("--serialize", type=Path, default=None,
                        help="write the compiled recipe here, so the vendor "
                             "runner can be asked to run it")
    parser.add_argument("--skip", default="",
                        help="comma list of setup steps to omit: "
                             "persistent,layout,const,node,workspace")
    parser.add_argument("--overlap-check", choices=("on", "off"), default=None,
                        help="set CHECK_SECTION_OVERLAP_CHECK explicitly")
    parser.add_argument("--host-addresses", action="store_true",
                        help="pass host addresses (what synHostMap was given) "
                             "instead of device pointers")
    parser.add_argument("--const-zero", action="store_true",
                        help="pass 0 for const tensors and let the recipe resolve")
    parser.add_argument("--const-copy", action="store_true",
                        help="copy const sections to the device instead of "
                             "passing the recipe's own address")
    parser.add_argument("--prompt-token", type=int, default=None,
                        help="bake this token's embedding row into h, on device")
    parser.add_argument("--layer", type=int, default=3,
                        help="which checkpoint layer's weights to upload")
    parser.add_argument("--stop-after", default="launch",
                        choices=("graph", "compile", "sections", "write",
                                 "launch"),
                        help="bisect the path: stop after this step")
    parser.add_argument("--fill-all", type=float, default=None,
                        help="write this value into every input tensor")
    parser.add_argument("--ones", default="pa_ones",
                        help="comma-separated inputs to set to 1.0")
    args = parser.parse_args()

    # **The library first**, so `--launch-only` can branch before a declaration
    # is required at all.
    lib, have_v2 = load(args.library)
    if args.launch_only is not None:
        return launch_only(lib, args.launch_only, args.launch_tensors,
                           use_bridge=not args.no_bridge,
                           dump_const=args.dump_const,
                       args_const_chunk=args.const_chunk,
                       arena_chunk=args.arena_chunk,
                       host_arena=args.host_arena,
                       hostmalloc_arena=args.hostmalloc_arena,
                           ext_launch=args.ext_launch,
                           num_events=args.events_launch,
                           zero_sizes=args.zero_sizes,
                           ext_events=args.ext_events,
                           event_flags=args.event_flags,
                           launch_flags=args.launch_flags)
    if args.declaration is None:
        print("  a declaration is required unless --launch-only is given")
        return 2
    decl = json.loads(args.declaration.read_text())["graphs"][0]

    launch = None
    for _name in ("synLaunchExt", "synLaunch"):
        if hasattr(lib, _name):
            launch = getattr(lib, _name)
            break
    _skip = {x.strip() for x in (args.skip or "").split(",") if x.strip()}
    print(f"  driver {args.library}"
          + (f"  skipping {sorted(_skip)}" if _skip else ""))

    # **The bridge first.** Raw initialisation gives a device on which one
    # `synMemCopyAsync` succeeds and the second faults; the bridge does sixteen
    # copies and a 13.6 MB transfer on this same host. So the bridge initialises
    # and this process borrows the device -- see `_init_bridge`.
    torch = None  # bridge already handled above

    if args.overlap_check is not None:
        _buf = ctypes.create_string_buffer(256)
        rc_get = lib.synConfigurationGet(b"CHECK_SECTION_OVERLAP_CHECK", _buf,
                                        len(_buf))
        print(f"  CHECK_SECTION_OVERLAP_CHECK was {_buf.value!r} (get {rc_get})")
        rc_set = lib.synConfigurationSet(
            b"CHECK_SECTION_OVERLAP_CHECK",
            b"true" if args.overlap_check == "on" else b"false")
        rc_get2 = lib.synConfigurationGet(b"CHECK_SECTION_OVERLAP_CHECK", _buf,
                                         len(_buf))
        print(f"  set to {args.overlap_check} (set {rc_set}), now "
              f"{_buf.value!r} (get {rc_get2})")

    # **`--no-bridge` has to apply to the whole process.** Initialising the
    # bridge here and then calling `synInitialize` again inside `launch_only`
    # leaves the device in a mixed state where `synDeviceMalloc` fails outright --
    # which is what made the chunked arena allocate 0 bytes.
    if args.no_bridge:
        print("  no bridge: raw initialisation for the whole process")
    else:
        _init_bridge()
    if args.no_bridge and lib.synInitialize() != _SUCCESS:
        print("  synInitialize failed")
        return 1
    # **The device has to be acquired either way.** Guarding this behind the
    # bridge path left `--no-bridge` with `device = 0` and no acquisition at
    # all, so `synDeviceMalloc` returned synFail for every size and the arena
    # came back empty.
    device = ctypes.c_uint32(0)
    rc_acquire = lib.synDeviceAcquireByDeviceType(ctypes.byref(device),
                                                 _SYN_DEVICE_GAUDI2)
    # 20 is `synDeviceAlreadyAcquired`, which is the expected answer once the
    # bridge holds it.
    if rc_acquire not in (_SUCCESS, 20):
        print(f"  device acquire failed: {rc_acquire}")
        return 1
    print(f"  device {device.value} (acquire {rc_acquire}"
          f"{', held by the bridge' if rc_acquire == 20 else ''})")
    stream = ctypes.c_void_p()
    lib.synStreamCreateGeneric(ctypes.byref(stream), device, 0)
    # **A separate stream for copies.** The reference keeps `m_copyInStream`
    # apart from `m_computeStream`, and a copy issued on the compute stream
    # fails with synMappingNotFound even from pinned memory.
    copy_stream = ctypes.c_void_p()
    lib.synStreamCreateGeneric(ctypes.byref(copy_stream), device, 0)
    graph = ctypes.c_void_p()
    # **Check this one.** Every later call reports synFail with no explanation
    # when it fails, and the compiler's own message for the whole graph is
    # "Current graph is nullptr" -- which says the failure is here, not there.
    graph_code = lib.synGraphCreate(ctypes.byref(graph), _SYN_DEVICE_GAUDI2)
    print(f"  synGraphCreate: {graph_code} handle {graph.value}")
    if graph_code != _SUCCESS:
        return 1
    print(f"  {len(decl['tensors'])} tensors, {len(decl['nodes'])} nodes")

    # One section per `user_mem_section_index`, created before the tensors that
    # live in it. The vendor's own tests do this and a compile reads it: the
    # section is what tells the compiler where a tensor's memory is, and it is
    # also what a launch needs to find it again.
    # Which sections hold a static weight. Computed first, because the section's
    # constness is fixed when it is created.
    _written = set()
    for _n in decl["nodes"]:
        _written |= set(_n["output_tensors"])
    _consumed = set()
    for _n in decl["nodes"]:
        _consumed |= set(_n["input_tensors"])
    # **Everything that does not change between launches is const.**
    #
    # There is no CPU path in this design. The weights are static, and so are
    # `pa_ones` (a table of ones), `native_table` (the rotary table) and, for a
    # single-token step, `positions`. Marking them const means the compiler
    # bakes them in and **no operand crosses the host bus at launch at all** --
    # which is what the vendor's `downloadConstSectionDataToDevice` exists for,
    # and what removes the host DMA path this session spent fifty rounds
    # fighting.
    _CONST_NAMES = ("weight", "hc_attn", "input_layernorm", "pa_ones",
                    "native_table", "positions")
    # `h` is the embedding row for the prompt token, baked in at compile time
    # like the weights. It is the one operand that genuinely changes per token,
    # and the checkpoints tie the LM head to this same table -- there is no
    # `lm_head.weight` in the index at all.
    if args.prompt_token is not None:
        const_names = _CONST_NAMES + ("h",)
    else:
        const_names = _CONST_NAMES
    # **`h` has to be matched exactly.** Substring matching on "h" also matches
    # `weights.wq_a`, `hc_attn_fn`, `hc_ffn_base` -- and intermediate tensors,
    # whose handles do not exist yet, so the upload dereferenced a null handle
    # and ctypes reported it as `TypeError: wrong type`.
    _EXACT = ("h",)

    # **`rmw_section` is emitted into the declaration and was never read back.**
    #
    # `emit_graph_declaration.py` writes it for every tensor and the vendor's
    # `json_tests` consumes it, but this builder ignored it, so `synSectionSetRMW`
    # has never been called on any section this tree created. A read-modify-write
    # section is one whose contents are both read and written in place -- which is
    # what an intermediate like `a_qr` is -- and a recipe that declares one and does
    # not mark it is not the recipe the declaration described.
    rmw_sections = set()
    for _t in decl["tensors"]:
        if _t.get("rmw_section"):
            rmw_sections.add((_t.get("user_mem_section_index") or [0])[0])

    const_sections = set()
    if args.no_const:
        print("  --no-const: every tensor is treated as non-const")
    for _t in decl["tensors"] if not args.no_const else []:
        if _t["name"] in _consumed and _t["name"] not in _written and any(
                _t["name"] in _EXACT or _k in _t["name"]
                for _k in const_names):
            const_sections.add((_t.get("user_mem_section_index") or [0])[0])

    sections: dict = {}
    for t in decl["tensors"]:
        index = (t.get("user_mem_section_index") or [0])[0]
        if index in sections:
            continue
        handle = ctypes.c_void_p()
        # **The descriptor is 0, not the section index.** The reference passes
        # `uint64_t sectionDescriptor = 0`; passing the index is a different
        # request, and the difference showed up four calls later as
        # `synObjectAlreadyInitialized` from the host-ptr upload.
        code = lib.synSectionCreate(ctypes.byref(handle), 0, graph)
        if code != _SUCCESS:
            print(f"  synSectionCreate({index}): {code}")
            return 1
        if "persistent" not in _skip:
            rc = lib.synSectionSetPersistent(handle, True)
            if rc != _SUCCESS:
                print(f"  synSectionSetPersistent({index}): {rc}")
                return 1
        # Constant sections hold the static weights, and the host-ptr upload
        # only works against one.
        if index in const_sections and "const" not in _skip:
            rc = lib.synSectionSetConst(handle, True)
            if rc != _SUCCESS:
                print(f"  synSectionSetConst({index}): {rc}")
                return 1
        if index in rmw_sections and "rmw" not in _skip:
            rc = lib.synSectionSetRMW(handle, True)
            if rc != _SUCCESS:
                print(f"  synSectionSetRMW({index}): {rc}")
                return 1
        sections[index] = handle
    print(f"  created {len(sections)} sections")

    # The checkpoint's weights for this layer, keyed by recipe tensor name.
    real_weights = None
    if args.checkpoint is not None and args.prompt_token is not None:
        import json as _json
        _idx = _json.loads(
            (args.checkpoint / "model.safetensors.index.json").read_text())
    if args.checkpoint is not None:
        import json as _json
        _idx = _json.loads(
            (args.checkpoint / "model.safetensors.index.json").read_text())
        real_weights = _load_layer(args.checkpoint, _idx["weight_map"],
                                   args.layer, 0)
        print(f"  checkpoint layer {args.layer}: {len(real_weights)} tensors")

    handles: dict = {}
    const_rc: dict = {}
    # Host buffers handed to `synTensorSetHostPtr` must outlive the compile.
    keepalive: list = []
    _idx = None
    for t in decl["tensors"]:
        handle = ctypes.c_void_p()
        code = lib.synTensorHandleCreate(ctypes.byref(handle), graph,
                                         _DATA_TENSOR, t["name"].encode())
        if code != _SUCCESS:
            print(f"  synTensorHandleCreate({t['name']}): {code}")
            return 1
        index = (t.get("user_mem_section_index") or [0])[0]
        # **An external tensor has no section, and assigning one is
        # `synInvalidArgument`.**
        #
        # `external` and `user_mem_section_index` describe the same thing two ways:
        # a sectioned tensor's memory belongs to the recipe and is addressed by
        # section id, and an external tensor's memory belongs to the caller and is
        # addressed by a bare pointer passed to the launch. Asking for both is
        # `synTensorAssignToSection(...): 1`, which is how this was found.
        #
        # Until this check existed, a tensor could be marked `external: true` in the
        # declaration and still be section-bound here -- so it counted toward
        # `NUM_EXTERNAL_TENSORS`, the launch validated against it, and the recipe
        # went on writing to its own section. **That is why a successful launch wrote
        # nothing the caller could see.**
        if not t.get("external"):
            code = lib.synTensorAssignToSection(
                handle, sections[index], t.get("user_mem_offset") or 0)
            if code != _SUCCESS:
                print(f"  synTensorAssignToSection({t['name']}, {index}): {code}")
                return 1
        # **The upload, in the reference's order: after the section assignment
        # and before the geometry.** Any later and `synTensorSetHostPtr` returns
        # synObjectAlreadyInitialized, because setting geometry on a tensor
        # initialises it.
        if index in const_sections:
            size = _tensor_bytes(t)
            # **The real weights when a checkpoint is given, zeros otherwise.**
            # The declarations name their tensors layer-relatively after the
            # model's module tree, so the name is the whole mapping.
            payload = None
            if real_weights is not None:
                key = t["name"]
                if key in real_weights:
                    import torch as _torch
                    tensor = real_weights[key]
                    if tensor.dtype == _torch.bfloat16:
                        payload = tensor.contiguous().view(
                            _torch.int16).numpy().tobytes()
                    else:
                        payload = tensor.contiguous().float().numpy().tobytes()
            # The constant operands' values: ones for `pa_ones`, a zeroed
            # rotary table (safe; a constant in it faults the device), and the
            # step's position for `positions`.
            if payload is None and t["name"] == "h" and args.prompt_token is not None:
                import torch as _torch
                from safetensors import safe_open
                import json as _json2
                _map = _json2.loads(
                    (args.checkpoint
                     / "model.safetensors.index.json").read_text())["weight_map"]
                row = None
                # **Not `handle`** -- that is the tensor handle this loop is
                # building, and shadowing it here made the upload receive a
                # `safe_open` object, which ctypes reported as
                # `TypeError: wrong type` several statements later.
                with safe_open(str(args.checkpoint / _map["embed.weight"]),
                               framework="pt") as embed_file:
                    row = embed_file.get_tensor(
                        "embed.weight")[args.prompt_token]
                row = row.to(_torch.bfloat16).contiguous()
                # The declaration is [5120, 4, 1] -- the hc_mult expansion --
                # so the embedding row is broadcast across all four copies.
                if row.numel() and size % row.numel() == 0:
                    row = row.repeat(size // (row.numel() * 2))
                payload = row.view(_torch.int16).numpy().tobytes()
                if len(payload) != size:
                    print(f"    h: embedding row is {len(payload)} B, the "
                          f"declaration wants {size}")
                    payload = None
            if payload is None and t["name"] == "pa_ones":
                import numpy as _np
                if t["dtype"] == "float32":
                    arr = _np.ones(size // 4, dtype=_np.float32)
                    payload = arr.tobytes()
            if payload is None or len(payload) != size:
                payload = bytes(size)
            # `create_string_buffer` takes the length or the bytes, not both,
            # and the buffer has to outlive the call.
            buf = ctypes.create_string_buffer(payload, size)
            keepalive.append(buf)
            dtype, _ = _DTYPES.get(t["dtype"], (_DT_BF16, 2))
            if handle is None or handle.value is None:
                print(f"    {t['name']}: handle is null "
                      f"({handle!r}) -- skipping the upload")
                const_rc[t["name"]] = -1
                continue
            rc = lib.synTensorSetHostPtr(
                ctypes.c_void_p(handle.value),
                ctypes.cast(buf, ctypes.c_void_p), size, dtype, True)
            const_rc[t["name"]] = rc
        # The layout, with the strides the declaration carries. Setting it with
        # zeroed strides failed earlier, and leaving it unset fails at compile:
        # the compiler needs to know how the element is laid out in memory.
        dtype, _ = _DTYPES.get(t["dtype"], (_DT_BF16, 2))
        layout = FullLayout()
        layout.deviceDataType = dtype
        for i, stride in enumerate(t.get("strides") or []):
            if i < _HABANA_DIM_MAX:
                layout.strides[i] = stride
        if "layout" not in _skip:
            code = lib.synTensorSetDeviceFullLayout(handle,
                                                    ctypes.byref(layout))
            if code != _SUCCESS:
                print(f"  synTensorSetDeviceFullLayout({t['name']}): {code}")
                return 1
        # The declaration gives a min and a max; a schedule needs both.
        for geometry, kind in ((t.get("min_shape"), _MIN_SIZES),
                               (t.get("max_shape"), _MAX_SIZES)):
            if geometry is None:
                continue
            g = Geometry()
            g.dims = len(geometry)
            for i, d in enumerate(geometry):
                g.sizes[i] = d
            code = lib.synTensorSetGeometry(handle, ctypes.byref(g), kind)
            if code != _SUCCESS:
                print(f"  synTensorSetGeometry({t['name']}, "
                      f"{'min' if kind == _MIN_SIZES else 'max'}): {code}")
                return 1
        # No separate synGeometryDims call: the min and max geometries carry
        # their own dims, and setting them again with an empty sizes array is
        # one more chance to fail generically.
        # Declared external in the declaration, and set here. A graph whose
        # tensors are all internal has nothing for the compiler to schedule
        # against.
        if t.get("external"):
            lib.synTensorSetExternal(handle, True)
        handles[t["name"]] = handle
    print(f"  created {len(handles)} tensors")

    for node in decl["nodes"]:
        ins = (ctypes.c_void_p * max(len(node["input_tensors"]), 1))(
            *[handles[n].value for n in node["input_tensors"]])
        outs = (ctypes.c_void_p * max(len(node["output_tensors"]), 1))(
            *[handles[n].value for n in node["output_tensors"]])
        params = bytes(node.get("params") or [])
        buf = (ctypes.c_ubyte * max(len(params), 1))(*params)
        node_id = ctypes.c_uint64(node["id"])
        # Empty layout strings, not NULL pointers: the vendor's own launcher
        # passes the string table through a helper that yields "" for an empty
        # list, so a null here is a different request.
        n_in = len(node["input_tensors"])
        n_out = len(node["output_tensors"])
        in_layouts = (ctypes.c_char_p * max(n_in, 1))(*([b""] * max(n_in, 1)))
        out_layouts = (ctypes.c_char_p * max(n_out, 1))(*([b""] * max(n_out, 1)))
        code = lib.synNodeCreateWithId(
            graph, ins, outs, n_in, n_out,
            ctypes.cast(buf, ctypes.c_void_p),
            len(params), node["guid"].encode(), node["name"].encode(),
            ctypes.byref(node_id), in_layouts, out_layouts)
        if code != _SUCCESS:
            print(f"  synNodeCreateWithId({node['guid']}): {code}")
            return 1
    print(f"  created {len(decl['nodes'])} nodes")

    # The declared inputs: consumed by a node and written by none.
    _written = set()
    for _n in decl["nodes"]:
        _written |= set(_n["output_tensors"])
    _consumed = set()
    for _n in decl["nodes"]:
        _consumed |= set(_n["input_tensors"])
    for _t in decl["tensors"]:
        _t["_input"] = _t["name"] in _consumed and _t["name"] not in _written

    # **Compile, then serialize, then launch from the recipe.**
    #
    # The launch lives in `launch_only`, which is the path that works: it
    # deserializes a recipe and launches it holding no live graph, with the
    # sections laid out contiguously at 128-byte alignment and the workspace
    # after them -- the layout the vendor's own launcher uses, found by
    # intercepting its `synLaunch`.
    recipe2 = ctypes.c_void_p()
    error = ctypes.c_void_p()
    if have_v2:
        code = lib.synGraphCompileV2(ctypes.byref(recipe2), graph,
                                     b"aot_inproc", ctypes.byref(error))
    else:
        code = lib.synGraphCompile(ctypes.byref(recipe2), graph, b"aot_inproc",
                                   b"")
    print(f"  compile: {code} recipe {recipe2.value if recipe2 else None}")
    if code != _SUCCESS:
        # The compiler's message, when there is one.
        if error.value:
            msg = ctypes.c_char_p()
            lib.synErrorGetMessage(error, ctypes.byref(msg))
            print(f"  compiler: {msg.value}")
            lib.synErrorDestroy(error)
        return 1

    out = args.serialize or Path("/tmp/aot_inproc.recipe")
    rc_ser = lib.synRecipeSerialize(recipe2, str(out).encode())
    print(f"  synRecipeSerialize -> {rc_ser}, {out}")
    if rc_ser != _SUCCESS:
        return 1
    n = len(decl["tensors"])
    return launch_only(lib, out, n, use_bridge=not args.no_bridge,
                       already_initialised=args.no_bridge,
                       dump_const=args.dump_const,
                       args_const_chunk=args.const_chunk,
                       arena_chunk=args.arena_chunk,
                       host_arena=args.host_arena,
                       hostmalloc_arena=args.hostmalloc_arena,
                       ext_launch=args.ext_launch,
                       zero_sizes=args.zero_sizes,
                       ext_events=args.ext_events,
                       event_flags=args.event_flags,
                       launch_flags=args.launch_flags)


if __name__ == "__main__":
    raise SystemExit(main())
