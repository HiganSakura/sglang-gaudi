#!/usr/bin/env python3
"""Load a shipped Synapse recipe with no PyTorch, and report its interface.

Strict AOT, as opposed to lazy mode's per-step JIT or eager mode's per-op
dispatch: the graph is declared and compiled **once**, serialized to a
``.recipe``, and the runtime does nothing but deserialize and launch it. A
recipe is a self-describing artifact -- it carries its own external tensor
list, workspace size and device-memory requirement -- so a process can load
one without importing ``habana_frameworks.torch``, without the lazy frontend,
and without any runtime graph discovery.

This file is milestone 1 of that: prove a recipe we produced earlier can be
loaded in a fresh process and asked what it needs. Milestone 2 allocates
those buffers and calls ``synLaunch``.

Must run with the model server stopped: only one process can hold the cards.

    /opt/habana-venv/bin/python devtools/hpu/recipe_poc.py <file.recipe>
    /opt/habana-venv/bin/python devtools/hpu/recipe_poc.py --any
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import sys
import time

LIB = "/usr/lib/habanalabs/libSynapse.so"
RECIPE_ROOT = os.path.expanduser("~/.cache/sglang/hpu_recipes")

# ENQUEUE_TENSOR_NAME_MAX_SIZE, synapse_common_types.h:38
NAME_MAX = 1024

# HABANA_DIM_MAX (synapse_common_types.h), for the launch-tensor struct.
DIM_MAX = 25

# synDataType -> bytes per element (synapse_common_types.h).
DTYPE_BYTES = {
    1: 1,      # syn_type_fixed / int8
    2: 2,      # syn_type_bf16
    4: 4,      # syn_type_single / float
    8: 2,      # syn_type_int16
    16: 4,     # syn_type_int32
    32: 1,     # syn_type_uint8
    64: 0.5,   # syn_type_int4
    128: 0.5,  # syn_type_uint4
    256: 2,    # syn_type_fp16
    512: 2,    # syn_type_uint16
    1024: 4,   # syn_type_uint32
    2048: 4,   # syn_type_tf32
    4096: 4,   # syn_type_hb_float
    8192: 1,   # syn_type_fp8_143
    16384: 1,  # syn_type_fp8_152
    32768: 8,  # syn_type_int64
    65536: 8,  # syn_type_uint64
}

# synTensorType (synapse_common_types.h)
TENSOR_TYPE_NAMES = {0: "DATA_TENSOR", 1: "SHAPE_TENSOR", 3: "DATA_TENSOR_DYNAMIC"}


class LaunchTensorInfoExt(ctypes.Structure):
    """synRetrievedLaunchTensorInfoExt (synapse_api_types.h)."""

    _fields_ = [
        ("tensorName", ctypes.c_char * NAME_MAX),
        ("tensorId", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorDataType", ctypes.c_int),
        ("tensorDims", ctypes.c_uint32),
        ("tensorMaxSize", ctypes.c_uint64 * DIM_MAX),
        ("tensorMinSize", ctypes.c_uint64 * DIM_MAX),
        ("tensorPermutation", ctypes.c_uint8 * DIM_MAX),
        ("tensorSectionId", ctypes.c_uint32),
        ("tensorOffsetInSection", ctypes.c_uint64),
        ("isInput", ctypes.c_uint8),
        ("reserved", ctypes.c_uint32 * 10),
    ]


# synRecipeAttribute, in declaration order (synapse_api_types.h).
RECIPE_ATTRIBUTES = {
    "workspace_size": 0,
    "num_persistent_tensors": 1,
    "host_mem_size": 2,
    "num_external_tensors": 3,
    "persistent_tensors_size": 4,
    "const_sections_size": 5,
    "device_memory_size": 6,
}

SYN_SUCCESS = 0


def _bind(lib: ctypes.CDLL) -> None:
    """Declare the handful of signatures this tool uses."""
    lib.synInitialize.restype = ctypes.c_int
    lib.synInitialize.argtypes = []

    lib.synDeviceAcquire.restype = ctypes.c_int
    lib.synDeviceAcquire.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
    ]

    lib.synRecipeDeSerialize.restype = ctypes.c_int
    lib.synRecipeDeSerialize.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
    ]

    lib.synRecipeGetAttribute.restype = ctypes.c_int
    lib.synRecipeGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]

    lib.synTensorRetrieveNames.restype = ctypes.c_int
    lib.synTensorRetrieveNames.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]

    lib.synRecipeDestroy.restype = ctypes.c_int
    lib.synRecipeDestroy.argtypes = [ctypes.c_void_p]

    lib.synStreamCreateGeneric.restype = ctypes.c_int
    lib.synStreamCreateGeneric.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]

    lib.synStreamSynchronize.restype = ctypes.c_int
    lib.synStreamSynchronize.argtypes = [ctypes.c_void_p]

    lib.synStreamDestroy.restype = ctypes.c_int
    lib.synStreamDestroy.argtypes = [ctypes.c_void_p]

    lib.synDeviceMalloc.restype = ctypes.c_int
    lib.synDeviceMalloc.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.synDeviceFree.restype = ctypes.c_int
    lib.synDeviceFree.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32]

    lib.synTensorRetrieveLaunchAmount.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchAmount.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]

    lib.synTensorRetrieveLaunchIds.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchIds.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
    ]

    lib.synTensorRetrieveLaunchInfoByIdExt.restype = ctypes.c_int
    lib.synTensorRetrieveLaunchInfoByIdExt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(LaunchTensorInfoExt),
    ]

    lib.synRecipeSectionGetProp.restype = ctypes.c_int
    lib.synRecipeSectionGetProp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.synLaunch.restype = ctypes.c_int
    lib.synLaunch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]

    lib.synDeviceRelease.restype = ctypes.c_int
    lib.synDeviceRelease.argtypes = [ctypes.c_uint32]

    lib.synDestroy.restype = ctypes.c_int
    lib.synDestroy.argtypes = []


def _status(what: str, code: int) -> None:
    if code != SYN_SUCCESS:
        raise SystemExit(f"{what} failed: synStatus={code}")


def _open_recipe(lib: ctypes.CDLL, path: str) -> ctypes.c_void_p:
    """Deserialize a recipe and hand back its handle."""
    recipe = ctypes.c_void_p()
    _status(
        f"synRecipeDeSerialize({os.path.basename(path)})",
        lib.synRecipeDeSerialize(ctypes.byref(recipe), path.encode()),
    )
    return recipe


def _attributes(lib: ctypes.CDLL, recipe: ctypes.c_void_p) -> dict:
    """The recipe's declared requirements, keyed by name."""
    order = list(RECIPE_ATTRIBUTES.values())
    attrs = (ctypes.c_int * len(order))(*order)
    values = (ctypes.c_uint64 * len(order))()
    _status(
        "synRecipeGetAttribute",
        lib.synRecipeGetAttribute(values, attrs, len(order), recipe),
    )
    return dict(zip(RECIPE_ATTRIBUTES, values))


def describe(lib: ctypes.CDLL, device: int, path: str) -> dict:
    """What the recipe says it needs, without enumerating tensors."""
    recipe = _open_recipe(lib, path)
    by_name = _attributes(lib, recipe)

    count = by_name["num_external_tensors"]
    names: list[str] = []
    if count:
        # char tensorsName[][ENQUEUE_TENSOR_NAME_MAX_SIZE]
        buffer = ctypes.create_string_buffer(count * NAME_MAX)
        _status(
            "synTensorRetrieveNames",
            lib.synTensorRetrieveNames(recipe, buffer, count),
        )
        raw = buffer.raw
        for index in range(count):
            chunk = raw[index * NAME_MAX : (index + 1) * NAME_MAX]
            names.append(chunk.split(b"\0", 1)[0].decode("utf-8", "replace"))

    lib.synRecipeDestroy(recipe)
    return {"path": path, "attributes": by_name, "external_tensors": names}


def interface(lib: ctypes.CDLL, path: str) -> dict:
    """Every launch tensor the recipe expects, and the section each lives in.

    "0 external tensors" does not mean "no interface": a recipe's launch
    tensors include the section-backed ones, and those are what a bare
    ``synLaunch`` fails to validate.
    """
    recipe = _open_recipe(lib, path)
    try:
        amount = ctypes.c_uint32()
        _status(
            "synTensorRetrieveLaunchAmount",
            lib.synTensorRetrieveLaunchAmount(recipe, ctypes.byref(amount)),
        )
        total = amount.value
        if not total:
            return {"launch_tensors": [], "sections": {}}

        ids = (ctypes.c_uint64 * total)()
        _status(
            "synTensorRetrieveLaunchIds",
            lib.synTensorRetrieveLaunchIds(recipe, ids, total),
        )
        infos = (LaunchTensorInfoExt * total)()
        for index in range(total):
            infos[index].tensorId = ids[index]
        _status(
            "synTensorRetrieveLaunchInfoByIdExt",
            lib.synTensorRetrieveLaunchInfoByIdExt(recipe, total, infos),
        )

        tensors = []
        sections: dict = {}
        for info in infos:
            dims = list(info.tensorMaxSize)[: info.tensorDims]
            name = info.tensorName.decode("utf-8", "replace")
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "type": TENSOR_TYPE_NAMES.get(info.tensorType, str(info.tensorType)),
                    "dtype": info.tensorDataType,
                    "section": info.tensorSectionId,
                    "offset": info.tensorOffsetInSection,
                    "is_input": bool(info.isInput),
                }
            )
            sections.setdefault(info.tensorSectionId, []).append(name)
        return {"launch_tensors": tensors, "sections": sections}
    finally:
        lib.synRecipeDestroy(recipe)


class LaunchTensorInfo(ctypes.Structure):
    """synLaunchTensorInfo (synapse_api_types.h)."""

    _fields_ = [
        ("tensorName", ctypes.c_char_p),
        ("pTensorAddress", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorSize", ctypes.c_uint64 * DIM_MAX),
        ("tensorId", ctypes.c_uint64),
    ]


def launch_by_section(lib: ctypes.CDLL, device: int, path: str) -> None:
    """Bind the recipe's launch tensors to real buffers and run it.

    The first attempt at this passed ``numberOfTensors = num_external_tensors``,
    which is 0 for every recipe the bridge writes -- and then wondered why
    ``synLaunch`` reported ``synFailedSectionValidation``. The count that
    matters is the *launch tensor* count, and those tensors live in sections,
    so the buffers have to be allocated per section and each tensor pointed at
    its ``section_base + offset``.
    """
    recipe_handle = _open_recipe(lib, path)
    try:
        _launch_by_section(lib, device, recipe_handle, path)
    finally:
        lib.synRecipeDestroy(recipe_handle)


def _launch_by_section(
    lib: ctypes.CDLL, device: int, recipe_handle: ctypes.c_void_p, path: str
) -> None:
    declared_workspace = _attributes(lib, recipe_handle)["workspace_size"]

    amount = ctypes.c_uint32()
    _status(
        "synTensorRetrieveLaunchAmount",
        lib.synTensorRetrieveLaunchAmount(recipe_handle, ctypes.byref(amount)),
    )
    total = amount.value
    if not total:
        print("  no launch tensors: nothing to bind")
        return
    ids = (ctypes.c_uint64 * total)()
    _status(
        "synTensorRetrieveLaunchIds",
        lib.synTensorRetrieveLaunchIds(recipe_handle, ids, total),
    )
    infos = (LaunchTensorInfoExt * total)()
    for index in range(total):
        infos[index].tensorId = ids[index]
    _status(
        "synTensorRetrieveLaunchInfoByIdExt",
        lib.synTensorRetrieveLaunchInfoByIdExt(recipe_handle, total, infos),
    )
    tensors = []
    for info in infos:
        dims = list(info.tensorMaxSize)[: info.tensorDims]
        element_bytes = DTYPE_BYTES.get(info.tensorDataType, 4)
        extent = element_bytes
        for dim in dims:
            extent *= dim
        tensors.append(
            {
                "name": info.tensorName.decode("utf-8", "replace"),
                "dims": dims,
                "section": info.tensorSectionId,
                "offset": info.tensorOffsetInSection,
                "bytes": int(extent),
            }
        )

    # One device buffer per section, sized from SECTION_SIZE.
    section_ids = sorted({t["section"] for t in tensors})
    section_size_prop = 0  # synSectionProp::SECTION_SIZE
    buffers: dict = {}
    for section in section_ids:
        # synRecipeSectionGetProp returns synFail (26) for these user-memory
        # sections, on the bridge's recipes and on one we declared ourselves,
        # so the size comes from the tensors instead: the furthest byte any of
        # them reaches into the section.
        size = ctypes.c_uint64(
            max(
                t["offset"] + t["bytes"]
                for t in tensors
                if t["section"] == section
            )
        )
        address = ctypes.c_uint64(0)
        _status(
            f"synDeviceMalloc(section {section}, {size.value})",
            lib.synDeviceMalloc(device, size.value, 0, 0, ctypes.byref(address)),
        )
        buffers[section] = (address.value, size.value)

    print(f"  sections bound: {len(buffers)}/{len(section_ids)}")
    for section, (address, size) in sorted(buffers.items()):
        print(f"    section {section:<4} {size:>12} bytes @ {address:#x}")

    array = (LaunchTensorInfo * len(tensors))()
    names = []
    for index, tensor in enumerate(tensors):
        base, _ = buffers.get(tensor["section"], (0, 0))
        array[index].tensorName = tensor["name"].encode()
        names.append(tensor["name"].encode())
        array[index].pTensorAddress = base + tensor["offset"]
        array[index].tensorType = 0  # DATA_TENSOR
        dims = tensor["dims"] or [1]
        for axis, extent in enumerate(dims[:DIM_MAX]):
            array[index].tensorSize[axis] = extent
        array[index].tensorId = 0

    workspace = ctypes.c_uint64(0)
    _status(
        "synDeviceMalloc(workspace)",
        lib.synDeviceMalloc(device, declared_workspace, 0, 0, ctypes.byref(workspace)),
    )
    stream = ctypes.c_void_p()
    _status(
        "synStreamCreateGeneric",
        lib.synStreamCreateGeneric(ctypes.byref(stream), device, 0),
    )
    try:
        started = time.perf_counter()
        code = lib.synLaunch(
            stream, ctypes.cast(array, ctypes.c_void_p), len(tensors),
            workspace.value, recipe_handle, 0,
        )
        if code != SYN_SUCCESS:
            print(f"  synLaunch({len(tensors)} tensors) -> synStatus={code}")
            return
        code = lib.synStreamSynchronize(stream)
        if code != SYN_SUCCESS:
            print(f"  synStreamSynchronize -> synStatus={code}")
            return
        print(
            f"  LAUNCHED AND COMPLETED in "
            f"{(time.perf_counter() - started) * 1e3:.2f} ms "
            f"with {len(tensors)} tensors bound"
        )
    finally:
        lib.synStreamDestroy(stream)
        for address, _ in buffers.values():
            lib.synDeviceFree(device, address, 0)
        lib.synDeviceFree(device, workspace.value, 0)


def launch_once(lib: ctypes.CDLL, device: int, path: str) -> None:
    """Deserialize a recipe, allocate what it declares, and launch it.

    Milestone 2. If this returns, then a recipe is a complete description of
    its own execution: no PyTorch, no lazy frontend, no eager op dispatch, and
    nothing discovered at runtime. That is the whole premise of the strict-AOT
    path, so it is worth proving on a graph we already have before building
    anything around it.

    The recipes the bridge writes declare zero external tensors, so the launch
    binds nothing; ``synLaunch`` is called with a null tensor array and the
    workspace the recipe asks for.
    """
    import time

    recipe = ctypes.c_void_p()
    _status(
        "synRecipeDeSerialize",
        lib.synRecipeDeSerialize(ctypes.byref(recipe), path.encode()),
    )

    order = list(RECIPE_ATTRIBUTES.values())
    attrs = (ctypes.c_int * len(order))(*order)
    values = (ctypes.c_uint64 * len(order))()
    _status(
        "synRecipeGetAttribute",
        lib.synRecipeGetAttribute(values, attrs, len(order), recipe),
    )
    declared = dict(zip(RECIPE_ATTRIBUTES, values))

    workspace = ctypes.c_uint64(0)
    allocated = False
    if declared["workspace_size"]:
        _status(
            "synDeviceMalloc(workspace)",
            lib.synDeviceMalloc(
                device,
                declared["workspace_size"],
                0,
                0,
                ctypes.byref(workspace),
            ),
        )
        allocated = True
        print(f"  workspace {declared['workspace_size']} bytes @ {workspace.value:#x}")

    stream = ctypes.c_void_p()
    _status(
        "synStreamCreateGeneric",
        lib.synStreamCreateGeneric(ctypes.byref(stream), device, 0),
    )

    try:
        external = declared["num_external_tensors"]
        started = time.perf_counter()
        code = lib.synLaunch(
            stream,
            None,
            external,
            workspace.value,
            recipe,
            0,
        )
        if code != SYN_SUCCESS:
            print(f"  synLaunch -> synStatus={code} (external tensors={external})")
            return
        code = lib.synStreamSynchronize(stream)
        elapsed = time.perf_counter() - started
        if code != SYN_SUCCESS:
            print(f"  synStreamSynchronize -> synStatus={code}")
            return
        print(f"  LAUNCHED AND COMPLETED in {elapsed * 1e3:.2f} ms")
        print(f"  external tensors bound: {external}")
    finally:
        lib.synStreamDestroy(stream)
        if allocated:
            lib.synDeviceFree(device, workspace.value, 0)
        lib.synRecipeDestroy(recipe)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", nargs="?", help="path to a .recipe file")
    parser.add_argument(
        "--any",
        action="store_true",
        help=f"pick the largest recipe under {RECIPE_ROOT}",
    )
    parser.add_argument(
        "--interface",
        action="store_true",
        help="enumerate launch tensors and the sections they live in",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="allocate the workspace and synLaunch it",
    )
    parser.add_argument(
        "--bind",
        action="store_true",
        help="allocate the launch tensors' sections, bind them, and launch",
    )
    args = parser.parse_args(argv)

    path = args.recipe
    if args.any or not path:
        found = glob.glob(os.path.join(RECIPE_ROOT, "*.recipe"))
        if not found:
            raise SystemExit(f"no .recipe files under {RECIPE_ROOT}")
        path = max(found, key=os.path.getsize)
        print(f"(picked the largest of {len(found)} recipes)")

    if not os.path.isfile(path):
        raise SystemExit(f"no such file: {path}")

    lib = ctypes.CDLL(LIB)
    _bind(lib)

    _status("synInitialize", lib.synInitialize())
    device = ctypes.c_uint32()
    _status("synDeviceAcquire", lib.synDeviceAcquire(ctypes.byref(device), None))
    print(f"device acquired: {device.value}")

    try:
        if args.interface:
            got = interface(lib, path)
            tensors = got["launch_tensors"]
            by_section = got["sections"]
            print(f"\nlaunch tensors: {len(tensors)}   sections: {len(by_section)}")
            for section, names in sorted(by_section.items()):
                print(f"  section {section}: {len(names)} tensor(s)")
            for tensor in tensors[:12]:
                shape = "x".join(str(d) for d in tensor["dims"]) or "scalar"
                print(
                    f"    {tensor['name'][:42]:<42} {shape:<16} "
                    f"sect={tensor['section']:<4} in={int(tensor['is_input'])}"
                )
            if len(tensors) > 12:
                print(f"    ... and {len(tensors) - 12} more")
        if args.bind:
            print("\nbinding sections and launching:")
            launch_by_section(lib, device.value, path)
        elif args.launch:
            print("\nlaunching:")
            launch_once(lib, device.value, path)
        info = describe(lib, device.value, path)
    finally:
        lib.synDeviceRelease(device.value)
        lib.synDestroy()

    print(f"\nrecipe  {os.path.basename(info['path'])}")
    print(f"        {os.path.getsize(info['path'])} bytes on disk")
    print("\nwhat it declares it needs:")
    for name, value in info["attributes"].items():
        if name.endswith("_size"):
            print(f"  {name:<26} {value:>12} bytes")
        else:
            print(f"  {name:<26} {value:>12}")
    print(f"\nexternal tensors ({len(info['external_tensors'])}):")
    for name in info["external_tensors"][:24]:
        print(f"  {name}")
    if len(info["external_tensors"]) > 24:
        print(f"  ... and {len(info['external_tensors']) - 24} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
