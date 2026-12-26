#!/usr/bin/env python3
"""Compile the declaration in-process and launch it, skipping serialization.

`RecipeRunner` deserializes a recipe that `json_tests` compiled and writes
nothing -- seven candidates eliminated, `synStatus=0`, device buffer zero. This
removes the deserialize step from the path entirely: a graph is built from the
declaration JSON, compiled with `synGraphCompile`, and launched with the same
kind of tensor array the runner uses.

If this computes, serialization is the defect and the fix is not to serialize.
If it does not, the launch path is the defect and there is no shorter route to
finding it.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

for _parent in Path(__file__).resolve().parents:
    if (_parent / "python" / "sglang").is_dir():
        sys.path.insert(0, str(_parent / "python"))
        break

# -- the Synapse surface this needs -----------------------------------------

_HABANA_DIM_MAX = 8
_DATA_TENSOR = 0
_DRAM_TO_HOST = 1
_HOST_TO_DRAM = 0
_SYN_SUCCESS = 0
#: `synDeviceGaudi2`. Passing 0 gives synStatus 9, synDeviceTypeMismatch.
_SYN_DEVICE_GAUDI2 = 4


class _TensorInfo(ctypes.Structure):
    """`synLaunchTensorInfo`."""

    _fields_ = [
        ("tensorName", ctypes.c_char_p),
        ("pTensorAddress", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorId", ctypes.c_uint64),
    ]


def load():
    lib = ctypes.CDLL("libSynapse.so", mode=ctypes.RTLD_GLOBAL)
    lib.synInitialize.restype = ctypes.c_int
    lib.synInitialize.argtypes = []
    # synStatus 28 is synUninitialized: without this, acquire fails with 28 and
    # reads like the device being busy.
    print(f"  synInitialize: status {lib.synInitialize()}")
    lib.synDeviceAcquireByDeviceType.restype = ctypes.c_int
    lib.synDeviceAcquireByDeviceType.argtypes = [
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int
    ]
    # `synStreamCreateGeneric` is the name the runner uses; `synStreamCreate`
    # is not exported from this libSynapse.so.
    lib.synStreamCreateGeneric.restype = ctypes.c_int
    lib.synStreamCreateGeneric.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint
    ]
    lib.synGraphCreate.restype = ctypes.c_int
    lib.synGraphCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                   ctypes.c_uint]
    lib.synTensorCreate.restype = ctypes.c_int
    lib.synTensorCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.synNodeCreateWithId.restype = ctypes.c_int
    lib.synGraphCompile.restype = ctypes.c_int
    lib.synLaunch.restype = ctypes.c_int
    lib.synDeviceMalloc.restype = ctypes.c_int
    lib.synDeviceMalloc.argtypes = [
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.synStreamSynchronize.restype = ctypes.c_int
    lib.synMemCopyAsync.restype = ctypes.c_int
    lib.synHostMap.restype = ctypes.c_int
    return lib


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("declaration", type=Path)
    args = parser.parse_args()

    decl = json.loads(args.declaration.read_text())["graphs"][0]
    lib = load()

    device = ctypes.c_uint32(0)
    status = lib.synDeviceAcquireByDeviceType(ctypes.byref(device),
                                               _SYN_DEVICE_GAUDI2)
    print(f"  acquire device: status {status} id {device.value}")
    if status != _SYN_SUCCESS:
        print("  the device is held by another process")
        return 1

    stream = ctypes.c_void_p()
    lib.synStreamCreateGeneric(ctypes.byref(stream), None, 0)

    # The declaration enumerates everything the compile needs: the tensors with
    # their extents, and the nodes with their guids, operands and params. This
    # is the same information json_tests consumes.
    print(f"  {len(decl['tensors'])} tensors, {len(decl['nodes'])} nodes")

    graph = ctypes.c_void_p()
    status = lib.synGraphCreate(ctypes.byref(graph), 0, 0)
    print(f"  synGraphCreate: status {status}")

    tensors = {}
    for t in decl["tensors"]:
        dims = list(t["max_shape"])
        sizes = (ctypes.c_uint64 * _HABANA_DIM_MAX)()
        for i, d in enumerate(dims):
            sizes[i] = d
        handle = ctypes.c_void_p()
        code = lib.synTensorCreate(
            ctypes.byref(handle), t["name"].encode(), sizes, len(dims),
            _DATA_TENSOR, None
        )
        if code != _SYN_SUCCESS:
            print(f"  synTensorCreate({t['name']}): status {code}")
            return 1
        tensors[t["name"]] = handle
    print(f"  created {len(tensors)} tensors")

    for node in decl["nodes"]:
        ins = (ctypes.c_void_p * len(node["input_tensors"]))(
            *[tensors[n].value for n in node["input_tensors"]]
        )
        outs = (ctypes.c_void_p * len(node["output_tensors"]))(
            *[tensors[n].value for n in node["output_tensors"]]
        )
        params = bytes(node.get("params") or [])
        buf = (ctypes.c_ubyte * max(len(params), 1))(*params) if params \
            else (ctypes.c_ubyte * 1)()
        code = lib.synNodeCreateWithId(
            graph, ins, outs, len(node["input_tensors"]),
            len(node["output_tensors"]), ctypes.cast(buf, ctypes.c_void_p),
            len(params), node["guid"].encode(), node["name"].encode(),
            ctypes.byref(ctypes.c_uint64(node["id"])), None, None
        )
        if code != _SYN_SUCCESS:
            print(f"  synNodeCreateWithId({node['guid']}): status {code}")
            return 1
    print(f"  created {len(decl['nodes'])} nodes")

    recipe = ctypes.c_void_p()
    status = lib.synGraphCompile(ctypes.byref(recipe), graph,
                                 b"aot_probe", None)
    print(f"  synGraphCompile: status {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
