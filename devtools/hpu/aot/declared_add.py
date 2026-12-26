#!/usr/bin/env python3
"""Declare a Synapse graph in ctypes, compile it, launch it, check the result.

This is the shape the reference implementation in
``SakuraLens/FerroPhase/crates/fp-hpu`` uses (``src/printer/synapse.rs``), which
is why it works where an earlier attempt did not:

    synGraphCreate(&graph, synDeviceGaudi2);
    for each argument:
        synTensorHandleCreate(&tensors[i], graph, DATA_TENSOR, name_i);
        synTensorSetHostPtr(tensors[i], args[i], bytes_i, type_i, false);
    synNodeCreate(graph, inputs, &tensors[out], n_inputs, 1, NULL, 0, guid, guid, NULL, NULL);
    synGraphInferShapes(graph);
    synGraphCompile(&recipe, graph, guid, NULL);
    synLaunchTensorInfo info[n];
    ... info[i] = { name_i, args[i], DATA_TENSOR }
    synLaunch(stream, info, n, 0, recipe, 0);
    synStreamSynchronize(stream);

The memory model this describes is **host pointers**, one per argument, attached
with ``synTensorSetHostPtr`` -- no section and no workspace, the returned tensor
read straight out of the host buffer. It is the model of the ``fp-hpu``
reference, and the diagnosis it carries is right: **an earlier attempt allocated
device memory and bound tensors into user-memory sections, which Synapse
validates and rejects (``synFailedSectionValidation``, status 30).**

**But the model does not work on this host, and this script does not run.**
Measured: ``synTensorSetHostPtr`` returns ``26`` (``synFail``) with no section,
and ``inproc_compile.py`` records why at line 289 -- *"A const tensor needs a
const section. ``synTensorSetHostPtr`` returns ``synObjectAlreadyInitialized``
(5) against an ordinary one."* So a section-free graph cannot be built here, and
``synNodeCreateWithId`` then fails too. **Status 30 is unavoidable, not
avoidable.** See ``FINDINGS.md`` section 4 and ``STALE.md``.

Needs ``GC_KERNEL_PATH``: without it every compile fails as
``recipe_manager.cpp:304 ... Can not compile graph`` with no cause.

    GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so \
      /opt/habana-venv/bin/python devtools/hpu/aot/declared_add.py
"""

from __future__ import annotations

import argparse
import ctypes
import sys

LIB = "/usr/lib/habanalabs/libSynapse.so"

SYN_SUCCESS = 0
DIM_MAX = 25

synDeviceGaudi2 = 4
DATA_TENSOR = 0
SYN_TYPE_SINGLE = 4  # syn_type_single, 32-bit float

# The stock elementwise add. The GUID is "add_f32" as the vendor's own recipe
# test uses it (synapse/tests/runtime_tests/recipes/test_recipe_addf32_gemm.cpp),
# *not* "add_fwd_f32" -- the latter is a graph-node name in some of the shipped
# JSON fixtures and resolves to nothing here. A custom kernel would need its own
# GUID and a glue library on GC_KERNEL_PATH, which fp-hpu's glue emitter covers.
# **`add_fwd_f32`, not `add_f32`.** `ARCHIVE.md` lists it as
# "2 in, 1 out, none", and the working `example_add_f32.json` declares
# `c = add_fwd_f32(a, b)`. `add_f32` is not a GUID at all, and
# `synNodeCreateWithId` answers a non-existent GUID with `synStatus=26` --
# `synFail` -- which names neither the guid nor the cause and reads like a
# kernel-database problem.
GUID_ADD_F32 = "add_fwd_f32"


class TensorGeometry(ctypes.Structure):
    """synTensorGeometry (synapse_api_types.h)."""

    _fields_ = [("sizes", ctypes.c_uint64 * DIM_MAX), ("dims", ctypes.c_uint32)]


class TensorDeviceFullLayout(ctypes.Structure):
    """synTensorDeviceFullLayout: strides in elements plus the device dtype."""

    _fields_ = [
        ("strides", ctypes.c_uint32 * DIM_MAX),
        ("deviceDataType", ctypes.c_int),
    ]


class LaunchTensorInfo(ctypes.Structure):
    """synLaunchTensorInfo (synapse_api_types.h)."""

    _fields_ = [
        ("tensorName", ctypes.c_char_p),
        ("pTensorAddress", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorSize", ctypes.c_uint64 * DIM_MAX),
        ("tensorId", ctypes.c_uint64),
    ]


def bind(lib: ctypes.CDLL) -> None:
    lib.synInitialize.restype = ctypes.c_int
    lib.synInitialize.argtypes = []
    lib.synDestroy.restype = ctypes.c_int
    lib.synDestroy.argtypes = []

    lib.synDeviceAcquire.restype = ctypes.c_int
    lib.synDeviceAcquire.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p]
    lib.synDeviceAcquireByDeviceType.restype = ctypes.c_int
    lib.synDeviceAcquireByDeviceType.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
    ]
    lib.synDeviceRelease.restype = ctypes.c_int
    lib.synDeviceRelease.argtypes = [ctypes.c_uint32]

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

    lib.synGraphCreate.restype = ctypes.c_int
    lib.synGraphCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.synGraphDestroy.restype = ctypes.c_int
    lib.synGraphDestroy.argtypes = [ctypes.c_void_p]

    lib.synTensorHandleCreate.restype = ctypes.c_int
    lib.synTensorHandleCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    # synGeometrySizes == synGeometryMaxSizes == 1
    lib.synTensorSetGeometry.restype = ctypes.c_int
    lib.synTensorSetGeometry.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TensorGeometry),
        ctypes.c_int,
    ]
    lib.synTensorSetDeviceFullLayout.restype = ctypes.c_int
    lib.synTensorSetDeviceFullLayout.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TensorDeviceFullLayout),
    ]
    lib.synTensorSetHostPtr.restype = ctypes.c_int
    lib.synTensorSetHostPtr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_bool,
    ]

    lib.synNodeCreate.restype = ctypes.c_int
    lib.synNodeCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.synNodeCreateWithId.restype = ctypes.c_int
    lib.synNodeCreateWithId.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    lib.synGraphInferShapes.restype = ctypes.c_int
    lib.synGraphInferShapes.argtypes = [ctypes.c_void_p]
    lib.synGraphCompile.restype = ctypes.c_int
    lib.synGraphCompile.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]

    lib.synRecipeSerialize.restype = ctypes.c_int
    lib.synRecipeSerialize.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.synRecipeDestroy.restype = ctypes.c_int
    lib.synRecipeDestroy.argtypes = [ctypes.c_void_p]

    lib.synLaunch.restype = ctypes.c_int
    lib.synLaunch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(LaunchTensorInfo),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]


def check(what: str, code: int) -> None:
    if code != SYN_SUCCESS:
        raise SystemExit(f"{what} -> synStatus={code}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--elements", type=int, default=16, help="elements per tensor")
    parser.add_argument("--serialize", help="write the compiled recipe here")
    parser.add_argument(
        "--copy-buffer",
        choices=("true", "false"),
        default="true",
        help="synTensorSetHostPtr's copyBuffer; the header says always true",
    )
    args = parser.parse_args(argv)

    n = args.elements
    c_type = ctypes.c_float * n
    a = c_type(*[float(i + 1) for i in range(n)])
    b = c_type(*[float(10 * (i + 1)) for i in range(n)])
    c = c_type(*[0.0] * n)
    buffers = (a, b, c)

    lib = ctypes.CDLL(LIB)
    bind(lib)
    check("synInitialize", lib.synInitialize())
    device = ctypes.c_uint32()
    # By device type, as the reference runtime does: the kernel database is
    # selected per device type, and acquiring "any" device leaves it unset.
    check(
        "synDeviceAcquireByDeviceType",
        lib.synDeviceAcquireByDeviceType(ctypes.byref(device), synDeviceGaudi2),
    )
    print(f"device {device.value}")

    graph = ctypes.c_void_p()
    recipe = ctypes.c_void_p()
    stream = ctypes.c_void_p()
    try:
        check("synGraphCreate", lib.synGraphCreate(ctypes.byref(graph), synDeviceGaudi2))

        # One c_void_p per handle: synTensor is an opaque pointer, and byref on
        # an array element hands ctypes the array rather than the slot.
        tensors = [ctypes.c_void_p() for _ in range(3)]
        names = [f"add_{i}".encode() for i in range(3)]
        for index in range(3):
            check(
                f"synTensorHandleCreate({index})",
                lib.synTensorHandleCreate(
                    ctypes.byref(tensors[index]),
                    graph,
                    DATA_TENSOR,
                    names[index],
                ),
            )
            # Shape and device layout come first: synTensorSetHostPtr requires
            # the host dataType to match the device data type set here, and
            # synNodeCreate rejects a tensor that has no geometry.
            geometry = TensorGeometry()
            geometry.dims = 1
            geometry.sizes[0] = n
            check(
                f"synTensorSetGeometry({index})",
                lib.synTensorSetGeometry(
                    tensors[index].value, ctypes.byref(geometry), 1
                ),
            )
            layout = TensorDeviceFullLayout()
            layout.strides[0] = 1
            layout.deviceDataType = SYN_TYPE_SINGLE
            check(
                f"synTensorSetDeviceFullLayout({index})",
                lib.synTensorSetDeviceFullLayout(
                    tensors[index].value, ctypes.byref(layout)
                ),
            )
            address = ctypes.cast(buffers[index], ctypes.c_void_p)
            check(
                f"synTensorSetHostPtr({index})",
                lib.synTensorSetHostPtr(
                    tensors[index].value,
                    address,
                    ctypes.sizeof(buffers[index]),
                    SYN_TYPE_SINGLE,
                    args.copy_buffer == "true",
                ),
            )
        print("3 host-pointer tensors created")

        inputs = (ctypes.c_void_p * 2)(tensors[0].value, tensors[1].value)
        outputs = (ctypes.c_void_p * 1)(tensors[2].value)
        # synNodeCreateWithId is the call the vendor's own tooling makes (it is
        # the one named in json_tests' error), and it is the only difference
        # between this graph and one that compiles there.
        node_id = ctypes.c_uint64(0)
        # json_tests passes these, so they are an array of empty strings rather
        # than NULL; NULL is a plausible "invalid argument".
        in_layouts = (ctypes.c_char_p * 2)(b"", b"")
        out_layouts = (ctypes.c_char_p * 1)(b"")
        # **A non-NULL params pointer, even with zero params.**
        #
        # This passed `None` and `synNodeCreateWithId` answered with
        # `synStatus=26` -- `synFail`, which names neither the argument nor the
        # cause. `inproc_compile.py`, whose node call succeeds, always passes a
        # real buffer: `(c_ubyte * max(len(params), 1))`. Its comment says why --
        # "the vendor's own launcher passes the string table through a helper that
        # yields \"\" for an empty list, so a null here is a different request".
        _params = (ctypes.c_ubyte * 1)(0)
        check(
            "synNodeCreateWithId",
            lib.synNodeCreateWithId(
                graph,
                inputs,
                outputs,
                2,
                1,
                ctypes.cast(_params, ctypes.c_void_p),
                0,
                GUID_ADD_F32.encode(),
                GUID_ADD_F32.encode(),
                ctypes.byref(node_id),
                ctypes.cast(in_layouts, ctypes.c_void_p),
                ctypes.cast(out_layouts, ctypes.c_void_p),
            ),
        )
        check("synGraphInferShapes", lib.synGraphInferShapes(graph))
        check(
            "synGraphCompile",
            lib.synGraphCompile(
                ctypes.byref(recipe), graph, GUID_ADD_F32.encode(), None
            ),
        )
        print("compiled")

        if args.serialize:
            check("synRecipeSerialize", lib.synRecipeSerialize(recipe, args.serialize.encode()))
            print(f"recipe written to {args.serialize}")

        check(
            "synStreamCreateGeneric",
            lib.synStreamCreateGeneric(ctypes.byref(stream), device.value, 0),
        )
        info = (LaunchTensorInfo * 3)()
        ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
        for index in range(3):
            info[index].tensorName = names[index]
            info[index].pTensorAddress = ctypes.cast(
                buffers[index], ctypes.c_void_p
            ).value
            info[index].tensorType = DATA_TENSOR

        check(
            "synLaunch",
            lib.synLaunch(stream, info, 3, 0, recipe, 0),
        )
        check("synStreamSynchronize", lib.synStreamSynchronize(stream))
    finally:
        if stream:
            lib.synStreamDestroy(stream)
        if recipe:
            lib.synRecipeDestroy(recipe)
        if graph:
            lib.synGraphDestroy(graph)
        lib.synDeviceRelease(device.value)
        lib.synDestroy()

    got = list(c)
    want = [a[i] + b[i] for i in range(n)]
    wrong = [
        (i, got[i], want[i]) for i in range(n) if abs(got[i] - want[i]) > 1e-4
    ]
    print(f"\nresult: c[0:4] = {[round(v, 2) for v in got[:4]]}")
    print(f"expect:          {[round(v, 2) for v in want[:4]]}")
    if wrong:
        print(f"MISMATCH at {wrong[:4]}")
        return 1
    print(f"OK: all {n} elements match a + b -- declared, compiled and launched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
