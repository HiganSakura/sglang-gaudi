"""Run a Synapse recipe that was compiled ahead of time, without PyTorch.

The strict-AOT decode path. The graph is declared and compiled once, offline or
at image build, and serialized to a ``.recipe``. At serve time nothing is
traced, compiled or discovered: this loads the artifact, binds buffers, and
launches.

Nothing here imports ``habana_frameworks.torch``. The recipe is driven straight
through ``libSynapse.so`` with ctypes, which is possible because the launch path
takes no ``synTensorDescriptor`` -- that type appears only when *building* a
graph, and building happens elsewhere.

The call order below is not documented anywhere and was recovered by
interposing on ``libSynapse.so`` with ``LD_PRELOAD`` while the vendor's own
``json_tests recipe`` ran one of these files. Five things about it are
load-bearing and silent when wrong:

1. ``pTensorAddress`` is a **device** address. Host pointers fail with
   ``synFailedSectionValidation`` (30).
2. Every host buffer is a ``synHostMalloc`` buffer, so the DMA has pinned
   memory to read
   touching it. Without that, ``synMemCopyAsync`` returns *success* and moves
   nothing, so a read-back holds whatever the buffer already had.
3. Launch tensors are identified by **id**, taken from
   ``synTensorRetrieveLaunchIds``, with ``flags = 0``. ``SYN_FLAGS_TENSOR_NAME``
   exists and is a wrong turn.
4. The workspace is a device allocation of its own size (1 MiB here), not the
   size ``RECIPE_ATTRIBUTE_WORKSPACE_SIZE`` reports.
5. ``GC_KERNEL_PATH`` must be set in the environment of the process that
   compiles. It is not needed to *run* a recipe, which is one of the reasons
   this path exists.

Only the pieces the launch path needs are bound here. See
``devtools/hpu/aot/README.md`` for the graph half and the raw trace.
"""

from __future__ import annotations

import ctypes
import errno
import os
from dataclasses import dataclass

#: The Synapse driver, and **it matters which one.**
#:
#: The runtime that compiles (`/usr/lib/habanalabs`, driver-matched, complete)
#: does not export `synLaunchExt`. Its `synLaunch` is marked deprecated, elevates
#: a `synLaunchTensorInfo` into the Ext form, and calls `allocateRecipeMemory` --
#: it allocates the recipe's memory itself, so the caller's addresses are not the
#: ones the recipe writes to. The result is `synStatus=0` and a device buffer full
#: of zeros.
#:
#: **Three runtimes that do export `synLaunchExt` existed on this host and all
#: three are now in `/opt/trash-faulty-runtimes-20261010/`:** the 67 MB builds
#: under `/opt/dsv41-runtime-staged`, `/opt/1cat-vllm` and `/opt/synapse`. Each
#: returns `26` (`synFail`) from `synGraphCompile` on driver `1.24.1-b336d5e`,
#: after successfully creating all 38 sections, 38 tensors and 24 nodes. Giving
#: one a complete set of sibling libraries does not change it.
#:
#: So this default is not a preference, it is the only loadable choice, and it is
#: the reason the AOT path cannot produce a token. `ARCHIVE.md` has the
#: four-runtime table and every measurement behind it.
#: **The pinned runtime.** `/opt/habana-runtime-1.24.1-482/lib` is a copy of the
#: `habanalabs-* 1.24.1-482` set with every ELF's `RPATH` set to `$ORIGIN`, so each
#: library resolves its siblings from that directory and never from
#: `/usr/lib/habanalabs` or a stray build tree. `ldd` reports zero references to
#: the system install and seven to the pinned copy.
#:
#: That matters because the failure this path kept hitting was a **mixed** runtime:
#: `libSynapse.so` from one installation and `libSynapseMme.so` from another. The
#: system path still works and is the fallback, but the pinned copy is what a
#: deployment should name.
_PINNED_RUNTIME = "/opt/habana-runtime-1.24.1-482/lib/libSynapse.so"
_LIBRARY = os.environ.get(
    "SGLANG_HPU_SYNAPSE",
    _PINNED_RUNTIME if os.path.exists(_PINNED_RUNTIME)
    else "/usr/lib/habanalabs/libSynapse.so",
)

SYN_SUCCESS = 0
SYN_TYPE_INVALID = 0

_HABANA_DIM_MAX = 25
_NAME_MAX = 1024

_SYN_DEVICE_GAUDI2 = 4  # synDeviceGaudi2
_DATA_TENSOR = 0
_HOST_TO_DRAM = 0

#: The device handle, acquired once per process.
#:
#: ``synDeviceAcquireByDeviceType`` is exclusive: a second call in the same
#: process returns ``synStatus 20`` (``synDeviceAlreadyAcquired``), so a second
#: RecipeRunner could not be constructed while the first was alive. That is
#: fine for one recipe and fatal for a step, which needs either forty recipes
#: -- one per layer, each with its own weights -- or one recipe holding all
#: forty layers. Sharing the handle keeps the first option open.
_DEVICE: "ctypes.c_uint32 | None" = None
_DEVICE_LIB = None


def _acquire_device(lib) -> "ctypes.c_uint32":
    """The process-wide device handle, acquiring it on first use."""
    global _DEVICE, _DEVICE_LIB
    if _DEVICE is None:
        if _DEVICE_LIB is None:
            _DEVICE_LIB = lib
            _DEVICE_LIB.synInitialize()
        handle = ctypes.c_uint32(0)
        code = _DEVICE_LIB.synDeviceAcquireByDeviceType(
            ctypes.byref(handle), _SYN_DEVICE_GAUDI2
        )
        if code != 0:
            raise SynapseError(
                f"synDeviceAcquireByDeviceType({_SYN_DEVICE_GAUDI2}) failed: "
                f"synStatus={code}"
            )
        _DEVICE = handle
    return _DEVICE
_DRAM_TO_HOST = 1

_RECIPE_ATTRIBUTE_WORKSPACE_SIZE = 0
_RECIPE_ATTRIBUTE_DEVICE_MEMORY_SIZE = 6

# synDataType -> bytes per element (synapse_common_types.h).
_DTYPE_BYTES = {
    1: 1,  # syn_type_fixed / int8
    2: 2,  # syn_type_bf16
    4: 4,  # syn_type_single / float
    8: 2,  # syn_type_int16
    16: 4,  # syn_type_int32
    32: 1,  # syn_type_uint8
    64: 0.5,  # syn_type_int4
    128: 0.5,  # syn_type_uint4
    256: 2,  # syn_type_fp16
    512: 2,  # syn_type_uint16
    1024: 4,  # syn_type_uint32
    2048: 4,  # syn_type_tf32
    4096: 4,  # syn_type_hb_float
    8192: 1,  # syn_type_fp8_143
    16384: 1,  # syn_type_fp8_152
    32768: 8,  # syn_type_int64
    65536: 8,  # syn_type_uint64
}

# The workspace the vendor's own runner allocates, regardless of what the recipe
# reports (256 bytes for a three-tensor add).
_DEFAULT_WORKSPACE_BYTES = 1024 * 1024


class _LaunchTensorInfo(ctypes.Structure):
    """synLaunchTensorInfo (synapse_api_types.h)."""

    _fields_ = [
        ("tensorName", ctypes.c_char_p),
        ("pTensorAddress", ctypes.c_uint64),
        ("tensorType", ctypes.c_int),
        ("tensorSize", ctypes.c_uint64 * _HABANA_DIM_MAX),
        ("tensorId", ctypes.c_uint64),
    ]


class _LaunchTensorInfoExt(ctypes.Structure):
    """synRetrievedLaunchTensorInfoExt (synapse_api_types.h)."""

    _fields_ = [
        ("tensorName", ctypes.c_char * _NAME_MAX),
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


@dataclass(frozen=True)
class RecipeTensor:
    """One launch tensor, as the recipe describes it."""

    name: str
    tensor_id: int
    section: int
    offset: int
    bytes: int
    shape: tuple
    is_input: bool

    @property
    def section_end(self) -> int:
        return self.offset + self.bytes


class SynapseError(RuntimeError):
    """A Synapse call returned a non-success status."""


def _bind(lib: ctypes.CDLL) -> None:
    lib.synInitialize.restype = ctypes.c_int
    lib.synInitialize.argtypes = []
    lib.synDestroy.restype = ctypes.c_int
    lib.synDestroy.argtypes = []

    lib.synDeviceAcquireByDeviceType.restype = ctypes.c_int
    lib.synDeviceAcquireByDeviceType.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
    ]
    lib.synDeviceRelease.restype = ctypes.c_int
    lib.synDeviceRelease.argtypes = [ctypes.c_uint32]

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

    # **`synHostMalloc`, not `create_string_buffer` plus `synHostMap`.**
    # A `synHostMap`'d `create_string_buffer` carries one copy and then faults
    # the device -- measured, at 4 KiB, 64 KiB, 256 KiB and 1 MiB alike --
    # while forty consecutive copies out of a `synHostMalloc` buffer into
    # `synDeviceMalloc` memory succeed. The vendor's own tests allocate host
    # buffers this way and never call `synHostMap`. The `synHostMap` failure
    # this file used to work around ("failed with synStatus 1 ... the mapping
    # table filled up") was this, and unmapping was treating the symptom.
    lib.synHostMalloc.restype = ctypes.c_int
    lib.synHostMalloc.argtypes = [ctypes.c_uint32, ctypes.c_uint64,
                                  ctypes.c_uint32,
                                  ctypes.POINTER(ctypes.c_void_p)]
    lib.synHostFree.restype = ctypes.c_int
    lib.synHostFree.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                                ctypes.c_uint32]
    lib.synHostMap.restype = ctypes.c_int
    lib.synHostMap.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p]
    lib.synHostUnmap.restype = ctypes.c_int
    lib.synHostUnmap.argtypes = [ctypes.c_uint32, ctypes.c_void_p]

    lib.synMemCopyAsync.restype = ctypes.c_int
    lib.synMemCopyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
    ]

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

    lib.synRecipeDeSerialize.restype = ctypes.c_int
    lib.synRecipeDeSerialize.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
    ]
    lib.synRecipeDestroy.restype = ctypes.c_int
    lib.synRecipeDestroy.argtypes = [ctypes.c_void_p]
    lib.synRecipeGetAttribute.restype = ctypes.c_int
    lib.synRecipeGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint,
        ctypes.c_void_p,
    ]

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
        ctypes.POINTER(_LaunchTensorInfoExt),
    ]

    lib.synLaunch.restype = ctypes.c_int
    lib.synLaunch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_LaunchTensorInfo),
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]


class RecipeRunner:
    """Loads a recipe once and can launch it repeatedly.

    The device and the recipe are held open for the life of the object, and the
    device buffers are allocated once, so a launch costs the upload, the
    ``synLaunch`` and the read-back.
    """

    def __init__(self, recipe_path: str, workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES):
        if not os.path.isfile(recipe_path):
            raise FileNotFoundError(
                errno.ENOENT, "no such recipe", recipe_path
            )
        self._lib = ctypes.CDLL(_LIBRARY)
        _bind(self._lib)

        self._device = _acquire_device(self._lib)
        self._recipe = ctypes.c_void_p()
        self._status(
            "synRecipeDeSerialize",
            self._lib.synRecipeDeSerialize(
                ctypes.byref(self._recipe), recipe_path.encode()
            ),
        )
        self._stream = ctypes.c_void_p()
        self._status(
            "synStreamCreateGeneric",
            self._lib.synStreamCreateGeneric(
                ctypes.byref(self._stream), self._device.value, 0
            ),
        )

        self.tensors = self._describe_tensors()
        # Tensors uploaded once and kept resident; see bind().
        self._bound: set[str] = set()
        self._section_base: dict[int, int] = {}
        self._section_bytes: dict[int, int] = {}
        self._allocate_device_memory()

        self._workspace_bytes = workspace_bytes
        self._workspace = ctypes.c_uint64(0)
        self._status(
            "synDeviceMalloc(workspace)",
            self._lib.synDeviceMalloc(
                self._device.value,
                self._workspace_bytes,
                0,
                0,
                ctypes.byref(self._workspace),
            ),
        )

    # -- construction helpers ------------------------------------------------

    def _status(self, what: str, code: int) -> None:
        if code != SYN_SUCCESS:
            raise SynapseError(f"{what} failed: synStatus={code}")

    def _describe_tensors(self) -> list[RecipeTensor]:
        amount = ctypes.c_uint32()
        self._status(
            "synTensorRetrieveLaunchAmount",
            self._lib.synTensorRetrieveLaunchAmount(
                self._recipe, ctypes.byref(amount)
            ),
        )
        count = amount.value
        if count == 0:
            return []

        ids = (ctypes.c_uint64 * count)()
        self._status(
            "synTensorRetrieveLaunchIds",
            self._lib.synTensorRetrieveLaunchIds(self._recipe, ids, count),
        )
        infos = (_LaunchTensorInfoExt * count)()
        for index in range(count):
            infos[index].tensorId = ids[index]
        self._status(
            "synTensorRetrieveLaunchInfoByIdExt",
            self._lib.synTensorRetrieveLaunchInfoByIdExt(
                self._recipe, count, infos
            ),
        )

        tensors = []
        for info in infos:
            shape = tuple(list(info.tensorMaxSize)[: info.tensorDims])
            element_bytes = _DTYPE_BYTES.get(info.tensorDataType)
            if element_bytes is None:
                raise SynapseError(
                    f"tensor {info.tensorName!r} has unknown dtype "
                    f"{info.tensorDataType}"
                )
            extent = element_bytes
            for dim in shape:
                extent *= dim
            tensors.append(
                RecipeTensor(
                    name=info.tensorName.decode("utf-8", "replace"),
                    tensor_id=info.tensorId,
                    section=info.tensorSectionId,
                    offset=info.tensorOffsetInSection,
                    bytes=int(extent),
                    shape=shape,
                    is_input=bool(info.isInput),
                )
            )
        return tensors

    def _allocate_device_memory(self) -> None:
        """One device buffer per section, sized to the tensors that live in it.

        ``synRecipeSectionGetProp`` returns synFail for user-memory sections --
        on recipes from the bridge as well as ones we declared -- so the size
        comes from the tensors. The offset is a byte offset into the section.
        """
        for tensor in self.tensors:
            end = tensor.section_end
            if end > self._section_bytes.get(tensor.section, 0):
                self._section_bytes[tensor.section] = end
        for section, size in self._section_bytes.items():
            address = ctypes.c_uint64(0)
            self._status(
                f"synDeviceMalloc(section {section}, {size})",
                self._lib.synDeviceMalloc(
                    self._device.value, size, 0, 0, ctypes.byref(address)
                ),
            )
            self._section_base[section] = address.value

    # -- launching -----------------------------------------------------------

    def bind(self, name: str, payload: bytes) -> None:
        """Upload one tensor and leave it resident across launches.

        For weights. A step's activations change every launch and have to be
        copied; its parameters do not, and copying hundreds of megabytes per
        step would dominate it. A bound tensor is uploaded here and skipped by
        :meth:`launch`, so the cost is paid once.

        This is why the recipe does not need its weights baked as const
        sections: leaving them resident achieves the same thing without the
        weights having to travel through a declaration.
        """
        tensor = self._tensor(name)
        if len(payload) != tensor.bytes:
            raise ValueError(
                f"{name}: {len(payload)} bytes given, {tensor.bytes} expected"
            )
        buffer = self._bind(name, payload)
        self._bound.add(name)
        self._status(
            "synStreamSynchronize(bind)",
            self._lib.synStreamSynchronize(self._stream),
        )
        # The same leak as launch(): a bind that maps and never unmaps fills
        # the host-mapping table, and binding forty layers' weights is a lot of
        # binds. The unmap comes after the synchronise, not before it -- the
        # copy is asynchronous on the stream, so unmapping first would release
        # the source buffer while the DMA was still reading it.
        self._release(buffer)

    def _stage(self, payload: bytes, name: str):
        """A `synHostMalloc` buffer holding `payload`, ready for a DMA.

        The return value is a `c_void_p` to the device-visible host buffer, not
        a Python buffer: the addresses that matter are the ones the driver is
        given, and `synHostFree` needs the same pointer back.
        """
        tensor = self._tensor(name)
        handle = ctypes.c_void_p(0)
        self._status(
            f"synHostMalloc({name})",
            self._lib.synHostMalloc(self._device.value, tensor.bytes, 0,
                                    ctypes.byref(handle)),
        )
        ctypes.memmove(handle.value, payload, tensor.bytes)
        return handle

    def _release(self, handle) -> None:
        """Free a staging buffer. Fatal if it fails: this is bookkeeping."""
        if handle:
            self._status("synHostFree", self._lib.synHostFree(
                self._device.value, handle, 0))

    def _tensor(self, name: str):
        for tensor in self.tensors:
            if tensor.name == name:
                return tensor
        raise KeyError(f"{name} is not a tensor of this recipe")

    def _bind(self, name: str, payload: bytes) -> None:
        """One host->device copy, with the host map it needs to happen at all."""
        tensor = self._tensor(name)
        buffer = self._stage(payload, name)
        self._status(
            f"synMemCopyAsync({name} -> device)",
            self._lib.synMemCopyAsync(
                self._stream,
                ctypes.cast(buffer, ctypes.c_void_p).value,
                tensor.bytes,
                self._section_base[tensor.section] + tensor.offset,
                _HOST_TO_DRAM,
            ),
        )
        return buffer

    @property
    def bound(self) -> "set[str]":
        """The tensors :meth:`bind` has been given. Read-only."""
        return set(self._bound)

    def launch(
        self, inputs: dict[str, bytes], want: "set[str] | None" = None
    ) -> dict[str, bytes]:
        """Run the recipe once and return the requested tensors' contents.

        ``want`` names the tensors to read back; ``None`` means every non-input
        tensor, which is what a diagnostic wants and what a served step must
        not ask for. The layer recipe has 134 non-input tensors including the
        expert weight buffers -- 141 MB each -- and downloading all of them on
        every launch costs about 400 ms, which is most of a step. A step wants
        one tensor back.

        Tensors already :meth:`bind`-ed are left alone: their device memory
        holds the value from the bind, and re-copying them per launch is the
        cost binding exists to avoid.
        """
        # Stage only what this launch actually moves: the tensors being fed
        # and the tensors being read back. Everything else is written by the
        # graph and never crosses the bus -- but it was being allocated and
        # mapped anyway, which for the layer recipe is 402 MB of host buffers
        # and 176 mappings per launch, and cost about 350 ms of a 400 ms step.
        moved = set(inputs) | (set(want) if want is not None else {
            t.name for t in self.tensors if not t.is_input
        })
        staging: dict[str, ctypes.Array] = {}
        for tensor in self.tensors:
            if tensor.name in self._bound or tensor.name not in moved:
                continue
            if tensor.name in inputs:
                payload = inputs[tensor.name]
                if len(payload) != tensor.bytes:
                    raise ValueError(
                        f"{tensor.name}: {len(payload)} bytes given, "
                        f"{tensor.bytes} expected"
                    )
            else:
                payload = bytes(tensor.bytes)
            staging[tensor.name] = self._stage(payload, tensor.name)

        for tensor in self.tensors:
            if tensor.name not in staging:
                continue
            device_address = (
                self._section_base[tensor.section] + tensor.offset
            )
            self._status(
                f"synMemCopyAsync({tensor.name} -> device)",
                self._lib.synMemCopyAsync(
                    self._stream,
                    staging[tensor.name].value,
                    tensor.bytes,
                    device_address,
                    _HOST_TO_DRAM,
                ),
            )
        self._status(
            "synStreamSynchronize(upload)",
            self._lib.synStreamSynchronize(self._stream),
        )

        info = (_LaunchTensorInfo * len(self.tensors))()
        ctypes.memset(ctypes.byref(info), 0, ctypes.sizeof(info))
        for index, tensor in enumerate(self.tensors):
            info[index].tensorName = tensor.name.encode()
            info[index].pTensorAddress = (
                self._section_base[tensor.section] + tensor.offset
            )
            info[index].tensorType = _DATA_TENSOR
            info[index].tensorId = tensor.tensor_id

        # flags = 0: the tensors are identified by the ids above.
        self._status(
            "synLaunch",
            self._lib.synLaunch(
                self._stream,
                info,
                len(self.tensors),
                self._workspace.value,
                self._recipe,
                0,
            ),
        )
        self._status(
            "synStreamSynchronize",
            self._lib.synStreamSynchronize(self._stream),
        )

        outputs: dict[str, bytes] = {}
        for tensor in self.tensors:
            if tensor.name not in staging:
                continue
            device_address = self._section_base[tensor.section] + tensor.offset
            self._status(
                f"synMemCopyAsync({tensor.name} <- device)",
                self._lib.synMemCopyAsync(
                    self._stream,
                    device_address,
                    tensor.bytes,
                    ctypes.cast(staging[tensor.name], ctypes.c_void_p).value,
                    _DRAM_TO_HOST,
                ),
            )
            self._status(
                "synStreamSynchronize(download)",
                self._lib.synStreamSynchronize(self._stream),
            )
            _host = staging[tensor.name]
            outputs[tensor.name] = ctypes.string_at(_host.value, tensor.bytes)
        # Free every staging buffer, including the tensors that were not read
        # back. `synHostMalloc` buffers are the driver's, so they have to be
        # given back; there is no mapping table to overflow any more.
        for _handle in staging.values():
            self._release(_handle)
        return outputs

    # -- teardown ------------------------------------------------------------

    def close(self) -> None:
        """Release everything. Safe to call twice."""
        if getattr(self, "_lib", None) is None:
            return
        if getattr(self, "_stream", None):
            self._lib.synStreamDestroy(self._stream)
            self._stream = ctypes.c_void_p()
        if getattr(self, "_workspace", None) and self._workspace.value:
            self._lib.synDeviceFree(
                self._device.value, self._workspace.value, 0
            )
            self._workspace = ctypes.c_uint64(0)
        for address in getattr(self, "_section_base", {}).values():
            self._lib.synDeviceFree(self._device.value, address, 0)
        self._section_base = {}
        if getattr(self, "_recipe", None):
            self._lib.synRecipeDestroy(self._recipe)
            self._recipe = ctypes.c_void_p()
        # The device and the library are process-wide and deliberately NOT
        # released here. They were, and that made a runner's close release the
        # device out from under every other runner: constructing a third after
        # two closes failed with synStatus 28, synUninitialized, because the
        # shared handle pointed at a device that had gone away. A runner owns
        # its stream, its memory and its recipe; it does not own the device.
        self._lib = None

    @staticmethod
    def shutdown() -> None:
        """Release the process-wide device. For teardown, not for closing a
        runner."""
        global _DEVICE, _DEVICE_LIB
        if _DEVICE_LIB is not None and _DEVICE is not None:
            _DEVICE_LIB.synDeviceRelease(_DEVICE.value)
            _DEVICE_LIB.synDestroy()
        _DEVICE = None
        _DEVICE_LIB = None

    def __enter__(self) -> "RecipeRunner":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
