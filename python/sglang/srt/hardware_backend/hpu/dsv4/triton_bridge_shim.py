"""Bridge-side launch glue for the Triton Gaudi2 backend.

The Triton backend's driver calls four names on
``habana_frameworks.torch._hpu_C``:

    _triton_gaudi_launch_abi()
    _triton_gaudi_register_artifact(hash, elf, manifest_json, device)
    _triton_gaudi_unregister_artifact(handle)
    _triton_gaudi_launch(handle, grid, stream, tensors, scalar_params)

The installed SynapseAI Bridge does not yet provide them (upstream:
HabanaAI/gaudi-pytorch-bridge#22). This module supplies them, so the Triton path
does not have to wait.

Three of the four are file operations. The perf library resolves each kernel's
binary as ``$TRITON_GAUDI_ARTIFACT_DIR/<artifact_hash>.elf``
(``runtime/perf_lib.cpp``), so registering an artifact is writing that file and
unregistering it is removing it -- there is no registry to maintain.

The fourth, the launch, builds a ``LaunchParamsV1`` and creates one Synapse
node carrying the fixed GUID ``triton_gaudi2_v1``. Synapse then calls
``InstantiateTpcKernel`` in ``libtriton_gaudi_perf.so``, which the driver has
already put on ``GC_KERNEL_PATH``. The node creation itself lives in the small
C++ helper beside this module, because it needs the Synapse C API.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import struct
import threading
from typing import Any

# The launch ABI the driver validates against.
_LAUNCH_ABI_MAJOR = 1
_LAUNCH_ABI_MINOR = 10
_LAUNCH_ABI_TARGET = "gaudi2"
_LAUNCH_ABI_GUID = "triton_gaudi2_v1"

# Must match LaunchParamsV1 in the fork's runtime/launch_abi.h.
_LAUNCH_PARAMS_MAGIC = 0x31475452
_MAX_INDEX_SPACE_RANK = 5
_MAX_SCALAR_PARAMS = 32
_ARTIFACT_HASH_CHARS = 64

# KernelKind, as declared in launch_abi.h.
_KERNEL_KINDS = {
    "elementwise": 0,
    "fused_add_rms_norm": 1,
    "silu_and_mul": 2,
    "gdn_decode_packed": 3,
    "gdn_decode_conv_packed": 4,
    "gdn_qk_conv_packed": 5,
    "gdn_decode_value_conv_packed": 6,
    "dynamic_quant": 7,
    "silu_and_mul_dynamic_quant": 8,
    "rms_norm": 9,
    "quant_roundtrip": 10,
}

# TensorDataType values from tpc_lib_api, indexed by the manifest's name.
# tpc_lib_api::TensorDataType is a bitmask, so these are powers of two and not
# a sequence. perf_lib compares this value against the tensor geometry the
# Bridge supplies, so a wrong table fails every launch.
_TENSOR_DTYPES = {
    "i8": 1 << 2,     # DATA_I8
    "u8": 1 << 3,     # DATA_U8
    "i16": 1 << 6,    # DATA_I16
    "u16": 1 << 7,    # DATA_U16
    "bf16": 1 << 8,   # DATA_BF16
    "f32": 1 << 12,   # DATA_F32
}


class _LaunchParamsV1(ctypes.Structure):
    """Byte-for-byte image of triton::gaudi::LaunchParamsV1.

    Natural alignment, deliberately: ``sizeof`` must be 272 because
    ``perf_lib.cpp`` compares ``nodeParamsSize`` against ``sizeof`` exactly.
    Packing this struct gives 265 and every launch would be refused.
    """

    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_major", ctypes.c_uint16),
        ("abi_minor", ctypes.c_uint16),
        ("input_count", ctypes.c_uint16),
        ("output_count", ctypes.c_uint16),
        ("scalar_count", ctypes.c_uint16),
        ("index_space_rank", ctypes.c_uint16),
        ("block_size", ctypes.c_uint32),
        ("logical_size", ctypes.c_uint32),
        ("tensor_dtype", ctypes.c_uint32),
        ("kernel_kind", ctypes.c_uint32),
        ("grid", ctypes.c_uint64 * _MAX_INDEX_SPACE_RANK),
        ("scalar_params", ctypes.c_uint32 * _MAX_SCALAR_PARAMS),
        ("artifact_hash", ctypes.c_char * (_ARTIFACT_HASH_CHARS + 1)),
    ]


def artifact_directory() -> Path:
    """Where the perf library looks for kernel binaries."""
    configured = os.environ.get("TRITON_GAUDI_ARTIFACT_DIR")
    if not configured:
        raise RuntimeError(
            "TRITON_GAUDI_ARTIFACT_DIR is not set; the Triton Gaudi driver "
            "sets it in prepare_environment() and must run first")
    return Path(configured)


class Artifact:
    """One registered kernel binary and the manifest describing it."""

    __slots__ = ("artifact_hash", "path", "manifest")

    def __init__(self, artifact_hash: str, path: Path, manifest: dict[str, Any]):
        self.artifact_hash = artifact_hash
        self.path = path
        self.manifest = manifest


class LaunchError(RuntimeError):
    pass


class _Helper:
    """Loads the C++ Synapse helper on first use."""

    def __init__(self) -> None:
        self._library: ctypes.CDLL | None = None
        self._lock = threading.Lock()

    def library(self) -> ctypes.CDLL:
        if self._library is not None:
            return self._library
        with self._lock:
            if self._library is not None:
                return self._library
            configured = os.environ.get("TRITON_GAUDI_BRIDGE_HELPER")
            path = (
                Path(configured)
                if configured
                else Path(__file__).parent / "libtriton_gaudi_bridge.so"
            )
            if not path.is_file():
                raise LaunchError(
                    f"Triton Gaudi Bridge helper not found at {path}; build it "
                    "from host/triton_gaudi_bridge.cpp or set "
                    "TRITON_GAUDI_BRIDGE_HELPER")
            library = ctypes.CDLL(str(path))
            library.triton_gaudi_launch_node.restype = ctypes.c_int
            library.triton_gaudi_launch_node.argtypes = [
                ctypes.c_void_p,                  # stream
                ctypes.c_void_p,                  # kernel params
                ctypes.c_uint,                    # params size
                ctypes.c_char_p,                  # guid
                ctypes.POINTER(ctypes.c_void_p),  # tensor device addresses
                ctypes.POINTER(ctypes.c_uint64),  # tensor element counts
                ctypes.POINTER(ctypes.c_uint),    # tensor dtypes
                ctypes.c_uint,                    # tensor count
                ctypes.c_char_p,                  # node name
            ]
            self._library = library
            return library


_HELPER = _Helper()


class TritonGaudiBridgeShim:
    """The four functions the Triton Gaudi driver requires."""

    def __init__(self) -> None:
        self._artifacts: dict[int, Artifact] = {}
        self._next_handle = 1
        self._lock = threading.Lock()

    def _triton_gaudi_launch_abi(self) -> dict[str, Any]:
        return {
            "major": _LAUNCH_ABI_MAJOR,
            "minor": _LAUNCH_ABI_MINOR,
            "target": _LAUNCH_ABI_TARGET,
            "kernel_guid": _LAUNCH_ABI_GUID,
            "graph_op": True,
        }

    def _triton_gaudi_register_artifact(
        self,
        artifact_hash: str,
        elf: bytes,
        manifest_json: str,
        device: Any,
    ) -> int:
        if len(artifact_hash) != _ARTIFACT_HASH_CHARS:
            raise LaunchError(
                f"artifact hash must be {_ARTIFACT_HASH_CHARS} characters, "
                f"got {len(artifact_hash)}")
        if not elf.startswith(b"\x7fELF"):
            raise LaunchError("artifact is not an ELF image")

        # This is the whole of registration: the perf library finds the kernel
        # by hash in this directory.
        directory = artifact_directory()
        path = directory / f"{artifact_hash}.elf"
        temporary = path.with_suffix(".elf.partial")
        temporary.write_bytes(elf)
        os.chmod(temporary, 0o600)
        temporary.replace(path)

        with self._lock:
            handle = self._next_handle
            self._next_handle += 1
            self._artifacts[handle] = Artifact(
                artifact_hash, path, json.loads(manifest_json))
        return handle

    def _triton_gaudi_unregister_artifact(self, handle: int) -> None:
        with self._lock:
            artifact = self._artifacts.pop(handle, None)
        if artifact is None:
            return
        try:
            artifact.path.unlink()
        except FileNotFoundError:
            pass

    def _build_launch_params(
        self,
        artifact: Artifact,
        grid: list[int],
        tensors: list[Any],
        scalar_params: list[int],
    ) -> _LaunchParamsV1:
        manifest = artifact.manifest
        arguments = manifest["arguments"]
        tensor_specs = [spec for spec in arguments if spec["kind"] == "tensor"]
        scalar_specs = [spec for spec in arguments if spec["kind"] == "scalar"]

        if len(tensors) != len(tensor_specs):
            raise LaunchError(
                f"manifest declares {len(tensor_specs)} tensors, launch passed "
                f"{len(tensors)}")
        if len(scalar_params) > _MAX_SCALAR_PARAMS:
            raise LaunchError(
                f"at most {_MAX_SCALAR_PARAMS} scalar parameters are supported, "
                f"got {len(scalar_params)}")
        if not grid or len(grid) > _MAX_INDEX_SPACE_RANK:
            raise LaunchError(
                f"grid must have 1..{_MAX_INDEX_SPACE_RANK} dimensions, "
                f"got {len(grid)}")

        # The manifest keys are GaudiProgram.manifest()'s: `kind`, `tensor_dtype`,
        # `input_args`/`output_args`, `index_space.block_size`, and `parameters`.
        dtype_name = manifest.get("tensor_dtype", "")
        if dtype_name not in _TENSOR_DTYPES:
            raise LaunchError(f"unsupported tensor dtype {dtype_name!r}")
        kind = _KERNEL_KINDS.get(manifest.get("kind", ""))
        if kind is None:
            raise LaunchError(
                f"manifest names an unknown kernel kind {manifest.get('kind')!r}; "
                "add it to KernelKind and to perf_lib's whitelist before it can "
                "launch")

        index_space = manifest.get("index_space", {})
        # logical_size is the logical row width, which perf_lib reads as n_cols
        # for the quantising kinds. It lives in `parameters`.
        parameters = manifest.get("parameters") or {}

        params = _LaunchParamsV1()
        params.magic = _LAUNCH_PARAMS_MAGIC
        params.abi_major = _LAUNCH_ABI_MAJOR
        params.abi_minor = _LAUNCH_ABI_MINOR
        params.input_count = len(manifest.get("input_args", ()))
        params.output_count = len(manifest.get("output_args", ()))
        params.scalar_count = len(scalar_params)
        params.index_space_rank = len(grid)
        params.block_size = int(index_space.get("block_size", 0))
        params.logical_size = int(parameters.get("n_cols", 0))
        params.tensor_dtype = _TENSOR_DTYPES[dtype_name]
        params.kernel_kind = kind
        for index, value in enumerate(grid):
            params.grid[index] = value
        for index, value in enumerate(scalar_params):
            params.scalar_params[index] = value
        params.artifact_hash = artifact.artifact_hash.encode("ascii")

        del scalar_specs
        return params

    def _triton_gaudi_launch(
        self,
        handle: int,
        grid: list[int],
        stream: int,
        tensors: list[Any],
        scalar_params: list[int],
    ) -> None:
        with self._lock:
            artifact = self._artifacts.get(handle)
        if artifact is None:
            raise LaunchError("unknown or released Triton Gaudi artifact handle")

        params = self._build_launch_params(artifact, grid, tensors, scalar_params)

        addresses = (ctypes.c_void_p * len(tensors))(
            *[tensor.data_ptr() for tensor in tensors])
        counts = (ctypes.c_uint64 * len(tensors))(
            *[tensor.numel() for tensor in tensors])
        dtypes = (ctypes.c_uint * len(tensors))(
            *[_TENSOR_DTYPES[artifact.manifest["arguments"][index]["dtype"]]
              for index in range(len(tensors))])

        library = _HELPER.library()
        status = library.triton_gaudi_launch_node(
            ctypes.c_void_p(stream),
            ctypes.byref(params),
            ctypes.sizeof(params),
            _LAUNCH_ABI_GUID.encode("ascii"),
            addresses,
            counts,
            dtypes,
            len(tensors),
            b"triton_gaudi2",
        )
        if status != 0:
            raise LaunchError(
                f"Synapse refused the node for artifact "
                f"{artifact.artifact_hash[:12]}... (status {status})")


def install() -> TritonGaudiBridgeShim:
    """Attach the shim's four functions to ``_hpu_C`` if they are missing.

    Returns the shim so a caller can inspect it. Existing Bridge functions are
    never replaced: if a future Bridge provides them, that implementation wins.
    """
    from habana_frameworks.torch import _hpu_C

    shim = TritonGaudiBridgeShim()
    for name in (
        "_triton_gaudi_launch_abi",
        "_triton_gaudi_register_artifact",
        "_triton_gaudi_unregister_artifact",
        "_triton_gaudi_launch",
    ):
        if not hasattr(_hpu_C, name):
            setattr(_hpu_C, name, getattr(shim, name))
    return shim


if __name__ == "__main__":
    # Report the ABI surface without needing a device.
    import pprint

    pprint.pprint(TritonGaudiBridgeShim()._triton_gaudi_launch_abi())
    print("launch params size:", ctypes.sizeof(_LaunchParamsV1))
    print("artifact directory:", artifact_directory())
