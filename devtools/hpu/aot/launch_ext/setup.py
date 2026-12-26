# SPDX-License-Identifier: Apache-2.0
"""Build the AOT recipe launcher against the installed Gaudi bridge.

**Modelled on ``1Cat-vLLM-Gaudi/csrc/deepseek_v4/pytorch/setup.py``**, which builds
``hpu_dsv4_sparse_attn_pt2`` -- the extension sglang's ``native.py`` already loads
with ``torch.ops.load_library``. That file is the working proof that a pybind11
extension can reach Synapse in a process the bridge owns, so the includes and the
library linking here are taken from it rather than invented.

What differs is the name and the size: this builds one small module that calls
Synapse directly, instead of forty ops that mostly call the bridge.

The two directories are the bridge's source and build trees, and they are needed
because some of the headers the bridge's own extensions include are not installed
with the wheel -- only the ones under ``get_include_dir()`` are. Set:

    GAUDI_PYTORCH_BRIDGE_ROOT=<repo>/3rdparty/gaudi-pytorch-bridge
    GAUDI_PYTORCH_BRIDGE_BUILD_ROOT=/data/bridge-vendored-build   (devtools/hpu/build_bridge.sh)

**And it links nothing explicitly.** ``torch.utils.cpp_extension`` already links
``libtorch``, and the Synapse symbols resolve at load time against the
``libSynapse.so`` the bridge has mapped -- which is the whole point of building an
extension rather than calling through ctypes.
"""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
from habana_frameworks.torch.utils.lib_utils import get_include_dir, get_lib_dir
import habana_frameworks.torch as htorch

#: Match the Habana PyTorch backend variant the runtime actually loads: the
#: "fork" build exposes the plain names, the upstream build the ``.upstream`` ones.
_LIB_SUFFIX = "" if htorch.is_torch_fork else ".upstream"


def directory(name):
    value = os.environ.get(name)
    if not value or not Path(value).is_dir():
        raise RuntimeError(f"{name} must point to the matching Gaudi bridge tree")
    return Path(value).resolve()


bridge = directory("GAUDI_PYTORCH_BRIDGE_ROOT")
build = directory("GAUDI_PYTORCH_BRIDGE_BUILD_ROOT")

includes = [
    get_include_dir(),
    "/usr/include/habanalabs",
    "/usr/include/habanalabs/hl_logger",
    str(bridge),
    str(bridge / "pytorch_helpers"),
    str(bridge / "python_packages/habana_frameworks/torch/jit/csrc"),
    str(bridge / "pytorch_helpers/habana_helpers/habana_serialization/include"),
    str(build),
    str(build / "_deps"),
    str(build / "_deps/abseil-cpp-src"),
    str(build / "_deps/magic_enum-src/include"),
    str(build / "_deps/fmt-src/include"),
    str(build / "_deps/exprtk-src/include"),
    str(build / "_deps/nlohmann_json-src/include"),
]

setup(
    name="hpu_dsv4_aot_launch",
    ext_modules=[
        CppExtension(
            "hpu_dsv4_aot_launch",
            ["aot_launch.cpp"],
            include_dirs=includes,
            library_dirs=[get_lib_dir()],
            extra_compile_args=["-std=c++17", "-O2"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
