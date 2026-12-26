# SPDX-License-Identifier: Apache-2.0
"""Build the runtime query module against the vendored Gaudi bridge's headers (3rdparty/gaudi-pytorch-bridge, built by
devtools/hpu/build_bridge.sh); GAUDI_PYTORCH_BRIDGE_ROOT / GAUDI_PYTORCH_BRIDGE_BUILD_ROOT override the locations."""

import os
from pathlib import Path

import habana_frameworks.torch as htorch
from habana_frameworks.torch.utils.lib_utils import get_include_dir, get_lib_dir
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

# The runtime loads the fork build's plain library names or the upstream build's .upstream ones.
_LIB_SUFFIX = "" if htorch.is_torch_fork else ".upstream"


def directory(name: str, default: Path) -> Path:
    value = Path(os.environ.get(name) or default)
    if not value.is_dir():
        raise RuntimeError(f"{name} ({value}) must point to the matching Gaudi bridge headers")
    return value.resolve()


bridge = directory("GAUDI_PYTORCH_BRIDGE_ROOT", Path(__file__).resolve().parents[3] / "3rdparty" / "gaudi-pytorch-bridge")
build = directory("GAUDI_PYTORCH_BRIDGE_BUILD_ROOT", Path("/data/bridge-vendored-build"))
deps = bridge.parent / "gaudi-pytorch-bridge-deps"
includes = [
    get_include_dir(),
    "/usr/include/habanalabs",
    "/usr/include/habanalabs/hl_logger",
    "/usr/lib/habanatools/include",
    str(bridge),
    str(bridge / "pytorch_helpers"),
    str(bridge / "python_packages/habana_frameworks/torch/jit/csrc"),
    str(bridge / "pytorch_helpers/habana_helpers/habana_serialization/include"),
    str(build),
    str(build / "_deps"),
    str(deps / "abseil-cpp"),
    str(deps / "magic_enum/include"),
    str(deps / "fmt/include"),
    str(deps / "exprtk/include"),
    str(deps / "nlohmann_json/include"),
]

setup(
    name="hpu_runtime_pt2",
    ext_modules=[
        CppExtension(
            "hpu_runtime_pt2",
            ["hpu_runtime_pt2.cpp"],
            include_dirs=includes,
            library_dirs=[get_lib_dir()],
            libraries=[f"habana_pytorch2_plugin{_LIB_SUFFIX}", f"habana_pytorch_backend{_LIB_SUFFIX}"],
            extra_compile_args=["-O2", "-std=c++17", "-DFMT_HEADER_ONLY=1", "-DGENERIC_HELPERS"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
