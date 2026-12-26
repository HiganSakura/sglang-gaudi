# SPDX-License-Identifier: Apache-2.0
"""The host-poll probe op, built like the production extension (../../../pytorch/setup.py)."""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
from habana_frameworks.torch.utils.lib_utils import get_include_dir, get_lib_dir
import habana_frameworks.torch as htorch

# Match the Habana PyTorch backend variant that the runtime actually loads:
# the "fork" build exposes the plain names, the upstream build the .upstream ones.
_LIB_SUFFIX = "" if htorch.is_torch_fork else ".upstream"


def directory(name):
    value = os.environ.get(name)
    if not value or not Path(value).is_dir():
        raise RuntimeError(f"{name} must point to the matching Gaudi Bridge headers")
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
if os.environ.get("GAUDI_HL_LOGGER_INCLUDE"):
    includes.append(str(directory("GAUDI_HL_LOGGER_INCLUDE")))

setup(
    name="hpu_dsv41_host_poll_pt2",
    ext_modules=[
        CppExtension(
            "hpu_dsv41_host_poll_pt2",
            ["hpu_dsv41_host_poll_pt2.cpp"],
            include_dirs=includes,
            library_dirs=[get_lib_dir()],
            libraries=[f"habana_pytorch2_plugin{_LIB_SUFFIX}", f"habana_pytorch_backend{_LIB_SUFFIX}"],
            extra_compile_args=["-O2", "-std=c++17", "-DFMT_HEADER_ONLY=1", "-DGENERIC_HELPERS"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
