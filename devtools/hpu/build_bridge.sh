#!/usr/bin/env bash
# Build the vendored Habana PyTorch bridge (3rdparty/gaudi-pytorch-bridge) for /opt/habana-venv.
#
#   build_bridge.sh            configure (first time) and build the plugin and backend libraries
#
# Installing is a separate, reversible step: devtools/hpu/bridge_plugin.sh install. Both libraries must be swapped
# together (see that script). The build directory lives outside the repository. The bridge's CMake dependencies
# (abseil, fmt, ...) are vendored too (3rdparty/gaudi-pytorch-bridge-deps); the configure fetches nothing.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$REPO/3rdparty/gaudi-pytorch-bridge
DEPS=$REPO/3rdparty/gaudi-pytorch-bridge-deps
BUILD=/data/bridge-vendored-build
PY=/opt/habana-venv/bin/python

# The bridge's CMakeLists requires these (STEP_LATENCY_NOTES.md 6.105-6.106). Headers come from the installed SDK;
# BUILD_ROOT_LATEST is where the build *installs*, so it is staged inside the build directory, never the SDK's.
export HABANA_SOFTWARE_STACK=$SRC
export PYTORCH_MODULES_ROOT_PATH=$SRC
export HCL_INCLUDE_DIR=/usr/include/habanalabs/
export SPECS_EXT_ROOT=/usr/include/habanalabs/
# Without it the HLML memory reporter is silently left out of the backend and the bridge's own pybind module fails to
# import (undefined HlMlMemoryReporter::GetPath; cmake/PrepareDependencies.cmake gates it on hlml_shm.h).
export SPECS_EMBEDDED_ROOT=/usr/include/habanalabs/
export SYNAPSE_INCLUDE_DIR=/usr/include/habanalabs/
export SYNAPSE_UTILS_INCLUDE_DIR=/usr/include/habanalabs/
export SWTOOLS_SDK_ROOT=/usr/include/habanalabs/
export MEDIA_ROOT=/opt/habanalabs/media/ffmpeg
export BUILD_ROOT_LATEST=$BUILD/stage

if [ ! -d "$BUILD" ]; then
  sudo -n mkdir -p "$BUILD"
  sudo -n chown "$(id -u):$(id -g)" "$BUILD"
fi
# BUILD_ROOT_LATEST is also where the link looks for the SDK's logger (cmake/PrepareDependencies.cmake, hllogger).
mkdir -p "$BUILD_ROOT_LATEST"
ln -sfn /usr/lib/habanalabs/libhl_logger.so "$BUILD_ROOT_LATEST/libhl_logger.so"
if [ ! -f "$BUILD/build.ninja" ]; then
  "$PY" -m cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_MAKE_PROGRAM=/opt/habana-venv/bin/ninja \
    -DCMAKE_PREFIX_PATH="$("$PY" -c 'import torch; print(torch.utils.cmake_prefix_path)');/opt/habana-venv" \
    -DPython_EXECUTABLE="$PY" \
    -DBUILD_TESTS=OFF \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    -DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP="$DEPS/abseil-cpp" \
    -DFETCHCONTENT_SOURCE_DIR_DEVSCRIPTS="$DEPS/devscripts" \
    -DFETCHCONTENT_SOURCE_DIR_EXPRTK="$DEPS/exprtk" \
    -DFETCHCONTENT_SOURCE_DIR_FMT="$DEPS/fmt" \
    -DFETCHCONTENT_SOURCE_DIR_MAGIC_ENUM="$DEPS/magic_enum" \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$DEPS/nlohmann_json" \
    -DFETCHCONTENT_SOURCE_DIR_XXHASH="$DEPS/xxhash"
fi
nice ninja -C "$BUILD" habana_pytorch_backend habana_pytorch_plugin
# The pybind modules shipped with the wheel link against these symbols; a backend without them breaks the import.
# (grep -c reads all of nm's output: grep -q would exit early and pipefail would count nm's SIGPIPE as a failure.)
[ "$(nm -D --defined-only "$BUILD/libhabana_pytorch_backend.so" | grep -c HlMlMemoryReporter7GetPath)" -gt 0 ] \
  || { echo "the backend lacks the HLML memory reporter (SPECS_EMBEDDED_ROOT)"; exit 1; }
ls -la "$BUILD/libhabana_pytorch_backend.so" "$BUILD/libhabana_pytorch_plugin.so"
