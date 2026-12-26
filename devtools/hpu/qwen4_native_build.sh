#!/bin/bash
# Build the flashinfer_gaudi native libraries (TPC kernel database + PyTorch op module) from this checkout into OUT,
# with the Synapse runtime query module copied from the existing native dir. OUT must not be a directory a live
# server has loaded (the Qwen profiles serve /data/qwen38/native/lib): build into a new dir, point a profile's
# QWEN38_NATIVE_DIR at it, and give that profile its own QWEN38_RECIPE_CACHE.
#
#   devtools/hpu/qwen4_native_build.sh OUT [BUILD_DIR]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$1
BUILD=${2:-$OUT.build}
PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
RUNTIME_FROM=${RUNTIME_FROM:-/data/qwen38/native/lib}
SRC=$BUILD/src
mkdir -p "$OUT" "$BUILD"
rm -rf "$SRC"
cp -r "$HERE/csrc/hpu/flashinfer_gaudi" "$SRC"
cmake -S "$SRC" -B "$BUILD/cmake" -DCMAKE_BUILD_TYPE=Release > "$BUILD/cmake.log"
make -C "$BUILD/cmake" -j16 flashinfer_gaudi_kernels > "$BUILD/make.log"
(cd "$SRC/pytorch" && "$PYTHON" setup.py build_ext --build-temp "$BUILD/pt" --build-lib "$OUT" > "$BUILD/pt.log")
cp "$BUILD/cmake/libflashinfer_gaudi_kernels.so" "$OUT/"
cp "$RUNTIME_FROM"/hpu_runtime_pt2*.so "$OUT/"
ls -l "$OUT"
