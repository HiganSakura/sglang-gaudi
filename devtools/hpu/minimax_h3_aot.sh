#!/bin/bash
# Compile MiniMax-H3 DiT blocks ahead of time, with no card (rust/sglang-hpu-moe src/bin/h3_aot.rs):
#
#   devtools/hpu/minimax_h3_aot.sh --rows 4096,38464 [--tp 2] [--precisions bf16,fp8] [--out DIR]
#       [--sparse-topk PREFIX,BLOCK,KEEP_PERMILLE[,QUERY_CHUNK[,LOCAL]] | --sparse-window PREFIX,RADIUS]
#       [--row-shift | --flash-tiles QUERY_ROWS,KEY_ROWS,LINEAR]
#   devtools/hpu/minimax_h3_aot.sh --native DIR [--runtime-ops CSRC_LIB_DIR]
#
# Recipes a precision and packed-row bucket (multiples of 64, of 128 at TP > 1), sharded for --tp ranks; a launch
# binds one block's weights. --native instead builds the launcher module (_native_moe.so) into DIR, beside a copy of
# the csrc hpu_runtime_pt2 module, for SGLANG_DIFFUSION_HPU_NATIVE_DIR (H3 never loads the tree's copy), and H3's
# TPC kernel library (csrc/hpu/minimax_h3: libminimax_h3_tpc_kernels.so, chaining to the stock kernels) that the
# recipes are compiled and served with as GC_KERNEL_PATH, and the SRAM launch shim (libsram_launch_shim.so) that
# --flash-tiles servers preload. Builds with cargo and cmake: run it on the Gaudi host.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODEL=${H3_MODEL:-/data/MiniMax-H3}/FL2VA/transformer
OUT=/data/minimax-h3/aot
ROWS=""
TP=1
PRECISIONS=bf16,fp8
JOBS=4
NATIVE=""
RUNTIME_OPS=/data/qwen38/native/lib
SPARSE=()
while [ $# -gt 0 ]; do
  case "$1" in
    --rows) ROWS="$2"; shift 2 ;;
    --precisions) PRECISIONS="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --native) NATIVE="$2"; shift 2 ;;
    --runtime-ops) RUNTIME_OPS="$2"; shift 2 ;;
    --sparse-topk|--sparse-window) SPARSE+=("$1" "$2"); shift 2 ;;
    --row-shift) SPARSE+=("$1"); shift ;;
    --flash-tiles) SPARSE+=("$1" "$2"); shift 2 ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
SYNAPSE_LIB=$REPO/3rdparty/synapse-1.24.1/usr/lib/habanalabs
CRATE=$REPO/rust/sglang-hpu-moe
# The build tree lives on the data disk.
export CARGO_TARGET_DIR=${H3_CARGO_TARGET_DIR:-/data/minimax-h3/cargo-target}
KERNEL_BUILD=${H3_KERNEL_BUILD_DIR:-/data/minimax-h3/kernel-build}
if [ -n "$NATIVE" ]; then
  cmake -S "$REPO/csrc/hpu/minimax_h3" -B "$KERNEL_BUILD" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$KERNEL_BUILD" -j 8
  (cd "$CRATE" && PYO3_PYTHON=${H3_PYTHON:-/opt/habana-venv/bin/python} cargo build --release --offline --features python --lib)
  mkdir -p "$NATIVE"
  # Renames, not overwrites: a running server has the old libraries mapped.
  for lib in "$RUNTIME_OPS"/hpu_runtime_pt2*.so; do
    cp "$lib" "$NATIVE/$(basename "$lib").new"
    mv -f "$NATIVE/$(basename "$lib").new" "$NATIVE/$(basename "$lib")"
  done
  cp "$CARGO_TARGET_DIR/release/libsglang_hpu_moe.so" "$NATIVE/_native_moe.so.new"
  mv -f "$NATIVE/_native_moe.so.new" "$NATIVE/_native_moe.so"
  cp "$KERNEL_BUILD/libminimax_h3_tpc_kernels.so" "$NATIVE/libminimax_h3_tpc_kernels.so.new"
  mv -f "$NATIVE/libminimax_h3_tpc_kernels.so.new" "$NATIVE/libminimax_h3_tpc_kernels.so"
  cp "$KERNEL_BUILD/libsram_launch_shim.so" "$NATIVE/libsram_launch_shim.so.new"
  mv -f "$NATIVE/libsram_launch_shim.so.new" "$NATIVE/libsram_launch_shim.so"
  echo "launcher, runtime ops, TPC kernels and SRAM launch shim in $NATIVE"
  exit 0
fi
[ -n "$ROWS" ] || { echo "--rows is required" >&2; exit 2; }
(cd "$CRATE" && cargo build --release --offline --bin h3_aot)
mkdir -p "$OUT"
# The H3 server's kernel library (minimax_h3_serve.sh): a recipe runs only under the library it was compiled with.
HABANA_VISIBLE_MODULES=none \
LD_LIBRARY_PATH="$SYNAPSE_LIB:${LD_LIBRARY_PATH:-}" \
GC_KERNEL_PATH="${H3_GC_KERNEL_PATH:-/data/minimax-h3/native/lib/libminimax_h3_tpc_kernels.so}" \
  "$CARGO_TARGET_DIR/release/h3_aot" "$MODEL/config.json" "$OUT" --rows "$ROWS" --tp "$TP" --precisions "$PRECISIONS" --jobs "$JOBS" "${SPARSE[@]}"
