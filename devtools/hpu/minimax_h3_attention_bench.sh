#!/bin/bash
# Time MiniMax-H3 attention variants on one card: build h3_attention_probe recipes (card-free) at one rank's shape,
# then launch them with minimax_h3_recipe_bench.py under H3's kernel library.
#
#   devtools/hpu/minimax_h3_attention_bench.sh --module 6 --rows 46080 --heads 14 flash flash_cast gemm \
#       [--out DIR] [-- BENCH_ARGS...]
#
# Variants are h3_attention_probe's (flash, flash_cast, sdpa, op_exp2_f16, gemm, ...). `live` is bound to --rows
# (every key live) unless BENCH_ARGS pass another --fill live=N. Recipes go to --out (default
# /data/minimax-h3/probe); delete it after the experiment. Run on the Gaudi host on a module no server holds.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODULE=""
ROWS=""
HEADS=14
OUT=/data/minimax-h3/probe
VARIANTS=()
BENCH=()
while [ $# -gt 0 ]; do
  case "$1" in
    --module) MODULE="$2"; shift 2 ;;
    --rows) ROWS="$2"; shift 2 ;;
    --heads) HEADS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --) shift; BENCH=("$@"); break ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown argument: $1" >&2; exit 2 ;;
    *) VARIANTS+=("$1"); shift ;;
  esac
done
[ -n "$MODULE" ] && [ -n "$ROWS" ] && [ ${#VARIANTS[@]} -gt 0 ] || { echo "--module, --rows and a variant are required" >&2; exit 2; }

SYNAPSE_LIB=$REPO/3rdparty/synapse-1.24.1/usr/lib/habanalabs
NATIVE_DIR=${H3_NATIVE_DIR:-/data/minimax-h3/native/lib}
export CARGO_TARGET_DIR=${H3_CARGO_TARGET_DIR:-/data/minimax-h3/cargo-target}
# H3_GC_KERNEL_PATH: another kernel library (an experimental build, CMake -DH3_EXPERIMENTAL_KERNELS=ON).
export GC_KERNEL_PATH="${H3_GC_KERNEL_PATH:-$NATIVE_DIR/libminimax_h3_tpc_kernels.so}"
export LD_LIBRARY_PATH="$SYNAPSE_LIB:${LD_LIBRARY_PATH:-}"
(cd "$REPO/rust/sglang-hpu-moe" && cargo build --release --offline --example h3_attention_probe)
mkdir -p "$OUT"
RECIPES=()
for variant in "${VARIANTS[@]}"; do
  recipe="$OUT/$variant-h$HEADS-r$ROWS.recipe"
  HABANA_VISIBLE_MODULES=none "$CARGO_TARGET_DIR/release/examples/h3_attention_probe" "$recipe" "$variant" \
    --rows "$ROWS" --heads "$HEADS" >/dev/null
  RECIPES+=("$recipe")
done

export HABANA_VISIBLE_MODULES="$MODULE" PT_HPU_LAZY_MODE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export SGLANG_DIFFUSION_HPU_NATIVE_DIR="$NATIVE_DIR"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
unset LD_PRELOAD
# H3_PRELOAD: a library to preload (csrc/hpu/sram_launch's shim, for --sram binding in the bench).
[ -z "${H3_PRELOAD:-}" ] || export LD_PRELOAD="$H3_PRELOAD"
# The recipes are launched AOT, so no Synapse recipe cache: an empty path disables it (sglang's HPU platform would
# otherwise default it to a per-rank path whose unexpanded {rank} fails the device init).
export PT_HPU_RECIPE_CACHE_CONFIG=",false,1024,false"
exec "${H3_PYTHON:-/opt/habana-venv/bin/python}" "$HERE/minimax_h3_recipe_bench.py" "${RECIPES[@]}" \
  --fill "live=$ROWS" "${BENCH[@]}"
