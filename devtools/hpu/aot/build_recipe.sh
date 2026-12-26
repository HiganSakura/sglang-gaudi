#!/bin/bash
# Declare -> compile -> serialize -> replay, off the serving path.
#
#   devtools/hpu/aot/build_recipe.sh <graph.json> <out-dir>
#
# Both halves run here so the artifact is proven before anything depends on it.
set -eu

GRAPH="${1:?usage: build_recipe.sh <graph.json> <out-dir>}"
OUT="${2:?usage: build_recipe.sh <graph.json> <out-dir>}"

# Without this every compile dies as "recipe_manager.cpp:304 ... Can not
# compile graph", naming neither the library nor the cause. ssh and systemd do
# not source /etc/profile.d/habanalabs.sh, so it has to be set explicitly.
export GC_KERNEL_PATH="${GC_KERNEL_PATH:-/usr/lib/habanalabs/libtpc_kernels.so}"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "== compile from the declaration =="
json_tests playback \
  -j "$GRAPH" \
  -c gaudi2 \
  --compilation-mode graph \
  --serialize-recipe "$OUT" \
  --run

RECIPE="$(find "$OUT" -name '*.recipe' | head -1)"
[ -n "$RECIPE" ] || { echo "no recipe produced under $OUT" >&2; exit 1; }
echo
echo "== replay the artifact, no declaration and no compile =="
json_tests recipe --recipe-file "$RECIPE" --device-type gaudi2 --run-iter 3
echo
echo "recipe: $RECIPE ($(stat -c%s "$RECIPE") bytes)"
