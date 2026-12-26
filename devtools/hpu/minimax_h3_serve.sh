#!/bin/bash
# Serve MiniMax-H3 on Gaudi2 through sglang-diffusion from a profile (devtools/hpu/profiles/minimax-h3-*.env).
#
#   devtools/hpu/minimax_h3_serve.sh --profile minimax-h3-bf16          # boot, wait for /health
#   devtools/hpu/minimax_h3_serve.sh --profile minimax-h3-fp8 --foreground
#
# Deployment reference: docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx (GPU recipes); this script is the Gaudi one.
# H3_HOST (default 127.0.0.1) is the bind address; the k8s pod sets 0.0.0.0 so the minimax-h3 Service reaches it.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PROFILE=minimax-h3-bf16
MODE=boot

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --foreground) MODE=foreground; shift ;;
    -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PROFILE_FILE=""
for candidate in "$PROFILE" "$PROFILE.env" "$HERE/profiles/$PROFILE" "$HERE/profiles/$PROFILE.env"; do
  if [ -f "$candidate" ]; then PROFILE_FILE="$candidate"; break; fi
done
[ -n "$PROFILE_FILE" ] || { echo "no such profile: $PROFILE" >&2; exit 2; }
# shellcheck disable=SC1090
. "$PROFILE_FILE"
echo "profile: $PROFILE_FILE"

PYTHON=${H3_PYTHON:-/opt/habana-venv/bin/python}
SYNAPSE_LIB=$REPO/3rdparty/synapse-1.24.1/usr/lib/habanalabs
# The checkpoint partition --model-variant loads (minimax_h3_pipeline.py): fl2va serves t2va + fl2va, ref2va ref2va.
case "$H3_VARIANT" in
  fl2va) PARTITION=FL2VA ;;
  ref2va) PARTITION=Ref2VA ;;
  *) echo "unsupported H3_VARIANT: $H3_VARIANT" >&2; exit 2 ;;
esac
[ -f "$H3_MODEL/$PARTITION/model_index.json" ] || { echo "missing checkpoint: $H3_MODEL/$PARTITION" >&2; exit 3; }
[ -f "$SYNAPSE_LIB/libSynapse.so" ] || { echo "missing Synapse: $SYNAPSE_LIB" >&2; exit 3; }
mkdir -p "$(dirname "$H3_LOG")" "$H3_RECIPE_CACHE"

export HABANA_VISIBLE_MODULES="$H3_CARDS"
export PT_HPU_LAZY_MODE=0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PT_HPU_RECIPE_CACHE_CONFIG="$H3_RECIPE_CACHE/rank{rank},false,16384,false"
# The same vendored Synapse the Qwen server uses, ahead of any other copy on the library path. It finds no TPC
# kernels unless GC_KERNEL_PATH names them: every graph, even a uniform_ fill, then fails with synStatus 26. H3's
# own library (devtools/hpu/minimax_h3_aot.sh --native) chains to the stock one found through LD_LIBRARY_PATH.
export LD_LIBRARY_PATH="$SYNAPSE_LIB:${LD_LIBRARY_PATH:-}"
export GC_KERNEL_PATH="$H3_NATIVE_DIR/libminimax_h3_tpc_kernels.so"
[ -f "$GC_KERNEL_PATH" ] || { echo "missing H3 TPC kernels: $GC_KERNEL_PATH" >&2; exit 3; }
unset LD_PRELOAD
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
[ -z "${H3_MAX_REFERENCE_SHORT_EDGE:-}" ] || export SGLANG_DIFFUSION_HPU_H3_MAX_REFERENCE_SHORT_EDGE="$H3_MAX_REFERENCE_SHORT_EDGE"
if [ -n "${H3_AOT_DIR:-}" ]; then
  [ -f "$H3_AOT_DIR/manifest.json" ] || { echo "missing AOT recipes: $H3_AOT_DIR" >&2; exit 3; }
  export SGLANG_DIFFUSION_HPU_H3_AOT_DIR="$H3_AOT_DIR" SGLANG_DIFFUSION_HPU_NATIVE_DIR="$H3_NATIVE_DIR"
  # Flash-tile recipes bind their rings in SRAM, which synLaunch refuses without the shim.
  if grep -q '"flash_tiles": {' "$H3_AOT_DIR/manifest.json"; then
    [ -f "$H3_NATIVE_DIR/libsram_launch_shim.so" ] || { echo "missing $H3_NATIVE_DIR/libsram_launch_shim.so" >&2; exit 3; }
    export LD_PRELOAD="$H3_NATIVE_DIR/libsram_launch_shim.so"
  fi
fi
[ -z "${H3_OUTPUT_DIR:-}" ] || mkdir -p "$H3_OUTPUT_DIR"
cd "$REPO"

ARGS=(
  serve
  --model-path "$H3_MODEL" --model-variant "$H3_VARIANT"
  --num-gpus "$H3_NUM_DEVICES" --tp-size "$H3_TP" --ulysses-degree "$H3_ULYSSES"
  --encoder-parallel fold
  --attention-backend hpu_fused_sdpa
  --use-fsdp-inference false --dit-cpu-offload false --text-encoder-cpu-offload false --vae-cpu-offload false
  --pin-cpu-memory false --enable-torch-compile false
  --host "${H3_HOST:-127.0.0.1}" --port "$H3_PORT" --master-port "$H3_MASTER_PORT" --scheduler-port "$H3_SCHEDULER_PORT"
  --strict-ports
  --output-path "${H3_OUTPUT_DIR:-outputs/}"
)
[ -z "$H3_QUANTIZATION" ] || ARGS+=(--quantization "$H3_QUANTIZATION")
[ -z "${H3_SPECTRUM:-}" ] || ARGS+=(--minimax-h3-spectrum "$H3_SPECTRUM")
[ -z "${H3_SPARSE_DENSE_STEPS:-}" ] || ARGS+=(--minimax-h3-sparse-dense-steps "$H3_SPARSE_DENSE_STEPS")
[ -z "${H3_WARMUP_FRAMES:-}" ] || ARGS+=(--warmup-num-frames "$H3_WARMUP_FRAMES")

# The `sglang` console script: sglang.cli.main has no __main__ entry for `python -m`.
CLI=(-c "from sglang.cli.main import main; main()")
if [ "$MODE" = foreground ]; then
  exec "$PYTHON" "${CLI[@]}" "${ARGS[@]}"
fi
setsid nohup "$PYTHON" "${CLI[@]}" "${ARGS[@]}" > "$H3_LOG" 2>&1 < /dev/null &
SERVER=$!
echo "booted pid $SERVER; log $H3_LOG"
for _ in $(seq 1 720); do
  kill -0 "$SERVER" 2>/dev/null || { echo "server exited; see $H3_LOG" >&2; tail -30 "$H3_LOG" >&2; exit 4; }
  curl -s -m 3 "http://127.0.0.1:$H3_PORT/health" >/dev/null 2>&1 && { echo "ready on port $H3_PORT"; exit 0; }
  sleep 5
done
echo "not ready after an hour; see $H3_LOG" >&2
exit 5
