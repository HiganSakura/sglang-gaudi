#!/bin/bash
# Sweep MiniMax-H3 top-k sparse attention configs on the real model: per config, compile one bucket's TP recipes
# card-free (dense + attention_sparse) and run devtools/hpu/minimax_h3_sparse_check.py on two cards.
#
#   devtools/hpu/minimax_h3_sparse_sweep.sh --modules 6,7 --bucket 38400 --video CLIP [--crop-left-half] \
#       [--sigma 0.5] [--seconds 5] CONFIG...
#
# CONFIG is a --sparse-topk value, PREFIX,BLOCK,KEEP_PERMILLE[,QUERY_CHUNK[,LOCAL]]. Recipes and logs go to
# /data/minimax-h3/probe/sweep (delete after the experiment).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODULES=""
BUCKET=""
CHECK=()
CONFIGS=()
OUT=/data/minimax-h3/probe/sweep
while [ $# -gt 0 ]; do
  case "$1" in
    --modules) MODULES="$2"; shift 2 ;;
    --bucket) BUCKET="$2"; shift 2 ;;
    --video|--sigma|--seconds|--short-edge) CHECK+=("$1" "$2"); shift 2 ;;
    --crop-left-half) CHECK+=("$1"); shift ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown argument: $1" >&2; exit 2 ;;
    *) CONFIGS+=("$1"); shift ;;
  esac
done
[ -n "$MODULES" ] && [ -n "$BUCKET" ] && [ ${#CONFIGS[@]} -gt 0 ] || { echo "--modules, --bucket and a config are required" >&2; exit 2; }
TP=$(echo "$MODULES" | tr ',' '\n' | wc -l)
NATIVE_DIR=${H3_NATIVE_DIR:-/data/minimax-h3/native/lib}
mkdir -p "$OUT"

export HABANA_VISIBLE_MODULES="$MODULES" PT_HPU_LAZY_MODE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0
# AOT recipes only: no Synapse recipe cache (an unexpanded rank{rank} default fails the device init).
export PT_HPU_RECIPE_CACHE_CONFIG=",false,1024,false"
export LD_LIBRARY_PATH="$REPO/3rdparty/synapse-1.24.1/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
export GC_KERNEL_PATH="$NATIVE_DIR/libminimax_h3_tpc_kernels.so" SGLANG_DIFFUSION_HPU_NATIVE_DIR="$NATIVE_DIR"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
unset LD_PRELOAD
for config in "${CONFIGS[@]}"; do
  recipes="$OUT/tp$TP-r$BUCKET-${config//,/_}"
  [ -f "$recipes/manifest.json" ] || "$HERE/minimax_h3_aot.sh" --rows "$BUCKET" --tp "$TP" --precisions bf16 \
    --out "$recipes" --jobs 8 --sparse-topk "$config" >/dev/null
  log="$recipes/check.log"
  "${H3_PYTHON:-/opt/habana-venv/bin/python}" -m torch.distributed.run --nproc-per-node "$TP" --master-port 29611 \
    "$HERE/minimax_h3_sparse_check.py" --recipes "$recipes" "${CHECK[@]}" > "$log" 2>&1 || { tail -20 "$log"; exit 1; }
  echo "== $config"
  grep -E "AOT forward|sparse: (hidden|video)" "$log" | sed 's/ (sparse attention.*//'
done
