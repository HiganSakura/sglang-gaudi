#!/bin/bash
# Serve Qwen3.8-27B on Gaudi2 from a profile (devtools/hpu/profiles/qwen38-*.env), and check one greedy answer.
#
#   devtools/hpu/qwen38_serve.sh                        # profile qwen38-27b-tp4, boot then check
#   devtools/hpu/qwen38_serve.sh --boot                 # boot only, leave the server up
#   devtools/hpu/qwen38_serve.sh --profile other.env    # a different profile
#   devtools/hpu/qwen38_serve.sh --boot --profile qwen38-27b-card-radix --cards 2 --port 30203
#                                                       # one card of a gateway fleet (devtools/hpu/qwen38_fleet.sh)
#
# Deployment reference: docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx (GPU recipes); this script is the Gaudi one.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${QWEN38_REPO:-$(cd "$HERE/../.." && pwd)}
PROFILE=${QWEN38_PROFILE:-qwen38-27b-tp4}
MODE=check
CARDS_OVERRIDE=""
PORT_OVERRIDE=""
LOG_OVERRIDE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --boot) MODE=boot; shift ;;
    --foreground) MODE=foreground; shift ;;
    --cards) CARDS_OVERRIDE="$2"; shift 2 ;;
    --port) PORT_OVERRIDE="$2"; shift 2 ;;
    --log) LOG_OVERRIDE="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PROFILE_FILE=""
for candidate in "$PROFILE" "$PROFILE.env" "$HERE/profiles/$PROFILE" "$HERE/profiles/$PROFILE.env"; do
  if [ -f "$candidate" ]; then PROFILE_FILE="$candidate"; break; fi
done
[ -n "$PROFILE_FILE" ] || { echo "no such profile: $PROFILE" >&2; exit 2; }
set -a
# shellcheck disable=SC1090
. "$PROFILE_FILE"
set +a
QWEN38_CARDS=${CARDS_OVERRIDE:-$QWEN38_CARDS}
QWEN38_PORT=${PORT_OVERRIDE:-$QWEN38_PORT}
QWEN38_LOG=${LOG_OVERRIDE:-${QWEN38_LOG:-}}
echo "profile: $PROFILE_FILE (cards $QWEN38_CARDS, port $QWEN38_PORT)"

PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
LOG=${QWEN38_LOG:-/data/qwen38/serve.log}
require_dir() { [ -d "$1" ] || { echo "missing directory: $1" >&2; exit 3; }; }
require_file() { [ -f "$1" ] || { echo "missing file: $1" >&2; exit 3; }; }
require_file "$QWEN38_MODEL/config.json"
require_file "$QWEN38_SYNAPSE_LIB/libSynapse.so"
require_file "$QWEN38_NATIVE_DIR/libflashinfer_gaudi_kernels.so"
[ -x "$PYTHON" ] || { echo "missing interpreter: $PYTHON" >&2; exit 3; }
mkdir -p "$(dirname "$LOG")"
if [ -n "${QWEN38_AOT_DIR:-}" ]; then
  # Every forward from the profile's recipes (devtools/hpu/qwen38_aot.sh), which bind the pools at its pinned sizes.
  require_file "$QWEN38_AOT_DIR/manifest.json"
  [ -n "${QWEN38_MAX_TOTAL_TOKENS:-}" ] || { echo "an AOT profile pins QWEN38_MAX_TOTAL_TOKENS" >&2; exit 2; }
  export SGLANG_HPU_QWEN38_AOT_DIR="$QWEN38_AOT_DIR"
fi

export HABANA_VISIBLE_MODULES="$QWEN38_CARDS"
# Lazy (1): decode steps run as HPU graphs captured at boot. Eager (0): layers compiled with torch.compile.
export PT_HPU_LAZY_MODE="$QWEN38_LAZY_MODE"
export PT_HPU_ENABLE_LAZY_COLLECTIVES=1
# QWEN38_EAGER_PIPELINE=0 runs eager ops synchronously: a failing op raises where it is called, not at a later read.
export PT_HPU_EAGER_PIPELINE_ENABLE="${QWEN38_EAGER_PIPELINE:-1}"
export PT_HPU_POOL_MEM_ACQUIRE_PERC=98
export PT_HPU_RECIPE_CACHE_CONFIG="$QWEN38_RECIPE_CACHE,false,8192,false"
# Synapse is the vendored habanalabs-graph package (3rdparty/synapse-1.24.1), ahead of any other copy on the library path.
# GC_KERNEL_PATH names the one custom kernel database (csrc/hpu/flashinfer_gaudi), which chains to that Synapse's stock
# TPC library; the recipe cache refuses a list.
export LD_LIBRARY_PATH="$QWEN38_SYNAPSE_LIB:${LD_LIBRARY_PATH:-}"
export GC_KERNEL_PATH="$QWEN38_NATIVE_DIR/libflashinfer_gaudi_kernels.so"
export SGLANG_HPU_QWEN38_NATIVE_DIR="$QWEN38_NATIVE_DIR"
unset LD_PRELOAD

cd "$REPO"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(
  --model-path "$QWEN38_MODEL"
  --tp-size "$QWEN38_TP" --pp-size 1 --dp-size "$QWEN38_DP"
  --host "${QWEN38_HOST:-127.0.0.1}" --port "$QWEN38_PORT"
  --mem-fraction-static "$QWEN38_MEM_FRACTION"
  --max-running-requests "$QWEN38_MAX_RUNNING"
  --max-mamba-cache-size "$QWEN38_MAX_MAMBA_CACHE"
  --context-length "$QWEN38_CONTEXT_LENGTH"
  --chunked-prefill-size "$QWEN38_CHUNKED_PREFILL"
  --attention-backend "$QWEN38_ATTENTION_BACKEND"
  --disable-cuda-graph
  --skip-server-warmup
)
if [ -n "${QWEN38_MAX_TOTAL_TOKENS:-}" ]; then
  ARGS+=(--max-total-tokens "$QWEN38_MAX_TOTAL_TOKENS")
fi
if [ -n "${QWEN38_EXTRA_ARGS:-}" ]; then
  # @CARDS@ names this server's cards, e.g. a per-card directory of the disk KV tier.
  read -r -a QWEN38_EXTRA <<< "${QWEN38_EXTRA_ARGS//@CARDS@/${QWEN38_CARDS//,/-}}"
  ARGS+=("${QWEN38_EXTRA[@]}")
fi

if [ "$MODE" = foreground ]; then
  exec "$PYTHON" -m sglang.launch_server "${ARGS[@]}"
fi
"$PYTHON" -m sglang.launch_server "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER=$!
if [ "$MODE" = boot ]; then
  echo "booted pid $SERVER; log $LOG"
  exit 0
fi

for _ in $(seq 1 360); do
  kill -0 "$SERVER" 2>/dev/null || { echo "server exited; see $LOG" >&2; tail -30 "$LOG" >&2; exit 4; }
  curl -s -m 3 "http://127.0.0.1:$QWEN38_PORT/health" >/dev/null 2>&1 && break
  sleep 5
done
curl -s -m 600 "http://127.0.0.1:$QWEN38_PORT/v1/chat/completions" -H "Content-Type: application/json" -d '{
  "model": "default", "temperature": 0, "max_tokens": 64,
  "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
echo
echo "server pid $SERVER; log $LOG"
