#!/bin/bash
# Serve DeepSeek-V4.1-Flash from a profile, and check it against the recorded reference.
#
# A profile is a file under devtools/hpu/profiles/ that names every setting the serve needs; this script turns it into the
# environment and the command line, validates the prerequisites, and then either boots or boots-and-measures.  The point is
# that a configuration lives in one readable file instead of a shell history or a pile of exports.
#
#   devtools/hpu/dsv41_serve.sh                      # profile dsv41-1017-dp1, boot then measure
#   devtools/hpu/dsv41_serve.sh --boot               # boot only, leave the server up
#   devtools/hpu/dsv41_serve.sh --profile other.env  # a different profile
#
# What a correct serve answers (SERVING_PERFORMANCE.md 586):
#   greedy: ' Paris.\nThe Eiffel'
#   teacher-forced: [-16.76, -0.86, -7.26, -0.19, -0.07, -1.44]   uniform -11.77   (5 of 6 above)
# and the status page is at http://127.0.0.1:$DSV41_PORT/dsv41/ with its JSON at /dsv41/status.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${DSV41_REPO:-$(cd "$HERE/../.." && pwd)}
PROFILE=${DSV41_PROFILE:-dsv41-1017-dp1}
MODE=measure

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --boot) MODE=boot; shift ;;
    # Under systemd or in a container the launcher must be the long-lived process, so the server stays in the
    # foreground and its exit status reaches the supervisor.
    --foreground) MODE=foreground; shift ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# A profile is written to be sourced: `NAME=value` lines and comments only.  It may be named with or without `.env`, and
# as a bare profile name or a path, so `--profile dsv41-1017-dp1` and `--profile profiles/dsv41-1017-dp1.env` both work.
PROFILE_FILE=""
for candidate in "$PROFILE" "$PROFILE.env" "$HERE/profiles/$PROFILE" "$HERE/profiles/$PROFILE.env"; do
  if [ -f "$candidate" ]; then PROFILE_FILE="$candidate"; break; fi
done
if [ -z "$PROFILE_FILE" ]; then
  echo "no such profile: $PROFILE (looked in $HERE/profiles/ as name and name.env)" >&2
  exit 2
fi
set -a
# shellcheck disable=SC1090
. "$PROFILE_FILE"
set +a
echo "profile: $PROFILE_FILE"

PYTHON=${DSV41_PYTHON:-/opt/habana-venv/bin/python}
LOG=${DSV41_LOG:-/tmp/dsv41_serve.log}
RESULT=${DSV41_RESULT:-/tmp/dsv41_measure.txt}

require_dir() { [ -d "$1" ] || { echo "missing directory: $1" >&2; exit 3; }; }
require_file() { [ -f "$1" ] || { echo "missing file: $1" >&2; exit 3; }; }
require_dir "$DSV41_RAW_MODEL"
require_dir "$DSV41_NATIVE_LIBRARY_DIR"
require_file "$DSV41_ENGRAM_SERVICE"
[ -x "$PYTHON" ] || { echo "missing interpreter: $PYTHON" >&2; exit 3; }
mkdir -p "$DSV41_STATUS_DIR"

# The runtime environment.  Each line is a decision, and the profile is where the values live.
export PT_HPU_LAZY_MODE=0
# The eager pipeline bundles the eager op stream into Synapse graphs.  It is on by default, and it is the layer that refuses
# the residency substitution's op sequence with "Graph compile failed ... synStatus 26" (SERVING_PERFORMANCE.md 651-652), so
# the knob is explicit: an experiment can turn it off without editing this line.
export PT_HPU_EAGER_PIPELINE_ENABLE=${DSV41_EAGER_PIPELINE:-1}
export PT_HPU_POOL_MEM_ACQUIRE_PERC=98
export PT_HPU_RECIPE_CACHE_CONFIG=${PT_HPU_RECIPE_CACHE_CONFIG:-/tmp/recipes-dsv41,false,8192,false}
# Synapse (graph compiler, runtime, HCL, scal, the TPC kernel library) is the vendored habanalabs-graph package
# (3rdparty/synapse-1.24.1, matching the installed driver and firmware), ahead of any other copy on the library path.
SYNAPSE_LIB="$REPO/3rdparty/synapse-1.24.1/usr/lib/habanalabs"
require_file "$SYNAPSE_LIB/libSynapse.so"
export GC_KERNEL_PATH="$SYNAPSE_LIB/libtpc_kernels.so"
export SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR="$DSV41_NATIVE_LIBRARY_DIR"
export LD_LIBRARY_PATH="$DSV41_NATIVE_LIBRARY_DIR:$SYNAPSE_LIB:${LD_LIBRARY_PATH:-}"
# The checkpoint is the only weight source; PREPARED_MOE makes the quant method allocate the operator's plane layout, and
# the pool pages into those planes.
export SGLANG_HPU_DSV41_RAW_DIR="$DSV41_RAW_MODEL"
export SGLANG_HPU_DSV4_PREPARED_MOE=1
export SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB="$DSV41_EXPERT_RESIDENT_GB"
# The prefill tile bounds the workspace that competes with the expert planes, so it is the knob that decides how big the pool can
# be (SERVING_PERFORMANCE.md 636).
export SGLANG_HPU_DSV41_MOE_TILE_TOKENS="${DSV41_MOE_TILE_TOKENS:-128}"
# Residency-aware routing: the card's hot set answers the routing when the gate is within DSV41_SUBSTITUTION_MARGIN of the
# selected expert, which is what saves the page-in (EXPERT_RESIDENCY_PLAN.md 4).
export SGLANG_HPU_DSV41_SUBSTITUTION_MARGIN="${DSV41_SUBSTITUTION_MARGIN:-0}"
export SGLANG_HPU_DSV41_SUBSTITUTION_BIAS="${DSV41_SUBSTITUTION_BIAS:-0}"
# The decode step is the eager frontend's compiled step program; the HPU-graph replay needs the lazy frontend, so it is not
# set here.  Do not set SGLANG_HPU_DSV4_LAZY_PLAIN_LOOP: its own docstring calls it a probe, not a configuration.
# The engram tables and the status directory.
export SGLANG_HPU_DSV41_ENGRAM_SERVICE="$DSV41_ENGRAM_SERVICE"
export SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="$DSV41_HICACHE_DIR"
export SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE="$DSV41_HICACHE_MAX_SIZE"
export SGLANG_HPU_DSV41_STATUS_DIR="$DSV41_STATUS_DIR"
export SGLANG_HPU_DSV41_STATUS_EVERY="${DSV41_STATUS_EVERY:-8}"
export HOME=${HOME:-/tmp/home}
unset LD_PRELOAD

cd "$REPO"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"

# One argument list, two ways to run it: a container or a systemd unit needs the server to be this shell's own process so
# the supervisor sees its exit status, while `--boot` keeps it in the background and reports the pid.
ARGS=(
  --model-path "$DSV41_RAW_MODEL"
  --tokenizer-path "$DSV41_TOKENIZER"
  --tp-size 1 --pp-size 1 --dp-size 1
  --host "$DSV41_HOST" --port "$DSV41_PORT"
  --mem-fraction-static "$DSV41_MEM_FRACTION"
  --max-running-requests "$DSV41_MAX_RUNNING"
  --max-total-tokens "$DSV41_MAX_TOTAL_TOKENS"
  --context-length "$DSV41_CONTEXT_LENGTH"
  --json-model-override-args "{\"max_position_embeddings\": $DSV41_CONTEXT_LENGTH}"
  --disable-cuda-graph
  # One prefill chunk's activations are allocated at once: at the default 8192 a 2600-token prompt failed a 2.6 GB
  # allocation on one card; at 1024 it prefills, gate and perplexity unchanged (SERVING_PERFORMANCE.md).
  --chunked-prefill-size 1024
  --enable-hierarchical-cache
  --hicache-ratio "$DSV41_HICACHE_RATIO"
  --hicache-storage-backend file
  --hicache-storage-prefetch-policy timeout
)

# The server's own warmup compiles the prefill and decode programs before the port reports ready.  Measured on this box it is
# 248 s of the 342 s boot, and skipping it does not cost the client anything: the first request compiles lazily inside its own
# 80 s, which is inside the normal request range (SERVING_PERFORMANCE.md 656).  A profile sets DSV41_SKIP_WARMUP=1 to trade a
# fixed 4-minute boot for that one-time cost.
if [ "${DSV41_SKIP_WARMUP:-0}" = "1" ]; then
  ARGS+=("--skip-server-warmup")
fi

# Overlap scheduling pays only when a step's engram rows come from the device: the host lookup needs the last step's
# token, so the next step's preparation waits for it either way (25.5 ms a token without overlap, 27.0-27.5 with it;
# with device engram 23.7-24.0, SERVING_PERFORMANCE.md).
if [ "${SGLANG_HPU_DSV41_DEVICE_ENGRAM:-0}" != "1" ]; then
  ARGS+=("--disable-overlap-schedule")
fi

# Experiment pass-through, empty by default: the port work (for example DSpark) needs flags the deployment does not carry, and
# adding them here keeps the deployment's own argv one reviewed list (STEP_LATENCY_NOTES.md 6.171).
if [ -n "${DSV41_EXTRA_ARGS:-}" ]; then
  read -r -a DSV41_EXTRA <<< "$DSV41_EXTRA_ARGS"
  ARGS+=("${DSV41_EXTRA[@]}")
fi

if [ "$MODE" = foreground ]; then
  exec "$PYTHON" -m sglang.launch_server "${ARGS[@]}"
fi

"$PYTHON" -m sglang.launch_server "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER=$!

if [ "$MODE" = boot ]; then
  echo "booted pid $SERVER; log $LOG; status page http://$DSV41_HOST:$DSV41_PORT/dsv41/"
  exit 0
fi

for _ in $(seq 1 200); do
  curl -s -m 3 "http://$DSV41_HOST:$DSV41_PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SERVER" 2>/dev/null || { echo "the server exited; see $LOG" >&2; exit 4; }
  sleep 15
done

# Each decode search bucket compiles on first use (~60 s on one card, the request stalled); a profile that sets
# DSV41_WARM_DECODE_BUCKETS=1 compiles them now, ~6 minutes (dsv41_warm_buckets.py; with --boot, run it yourself).
if [ "${DSV41_WARM_DECODE_BUCKETS:-0}" = "1" ]; then
  python3 "$HERE/dsv41_warm_buckets.py" "$DSV41_PORT" "${DSV41_MAX_TOTAL_TOKENS:-4096}"
fi

: > "$RESULT"
echo "health: $(curl -s -m 3 "http://$DSV41_HOST:$DSV41_PORT/health" >/dev/null 2>&1 && echo up || echo down)" >> "$RESULT"
curl -s -m 290 "http://$DSV41_HOST:$DSV41_PORT/generate" -H "Content-Type: application/json" \
  -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 6, "temperature": 0.0}}' \
  -o /tmp/dsv41_greedy.json || true
curl -s -m 290 "http://$DSV41_HOST:$DSV41_PORT/generate" -H "Content-Type: application/json" \
  -d '{"text": "The capital of France is Paris.", "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}, "return_logprob": true, "logprob_start_len": 0}' \
  -o /tmp/dsv41_tf.json || true
curl -s -m 10 "http://$DSV41_HOST:$DSV41_PORT/dsv41/status" -o /tmp/dsv41_status.json || true

python3 - "$RESULT" <<'PY'
import json, math, sys

result = sys.argv[1]
lines = []

def read(path):
    try:
        return json.load(open(path))
    except Exception as exc:  # noqa: BLE001 - a failed request is a result
        return {"__error__": str(exc)}

greedy = read("/tmp/dsv41_greedy.json")
if "__error__" in greedy:
    lines.append("greedy: request failed (%s)" % greedy["__error__"])
else:
    lines.append("greedy ids: %s | text: %r" % (greedy.get("output_ids"), (greedy.get("text") or "")[:60]))

tf = read("/tmp/dsv41_tf.json")
if "__error__" in tf:
    lines.append("teacher-forced: request failed (%s)" % tf["__error__"])
else:
    lps = [t[0] for t in (tf.get("meta_info", {}).get("input_token_logprobs") or []) if t[0] is not None]
    uniform = -math.log(129280)
    lines.append("teacher-forced: %s | uniform %.2f | above %d of %d" % (
        [round(v, 2) for v in lps], uniform, sum(1 for v in lps if v > uniform), len(lps)))

status = read("/tmp/dsv41_status.json")
if "__error__" in status:
    lines.append("status: request failed (%s)" % status["__error__"])
else:
    cards = status.get("cards") or []
    totals = status.get("totals") or {}
    lines.append("status: %d card(s), experts %s/%s, kv pages %s" % (
        len(cards), totals.get("experts_resident"), totals.get("expert_slots"), totals.get("kv_pages")))

open(result, "w").write("\n".join(lines) + "\n")
PY
cat "$RESULT"
