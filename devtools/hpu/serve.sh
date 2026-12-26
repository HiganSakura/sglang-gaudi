#!/bin/bash
# Serve DeepSeek-V4.1 Flash on the eight Gaudi2 cards of this host.
#
# Overridable: PYTHON, MODEL_PATH, TP_SIZE, PORT, RECIPE_CACHE.
#
# Three things here are load-bearing and were each measured the hard way.
#
# 1. **Launch through `devtools/hpu/launch.py`, not `sglang.launch_server`.** The
#    Habana runtime reads its environment while the bridge library loads, so the
#    values have to belong to the interpreter that imports it. The launcher sets
#    them and `execvpe`s a fresh interpreter, which is the only ordering that
#    guarantees it. Starting `sglang.launch_server` directly left all eight
#    scheduler ranks spinning at ~262% CPU while idle; through the launcher an
#    idle rank sits at ~100%.
#
# 2. **`GC_KERNEL_PATH` is deliberately not set here.** The native loader names
#    this build's kernel database itself, and Synapse takes *one* path there:
#    `custom.so:stock.so` is rejected with "Flag GC_KERNEL_PATH: Path is not a
#    regular file", and while it is a list the HPU recipe cache never works at
#    all -- which is 0.022 tok/s against 2.0. See `native.configure_kernel_database`.
#
# 3. **The recipe cache is required, and the platform defaults it** to
#    `~/.cache/sglang/hpu_recipes`. Point `RECIPE_CACHE` at a durable directory
#    if home is not one. Note that a populated cache does not remove the cold
#    start: the first request after each process start still costs ~52 s.
#
# The compiled decode path is unconditional -- there is no flag to enable it and
# no eager decode path to fall back to -- so there is nothing else to set.
set -eu

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The Habana stack lives in its own venv; the system python has no torch.
PYTHON="${PYTHON:-/opt/habana-venv/bin/python}"
[ -x "$PYTHON" ] || { echo "no python at $PYTHON; set PYTHON=" >&2; exit 2; }
MODEL_PATH="${MODEL_PATH:-/data/DeepSeek-V4.1-Flash}"
TP_SIZE="${TP_SIZE:-8}"
# Expert parallelism, overridable independently of the tensor-parallel size -
# the same split lazy_probe.sh:46-53 already has. Coupling them means a TP4
# request also shards the routed experts four ways and doubles the per-card
# weight footprint, which is the arrangement that cannot fit four cards
# (STEP_LATENCY_NOTES.md 6.159-6.160). Defaults to TP_SIZE, so TP8 is unchanged.
EP_SIZE="${EP_SIZE:-$TP_SIZE}"
PORT="${PORT:-8031}"
RECIPE_CACHE="${RECIPE_CACHE:-$HOME/.cache/sglang/hpu_recipes}"
# Extra launch flags, for experiments that should otherwise run exactly the
# deployment (lazy_probe.sh has had this; this script did not, and a DSpark
# probe that set it booted a plain server and was read as a DSpark result).
EXTRA_ARGS="${EXTRA_ARGS:-}"

export HABANA_VISIBLE_MODULES="${HABANA_VISIBLE_MODULES:-0,1,2,3,4,5,6,7}"
# Lazy mode only (the objective). This was 0 - eager - which is why every lazy measurement
# in this tree went through devtools/hpu/lazy_probe.sh and its per-config overrides rather
# than through this script. Eager is not a maintained fallback here: it cannot run under
# the lazy frontend and is reachable only by accident (STEP_LATENCY_NOTES.md 6.39).
export PT_HPU_LAZY_MODE=1
export PT_HPU_ENABLE_LAZY_COLLECTIVES="${PT_HPU_ENABLE_LAZY_COLLECTIVES:-1}"
export PT_HPU_LAZY_ACC_PAR_MODE="${PT_HPU_LAZY_ACC_PAR_MODE:-0}"
export SGLANG_HPU_DSV4_STEP_HPU_GRAPH="${SGLANG_HPU_DSV4_STEP_HPU_GRAPH:-1}"
# Two measured speedups, adopted here rather than as library defaults: this is
# the deployment, and both change the model's numerics by less than the
# deployment's own run-to-run floor. Steady-state ITL, median of three
# 96-token runs on a warmed server, +/-0.3 ms rep to rep (6.296):
#
#   baseline            67.9 ms/step   14.7 tok/s
#   + expert window     61.9           16.1        -6.0 ms   (6.289)
#   + fused mHC gates   57.3           17.4       -10.6 ms   (6.295)
#   both                51.4           19.4       -16.5 ms, +32 %
#
# Measured with devtools/dsv4/itl_probe.py, not with lazy_probe's wall/tokens:
# that folds in the ~8 s capture, which moves by ~14 ms a token depending on
# what the recipe cache holds, and is larger than the effect (6.296).
#
# The window stops every rank computing six full-width experts per token when
# it owns ~0.75 of one; the gate fusion removes nodes from the captured graph,
# whose replay 6.288 measured strictly proportional to what it contains. They
# are independent costs, device-side and host-side, and compose additively.
#
# Both are off in environ.py / deepseek_v4.py, so nothing else changes, and
# either can be turned off here without editing the script. The honest caveat
# is 6.289's: the canary gate compares text and cannot resolve a change
# smaller than the ~2.97 drift two *arithmetically identical* configurations
# already show, so neither is claimed to be quality-neutral beyond that.
export SGLANG_HPU_MOE_EXPERT_WINDOW="${SGLANG_HPU_MOE_EXPERT_WINDOW:-2}"
export SGLANG_HPU_DSV4_MHC_GATES_FUSED="${SGLANG_HPU_DSV4_MHC_GATES_FUSED:-1}"
# Third lever, and the first that is not in this repository. With the acc
# thread off - which this deployment requires (6.145) - the bridge marks a step
# after every collective output request. Only ~1.17 of those fire per decode
# step, because the eighty in-graph all-reduces are replayed and never re-enter
# lazy-tensor creation (6.327), but that one is a synchronous drain of the
# accumulated graph and costs 2.98 ms of a 51.9 ms step (6.326, four
# alternating boots, non-overlapping).
#
# It is read by the bridge, not by sglang, so it is INERT on the vendor plugin
# and does nothing unless devtools/hpu/bridge_plugin.sh has installed the
# one built from the vendored source (3rdparty/gaudi-pytorch-bridge, devtools/hpu/build_bridge.sh).
# Setting it here is therefore free when the vendor stack is in place.
#
# DEFAULT OFF because it is worth nothing here, not because it is unsafe.
# Measured end to end with itl_probe on this script, paired, three reps each:
# 51.87 ms with it, 51.93 ms without - 0.06 ms apart, ranges overlapping. And
# the same with the overlap scheduler disabled, 51.47 ms (6.330, 6.331).
#
# STEP_REPLAY really does drop 2.98 ms; the step does not. dsv4/capture.py:908
# has no synchronize() after replay(), so that timer measures the host call
# while the device work is still outstanding, and the step waits for it at the
# sampler instead - the wait moves rather than disappears, exactly as 6.86
# found for an async replay (6.332).
#
# So: a real saving in host time inside replay(), on a path that does not bind.
# Leave it off; it suppresses a vendor synchronisation in exchange for nothing.
export PT_HPU_SKIP_COLLECTIVE_STEP_MARKER="${PT_HPU_SKIP_COLLECTIVE_STEP_MARKER:-0}"
export PT_HPU_RECIPE_CACHE_CONFIG="${PT_HPU_RECIPE_CACHE_CONFIG:-$RECIPE_CACHE,false,8192,false}"
export TRITON_GAUDI_BRIDGE_HELPER="${TRITON_GAUDI_BRIDGE_HELPER:-/opt/triton-bridge/host/libtriton_gaudi_bridge.so}"

# The lazy frontend needs three things this script previously set none of: the
# frontend-agnostic native extension, the Habana and torch lib dirs on LD_LIBRARY_PATH, and a
# KV cache fraction above the platform default - loading the lazy weights leaves no room
# below about 0.878 (STEP_LATENCY_NOTES.md 6.38, 6.173).
MEMFRAC="${MEMFRAC:-0.90}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
export LD_LIBRARY_PATH="/opt/habana-venv/lib/python3.12/site-packages/habana_frameworks/torch/lib:/opt/habana-venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
if [ -z "${SGLANG_HPU_DSV4_NATIVE_LIBRARY:-}" ]; then
  _fixed=$(bash "$REPO_ROOT/devtools/hpu/native_frontend_fix.sh" 2>&1 | sed -n "s/^patched: //p" | head -1)
  [ -n "$_fixed" ] && export SGLANG_HPU_DSV4_NATIVE_LIBRARY="$_fixed"
fi

cd "$REPO_ROOT"
exec "$PYTHON" "$REPO_ROOT/devtools/hpu/launch.py" --skip-runtime-check -- \
  --model-path "$MODEL_PATH" \
  --tp-size "$TP_SIZE" \
  --device hpu \
  --max-running-requests 1 \
  --ep-size "$EP_SIZE" \
  --moe-a2a-backend none \
  --context-length "$CONTEXT_LENGTH" \
  --page-size 128 \
  --mem-fraction-static "$MEMFRAC" \
  --cuda-graph-backend-decode=disabled \
  --cuda-graph-backend-prefill=disabled \
  --skip-server-warmup \
  --host 127.0.0.1 \
  --port "$PORT" \
  ${EXTRA_ARGS:-}
