#!/bin/bash
# Serve DeepSeek-V4.1 on Gaudi with sglang.
#
# ================================================================================================
# THE KNOWN-GOOD LAUNCH IS THE REPLAYING ONE.  Measured 2026-10-18 on gaudi-host, 8x Gaudi2:
#
#   this script (lazy frontend + HPU graph step replay)   11.33 tok/s   88.3 ms/token   correct
#   --disable-cuda-graph only, no replay                   3.09 tok/s  346.0 ms/token   correct
#   1Cat published (TP2 x PP2, four cards)                73.50 tok/s   13.6 ms/token
#
# Measured greedy, one request, 48 generated tokens, prompt "count 1 to 40"; reply was identical
# in both configurations.  See SERVING_PERFORMANCE.md sec. 47 for the run.
# ================================================================================================
#
# Every item below is load-bearing and each was found by an error message that named it.
#
# --- the plugin shadow, which is what makes lazy mode able to load 1Cat's kernels ---
#
#   habana_frameworks/torch/__init__.py:56 loads a DIFFERENT plugin per frontend:
#       lazy  -> libhabana_pytorch_plugin.so
#       eager -> libhabana_pytorch2_plugin.so
#   1Cat's extension is built against the eager one.  Under lazy, the bridge loads the lazy
#   plugin and the linker then pulls in the eager one to satisfy the extension, so BOTH register
#   hpu::habana_d2d_memcpy_other and the process dies with
#       terminate called after throwing an instance of 'c10::Error'
#         what():  hpu::habana_d2d_memcpy_other is already registered!
#   Shadowing the eager name with the lazy build means only one plugin ever registers.  This is
#   a symlink directory, built here rather than checked in, because it is a property of the
#   installed Habana stack rather than of this repository.
#
#   The same directory also supplies libhabana_pytorch2_plugin's siblings on the loader path:
#   under the lazy frontend the vendored plugins are NOT on it, and without them the extension
#   fails to dlopen at all ("libhabana_pytorch2_plugin.so: cannot open shared object file").
#
#   GC_KERNEL_PATH  /etc/profile.d/habanalabs.sh exports it, but ssh's non-interactive shells and
#                   systemd do not source profile scripts; without it EVERY graph compile fails
#                   with synStatus 26 and nothing logs why.  1Cat's systemd drop-in says so.
#
#   SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR   dsv4_backend.preload_dsv41_weights() calls native.load()
#                   directly and fails closed when the prebuilt .so is absent - deliberately, so a
#                   missing extension surfaces at startup.  Do not "fix" that by removing it.
#
# --- the frontend and the capture ---
#
#   PT_HPU_LAZY_MODE=1 + PT_HPU_LAZY_ACC_PAR_MODE=0
#                   sglang's own GAUDI_RUNTIME_ENVIRONMENT_REQUIRED (hpu/config.py) pins exactly
#                   these and documents the measured decode step as 142.5 ms with them.  A host
#                   Gaudi profile may leave them INVERTED (lazy=0, acc_par=1); every measurement
#                   in SERVING_PERFORMANCE.md before round 47 was taken in that state.
#   PT_HPU_ENABLE_LAZY_COLLECTIVES=1
#                   with it at 0 every lazy boot died in an attention all-reduce.
#   SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1
#                   under lazy mode there is no other decode path - capture.py:287 says so in the
#                   error text.  Under EAGER this same flag hard-aborts (SIGABRT, no traceback),
#                   which is why round 39 wrongly concluded the lever was closed.
#
# --- sglang's own guards, which name themselves when missing ---
#
#   --max-running-requests 1   the single-request (C1) profile
#   --ep-size 8 --moe-a2a-backend none   routed experts split EP8; ep_size must equal tp_size
#   --mem-fraction-static 0.85 on eight cards the weights take about 62 GB/card; the Dsv41 shared
#                   state's ring block table needs room on top of that and scales with the KV
#                   budget, so lowering this below ~0.8 makes it LARGER, not smaller
#
# TRIED AND REJECTED -- do not re-add these hoping they help (SERVING_PERFORMANCE.md sec. 3, 6):
#   PT_HPU_EAGER_PIPELINE_ENABLE=1 + PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=1
#        no effect: 2.9 tok/s before and after.  They configure the eager frontend, which is not
#        the frontend this deployment runs.
#   PT_HPU_RECIPE_CACHE_CONFIG
#        abort during startup when set by hand.  sglang sets it itself on every run; the cache at
#        ~/.cache/sglang/hpu_recipes held 20,541 recipes afterwards, which is the proof that
#        torch.compile is running and is NOT the missing piece (sec. 38).
#   PT_HPU_ENABLE_LAZY_COLLECTIVES=0
#        abort during startup.  One value works, so the choice is not offered.
#   LD_PRELOAD=libSynapse.so:libhcl.so
#        breaks libnvrtc / torchcodec loading and is not needed here.
set -u

MODEL=${MODEL:-/data/DeepSeek-V4.1-Flash}
PORT=${PORT:-30001}
TP=${TP:-8}
MEM_FRACTION=${MEM_FRACTION:-0.85}

# ``habana_frameworks.__file__`` is None (namespace package) and its ``__path__`` entries are
# RELATIVE, so neither yields an absolute directory from an arbitrary cwd.  ``find_spec`` does,
# and unlike importing the submodule it has no side effects - importing
# ``habana_frameworks.torch`` loads the plugin, which is the very thing this block is arranging
# the order of.
HABANA_LIB=$(/opt/habana-venv/bin/python - <<'PY'
import importlib.util, os
spec = importlib.util.find_spec("habana_frameworks.torch")
print(os.path.join(os.path.dirname(spec.origin), "lib"))
PY
)
if [ ! -d "$HABANA_LIB" ]; then
    echo "cannot locate habana_frameworks/torch/lib (got '$HABANA_LIB')" >&2
    exit 1
fi
SHADOW=/tmp/habana-shadow
rm -rf "$SHADOW" && mkdir -p "$SHADOW"
# Point the eager plugin's name at the lazy build (the one the lazy frontend already loads) and
# leave the sibling libraries resolving normally.
for eager in libhabana_pytorch2_plugin.so libhabana_pytorch2_plugin.upstream.so; do
    lazy=$(echo "$eager" | sed 's/pytorch2_plugin/pytorch_plugin/')
    if [ -f "$HABANA_LIB/$lazy" ]; then ln -sfn "$HABANA_LIB/$lazy" "$SHADOW/$eager"; fi
done

export LD_LIBRARY_PATH="$SHADOW:$HABANA_LIB:${LD_LIBRARY_PATH:-}"
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
# Any change to traced code invalidates the HPU recipes, and rebuilding them for the 20-layer step takes LONGER than
# the defaults allow: sglang's warmup probe gives up at 600 s (SERVING_PERFORMANCE.md 305) and the engine watchdog at
# 300 s, so a first request that is busy compiling at 200% CPU on every rank gets killed and reads as a deadlock.
# Both are raised here; the compile is real work, not a hang.
export SGLANG_WARMUP_TIMEOUT=${SGLANG_WARMUP_TIMEOUT:-7200}
WATCHDOG_ARGS=${WATCHDOG_ARGS:---watchdog-timeout 3600}
# 1Cat: "Environment=PT_HPU_RECIPE_CACHE_CONFIG=/var/lib/vllm/recipe-cache/vllm-1/rank{rank},false,16384,false"
# - PER RANK directories rather than one shared cache, and 16384 entries rather than sglang's default
# 8192.  sglang only setdefaults this, so the launcher's value is the one that applies.
# NB: the default goes through a variable because ``${V:-...rank{rank}...}`` terminates at the first
# ``}``, which silently produced ``rank{rank,false,16384,false}`` and the runtime rejected it.
# 1Cat uses ".../rank{rank},false,16384,false"; this Habana build rejects both the "{rank}"
# placeholder ("Directory path contains unsafe characters") and bash's brace handling of it, so the
# cache is shared by the ranks here.  The SIZE is aligned (16384, sglang defaults to 8192).
# PERSISTENT, not ``$HOME``: the runs set HOME=/tmp/home, which is tmpfs, so a compiled recipe set is lost on every
# reboot and has to be rebuilt (413 s per graph, section 309).  This path is on disk and already holds a far warmer
# cache - 6977 entries / 860 MB against tmpfs's 112 MB - so it is what makes time-to-ready repeatable
# (plan step 7, SERVING_PERFORMANCE.md 322).  Override with PT_HPU_RECIPE_CACHE_CONFIG to use another.
_RECIPE_CACHE_DEFAULT=${SGLANG_RECIPE_CACHE_DIR:-/home/user/.cache/sglang/hpu_recipes},false,16384,false
export PT_HPU_RECIPE_CACHE_CONFIG=${PT_HPU_RECIPE_CACHE_CONFIG:-$_RECIPE_CACHE_DEFAULT}
export SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=${SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR:-/data/dsv41-1017/native/lib}
# --- aligned with 1Cat's own unit (/etc/systemd/system/vllm-1.service) -----------------------------
# 1Cat does NO lazy work: PT_HPU_LAZY_MODE=0, and it ENABLES the eager pipeline and DISABLES lazy
# collectives.  This launcher previously set the opposite of the last two, and the note further down
# that rejects the eager pipeline flags was written when this script still ran the lazy frontend.
#
#   PT_HPU_EAGER_PIPELINE_ENABLE=1             1Cat: "Environment=PT_HPU_EAGER_PIPELINE_ENABLE=1"
#   PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=1  1Cat sets it too
#   PT_HPU_ENABLE_LAZY_COLLECTIVES=0           1Cat runs the eager frontend, where 0 is correct
export PT_HPU_LAZY_MODE=${PT_HPU_LAZY_MODE:-1}
export PT_HPU_LAZY_ACC_PAR_MODE=0
if [ "${PT_HPU_LAZY_MODE}" = "0" ]; then
    # 1Cat: "Environment=PT_HPU_ENABLE_LAZY_COLLECTIVES=0" with LAZY_MODE=0.
    export PT_HPU_ENABLE_LAZY_COLLECTIVES=${PT_HPU_ENABLE_LAZY_COLLECTIVES:-0}
else
    # Under the lazy frontend 0 aborts startup in an attention all-reduce; one value works there.
    export PT_HPU_ENABLE_LAZY_COLLECTIVES=${PT_HPU_ENABLE_LAZY_COLLECTIVES:-1}
fi
# The eager-pipeline pair matters only for an eager boot; set them when the frontend is eager so a
# lazy boot keeps its own (measured) settings.
if [ "${PT_HPU_LAZY_MODE}" = "0" ]; then
    export PT_HPU_EAGER_PIPELINE_ENABLE=${PT_HPU_EAGER_PIPELINE_ENABLE:-1}
    export PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=${PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE:-1}
fi
# The device-memory pool is capped as a PERCENTAGE of the card, and hpu/config.py defaults it to 95.
# On 96 GiB cards that is 91.2 GiB - exactly the "mem usage=91.20 GB" the loader reports - so once the
# weights are resident the process cannot acquire the 600 MB the PP hand-off asks for, while
# mem_get_info still reports gigabytes free (SERVING_PERFORMANCE.md 262).  The cap, not exhaustion,
# is what two rounds of --mem-fraction tuning were fighting.
export PT_HPU_POOL_MEM_ACQUIRE_PERC=${PT_HPU_POOL_MEM_ACQUIRE_PERC:-98}
# Default stays 1, because under lazy mode it is the only decode path.  It must be overridable:
# this flag is selected in the *decode* branch, and under the eager frontend
# (PT_HPU_LAZY_MODE=0, which is how the prepared-weight topology boots) that branch calls
# HPUGraph and aborts.  A boot that only needs to reach a first token therefore has to be able
# to say 0 without editing this file.
export SGLANG_HPU_DSV4_STEP_HPU_GRAPH=${SGLANG_HPU_DSV4_STEP_HPU_GRAPH:-1}

# --- the two flags that are worth 16.5 ms, and were missing from this launcher until round 104 -------
#
# `devtools/hpu/serve.sh:83-84` has always set these; this script did not, so every figure in
# SERVING_PERFORMANCE.md before section 87 understated the port by ~16 ms.
#
#   STEP_LATENCY_NOTES.md 6.296 measured the pair at exactly -16.5 ms on a ~68 ms step:
#     baseline 67.9 ms/step 14.7 tok/s
#     + expert window  61.9 16.1   -6.0 ms  (6.289)
#     + fused mHC gates 57.3 17.4  -10.6 ms (6.295)
#     both             51.4 19.4   -16.5 ms, +32%
#
# And section 87 re-measured the pair here at 69.1 -> 52.2 ms, non-overlapping ranges, canaries correct.
# Neither is a fastpath-set member: they are ordinary deployment knobs with one measured good value.
export SGLANG_HPU_MOE_EXPERT_WINDOW=${SGLANG_HPU_MOE_EXPERT_WINDOW:-2}
# Emit the fused MoE as a NODE of the enclosing capture instead of calling its own one-operator
# program.  Without this the step graph contains 20 nested programs and pays a host launch for each;
# ARCHIVE.md 6.2-6.4 measured MOE_TRACE=1 at 6.8 tok/s against 3.5 here, and recorded
# the caveat that made it opt-in: is_compiling() is also true inside a torch._dynamo.disable shim, so
# the node was emitted where no enclosing capture existed and changed the served answer.  On the
# capture path that shim is not in play.  Default stays off until that is re-verified.
# Measured on this topology: 275-296 ms alone -> 236 ms with MOE_TRACE -> 223 ms adding ALL_NATIVE,
# correct output at each step (SERVING_PERFORMANCE.md 288-289).  MOE_TRACE drops the
# torch._dynamo.disable around the routed-expert block so the step capture traces into it; the
# docstring calls it "not a serving configuration" because the *fullgraph* path then fails on
# Dynamo's dispatch-tuple IndexError, but with graph breaks allowed it serves and is faster.
# 1Cat's expert sharding (SERVING_PERFORMANCE.md 313 A): split each expert's intermediate width across TP and keep all
# 384 experts on every rank, loading the prepared shard exactly as it sits on disk.  It needs ep-size 1, the prepared
# operator and its K128 tiling; the three move together, so one flag selects them.
if [ "${SGLANG_HPU_DSV41_EXPERT_TP_SPLIT:-0}" = "1" ]; then
    export EP_SIZE=${EP_SIZE:-1}
    export SGLANG_HPU_DSV4_PREPARED_MOE=${SGLANG_HPU_DSV4_PREPARED_MOE:-1}
    export SGLANG_HPU_DSV4_MOE_K128=${SGLANG_HPU_DSV4_MOE_K128:-1}
fi
export SGLANG_HPU_DSV4_MOE_TRACE=${SGLANG_HPU_DSV4_MOE_TRACE:-1}
export SGLANG_HPU_DSV4_ALL_NATIVE=${SGLANG_HPU_DSV4_ALL_NATIVE:-1}
export SGLANG_HPU_DSV4_MHC_GATES_FUSED=${SGLANG_HPU_DSV4_MHC_GATES_FUSED:-1}
# The decoded attention state and the runtime indexer: ~2x on every compressed layer kind (38 of 40 layers carry a
# compression ratio) and ~8 ms per token served (SERVING_PERFORMANCE.md 336-337).  Both default on; set either to 0
# to get the unpacked path back.
export SGLANG_HPU_DSV41_DECODED_KV_STATE=${SGLANG_HPU_DSV41_DECODED_KV_STATE:-1}
export SGLANG_HPU_DSV41_RUNTIME_INDEXER=${SGLANG_HPU_DSV41_RUNTIME_INDEXER:-1}

# MAX_PREFILL_TOKENS is sized to the context on purpose.  The PP hand-off payload is allocated from
# max_prefill_tokens and must be ONE contiguous block; at the 16384 default that is ~640 MiB, and after
# the weights and the KV pool no hole that large survives even with gigabytes free (SERVING_PERFORMANCE.md
# 264: 1.2 GiB allocates fine on an idle card).  A 2048-token context cannot use more prefill than that.
exec /opt/habana-venv/bin/python -m sglang.launch_server \
    ${WATCHDOG_ARGS} \
    --model-path "$MODEL" \
    --port "$PORT" \
    --tp "$TP" \
    --ep-size "${EP_SIZE:-$TP}" --moe-a2a-backend none \
    --context-length "${CONTEXT_LENGTH:-2048}" \
    --max-prefill-tokens "${MAX_PREFILL_TOKENS:-2048}" \
    --mem-fraction-static "$MEM_FRACTION" \
    --max-running-requests 1 \
    --disable-cuda-graph \
    "$@"
