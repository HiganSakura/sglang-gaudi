#!/bin/bash
# Probe the lazy-frontend decode path on the eight Gaudi2 cards, one boot per
# configuration, and report where each one stops.
#
# Why this exists rather than a sequence of hand-run boots.  A boot costs
# ~140 s of start-up plus a weight load before it can answer anything, and the
# question "does the lazy frontend die, and if so at what" has several candidate
# answers that only differ by environment (see PLAN_one_hpu_graph_per_step.md
# sections 3-5).  Spending one boot per candidate by hand is how a session burns
# an hour and still cannot say which variable mattered.  This runs the whole
# matrix unattended, keeps every log, and prints one line per configuration.
#
# What it does NOT do: it never adopts a configuration as "the" serving setup.
# Each run is a probe, and the throughput line is only meaningful for a run that
# came up clean and answered the canaries.
#
# Usage:
#
#   BASELINE_ENV=/tmp/baseline.env devtools/hpu/lazy_probe.sh
#   ... devtools/hpu/lazy_probe.sh lazy_plain lazy_replay      # named configs
#   ... devtools/hpu/lazy_probe.sh --list
#
# BASELINE_ENV has to be an environ dump of a *working* server, because the
# Habana runtime reads most of its configuration before the bridge loads and a
# re-run cannot guess it.  Capture one from a server that is already serving:
#
#   sudo cat /proc/<pid>/environ | tr '\0' '\n' > /tmp/baseline.env
#   sudo cat /proc/<pid>/cmdline  | tr '\0' '\n' > /tmp/baseline.argv
#
# STEP_LATENCY_NOTES.md section 6.36 is a worked example: that file records the
# exact environ and argv of the server the 1.93 tok/s baseline was measured on.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/opt/habana-venv/bin/python}"
BASELINE_ENV="${BASELINE_ENV:-/tmp/baseline.env}"
RESULTS="${RESULTS:-/tmp/lazy_probe}"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-1200}"
PROMPT="${PROMPT:-Write a short paragraph about the ocean.}"
MAX_TOKENS="${MAX_TOKENS:-128}"

# The served configuration, as recorded in section 6.36.  Overridable so the
# probe can follow the deployment when it moves.
MODEL_PATH="${MODEL_PATH:-/data/DeepSeek-V4.1-Flash}"
PORT="${PORT:-8031}"
TP_SIZE="${TP_SIZE:-8}"
# Expert parallelism is overridable independently of the tensor-parallel size.
# They were coupled, which means a TP4 request also sharded the routed experts
# four ways and doubled the per-card weight footprint - the arrangement that
# cannot fit four cards (STEP_LATENCY_NOTES.md 6.159-6.160).  Attention TP4 with
# EP8 puts the experts on all eight cards, which is the shape that would explain
# a TP4 deployment fitting at all.  Defaults to TP_SIZE, so TP8 is unchanged.
EP_SIZE="${EP_SIZE:-$TP_SIZE}"
# Extra launch flags, for one-off experiments that do not deserve a knob.
EXTRA_ARGS="${EXTRA_ARGS:-}"
# Every measurement in STEP_LATENCY_NOTES.md was taken with the overlap
# scheduler OFF, because this line hardcoded it - while devtools/hpu/serve.sh,
# the deployment, passes nothing and so runs with it ON (the default is
# disable_overlap_schedule=False, arg_groups/fields/schedule.py). So the probe
# and the deployment have never run the same scheduler, and "the step is
# exactly serialised" (6.164) is a property of the probe's configuration.
# Set OVERLAP_FLAG= (empty) to measure the deployment's actual arrangement.
OVERLAP_FLAG="${OVERLAP_FLAG---disable-overlap-schedule}"
# The eager deployment runs at 0.80.  The lazy frontend does not fit there: it
# stops at "Loaded weights leave no GPU memory for the KV cache ... raise above
# 0.878" (STEP_LATENCY_NOTES.md 6.38), because the two frontends do not hold the
# routed experts the same way (moe.py:568 builds the prepared weights only when
# not lazy).  This is a reservation, not a spend, so raising it costs nothing
# the model does not use.
MEMFRAC="${MEMFRAC:-0.90}"

# name:EXTRA_ENV, one configuration per line.  The base environment is always
# the recorded one; each entry then adds or overrides only what it is testing,
# so a difference between two lines is attributable.
CONFIGS=(
  # ``PT_HPU_ENABLE_LAZY_COLLECTIVES=1`` is in every lazy configuration from here
  # on.  6.22 dismissed it as "not the lever"; the boot that tested it (6.42)
  # cleared the attention all-reduce that had killed boots 4 and 5 outright, and
  # the tree's own FIXME says why - it is "required for tensor parallel HPUGraph
  # inference", which is what this plan is.  6.22 tested it in a process that
  # could not load its extension or size its KV cache, so it never reached a
  # forward to test anything in.
  #
  # Where does a lazy process die, with no capture in the way at all?  The
  # plain loop is a probe, not a deployment - see ``lazy_decode_probe``.
  "lazy_plain:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_LAZY_PLAIN_LOOP=1"
  # The target: the whole decode loop as one replayed HPU graph.
  "lazy_replay:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1"
  # Same, with Habana's own logging turned up.  Boot 9 reported
  # "MODULE:PT_BRIDGE Exception in Launch thread... Check $HABANA_LOGS/ for
  # details" and then replaced it with the input-validation message, so the
  # exception that names the failing operation was swallowed.  $HABANA_LOGS held
  # only Oct 7 files - logging is off in this deployment - and that log is the
  # one source that would say what actually failed, so it is worth a boot to
  # capture it rather than guessing at a third call site (6.47).
  # Same, dumping the upstream JIT IR.  Nine hypotheses failed while the failing
  # operator stayed unnamed; the bridge can name it.  PT_HPU_GRAPH_DUMP >= 1 writes
  # the upstream graph - the JIT IR, with operator names - per pass
  # (habana_frameworks/pytorch_helpers/visualize/visualize.cpp:90), and the prefix
  # chooses where.  This is the difference between reading the failing operation and
  # inferring it from an error that does not contain it.
  # 6.63 found the trigger in a backtrace: ProcessGroupLazyHCCL::WorkLazy::wait() - the
  # lazy-collective work handle - whose StepMarker runs a deferred D2D copy into a
  # destination with no storage.  That handle exists only because
  # PT_HPU_ENABLE_LAZY_COLLECTIVES=1, which 6.42 required - but 6.42's experiment predates
  # the engram hoist, the Dynamo removal, the branch deletions and the gather change.  So
  # the eager collective path gets re-tested now that they are in.
  # Same, tracing the Python call site of every same-device dtype cast.  gdb reached
  # THPVariable_to but cannot print Python frames here, so the site is named from
  # Python instead.
  # The bridge's accumulation thread pool is what defers work: AccThread::IsAccThreadEnabled
  # is PT_HPU_LAZY_ACC_PAR_MODE != 0 && PT_HPU_LAZY_MODE == 1
  # (habana_helpers/kernels_accumulation.cpp:113).  6.62-6.63 found deferred copies landing
  # with no storage bound.  Disabling the pool is a config-level test of that mechanism, and
  # unlike the synchronising flush it costs no extra serialisation.
  # The same configuration with the step's phase report on.  capture.py already
  # accumulates named phases (embed, engram_precompute, layers, pre_layers,
  # causal_model, logits_processor) and report_step() logs them; only the switch was
  # missing, and the 33 ms of a 68 ms step that is neither the device nor the replay
  # needs exactly this breakdown (STEP_LATENCY_NOTES.md 6.91).
  # 6.98's hypothesis: the synchronous launch path is expensive because the bridge's
  # accumulation pool is off, and queued-through-the-pool is how submission overlaps
  # execution.  The pool immediately produced the deferred-copy wall when it was last on
  # (6.55-6.81), but much has changed since - the layernorm flush, the relay fix, the replay
  # guard fixes, the removal of both the per-layer and sample-ids flushes.  This tests whether
  # the wall returns, and if it does not it is also the paired measurement of the flag's cost.
  # The same, with the accumulation pool ON, against the bridge built with the
  # deferred-copy guard (6.126): AddMemcpy now gives a destination without stride
  # parameters storage before the kernel takes it as its second input.  If the
  # guard works, the wall that made the pool fatal is gone - and the pool is what
  # would overlap the 36-44 ms of host work 6.119 measured inside replayGraph.
  # 6.119 measured 36-44 ms of host work inside SingleHPUGraph::replayGraph with the
  # device idled.  HPUGraph.cpp:536 shows one per-replay host cost: the
  # RecipeArgumentSpec is recomputed unless PT_HPU_DISABLE_HPUGRAPH_REPLAY_HASHCHECK is
  # set, in which case the cached one is reused.  This configuration is the working
  # one (pool off) with that flag, so any change is attributable to the flag alone.
  "lazy_replay_norarg:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 PT_HPU_DISABLE_HPUGRAPH_REPLAY_HASHCHECK=1"
  # 6.158 showed the synchronous replay() takes the *queued* arm of replayGraph -
  # queue_in_thread_pool is true even though async is false - and 6.119 measured
  # 36-44 ms of host work there.  Both gates that make it queued default to true
  # (PT_HPU_ENABLE_HPUGRAPH_THREAD and PT_HPU_QUEUE_SYNLAUNCHES, 6.98).  Turning
  # them off takes the inline arm instead, which is the vendor's synchronous path
  # and may not pay the handoff.  Working configuration otherwise, so any change is
  # attributable to the flag.
  "lazy_replay_inline:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 PT_HPU_QUEUE_SYNLAUNCHES=0 PT_HPU_ENABLE_HPUGRAPH_THREAD=0"
  "lazy_replay_patched:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1"
  "lazy_replay_accpar:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1"
  "lazy_replay_phases:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1"
  "lazy_replay_noaccpar:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0"
  # Is the ~30 ms inside replay() a fixed per-graph cost or proportional to the
  # graph?  Captures throwaway graphs over the first 5 and 20 layers once,
  # mid-generation, and times their replays beside the served 40-layer one
  # (STEP_REPLAY vs STEP_REPLAY_SCALING).  The probe writes the real KV caches,
  # so the tokens after it fires are garbage and only the canaries, which run
  # first, gate this boot.
  "lazy_replay_scaling:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 SGLANG_DEBUG_HPU_DSV4_REPLAY_SCALING=4,8,16,24"
  # The expert window, against lazy_replay_noaccpar.  CLAMP keeps the global-id
  # dispatch but clamps every id into this rank's window, so it is correct
  # whatever the kernel does with an out-of-window id - boot it first, and read
  # the canaries, not the clock.  WINDOW then passes the ids through; if the two
  # agree on text, the kernel skips what this rank does not own, which is the
  # whole claim.  See hardware_backend/hpu/ep_window.py.
  # The ~0.81 ms per layer (6.288) is the bridge cutting the captured graph.
  # habana_lazy/hpu_stage_submission.cpp:56-69: every compound op increments a
  # counter, and isExceededMaxCompoundSize() fires StepMarker() - a forced
  # mark_step, i.e. a submit - the moment it reaches max_number_of_compound_ops.
  # That limit is PT_HPU_MAX_COMPOUND_OP_SIZE, and setStageSubmissionFlow()
  # drops it to the much smaller PT_HPU_MAX_COMPOUND_OP_SIZE_SS whenever a D2H
  # copy, a CPU fallback, an .item() call or a non-inferable op is seen
  # (hpu_stage_submission.h:24-30, :92-105). Neither is set by this deployment.
  #
  # The defaults are the finding (scripts/env_flags.yaml:344-367):
  #   PT_HPU_MAX_COMPOUND_OP_SIZE     INT64_MAX   - no ceiling
  #   PT_HPU_MAX_COMPOUND_OP_SIZE_SS  10          - the staged limit
  #   PT_HPU_STAGE_SUBMISSION_MODE    0b10        - SET_WHEN_NON_INFERABLE
  #   PT_HPU_ENABLE_STAGE_SUBMISSION  true
  # So the ceiling is never the cut; the *staged* limit is, and it is ten
  # compound ops. One non-inferable op puts the bridge in staged mode and the
  # graph is submitted every ten ops from then on, which at ~20 ops a layer is
  # the ~0.81 ms per layer 6.288 measured.
  #
  # nostage: refuse the staged mode, so the ten is never selected.
  # bigcompound: also raise both limits, in case the mode is entered anyway.
  # nostagesubmit: the master switch, which is the bluntest form of the same.
  # The expected failure is lazy.py's CompleteArgumentSpec 16-bit dimension
  # budget, which is the wall flush_lazy_graph() exists to stay under - so this
  # is a real experiment, not an obvious win.
  "lazy_replay_nostage:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_STAGE_SUBMISSION_MODE=0"
  "lazy_replay_bigcompound:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_STAGE_SUBMISSION_MODE=0 PT_HPU_MAX_COMPOUND_OP_SIZE=100000 PT_HPU_MAX_COMPOUND_OP_SIZE_SS=100000"
  "lazy_replay_nostagesubmit:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_ENABLE_STAGE_SUBMISSION=false"
  # What is the capture actually made of?  6.291 left three ways to count it.
  # PT_HPU_GRAPH_DUMP=1 writes one file per graph with operator names, so the
  # cut points are visible rather than merely counted, and CACHE_METRICS gives
  # an in-process counter that needs no disk flush (the defect in 6.291).
  "lazy_replay_countgraphs:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_ENABLE_CACHE_METRICS=true PT_HPU_GRAPH_DUMP=1 PT_HPU_GRAPH_DUMP_PREFIX=/tmp/gd/"
  # The expert window plus the fused mHC gates. 6.27 measured the fusion at
  # 4.6 ms a step and left it off because the first decode step drifted 0.031
  # and 8 of 24 sweep prompts moved. 6.289 then measured this deployment's own
  # floor: two arithmetically identical configurations differ in text with
  # drifts to 2.97. A 0.031 gate is finer than the system's reproducibility,
  # so the rejection is re-tested rather than inherited.
  "lazy_replay_window_gates:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1"
  "lazy_replay_gates:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1"
  # The whole native mHC path on top. 6.35 found one native op inside a torch
  # forward moves the answer by 1 ULP and that this model is 1-ULP chaotic, so
  # the flag is for the all-native build and never for mixing - which is what
  # this is, with the gates fused too.
  "lazy_replay_allnative:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_ALL_NATIVE=1"
  # Count the sub-graphs a single capture becomes. HPUGraph::mark_step()
  # appends one SingleHPUGraph per StepMarker seen while capturing
  # (HPUGraph.cpp:148-175, via CaptureGraphMarkStep at
  # hpu_lazy_tensors.cpp:1744), and replay walks them all - so the ~220 device
  # round trips a step (6.301) should equal the number of StepMarkers the
  # 40-layer capture contains. Each append logs "GRAPH:: captured graph" under
  # the PT_HPUGRAPH module (logging.h:461), so counting those lines counts the
  # submissions directly instead of inferring them from wait counts.
  # How many SingleHPUGraphs one captured decode graph is replayed as. The
  # vendor's PT_HPUGRAPH channel does not reach a file on this host - a boot
  # at LOG_LEVEL_ALL=5 produced 148 MB with eight PT_HPUGRAPH lines, all of
  # them the level announcement - so the count comes from the locally built
  # bridge instead, which reports captured_graphs.size() once per process at
  # HPUGraph::replay. Needs devtools/hpu/bridge_plugin.sh install.
  "lazy_replay_graphcount:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_COUNT_COLLECTIVE_STEP_MARKERS=1"
  # Every StepMarker, not only the collective-triggered one. 6.327 priced a
  # single marker at ~2.5 ms, so the per-step count from all sources is the
  # number that matters: four a step is the ~10 ms of scheduler/sampler/glue
  # 6.314 has never explained. Reports cumulative calls and microseconds, so
  # both the rate and the cost fall out against the known step count. Needs
  # the locally built plugin.
  "lazy_replay_markercensus:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_CENSUS_STEP_MARKERS=1"
  "lazy_replay_markstep:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_DEBUG_HPU_DSV4_MARK_STEP_CENSUS=1"
  # The adopted configuration with the step phase report on. 6.92 split the
  # step into embed / engram_precompute / pre_layers / layers / causal_model /
  # logits_processor and that is the last working instrument not yet pointed
  # at the current 51.9 ms - every number in 6.92 predates both levers.
  "lazy_replay_adopted_phases:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1"
  # The all-native build minus the one operator that fails. ALL_NATIVE turns
  # on the probe-free mHC entry points *and* _all_native_hc_stats, and only
  # the latter calls control_gemv_rrms, which hits the unbound hpu::input
  # class (6.300). The stats path falls back to torch when it returns None,
  # so it can be switched off on its own.
  "lazy_replay_allnative_nostats:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_ALL_NATIVE=1 SGLANG_HPU_DSV4_ALL_NATIVE_STATS=0"
  "lazy_replay_allnative_flush:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_ALL_NATIVE=1 SGLANG_HPU_DSV4_ALL_NATIVE_FLUSH=1"
  # Tests the StepMarker link of the chain directly, without needing the
  # accumulation pool to work. With the acc thread off, aten_lazy_bridge.cpp
  # marks a step after every collective; each marker appends a SingleHPUGraph
  # and an HPUGraph replays those in sequence, so the single captured decode
  # graph is replayed as eighty-odd launches. PT_HPU_SKIP_COLLECTIVE_STEP_MARKER
  # suppresses the marker. Needs the locally built bridge
  # (devtools/hpu/bridge_plugin.sh install); it is inert on the vendor plugin.
  # Compare STEP_REPLAY against lazy_replay_adopted_phases on the same binary.
  "lazy_replay_adopted_nomarker:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1 PT_HPU_SKIP_COLLECTIVE_STEP_MARKER=1"
  # The adopted configuration with the accumulation pool ON. Every other
  # config in this file pins PT_HPU_LAZY_ACC_PAR_MODE=0 because the pool fails
  # on the deferred-copy defect (6.145), and the pool being off is what makes
  # the acc thread off, which is what puts a StepMarker after every collective
  # (aten_lazy_bridge.cpp:258-264) and so turns one captured graph into a
  # sequence of SingleHPUGraphs. This is the config that tests whether the
  # locally built bridge - carrying the AddMemcpy fix - lets the pool run.
  # Compare its STEP_REPLAY against lazy_replay_adopted_phases, which differs
  # in this one variable.
  "lazy_replay_adopted_accpar:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=1 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1"
  # The one lever that attacks 6.338's mechanism at its root. All 163
  # sub-graphs are the eighty all-reduces counted twice, and they are
  # boundaries only because a lazy collective is a node in the lazy graph that
  # emits a StepMarker. With PT_HPU_ENABLE_LAZY_COLLECTIVES=0 it is not.
  #
  # The contract pins that flag to 1 (hpu/config.py:123) because 6.40-6.42
  # found every boot dying in an attention all-reduce on
  # "ValidateSyncInputTensors tensor_data is empty" - and the locally built
  # plugin carries a drain for exactly that rejection (6.324). So the
  # combination that forced the pin has never been tried with the fix in
  # place. Needs devtools/hpu/bridge_plugin.sh install.
  "lazy_replay_eager_collectives_built:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=0 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 PT_HPU_LOG_REPLAY_PHASES=1"
  # The mechanism check for lazy_replay_adopted_nomarker, as the pair
  # lazy_replay_graphcount / this one. If suppressing the StepMarker does not
  # reduce the SingleHPUGraph count, the 3.4 ms it appeared to save is not the
  # markers and 6.325's hypothesis is refuted whatever the timing says.
  "lazy_replay_graphcount_nomarker:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2 SGLANG_HPU_DSV4_MHC_GATES_FUSED=1 PT_HPU_LOG_REPLAY_GRAPH_COUNT=1 PT_HPU_SKIP_COLLECTIVE_STEP_MARKER=1"
  # Attention over four ranks with the experts still spread over eight. The
  # eighty all-reduces are latency-bound at 10 KB (6.315), so their cost
  # tracks rank count rather than payload. Set through TP_SIZE/EP_SIZE rather
  # than here, because the launch reads those; see the knobs at the top.
  "lazy_replay_window_clamp:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=1"
  "lazy_replay_window:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_LAZY_ACC_PAR_MODE=0 SGLANG_HPU_MOE_EXPERT_WINDOW=2"
  "lazy_replay_eagercollectives:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=0 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1"
  "lazy_replay_graphdump:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 PT_HPU_GRAPH_DUMP=1 PT_HPU_GRAPH_DUMP_PREFIX=/tmp/lazy_probe/gd/"
  "lazy_replay_habanalogs:PT_HPU_LAZY_MODE=1 PT_HPU_ENABLE_LAZY_COLLECTIVES=1 SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1 HABANA_LOGS=/var/log/habana_logs LOG_LEVEL_ALL=5 LOG_LEVEL_LAZY=5 LOG_LEVEL_SYNC=5"
  # Two configurations were removed from this matrix rather than kept as
  # options, because neither can run on this host and a probe that can only fail
  # is not a probe:
  #
  #   SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1  (+ _LAYOUT=per_rank)
  #
  # ``_HostTable`` pins its mmap with ``torch.cuda.cudart().cudaHostRegister``
  # and this build is not compiled with CUDA, so it raises in ``Engram.__init__``
  # before the model exists; and the operator that would consume the table,
  # ``engram_gather``, is a triton.jit kernel while the log says "Triton is not
  # supported on current platform".  Both halves are unavailable - see 6.43,
  # which also records that 6.32's "live-verified" host-table claim ran with
  # ``host_table=False`` and never exercised this at all.
)

if [ "${1:-}" = "--list" ]; then
  printf '%s\n' "${CONFIGS[@]%%:*}"
  exit 0
fi

[ -r "$BASELINE_ENV" ] || {
  echo "no readable BASELINE_ENV at $BASELINE_ENV." >&2
  echo "It has to be an environ dump of a working server; see the header." >&2
  exit 2
}
[ -x "$PYTHON" ] || { echo "no python at $PYTHON; set PYTHON=" >&2; exit 2; }

mkdir -p "$RESULTS"
# Source the recorded environment, minus the ssh session's own variables and
# anything whose value contains a space (unquoted sourcing would split it).
#
# Also drop the eager-frontend pipelining knobs.  They were deleted from the
# deployment's contract (``hpu/config.py``) because under the lazy frontend -
# which is the only frontend now - there is nothing for them to configure.  The
# recorded baseline predates that, so leaving them in would mean probing a
# deployment nobody intends to run.
grep -v -E "^(SSH_CONNECTION|SSH_CLIENT)=" "$BASELINE_ENV" \
  | grep -v " " \
  | grep -v -E "^(PT_HPU_EAGER_PIPELINE_ENABLE|PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE|PT_HPU_ENABLE_EAGER_CACHE)=" \
  > "$RESULTS/baseline.clean.env"

# Mirror the deployment contract's required values.  The probe runs
# ``sglang.launch_server`` directly rather than through ``devtools/hpu/launch.py``,
# so the launcher's overrides do not reach it - and a probe that does not run the
# contract's environment is not probing the deployment.  Kept in step with
# ``hpu/config.py``'s GAUDI_RUNTIME_ENVIRONMENT_REQUIRED by hand, which is a real
# duplication: if the two drift, this file is the one that is wrong.
cat >> "$RESULTS/baseline.clean.env" <<'REQUIRED'
PT_HPU_LAZY_MODE=1
PT_HPU_ENABLE_LAZY_COLLECTIVES=1
TORCH_COMPILE_DISABLE=1
REQUIRED

CARDS_FREE_WAIT="${CARDS_FREE_WAIT:-180}"

stop_server() {
  # The bracket keeps this pattern from matching the probe's own command line,
  # which is how an earlier session killed its own ssh connection.
  pkill -f "[s]glang.launch_server" 2>/dev/null || true
  pkill -f "[s]glang::scheduler" 2>/dev/null || true
}

# STEP_LATENCY_NOTES.md 6.37: as installed, this tree's native extension pins
# the *eager* frontend's plugin by DT_NEEDED, so it cannot load under the lazy
# frontend at all - the boot dies in native.load() before the model runs, and
# nothing about the graph is ever tested.  Every configuration here is a lazy
# one, so prepare the frontend-agnostic copy first and select it by explicit
# path rather than mutating the artifact.
NATIVE_EXTENSION_FIXED=""
prepare_native() {
  local out
  out=$(bash "$REPO_ROOT/devtools/hpu/native_frontend_fix.sh" 2>&1) || {
    echo "$out" | sed 's/^/  /'
    return 1
  }
  echo "$out" | sed 's/^/  /'
  NATIVE_EXTENSION_FIXED=$(printf '%s\n' "$out" | sed -n 's/^patched: //p' | head -1)
  if [ -z "$NATIVE_EXTENSION_FIXED" ]; then
    echo "  (extension already frontend-agnostic; selecting it as installed)"
  fi
}

wait_cards_free() {
  local waited=0 rows
  while [ "$waited" -lt "$CARDS_FREE_WAIT" ]; do
    rows=$(hl-smi 2>/dev/null | tr -d '\033' | grep -c "sglang::schedul" || true)
    if [ "${rows:-0}" = "0" ] && ! pgrep -f "[s]glang::scheduler" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "  cards did not free within ${CARDS_FREE_WAIT}s" >&2
  return 1
}

wait_ready() {
  local waited=0
  while [ "$waited" -lt "$BOOT_TIMEOUT" ]; do
    if ! pgrep -f "[s]glang.launch_server" >/dev/null 2>&1; then
      return 2  # the process is gone: a fatal boot, and the log has why
    fi
    if curl -s -m 5 -o /dev/null "http://127.0.0.1:${PORT}/v1/models"; then
      return 0
    fi
    sleep 10
    waited=$((waited + 10))
  done
  return 1  # still alive but never answered
}

canary() {
  "$PYTHON" - "$PORT" <<'EOF'
import json, sys, urllib.request
port = sys.argv[1]
for prompt in ("2+2=", "8 // 2 ="):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"model": "default",
                         "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": 8, "temperature": 0}).encode(),
        headers={"Content-Type": "application/json"})
    # 900s, not 120: the first request after a cold load pays every lazy graph
    # lowering, and a 120s timeout reported a working-but-slow step as a failure
    # (STEP_LATENCY_NOTES.md 6.75).
    body = json.load(urllib.request.urlopen(req, timeout=900))
    print(f"  canary {prompt!r} -> {body['choices'][0]['message']['content']!r}")
EOF
}

throughput() {
  "$PYTHON" - "$PORT" "$PROMPT" "$MAX_TOKENS" <<'EOF'
import json, sys, time, urllib.request
port, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps({"model": "default",
                     "messages": [{"role": "user", "content": prompt}],
                     "max_tokens": n, "temperature": 0,
                     "ignore_eos": True}).encode(),
    headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
body = json.load(urllib.request.urlopen(req, timeout=1800))
wall = time.perf_counter() - t0
got = body["usage"]["completion_tokens"]
print(f"  wall={wall:.2f}s tokens={got} tok/s={got/wall:.3f} ms/step={1000*wall/got:.1f}")
EOF
}

# The first line that says why a boot stopped, with the ten lines before it.
# Ordered by how specific the pattern is, because the generic RuntimeError
# usually appears many times after the real one.
first_failure() {
  local log="$1" pattern line
  # The libtorchcodec / libnvrtc startup block is present in every boot and contains
  # both "Traceback" and "Error:", so the generic patterns below matched it and the
  # harness reported it as the cause while the real signal was elsewhere
  # (STEP_LATENCY_NOTES.md 6.75).  Match against the log with that block removed.
  local scanned
  scanned="$(mktemp)"
  awk '/The following exceptions were raised as we tried to load libtorchcodec/ { skip = 1 }
       skip && /^\[20[0-9][0-9]-/ { skip = 0 }
       !skip' "$log" > "$scanned"
  log="$scanned"
  for pattern in \
    "ValidateSyncInputTensors" \
    "is already registered" \
    "InvalidBackend" \
    "CompleteArgumentSpec" \
    "Device not found" \
    "synStatus" \
    "RuntimeError" \
    "Error:" \
    "Traceback"
  do
    line=$(grep -n -m1 -- "$pattern" "$log" || true)
    if [ -n "$line" ]; then
      local n="${line%%:*}"
      echo "  first failure: $pattern at line $n"
      sed -n "$((n > 10 ? n - 10 : 1)),$((n + 3))p" "$log" | sed 's/^/    /'
      return 0
    fi
  done
  echo "  no failure pattern matched; the boot timed out or died silently"
  tail -20 "$log" | sed 's/^/    /'
}

run_config() {
  local name="$1" extra="$2"
  local dir="$RESULTS/$name" log="$RESULTS/$name.log"
  mkdir -p "$dir"
  echo
  echo "=== $name ==="
  echo "  extra env: ${extra:-<none>}"

  stop_server
  wait_cards_free || return 1

  (
    set -a
    # shellcheck disable=SC1091
    . "$RESULTS/baseline.clean.env"
    set +a
    # Each entry's overrides are deliberately applied *after* the recorded
    # environment, so a probe can change one frontend flag and inherit the rest.
    for pair in $extra; do export "$pair"; done
    # 6.37: select the copy whose DT_NEEDED no longer names the eager plugin.
    if [ -n "$NATIVE_EXTENSION_FIXED" ]; then
      export SGLANG_HPU_DSV4_NATIVE_LIBRARY="$NATIVE_EXTENSION_FIXED"
    fi
    cd "$REPO_ROOT"
    exec "$PYTHON" -m sglang.launch_server \
      --model-path "$MODEL_PATH" \
      --tp-size "$TP_SIZE" \
      --device hpu \
      --ep-size "$EP_SIZE" \
      --moe-a2a-backend none \
      --max-running-requests 1 \
      --context-length 8192 \
      --page-size 128 \
      ${OVERLAP_FLAG} \
      --mem-fraction-static "$MEMFRAC" \
      --cuda-graph-backend-decode=disabled \
      --cuda-graph-backend-prefill=disabled \
      --skip-server-warmup \
      --host 127.0.0.1 \
      --port "$PORT" \
      ${EXTRA_ARGS}
  ) >"$log" 2>&1 &
  local pid=$!

  wait_ready
  local ready=$?
  if [ "$ready" -ne 0 ]; then
    echo "  NOT UP (ready=$ready)"
    first_failure "$log"
    stop_server
    wait_cards_free || true
    return 1
  fi

  echo "  UP (answered /v1/models)"
  # Which decode loop did the process actually take?  The log says, and that is
  # the difference between a probe that measured the graph and one that silently
  # measured something else.
  grep -m2 -E "step HPU graph bound|step graph bound|plain decode loop|capture" "$log" | sed 's/^/    /' || true

  # Answering /v1/models is not being up: the server came up, took one request
  # and died inside it on the first run of this script, and reporting that as UP
  # is exactly the "looks healthy" failure the tree keeps paying for.  Both
  # probes below have to pass before a configuration counts as UP.
  if ! canary; then
    echo "  NOT UP: the canaries failed, so the process did not survive a request"
    first_failure "$log"
    stop_server
    wait_cards_free || true
    return 1
  fi
  if ! throughput; then
    echo "  NOT UP: the throughput request failed"
    first_failure "$log"
    stop_server
    wait_cards_free || true
    return 1
  fi
  grep -m2 -E "STEP_PROFILE" "$log" | sed 's/^/    /' || true

  # A hook for a probe that needs the live server, run after the canaries have
  # gated the boot and before it is torn down.  The configuration name is $1, so
  # one command can write a per-config artifact.  Used for logprob_probe.py,
  # which answers what the canaries cannot: whether a text difference between
  # two configurations is a rounding on a near-tie or a different computation.
  if [ -n "${AFTER_UP_CMD:-}" ]; then
    echo "  after-up: $AFTER_UP_CMD $name"
    ( eval "$AFTER_UP_CMD" "$name" ) 2>&1 | sed 's/^/    /' || true
  fi

  stop_server
  wait_cards_free || true
  return 0
}

SUMMARY="$RESULTS/summary.txt"
: > "$SUMMARY"
echo "=== preparing the native extension for the lazy frontend (6.37) ==="
prepare_native || { echo "could not prepare the native extension" >&2; exit 3; }
selected=("$@")
if [ "${#selected[@]}" -eq 0 ]; then
  for entry in "${CONFIGS[@]}"; do selected+=("${entry%%:*}"); done
fi

for want in "${selected[@]}"; do
  found=""
  for entry in "${CONFIGS[@]}"; do
    if [ "${entry%%:*}" = "$want" ]; then found="$entry"; break; fi
  done
  if [ -z "$found" ]; then
    echo "unknown config $want; try --list" >&2
    continue
  fi
  if run_config "$want" "${found#*:}"; then
    echo "$want: UP" | tee -a "$SUMMARY"
  else
    echo "$want: DOWN" | tee -a "$SUMMARY"
  fi
done

echo
echo "logs and the recorded environment are in $RESULTS"
cat "$SUMMARY"
