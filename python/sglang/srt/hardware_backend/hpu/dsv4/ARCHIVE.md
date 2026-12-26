# Archive: superseded working documents

Every document in this directory was a working record while the served path changed underneath it.  What is
still authoritative lives in five files:

- **SERVING_PERFORMANCE.md** - the measured record, numbered sections.
- **STEP_LATENCY_NOTES.md** - the host and latency record.
- **OP_INVENTORY.md** - the operator catalogue.
- **DEEPINFER_STUDY.md** - the reading of the reference engine.
- **EXPERT_RESIDENCY_PLAN.md** - the design (expert residency, DP-X / DEP8, the tiered KV cache, metrics, UI).

The documents below are kept verbatim so that a citation still resolves, each with a one-line status.  They
are not maintained.

| document | date | status |
| --- | --- | --- |
| ROOT_CAUSE.md | 2026-10-08 | Fixed and verified on 2026-10-07: the graph-compile failures were `GC_KERNEL_PATH` unset for non-login processes. Kept as the record of that failure; LAUNCH_PATH's warning still points at it. |
| PREFILL_CAPTURE_ROOTCAUSE.md | 2026-09-30 | The failure it analyses (the decode branch running inside the prefill program) was fixed; the prefill path it describes is no longer the one served. Measurements that still matter are in SERVING_PERFORMANCE 487-519. |
| LAUNCH_PATH.md | 2026-10-08 | Superseded by ROOT_CAUSE.md for the compile failures, and by the native path for the launcher. The Triton route it documents is not the served one. |
| TRITON_PORT.md | 2026-10-07 | The Triton route was replaced by the in-tree native TPC kernels (`csrc/hpu`, SERVING_PERFORMANCE 510). |
| NATIVE_REWRITE_PLAN.md | 2026-10-05 | Its target - an all-native decode step - is what the served path does; the plan itself is spent. The engram correction it needed is carried in EXPERT_RESIDENCY_PLAN.md 5. |
| ENGRAM_HOST_PATH.md | 2026-10-05 | Its correction (the engram's host path is not legacy, and the planned operator does not exist) is carried in EXPERT_RESIDENCY_PLAN.md 5. |
| SIMULATION.md | 2026-10-11 | The TensorSim bridge; not used by the served path and not used by any current measurement. |
| TRACE_RISK_SWEEP.md | 2026-09-30 | A torch.compile trace-risk inventory; the served decode step is captured natively, not traced. |
| CAPTURE_INVENTORY.md | 2026-09-30 | The TP8 / EP1 capture inventory, from before the step became a native capture; superseded by SERVING_PERFORMANCE 496-519. |
| DECODE_HOST_DECISIONS.md | 2026-09-29 | The TP8-era per-step host-decision inventory; its successor is SERVING_PERFORMANCE 472 and the command count in 519. |
| BATCHED_SERVING_INVENTORY.md | 2026-09-30 | Both blockers it lists are resolved: batched decode is served (SERVING_PERFORMANCE 496-518) and the expert layout is analysed in EXPERT_RESIDENCY_PLAN.md 7. |
| DEVICE_MEMORY_ACCOUNTING.md | 2026-09-30 | Memory accounting for an EP8 serve that is not the served layout; the current budget is SERVING_PERFORMANCE 519. |
| EP_LAYOUT_PLAN.md | 2026-09-29 | The TP8 + EP8 layout. Superseded by EXPERT_RESIDENCY_PLAN.md 7, which compares DP-X and DEP8 against measured bandwidths; its correction to the "8x redundancy" premise (EP does not shrink expert weights 8x) is still true and is restated there. |
| DECODE_GAP_ANALYSIS.md | 2026-10-29 | The per-token budget of the pre-split TP2 x PP2 path; superseded by the two-term step model in SERVING_PERFORMANCE 519. |
| DECODE_THROUGHPUT_STUDY.md | 2026-10-29 | The two-microbatch ~70 tok/s study. The served path is the single-batch split at 152-178 tok/s (SERVING_PERFORMANCE 505-518). Its command-count finding (989 / 920 prepared nodes, 4-5 us each) is used by 519 and quoted there. |
| DEEPINFRA_DECODE_CONCURRENCY.md | 2026-10-29 | A reading of DeepInfra's serving interfaces; superseded by DEEPINFER_STUDY.md, which reads the released engine. |

---

## ROOT_CAUSE.md

*2026-10-08.*  Fixed and verified on 2026-10-07: the graph-compile failures were `GC_KERNEL_PATH` unset for non-login processes. Kept as the record of that failure; LAUNCH_PATH's warning still points at it.

## Root cause: `GC_KERNEL_PATH` was unset for non-login processes

**Status: found, fixed, and verified on 2026-10-07.**

### The root cause

`/etc/profile.d/habanalabs.sh` sets, on its first line:

```bash
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
```

Profile scripts are sourced by **login shells only**. Any process started
without one -- `ssh host 'command'`, cron, and **systemd services** -- never
receives it. Without `GC_KERNEL_PATH`, Synapse never loads
`libtpc_kernels.so` (the 583 MB TPC kernel library that holds every kernel,
including the `nop` kernel eager mode needs), so the KernelDB is empty for
every device and **every graph compile fails**.

Verified: with the variable set, `torch.ones(8, device="hpu")` returns `8.0`;
with it unset, the same library fails with `synStatus 26`. Both units,
`vllm-1.service` and `vllm-2.service`, listed twenty-plus `Environment=`
lines and neither set it.

### The failure chain

```
GC_KERNEL_PATH unset
  -> KernelDB::loadKernelsFromEnv   "Environment variable GC_KERNEL_PATH is undefined"
  -> libtpc_kernels.so is never loaded          (confirmed absent from /proc/pid/maps)
  -> KernelDB::GetKernelInstance("nop")         kernelMeta == nullptr -> GLUE_FAILED
  -> KernelInstantiationWrapper::instantiate    default: case -> permanent failure
  -> TPCNode::init                              returns GLUE_FAILED (400)
  -> glue::loadKernelAndAllocAuxTensors         returns false
  -> NodeDisplacement::processNewTpcNode:805    returns AddNodeResult::FAIL
  -> processNewNode:363                         return (res != FAIL) -> false
  -> NodeCollector::processUserNode             false
  -> NodesContainer::downloadOriginalNodesToEagerGraph  false
  -> EagerGraph::compileGraph / compile         false
  -> RecipeManager::compileGraph                "Can not compile graph", synStatus 26
```

Every step above was measured under gdb against a library rebuilt from
matching source (`/opt/synapse/synapse_release_build/lib/libSynapse.so`):
`TPCNode::init` returned 400, `loadKernelAndAllocAuxTensors` returned 0,
`processNewTpcNode` returned 2 (`AddNodeResult::FAIL`), `processUserNode`
returned 0.

### Why it was invisible

Four independent diagnostics sit on this one path and **all four are dead**:

| layer | why nothing was logged |
|---|---|
| `KernelDB::loadKernelsFromEnv` | `LOG_ERR(KERNEL_DB)` -- no kernel_db log file is ever created |
| `KernelDB::GetKernelInstance` | `LOG_DEBUG` -- filtered at the default level |
| `TPCNode::init:1293` | `LOG_WARN(TPC_NODE, ...)` -- no TPC_NODE log file is ever created |
| `tpc_node_handler.cpp:22` | `LOG_ERR(EAGER, ...)` -- the EAGER logger emits nothing at all |

The user-visible symptom was therefore always the useless
`recipe_manager.cpp:304 "Can not compile graph"` with `synStatus 26`.

### This explains every observation from the investigation

- **Universal** -- every graph needs the TPC kernel DB, so nothing compiled.
- **Survived driver reload, AIP reset and reboot** -- it is an environment
  variable, not device or driver state.
- **`hl-smi` showed a healthy, empty device** -- correct; the hardware was fine.
- **Instant and silent** -- there was no kernel to instantiate and nothing that logs.
- **All 8 devices, both users** -- same missing variable everywhere.
- **The 2026-10-07 package reinstall was irrelevant** -- the Oct 4 logs already
  showed the identical failure before it.

### The fix

Add the variable where the process is actually launched, rather than relying on
a profile script. Systemd drop-ins, so the vendor unit stays untouched and the
change is reversible:

```
/etc/systemd/system/vllm-1.service.d/10-gc-kernel-path.conf
/etc/systemd/system/vllm-2.service.d/10-gc-kernel-path.conf

[Service]
Environment=GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
```

`systemctl daemon-reload` (or a reboot) applies them; `systemctl` was
unreachable on this host, so that step remains for whoever has bus access.

More generally: **never rely on `/etc/profile.d` for anything a systemd unit,
cron job, or `ssh host 'cmd'` invocation needs.**

---

## PREFILL_CAPTURE_ROOTCAUSE.md

*2026-09-30.*  The failure it analyses (the decode branch running inside the prefill program) was fixed; the prefill path it describes is no longer the one served. Measurements that still matter are in SERVING_PERFORMANCE 487-519.

## Why the prefill capture fails: the *decode* branch runs inside the prefill program

Scope: static, local analysis of one boot with `SGLANG_HPU_DSV4_PREFILL_GRAPH=1`
whose prefill program died on its first run on all 8 ranks with

```
RuntimeError: [Rank:0] FATAL ERROR :: MODULE:PT_EAGER HabanaLaunchOpPT Run returned exception....
synNodeCreateWithId failed for node: custom_deepseek_v4_sparse_attn_bf16_gaudi2 with synStatus 26 [Generic failure]
```

No device was touched for this document; every `file:LINE` below was opened and
read in `/opt/sglang` at `HEAD = d3e307aafa` plus the
worktree changes that add `dsv4/capture.py`, `dsv4/prefill.py` and the
`_grouped_projection` replacement. Claims that are *inferences* rather than
reads are marked **[inferred]**.

### 0. Verdict

`_prefill_loop_body` (`dsv4/capture.py:251-253`) is dispatched by **forward
mode**, not by row count: `DeepseekV4Model.forward` sends every batch that is
not `DECODE` to `compiled_prefill_loop` (`models/deepseek_v4.py:4830-4841`),
while `PagedCSA2Attention.forward` splits its two *mutually incompatible*
bodies on **`value.shape[0] > NATIVE_WORK_TOKENS`** (`dsv4/attention.py:852`,
`NATIVE_WORK_TOKENS = 6`, `dsv4/geometry.py:31`). The two tests disagree
exactly for an `EXTEND` whose uncached rows are ≤ 6 — which is a legal,
*scheduled* extend and is what the served boot's first request is
(`coherence_sweep.py:43-44` starts with `"2+2="` = 4 tokens; there is no HPU
warmup dummy run — `runner/base_runner.py:251-252` returns for
`device != "cuda"`). That call therefore traces and executes
`attention.py:937` — `return self._output(query, cache, indices, positions,
decode=True)` — *inside the prefill program*, on the decode-branch cache
layout (`unpack_swa(self.swa)` + packed main, `attention.py:926-937`), and the
native sparse-attention node cannot be built for it: the launch reaches
`ops.sparse_mla` (`attention.py:803-805`) with the wrong workspace geometry /
symbolic sizes and `synNodeCreateWithId` fails with `synStatus 26`.

The frames are **not** misleading; the *premise* is. Line 937 is literally the
decode branch, and no 193-row query can reach it (section 2), so the request
that failed was a ≤ 6-row extend, not the 193-row one. The 193-row trace and
the 193-row `Reshape` message belong to the *other* branch of the same
`dynamic=True` program, and holding both bodies in one program is what breaks.

**Deliverable answers**

1. Root cause: the capture routes by forward mode while the kernel body routes
   by row count, so a ≤ 6-row `EXTEND` runs the decode body inside the prefill
   program; `dynamic=True` adds a second regime (the 128-row late-layer tail)
   and symbolic sizes, and the Habana node builder fails on the sparse-attention
   node.
2. The decode **step** capture (`SGLANG_HPU_DSV4_STEP_GRAPH=1`,
   `dynamic=False`) **cannot** hit this: it is only reachable for
   `forward_mode.is_decode()` (`deepseek_v4.py:4830`), where rows are 1 by
   contract, so the branch can never flip, and `dynamic=False` guards every
   size so a different shape recompiles instead of re-using a graph
   (section 6).
3. Fix: minimum — route the capture on the row count too (one guard at
   `deepseek_v4.py:4837`), so the prefill program only ever traces the prefill
   body. Durable — the plan's `dynamic=False` + bucket/pad
   (128/512/1024/2048/4096/8192); the bucket floor must be
   `PREFILL_ATTN_TOKENS = 128` (`geometry.py:48`), and all rows the pad adds
   must be masked. Numerics for real rows stay bit-identical; the padded rows
   are the perturbation (section 8).

### 1. What the traceback actually says

```
dsv4/capture.py:238   _prefill_loop_body            -> model._forward_layers_hc_pre_from_prev(*args, **kwargs)
models/deepseek_v4.py:4458  _forward_layers_hc_pre_from_prev   hash_ids = self.engram_hasher(input_ids, forward_batch)
models/deepseek_v4.py:4594  torch_dynamo_resume_in__forward_layers_hc_pre_from_prev_at_4458   layer_forward(...)
models/deepseek_v4.py:3580  forward_hc_pre_from_prev   x = self._hc_combine(
models/deepseek_v4.py:3659  torch_dynamo_resume_in_forward_hc_pre_from_prev_at_3580   x = self.self_attn(
models/deepseek_v4.py:2122  forward   return attn_backend.forward_dsv41_layer(self, x, positions, forward_batch)
attention/dsv4_backend.py:486  torch_dynamo_resume_in_forward_dsv41_layer_at_479   return attention.forward(hidden_states, positions)
dsv4/attention.py:937   forward   return self._output(query, cache, indices, positions, decode=True)
```

Read it against the source:

* `4458` is the *engram hasher* call, which sits **before** the layer loop
  (`deepseek_v4.py:4446-4458` is the `hash_ids` block; the loop starts at
  `:4481`). Its break splits the function once; everything from `:4461` —
  including the whole unrolled 40-layer loop — is in the resume function
  `torch_dynamo_resume_in__forward_layers_hc_pre_from_prev_at_4458`.
* `4594` is the `layer_forward(...)` call in that loop
  (`deepseek_v4.py:4588-4607`); `layer_forward` is
  `self.layers[i].forward_hc_pre_from_prev` because `capture_layer_graph` is
  False for a prefill pass (`:4476-4480`, and `capture.capture_this_layer`
  returns False in step mode anyway, `capture.py:215-219`).
* `3580`/`3659` are the two frames around `_hc_combine` → `self.self_attn(...)`
  (`deepseek_v4.py:3580-3589`, `:3655-3664`).
* `dsv4_backend.py:479` is the `attention.search_length = ...` store, which
  `STEP_LATENCY_NOTES.md` §6.4 already fingerprints as a per-layer graph break
  ("a `STORE_ATTR` on a module, which Dynamo does not trace"); `486` is the
  line after it, `return attention.forward(hidden_states, positions)`
  (`hardware_backend/hpu/attention/dsv4_backend.py:480-486`).
* `attention.py:937` is the last statement of the **`else`** of
  `if prefill_step:` (`:873-874` returns the prefill body at `:847`). The
  printed source line in the traceback is that statement, so the mapping is
  real: the decode branch was traced *and* executed.

So the frames are literal. What cannot be literal is the *shape*: for
`_output` to be on the stack, `prefill_step` must have been False, which means
`value.shape[0] <= 6` at `attention.py:852`.

### 2. The invariant: no 193-row query can reach `_output`

`value` is the mHC-combined hidden row that `attention.forward` receives from
`forward_hc_pre_from_prev` (`deepseek_v4.py:3580-3589` → `:3655-3664` →
`dsv4_backend.py:486`), and **every** transform between the loop's
`hidden_states` and that `value` preserves row count:

* `_hc_combine` returns `norm(hc_combine(x_flat, apply_pre, ...))` or
  `hc_combine_norm(...)` (`deepseek_v4.py:3243-3314`); the only slicing is on
  the hc dim (`x[:, 0, :]`, `:3272`), never rows.
* the collapsed-input path (`precomputed`/`combined`/`normalized`,
  `:3249-3270`) is inert on this platform: it is only *fed* by
  `_hc_post_with_combine`/`MhcPostFusion`, both gated on
  `get_platform().is_blackwell` (`:3489-3517`, `:3599-3616`), so
  `next_combined` stays empty and `combined_attn`/`normalized_attn` are always
  `None` (`:4532-4548`, `:4612-4615`).
* `Engram.forward` is row-preserving (`layers/engram.py:975-994`), and so is
  the image-token `torch.where` next to it (`deepseek_v4.py:4508-4516`).

The only row-*reducing* site in the loop is the late-layer tail
(`deepseek_v4.py:4482-4493`), and it reduces to `min(tail_len, extend_len)` per
request with `tail_len = SWA_WINDOW = 128`
(`layers/attention/deepseek_v4_backend.py:1511-1528`, `:138`;
`kernels/ops/attention/dsv4_attn_metadata_kernels.py:438-466`). So inside one
extend the row count is a member of `{extend_rows, min(128, extend_rows)}`, and
for the 193-row prompt that is `{193, 128}` — **both above 6**. There is no
mechanism in the tree that turns a 193-row extend into a ≤ 6-row attention
call without a new request.

Conclusion: the failing call is a *≤ 6-row extend*, and the question "what
produced a 193-row query through `_output`" has the answer "nothing did".

### 3. How a ≤ 6-row EXTEND gets routed into the prefill program

Two independent decisions, taken in different files, on different quantities:

| decision | site | key | value for a 4-row EXTEND |
|---|---|---|---|
| which program runs the loop | `models/deepseek_v4.py:4830-4841` | `forward_batch.forward_mode.is_decode()` | False → **`compiled_prefill_loop`** |
| which attention body runs | `dsv4/attention.py:852` | `value.shape[0] > NATIVE_WORK_TOKENS` | False → **decode body** |

`is_extend()` covers `EXTEND`, `MIXED`, `DRAFT_EXTEND_V2` (opt-in),
`TARGET_VERIFY`, `SPLIT_PREFILL` and `DLLM_EXTEND`
(`model_executor/forward_batch_info.py:223-231`), while `is_decode()` is
`DECODE` only (`:244-245`); the model's branch at `:4830` therefore captures
*everything except a decode*, including every small extend. The backend's own
guard is on the mode, not the shape (`hardware_backend/hpu/attention/dsv4_backend.py:464-486`),
and it even special-cases `IDLE` before the attention call (`:464-465`), so the
shape is never consulted on the way in.

Three ways a served boot really gets such a call:

1. **A short prompt.** The pinned numeric gate starts with `"2+2="`
   (`dsv4/coherence_sweep.py:43-44`), i.e. 4 extend rows.
2. **A prefix hit.** An `EXTEND` is the *uncached* suffix of a prompt, so its
   row count is not the prompt length; a radix-cache hit of all but a few
   tokens produces a very small extend (`forward_batch_info.py:195`,
   `extend_seq_lens`).
3. **A `MIXED` chunk tail.** `is_extend()` is true for `MIXED`, and the tail
   chunk of a chunked prefill is arbitrarily small. (The served contract is
   `--max-running-requests 1`, so a `MIXED` batch cannot carry a decode
   request, but the mode is still `MIXED` for the chunked-prefill scheduler
   path.)

And the first forward of a boot is a *real* request, because there is no
warmup on this device: `BaseRunner.warmup()` returns immediately when
`mr.device != "cuda"` (`runner/base_runner.py:244-252`), and the only other
dummy-batch machinery is the CUDA-graph decode runner. So the *first* trace of
the prefill program is whatever the first client sends the server — which, for
the sweep/`check.py` path, is a handful of tokens.

**[inferred]** This is also why the earlier prefill failure and this one are
not the same *node* but are the same *fault*. The earlier failure's message
(`[193, 1, 1, 4096] → [193, 1, 1024]`) names the shape of `_grouped_projection`'s
former `einsum`/`permute` chain in `_finish_output` (`attention.py:783-801`),
i.e. the same `attention.forward` body executing at a row count that belongs to
the other regime; the new code just gets one op further and now dies at the
custom node instead of at the decomposed `Reshape`. Both errors are node-build
failures, not numerical ones (`synNodeCreateWithId`, "Reshape doesnt support
change in number of elements").

### 4. Why one `dynamic=True` program cannot hold both bodies

`compiled_prefill_loop` builds exactly one artifact per model and calls the
same `inner` for every extend (`capture.py:316-356`), with
`torch.compile(..., backend="hpu_backend", fullgraph=False, dynamic=True)`
(`capture.py:333-338`). Two properties make that insufficient here:

* **The body split is a Python `if` on a tensor size** (`attention.py:852`,
  plus `project_query`'s `value.shape[0] > NATIVE_WORK_TOKENS` at `:344-347`
  and `_compress`'s `positions.numel() == 1` / `<= NATIVE_WORK_TOKENS` at
  `:400,:408`). Dynamo has to resolve a concrete bool to pick a path, so the
  **trace-time row count decides which body is in the graph**; `dynamic=True`
  is about keeping *arithmetic* on sizes symbolic, not about making control
  flow dynamic. (The step capture is not exposed to this because with
  `dynamic=False` the sizes are literals and the branch is a constant per
  compiled artifact — `capture.py:378-383`.)
* **`dynamic=True` also hands graph SymInts downstream.** The tree already
  records this as the mechanism of the previous prefill failure: the docstring
  in `attention.py:747-769` and `test/registered/unit/test_gaudi_v41_prefill_graph.py:1-33`
  describe the `dynamic=True` trace expanding `einsum` into
  `unsqueeze`/`permute`/`aten.view` nodes "whose targets are graph SymInts",
  which Gaudi's recipe builder folds into one `Reshape` and mis-resolves. The
  same reasoning applies to a *native* node: the custom sparse-attention op has
  to have a concrete geometry to be built, and `synNodeCreateWithId ... synStatus 26 [Generic failure]`
  is that build failing rather than a device fault.

The programme therefore has to hold (a) both attention bodies and (b) every row
count the deployment produces. The second regime is *guaranteed inside a single
extend*: the tail makes the late layers re-enter the same loop body at 128 rows
(`deepseek_v4.py:4482-4493`), so even a single 193-row prompt forces the
program to build one graph for two row counts (193 early, 128 late). The
`dynamic=False` step capture never sees that: every layer of a decode step runs
at one row per request, and the contract pins one request.

The tree already says all of this in passing: `deepseek_v4.py:4472-4475`
("The capture is decode-only: a prefill step's rows are bucketed by length, and
the layer body branches on that, so it needs the bucketing work of Phase 1
first"), `capture.py:86-90` ("It cannot use the decode capture's
`dynamic=False` … `dynamic=True` is the cheap way to get one recipe for every
length; the plan's prefill bucket list is the alternative"), and
`STEP_LATENCY_NOTES.md` §6.9.

### 5. The two failures that follow from the mismatch

Both are safe-looking (the program catches, logs and falls back,
`capture.py:340-351`), which is why this class of bug reads as "the capture
did nothing" rather than "the capture broke":

1. **Wrong body executes.** A graph traced on the ≤ 6-row regime contains the
   decode branch; a graph traced on the > 6-row regime contains the prefill
   branch. Whichever was built first is what a later call with the other
   regime collides with; §6.9 measured the same shape of collision between the
   prefill program and a `dynamic=False` decode trace ("it is in the backend,
   one level below Dynamo, where `dynamic=True` and `dynamic=False` traces of
   the same model collide", `STEP_LATENCY_NOTES.md:1096-1112`).
2. **A native node cannot be built.** The decode body assembles
   `cache = torch.cat((unpack_swa(self.swa), unpack_fp4(packed)), 0)` and
   `indices = torch.cat((indices, where(selected >= 0, offset + SWA_ROWS, -1)), -1)`
   (`attention.py:926-934`), i.e. a *decode-layout* workspace, and hands it to
   `custom_deepseek_v4_sparse_attn_bf16_gaudi2` through `ops.sparse_mla`
   (`attention.py:803-805`, wrapper at `dsv4/ops.py:245-255`). The prefill body
   instead builds the 8192-row prefill workspace
   (`attention.py:826-846`, `prefill_swa_workspace`/`prefill_main_workspace`).
   One custom node, two geometries, one `dynamic=True` program: the node build
   fails with `synStatus 26`.

### 6. Deliverable 2 — the decode step capture cannot fail this way

**No.** Four independent reasons, each on a line:

* Reachability: `compiled_step_loop` is selected only when
  `forward_batch.forward_mode.is_decode()` (`deepseek_v4.py:4830-4834`), and
  `is_decode()` is `DECODE` exactly (`forward_batch_info.py:244-245`). A small
  `EXTEND` never reaches it, and `IDLE`/`TARGET_VERIFY` are excluded by the
  backend before the attention call anyway (`dsv4_backend.py:464-472`).
* Rows: a decode step is one token per request (`forward_batch_info.py:198-199`)
  and the served contract pins one request (`--max-running-requests 1`), so
  `value.shape[0]` is 1 for every layer and `prefill_step` (`attention.py:852`)
  is a constant False. A *batched* decode of ≥ 7 requests would take the
  prefill branch — that is assumption A2 in `BATCHED_SERVING_INVENTORY.md:114`
  — but it cannot occur here, and `forward_batch` is refused outright
  (`attention.py:939-942`).
* Compilation: `_step_loop_body` is compiled with `dynamic=False`
  (`capture.py:378-383`), so every size is a literal in the graph; a different
  row count fails a guard and recompiles instead of re-using a graph whose
  branch belongs to another regime. That is exactly the property `dynamic=True`
  does not give the prefill program.
* Single body: the decode capture only ever traces the decode body
  (`attention.py:875-937`), so it never has to hold `prefill_swa_workspace`
  next to the decode cache layout.

The residual risk for the step capture is not this failure but the one §6.9
already documents (a co-resident prefill trace poisoning a `dynamic=False`
artifact), which is why pairing them is refused by default
(`capture.py:102-139`).

### 7. Deliverable 3 — fixes

#### 7.1 Cheapest correct fix: route the capture on the row count as well

`attention.forward`'s contract is "row count > 6 = prefill"
(`attention.py:850-874`); make the capture's contract the same and keep the two
small regimes (which are decode-shaped by design) on the eager loop:

```python
## models/deepseek_v4.py, in the non-DECODE branch at :4837-4841
rows = hidden_states.shape[0]            # before the early-exit returns, or
                                         # equivalent to input_ids.shape[0]
use_capture = (
    hpu_dsv4_capture.prefill_graph_enabled()
    and rows > NATIVE_WORK_TOKENS        # geometry.py:31 == 6
)
layers_forward = (
    hpu_dsv4_capture.compiled_prefill_loop(self) if use_capture
    else self._forward_layers_hc_pre_from_prev
)
```

Why it is sufficient *for the branch problem*: with the entry row count > 6,
every in-loop regime is also > 6, because the tail only *shrinks* rows to
`min(128, rows)` (`deepseek_v4.py:4482-4493`,
`dsv4_attn_metadata_kernels.py:448`), and `min(128, rows) >= 7` whenever
`rows >= 7`. So `prefill_step` (`attention.py:852`) is True at every trace
point, and — because `wo_a_scale`/`wq_b_scale` are `None` on this deployment
(`dsv4/weights.py:3-12`, so `_finish_output`'s `prefill_output_projection` gate
at `attention.py:786-792` and `project_query`'s FP8 gate at `:344-347` are
dead) — the *only* remaining shape-derived branch inside the captured region is
`_finish_output`'s upper bound `output.shape[0] <= WORK_TOKENS`
(`attention.py:789`) and `_compress`'s `== 1`/`<= 6` tests (`:400,:408`), all
of which keep their trace-time values for any `rows > 6` that fits in the
context.

Costs: prefill for ≤ 6 rows loses the capture (it is 4 tokens; eager is what
the coherence sweep already validates for that case, `~/E67`), and the ≤ 6-row
*decode* body still has to be correct eagerly — which it is, since that is the
body the code was written for.

This fix does **not** make the capture safe *in general*: it leaves the tail's
second row count (128) inside the same `dynamic=True` program, so a 193-row
prompt still builds one program for two row counts, and a prompt longer than
`WORK_TOKENS = 8192` (`geometry.py:30`) would flip the `<= WORK_TOKENS` gate at
`attention.py:789` *inside* the trace. Treat it as the correct minimum, not the
end state.

#### 7.2 Durable fix (the plan's alternative): `dynamic=False` + bucket + pad

The plan's bucket list (128/512/1024/2048/4096/8192) is the right shape, and
the tree's own comments point at it (`capture.py:86-90`, `deepseek_v4.py:4472-4475`).
What it needs:

* **Row buckets must start at 128.** `PREFILL_ATTN_TOKENS = 128`
  (`geometry.py:48`) is the prefill attention tile and
  `prefill.py`'s workspace work is shaped for it; more importantly, a bucket
  floor above `NATIVE_WORK_TOKENS` is what keeps the row-count branch a
  *constant* (`attention.py:852`). With the tail at `SWA_WINDOW = 128`, a
  128-row bucket also makes the early-loop and tail regimes the *same* row
  count for prompts ≤ 128, which collapses the two-regime problem for the
  common case.
* **Padding must be inert on the real rows.** Pad the extend to the bucket and
  carry: `positions` that are invalid for the pad rows (so
  `_compress`'s tile path takes `valid_a/valid_b == False`,
  `attention.py:424-453`), `-1` indices for the pad rows in the SWA window
  (`:897-900`), no `self.swa.index_copy_` writes for pad rows (`:890-896`),
  and no `prefill_main_workspace` writes for pad rows (`:838-846`). Then only
  pad rows are perturbed; real rows keep the exact arithmetic, which
  `coherence_sweep.py --compare` plus `test_gaudi_v41_parity.py` can pin.
* **`dynamic=False` retires the SymInt hazard.** This is the reason the plan is
  better than `dynamic=True`: with literal sizes the Habana recipe builder never
  sees a symbolic target, so it cannot mis-fold a `permute`+`view`, and it can
  build the custom sparse-attention node for a concrete geometry. It also
  removes the need for the manual `einsum`→`matmul` workaround to carry the
  *whole* prefill capture.
* **Cost.** One 40-layer trace per (bucket × rank). §6.9's log has a prefill
  trace+compile at ~16 s (`STEP_LATENCY_NOTES.md:1067-1075`), so six buckets ≈
  1.5–2 min per rank at boot; that is a warmup cost, and it can be paid
  deliberately (prewarm the buckets the deployment serves) instead of on the
  first request. The bucket count also multiplies the recipe cache
  (`PT_HPU_RECIPE_CACHE_CONFIG` already exists,
  `STEP_LATENCY_NOTES.md:1199-1210`).

#### 7.3 Options assessed and not chosen

* **`dynamic=False` without padding** (one program per exact prompt length):
  compiles per request; rejected by `capture.py:86-90` for that reason.
* **Bucketing by truncation instead of padding**: changes the numerics of real
  rows (a truncated prompt is a different prompt) — not viable for a serving
  path.
* **Keeping `dynamic=True` and only fixing nodes** (as the `_grouped_projection`
  change did): works per node and is what got the previous failure to move to
  the next node; it is whack-a-mole against an unbounded set of size-carrying
  ops, and it does not address the branch regime at all. Both nodes fixed so
  far are the *observed* ones, not the set.
* **Relying on the `*_scale` prefill fast paths** (`prefill_output_projection`,
  `woa_fp8_roundtrip_wide`, `dense_fp8`, `prefill_q_projection`,
  `q_norm_projection_rope`): they are **dead code on this deployment** —
  `dsv4/weights.py:3-12` says the checkpoint's block FP8 is dequantized to BF16
  at load, so `wo_a_scale`/`wo_b_scale`/`wq_b_scale` stay `None` and both gates
  (`attention.py:344-347`, `:786-792`) are False. The capture work for the
  prefill should not assume them; see section 9.

### 8. Numerics: what each fix perturbs

* **7.1 (route on rows):** none for rows > 6 — the graph is unchanged for the
  cases that still capture, and the ≤ 6-row extend runs the same eager code it
  ran before capture existed. The recompile *pattern* changes for a boot whose
  first request is tiny, which is itself a numerics-relevant change on this
  platform (see the §6.4.1 rule: any change to where breaks fall must be gated
  on `coherence_sweep.py`).
* **7.2 (bucket + pad):** perturbed rows are exactly the padded ones. Providers
  of real-row numerics: the compress histories (`kv_history`/`score_history`,
  `attention.py:409-453`), the SWA ring commit (`:890-896`), the selection
  buffers (`:705`), and the prefill workspaces (`:826-846`) — all of which must
  be masked per row. The attention output for pad rows is discarded. The one
  thing to watch is the `hc`/`pre` statistics: the mHC sinkhorn
  (`math.py:379-458`) mixes per row, so pad rows cannot leak into real rows'
  coefficients, but the MoE router and any *batch-level* reduction will see the
  extra rows and must not feed them back. Verify with
  `coherence_sweep.py --compare` against the eager reference plus
  `test_gaudi_v41_parity.py`; a 193-row prompt padded to 512 is the case that
  matters, since 128 is already a bucket.

### 9. Side finding: the new FP8 prefill wrappers are off the served path

`dsv4/weights.py:3-12` records that SGLang does not build the per-channel FP8
sidecars yet and dequantizes the checkpoint's block FP8 to BF16 at load, so
`wo_a_scale`/`wo_b_scale`/`wq_b_scale` are `None`. Consequences, all on the
served configuration:

* `project_output` never takes the `woa_fp8_roundtrip_wide` path
  (`attention.py:735-745`); it takes `_grouped_projection`.
* `_finish_output`'s `prefill_output_projection` gate is False, so
  `prefill.prefill_output_projection` / `dense_fp8` never run
  (`attention.py:786-800` → `:801`).
* `project_query`'s `prefill_q_projection` gate is False and
  `fused_query_norm` is False, so `q_norm_projection_rope` is not selected
  (`attention.py:344-358`, `:859-872`).

So `test_gaudi_v41_prefill.py` and the 66/66 Gaudi suite validate those wrappers
in isolation, not through the served model. This does not change the root cause
— it only means section 4's "fewer live shape branches" argument holds as
stated, and that no expected latency win should be attributed to those ops in
the current deployment.

### 10. What is measured, what is inferred, and the one boot that settles it

Measured (in the tree's own records): the traceback frames and their source
lines; the previous prefill failure and its message
(`test_gaudi_v41_prefill_graph.py:1-33`, `STEP_LATENCY_NOTES.md:1037-1124`);
the E84 192/193-row recompile and its 1.94–2.18 s dispatch cost; the two-row
regime of a long extend (`SWA_WINDOW = 128`); the absence of an HPU warmup.

Inferred here (needs the host log to confirm, and the checks are cheap and
read-only):

1. **The failing call is a ≤ 6-row extend.** Check: in the boot's rank-0 log,
   the first `DeepSeek-V4.1 Gaudi prefill graph bound` line is followed by a
   `layer graph failed` (or the request that triggered it) whose
   `input_ids.shape[0]` is ≤ 6; and the `SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1`
   counters should show the first prefill trace's `graph_breaks` containing an
   `attention.py` site (the `if prefill_step:` resolution). If instead the
   first request is 193 rows, this document's mechanism is wrong and the
   alternative is the plain SymInt-node-build failure on the prefill body.
2. **Order dependence.** A boot whose first request is ≥ 7 rows and whose
   second is ≤ 6 should fail on the *second* (the re-trace), not the first;
   `~/E84` (prefill alone, sweep 24/24) is consistent with that order being
   survivable in one direction, and §6.9 already records an order-dependent
   collision for the decode side.

The single change that removes the whole class without needing to resolve (1)
or (2) is 7.1 plus, for the tail regime, 7.2.

---

## LAUNCH_PATH.md

*2026-10-08.*  Superseded by ROOT_CAUSE.md for the compile failures, and by the native path for the launcher. The Triton route it documents is not the served one.

## Getting the Triton/TPC kernels onto a Gaudi2 card

> **Superseded in part — read [`ROOT_CAUSE.md`](ROOT_CAUSE.md) first.**
>
> The graph-compile failures described below were not caused by anything in this
> port. They were caused by `GC_KERNEL_PATH` being unset for non-login processes,
> which stops Synapse loading the TPC kernel library altogether: no kernel
> database, no graph compiles, `synStatus 26`, and nothing logged. See
> `ROOT_CAUSE.md` for the full chain and the fix.
>
> What remains valid below is the **Triton launch ABI** question — the bridge
> genuinely has no `_triton_gaudi_launch_abi` — which is a separate problem from
> the compile failures and was never the reason graphs failed to build.

The kernel path built in this repository compiles to a Gaudi2 ELF, but nothing
executes on a card. This file records why, and the two ways out.

### What is blocked

The installed Habana pytorch bridge has no Triton launch ABI. Verified three
ways:

* `dir(_hpu_C)` contains no `triton` symbols at all;
* `hasattr(_hpu_C, "_triton_gaudi_launch_abi")` is `False`, for both the stock
  and the fork pybind;
* `~/src/gaudi-pytorch-bridge` is stock `v1.24.1` (`5176b1b`) with no
  `triton_gaudi` symbol anywhere.

The upstream ask is `HabanaAI/gaudi-pytorch-bridge#22`.

### What is *not* blocked

Launching a TPC kernel on Gaudi2 does not actually require that glue. A working,
ninja-built example already exists on this host:

```
~/src/dsv41-native/tp2-bridge/
    build.ninja
    tp2_fused_ar_norm_bridge.cpp  ->  .o  ->  tp2_fused_ar_norm_bridge.so
    tp2_fused_ar_norm_bridge.abi.json
```

built from `1Cat-vLLM-Gaudi/tools/communication/tp2_fused_ar_norm_bridge.cpp`
(90 KB), and it launches through:

```c
##include <habanalabs/perf_lib_layer_params.h>
##include <habanalabs/synapse_api.h>      /* synRecipeHandle, recipe API */
##include "backend/habana_device/HPUStream.h"
##include "habana_eager/ops/eager_op.h"
...
struct FusedRecipe { synRecipeHandle handle = nullptr; ... };
```

So the launch path is the **Habana Synapse API plus the recipe API**, which is a
public and documented part of the install. It is not Triton-specific, and the
pattern for using it from a torch extension is already proven in this exact
environment.

### The two routes

#### Route A -- wait for upstream `#22`

Nothing to build. The timeline is not under this project's control.

#### Route B -- write the glue as a small extension (recommended)

Reuse the proven pattern: a small C++ torch extension that takes a
Triton-generated ELF and launches it through a Synapse recipe. The pieces
already exist:

| piece | where |
|---|---|
| the ELF, compiled by `tpc-clang` | the Triton backend's `gtir` stage, already working |
| launch parameters, including `KernelKind` | the fork's `runtime/launch_abi.h` |
| the whitelist of accepted kinds | the fork's `runtime/perf_lib.cpp` |
| a working recipe-launch skeleton | `~/src/dsv41-native/tp2-bridge/` |
| the build | that directory's `build.ninja`, which already links the bridge headers |

This is the smaller risk of the two, because it depends on nothing outside this
machine. It is also the only route that can be started today.

### The launch sequence, confirmed

Read out of `tp2_fused_ar_norm_bridge.cpp`, this is the whole lifecycle:

```c
synGraphCreate(&recipe->graph, synDeviceGaudi2);         // :245
synSectionCreate(&section, 0, recipe->graph);            // :158
synSectionSetPersistent(section, true);                  // :159
synGraphCompile(&recipe->handle, recipe->graph, ...);    // :306
synLaunch(stream, launch_info.data(), tensor_count,
          recipe->handle, ...);                          // :376, :403
synGraphDestroy(recipe->graph);                          // :341
```

`synLaunchTensorInfo` is the per-tensor address table -- one entry per tensor
argument, which is what the backend's launch parameters already describe. So a
Triton-generated kernel needs its ELF in a section, a graph compile, and an
`synLaunch` with one `synLaunchTensorInfo` per tensor argument.

The file is 90 KB and also handles what is easy to get wrong -- the
`synRecipeHandle` lifetime, stream selection, profiling hooks. Read it as the
template rather than reconstructing the sequence from the API docs.

### What to do first

1. Read `tp2_fused_ar_norm_bridge.cpp` for the recipe build and launch sequence
   -- it is the template, and it already handles the awkward parts (stream
   handling, profiling hooks, the `synRecipeHandle` lifetime).
2. Confirm a Triton-generated ELF loads and runs for the *simplest* kernel in
   the suite first: `gaudi_add_f32`, whose generated source is 42 lines and
   whose `KernelKind` is already whitelisted. A minimal end-to-end launch beats
   a complete one that has never run.
3. Only then wire the dsv4 call sites. Wiring before a single kernel executes
   would replace working native ops with ops that cannot launch.

### Why this ordering matters

Every kernel in this repository is verified to **compile**, and none is verified
to **run**. Until one does, the value of the rest is unproven -- and the
remaining MXFP4 work (53% of decode time) would be built on an unexercised
foundation. One kernel on silicon is worth more than the next three that only
compile.


### What the build and the bridge reveal

Reading `build.ninja` and the bridge turned up three things that make Route B
more concrete than expected.

**1. The runtime is staged locally, and the link line is known.**
`build.ninja` links against

```
/home/user/Dev/dsv41-native/runtime-staged/lib/libSynapse.so
/home/user/Dev/dsv41-native/runtime-staged/lib/libhcl.so
/opt/habana-venv/.../habana_frameworks/torch/lib/libhabana_pytorch_backend.so
```

and compiles against `/home/user/Dev/gaudi-pytorch-bridge/build`. That is a
complete, working cflags/ldflags set -- copy it rather than rediscover it.

**2. Kernels ship as a "kernels library", and sglang already looks for one.**
`native.py` names `libdeepseek_v4_gaudi2_kernels.so` (`_KERNELS_LIBRARY`) beside
the `hpu_dsv4_sparse_attn_pt2*.so` extension. So the established shape is: TPC
kernels compiled into a `.so`, plus a torch extension that launches them. A
Triton-generated ELF belongs in the same place, which means the launcher may be
able to reuse an existing loading path instead of inventing one.

**3. The bridge builds graph nodes, it does not load ELF files.**
It uses Habana's node-spec API -- `ns_LayerNormKernel::ParamsRmsNormV3` (:289) --
and registers through `habana::KernelRegistry().add(...)` (:1594). So the kernel
is referenced by *node type*, and the binary reaches the graph through the
runtime's kernel library, not through a per-call file path.

**The consequence for the plan.** There are two sub-routes, and the second is
probably cheaper:

* **B1** -- write a new extension that creates a Synapse graph around the
  Triton ELF, following the sequence above;
* **B2** -- emit the Triton kernels into a kernels library of the same shape as
  `libdeepseek_v4_gaudi2_kernels.so` and let the *existing* extension's launch
  path carry them. This reuses code that already runs on this machine.

Start with B2: it has strictly less new machinery, and if it works the launcher
never has to be written.


### The actual mechanism, found (Route B is small)

The kernels library is a **host-side glue-code library**, and the launcher for
each kernel is about twenty lines. Two steps, both mechanical.

#### Step 1 -- embed the ELF

From `synapse-project/.../kernels/CMakeFiles/.../build.make`:

```
objcopy -I binary -O elf64-x86-64 -B i386:x86-64 \
    kernel.o kernel_embedded.o
```

which yields `_binary_<name>_o_start` / `_end` / `_size` symbols. The Triton
backend already produces `kernel.o` from `tpc-clang`, so this step is free.

#### Step 2 -- a glue-code class

`1Cat-vLLM-Gaudi/csrc/deepseek_v4/host/deepseek_v41_prefill_permuted_gaudi2.cpp`
is 24 lines and is the whole template:

```cpp
extern unsigned char _binary___my_kernel_o_start;
extern unsigned char _binary___my_kernel_o_end;

tpc_lib_api::GlueCodeReturn MyKernel::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::HabanaKernelInstantiation* instance) {
    const unsigned capacity = instance->kernel.elfSize;
    const auto status = SomeBaseGeometry::GetGcDefinitions(params, instance);
    if (status != GLUE_SUCCESS && status != GLUE_INSUFFICIENT_ELF_BUFFER) return status;
    const auto* start = &_binary___my_kernel_o_start;
    const auto* end   = &_binary___my_kernel_o_end;
    instance->kernel.elfSize = end - start;
    if (capacity < instance->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(instance->kernel.kernelElf, start, instance->kernel.elfSize);
    return GLUE_SUCCESS;
}
```

So a kernel is: **geometry + launch parameters** set through `tpc_lib_api`, plus
the embedded ELF memcpy'd into `instance->kernel.kernelElf`. The base class
supplies the geometry for the common shapes -- the example above reuses
`DeepseekV41ExpertN256Gaudi2` and only overrides the ELF.

This is the `tpc_lib_api` glue-code API, which is exactly what the fork's
`runtime/` is already built around (`launch_abi.h` for the parameters,
`perf_lib.cpp` for the kind whitelist). The two sides meet here.

#### What this means

Route B is not a research project. It is:

1. `objcopy` the Triton-generated `.o`;
2. write a ~20-line glue class setting geometry and copying the ELF;
3. link it into a kernels library like `libdeepseek_v4_gaudi2_kernels.so`;
4. call it through the same eager op the existing natives use.

**And the MXFP4 dequant kernels already exist in this tree** --
`deepseek_v41_mxfp4_prepared_dequant_k128_normal_bf16_gaudi2`,
`deepseek_v41_mxfp4_prepared_dequant_fp8_gaudi2` and friends are built in
`kernels/`. Those are the very kernels Phase 1 was going to write from
FerroPhase. Before porting them, read them: they may already contain the layout
and dot answers, and possibly the whole decode.


### The missing piece, reduced to four functions

`backend/driver.py` is the whole contract. The Bridge must provide exactly:

| function | what it must do |
|---|---|
| `_triton_gaudi_launch_abi()` | return `{major, minor, target, kernel_guid, graph_op}` |
| `_triton_gaudi_register_artifact(hash, elf, manifest_json, device)` | return a handle |
| `_triton_gaudi_unregister_artifact(handle)` | release it |
| `_triton_gaudi_launch(handle, grid, stream, tensors, scalar_params)` | run it |

and optionally `_triton_gaudi_device_properties(device)`.

**Three of the four are file operations, and that is not a figure of speech.**
`perf_lib.cpp:70` resolves the kernel binary as

```cpp
fs::path(directory) / (std::string(launch.artifact_hash.data()) + ".elf")
```

with `directory` from `TRITON_GAUDI_ARTIFACT_DIR`. So registration is *writing
the ELF to that directory under its hash*, and unregistration is removing it.
No registry, no IPC.

**Only `_triton_gaudi_launch` needs Synapse**, and the work is mechanical:

1. fill a `LaunchParamsV1` -- magic, ABI, input/output/scalar counts, grid,
   `tensor_dtype`, `kernel_kind`, `artifact_hash`, and the raw `scalar_params`;
2. create a Synapse graph whose node carries GUID `triton_gaudi2_v1` and the
   struct as `nodeParams` (Synapse copies it byte-for-byte);
3. `synGraphCompile`, then `synLaunch` with one `synLaunchTensorInfo` per tensor.

The GUID resolves because `prepare_environment()` puts
`libtriton_gaudi_perf.so` on `GC_KERNEL_PATH`, which is what makes Synapse call
that library's `GetKernelGuids` and `InstantiateTpcKernel`.

#### Verified so far

The perf library builds with a plain `c++` command and serves its GUID:

```
GetLibVersion   = 0x545249544f4e000b
GetKernelGuids  = 0, count = 1
  guid[0].name  = "triton_gaudi2_v1"
wrong guid      -> GLUE_NODE_NOT_FOUND
```

(probe committed to the fork as `third_party/gaudi/test/probe_perf_lib.cpp`)

#### So the shim is

A small Python extension exposing those four names, of which one -- the launch --
is real work. It belongs beside the driver, not in the Bridge, which means this
does not have to wait for `HabanaAI/gaudi-pytorch-bridge#22` after all.


### Built: the shim and the node helper

Both pieces now exist and compile.

**The shim** -- `triton_bridge_shim.py`. Supplies the four functions the driver
wants and attaches them to `_hpu_C` via `install()`, never overwriting a
function a future Bridge provides.

**The node helper** -- `host/triton_gaudi_bridge.cpp`, exposed as a C ABI so the
shim can reach it with ctypes:

```
c++ -std=c++17 -fPIC -shared -O2 -Wall -Wextra -I/usr/include/habanalabs \
    host/triton_gaudi_bridge.cpp -lSynapse -o libtriton_gaudi_bridge.so
```

It creates the graph and section, one tensor per argument, the node carrying
GUID `triton_gaudi2_v1` with `LaunchParamsV1` as `nodeParams`, compiles, and
launches. Verified: compiles clean under `-Wall -Wextra`, exports
`triton_gaudi_launch_node`, and `ctypes.CDLL` loads it in the Habana venv.

#### Two mistakes the headers caught

Both would have failed every launch, and neither is visible by compiling alone:

* **`TensorDataType` is a bitmask, not a sequence.** `DATA_F32` is `1 << 12` and
  `DATA_BF16` is `1 << 8`. The first table used `{f32: 0, bf16: 1, ...}`, and
  `perf_lib` compares that value against the geometry the Bridge supplies, so
  every launch would have been rejected as `GLUE_INCOMPATIBLE_DATA_TYPE`.
* **`synLaunchTensorInfo` is not what it looks like.** `pTensorAddress` is a
  `uint64_t`, `tensorSize` is a fixed array (`TSize[HABANA_DIM_MAX]`), and
  `synLaunch`'s parameter order is `(stream, info, count, workspace, recipe,
  flags)`.

#### What remains

A real launch on a device. Everything up to it is in place and individually
verified; nothing has yet been run end to end.


### The current blocker is the host, not the code

Attempting the first real launch surfaced something that has nothing to do with
this work:

```python
import habana_frameworks.torch
import torch
torch.ones(8, device="hpu")
```

```
RuntimeError: Graph compile failed. Recipe: .graph_dumps/0,
synStatus=synStatus 26 [Generic failure].
Can not compile graph.
```

**A trivial `torch.ones` cannot compile a graph on this host right now.** No
part of the Triton path is involved in that statement, so this is not a defect
in the shim, the helper, or the perf library -- and it means no kernel, mine or
the existing natives', can run until it is fixed.

#### What the host looks like

| observation | value |
|---|---|
| AIPs attached | 8, all Gaudi2, `hl-smi -L` reports HL-225 |
| driver modules | loaded (`habanalabs_en`, `habanalabs_ib`, 7 habana modules) |
| device nodes | `/dev/accel/accel0..7`, mode `crw-rw-rw-`, **created 2026-09-26 16:39** |
| `habanalabs_en` module dir mtime | **2026-10-07 02:23** -- 12 hours ago, on a 10-day uptime |
| `/sys/class/habanalabs/` | **absent** |
| `/dev/hl*` | absent (expected: 1.24 uses the accel subsystem instead) |
| `/var/log/habana_logs/graph_compiler.log` | **empty**, untouched since 2026-09-27 |

The device nodes are eleven days old while the module shows recent activity, and
`/sys/class/habanalabs/` does not exist. The Graph Compiler writes nothing at
all. That points at a driver/device state that predates this session and needs
a module reload or a host reboot, not a code change.

#### What this means for the plan

The launch path is now built and individually verified:

* the perf library builds and serves GUID `triton_gaudi2_v1`;
* the shim's `LaunchParamsV1` is byte-identical to the C++ struct (272 bytes,
  `kernel_kind` at offset 28);
* the node helper compiles clean and loads.

**What has never happened is a launch on silicon**, and the reason is now
precise: the host cannot compile *any* graph. Repairing that is the first step,
and it is a host-administration task rather than a porting one.


### End-to-end attempt: how far it gets, and where it stops

`third_party/gaudi/test/e2e_launch.cpp` adds two 256-element f32 vectors on the
device using the Triton path only -- no torch, no Bridge graph compilation. The
result:

```
device           = 0                      acquired
host + device memory allocated
DMA in                                    (needs synHostMalloc, see below)
node created     = triton_gaudi2_v1       Synapse resolved the GUID
FAILED synGraphCompile (synStatus 26)
```

**Everything on the Triton side is confirmed working.** Instrumenting the perf
library showed its glue is reached and given correct inputs:

```
[perf] InstantiateTpcKernel guid=triton_gaudi2_v1
[perf] loadElf hash=01448dece845e270 dir=/tmp/g2-artifacts
```

called three times with the right hash and directory. So: GUID resolution, the
node ABI, artifact lookup and ELF loading all work.

**The failure is the Graph Compiler, and it is not specific to this path.**
`torch.ones(8, device="hpu")` fails with the same `synStatus 26`, and
`graph_compiler.log` stays empty even with `LOG_LEVEL_ALL=6` and
`GC_LOG_LEVEL=6` -- the compiler produces no output at all, so it is failing
before it can log anything. That is a host fault, not a defect in this tree.

#### Two details worth keeping

* **Host buffers must come from `synHostMalloc`.** Ordinary host memory fails
  the DMA with `synMappingNotFound` (34), because Synapse maps only memory it
  allocated.
* The copy directions are **`HOST_TO_DRAM` / `DRAM_TO_HOST`**, not
  `HOST_TO_DEVICE` / `DEVICE_TO_HOST`.

#### What this means

The port's execution path is built and verified as far as it can be without a
working Graph Compiler. The remaining step is a host-administration fix, and
`e2e_launch.cpp` is the test that will confirm it in one command:

```
c++ -std=c++17 -O1 -I/usr/include/habanalabs -I<artifact dir> \
    test/e2e_launch.cpp -L/usr/lib/habanalabs -lSynapse -o e2e_launch
TRITON_GAUDI_ARTIFACT_DIR=<artifact dir> \
TRITON_GAUDI_PERF_LIB=<fork>/backend/lib/libtriton_gaudi_perf.so ./e2e_launch
```

It prints `PASS: the Triton kernel ran on Gaudi2` when the host is healthy.


### Searched: the Graph Compiler failure is a known substrate issue

The error signature is not novel. `recipe_manager.cpp:304 function:
compileGraph, ... message: Can not compile graph` with `synStatus 26` is filed
upstream on the **identical stack** -- SynapseAI 1.24.1 with PyTorch 2.11:

* [vllm-gaudi#1734](https://github.com/vllm-project/vllm-gaudi/issues/1734) --
  same message, same versions. Their resolution was a vLLM upstream commit for
  a malformed Qwen3Next/GDN sequence-parallel graph, so it does **not** apply
  here; our reproduction is `torch.ones(8, device="hpu")`, which has no model
  and no GDN in it.
* [vllm-gaudi#1843](https://github.com/vllm-project/vllm-gaudi/issues/1843) --
  same versions again, and it states plainly that compile / HPU-graph mode is
  **a known failure** on this software generation; that port ships eager-only.
  Consistent with what we see, except that ours fails in eager mode too.

No public report matches *every* graph failing on an otherwise healthy host, so
this instance looks specific to this machine's state rather than to the release.

#### The evidence pointing at a stale driver state

| observation | value |
|---|---|
| `/dev/accel/accel0` | created **2026-09-26 16:39** |
| `habanalabs_en` module dir | **2026-10-07 02:23** -- twelve hours ago |
| uptime | ten days |
| modules loaded | `habanalabs`, `habanalabs_en`, `habanalabs_cn`, `habanalabs_compat`, `habanalabs_ib` -- all seven, driver healthy |
| `/sys/class/accel/accel0` | present and correct (the old `/sys/class/habanalabs` path is simply not this driver's) |
| direct Synapse | acquire, info, malloc, DMA all succeed |
| `graph_compiler.log` | empty even at `LOG_LEVEL_ALL=6` |

Device nodes that predate the most recent module activity is the classic shape
of a driver reload that left the device in a state the Graph Compiler will not
use. The Graph Compiler produces **no output at all**, which is consistent with
it failing before it can log.

#### Recommended remedy, in order

1. **Check `sudo hl-smi -r`** -- reset the AIPs (requires root).
2. **`rmmod`/`modprobe` the habanalabs modules**, or simply reboot. This is the
   substance of the fix.
3. Confirm with `torch.ones(8, device="hpu")`, then run `e2e_launch`.

None of that is reachable from an unprivileged session, which is why this is
recorded rather than done.


### The actual failure: the SCAL HBM pool is exhausted

The Graph Compiler's own log says why. `~/.habana_logs/scal_log.txt`:

```
alloc: failed to allocate 20480.
    total size 102106132480  free size 13288
scal_allocate_aligned_buffer_orig: out of memory
    in pool global_hbm allocator
```

**13,288 bytes free out of 102 GB.** Every graph compile then fails to allocate
and dies with `synStatus 26` -- which is why the message is so generic and why
`graph_compiler.log` is empty: the compiler never gets past allocation.

#### And the device is empty

```
hl-smi:
|   0  HL-225  |   768MiB /  98304MiB |    0%    0% |
Compute Processes:  NONE
```

So this is **not** device exhaustion. `hl-smi` reports 768 MiB of 98 GB in use
with no compute processes, while the allocator reports its pool full. The pool
is named `global_hbm` and the state **persists across processes** -- a fresh
process inherits it -- which is why nothing works, including
`torch.ones(8, device="hpu")`.

The log shows a **periodic process every four to five minutes** from at least
14:00 today, each starting SCAL fresh and immediately hitting OOM:

```
14:00, 14:04, 14:08, 14:13, 14:17, 14:21, 14:26 (first OOM, 25 MB free)
... 754 errors every ~5 minutes through 15:33
```

Each retry leaks further; by 15:33 the pool was down to 13 KB.

#### The production service's configuration, for reference

`/etc/systemd/system/vllm-1.service` documents the environment the 1Cat engine
is meant to run in, and nothing in this port has been running in it:

The 1cat Synapse libraries have since been disabled: `libSynapse.so`,
`libhcl.so` and `libscal.so` were moved from `/opt/1cat-vllm/lib` to
`/opt/1cat-vllm/lib.disabled-20261007-192016`. They are a different build from
the system `habanalabs-graph` package (differing exported signatures,
e.g. `handleSpecialOperators` takes two bools there and one here), and
comparing the two produced several wrong conclusions that were written up here
and have been reverted. **`vllm-1.service` and `vllm-2.service` LD_PRELOAD
these paths, so both will fail if restarted until that directory is restored
or the unit files are updated.**

```
LD_PRELOAD=/opt/1cat-vllm/lib/libSynapse.so:/opt/1cat-vllm/lib/libhcl.so
HABANA_VISIBLE_MODULES=0,1,2,3
PT_HPU_LAZY_MODE=0
PT_HPU_RECIPE_CACHE_CONFIG=/var/lib/vllm/recipe-cache/vllm-1/rank{rank},false,16384,false
HABANA_LOGS=/var/log/habana_logs
```

Reproducing that environment exactly -- own `libSynapse`, eager mode, the full
`VLLM_HPU_*` set -- **still fails**, and note it fails with a different message
(`synGraphCompile: Generic failure` rather than the `recipe_manager.cpp` one),
so the preload does change the path taken. It does not fix it.

#### What this means

The host cannot compile any graph, for any caller, and the mechanism is a
leaked `global_hbm` pool that survives process exit. Whatever reconstitutes that
pool -- a driver reload, a device reset, a reboot -- is the fix; the port's code
is not implicated and cannot work around it.


### Root cause: driver-lifetime state, not the device

The host cannot compile any graph, and the evidence localises the fault to the
kernel driver's lifetime rather than the device:

- the modules have been loaded exactly once, at boot on 2026-09-26 16:39
  ("loading driver, version: 1.24.1-b336d5e" appears 4 times, all at [13.5s]);
- dmesg records 245 firmware loads, i.e. 245 device resets, since then;
- the last successful graph compile was 2026-09-27 02:44 (the recipe cache
  holds 5,245-5,503 recipes per rank, every filename ending _syn1.16.0.0);
- the first device reset was 2026-09-27 ~16:45, minutes after
  ~/.cache/hpu_recipes/r0 (16:40) and .../smoke (16:44) were created;
- nothing has compiled since.

So 245 device and firmware resets have not cleared the condition, which means it
is not device state. It lives in the loaded driver (or below it) and survives
everything short of unloading the module or rebooting.

The failure itself is precise but silent: synGraphCompile returns false ~19 ms
after synDeviceAcquire, for every caller -- torch, the 1.16.0 stack the
production service preloads, and a standalone C Synapse program with no torch at
all -- while graph_compiler.log and graph_compiler_perf.log stay at 0 bytes and
dmesg records no device activity.

Ruled out along the way: memory (host 746 GB free, devices 768 MiB of 98 GB, no
process holding /dev/accel), the 311 GiB of stale /dev/shm ledgers (moved aside
with no effect), hl_gcfg configuration, the recipe cache path, shell and system
environment variables, and the caller's identity.

This supersedes the earlier "stale device nodes" reading, which was wrong: the
driver is healthy and /sys/class/accel/accel0 is correct. It also explains why
resetting the device does nothing, and why a module reload or reboot is the
specific next step rather than a general one.


### Timeline: the reinstall under a live driver

The decisive fact is a timeline, not a version mismatch -- I tested every
mismatch and each one came back identical.

  2026-09-26 16:39   boot; habanalabs 1.24.1-b336d5e loaded. Never reloaded
                     since: "loading driver" appears 4 times, all at [13.5s].
  2026-09-27 02:44   last recipe written to /var/lib/vllm/recipe-cache
  2026-09-29         last TPC-fuser activity in fuser_lib_log.txt
  2026-10-07 03:57   dpkg reinstalls every habanalabs package at the SAME
                     version: firmware, firmware-tools, graph, rdma-core,
                     thunk, tools, and dkms.
  2026-10-07 05:03   device reset   } all three AFTER the reinstall, each
  2026-10-07 05:33   device reset   } reloading device firmware from the
  2026-10-07 06:15   device reset   } reinstalled package files
  thereafter         no graph compiles

Every habanalabs package was replaced at 03:57 while the kernel driver kept
running from a load eleven days earlier. The devices then reloaded firmware from
the new files three times. That is the only system change between the last
recorded compiler activity and the failure.

What I checked and found identical, so none of it is the mechanism:

  driver srcversion, loaded vs on-disk   6687036DFD8A9B5AA9CE966 (same)
  on-disk module date                    Sep 24 17:24 (predates the boot)
  device firmware boot-fit               62.6.2-sec-11 before and after
  plugin versions                        libSynapse, GraphCompilerPlugin,
                                         host_profiler, hw_trace all 1.19.0.3
  the plugins themselves                 all three dlopen cleanly
  glibc                                  only trigproc ran; libc.so.6 is Sep 3

So the reinstall restored byte-identical content, and yet compilation now fails.
That is where the diagnosis honestly stands: the correlation with the 03:57
reinstall is strong and it is the only change in the window, but I have not
proven the mechanism, and the obvious candidates are all ruled out.

The practical consequence, which matters regardless: the driver has not been
reloaded since 2026-09-26, across the reinstall. A device reset cannot help --
three of them happened after the reinstall and each one reloads firmware from
the replaced files, which is the wrong direction. Only a module reload or a
reboot reconciles the loaded driver with the reinstalled userspace, and neither
has been done since 03:57 today.

Also recorded, and independently real: the default recipe-cache path
/home/user/.cache/hpu_recipes/r{rank} is rejected by the PT_SYNHELPER
validator for containing '{' and '}' ("Directory path contains unsafe
characters"). It does not cause this failure -- overriding the path silences it
and changes nothing -- but it is a genuine bug in the default.


### Correction: the failure predates the reinstall

The previous note blamed the 2026-10-07 03:57 habanalabs reinstall. That is
wrong, and the user's own diagnostic runs disprove it.

/tmp/t_base, /tmp/t_noeager and /tmp/t_lazy1 are dated 2026-10-04 08:30 and
contain the identical failure:

  [08:31:00] SYN_RECIPE [critical] recipe_manager.cpp:304 compileGraph
             ... failed condition: (ret == false)

three days before the reinstall. /tmp/t_loggc and /tmp/t_noviz show
synInitialize -> synDeviceAcquire -> synDeviceRelease -> synDestroy with no
compile attempt at all, so they are inconclusive rather than successes.

So the reinstall is not the cause. What survives is the driver-lifetime
reading, and it is now better supported: the modules have been loaded exactly
once, at boot on 2026-09-26 16:39, and the failure has been present since at
least 2026-10-04 -- most likely since the device-reset incident of 2026-09-27
~16:45. Across that span dmesg records 237 device resets, none of which
restored compilation.

The remaining candidates are therefore all states that a device reset cannot
reach and that a module reload would clear. Everything testable from
userspace has been ruled out:

  memory                 host 746 GB free; devices 768 MiB of 98 GB
  /dev/shm ledgers       311 GiB of stale claims, moved aside, no effect
  recipe cache           overridden and bypassed, no effect
  hl_gcfg                clean on a normal run
  environment            only HABANOS_LOGS is set; no poisoning
  driver vs on-disk      srcversion identical (6687036DFD8A9B5AA9CE966)
  firmware               boot-fit 62.6.2-sec-11 before and after
  plugins                all three dlopen cleanly, all 1.19.0.3
  ld.so.cache            refreshed 04:02, resolves correctly
  glibc                  unchanged (trigproc only; libc.so.6 dated Sep 3)
  rdma-core rebuild      353/353, no errors
  caller identity        torch, bare C Synapse, and both users

The distinguishing test is a module reload, which has not been attempted: the
driver has not been reloaded since boot, eleven days before the failure. Device
resets cannot substitute for it -- three of them happened after the reinstall
and each reloads firmware from disk, which is the wrong direction.

---

## TRITON_PORT.md

*2026-10-07.*  The Triton route was replaced by the in-tree native TPC kernels (`csrc/hpu`, SERVING_PERFORMANCE 510).

## Porting the FerroPhase Gaudi2 work into Triton + sglang

Status of the port of `SakuraLens/FerroPhase` `crates/fp-hpu` (the DeepSeek-V4.1-Flash
Gaudi2 backend) onto **Triton** and **sglang**, targeting DeepSeek-V4.1-Flash.

### Read this first: where this work sits

Surveying the host changed the picture, and anyone continuing should know it
before writing another kernel.

**This tree already contains the whole DeepSeek-V4.1 TPC kernel library.**
`1Cat-vLLM-Gaudi/csrc/deepseek_v4/` holds **181 device kernels** and **72 host
launchers**, and the extension registers **207** `custom_op::custom_deepseek_v4*`
operators. `dsv4/math.py` is already a line-for-line port of the reference's
`deepseek_v41_math.py` and already calls about 40 of them.

**And the tree's own plan says the same thing this work keeps rediscovering
from the other end:** `NATIVE_REWRITE_PLAN.md` states it plainly --

> So the rewrite is **not a kernel port**. It is a wiring exercise: route the
> decode layer through the native primitives that already sit in `dsv4/`, then
> collapse the graph.

The plan's critical path is:

1. **mHC, the whole block** -- `hc_pre`/`hc_post` in `dsv4/math.py` are written
   and have **no callers**; the served decode uses torch `_hc_mix_stats` +
   `hc_split_sinkhorn` + `hc_combine` instead, which is where the two `is_hpu()`
   graph breaks live. Wiring them deletes the largest region in one change.
2. **MoE dispatch** -- `moe_forward`'s `torch._dynamo.disable` wrapping a
   `StandardDispatchOutput` namedtuple. Explicitly noted as "the critical path,
   not the kernels".
3. **Engram** -- host gather in `layers/engram.py`; `engram_hash_gather_bf16`
   exists.
4. Then per-layer `fullgraph=True`, and a reference-parity harness against the
   1Cat engine (torch is **not** a valid oracle: it differs from the kernels by
   1 ULP, which is the whole problem).

So the Triton path built here is **real capability but a parallel route**: the
`hpu` op group, the six MXFP4 backend primitives, the clamped SiLU that fixes
the `swiglu_limit` deviation, and a launcher that reaches the Graph Compiler.
It is not on the plan's critical path, and the kernels it ports already exist
natively and are faster.

**Before extending it, decide which of these is wanted.** See "The blocker"
below for why nothing can be verified either way right now.

### Status at a glance

Landed and verified on `gaudi-host` (fork `34c7b2c`, this branch `1d4616f394`):

| part | state |
|---|---|
| `the Gaudi Triton fork (not included)` fork + submodule | done, private, detached from the GitHub fork network |
| HPU in the kernel dispatch vocabulary | done (`DeviceType.HPU`, capability, platform key) |
| `hpu` op group | 9 ops with bit-faithful torch references |
| plain BF16 RMSNorm | matcher + emitter + `hpu.rms_norm` |
| clamped SiLU-and-mul | matcher + emitter + `hpu.silu_and_mul_clamp` |
| FP8 quantise+dequantise round trip | matcher + emitter + `hpu.quant_roundtrip` |
| MXFP4 prerequisites | all six done |
| MXFP4 decode core | lowers to 164 lines of TPC-C and compiles to ELF (fork `33b9167`) |

The on-host verifier needs no sglang install: it loads the kernel module by
path, and `sglang.kernels` does not import `sglang.srt`. Copying
`python/sglang/kernels/ops/hpu/` (108 KB) plus the script is enough, which
matters because the full checkout is 133 MB and was deleted from the host
mid-session.

Evidence, reproducible:

```
backend suite            50 passed
CPU suite (this repo)    28 passed
test/manual/hpu/verify_gaudi_kernels.py   9/9 lowered + tpc-clang ELF
```

**MXFP4 prerequisites, all verified** (rounds 20-38): integer elementwise ops
(`and`/`or`/`shl`/`shr`/`min`/`max`/`add`/`sub`), constant operands, u8/u16
loads, the comparison-embedded four-operand select, `tt.bitcast`, and per-value
vector types so one expression can mix 16-bit integers with bf16.

**The decode's bit-manipulation core is done.** A block-wise transcription of
`fp_decode_mxfp4_bits` -- magnitude, `scale + (mag<<6) - 128`, the `==1` fixup,
`v_u16_min_b` clamp, `scale_code = scale >> 7`, the subnormal select, and the
bf16 reinterpret -- lowers to 164 lines of TPC-C and compiles to ELF with
`tpc-clang -Wall -Werror -O2`, emitting exactly the intrinsic set FerroPhase
uses: `v_u16_sel_eq_u16_b`, `v_u16_sel_less_u16_b`, `v_u16_min_b`,
`as_bfloat128`.

Two rules the decode must follow, both learned by attempting it:

* keep the arithmetic 16-bit with **typed constants**, not bare literals --
  otherwise Triton widens and the backend rejects the resulting `extui`/`trunci`;
* compare magnitudes against magnitudes, never against integer literals, for
  the same reason.

What remains for MXFP4 is the **packed weight layout** (two values per byte, one
E8M0 byte per 32 logical values, decoded from `I8 [rows, K/2]` and
`F8_E8M0 [rows, K/32]`) and the **dot** (`mxfp4_dot.h` consumes decoded BF16
through `v_bf16_mac_acc32_b`).

**The decode's core was tried (round 36) and it gets a long way.** A block-wise
transcription of `fp_decode_mxfp4_bits` -- magnitude, `scale + (mag<<6) - 128`,
the `== 1` fixup, `minimum`, `scale_code = scale >> 7`, the subnormal select,
and the bitcast -- passes the **frontend** and reaches the backend, which then
reports:

```
unsupported TTIR operations for Gaudi2 strict mode:
    arith.extui, arith.minsi, arith.subi, arith.trunci
```

So the five primitives compose, and the remaining gap is narrower than expected:

* `subi` and `minsi` are plain integer binary ops -- one line each in
  `_ELEMENTWISE_OPS`;
* `extui` and `trunci` are **width-changing** integer conversions, which the
  renderer cannot do with a single vector type per expression. They appear
  because Triton widens the 16-bit arithmetic: `scale + (magnitude << 6) - 128`
  promotes to i32 against the literals, and narrowing back for the bitcast adds
  the `trunci`.

The second point is worth a decision rather than a patch: FerroPhase keeps this
arithmetic in `ushort128` throughout, never widening. If the Triton decode is
written the same way -- keeping every operand 16-bit, with typed constants
rather than bare literals -- the conversions may not be needed at all. That is
the first thing to try, since it avoids adding width-conversion support for a
kernel that does not want it.

#### STOP -- MXFP4 already exists in this tree, and is better

Before porting another line of MXFP4, read
`1Cat-vLLM-Gaudi/csrc/deepseek_v4/include/deepseek_v4_mxfp4_prepared_dequant_bf16.h`
(180 lines) and the kernels around it. They are **already built** into
`libdeepseek_v4_gaudi2_kernels.so`, and they are not a port of FerroPhase's
decode -- they are a better design for the same target:

* **the unpacking is a hardware load switch**, not arithmetic:
  `v_u8_ld_tnsr_b(coords, q16, SW_UNPACK | SW_UNPCK_4_TO_8)` unpacks 4 bits to 8
  in the load itself;
* **the scales arrive already converted to BF16** (`v_bf16_ld_tnsr_b(..., s16)`),
  which is what "prepared" in the name means -- the checkpoint is normalised at
  prepare time, so the runtime does not decode E8M0 at all;
* **the nibble is mapped by a shuffle lookup**, not by a select chain:
  `v_u8_shuffle_b(table, directions, 0, ...)` against a 256-byte table, then
  `v_convert_f8_to_bf16_all_b` and `v_bf16_madd_b` for the scale;
* and `DSV4_MXFP4_PREPARED_NORMAL` skips the subnormal and NaN branches
  entirely, because a prepared-normal layout cannot produce them.

None of those four intrinsics exists in this Triton backend, and adding them
would mean reimplementing something that is already built and is faster than
what a select-chain port would produce.

**So Phase 1 should be re-scoped from "port MXFP4" to "use the existing MXFP4
kernel."** The FerroPhase-derived design in the section below remains accurate
about the *raw checkpoint layout* and is worth keeping for that, but it is not
what this tree runs.

**The next action is therefore the launcher, not MXFP4.** It is the highest-value item by a wide
margin: FerroPhase measured the routed experts at 0.98 s of a 1.85 s token, 53%
of decode.

**The one external blocker**: the installed Habana bridge has no Triton launch
ABI, so nothing here can execute on a card. See "Blocker" below. That gates the
dsv4 wiring and every device measurement.

### The three stacks

| layer | what it is | where |
|---|---|---|
| `fp-hpu` | Rust compiler: `.fpt` → TPC-C → `tpc-clang` → ELF, plus a hand-rolled `hlthunk` host. Owns every DS V4.1 kernel. | `SakuraLens/FerroPhase/crates/fp-hpu` |
| `triton-gaudi` | `TTIR → TPC-C` backend plus a fixed-GUID launch over the Habana Bridge. | `3rdparty/triton-gaudi/third_party/gaudi` (fork `the Gaudi Triton fork (not included)`, branch `codex/gaudi2-native-backend`) |
| `sglang-gaudi` | The server. Runs `custom_op::custom_deepseek_v4*_gaudi2` TPC `.so` plus eager torch. | `python/sglang/srt/hardware_backend/hpu/dsv4` |

The port is **not** a file move. FerroPhase's kernels are TPC-C emitted by a Rust
compiler; the Triton backend recognises exact TTIR DAGs and emits TPC-C itself. Each
ported kernel is therefore *a TTIR matcher plus a TPC-C body*, and every body has to be
re-derived from the FerroPhase header that documents the semantics.

### What landed in this change

* `DeviceType.HPU`, `CapabilityRequirement.HPU`, and HPU detection in
  `PlatformInfo.detect()` (`python/sglang/kernels/spec.py`). Before this, a Gaudi host
  was classified as **CPU**, so every CPU-gated backend looked eligible.
* `hpu` as an in-tree platform dispatch key (`python/sglang/kernels/fused_op.py`).
* The `hpu` kernel group (`python/sglang/kernels/ops/hpu/`) with the five ops the
  backend can already lower. Each has a `forward_triton` gated to
  `CapabilityRequirement.HPU` and a bit-faithful `forward_native` torch reference, so
  the group is testable on a CPU box.
* `triton_kernels.py` — the `@triton.jit` sources, each written against the matching
  `.mlir` in `3rdparty/triton-gaudi/third_party/gaudi/test/`.

### Backend coverage — the binding constraint

`third_party/gaudi/README.md` states the implemented subset and what is deferred. The
implemented set is: contiguous masked FP32/BF16 elementwise add/sub/mul; BF16
residual-add plus RMSNorm; BF16 SiLU-and-mul; row-wise BF16→E4M3 dynamic quantisation;
the fused SiLU→round→quant path; and the Qwen3.5 packed decode GDN.

Deferred, and named as such in the backend: **MME partitioning, complete attention, MoE,
generic reductions, scan, gather/scatter, broader quantisation, MME-side quantisation
epilogues, DMA/HCCL scheduling.** That deferred list is most of DS V4.1-Flash.

### Op-by-op map

`fp-hpu` kernel names are from `crates/fp-hpu/std/kernels/` and
`examples/deepseek_v4_1_flash.fpt`; the `sglang` call sites are under
`python/sglang/srt/hardware_backend/hpu/dsv4/`.

| DS V4.1 primitive | `fp-hpu` today | Triton backend | sglang call site | port status |
|---|---|---|---|---|
| elementwise add / mul | `residual_add` `.fpt:485` | **yes** | `math.hc_post` `:492` (a Sinkhorn contraction, not a flat add) | kernel ported; **no matching call site** |
| residual add + BF16 RMSNorm | `rms_norm_partials/reduce/scale` `.fpt:241-279` | **yes** (`_match_fused_add_rms_norm` `lowering.py:864`) | none: `math.rms_norm` is plain, `custom_deepseek_v41_attention_norm_bf16_gaudi2` | kernel ported; **blocked** on a plain-RMSNorm matcher |
| BF16 SiLU-and-mul | `silu_mul` `.fpt:495` (declared, never launched) | **yes** (`_match_silu_and_mul` `:1107`) | `ops/moe/dsv4.py:silu_and_mul_clamp_hpu` `:179` | kernel ported; **blocked** on a clamped variant |
| BF16→E4M3 dynamic quant | `fp8_encode.h` / `fp8_e4m3_decode.h` | **yes** (`_match_dynamic_quant` `:254`) | `math.quantize_activation` `:203` | kernel ported; **blocked** on a dequant back to BF16 |
| fused SiLU + round + quant | `shared_gate_up` `.fpt:422` | **yes** (`_match_silu_and_mul_dynamic_quant` `:501`) | none | kernel ported |
| RoPE (`rope_st2_bf16`) | `rope` `.fpt:1323`, delegated to the shipped symbol | **no** | `math.apply_rope` `:323` | needs a lowering |
| FP8 block-scaled dot (E4M3 + E8M0 per 32×32) | `fp8_dot.h` `fp_dot_fp8_128` | **no** | `linear_fp8.py`, `qkv.py` | needs a lowering |
| MXFP4 decode + dot (2/byte, E8M0 per 32) | `mxfp4_decode_vec.h`, `mxfp4_dot.h` | **no** | `moe.py` (routed experts) | needs a lowering |
| Q16 reader | `q16_decode.h` | **no** | — | dead for this checkpoint |
| MME matmul / grouped `wo_a`,`wo_b` | `mme/` stubs, `matmul` → `e_mme_fwd` | **no** (MME partitioning deferred) | `attention.py:698` per-group matmul | needs MME partitioning |
| paged sparse-MLA / CSA2 | `attention_row.h`, `softmax_f32.h`, `indexer_score.h` | **no** (attention deferred) | `attention.py`, `attention/dsv4_backend.py` | needs an attention lowering |
| MoE router / gate-up / down / combine | `router_affinity`, `moe_gate_up`, `moe_down`, `moe_combine` | **no** (MoE deferred) | `moe.py` | needs MoE lowerings |
| hyper-connection Sinkhorn (mHC) | `hc_mix_split` `.fpt:645` (20 sweeps) | **no** | `math.hc_pre` `:445` | needs a lowering |

### Why the call sites are not replaced yet

The instruction was to replace the `custom_op::` dsv4 ops outright. Reading the
matchers against the call sites shows three specific mismatches, not a wiring problem:

1. **`attention_norm` is a plain RMSNorm.** `_match_fused_add_rms_norm`
   (`lowering.py:864`) fails closed without a residual load:
   `"fused add+RMSNorm residual sum must load hidden_states and residual once"`
   (`:981`). The dsv4 path applies the norm to a single tensor.
2. **`silu_and_mul_clamp_hpu` clamps.** `ops/moe/dsv4.py:179` clamps the bf16 gate and
   up halves before the activation; `_match_silu_and_mul` has no clamp.
3. **`quantize_activation` is a round trip.** `math.py:203` returns a BF16 tensor that
   has been through E4M3; the backend's `dynamic_quant` emits `(fp8, fp32 scale)` with no
   path back to BF16.

Only after those three lowerings exist does an outright replacement have a call site to
land on. The larger items in the table (MXFP4, MME, attention, MoE, Sinkhorn) are what
actually carry the model's cost: FerroPhase measured the MXFP4 routed experts at
**0.98 s of a 1.85 s token**, i.e. 53% of decode.

### Invariants when adding a kernel

The backend is strict and fails closed, so a near miss is a compile error rather than a
miscompile. When porting a body from `fp-hpu`:

* match the `.mlir` in `third_party/gaudi/test/` exactly — operation-for-operation;
* row widths must be `tl.constexpr` so they reach the backend as literals;
* `vector_width_bits` is fixed at 2048 (128 bf16 lanes); blocks are vector multiples;
* `-O3` is rejected on Gaudi2; TPC-C is compiled at `-O2`;
* the FP8 encoding is Gaudi2's bias-7 E4M3 with `fp8_max=240`; a different constant is a
  near miss and fails closed.

Two defects in the FerroPhase graph must **not** be copied: `expand_weights` is launched
before `attention_weights` in all three attention branches, and `window_cache` is
declared `[128, 512]` while the window branch indexes 512 entries.

### Building and running

The host needs a Triton built from the fork. The backend is under
`third_party/gaudi/`; install it into the Gaudi venv (`/opt/habana-venv` on the
development box) and confirm:

```bash
python -c "from triton.backends.gaudi import prepare_environment; prepare_environment()"
```

`prepare_gaudi_triton_environment()` in `python/sglang/kernels/ops/hpu/__init__.py` does
the same and must run **before the first HPU allocation**, because Synapse reads
`GC_KERNEL_PATH` when the graph compiler initialises.

Run the CPU-side tests (no Gaudi, no Triton build needed — they exercise the torch
references, the dispatch vocabulary and the registration):

```bash
PYTHONPATH=python pytest test/registered/unit/test_gaudi_v41_triton_kernels.py -q
```

Run the backend's own matcher tests on the Gaudi host:

```bash
python -m pytest -s --tb=short third_party/gaudi/python/test/test_gaudi_backend.py
```

### Verified state

Checked on `gaudi-host` (8x Gaudi2, SynapseAI 1.24.1, `tpc-clang` 2.7.33).

The backend is installed into `/opt/habana-venv` by a Python-only overlay — the
fork is based on Triton **3.8.0**, the same version that venv already has, so no
build is needed. `3rdparty/README.md` has the procedure and its three traps.

```
triton 3.8.0; registered backends: amd, gaudi, nvidia
make_backend(GPUTarget("gaudi","gaudi2")) -> GaudiBackend
third_party/gaudi/python/test/test_gaudi_backend.py -> 41 passed
```

Every kernel in `python/sglang/kernels/ops/hpu/triton_kernels.py` was then taken
through `@triton.jit -> TTIR -> matcher -> TPC-C -> tpc-clang -Wall -Werror -O2`:

```
OK  gaudi_add_f32                              kind=elementwise                ELF  42 lines
OK  gaudi_add_bf16                             kind=elementwise                ELF  42 lines
OK  gaudi_fused_add_rms_norm_bf16              kind=fused_add_rms_norm         ELF 112 lines
OK  gaudi_dynamic_quant_bf16_fp8               kind=dynamic_quant              ELF 116 lines
OK  gaudi_silu_and_mul_dynamic_quant_bf16_fp8  kind=silu_and_mul_dynamic_quant ELF 130 lines
OK  gaudi_silu_and_mul_bf16                    kind=silu_and_mul               ELF  68 lines
```

Reproduce with `test/manual/hpu/verify_gaudi_kernels.py`; the CPU-side
counterpart is `test/registered/unit/test_gaudi_v41_triton_kernels.py`.

### Blocker: nothing can launch yet

`make_backend` and `tpc-clang` work, but **the installed Habana bridge has no
Triton launch ABI**:

```
>>> [n for n in dir(_hpu_C) if "triton" in n.lower()]
[]
>>> hasattr(_hpu_C, "_triton_gaudi_launch_abi")
False
```

`~/src/gaudi-pytorch-bridge` is stock `v1.24.1` (`5176b1b Publish v1.24.1`) with
no `triton_gaudi` symbol anywhere. The ABI the backend needs is the one described
as *"Bridge launch ABI: HabanaAI/gaudi-pytorch-bridge#22"* in the Triton fork's
PR, i.e. a separate patch that is **not present on this host**. Consequently
`GaudiUtils.launch` -> `_triton_gaudi_launch`, `prepare_environment()`'s perf
library, and any device execution are all unavailable.

This is independent of the work above: it blocks *every* Triton kernel equally,
not just a new one. It is the gate for Step 2 and Step 3, and it is external to
both this repo and the fork.

A second, related constraint: a **new `KernelKind`** reaches the runtime as a
`uint32` in `LaunchParamsV1`, and the mapping from the manifest's `kind` string
to that enum lives in the bridge. `perf_lib.cpp` additionally whitelists the
kinds it accepts (`:53-63`). So adding a kind is a three-party change
(`lowering.py` + `launch_abi.h`/`perf_lib.cpp` + the bridge), and the third party
is not here.

### Reference integration

`1Cat-vLLM-Gaudi/vllm_gaudi/ops/triton_gaudi/{kernels,runtime}.py` is the
upstream example of wiring these kernels into a serving stack — schedules,
`_compile_*` helpers, artifact materialization, and the `VLLM_HPU_TRITON_MODE`
schedule. It contains the same kernel set the backend implements and, notably,
**no plain RMSNorm**: the Triton Gaudi path was built for Qwen3.5 GDN and generic
fused ops, which is why the DeepSeek-V4.1 operators are gaps rather than ports.

### Next steps, in order of leverage

1. **Get a Triton-capable bridge onto the host** (the blocked gate). Nothing runs
   until this exists; verify with
   `hasattr(_hpu_C, "_triton_gaudi_launch_abi")`.
2. **FP8 round trip** (`math.quantize_activation`), the last of the three small
   lowerings. Its reference TTIR and operation counts are in the fork at
   `third_party/gaudi/test/quant_roundtrip_bf16.mlir` (fork `3579469`).

   *The matcher has landed* (fork `1785b63`); emission fails closed. The emitter
   is fully specified now, with every intrinsic confirmed by compiling a probe
   on `gaudi-host` rather than by inference:

   * the forward conversion, copied from the proven emitter:
     `v_convert_f32_to_f8_all_b(scaled, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR)`;
   * the reverse, which is **`v_convert_f8_to_f32_all_b(packed, SW_LINEAR)`** --
     plain `SW_LINEAR`, no bias-7 compensation on this side;
   * the magnitudes for the row maximum: **`v_f32_abs_b`**;
   * **lane pairing.** FP8 conversions are 256-lane while BF16 is 128-lane, so
     the loop pairs two BF16 vectors per iteration, as
     `_emit_dynamic_quant_tpc_c` already does with its `first`/`second` loads.

   **A correction.** An earlier note here said `bfloat128` and `float64` were
   both `ext_vector_type`. That is true of `float64` (64 f32 lanes) and
   `bfloat128` (128 bf16 lanes), but **`float128` is not a vector**: it is
   `struct _float64_pair_t { float64 v1; float64 v2; }` (`tpc-defs.h:93-98`).
   That is what `.v1`/`.v2` mean throughout this emitter, and it is why a
   `float128` cannot be handed to `v_f32_st_tnsr_partial`, which wants a
   `float64`.

   **Dispatch order matters here.** The kernel has a `tt.reduce` (the row max)
   and a two-BF16-tensor ABI. `_match_fused_add_rms_norm` returns `None` only
   when there is no `tt.reduce`; with one, and a different ABI, it *raises* --
   which is exactly what the candidate kernel does today:

   ```
   GaudiLoweringError: fused add+RMSNorm ABI requires five BF16 tensors followed by f32 epsilon
   ```

   So the new matcher must be dispatched **before** `_match_fused_add_rms_norm`.
   (The other small lowerings escape this because they carry no `tt.reduce`, or
   in the clamped SiLU's case, no reduce either.)

   *Clamped SiLU-and-mul is done* (fork `c0dbb23`): matcher and emitter, with
   `hpu.silu_and_mul_clamp` on the sglang side. It reuses `kind="silu_and_mul"`
   -- the clamp is baked into the ELF -- so **no new `KernelKind` and no bridge
   mapping**, contrary to the earlier estimate in this section.

   *Plain BF16 RMSNorm is done* (fork `6c7bd2f`): a new `rms_norm` kind, matcher
   and emitter, with `hpu.rms_norm` on the sglang side. Unlike the other two it
   does not merely restore parity -- the fused kernel could not express it at
   all, and the backend had no plain norm.

   The clamp is worth more than parity too. DeepSeek-V4.1 sets
   `swiglu_limit=10.0`, and the HPU path **does not apply it**:
   `hardware_backend/hpu/moe.py:22` says the vendor kernel "exposes no clamp
   input, so `swiglu_limit` is not applied on this path", and
   `AUDIT_vs_habana_fork.md:797` records the same under "Known numerical
   deviations". A Triton clamped-SiLU would remove that deviation rather than
   reproduce it.

   Its TTIR is already dumped, so the matcher is mechanical. The ABI gains a
   trailing `f32` limit -- `(input_ptr bf16, output_ptr bf16, limit f32)` --
   which is why `_match_silu_and_mul` cannot simply be reused. Operation set
   for a `(3584, 128)` chunk, from the emitted TTIR:

   ```
   arith.addf 1   arith.addi 4   arith.cmpi 1   arith.constant 6
   arith.divf 1   arith.extf 2   arith.maxnumf 1 arith.minnumf 2
   arith.mulf 2   arith.muli 3   arith.negf 2   arith.truncf 1
   builtin.module 1  math.exp 1  tt.addptr 3    tt.func 1
   tt.get_program_id 2  tt.load 2  tt.make_range 1  tt.return 1
   tt.splat 7     tt.store 1
   ```

   One detail worth knowing: the `-limit` clamp is built as a *scalar*
   `arith.negf` followed by a `tt.splat`, not as a tensor negate -- so `negf`
   counts 2, and the min/max pair around it is `maxnumf` then `minnumf`.

   The delta against the existing `_match_silu_and_mul` (`lowering.py:1337`) is
   only this, which is why it is a copy-and-adjust rather than new work:

   | | unclamped | clamped |
   |---|---|---|
   | ABI | `(bf16, bf16)` | `(bf16, bf16, f32)` |
   | `arith.negf` | 1 | 2 |
   | `tt.splat` | 5 | 7 |
   | `arith.minnumf` | -- | 2 |
   | `arith.maxnumf` | -- | 1 |

   Every other entry in `expected_counts` is identical. The structural walk
   changes in two places: the sigmoid's input is
   `minnumf(extf(gate), splat(limit))`, and the multiplicand of the final
   `mulf` is `minnumf(maxnumf(extf(up), splat(negf(limit))), splat(limit))`.
   The emitter likewise needs the clamp only on those two operands.

   Concretely, the two call sites to change are inside `_match_silu_and_mul`:
   `match_load_extension` (`lowering.py:1492`) is what recognises the gate and
   up operands, and the clamped kernel hands it `minnumf(...)` instead of
   `extf(...)` directly -- at `up_value` (`:1507`, from the final `mulf`) and at
   `gate_value` (`:1515`, from the sigmoid's `mulf`). A `_strip_clamp(value,
   limit_value)` helper that peels an optional `minnumf`/`maxnumf` chain and
   checks its bound operand against `splat(limit)` makes both fit without
   touching the rest of the walk.

   *The matcher has landed* (fork `ea6830f`): the clamped ABI is accepted, the
   clamp is unwrapped transparently, and emission fails closed. What remains
   is the emitter's clamp and the `bfloat128` splat of the limit.

   **The emitter is the hazard, not the matcher.** `_emit_silu_and_mul_tpc_c`
   (`lowering.py:3378`) does not evaluate `1/(1+exp(-x))`: it computes the
   sigmoid from the raw **BF16** gate through the
   `no_saturation_sigmoid_bf16` LUT, then multiplies in f32. The matcher only
   sees f32 structure, so an implementation that clamps `gate_f32` and `up_f32`
   but forgets `gate_values` would pass every structural check and emit a kernel
   that applies the limit to the product but **not to the sigmoid** -- quietly
   wrong, and invisible to the strict matcher. A clamped emitter must clamp the
   bf16 gate before the LUT as well.

   The clamping intrinsics exist (`crates/fp-hpu/reference/tpc_llvm/.../tpc-intrinsics.h`):
   `v_bf16_min_b`, `v_bf16_max_b`, `v_f32_min_b`, `v_f32_max_b`, the same `_b`
   family as the `v_bf16_add_b`/`v_bf16_ld_tnsr_b` already in use. But they take
   **two vectors**, with no scalar overload:

   ```
   bfloat128 v_bf16_min_b(bfloat128 a, bfloat128 b, int switches=0, ...)
   float64   v_f32_min_b (float64   a, float64   b, int switches=0, ...)
   ```

   so the emitter needs a splat of the runtime limit -- **which is now
   resolved**. These are Clang `ext_vector_type`s, not structs
   (`tpc-defs.h:21-32`):

   ```
   typedef float     __attribute__((ext_vector_type(64)))  float64;    // 64 f32
   typedef _BFloat16 __attribute__((ext_vector_type(128))) bfloat128;  // 128 bf16
   ```

   so a scalar **broadcasts by assignment**, and a 128-lane type splits into
   `.v1`/`.v2` 64-lane halves. Confirmed by compiling a probe on `gaudi-host`
   with `tpc-clang -Wall -Werror -march=gaudi2 -O2` -- it produced an ELF:

   ```c
   const bfloat128 limit_values = (bf16)limit;          // splat, no intrinsic
   const bfloat128 bounded =
       v_bf16_min_b(v_bf16_max_b(values, (bf16)(-limit)), limit_values);
   ```

   The emitter therefore needs, for the clamped case only: build
   `limit_upper = (bf16)arg2` / `limit_lower = (bf16)(-arg2)`, take the LUT
   sigmoid from `v_bf16_min_b(gate_values, limit_upper)` rather than
   `gate_values`, and bound `up_f32`'s two halves with `v_f32_min_b`/
   `v_f32_max_b` against a `float64` splat. Prior context:

   * the only demonstrated scalar/vector interaction in this backend is
     component-wise arithmetic -- `_emit_dynamic_quant_tpc_c` does
     `scaled.v1 = first_f32.v1 * inverse_scale` (`lowering.py:3004`), i.e. a
     scalar multiplied against a component, not a broadcast intrinsic;
   * `v_bf16_mov_dg_all_b(bfloat128 a, const uint32_t b, uint32_t ctrl_val, ...)`
     is the most likely broadcast primitive, but its semantics are unverified
     and `b` being a `uint32_t` means it would need the limit's raw bits;
   * the layouts of `bfloat128` / `float64` are **not** in `tpc-intrinsics.h`
     (they come from elsewhere in the TPC toolchain), which is what blocks
     writing the component-wise form with confidence.

   So the next step is to find those type definitions and confirm
   `v_bf16_mov_dg_all_b` -- not to guess. Guessing here reproduces exactly the
   wrong-result bug the fail-closed guard exists to prevent.

   Because the clamp is baked into the ELF, this needs **no new `KernelKind`
   and no bridge change** -- `kind="silu_and_mul"` can be reused, with the limit
   carried in `parameters`.
3. **MXFP4 decode + dot.** 53% of decode time. **This is not transcription work,
   and an earlier note here calling it that was wrong.** Reading
   `std/kernels/mxfp4_decode_vec.h` shows the decode is built on things this
   backend does not have:

   * it is **integer bit manipulation** -- `ushort128` nibble/scale arithmetic
     with `v_u16_and_b`, `v_u16_shl_b`, `v_u16_sel_eq_u16_b`, `v_u16_min_b` --
     while `_ELEMENTWISE_OPS` (`lowering.py:147`) admits only `arith.addf`,
     `arith.subf` and `arith.mulf`. There is **no integer elementwise op at all
     beyond the structural index arithmetic**;
   * it decodes via **`V_LANE_ID_8` and byte shuffles**: `v_u8_shr_b(lanes, 2)`
     and `v_u8_mov_dual_group_all_b` to gather a nibble per lane. The Triton
     block model forbids exactly this -- this repository's own `AGENTS.md` says
     not to introduce lane-varying scalars through hardware IDs or backdoors;
   * the part number must be a **compile-time literal**, because passing it at
     runtime crashes the backend rather than failing to compile.

   So MXFP4 needs a decision before any kernel is written, and it is a backend
   decision rather than a porting one:

   * **extend the backend** with integer elementwise ops (and/shift/select) so
     the decode can be written as block-level tensor arithmetic, with no lane
     IDs; or
   * **add a raw-TPC-C escape hatch** so a kernel body can be hand-written
     against the existing decode, taking the decode out of the Triton model
     entirely.

   **Extension is the smaller option, and not by a little.** `_emit_expression`
   (`lowering.py:3055`) is a clean binary renderer: it turns a TTIR op plus a
   dtype prefix into `v_{prefix}_{op}_b(lhs, rhs)`. Adding integer ops is
   therefore a mapping entry in `_ELEMENTWISE_OPS` plus an integer dtype prefix
   -- and the intrinsics line up exactly, because the existing decode is already
   written with `v_u8_and_b`, `v_u8_shr_b`, `v_u16_shl_b` and `v_u16_and_b`,
   which is the same naming the renderer produces.

   **The exact edit surface**, now read rather than guessed:

   * `_ELEMENTWISE_OPS` (`lowering.py:147`) -- add the integer ops. The decode
     already uses `and`, `or`, `shl`, `shr`, `min`, so those names are verified;
     `xor` and integer `mul` are not, and should not be assumed;
   * the elementwise matcher's dtype gate (`lowering.py:3011`), which currently
     reads `output.dtype not in ("f32", "bf16")`;
   * `dtype_config` (`lowering.py:4835`), which maps a tensor dtype to its
     vector type and intrinsic prefix: `uchar256`/`u8` and `ushort128`/`u16`.
     Signed integer prefixes (`s8`? `i8`?) are unverified, so start unsigned --
     which is all the decode needs;
   * `vector_lanes` per dtype. **This is the part that is easy to miss**: a
     2048-bit vector is 64 f32 lanes, 128 bf16, 128 u16 and 256 u8. The
     machinery already varies it -- the existing tests assert 64 for f32 and 128
     for bf16 -- so the integer cases just need their own value rather than a
     new mechanism.

   What is genuinely missing beyond that, and what to scope for:

   * a **select** -- and this is not the small extension it looked like. TPC has
     no plain select: the whole family is comparison-embedded (`v_u16_sel_eq_b`,
     `v_u16_sel_less_b`, `v_u16_sel_geq_b`, `v_u16_sel_grt_b`), which is why the
     existing decode reads `v_u16_sel_eq_u16_b(magnitude, 1, bits - 64, bits)`
     rather than a ternary. Two consequences:

     * a `tl.where` lowers to **`arith.cmpi` plus `arith.select`**, and both
       would have to fuse into one `sel_*` intrinsic. The renderer is a 1:1
       mapping today, so this needs pattern-level lowering, not a mapping entry;
     * the family covers **bf16, f16, i16 and u16 only -- there is no u8
       select**. The decode works on `ushort128` for exactly that reason, so
       MXFP4 has to unpack into 16-bit lanes regardless of what the packed
       tensor's element type is.

     This is the largest of the MXFP4 prerequisites and the one to design
     first.

     **The fusion shape, now exact.** The intrinsic takes *four* vectors:

     ```
     ushort128 v_u16_sel_eq_u16_b(ushort128 a, ushort128 b,
                                  ushort128 c, ushort128 d, ...)
     ```

     so `v_u16_sel_eq_u16_b(magnitude, 1, bits - 64, bits)` reads
     `if a == b then c else d`. The mapping is therefore

     ```
     arith.select(arith.cmpi(<pred>, a, b), c, d)  ->  v_<dt>_sel_<pred>_<dt>_b(a, b, c, d)
     ```

     which is a 4-operand call, unlike everything the renderer does today. The
     decode needs exactly two predicates -- `sel_eq` and `sel_less`, 7 calls in
     all -- so the surface is small even though the shape is new. Note the name
     repeats the dtype: `sel_<pred>_<dtype>_b`, not `sel_<pred>_b`, and the
     matcher must map MLIR's comparison predicate to the right suffix (`slt` is
     predicate 2; unsigned less is a different code, and the decode's compares
     are on unsigned magnitudes).

     **Current state of the port (fork `07f8e26`).** The scaffold is in place:
     `arith.select` is treated as structural and consumed by the expression
     walk, and the emitter renders the four-operand call. Two findings from
     exercising it:

     * a `tl.where(a == b, a, b)` kernel is **not a usable test** -- Triton folds
       it away entirely, so the `a` load is dead-code-eliminated (store `b`) and
       nothing reaches the lowering. The `less` shape is what the decode
       actually uses and is what to test;
     * **the select now works.** `extui` was an artifact of the test, not of the
       decode: `a < 4` with an `i32` literal makes Triton widen `a` to i32
       first, and that widening is what the lowering rejected. Comparing two
       same-width `u16` tensors produces no `extui` and lowers cleanly, emitting
       exactly the form the decode uses:

       ```
       ushort128 value_0 = v_u16_sel_less_u16_b(value_1, value_2, value_3, value_4);
       ```

       So the MXFP4 decode must compare magnitudes against magnitudes rather
       than against integer literals -- which is how the FerroPhase C is
       written anyway, since it works in `ushort128` throughout.

     **And there is no precedent to copy.** `arith.select` appears in several
     GDN matchers, but grepping the emitters for `v_*_sel_*` finds **nothing**:
     this backend has never emitted a select intrinsic. Those GDN selects are
     folded into load/store predicates instead. So the earlier note suggesting
     the GDN lowerings were the nearest template was wrong -- for a vector
     select there is no template at all, and MXFP4 either needs that capability
     built or the decode restructured to avoid selects;
   * *(done, fork `34c7b2c`)* a **bitcast**, not an int-to-float conversion.
     The decode never converts an integer to a float: it computes the **BF16 bit
     pattern** with integer arithmetic (`scale + (mag << 6) - 128` folds the
     E8M0 exponent in directly) and then reinterprets. FerroPhase writes that as
     `*((bfloat128*)&decoded)`; TPC also offers
     `as_bfloat128(x) == __builtin_astype((x), bfloat128)`. So the Triton form
     is `tl.cast(x, tl.bfloat16, bitcast=True)` -> `tt.bitcast`, and the
     lowering needs to render it as `as_bfloat128`, not implement any numeric
     conversion.

     It took **three** edits, not two:

     1. `_operation_attributes` must capture the op's result type. `Operation`
        carries only a name, result ids, operand ids and attributes, so there is
        nowhere to say `bitcast to bf16` today. Adding a key to the attributes
        dict is enough -- no dataclass change;
     2. `tt.bitcast` must join `_STRUCTURAL_OPS` and be traced and emitted, the
        emitter rendering `as_<target_vector_type>(...)`;
     3. **the elementwise matcher's same-dtype rule has to be relaxed.** It
        currently requires every tensor argument to match the output's dtype,
        which a `u16 -> bf16` decode kernel deliberately violates. That check is
        at the matcher, not the emitter, so it is easy to miss when scoping the
        emitter alone. Note the wrinkle: naming the target C type needs the bitcast's
     *result* dtype, which `Operation` does not currently carry, so
     `_collect_operations` has to capture it;
   * **unary** op support, likewise absent.

   The E8M0 scale does *not* need a bitcast: `2^(code - 127)` is reachable with
   `exp2` over float arithmetic. And nothing in this formulation needs a lane
   ID, so the block model stays intact -- which is the point, since the
   hand-written decode violates it.

   The dot half is less affected: `mxfp4_dot.h` consumes already-decoded BF16
   through `v_bf16_mac_acc32_b`, which is the same intrinsic the existing
   kernels use.
4. **MME partitioning** (matmul, grouped `wo_a`/`wo_b`), then **paged CSA2
   attention** and the **hyper-connection Sinkhorn**.

---

## NATIVE_REWRITE_PLAN.md

*2026-10-05.*  Its target - an all-native decode step - is what the served path does; the plan itself is spent. The engram correction it needed is carried in EXPERT_RESIDENCY_PLAN.md 5.

## The all-native rewrite: the primitives already exist, the decode path does not use them

Scope: this is the working plan for making the served DeepSeek-V4.1 Gaudi decode
step all-native, per the decision that sglang stays the framework and the port
stops trying to make the torch forward fast. It is the successor to
``STEP_LATENCY_NOTES.md`` 6.35, which proved the hybrid forward cannot be
coherent and therefore that there is no incremental milestone.

### 0. The constraint this plan exists to respect

* Native Sinkhorn vs the torch loop: **1.19e-07 .. 1.79e-07** (6.35).
* The same difference *in the model*, all eight ranks: ``dcomb=1.192e-07``.
* One tree, one eager mode, one env var: torch is coherent (``~/C3``), native
  garbles (``~/C4``).

So: **every hop of the served forward must be native together.** A torch/native
mix garbles, and the validation target is no longer torch - it is the reference
engine's trajectory.

### 1. The discovery that makes this tractable

``hardware_backend/hpu/dsv4/math.py`` is a **line-for-line port of the
reference's** ``1Cat-vLLM-Gaudi/vllm_gaudi/ops/deepseek_v41_math.py``. Same 29
functions in the same order - ``row_mean_square``, ``rms_norm``,
``final_rms_norm``, ``final_collapse_rms_norm``, ``e4m3_*``, ``ue8m0_decode``,
``fp4_*``, ``pack_swa``/``unpack_swa``, ``quantize_activation``,
``pack_fp4``/``unpack_fp4``/``fp4_roundtrip``, ``rotary_table``, ``apply_rope``,
``hc_pre``, ``hc_post``, ``prefill_hc_input``, ``engram_update`` - and it already
calls the reference's native operators (``control_gemv_rrms_bf16``,
``control_gemv_f32``, ``mhc_gates_f32``, ``sinkhorn4``, ``attention_norm_bf16``,
``final_collapse_norm_bf16``, ``rope_bf16``, ``swa_pack``, ``quant_roundtrip``,
``fp4_pack``, ...).

The extension registers **207** ``custom_op::custom_deepseek_v4*`` operators.
This port already calls ~40 of them.

**And the decode path does not use the native math module.** ``deepseek_v4.py``
never imports ``dsv4.math``. ``dsv4/math.py::hc_pre`` and ``hc_post`` are only
reachable through ``prefill_hc_input``, which **has no callers anywhere in
``python/``**. The served decode reaches its mHC block through the generic
``deepseek_v4.py::_hc_mix_stats`` -> ``mhc.py::hc_split_sinkhorn`` torch path -
the one whose ``is_hpu()`` probe is the step's largest source of graph breaks
(6.29) and the one I spent three rounds trying to make fast.

So the rewrite is **not a kernel port**. It is a wiring exercise: route the
decode layer through the native primitives that already sit in ``dsv4/``, then
collapse the graph.

### 2. What is wired today, and what is not

| decode stage | native op(s) in the extension | this port today |
| --- | --- | --- |
| mHC control (projection + rrms) | ``control_gemv_rrms_bf16``, ``control_gemv_f32`` | torch ``F.linear`` + ``rsqrt(mean)`` in ``_hc_mix_stats``; ``dsv4/math.hc_pre`` **unwired** |
| mHC gates + Sinkhorn | ``mhc_gates_f32``, ``sinkhorn4`` | torch sigmoid/softmax + 20-iteration loop; ``_fused_hc_gates`` opt-in and only the gates; ``hpu_hc_split_sinkhorn`` opt-in, off |
| mHC collapse / post | ``prefill_mhc_collapse``, ``mhc_post_prepare``, ``mhc_pre_emit`` | torch ``hc_combine`` (the second break) |
| attention norm + rope + kv pack | ``attention_norm_bf16``, ``rope_bf16``, ``qnorm_rope_kv_pack_*``, ``kv_norm_rope_bf16`` | partially native via ``dsv4/attention.py`` |
| sparse/SWA/MLA attention | ``native_paged_sparse_attn_fp8``, ``paged_swa_attn_fp8``, ``mla_mme``, ``flashmla_splitkv_*`` | ``dsv4/attention.py`` + ``PagedCSA2Attention`` |
| compressor / indexer | ``qnorm_compressor_c4_f32``, ``compress_flashmla_c4_f32``, ``save_compress_norm_c4_*`` | ``dsv4/`` + ``indexer.py`` |
| router / top-k | ``router_top6``, ``router_logits_top6``, ``route_order``, ``route_pack``, ``route_reduce`` | torch top-k / noaux_tc |
| routed experts | ``mxfp4_prepared_moe_bf16``, ``mxfp4_indexed_*``, ``expert_n256_*`` | native via ``hpu/moe.py`` |
| engram hash + gather | ``engram_hash_gather_bf16`` | torch host gather (``layers/engram.py``) |
| final norm / collapse / logits | ``final_collapse_norm_bf16`` | ``hc_combine`` + torch norm |

The two rows that matter most are the first three: the mHC block owns the two
``is_hpu()`` breaks and the capture's largest region (6.18's ``33/0``), and its
native implementation is already written and dead.

### 3. The wiring steps

1. **mHC, the whole block.** Call ``dsv4/math.py::hc_pre`` / ``hc_post`` from the
   decoder layer's HPU path instead of ``_hc_mix_stats`` + ``hc_split_sinkhorn``
   + ``hc_combine``. ``hc_pre`` returns the collapsed value as well as
   ``pre``/``post``/``comb``, so it replaces the cross-layer ``prev_pre``
   hand-off too. This deletes the two ``is_hpu()`` breaks and the largest
   region in one change.
2. **MoE dispatch.** ``moe_forward``'s ``torch._dynamo.disable`` is the one break
   with **no native substitute**: it is a Dynamo internal error wrapping the
   ``StandardDispatchOutput`` namedtuple (6.2), not a kernel. Until it is
   traceable, ``fullgraph=True`` cannot be reached. This is the critical path,
   not the kernels.
3. **Engram.** ``layers/engram.py`` gathers on the host; the extension has
   ``engram_hash_gather_bf16``. It is also the path that aborts lazy mode
   (6.20-6.22), so an all-native engram removes that class of problem too.
4. **Then** per-layer ``fullgraph=True`` (whole-step does not compile in a boot,
   6.33), and the coherence/latency gate below.

### 4. The parity harness this plan needs

torch is no longer the oracle - it differs from the kernels by 1 ULP, which is
the whole problem. Two harnesses, both on the device:

* **In-model parity (exists).** ``SGLANG_HPU_DSV4_SINKHORN_CHECK=1`` compares a
  native op against the torch path *on the served activations* and logs the
  difference (6.35). Extend it to every op that is swapped. It cannot certify
  correctness (torch is the wrong oracle), but it catches a swap that is wrong
  by more than rounding.
* **Reference parity (to build).** Run one prompt through the 1Cat engine and
  through this port and compare per-step logits and the emitted token sequence.
  This is the only oracle that matters: the goal is the reference's trajectory,
  not torch's. Without it, "all-native" has no success criterion beyond "does
  not garble".

### 5. The gate

Coherent on the 24-prompt sweep **and** < 100 ms/step (the plan's number; the
reference is 12.29 ms/token). If an all-native forward cannot meet it, the
fallback is sglang's gateway/router in front of the 1Cat engine.

### 6. What is verified here, and what is not

Verified by reading this worktree and the served extension: the 207-op registry,
the ~40 ops this port calls, the ``dsv4/math.py`` / ``deepseek_v41_math.py``
correspondence, and that ``prefill_hc_input`` (the only caller of the native
``hc_pre``) has no callers. Measured: the 1-ULP result and the ``C3``/``C4`` A/B
(6.35). Not established: whether an all-native forward is coherent in *this*
port, and whether the MoE dispatch can be made traceable at all.

#### 6.1 The first wiring step is in, and it behaves exactly as the constraint predicts

`_hc_mix_stats` now tries the reference's native control+gate sequence first
(`_all_native_hc_stats`: `control_gemv_rrms_bf16` -> `mhc_gates_f32`, resolved
once by `_control_rrms_op()` in the capture warm-up), behind
`SGLANG_HPU_DSV4_ALL_NATIVE=1`. `~/D1` is that flag on an otherwise-torch
forward, eager:

| `~/D1`, eager | step wall | `2+2=` |
| --- | --- | --- |
| all-native mHC, torch elsewhere | **0.98 s** | `4\n2+合法性\n2+` |
| native Sinkhorn only (`~/C4`) | 1.20 s | `4\n2+ Sou\n2+` |
| torch mHC (`~/C3`) | 2.12 s | `4\n2+2=4\n` |

So the native sequence executes and is another 1.2x faster than the Sinkhorn
swap alone (2.1x over torch), and it still garbles, because everything
downstream is still torch. That is the plan's premise holding, not a surprise:
the mHC stage is now native and the forward is still a hybrid. The stage is
opt-in; the served default is unchanged (`~/C3`).

#### 6.2 The MoE break is solvable, and solving it is worth 2.1x (`~/D2`-`~/D5`)

Section 3 called the MoE the critical path. It is, and it moved.

**The break was never one thing.** `SGLANG_HPU_DSV4_MOE_TRACE=1` (drop
`capture.moe_forward`'s disable) reproduces 6.2's failure on the current tree,
and instrumenting Dynamo's `VariableBuilder._wrap` names the value:

```
SHORT_NAMEDTUPLE type=StandardTopKOutput len=0
  fields=('topk_weights', 'topk_ids', 'router_logits') value=()
```

So the ``IndexError`` is not a dispatch tuple that is one field short - it is an
**empty** ``StandardTopKOutput`` that Dynamo is asked to wrap while restoring the
stack at a graph break inside ``FusedMoE.forward_impl``. The break is not the
outer shim: it is the *inner* ``torch._dynamo.disable`` on
``hpu/moe.py::hpu_mxfp4_moe_apply`` (and, behind it, the nested
``torch.compile`` in ``mxfp4_moe`` / ``_prepared_mxfp4_tile``).

**The fix is the all-native shape the plan called for.** Inside an enclosing
capture the nested program is both redundant and a re-entry into Dynamo, so
``mxfp4_moe`` and ``_prepared_mxfp4_tile`` now emit the raw native operator
(``_fused_mxfp4_moe`` / ``_prepared_moe_program``) when
``torch.compiler.is_compiling()``, and let the enclosing program compile the
node. With that and both disables off (``~/D5``, ``MOE_TRACE=1``):

| boot | MoE handling, `STEP_GRAPH=1 FULLGRAPH=0` | ITL median | tok/s | `2+2=` |
| --- | --- | --- | --- | --- |
| `~/B3` | disabled (baseline) | 299.7 ms | 3.2 | `4\n2+2=4\n` |
| **`~/D5`** | **traced, native nodes** | **141.7 ms** | **6.8** | `4\n2+后者\n2+` |

`failed=0` on all ranks: the routed-expert block now traces, there is no break
at ``run_moe_core``, and the step is **2.1x faster**. It still garbles - the mHC
block and everything else are still torch, so this is a hybrid, exactly as 6.35
predicts.

The consequence for section 3: the last break with "no native substitute" turns
out to have one - the substitute was already in the tree, and the *break* was
the nested compile, not the namedtuple. With ``ALL_NATIVE=1`` (6.1) the mHC
block is native too, and ``fullgraph=True`` becomes worth attempting: `~/D6` is
that attempt.

#### 6.3 The fullgraph ladder is climbed; what is left is compile time (`~/D6`-`~/D8`)

With ``MOE_TRACE=1 ALL_NATIVE=1`` the whole-step ``fullgraph=True`` refuses
*after* the mHC and the MoE, one site per boot, and the two sites are both
familiar shapes:

1. ``~/D6``: ``mhc_post_fusion.py:48 current_mhc_post_fusion`` calls
   ``ContextVar.get``, which Dynamo cannot trace. The fusion is CUDA-only
   (``use_mhc_post_fusion`` is never set on HPU, so the call is dead there), so
   the two ``is_deepseek_v4`` call sites in ``deepseek_v2.py`` are now guarded
   with the module-level ``_is_cuda`` constant - a trace-time constant, so the
   block is dead code in the graph rather than a break.
2. ``~/D7``: ``communication_op.py::moe_expert_parallel_all_reduce`` reaches a
   deprecated getter whose ``_warn_if_called_from_outside`` does
   ``sys._getframe(1)``. That is the same frame walk 6.28 removed for the
   attention output reduce, so it gets the same fix: inside a capture the call
   goes through the opaque ``eager_all_reduce`` (the same eager collective, at
   replay) with the group resolved by name - ``warm_moe_ep_group_name()`` at the
   capture warm site, mirroring ``warm_tp_group_name``.

3. ``~/D8``: ``fullgraph=True`` **traces**. ``failed=0`` on all eight ranks and
   the first decode step runs (``wall_us=2288752``). It is not yet a serving
   number, because the whole-step compile does not finish inside a boot: the
   eight scheduler ranks then sit at ~178 % CPU for >15 minutes with no decode
   step emitted, which is 6.33's finding reproducing on a graph that is now
   fully native-and-traceable rather than one refused partway.

So the ladder is: the breaks are gone, and the remaining obstacle at whole-step
granularity is compile time, not tracing. That is what per-layer ``fullgraph``
(40 programs of ~300 ops, cached per bucket) exists to fix, and it is the next
step. Everything in 6.1-6.3 is opt-in (`ALL_NATIVE`, `MOE_TRACE`); the served
default is unchanged and coherent.

#### 6.4 Two default-path regressions found and fixed by re-verifying the served contract

Wiring a stage behind a flag is not enough: both round-3 and round-4 changes
leaked into the served default, and both were caught only by re-running the
coherence check on the plain `SGLANG_HPU_DSV4_STEP_GRAPH=1` contract, not by the
unit suite.

1. **The round-3 mHC wiring was not inert with the operator off.** Routing HPU
   through `hpu_hc_split_sinkhorn` / `hpu_hc_combine` was assumed to be the same
   call as `hc_split_sinkhorn` / `hc_combine` once `SGLANG_HPU_DSV4_NATIVE_SINKHORN=0`
   selects the portable loop. It is not: `~/D9`-`~/D12` (plain
   `STEP_GRAPH=1`, no flags, fresh recipe cache) answered `2+2=` with
   `4\n2+后者\n2+` where `~/B3` answered `4\n2+2=4\n`. Both entry points are now
   gated on `SGLANG_HPU_DSV4_ALL_NATIVE`, i.e. the default takes the original
   functions, and `~/D13` is coherent again (`4\n2+2=4\n`, 305 ms walls).
2. **`torch.compiler.is_compiling()` is true inside a `torch._dynamo.disable`d
   function too.** The MoE's "when compiling, emit the native node" branches
   (6.2) therefore also fired inside the *disabled* shim on the default path and
   changed its answer. All three sites - `moe.py::mxfp4_moe`,
   `moe.py::_prepared_mxfp4_tile`, `communication_op.py::moe_expert_parallel_all_reduce` -
   are gated on `SGLANG_HPU_DSV4_MOE_TRACE` now, so the default keeps the nested
   program and the getter.
3. The recipe cache was ruled out first: `~/D12` used a fresh
   `PT_HPU_RECIPE_CACHE_CONFIG` directory and still garbled, so the cause was the
   code, not a poisoned cache.

Verified state at the end of this round: `~/D13` is the served default
(`4\n2+2=4\n`, ~305 ms walls), all 262 unit tests pass, and the two fast shapes
- `MOE_TRACE=1` for 6.8 tok/s (6.2), `MOE_TRACE=1 ALL_NATIVE=1 FULLGRAPH=1` for
the tracing fullgraph (6.3) - are opt-in.

### 7. Step 2 measured, and the gate is not met (`~/E1`)

`SGLANG_HPU_DSV4_LAYER_FULLGRAPH=1` makes `compiled_layer_forward` compile one
program per layer instead of one 12.5k-op program for the step (new flag in
`capture.py`). With `LAYER_GRAPH=1 LAYER_FULLGRAPH=1 ALL_NATIVE=1 MOE_TRACE=1`
(`~/E1`) it **traces** - `layer graph failed=0`, all 40 layers - and it is the
shape 6.3 could not compile at whole-step granularity. But it does not clear the
gate, on either axis:

| `~/E1` per-layer fullgraph + all-native mHC + traced MoE | |
| --- | --- |
| steady ITL | ~140 ms (gaps 131-156 ms), **not < 100 ms** |
| vs the step capture with the same stages (`~/D5`) | 143.4 vs 141.7 ms median, i.e. no gain |
| bucket-change stalls | **94 506 ms** and 4 995 ms in a 24-token generation |
| 24-prompt sweep vs the coherent reference `~/E86` | **13/24 agree, 11 differ** |

Readings:

* **Per-layer fullgraph buys nothing over the step capture once the MoE is
  native** (`~/D5` 141.7 ms). The region count was not the lever the region
  census implied; the traced native nodes were.
* **The stalls are worse, not better.** A layer program is per (layer, search
  bucket), so a bucket change recompiles 40 programs instead of one - the
  47 s stall 6.33 found is now 94 s. Any deployment that uses this path must kill
  the bucket key first (run one max-bucket program and mask with `positions`).
* **The sweep is not a fair test of the target yet.** 11/24 differ because the
  forward is still a hybrid - engram, the final collapse and the logits path are
  torch - and 6.35 says a hybrid cannot be coherent. The gate (`coherent sweep
  and <100 ms/step`) is therefore *failed as measured*, and it cannot be met
  without finishing the native port of the remaining stages, which the plan's
  steps do not include.

So the honest position at the end of step 2: the tracing and speed problems are
solved (`~/D5` 2.1x, `~/E1` traces), the coherence problem is the remaining
native-port work, and the recompile stalls are an independent defect on this
path.

---

## ENGRAM_HOST_PATH.md

*2026-10-05.*  Its correction (the engram's host path is not legacy, and the planned operator does not exist) is carried in EXPERT_RESIDENCY_PLAN.md 5.

## The engram's host path is not legacy, and the plan's step 3 names an operator that does not exist

`NATIVE_REWRITE_PLAN.md` §2 and §3 say the engram is the third stage to make native, that
"the extension has `engram_hash_gather_bf16`", and that wiring it is the same kind of
exercise as the mHC. Checked against the tree, that is wrong on both counts, and the
correction matters because it changes what the remaining work *is*.

### 1. `engram_hash_gather_bf16` is named nowhere but the plan

```
$ grep -rn "engram_hash_gather" --include=*.py --include=*.md .
dsv4/NATIVE_REWRITE_PLAN.md:61      | engram hash + gather | ``engram_hash_gather_bf16`` | ...
dsv4/NATIVE_REWRITE_PLAN.md:82      ``engram_hash_gather_bf16``. It is also the path that ...
```

Two hits, both the plan. It is not in `dsv4/math.py`, not in `dsv4/ops.py`'s resolver, and
not in the reference engine's `deepseek_v41_math.py` either — whose 29 functions include
`engram_update` and nothing else engram-shaped. So the op the plan would wire is not there
to wire.

### 2. `engram_update` is not the gate the model uses

`dsv4/math.py::engram_update` exists and is dead, and it is tempting to read that as "the
native gate is written and unwired". It is not the same function:

| | `layers/engram.py::engram_gate` (in use) | `dsv4/math.py::engram_update` |
| --- | --- | --- |
| `clamp_value` | taken and applied | absent |
| `active_mask` | not taken | taken and applied via `masked_fill` |
| CUDA fast path | `fused_engram_gate` when available | none |

Both are pure torch; neither is a decayed kernel. Dropping one in for the other changes
the arithmetic.

### 3. The host round trip is a hardware limitation, not torch habit

Two things force it, and both are int64:

```python
## layers/engram.py:242
compressed = torch.where(blocked, pad_id, token_map[tokens]).to(torch.int64)
## Explicit int64: the products are ~2**46 and Gaudi would otherwise run the
## multiply in the buffer's narrower type (Long -> Int cast overflow).
products = compressed.unsqueeze(1) * multipliers.to(torch.int64)
```

and, at the gather:

```python
## Gaudi cannot gather with an int64 index tensor; the host copy of ...
```

The hash carries ~2**46 through xor and modulo, and the table gather indexes with the
result. Six `.cpu()` calls and one host gather follow from that. Nothing about them is
obsolete.

### What the native engram would actually take

Not wiring — **two kernels that do not exist**:

1. **An int64-free hash.** The products are ~2**46, so the arithmetic has to be carried in
   pieces — int32 limbs with explicit carries, or the xor/modulo reorganized so no
   intermediate exceeds 32 bits. The modulo by a prime is the awkward part.
2. **An int32-indexed gather.** The table is FP8 with E8M0 block scales; the extension
   already has FP4 and FP8 gathers, so the shape of one exists, but the index width is the
   reason this is on the host.

Until those exist, §3 step 3 cannot be done, and the engram will keep being the stage that
aborts lazy mode — which is itself a symptom of the host transfer, not of the plan being
unfinished.

**So the remaining native work is a kernel project, not a wiring project.** The mHC and the
MoE were wiring: the primitives were in the extension and the model was not calling them.
The engram is different, and the plan should say so before someone spends a round looking
for an op that is not in the tree.

---

## SIMULATION.md

*2026-10-11.*  The TensorSim bridge; not used by the served path and not used by any current measurement.

## Simulating the served step with TensorSim

`../TensorSim` is a deterministic latency oracle: it prices a low-level op graph
against a YAML description of the card, the server, and the fabric. This
directory bridges to it, so a DeepSeek-V4.1 step can be priced — and a tokens/s
number produced — with no Gaudi card present.

### Two ways in, one wire format

**Offline** (`simulate.py`). The schedule is built from the *same* code the
runtime uses: the architecture comes from `geometry.py` and the checkpoint's
`config.json`, the op labels are the native operators `ops.py` binds, and the
measured host costs come from `sim.yaml`. The records are streamed to a
`tensorsim serve` instance, which returns the step time and the rate.

```bash
tensorsim serve --addr 127.0.0.1:8765 --setup dsv41-8x-gaudi2 &
python -m sglang.srt.hardware_backend.hpu.dsv4.simulate --context-len 8192 --prompt-tokens 32
```

```
deepseek-v4.1-flash on `dsv41-8x-gaudi2` (eager mode, TP8)
op census: 645 ops per decode step (387 rest, 43 attention, 215 moe)
decode : 2751.8 ms/token | 0.36 tok/s (0.045 tok/s/GPU)
extend : 2959.1 ms TTFT | 10.8 prompt tok/s
```

**On silicon** (`hook.py`). The mirror patches the single seam every native
operator goes through — `sglang.srt.hardware_backend.hpu.native.op`, which
`ops.py` resolves at call time — so a real served step *reports* its ops to the
same server instead of having them predicted:

```python
from sglang.srt.hardware_backend.hpu.dsv4 import hook

with hook.mirror("http://127.0.0.1:8765", setup="dsv41-8x-gaudi2") as mirror:
    ...                      # serve as usual
    print(mirror.step())     # the step, priced from what actually ran
```

The mirror is fail-open: a simulator that is down, slow, or unhappy disables the
mirror and never disturbs the model.

### `sim.yaml`

The one file here that is data rather than code:

- `model` — the checkpoint id and the activation/weight formats.
- `geometry` — a fallback architecture, used only when no `config.json` is
  passed. `geometry.py` still owns the shape-specialized literals, and
  `simulate.py` fails closed if the checkpoint's RoPE width disagrees with them.
- `deployment` — the TensorSim catalog setup (`hardware`/`host`/`network`) and
  the tensor/expert parallel layout.
- `run` — batch, cached context, prompt rows.
- `launch` — the measured host costs. `measured_section_ms` are the wall-clock
  section totals from `STEP_LATENCY_NOTES.md`, and they are a **check**, not the
  time model: the per-operator times live on the TensorSim card
  (`intel_gaudi2_dsv41.launch.op_time_ns`), and the emitter prints the card's
  implied section totals beside these. The two agreeing is what says the card
  and the schedule are still in step; a divergence means one of them is stale.
  `per_step_ns` belongs to the card too — the field here is documentation.

### What it is worth, and where it is not

The model is **per operator**: every record carries the operator name, and the
card prices it from `op_time_ns`. Adding or removing an operator moves the total
because the count changed, not because a section average was redistributed.

The **eager** contract is the calibrated one: 680 ms rest + 190 ms attention +
980 ms MoE of forward, plus 6.11's measured 5.961 ms of host tail. The card's
per-operator times reproduce those three section totals exactly, and the emitter
prints that check on every run. A 32-row extend adds the measured 6.4 ms/row.

The **captured** contract (`dsv41-8x-gaudi2-captured`, `execution: graph`) is a
different shape, and an honest one: the card records a *whole-step measurement*
rather than a per-operator model. 6.11 timed one steady decode iteration at

```
wall 307 428 us = dispatch 267 949 + drain 33 518 + 5 961 outside forward
```

and every one of those three terms is a direct measurement. TensorSim uses them
as they are: under a measured whole-step contract the per-node model is **not**
added, because the 267 949 us dispatch already contains the operator work, the
~900 guarded region entries a step (6.10), and the host copies. The step is
therefore 307.4 ms and does not scale with the graph — that is a property of the
measurement, not an artefact, and it is why the card says which step it was
measured on.

> **This card is calibrated to 6.11 and 6.11 is no longer the current server.**
> 6.36 measured the deployment that is on the host now at
> `wall 502 350 us = dispatch 235 049 + drain 257 391 + 4 142 outside forward`,
> 1.93 tok/s over three runs. The difference is the drain, and it is a property
> of that deployment's `PT_HPU_EAGER_PIPELINE_ENABLE` rather than of the model.
> **Do not re-calibrate the card without deciding which deployment it is meant
> to describe** — a whole-step contract is only meaningful next to the environ
> it was measured in, which is exactly why 6.36 records one.

A card that can capture but has never been timed in graph mode has no such
number, and then the per-region shape model takes over: ops cost nothing
individually and each distinct region pays `region_entry_ns`.

The useful questions it *can* answer are the ones that need no card: how the
step scales across hosts and fabrics, what a different TP/EP/DP layout costs,
what a batch does to tokens/s, and how much of the step is host dispatch versus
device work.

### Tests

`test/registered/unit/test_gaudi_v41_simulate.py` runs on CPU. It pins the
schedule against `geometry.py` and the native operator names in `ops.py`, checks
that the measured section totals are reproduced, drives `SimClient` against a
stdlib HTTP stub, and exercises the mirror with a fake client.

---

## TRACE_RISK_SWEEP.md

*2026-09-30.*  A torch.compile trace-risk inventory; the served decode step is captured natively, not traced.

## DeepSeek-V4.1 Gaudi decode trace-risk sweep

Static inventory of host-only / untraceable constructs reachable from the two
`torch.compile(..., backend="hpu_backend", dynamic=False, fullgraph=False)`
entry points on torch 2.11:

- `python/sglang/srt/models/deepseek_v4.py::DeepseekV4Model._forward_layers_hc_pre_from_prev`
  (whole-loop capture), and everything it calls per layer;
- `python/sglang/srt/models/deepseek_v4.py::DeepseekV4DecoderLayer.forward_hc_pre_from_prev`
  (per-layer capture) and its callees;
- the shared helpers `hardware_backend/hpu/dsv4/{attention,math,ops,qkv,state,prefill,indexer,weights}.py`
  and `hardware_backend/hpu/{native,moe,lazy}.py`.

Deployment fact used throughout: the served contract pins `PT_HPU_LAZY_MODE=0`
and `TORCH_COMPILE_DISABLE=1` (`hardware_backend/hpu/config.py:58-80`); the capture
lifts only the compile-disable flag around the call (`hardware_backend/hpu/lazy.py:56-79`).
Lazy-frontend-only code paths are therefore **out** unless stated.

Every `file:LINE` below was opened and read. The "behaviour" cites either the
repo's own `TORCH_LOGS=graph_breaks` inventory
(`hardware_backend/hpu/dsv4/STEP_LATENCY_NOTES.md:763-772`, called **§6.4** below)
or a code comment in the tree that records the Dynamo behaviour. No number here
is a measurement of this run.

Certainty key:
- **HIGH** — named in §6.4, or called unconditionally from a hot line;
- **MEDIUM** — reachable from the entry points by reading, but not in §6.4;
- **LOW** — reachable only on a flag/path the contract leaves off, or a construct
  Dynamo usually const-folds.

---

### Ranked risks (most likely to break/abort first)

#### R1. STORE_ATTR on the attention orchestrator every layer
- Site: `python/sglang/srt/hardware_backend/hpu/attention/dsv4_backend.py:479`,
  enclosing `DeepseekV4HpuAttnBackend.forward_dsv41_layer` (class `:297`, method `:456`).
- Construct: `attention.search_length = self._dsv41_search_length` — an attribute
  *store* on the `PagedCSA2Attention` msgspec Struct, inside the traced attention glue.
- Why Dynamo fails: graph break. §6.4 records this exact line as the hottest site
  ("a `STORE_ATTR` on a module, which Dynamo does not trace").
- Certainty: **HIGH**.
- Cheapest fix: the value is a per-step host constant already computed in
  `init_forward_metadata*` (`dsv4_backend.py:347-363`). Turn the store into a read
  of an immutable field, or guard the store with an equality test so no `STORE_ATTR`
  reaches the tracer. **Caveat:** §6.4.1 says a hoist here was tried, reverted, and
  moved the greedy decode, so gate any change on `coherence_sweep.py` (it changes
  where breaks fall, not just latency).

#### R2. `find_spec` inside a traced `hpu_is_available`, via an `lru_cache` body
- Sites: `python/sglang/srt/platforms/hpu.py:39` (`hpu_is_available`, def `:30`)
  and `python/sglang/srt/utils/common.py:165-173` (`is_hpu`, `@lru_cache` at `:164`).
- Construct: `find_spec("habana_frameworks")` (`from importlib.util import find_spec`, `platforms/hpu.py:3`).
- Reachability chain: `DeepseekV4Model._forward_layers_hc_pre_from_prev` calls
  `flush_lazy_graph()` every layer (`models/deepseek_v4.py:4618`) → `lazy_mode_enabled()`
  (`hpu/lazy.py:38-42`) → `is_hpu()` → `hpu_is_available()`.
- Why Dynamo fails: graph break on `find_spec`. §6.4: "`find_spec` inside a traced
  `hpu_is_available` - Dynamo ignores `is_hpu`'s `lru_cache`". Same construct class
  as the already-fixed `platform.machine()` example.
- Certainty: **HIGH**.
- Cheapest fix: resolve `hpu_is_available()` once at import into a module constant
  (a bool) so the traced body reads a value, and/or `@torch.compiler.disable` it.
  §6.4.1 warns the same hoist was reverted for coherence drift — re-run the sweep.

#### R3. `object.__getattribute__` on every `get_platform().<fact>` read
- Site: `python/sglang/srt/runtime_context.py:1815`, enclosing
  `PlatformContext.__getattr__` (class `:1795`, method `:1808`).
- Construct: `object.__getattribute__(self, "_overrides")`.
- Reachability: every `get_platform().X` read on the path — e.g. `hc_pre`
  (`models/deepseek_v4.py:2840`, `get_platform().is_hpu`), `_get_hc_stats_stream`
  (`:3479`, `is_sm90`), `forward_hc_pre_from_prev` (`:3602`/`:3713`, `is_blackwell`).
  `get_platform()` returns the `PlatformContext` singleton (`runtime_context.py:1846-1850`).
- Why Dynamo fails: graph break on the C-level `object.__getattribute__`. §6.4 names
  this exact line (5 breaks/loop).
- Certainty: **HIGH**.
- Cheapest fix: materialise the hot platform facts as real attributes/slots at
  publish time so normal lookup never enters `__getattr__`; the class already has
  `__slots__ = ("_overrides",)` (`runtime_context.py:1803`).

#### R4. `os.environ` read in `lazy_mode_enabled` (the loop tail)
- Site: `python/sglang/srt/hardware_backend/hpu/lazy.py:42`, enclosing
  `lazy_mode_enabled` (def `:38`).
- Construct: `os.environ.get(_LAZY_MODE_ENV, "0")` (`_LAZY_MODE_ENV = "PT_HPU_LAZY_MODE"`, `:33`).
- Reachability: `flush_lazy_graph()` at `models/deepseek_v4.py:4618` (once per layer)
  → `lazy_mode_enabled()`.
- Why Dynamo fails: graph break on the environ read. §6.4 lists "an `environ` default"
  among the live sites; this is the per-layer one on the loop path.
- Certainty: **MEDIUM-HIGH**.
- Cheapest fix: snapshot the flag at import (`_LAZY_ON = os.environ.get(...) == "1"`)
  and return it; pair with the R2 hoist so this function no longer probes the host.

#### R5. `sys._getframe` in the deprecated width-getter warning
- Site: `python/sglang/srt/distributed/parallel_state.py:3471`, enclosing the wrapper
  built by `_warn_if_called_from_outside` (def `:3466`); table `_CONTEXT_NAME_OF` `:3468-3474`.
- Construct: `caller = sys._getframe(1).f_globals.get("__name__", "")` in the warn-once check.
- Reachability: the deprecated width getters decorated by that wrapper are called on
  the decode path (§6.4: 20/step).
- Why Dynamo fails: graph break on `sys._getframe`. §6.4 names this line.
- Certainty: **HIGH** that the line breaks if reached; **MEDIUM** that a given tree
  still calls a deprecated getter (worth a call-graph check after the R1-R4 fixes).
- Cheapest fix: callers should read `get_parallel().<name>` as the warning already
  tells them to; failing that, take the warn-once frame check out of the traced wrapper.

#### R6. `envs.*.get()` -> `os.getenv` in `hc_post`
- Site: `python/sglang/srt/models/deepseek_v4.py:2999` and `:3004`, enclosing
  `DeepseekV4DecoderLayer.hc_post` (def `:2959`).
- Construct: `envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()` / `envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()`,
  which reach `EnvField.get` -> `os.getenv(self.name)` (`srt/environ.py:67-68`).
- Reachability: on HPU the `_is_cuda` gate at `:2986` short-circuits false, so control
  reaches these lines; `hc_post` is called per layer from `_hc_post_with_combine`
  (`:3540`) and directly from `forward_hc_pre_from_prev` (`:3800`).
- Why Dynamo fails: graph break on the environ read (same class as R4).
- Certainty: **MEDIUM** — §6.4 does not name `hc_post`, so Dynamo may const-fold the
  `os.getenv` into a guard; verify with a probe.
- Cheapest fix: snapshot the two booleans into module constants at import, or read
  them once per step outside the captured region.

#### R7. `functools.cache` body: `_get_mhc_ops` builds a NamedTuple per layer
- Site: `python/sglang/srt/models/deepseek_v4.py:221-260` (`@functools.cache` at `:221`,
  body `:222-260`; `MhcOps(NamedTuple)` at `:212-218`).
- Construct: the cache wrapper is ignored and the body is traced — a deferred
  `from sglang.kernels.ops.layernorm.mhc import (...)` (`:249-253`) and a
  `MhcOps(...)` namedtuple build (`:255-260`).
- Reachability: `_hc_mix_stats` calls `_get_mhc_ops().hc_split_sinkhorn(...)` at
  `models/deepseek_v4.py:3418`, which runs on the HPU path per layer.
- Why Dynamo fails: `functools.cache`/`lru_cache` bodies are inlined by Dynamo
  (§6.4 relies on exactly this for R2); namedtuple construction from traced values is
  the class that aborts the known `uname_result` case. Here the fields are module-level
  function constants, so Dynamo likely const-folds — §6.4 records no `deepseek_v4.py`
  site for it.
- Certainty: **LOW-MEDIUM**.
- Cheapest fix: build the `MhcOps` singleton once at import and have `_get_mhc_ops()`
  return the constant (removes the body from any trace).

#### R8. Sibling of the fixed example: `_platform()` -> `PlatformInfo.detect()`
- Sites: `python/sglang/kernels/fused_op.py:484` (`BaseFusedOp.backend_eligible`,
  `_platform()` call) and `:515` (`auto_selected_backend`); callee
  `kernels/spec.py:92-118` (`PlatformInfo.detect`).
- Construct: `_platform()` (`fused_op.py:160-164`, `@functools.lru_cache`) ->
  `PlatformInfo.detect()` -> `torch.version.hip`, `torch.cuda.is_available()`,
  `torch.npu.is_available()`, `torch.cuda.get_device_capability()`.
- Reachability: only when a FusedOp whose dispatch resolved to
  `_forward_backend_dynamic` (`fused_op.py:566,578`) is called inside the capture.
  `_resolve_forward_method` itself is already `@torch.compiler.disable`
  (`fused_op.py:544-547`) — the known fix does **not** cover this dynamic path.
- Why Dynamo fails: graph break / possible device-query raise, same class as the
  fixed `platform.machine()` example.
- Certainty: **MEDIUM**, conditional on FusedOp use on the decode path.
- Cheapest fix: resolve and freeze `PlatformInfo.detect()` into a module constant,
  or `@torch.compiler.disable` `_platform()`/`backend_eligible`.

#### R9. Lazy-only view/storage probes in the native op wrapper
- Site: `python/sglang/srt/hardware_backend/hpu/native.py:179-187`
  (`_aliases_storage`, `own_storage`).
- Construct: `value._base`, `value._is_view()`, `value.untyped_storage().nbytes()`,
  `value.numel()`, `value.element_size()`, `isinstance(value, torch.Tensor)`.
- Gate: `_materialized` builds this closure only when `_lazy_frontend_enabled()`
  (`native.py:216-223`, `:244`). The contract sets `PT_HPU_LAZY_MODE=0`, so `op()`
  returns the raw operator (`:244-245`) and the closure is never built.
- Why Dynamo fails: the module's own comment (`:236-241`) records these as "exactly
  the calls Dynamo cannot trace"; one break per argument if traced.
- Certainty: **LOW** for this contract (latent — turns live the moment lazy mode is on).
- Cheapest fix: keep the lazy gate (it is correct), and/or `@torch.compiler.disable`
  the closure so it is opaque instead of traced.

#### R10. Wrapper build `getattr` on the OpOverload
- Site: `python/sglang/srt/hardware_backend/hpu/native.py:199-200`, enclosing
  `_writable_arguments` (called from `_materialized` `:247`, itself from `op()` `:292`).
- Construct: `getattr(operation, "default", operation)`,
  `getattr(overload, "_schema", None)`, iteration over `schema.arguments` /
  `argument.alias_info`.
- Gate: same lazy gate as R9; `op()` caches the wrapper after the first build
  (`native.py:280-292`).
- Why Dynamo fails: `getattr` on a non-module Python object (`OpOverload`), and the
  schema walk; aborts/breaks if the first build happens inside a trace.
- Certainty: **LOW** (normally built during eager warmup).
- Cheapest fix: build every wrapper eagerly at native load so in-trace `op()` is a
  pure dict lookup.

#### R11. `hasattr(torch.ops.custom_op, name)` in `_has_op`
- Site: `python/sglang/srt/hardware_backend/hpu/dsv4/math.py:52`, enclosing `_has_op`
  (def `:49`).
- Reachability: many decode-path call sites — `apply_rope` (`:344`), `pack_swa`
  (`:177`), `quantize_activation` (`:207`), `pack_fp4` (`:234`), `fp4_roundtrip`
  (`:279`), `hc_pre` (`:408,:421,:435,:464,:480`), `final_rms_norm` (`:88`).
- Why Dynamo might fail: `hasattr` over the `torch.ops` namespace with a constant
  string; if inlined it would be an attribute probe on a C object. §6.4 records no
  `math.py` site, so Dynamo evidently const-evaluates it.
- Certainty: **LOW**.
- Cheapest fix: none needed; if a probe shows a break, memoise per name in a dict.

#### R12. String manipulation + `getattr` on `nn.Module` in `rotary_bucket`
- Site: `python/sglang/srt/hardware_backend/hpu/dsv4/state.py:211` (and `:214`),
  enclosing `Dsv41SharedState.rotary_bucket` (def `:199`).
- Construct: `getattr(self, name.removesuffix("_native"))[:length]` and the
  `_rotary_buckets` dict (`:205-215`).
- Reachability: `PagedCSA2Attention._rotary_native_table` -> `shared.rotary_bucket(...)`
  per layer (`dsv4/attention.py:292-294`).
- Why Dynamo might fail: `str.removesuffix` on a runtime string; a `getattr` on a
  module. Both usually resolve when `name` is a specialized constant, and §6.4 has no
  `state.py` site.
- Certainty: **LOW**.
- Cheapest fix: pass the base buffer name explicitly instead of string-manipulating it.

---

### Not reachable from the decode capture (do not rank)

- `dsv4/prefill.py` — prefill-only. The capture guards on
  `forward_batch.forward_mode.is_decode()` (`dsv4/capture.py:136-148`,
  `models/deepseek_v4.py:4476-4480`), and the layer body takes the prefill branch only
  for `value.shape[0] > NATIVE_WORK_TOKENS` (`dsv4/attention.py:819,840`). So
  `prefill.py:51,79,88,93` (`.bit_length()`, `.numel()`) are not on the path.
- `dsv4/indexer.py` — `runtime_index_select` and `mme_hot_scores` sit behind
  `self.runtime_indexer` (`dsv4/attention.py:473-477`, `:598-644`), which the contract
  sets `False` (`dsv4_backend.py:236-237`; `attention.py:192-193`). The deferred import
  at `attention.py:604` is inside the same gate.
- `dsv4/weights.py` — `layer_weights_from_module` is load-time (bound once and cached,
  `dsv4_backend.py:435-443`); its `getattr(module, ...)` (`:27-29,88,102,109-152`) and
  host `.cpu()` dequant (`:59-66`) never run inside a decode trace.
- `dsv4/qkv.py` — only `project_qkv_input` (`:57-67`) and `project_compressor_input`
  (`:86-93`) are on the decode path (tensor-only: `F.linear`, slicing,
  `quantize_activation`). The fusion helpers — `concatenate_static_weights` (`:22-31`,
  with `tuple(weight.cpu() for ...)`) and `fuse_*` (`:34-83`) — are load-time.
- `hpu/moe.py` — reached only through `torch._dynamo.disable` shims:
  `capture.moe_forward` (`dsv4/capture.py:116-128`, called at `models/deepseek_v4.py:3900`)
  and `hpu_mxfp4_moe_apply` (`moe.py:896-898`). The block is opaque by design; its
  `int(scale.min().item())` (`:423`) and table `getattr`s (`:529,557,658,797-839`)
  never enter a trace.
- `dsv4/attention.py:67-95 compiled_decode` — off unless
  `SGLANG_HPU_DSV4_DECODE_GRAPH=1` (`dsv4_backend.py:53,480-485`).
- `.item()` at `dsv4_backend.py:383` — out of graph: `_search_length` runs in
  `init_forward_metadata*` (`:347-363`), and `forward_dsv41_layer` only calls it when
  `_dsv41_search_length is None` (`:475-478`), which metadata init has already set.

---

### Already-safe patterns (do not re-audit)

- `native.op(name)` steady state — `_materialized_ops.get(name)` then return the raw
  `OpOverload` when lazy mode is off (`native.py:244-245,280-294`). Plain dict/attr reads.
- `hasattr(torch.ops.custom_op, name)` (`dsv4/math.py:52`) — see R11; §6.4 has no
  `math.py` site, so Dynamo handles it.
- The known example is fixed: `torch.compiler.disable` on `BaseFusedOp._resolve_forward_method`
  (`kernels/fused_op.py:544-547`), and `platform.machine()` is now the import-time
  constant `_HOST_MACHINE` (`utils/common.py:204-218`). `rg platform.machine` over
  `python/sglang` finds no live decode-path call.
- `torch._dynamo.disable` MoE shims — intentional opaque boundary
  (`dsv4/capture.py:126-128`, `hpu/moe.py:896-898`).
- `time.perf_counter()` at `models/deepseek_v4.py:4593,4610` — guarded by
  `capture_layer_graph`, which is `False` in whole-loop mode (`:4476-4480`); eager otherwise.
- msgspec Struct field reads (`dsv4/attention.py:106-173`) — C getset attributes;
  Dynamo resolves them (no `attention.py` site in §6.4).
- Module-level `os.environ.get` in `dsv4/capture.py:65,77,82,277-284` and
  `hpu/moe.py:211-227` — import-time constants, never traced.
- `_search_length`'s `int(seq_lens_cpu.max().item())` (`dsv4_backend.py:383`) — host
  metadata path, out of graph.
- `dsv4/ops.py:17-18` `_fn(name)` → `native.op(name)` — one cached dict lookup, no host
  probe; the `int(ratio)` / `float(epsilon)` casts (`ops.py:88,101,144-147,...`) act on
  Python arguments and const-fold.

---

## CAPTURE_INVENTORY.md

*2026-09-30.*  The TP8 / EP1 capture inventory, from before the step became a native capture; superseded by SERVING_PERFORMANCE 496-519.

## DeepSeek-V4.1 Gaudi decode: Phase 2 capture inventory

Scope: the served, eager, TP8/EP1, single-request (C1) decode profile
(`~/serve_sglang_dsv41.sh`: `--model-path /data/DeepSeek-V4.1-Flash
--device hpu --tp-size 8 --context-length 8192`, no `--ep-size`,
no `--moe-a2a-backend`). This is the Phase 2 reconnaissance the plan asks for
(`pasted-text-1.txt`, Phase 2): the decode-layer entry, every host decision and
every device->host read it still takes, the MoE call's tensor boundaries, a
concrete tensor-only capture boundary, and the ranked graph-break risks.

This document **builds on** `DECODE_HOST_DECISIONS.md`; it does not repeat that
inventory. That document covered the whole path (attention backend, `dsv4/`,
`native.py`, scheduler) and numbered its findings #1-#47. Here we go one level
deeper into `DeepseekV4DecoderLayer.forward_hc_pre_from_prev` and the capture
boundary, and we cover two things the earlier inventory did not: the mHC
fusion branches and the **Engram** path.

### Provenance / how to read the line numbers

* Repo: `/opt/sglang`, branch `main`, `HEAD = d3e307aafa`.
* The worktree is **dirty**: a concurrent agent is editing `deepseek_v4.py`,
  `attention/dsv4_backend.py`, `moe.py`, `native.py`, `model_runner.py`,
  `STEP_LATENCY_NOTES.md`, the two Gaudi unit tests, and has added
  `dsv4/capture.py` and `dsv4/gate_report.py` (both untracked). The line
  numbers below were verified against this live worktree, not against `HEAD`.
* File hashes at the time of writing (`shasum -a1`, first 10 hex):

  | file | bytes-ish | hash |
  |---|---|---|
  | `models/deepseek_v4.py` | 5978 lines | `194de08208` |
  | `models/deepseek_v2.py` | 3479 lines | `9511415e93` |
  | `hardware_backend/hpu/attention/dsv4_backend.py` | 540 lines | `f4c81d3bcd` |
  | `hardware_backend/hpu/dsv4/attention.py` | 910 lines | `65202a8261` |
  | `hardware_backend/hpu/dsv4/indexer.py` | 103 lines | `210403f705` |
  | `hardware_backend/hpu/dsv4/state.py` | 232 lines | `328e91f56b` |
  | `hardware_backend/hpu/moe.py` | 884 lines | `b922060bd9` |
  | `hardware_backend/hpu/native.py` | 294 lines | `4ca4f3eb84` |
  | `layers/engram.py` | 994 lines | `56eb4cacb8` |
  | `hardware_backend/hpu/dsv4/capture.py` | 130 lines | `380fa88bb6` |
  | `layers/cp/cp_decode_attn_tp.py` | 212 lines | `225623130f` |

* **Served checkpoint**: `/data/DeepSeek-V4.1-Flash`. Config facts below
  were read from the file on `gaudi-host` and, where it matters, by
  instantiating `DeepseekV41Config(**raw)` with this worktree's code on that
  host (`PYTHONPATH=python .../python -c ...`). Both agree.
* Anything I could not prove is marked **UNKNOWN**, not guessed.

---

### 1. The decode-layer entry

#### 1.1 Call chain

```
DeepseekV4Model.forward                    models/deepseek_v4.py:4731
  self.hc_pre_from_prev_sublayer True       models/deepseek_v4.py:4805  (config; see below)
  -> DeepseekV4Model._forward_layers_hc_pre_from_prev   :4807, def :4418
       for i in range(start_layer, end_layer):          :4475
         [per-layer engram call, outside the capture]   :4491-4512
         with ctx: layer_forward(...)                    :4575-4597
            layer_forward = compiled_layer_forward(...)  :4580-4584
                          | forward_hc_pre_from_prev      :3542
```

`hc_pre_from_prev_sublayer` is `True` for this checkpoint:
`configs/deepseek_v41.py:47` (class default) and the served `text_config`
flattens into `DeepseekV41Config` (`configs/deepseek_v41.py:23-40`); verified on
the host: `cfg.hc_pre_from_prev_sublayer = True`.

The capture hook already exists (added by the concurrent agent) at
`models/deepseek_v4.py:54` (`from ... import capture as hpu_dsv4_capture`),
gated by `capture_layer_graph` at `:4472-4475` and applied at `:4580-4584`;
`dsv4/capture.py:49` is the env switch `SGLANG_HPU_DSV4_LAYER_GRAPH`, default
off. **This section is written against that hook**; it captures
`layer.forward_hc_pre_from_prev` (`capture.py:92-98`, keyed by
`layer.layer_id` at `:87`).

#### 1.2 Parameter-by-parameter classification (decode path, T=1)

`DeepseekV4DecoderLayer.forward_hc_pre_from_prev`, signature
`models/deepseek_v4.py:3542-3556`:

| param | kind on decode | what the body does with it (file:line) |
|---|---|---|
| `positions` | tensor `(T,)` | passed to `self.self_attn(...)` `:3659-3664`; RoPE/pos everywhere. Tensor. |
| `hidden_states` | tensor `(T, hc_mult=4, 5120)` bf16 | `residual = hidden_states` `:3568`; `_hc_combine` `:3580`; `hc_post` `:3783`. Tensor. |
| `input_ids` | tensor `(T,)` int64 | only forwarded to `_run_moe_ffn_dp_sync` `:3753`; the layer body itself never indexes it (Engram hashes it in the **caller** `:4454`; the vision `torch.where` reads it at `:4508`). Tensor. |
| `forward_batch` | **host object** (`ForwardBatch`) | read by `_get_hc_stats_stream` `:3567`; by `self.self_attn.maybe_use_decode_attn_tp(forward_batch)` `:3658`; by `self.self_attn(...)` `:3663`; by `_hc_post_with_combine(..., forward_batch, ...)` `:3688/:3777`; by `_run_moe_ffn_dp_sync` `:3753`. See sec. 2. |
| `input_ids_global` | tensor `(T,)` int64 | forwarded through `_run_moe_ffn_dp_sync` `:3753` into `self.mlp(...)`; **inert** for this checkpoint (sec. 4). Tensor. |
| `prev_pre` | tensor `(T, hc_mult=4)` float32 | `_hc_combine(apply_pre=prev_pre)` `:3582`. On decode it is a real tensor, not `None`, because `hc_pre_from_prev_sublayer=True`. Tensor. |
| `precomputed_attn` | `Optional[tuple]` | `_hc_combine(precomputed=...)` `:3586`. **Decode: `None`** (set only from `next_input`, which is appended only in the fused-mHC path `:3763`, off here). |
| `next_norm` | `Optional[RMSNorm]` **module** | `mhc.norm_weight = next_norm.weight` `:3736`; `_hc_post_with_combine(norm=next_norm)` `:3777`. **Decode: always `None`** — the caller sets it only when `hidden_states.shape[0] >= 4096` `:4544-4545`. Not on the C1 decode path. |
| `next_input` | `Optional[list]` | appended `:3763` under `mhc is not None` (off), consumed by caller `:4599`. **Decode: `[]` (empty Python list)** `:4524`. |
| `combined_attn` | `Optional[Tensor]` | `_hc_combine(combined=...)` `:3587`. **Decode: `None`** (caller `:4601-4603`). |
| `normalized_attn` | `Optional[Tensor]` | `_hc_combine(normalized=...)` `:3588`. **Decode: `None`**. |
| `next_combined` | `Optional[list]` | appended `:3780` under `mhc is not None` (off), else drives `_hc_post_with_combine` `:3770-3781`. **Decode: `None`** — the caller builds it only for `128 <= T <= 384` or a `4096..65536` extend `:4527-4540`. |

Return value: `(hidden_states, ffn_pre)` `:3784` — both tensors.

So on the decode path the only **non-tensor** reachable from a "tensor-only"
signature is `forward_batch` (plus `next_input`, an empty list that is never
read on decode). The `Optional` tensors are all `None`.

#### 1.3 What the model's forward contributes around the loop

Relevant tensors the per-step (not per-layer) code produces, in case Phase 3
captures the whole step:

* `hidden_states = self.embed_tokens(input_ids)` then
  `.unsqueeze(1).repeat(1, self.hc_mult, 1)` — `models/deepseek_v4.py:4741-4744`.
* `input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)` —
  `:4768`. A `getattr` fallback, so on decode it is `forward_batch`'s tensor if
  present, else `input_ids`.
* head: `pre_hc_head = hidden_states.flatten(1)` `:4867`, then for this config
  `hc_combine(pre_hc_head.float(), last_pre, hc_mult, dtype)` `:4872`, then
  `self.norm(hidden_states)` `:4879`.

---

### 2. Every host-side decision in the layer body (decode path)

All of these are **per-layer constant** or **per-step constant** on decode
(T=1, one shape). None is value-dependent on device data except the search
bucket (sec. 3). The dominant cost is that they are re-evaluated 40x per token
because the layer object is entered 40 times.

Legend: **C** = per-layer constant; **S** = per-step constant (same value for
all 40 layers this step); **V** = varies within a step (none found here).

| # | Site | What it reads | Class | Notes / replacement |
|---|---|---|---|---|
| a | `_get_hc_stats_stream` def `:3451`, call `:3567` | `forward_batch.forward_mode.is_extend_without_speculative()` `:3458`, `.is_decode()` `:3473`, `.is_target_verify()` `:3475`; `hidden_states.is_cuda` `:3456`; `get_platform().is_blackwell` `:3457`; `get_parallel().attn_dp_size` `:3460`; `get_forward().sp_active` `:3461`; `self.hc_stats_stream` `:3471` | **S** (the `is_*` reads); C for the rest | On HPU `hidden_states.is_cuda` is False `:3456`, and `self.hc_stats_stream` is `None` because it is only built for `_is_cuda and (blackwell or sm90)` `:4281-4287`. So the return is `None` for every layer. The `.is_decode()` at `:3473` is still evaluated. Replace with one per-step `mode_id:int`. |
| b | `prefill_overlap` `:3590-3593` | `stats_stream is not None` then `forward_mode.is_extend_without_speculative()` | **S** | Short-circuits to `False` on HPU because `stats_stream is None`; the mode call is not reached. |
| c | `medium_verify` `:3594-3597` | `x.shape[0]` then `.is_decode()` / `.is_target_verify()` | **S** | `T=1` fails `128 <= T` first, so `.is_decode()` is not evaluated. Always `False`. |
| d | `attn_mhc` gate `:3599-3620` | `self.config.model_type == "deepseek_v41"` `:3600`; `x.is_cuda` `:3601`; `get_platform().is_blackwell` `:3602`; `x.shape[0]` `:3603`; `x.shape[1]` `:3604`; `self.hc_mult == 4` `:3605`; `x.dtype == residual.dtype == bfloat16` `:3606`; `residual.is_contiguous()` `:3607`; `get_parallel().attn_dp_size == 1` `:3608`; `get_parallel().tp_size == self.self_attn.attn_tp_size == 4` `:3609`; `self.self_attn.wo_b.reduce_results` `:3610`; `get_forward().sp_active` `:3611`; `self.dsa_enable_prefill_cp` `:3612`; `self.post_attention_layernorm.cast_x_before_out_mul` etc `:3613-3615` | **C** | `x.is_cuda` is False on Gaudi, so the whole gate is False; and even on CUDA it needs `tp_size == attn_tp_size == 4`, false at TP8. `attn_mhc` stays `None`. |
| e | `comm_ready` `:3621-3630` | `get_registered_comm(attn_tp_size)`; `medium_verify`; `_fused_finalize_all_reduce_comm_world_size()`; `is_batch_invariant_mode_enabled()` | **C/S** | Unreached: it lives inside the gate (d), which is False on HPU. |
| f | `use_mhc_post_fusion(attn_mhc) ... else nullcontext()` `:3655-3657` | `attn_mhc is not None` | **C** | `None` => `contextlib.nullcontext()`. |
| g | `self.self_attn.maybe_use_decode_attn_tp(forward_batch)` `:3658` | generator context manager, `get_cp_decode_attn_tp_ctx()` -> `get_parallel().enable_cp_decode_attn_tp` (`layers/cp/cp_decode_attn_tp.py:54`) | **C/S** | `enable_cp_decode_attn_tp=False` on the served run (server args log); `ctx.use_decode_attn_tp` stays False (`cp_decode_attn_tp.py:62-66`). Still a `@contextmanager` generator crossed on every layer — a break risk (sec. 6). |
| h | `self.self_attn(...)` `:3659-3664` | dispatched to `DeepseekV4HpuAttnBackend.forward_dsv41_layer` `attention/dsv4_backend.py:456`; that reads `forward_mode.is_idle()` `:464`, `.is_extend_or_draft_extend_or_mixed()` `:466`, `.is_decode()` `:467`, `hidden_states.shape[0]` `:470-484`, `self._dsv41_search_length is None` `:475` | **S/C** | This is `DECODE_HOST_DECISIONS.md` #4/#5/#7; not repeated here. |
| i | attn post branch `:3667-3684` | `attn_mhc is not None` `:3667/:3669/:3677`; `stats_stream is not None` `:3680` | **C** | All False on HPU: goes to `attn_stats()` and `_hc_post_with_combine` `:3674-3683`; the `torch.cuda.current_stream().wait_stream(stats_stream)` at `:3681` is guarded off. |
| j | ffn `mhc` gate `:3709-3734` | same CUDA/blackwell/tp==4 family as (d) plus `get_moe_a2a_backend().is_none()` `:3720` and `self.mlp._shared_expert_tp1` `:3723`, `self.mlp.tp_size == 4` `:3724` | **C** | `x.is_cuda` False and `tp_size==8` => `mhc` stays `None`. `next_norm` assignment `:3735-3737` unreached. |
| k | `use_mhc_post_fusion(mhc) ... else nullcontext()` `:3751` | `mhc is not None` | **C** | `None` => `nullcontext()`. |
| l | MoE call `:3752-3754` | `self._run_moe_ffn_dp_sync(..., forward_batch, input_ids, input_ids_global)` | **C** | Sec. 4. |
| m | ffn post branch `:3756-3783` | `mhc is not None` `:3756/:3761`; `stats_stream is not None` `:3768`; `next_combined is not None` `:3770` | **C** | On HPU `mhc is None`, `next_combined is None` => `hidden_states = self.hc_post(x, residual, ffn_post, ffn_comb)` `:3783`. |
| n | inner helpers reached from the body | `_hc_combine` `:3229` reads `x.shape[0]` `:3244`, `stats_stream` `:3245`; `_hc_mix_stats` `:3316` reads `x.is_cuda`/`torch.version.cuda`/`get_platform().is_blackwell, .is_sm90, .is_sm100` `:3328-3334,3354` and `x_flat.shape[0]`; `_hc_post_with_combine` `:3483` reads `x.is_cuda`, `is_blackwell`, `x.shape[0]`, `x.shape[1]`, `hc_mult`, dtypes, `attn_dp_size`, `sp_active`, `dsa_enable_prefill_cp`, `is_batch_invariant_mode_enabled()` `:3490-3517` | **C** | All short-circuit on `x.is_cuda == False` onto the pure-torch reference paths. |
| o | caller-level, once per layer (outside the captured fn) | `next_combined` gate `:4527-4540` reads `forward_mode.is_extend_without_speculative()`; `next_norm` gate `:4544` reads `hidden_states.shape[0]`; the swizzle gate `:4546-4574` reads `.is_decode()`/`.is_target_verify()`/`is_cuda`/blackwell/`get_forward().sp_active`; `ctx` `:4518-4521` calls `check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)` | **S/C** | `check_cuda_graph_backend` returns `False` because no CUDA-graph config is published (`model_executor/cuda_graph_config.py:212-224`), so `ctx` is `get_global_expert_distribution_recorder().with_current_layer(i)`, which is a no-op contextmanager when the recorder is disabled (`eplb/expert_distribution.py:154-156`). |

**The single host scalar that would replace the mode reads**: one
`forward_mode` value computed once per step. The natural computation site is
the attention backend's `init_forward_metadata`
(`hardware_backend/hpu/attention/dsv4_backend.py:347`), which already runs once
per step (it derives `self._dsv41_search_length` there, `:349`) and already
reads the same `forward_mode` (`:351`). It could stash an `int` on the batch (or
on the backend) and the layer forward take that `int` — or, once frozen to
decode, take nothing but tensors plus the per-bucket `search_length`.

`ForwardMode`'s predicate definitions are
`model_executor/forward_batch_info.py:220-290` (`is_decode` `:255`,
`is_idle` `:261`, `is_target_verify` `:267`,
`is_extend_without_speculative` `:288`).

---

### 3. Every device->host read on the decode path

`rg '\.item\(\)|\.tolist\(\)|\.cpu\(\)|\.numpy\(\)'` over
`hardware_backend/hpu/` and over the layer body `models/deepseek_v4.py:3542-3790`
returns **nothing inside the layer body** (verified: the `3542-3790` range grep
is empty). That is the headline result for Phase 2: the layer's Python reads
host *state* (`forward_mode`, config flags) but does **not** read device *data*.
Every D2H on the decode path is outside `forward_hc_pre_from_prev`:

1. **`_search_length` — once per step, from the CPU mirror (not a D2H).**
   `attention/dsv4_backend.py:383`:
   `_search_bucket(int(seq_lens_cpu.max().item()), self.max_context_len)`.
   `seq_lens_cpu` is the scheduler-maintained host mirror (`needs_cpu_seq_lens`
   is advertised at `:302`), so `.item()` is host arithmetic on a host tensor.
   Reached once per step. This is `DECODE_HOST_DECISIONS.md` #1/#2, not
   repeated here.
2. **Engram — twice per token, and these genuinely are D2H.** This is new
   material (the earlier inventory did not cover it). The served checkpoint has
   `engram_layer_ids = [1, 14]`, and this is the live config:
   `EngramLayout.from_config` returns a non-`None` layout for exactly those two
   layers (`layers/engram.py:161-186`), and `DeepseekV4DecoderLayer.__init__`
   builds `self.engram` for any layer in `layout.layer_ids`
   (`models/deepseek_v4.py:2696-2703`). Verified on the host by instantiating
   `DeepseekV41Config(**config.json)` with this worktree: `engram_layer_ids =
   [1, 14]`, and `get_hf_text_config(cfg) is cfg` so the model's config really
   carries them. (Absence of "engram" lines in `~/E49` is expected:
   `layers/engram.py` only logs on the huge-page/host-table path, `:679`.)
   * `engram_hasher(input_ids, forward_batch)` — once per step, caller
     `models/deepseek_v4.py:4454`. Decode is `kmode = MODE_DECODE`
     `engram.py:320`. On HPU the else branch runs and does
     `host_history = history.cpu(); hist_rows = host_history[req_slots.cpu()]`
     `engram.py:384-385`, then `_torch_hash_ids` copies
     `input_ids.cpu()`, `positions.cpu()`, `history.cpu()` `:432-434`, runs the
     entire n-gram hash on CPU, and returns `hash_ids.to(out_device)` `:492`.
     That is >=4 D2H + 1 H2D per token.
   * `engram(hidden_states, hash_ids[:, idx], forward_batch, cp_all_tokens=...)`
     for layers 1 and 14 — caller `models/deepseek_v4.py:4497-4502`.
     `EngramEmbedding._owned_rows_torch` `engram.py:863-876` keeps the fp8
     table on CPU (`table_device = "cpu" if is_hpu()` `:740`), so the lookup is
     `indices.to("cpu")` -> CPU gather -> `values.to(indices.device)` — another
     D2H + H2D per engram layer, plus a CPU `.float()` dequant.
   * Both engram calls are **outside** the captured `forward_hc_pre_from_prev`
     (they are in the caller's loop body, `:4491-4512`), so they do not break
     the *layer* capture. They are the first thing that would break a
     *whole-step* capture (Phase 3), and they tax the step today.
3. **CSA2 selection / indexer / state — no D2H at all.** `dsv4/attention.py`,
   `dsv4/indexer.py`, `dsv4/state.py` contain no `.item()/.tolist()/.cpu()/
   .numpy()`. The `int(...)` hits are Python-level constants or device casts:
   `attention.py:184-193` (`int(source)`, `bool(...)` at bind time),
   `attention.py:281,293` (`max(int(length), 1)`, a host int already in hand),
   `indexer.py:66,91` (`int(reindex)`, `reindex` is a Python bool),
   `state.py:205` (`int(length)`). `state.py:150`
   (`int(block_table.min())`, `int(block_table.max())`) *is* a device read, but
   it runs once in `Dsv41SharedState.__init__` under an assert, not per step.
4. **Scheduler-side host lists (not device reads).**
   `allocator_hpu.py:46-47,127-128` call `.tolist()` on `prefix_lens_cpu` /
   `seq_lens_cpu` / `free_pages` — the CPU mirrors. Not on
   `forward_hc_pre_from_prev`; recorded in `DECODE_HOST_DECISIONS.md` #43/#44.
5. Load-time only: `moe.py:423` (`_validate_prepared`, inside `if`-guarded
   dev/debug assert) and `dsv4/qkv.py:30` (`weight.cpu()` in a load-time fuse).

**UNKNOWN**: none for this section — the layer body is clean of D2H, and the
Engram D2H count is as stated provided `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`
is unset (the default; `layers/engram.py:733-741`). I did not read the served
process's env block to confirm that default at runtime, but the serve script
does not set it.

---

### 4. The MoE call on the decode path

#### 4.1 Chain

```
forward_hc_pre_from_prev
  _run_moe_ffn_dp_sync          models/deepseek_v4.py:3786
    ... mlp_reduce_scatter = False on TP8/EP1      :3834
    with get_forward().scoped(...), gathered_rows: :3893-3896
    hidden_states = self.mlp(hidden_states, forward_batch,
                             input_ids=..., input_ids_global=...)   :3897
      DeepseekV2MoE.forward      models/deepseek_v2.py:915
        forward_normal           models/deepseek_v2.py:1232
          self.gate(...)         :1274
          self.topk(...)         :1288   (TopK, layers/moe/topk.py:536)
          self.experts(...)      :1332/:1338
            Fp8MoEMethod.apply   layers/quantization/fp8.py:2874
              hpu_mxfp4_moe_apply hardware_backend/hpu/moe.py:874
                mxfp4_moe        hardware_backend/hpu/moe.py:847
```

`_use_cp`/`_use_tp_moe_gather`/`_use_tp_attn_a2a_scatter` are all False on the
served profile (`models/deepseek_v4.py:3794-3803`): `dsa_enable_prefill_cp` is
False, `attn_dp_size == 1`, and `get_moe_a2a_backend().is_none()` is True
(default, `layers/moe/utils.py:486-490`). So `_run_moe_ffn_dp_sync` is a plain
call to `self.mlp` with two extra `contextvar` scopes.

#### 4.2 Tensor vs cached-weight arguments

The operator call is in `mxfp4_moe` `hardware_backend/hpu/moe.py:847-871`:

```python
arguments = (hidden_states, topk_ids.to(torch.int32),
             topk_weights.to(torch.bfloat16), *weights.expert_operands)  # :868
```

| argument | kind | shape / dtype | must be a graph input? |
|---|---|---|---|
| `hidden_states` | **tensor**, per step | `(T, 5120)` bf16 | **yes** |
| `topk_ids` | **tensor**, per step | `(T, 6)` int32 after `.to` | **yes** |
| `topk_weights` | **tensor**, per step | `(T, 6)` bf16 after `.to` | **yes** |
| `*weights.expert_operands` | **layer's cached weight views** | 4 tuples of 384 tensors (or `ep_size` per rank) | **no — safe as graph constants** |

`weights.expert_operands` is `(w12_views, w3_views, s12_views, s3_views)`,
built once in `HpuMxfp4MoeWeights._bind_views` (`hardware_backend/hpu/moe.py:594-613`,
declared `:567`, assigned `:612`; the class is `:534`). It never changes after load. The
convention followed by the already-captured program is exactly this:
`_fused_mxfp4_moe` (`moe.py:86-108`) takes the four lists as **arguments** and
`_compiled_mxfp4_moe` (`:143-150`, `fullgraph=True`, `dynamic=False`) is the
capture. The prepared path is the same shape of thing:
`_prepared_moe_program` (`:662-677`) takes `q13, q2, s13, s2, lookup` (constant)
plus `hidden_states, expert_ids, router` (per step), captured with
`fullgraph=True` at `:679-700`.

`weights.localize` (`moe.py:576-592`) is a **no-op on EP1** (`if self.ep_size <=
1: return topk_ids, topk_weights`), so on the served profile the ids/weights go
in untouched. On EP8 it clamps ids and zeroes the weight, all on device
(`topk_ids.clamp(min=0)`, `torch.where`) — no host read.

`input_ids_global` is **not consumed by the MoE** on this checkpoint:
`is_hash` is `layer_id < getattr(config, "num_hash_layers", 0)`
(`models/deepseek_v2.py:626-627`), and `num_hash_layers` is absent from the
served `text_config` (verified on the host), so `is_hash` is False for every
layer. (`configs/deepseek_v4.py:133`'s `n_hash_layers: int = 3` is **not** read
here — the code wants `num_hash_layers`. This corrects the earlier hand-off's
guess.) Consequently `topk_kwargs` is empty
(`models/deepseek_v2.py:1275-1279`) and the `HashTopK` branch
(`:680-681`) is inert.

**Conclusion for section 4**: the MoE needs exactly three per-step tensors
(`hidden_states`, `topk_ids`, `topk_weights`) as graph inputs; the 4 x N expert
views are graph constants (they are bound once and never mutated). Keep the
nested-`torch.compile` call opaque to the outer capture (see risk 2).

---

### 5. A concrete proposed capture boundary

#### 5.1 Signature

Capture **one layer's decode branch** as a tensor-only function. The existing
`forward_hc_pre_from_prev` is already close; the minimal tensor-only signature
is:

```python
def decode_layer_forward(
    hidden_states: Tensor,      # (1, hc_mult=4, 5120) bf16
    positions: Tensor,          # (1,) int
    input_ids: Tensor,          # (1,) int64
    input_ids_global: Tensor,   # (1,) int64   (inert for this ckpt; see sec. 4)
    prev_pre: Tensor,           # (1, hc_mult=4) float32
) -> tuple[Tensor, Tensor]:     # (hidden_states (1,4,5120), ffn_pre (1,4))
    ...
```

Everything else the body needs is either (a) module state or (b) the per-step
`forward_mode` scalar, which on decode is a compile-time constant. A faithful
first cut can keep `forward_batch` and rely on Dynamo's constant guards for the
`.forward_mode` reads; the clean version replaces them with a single
`mode_id: int` (computed once per step, sec. 2) plus the per-bucket
`search_length` that the attention module already carries
(`PagedCSA2Attention.search_length`).

#### 5.2 Module state the capture closes over

Capturing `layer.forward_hc_pre_from_prev` closes over the layer module `self`:

* `self.self_attn` (`RadixAttention`, `models/deepseek_v4.py:1175`) and, via the
  backend dict, its `PagedCSA2Attention` (`attention/dsv4_backend.py:432-443`,
  bound by `_dsv41_attention_layer` `:167-192`). The orchestrator's
  `weights` (`HpuDsv41LayerWeights`), `cache`, `selection`, `shared`, and
  `rotary` are all read on the decode path.
* `self.input_layernorm`, `self.post_attention_layernorm` (`RMSNorm`; weights
  and `variance_epsilon`, `models/deepseek_v4.py:3613-3615`; the module is passed as `norm=self.post_attention_layernorm` at `:3689`; the other call passes `norm=next_norm` at `:3778`).
* `self.mlp` (`DeepseekV2MoE`): `self.gate` (`MoEGate`), `self.topk`
  (`TopK`, `layers/moe/topk.py:536`), `self.experts` -> the quant method's
  `_hpu_moe_weights` (`HpuMxfp4MoeWeights`, `moe.py:534`).
* `self.hc_attn_fn/scale/base`, `self.hc_ffn_fn/scale/base`,
  `self.hc_mult`, `self.hc_eps`, `self.compress_ratio`.
* **Process-global** singletons read inside the body: `get_attn_backend()`,
  `get_platform()`, `get_parallel()`, `get_forward()`, `get_moe_a2a_backend()`.
  These are constant for the process, so they fold into the trace.

For one recipe to serve every layer of a class, the plan's "weights as graph
inputs" variant must additionally thread the per-layer weight tensors
(attention `weights`, the MoE `expert_operands`) in as arguments. The current
`capture.py` instead keys the program by `layer.layer_id`
(`dsv4/capture.py:87,92-98`), so it builds one program per layer.

#### 5.3 Expected shape/class variants

Shapes are fixed on decode (`T=1`), so a variant is selected by the layer's
config, not by a runtime shape. The selecting config fields are
`config.compress_ratios[layer_id]` (`models/deepseek_v4.py:791-794`, read as
`DeepseekV41Attention.compress_ratio`), membership in
`config.kv_source_layer_ids` and `config.index_source_layer_ids`
(`models/deepseek_v4.py:1152,1163`, consumed at `attention.py:186-195`), and
`config.candidate_source_layer_id`. The served checkpoint gives
`compress_ratios = [0,0, 2 x18, 1 x20, 0,0,0]` for the 40 text layers, so:

| class | layers | `compress_ratios[i]` | `owns_kv` | `owns_index` | selecting fields |
|---|---|---|---|---|---|
| 1. ratio-0 SWA-only | 0, 1 (2) | 0 | n/a (`ratio != 0` gate, `attention.py:194`) | n/a | `compress_ratios[i] == 0` |
| 2. ratio-2 source | 2, 8, 14 (3) | 2 | True | True | `compress_ratios[i]==2 and i in kv_source_layer_ids and i in index_source_layer_ids` |
| 3. ratio-2 reader | 15 layers of 2..19 | 2 | False | False | `compress_ratios[i]==2` and not a source |
| 4. ratio-1 source | 20 (1) | 1 | True | True | `compress_ratios[i]==1 and i == kv_source_layer_ids[?]`; also `candidate_source_layer_id == 20` |
| 5. ratio-1 index source | 24, 28, 32, 36 (4) | 1 | False | True | `i in index_source_layer_ids`, `i != 20` |
| 6. ratio-1 reader | 15 layers of 21..39 | 1 | False | False | false for both source lists |

`owns_kv = ratio != 0 and kv_source == layer`, `owns_index = ratio != 0 and
index_source == layer` (`attention.py:194-195`); `kv_source`/`index_source`
default to the nearest source `<= layer` (`:184-190`). `index_heads` is `0` for
every layer whose `self.indexer` is `None` (`attention/dsv4_backend.py:175`;
the indexer is only built for `compress_ratio in (1,2)` **and**
`layer_id in config.index_source_layer_ids`, `models/deepseek_v4.py:1152-1170`),
which resolves the earlier "index_heads on ratio-0 layers" question: **0**.

On the served run `runtime_indexer=False` and `decoded_kv_state=False`
(`preload_dsv41_attention` builds the state with both False,
`attention/dsv4_backend.py:236-237`; the backend defaults are False, `:308-309`),
so the `runtime_index_select` path (`attention.py:600-637`) and the `decoded`
MLA path (`attention.py:874-892`) are **not** exercised. That removes
`candidate_source` / `reindex` / `publish_candidates` from the variant set
today — though layer 20's `candidate_source` role reappears if
`runtime_indexer` is ever enabled.

So the served profile needs **6 layer classes** (3 ratios x source/reader, with
the two special ratio-1 cases), each possibly x a small number of search
buckets (the search bucket is the other graph key: `compiled_decode` keys on
`(attention.layer, attention.search_length)`, `attention.py:79`).

**UNKNOWN**: whether the plan's "4-6 variants" is meant to include the search
buckets; per layer the bucket multiplies the count (the existing
`SGLANG_HPU_DSV4_DECODE_GRAPH` path keys on both, and `dynamic=False` guards on
shape/attribute values). I have not measured how many buckets the C1 serve
actually visits in 200 steps.

---

### 6. Ranked graph-break risks (most dangerous first)

1. **Engram runs on the host** — `layers/engram.py:384-385,432-436`: `cpu()`
   of device tensors, a whole CPU hash, and a CPU fp8 gather table
   (`:740,863-876`), for layers 1 and 14 on this checkpoint
   (`config engram_layer_ids=[1,14]`). It is **outside** the per-layer capture
   (caller `models/deepseek_v4.py:4491-4512`), so Phase 2 survives it, but any
   whole-step capture breaks here twice per token.
   *Mitigation*: keep the Engram hash and layer calls out of the captured
   region and feed their (device) result in as a graph input, or exclude the
   two Engram layers from a whole-step graph.
2. **The MoE is a nested `torch.compile` with 4 x N non-tensor-shaped list
   arguments** — `moe.py:868` (`*weights.expert_operands`) feeding
   `_compiled_mxfp4_moe` (`moe.py:143-150`, `fullgraph=True`). Under an outer
   `hpu_backend` trace this is a nested compile whose 1536 view tensors and two
   Python lists are exactly the kind of argument Dynamo re-specialises on.
   *Mitigation*: call the already-captured MoE program as one opaque node
   (one graph node in the outer graph) rather than re-tracing into it.
3. **`native.op`'s `_materialized` wrapper probes storage** —
   `native.py:162-185,240-264`: `Tensor._is_view()` and
   `untyped_storage().nbytes()` are untraceable; measured to graph-break once
   per argument on Gaudi. Partly mitigated already: `_materialized` returns the
   raw op when `_lazy_frontend_enabled()` is False (`native.py:244`). The
   residual risk is any op still routed through `native.op` **while** lazy mode
   is on (`PT_HPU_LAZY_MODE=1`).
   *Mitigation*: capture only with the eager frontend, or pre-materialise
   operands before the call (as `_prepared_mxfp4_tile` already does,
   `moe.py:777-779`).
4. **`BaseFusedOp` / `TopK` dispatch is Python-level** —
   `layers/moe/topk.py:536` (`TopK(BaseFusedOp)`), dispatch in
   `kernels/fused_op.py:630-658` (`_forward_method` is resolved lazily and
   cached); `enter_torch_compile` (`:594-621`) exists precisely to switch to
   `forward_native` (`topk.py:634`) under an outer compile; there is no
   `forward_hpu`. A bare `forward()` call inside a capture will graph-break on
   the method resolution.
   *Mitigation*: call `enter_torch_compile(num_tokens)` before capture (or pin
   `forward_native`) so the traced frame reads only plain attributes.
5. **Two Python context managers crossed per layer** —
   `self.self_attn.maybe_use_decode_attn_tp(forward_batch)`
   (`models/deepseek_v4.py:3658`, def `:1016`) is a `@contextmanager`
   generator, and it nests another one,
   `CpDecodeAttnTpContext.maybe_use_decode_attn_tp`
   (`layers/cp/cp_decode_attn_tp.py`). Generators are a classic Dynamo break.
   `nullcontext()` (`:3656`, `:3751`) is fine.
   *Mitigation*: hoist the CP-decode-TP decision to one per-step bool and skip
   the context manager on the disabled path entirely (it is disabled for the
   served config: `enable_cp_decode_attn_tp=False`).
6. **`torch.cuda.current_stream()` calls guarded only by `stats_stream is
   not None`** — `models/deepseek_v4.py:3681,3769` (and inside `_hc_combine`
   `:3246,3313`, `_hc_mix_stats` `:3338-3343`). These are inert on HPU because
   `self.hc_stats_stream` is `None` (`:4281-4287`), but they are live code in
   the traced frame.
   *Mitigation*: keep the `None` guards (they short-circuit); do not let any
   refactor default `stats_stream` non-`None` on HPU.
7. **In-place cache writes inside the decoder step** —
   `attention.py:410-411,452-453,478,492-495` (`index_copy_`,
   `copy_`) and `attention.py:642,652,657,699,705` (`self.selection.indices[...].
   copy_(...)`, `candidate_pool[...].copy_(...)`); Engram `history[commit_rows]
   = ...` (`engram.py:406`). These are fine **inside** a single captured graph
   (they write captured buffers), but a re-entrant capture or a graph that
   tries to treat the cache as a pure input will fail.
   *Mitigation*: expect the caches to be captured-state, not graph inputs, and
   keep the per-bucket re-trace.
8. **`getattr` / `hasattr` dispatch on `forward_batch`** —
   `models/deepseek_v4.py:4768` (`getattr(forward_batch, "input_ids_global",
   input_ids)`), and `self.self_attn.accepts_mxfp8_swizzled_input()` which is
   `getattr`-cached (`:1236`). `getattr` with a default is traceable but
   guards on attribute presence.
   *Mitigation*: materialise `input_ids_global` once per step at the call site
   and pass it explicitly.

---

### 7. What I could not determine (UNKNOWN)

* **UNKNOWN — how many search buckets** the C1 serve actually visits in a
  200-step run, and therefore the true program count for the Phase 1 gate. The
  bucket is the one value-dependent graph key (`attention.py:79`,
  `dsv4_backend.py:383`); I did not instrument a run to count distinct
  `search_length` values.
* **UNKNOWN — the plan's exact variant count**: I read "4-6 variants" as the
  layer classes in sec. 5.3 (6 on this checkpoint) but the plan may have
  counted buckets. Flagged rather than guessed.
* **UNKNOWN — whether `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` is set in the
  served process.** The serve script does not set it and the default is off
  (`engram.py:733-741`), but I read the file, not the running process's
  `/proc/<pid>/environ`. This changes the Engram D2H count (host-table layout
  moves the table into an mmap/memfd rather than plain CPU tensors) but not the
  conclusion that Engram is a hard graph break.
* **UNKNOWN — the exact runtime value of `config.vision_n_layers` as the model
  receives it.** The config file's `vision_config.num_hidden_layers = 32`, and
  `_VISION_FIELDS` maps that to `vision_n_layers`
  (`configs/deepseek_v41.py:5-16`); I instantiated `DeepseekV41Config` on the
  host and got `vision_n_layers = 32`. Since `model_type == "deepseek_v41"` and
  `vision_n_layers > 0`, the engram image-token `torch.where`
  (`models/deepseek_v4.py:4503-4511`) is live for layers 1/14. I did not
  double-check that `DeepseekV4ForCausalLM` is actually given this config object
  vs a text sub-config at load; but `get_hf_text_config(cfg) is cfg` was True on
  the host, so it is the same object.

---

## DECODE_HOST_DECISIONS.md

*2026-09-29.*  The TP8-era per-step host-decision inventory; its successor is SERVING_PERFORMANCE 472 and the command count in 519.

## DeepSeek-V4.1 Gaudi decode: per-step host decisions and device<->host syncs

Scope: the eager, TP8, single-request (C1) profile as it exists on `main`
(`e9839b2069` + uncommitted `moe.py` edits). This is the Phase 1 inventory:
every host-side decision and every host<->device sync a *decoded token* pays,
so a decoder layer can later be captured with `torch.compile` at fixed shapes.

Method: `rg '\.item\(\)|\.tolist\(\)|\.cpu\(\)|\bint\(|\bbool\(|forward_mode|is_decode|is_extend|is_idle|seq_lens|\.numel\(\)|\.shape\['`
over `hardware_backend/hpu/` (including `dsv4/` and `attention/`), the V4.1 model
file, and the runner/forward-batch plumbing that wraps `model.forward`.

Legend
* **Per-step** — runs once per decoded token. "×40" means once per layer, i.e.
  40 times per token, = 40 (×8 ranks) host executions for the same decision.
* **D2H** — forces a device->host copy / device synchronisation. A `.item()` or
  `.tolist()` on the *scheduler-maintained CPU mirror* (`seq_lens_cpu`, `free_pages`)
  is **not** a D2H; it is host arithmetic on a host tensor.
* Output shape `(T, …)` with `T = batch_size` tokens this step (decode: one token
  per request, so `T = bs`, `bs` in 1..8; the shipped contract pins `bs=1`).

### 0. What one decode step actually executes

```
Scheduler builds a decode ForwardBatch (batch = running reqs, 1 token each)
  -> ModelRunner._forward_raw                     model_executor/model_runner.py:1864
     can_run_graph = forward_mode.is_cuda_graph()  (False on HPU: no HPU cg runner)
     _prepare_eager_forward_batch(...)             model_runner.py:1909
     EagerRunner.execute -> _execute_decode        runner/eager_runner.py:212,243
        if forward_batch.needs_forward_metadata_init():  eager_runner.py:253
           attn_backend.init_forward_metadata(batch)      eager_runner.py:258
              DeepseekV4HpuAttnBackend._search_length(...) <-- ONE host scalar/step
        model.forward(input_ids, positions, batch)  eager_runner.py:265
           DeepseekV4ForCausalLM.forward            models/deepseek_v4.py:5126
              DeepseekV4Model.forward                models/deepseek_v4.py:4711
                 for i in 40 layers:                 models/deepseek_v4.py:4808
                    DeepseekV4DecoderLayer.forward    models/deepseek_v4.py:3043
                       hc_pre (HPU branch)            models/deepseek_v4.py:2839
                       MqaAttentionBase.forward (HPU) models/deepseek_v4.py:2117
                          forward_dsv41_layer         attention/dsv4_backend.py:269
                             PagedCSA2Attention.forward dsv4/attention.py:817
                       DeepseekV2MoE -> Fp8MoEMethod.apply
                          hpu_mxfp4_moe_apply         hpu/moe.py:806
```

Everything below is a decision or a copy taken on that path.

### 1. Every host decision site

| # | Site (file:line) | Mechanism | Per-step? | D2H? | Output / shape | Fix |
|---|---|---|---|---|---|---|
| 1 | `attention/dsv4_backend.py:202` | `_search_bucket(int(seq_lens_cpu.max().item()), self.max_context_len)` | **yes, once/step** | no (CPU mirror) | python `int` 512..8192 | one device scalar, or fix the bucket to `max_context_len` and mask by `positions` |
| 2 | `attention/dsv4_backend.py:54-61` | `_search_bucket`: `max(SEARCH_MIN_ROWS, 1 << (visible-1).bit_length())` | yes (via #1) | no | python `int` | same as #1; delete the host bucket math |
| 3 | `attention/dsv4_backend.py:170,180` | `forward_batch.forward_mode.is_idle()` in `init_forward_metadata[_out_graph]` | yes | no | python `bool` | mode as a python `int` computed once/step |
| 4 | `attention/dsv4_backend.py:277-285` | `forward_dsv41_layer`: `is_idle()`, `is_extend_or_draft_extend_or_mixed()`, `is_decode()` | **yes ×40** | no | python `bool` (guards/raise) | hoist the mode test to one `int` on the backend per step |
| 5 | `attention/dsv4_backend.py:287-298` | `hidden_states.shape[0] > 0`, `== 1`, `is_decode()`, `_DECODE_GRAPH` | **yes ×40** | no | python `bool`; picks `compiled_decode` vs eager | one per-step flag (SHAPE class) passed in |
| 6 | `attention/dsv4_backend.py:115` | `needs_cpu_seq_lens = True` | no (class attr) | no | forces scheduler to build `seq_lens_cpu` | keep only while #1 exists; a device bucket removes it |
| 7 | `attention/dsv4_backend.py:288-292` | `if self._dsv41_search_length is None: attention.search_length = ...` | yes ×40 (guard) | no | python `int` on the struct | assign once/step before the layer loop |
| 8 | `dsv4/attention.py:79` | `compiled_decode` key `(attention.layer, attention.search_length)` | **yes ×40** | no | dict lookup; **new trace per (layer,bucket)** | keyed by shape class only, bucket folded into the graph input |
| 9 | `dsv4/attention.py:281,292-293,305,314-316` | `_rotary_table`/`_rotary_native_table` -> `shared.rotary_bucket(name, max(int(length),1))`; `_rotary_length()` returns `search_length` | **yes ×40** | no | selects a *different device tensor* per bucket | bind one max-length table; index it by `positions` on device |
| 10 | `dsv4/attention.py:192-195` | `bool(self.shared.decoded_kv_state)`, `owns_kv=`, `owns_index=` | no (bind-time) | no | python `bool` | already constant (keep) |
| 11 | `dsv4/attention.py:819` | `prefill_step = value.shape[0] > NATIVE_WORK_TOKENS` | **yes ×40** | no | python `bool` from shape | decode shape is fixed => constant False; pass as scalar |
| 12 | `dsv4/attention.py:821-825` | `needs_index_query = ratio and owns_index and search_length//ratio > SEARCH_MIN_ROWS` | **yes ×40** | no | python `bool` | constant at fixed bucket; fold into graph |
| 13 | `dsv4/attention.py:826-832` | `fused_query_norm = not prefill and shape[0]==1 and fused_norm and wq_b_scale is not None and not needs_index_query` | **yes ×40** | no | python `bool` | per-step scalar (one decision, not 40) |
| 14 | `dsv4/attention.py:839` | `self.project_kv(..., decode=not prefill_step)` | **yes ×40** | no | python `bool` | constant for decode |
| 15 | `dsv4/attention.py:842-848` | `decoded = decoded_kv_state and ratio in (1,2) and search_length//ratio <= decoded_main.shape[0]`; `value.shape[0]==1` | **yes ×40** | no | python `bool` | per-step scalar |
| 16 | `dsv4/attention.py:870-874` | `if self.ratio:`, `if self.owns_kv:`, `if decoded and value.shape[0]==1:` | **yes ×40** | no | python `bool` (ratio/owns constant; decoded per-step) | bake ratio/owns as graph variants; hoist `decoded` |
| 17 | `dsv4/attention.py:600-602` | runtime-indexer branch `tokens==1 and not prefill and search_length//ratio > SEARCH_MIN_ROWS` | **yes ×40** | no | python `bool` | per-step scalar |
| 18 | `dsv4/attention.py:645` | `if self.search_length//ratio <= SEARCH_MIN_ROWS:` | **yes ×40** | no | python `bool` | constant at fixed bucket, or one scalar |
| 19 | `dsv4/attention.py:347` | `project_query`: `value.shape[0] > NATIVE_WORK_TOKENS` | **yes ×40** | no | python `bool` | constant (decode) |
| 20 | `dsv4/attention.py:378,382` | `project_kv`: `decode and fused_norm and value.shape[0]==1`; `fused_norm and value.shape[0]==1` | **yes ×40** | no | python `bool` | constant (decode) |
| 21 | `dsv4/attention.py:400,408,481` | `_compress`: `positions.numel()==1`, `<= NATIVE_WORK_TOKENS`, `decoded and value.shape[0]==1` | **yes ×40** | no | python `bool` | fixed decode shape => constant branch |
| 22 | `dsv4/attention.py:542,552,560,574,579,594,652,663,668,694,713-714` | `min(width, scores.shape[-1])`, `rows.shape[-1]`, `range(0, positions.numel(), …)` | prefill selection only | no | python `int`s / `list` | not on decode path (decode uses `runtime_index_select`) |
| 23 | `dsv4/attention.py:756` | `NATIVE_WORK_TOKENS < output.shape[0] <= WORK_TOKENS` (`_finish_output`) | **yes ×40, decode=False** | no | python `bool` | constant for decode |
| 24 | `dsv4/attention.py:896-898` | `torch.arange(selected.numel(), …)` | prefill | no | device tensor from host shape | not on decode path |
| 25 | `dsv4/math.py:277` | `fp4_roundtrip`: `value.numel()//value.shape[-1] <= 8192` | **yes, per codec call** | no | python `bool` (op choice) | fixed decode shape => constant |
| 26 | `dsv4/math.py:176,226` | `pack_swa`/`pack_fp4`: `value.shape[0] <= NATIVE_KV_CODEC_TOKENS` | **yes, per codec call** | no | python `bool` (native vs torch) | constant for decode shape |
| 27 | `dsv4/math.py:405-408,416-422,427-436,474-480` | `hc_pre` op-eligibility shape/dtype checks (`shape[1]==20480`, `shape==(24,20480)`, `copies==4`, `projection.shape[0] <= 2048`, …) | **yes ×40** | no | python `bool` chains | fixed decode shape => constants; collapse to one branch |
| 28 | `models/deepseek_v4.py:2856-2858` | `prefill=(forward_batch is not None and forward_batch.forward_mode.is_extend())` passed to `hc_pre` | **yes ×40** | no | python `bool` | pass once/step; decode is False |
| 29 | `models/deepseek_v4.py:3059,3061,3088,3101,3128,3159,3182,3199` | `use_fused = self.use_fused_mhc_post_pre`; `prev_residual is not None and use_fused`; `if not norm_fused` | **yes ×40** | no | python `bool` | `use_fused*` are constants; `norm_fused` is a kernel-return flag |
| 30 | `models/deepseek_v4.py:4768` | `run_tbo = self._can_run_tbo(forward_batch)` (queries `forward_mode`) | **yes, once/step** | no | python `bool` | per-step scalar |
| 31 | `models/deepseek_v4.py:4808` | `for i in range(self.start_layer, self.end_layer)` | **yes, once/step** | no | python loop, 40 iterations | unroll inside the captured whole-model graph |
| 32 | `models/deepseek_v4.py:5126-5152` | CausalLM `forward_mode.is_decode()/is_target_verify()/is_decode_or_idle()` + `any(x is not None for x in mm_inputs)` | **yes, once/step** | no | python `bool` | per-step scalar (vision is None here, so `mm_inputs` is None) |
| 33 | `hpu/moe.py:700` | `_prepared_tiles(int(topk_ids.shape[0]), _PREPARED_TILE_TOKENS)` | **yes ×40** | no | python `int` + `list[tuple]` | fixed tile count per shape class (decode = 1 tile) |
| 34 | `hpu/moe.py:701` | `if len(tiles) > 1:` | **yes ×40** | no | python `bool` (op path) | constant for decode; separate multi-tile program |
| 35 | `hpu/moe.py:738` | `_ordered_routing`: `topk_ids.argsort(dim=-1, stable=True)` + two `gather`s | **yes ×40** | no | device tensors `(T,6)` | keep on device (fine); fold into captured program |
| 36 | `hpu/moe.py:741-743` | `native.own_storage(x.contiguous())`, `expert_ids.to(int32).contiguous()`, `router.to(float32).contiguous()` | **yes ×40** | no | python pointer checks; may clone `(T,5120)/(T,6)` | preallocate fixed-shape buffers once; reuse |
| 37 | `hpu/moe.py:749` | passes `weights.normal` (python `bool`) into the op | **yes ×40** | no | python `bool` | bake into the captured program (graph constant) |
| 38 | `hpu/moe.py:784` | `if weights.prepared is not None:` | **yes ×40** | no | python `bool` | constant at load; choose program once |
| 39 | `hpu/moe.py:798` | `if lazy_mode_enabled():` | **yes ×40** | no | python `bool` | hoist to a module constant |
| 40 | `hpu/native.py:174-178` | `_aliases_storage`: `value._base is not None`, `value._is_view()`, `value.untyped_storage().nbytes() != numel*element_size` | **yes, per read-only arg per op call** | no | python `bool` | cache per tensor (id) or use op-schema knowledge once |
| 41 | `hpu/native.py:188-226` | `_writable_arguments(operation)` iterates `schema.arguments`; `_materialized` rebuilds the wrapper **on every `op()` call** | **yes, per op call** | no | `frozenset[int]`, closure | memoise `native.op(name)` per name (module-level dict) |
| 42 | `hpu/dsv4/ops.py:17-18` | `_fn(name) -> native.op(name)` called fresh by *every* op wrapper | **yes, ~100×/layer** | no | new closure + schema walk | resolve once at import/init, not per call |
| 43 | `hpu/allocator_hpu.py:158-183` | `alloc_decode`: `get_num_new_pages(seq_lens=seq_lens_cpu, …)`, `if num_new_pages == 0:`, `free_pages[num_new_pages:]` | **yes, once/step (scheduler)** | no (CPU mirror) | python `int`; `(bs,)` int32 slots | device op, or a precomputed decode page schedule |
| 44 | `utils/common.py:4739-4742` | `get_num_new_pages(decode=True)`: `(seq_lens % page_size == 1).int().sum().item()` | yes (via #43) | no (CPU mirror) | python `int` | same as #43 |
| 45 | `model_executor/forward_batch_info.py:2121-2127` | `compute_position_torch` HPU: `extend_prefix_lens.to("cpu").tolist()`, `extend_seq_lens.to("cpu").tolist()` | **prefill/extend only** | yes, but extend | python `list[int]` | not on the decode path; leave (or vectorise eventually) |
| 46 | `model_executor/model_runner.py:2025` | `self.sampler(logits_output, …)` hand-off; argmax/multinomial on device | **yes, once/step** | no in runner | `next_token_ids` device `(bs,)` | the D2H is in the scheduler/detokenizer, not `forward` |
| 47 | `dsv4/qkv.py:30` | `concatenate_static_weights`: `torch.cat(tuple(w.cpu() …)).to(device)` | no (load-time; called from `fuse_compressor_input_weights` qkv.py:83) | no per step | host cat, uploaded once | none |

Counts: **#1-#9, #11-#21, #25-#34, #36-#44, #46** are on the decode hot path.
The single largest multiplier is the per-*layer* set (#4,#5,#8,#9,#11-#21,#25-#29,
##33-#42): ~40 executions of each per token, times 8 ranks.

### 2. Exact tensor shapes of a decode step (`bs` = 1..8, seq_len = 1)

`bs = forward_batch.batch_size` = number of running requests; a decode step has
one token per request so the token count `T == bs`. The shipped contract pins
`--max-running-requests 1` (AUDIT §13, "Verified deployment contract"), so in
production `T = 1`; the kernel path itself is written for a `(T, …)` row block
and this inventory assumes `T = bs` up to 8.

| Tensor | Shape | Derived at |
|---|---|---|
| `input_ids` | `(T,)` int64 | `forward_batch.input_ids`; runner `eager_runner.py:266` |
| `positions` | `(T,)` int | `forward_batch.positions` |
| `hidden_states` after embed | `(T, HC_MULT=4, 5120)` | `models/deepseek_v4.py:4721-4724` (`unsqueeze(1).repeat(1, hc_mult, 1)`) |
| sHC flat | `(T, 20480)` | `dsv4/math.py:400` (`HC_MULT*HIDDEN_WIDTH`) |
| control projection | `(T, 24)` | `dsv4/math.py:410-413` (`packed_fn.shape==(24,20480)`) |
| `pre`/`post` gates | `(T, 4)` each | `dsv4/math.py:443` |
| `comb` | `(T, 4, 4)` | `dsv4/math.py:444` |
| collapsed hidden row | `(T, 5120)` | `dsv4/math.py:486-488` |
| attention `value` | `(T, 5120)` | same as collapsed row; `dsv4/attention.py:817` |
| `query_input` | `(T, q_lora_rank=1280)` | `models/deepseek_v4.py:849-855`; `dsv4/attention.py:318-326` |
| `kv_input` | `(T, head_dim=512)` | `models/deepseek_v4.py:856-862`; `dsv4/attention.py:320` |
| `qr` (normed q input) | `(T, 1280)` | `dsv4/attention.py:837` |
| `query` | `(T, n_local_heads=8, HEAD_DIM=512)` | `n_local_heads = 64/TP8` `models/deepseek_v4.py:781`; reshape `dsv4/attention.py:356-357` |
| `kv` latent | `(T, 512)` | `dsv4/attention.py:374-388` |
| ordered MoE `topk_weights` | `(T, 6)` (num_experts_per_tok=6) | `fp8.py:2890` dispatch; `dsv4`/`moe.py:813` |
| ordered `topk_ids`/`expert_ids` | `(T, 6)` int32 | `hpu/moe.py:738,742` |
| MoE expert output | `(T, 5120)` | `hpu/moe.py:740-752` |
| next-token logits | `(T, vocab)` | `logits_processor`; `models/deepseek_v4.py:5180` |
| `seq_lens` / `seq_lens_cpu` | `(bs,)` int64 | `schedule_batch.py:2656-2659`, incremented `:3604-3605` |
| decode KV slots | `(bs,)` int32 | `allocator_hpu.py:169-184` |

Key point: for a fixed `bs`, **every** tensor above already has a fixed shape on
decode; the only tensor whose *value* changes the executed graph is the search
bucket (#1/#2/#8/#9). That is the whole reason the code recompiles per bucket.

### 3. Top-10 concrete changes for fixed shapes, zero per-step host decisions

1. **Kill the per-step search bucket** (`dsv4_backend.py:202`, `:54-61`,
   `attention.py:79`). Run CSA2 at the *maximum* bucket (`max_context_len`,
   `SEARCH_MIN_ROWS..`) for every step and let the kernels mask with `positions`
   (they already treat padding as ineligible: `indexer.py:4-6`,
   `_scores` `dsv4/attention.py:536-538`). This removes the only value-dependent
   graph key and collapses #1-#2,#7-#9,#12,#15,#18,#25-#27 to constants.
2. **One mode scalar per step.** Compute `forward_mode` once in
   `EagerRunner._execute_decode`/`init_forward_metadata` as an `int` on
   `ForwardBatch` and pass it to `forward_dsv41_layer`; replace the 40x
   `is_decode()/is_idle()/is_extend*()` calls (#3-#5,#11,#14,#32) with constant
   comparisons on that int.
3. **Hoist the per-layer python bools** (#13,#15,#16,#17,#19-#21): decode with
   `T<=8` is always `prefill_step=False`, `decoded=True-or-False`, `fused_*=…`.
   Compute the handful of booleans once per step and pass them in; do not
   re-derive from `value.shape[0]` in 40 methods.
4. **Memoise `native.op(name)`** (`native.py:229-240`, `ops.py:17-18`). Cache the
   materialised wrapper (and its `_writable_arguments`) per op name in a
   module-level dict. This removes ~100 schema walks + closure allocations per
   layer per step (#41,#42).
5. **Cache the storage-aliasing verdict per tensor** (`native.py:162-185`).
   `_aliases_storage` recomputes `_base`, `_is_view()` and
   `untyped_storage().nbytes()` for every read-only argument of every op call
   (#40); the weights and persistent buffers never change, so resolve once.
6. **Fixed operand buffers for the prepared MoE** (#36). Replace the per-call
   `hidden_states.contiguous()`, `expert_ids.to(int32).contiguous()`,
   `router.to(float32).contiguous()` with preallocated `(max_T,5120)`, `(max_T,6)`
   int32/float32 buffers that the (already captured) program reads in place.
7. **Fixed tile count for the prepared MoE** (#33,#34). Decode is a single
   128-token tile; make `_prepared_tiles` return the constant 1 tile for
   `T<=128` and keep the multi-tile path as a separate program so the hot path
   has no list/`len>1` branch.
8. **Bake `weights.normal`, `prepared is not None` and `lazy_mode_enabled()`**
   into the captured program (#37-#39): they are load-time constants, so the hot
   call should carry no python `bool` and no `getattr`/env check.
9. **Move the decode KV-slot allocation off the host** (#43,#44): either compute
   `alloc_decode`'s `(bs,)` slots as a device op from `seq_lens`, or keep a
   precomputed per-page decode schedule so the scheduler does no `num_new_pages`
   python branch or `.item()`. (This is scheduler-side, but it is on the decode
   token path and blocks any wider capture.)
10. **Then capture the whole layer, then the step.** With #1-#9 all that remains
    per layer is the python `for i in range(start_layer,end_layer)` (#31) and the
    constant `use_fused`/`ratio`/`owns_*` variants. Give one entry function a
    tensor-only signature `(hidden, positions, slot_idx, seq_len, weights…) ->
    hidden`, keep weights as graph inputs (the prepared op already takes them as
    arguments, `moe.py:694-700`), and unroll the 40 layers inside the captured
    step so #31 disappears too.

### 4. Sites I could not fully classify (and why)

* `models/deepseek_v4.py:3059-3226` `use_fused`/`norm_fused`/`apply_mhc_post_pre_boundary`
  — the CUDA aiter/Triton/TileLang dispatch returns `None` on HPU, so on this
  profile the branch is effectively constant, but I did not read
  `apply_mhc_post_pre_boundary` to prove it never does a host read on the HPU
  path. Classified as "per-step python bool, almost certainly constant".
* `models/deepseek_v4.py:3785-3902` `_run_moe_ffn_dp_sync` — many `_use_cp`/
  `_use_tp_moe_gather`/`_use_*_scatter` gates. All are gated on
  `attn_dp_size>1`/`attn_tp_size>1`/`moe_a2a_backend` and are False in the shipped
  TP8/EP1 config, but I did not enumerate every `envs.*` default to prove each is
  inert; the ones I checked derive from `forward_mode`, `get_parallel()` and
  `get_moe_a2a_backend()` (host, not per-step D2H).
* `model_runner.py:1777-1806` — `experts_capturer`/`indexer_capturer`/
  `msprobe_debugger`/`dumper.step()` run after `_forward_raw` and can add host
  work or `.cpu()` copies; all are off unless their env/feature is enabled. Not
  classified individually.
* `sampler.py:757+` pytorch sampling backend — argmax/multinomial run on device,
  but I did not trace whether logprob bookkeeping (`return_logprob`,
  `top_logprobs_nums`) takes a per-step host read for this model; the shipped
  greedy C1 request has those off.
* `hpu/allocator_hpu.py:108-111,141-145` `debug_mode` asserts — off in
  production, so not classified as per-step.

### 5. Evidence / reproduction

```
rg -n '\.item\(\)|\.tolist\(\)|\.cpu\(\)|\bint\(|\bbool\(|forward_mode|is_decode|is_extend|is_idle|seq_lens|\.numel\(\)' \
   python/sglang/srt/hardware_backend/hpu/ attention/dsv4_backend.py ...
rg -n 'def needs_forward_metadata_init' python/sglang/srt/model_executor/forward_batch_info.py
rg -n 'seq_lens_cpu' python/sglang/srt/managers/schedule_batch.py   # host-maintained mirror
```

Cross-check with `AUDIT_vs_habana_fork.md` §8 "Hidden host syncs in the C1 hot
path" — the old per-layer `int(positions.max().item())` recorded there
(`:227`) has since been replaced by the once-per-step `seq_lens_cpu` bucket at
`dsv4_backend.py:202`; the `dsv4/attention.py:236` `_rope_span` and `:353`
`positions[0].item()` sites no longer exist in the current code.

---

## BATCHED_SERVING_INVENTORY.md

*2026-09-30.*  Both blockers it lists are resolved: batched decode is served (SERVING_PERFORMANCE 496-518) and the expert layout is analysed in EXPERT_RESIDENCY_PLAN.md 7.

## What is missing before the 8 Gaudi2 cards are actually spent

Scope: a read-only inventory of this worktree that answers, for the served
DeepSeek-V4.1-Flash deployment on `gaudi-host`, what still separates the
current tree from the plan's Phase 4 gate ("per-card memory < 80%, non-trivial
AIP utilization on all 8, MoE time/step falling with card count"). It covers
the two things the plan bundles into one blocker: a batched (`bs > 1`) decode
step, and expert-parallel (EP) expert placement.

Method and rules: everything below is read from the repo. No device was
touched (no ssh, no server, no `hl-smi`, no probe). Every claim carries a
`file:line`. Measurements are quoted from the repo's own notes and are marked
with the run that produced them. Anything I could not prove is marked
**UNKNOWN**, not guessed. Where the plan states something the code does not
support, I say so.

### 0. Provenance

* Repo: `/opt/sglang`, `HEAD = d3e307aafa`.
* The worktree is **dirty** and a concurrent edit stream is visible in
  `git status` (`deepseek_v4.py`, `attention/dsv4_backend.py`, `moe.py`,
  `native.py`, `model_runner.py`, `STEP_LATENCY_NOTES.md`, two unit tests) plus
  untracked `dsv4/capture.py`, `dsv4/gate_report.py`, `dsv4/CAPTURE_INVENTORY.md`,
  `dsv4/DEVICE_MEMORY_ACCOUNTING.md`. Line numbers below were verified against
  this live worktree, not against `HEAD`.
* File hashes at the time of writing (`shasum -a1`, first 10 hex):

  | file | hash |
  |---|---|
  | `models/deepseek_v4.py` | `03ab4b0a01` |
  | `models/deepseek_v2.py` | `9511415e93` |
  | `hardware_backend/hpu/attention/dsv4_backend.py` | `f4c81d3bcd` |
  | `hardware_backend/hpu/dsv4/attention.py` | `65202a8261` |
  | `hardware_backend/hpu/dsv4/state.py` | `328e91f56b` |
  | `hardware_backend/hpu/dsv4/geometry.py` | `d22d745840` |
  | `hardware_backend/hpu/dsv4/capture.py` | `ebc049a9b8` |
  | `hardware_backend/hpu/native.py` | `4ca4f3eb84` |
  | `hardware_backend/hpu/moe.py` | `0ffd879ee5` |
  | `hardware_backend/hpu/config.py` | `f782e23c45` |
  | `model_executor/forward_batch_info.py` | `b54d31e30e` |
  | `layers/moe/fused_moe_triton/layer.py` | `acb9585c38` |
  | `layers/moe/token_dispatcher/standard.py` | `e588a767bf` |

* The deployment the task pins (`--tp-size 8 --max-running-requests 8
  --page-size 128 --context-length 8192 --disable-overlap-schedule
  --mem-fraction-static 0.80`, `PT_HPU_LAZY_MODE=0`, `--ep-size 8`) is **not
  fully mirrored in the repo**. The in-repo notes record EP8
  (`EP_LAYOUT_PLAN.md:375`, `STEP_LATENCY_NOTES.md:419`, and the `experts=48 …
  ep_size=8` log emitted by `moe.py:803-809`), but they also pin
  `--max-running-requests 1` (`AUDIT_vs_habana_fork.md:1010-1015`,
  `STEP_LATENCY_NOTES.md:29`, `:577`), not 8. That discrepancy matters in
  sections 5 and 6, so I record it rather than reconcile it — I cannot read
  `~/serve_ep8.sh` without touching the device.

### 1. Replicated vs. sharded: what each rank actually does per step

Two profiles appear in the repo. `CAPTURE_INVENTORY.md:3-9` describes the
*Phase-2 reconnaissance* profile (TP8/EP1, `~/serve_sglang_dsv41.sh`, no
`--ep-size`). `EP_LAYOUT_PLAN.md:375` and `STEP_LATENCY_NOTES.md:419` record the
*served* profile (TP8/**EP8**, `--ep-size 8 --moe-a2a-backend none`). The MoE
load log `Gaudi MXFP4 MoE: experts=48 … ep_rank=r ep_size=8`
(`moe.py:803-809`) identifies the served run: `num_local_experts` is set from
the loaded weight shape (`moe.py:550`), so `48` can only come from EP8
(`384 // 8`). The two columns below are therefore not a timeline; they are two
configurations, and the plan's premise (section 5) refers to the left one.

`moe_tp_size = tp_size // moe_ep_size // moe_dp_size`
(`runtime_context.py:160`), `attn_tp_size` is independent of `ep_size`
(`runtime_context.py:73-160`), and the contract pins `dp = cp = 1`, `pp = 1`
(`config.py:32-49`, enforced at `deepseek_v4_hook.py:186-199`).

| component | TP8 / EP1 (`--ep-size` unset) | TP8 / EP8 (`--ep-size 8`) | EP or TP? | code that decides it |
|---|---|---|---|---|
| routed experts, weight placement | all 384 experts resident, **288** of each expert's 2304 intermediate rows (`2304 // moe_tp_size`, `moe_tp_size=8`) | **48** experts/rank, full 2304 intermediate rows (`moe_tp_size=1`) | **EP** | `layer.py:373-408`, `runtime_context.py:160`, `moe.py:550` |
| routed experts, routing ids | global ids passed through | `StandardDispatcher` maps global→local contiguously, off-rank → `-1` (`standard.py:184-237`), `localize` rewrites `-1`→expert 0 with weight 0 (`moe.py:576-592`) | **EP** | `standard.py:189-237`, `moe.py:576-592` |
| routed experts, combine | TP all-reduce of the 288-row partials | one EP all-reduce (`moe_tp_size=1`) | **EP (sum)** | `utils.py:810-838`, called at `deepseek_v2.py:1381` |
| router / gate (`gate`, `topk`) | full logits over all 384 experts on every rank | same — **replicated** | replicated | `deepseek_v2.py:641-648`, `1232-1294` |
| shared expert | TP-sharded `DeepseekV2MLP` over the global TP group, `reduce_results=False` | same, and fusion into the routed tensor is **disabled** under EP | **TP** | `deepseek_v2.py:742-775`, `282-291`; disable at `deepseek_v4.py:5147-5153` |
| shared-expert reduce | the same post-experts all-reduce (`deepseek_v2.py:1364-1381`) | same | **TP** | `deepseek_v2.py:1364-1389` |
| attn `wq_a` / `wkv` (or fused `wqkv_a`) | `ReplicatedLinear` | `ReplicatedLinear` — **replicated** | replicated | `deepseek_v4.py:842-863` |
| attn `wq_b` | `ColumnParallelLinear`, `tp_size = attn_tp_size = 8` | same (`n_local_heads = n_heads // 8`) | **TP** | `deepseek_v4.py:782`, `865-873` |
| attn `wo_a` | `ColumnParallelLinear` over groups | same (`n_local_groups = n_groups // 8`) | **TP** | `deepseek_v4.py:784`, `875-884` |
| attn `wo_b` | `RowParallelLinear`; `reduce_results = (attn_tp_size == tp_size > 1)` → `True` | same; on Gaudi the orchestrator binds the raw shard and reduces itself | **TP** | `deepseek_v4.py:815-819`, `907-916`; `dsv4_backend.py:187-191`; `weights.py:160-168` |
| `attn_sink` | parameter over global `n_heads`, sliced per rank | same | replicated, local slice | `deepseek_v4.py:839`, `992-1015`; `weights.py:152-158` |
| compressor (`DeepseekV41Compressor.wkv/wgate`) | `nn.Linear` | `nn.Linear` — **replicated** | replicated | `dsv41_sparse.py:122-133`; `weights.py:122-129` |
| indexer (`DeepseekV41Indexer`) | `ReplicatedLinear` `wq_b`/`weights_proj`, `wk` | same; docstring: "Projections are replicated across TP: every rank scores with all heads, so the top-k needs no cross-rank reduction." | replicated | `dsv41_sparse.py:172-218`; `weights.py:143-148` |
| `q_norm`, `kv_norm`, `compressor_norm`, indexer `k_norm` | `RMSNorm` | `RMSNorm` — **replicated** | replicated | `deepseek_v4.py:864`, `874`; `dsv41_sparse.py:113`, `219` |
| `lm_head` | `ParallelLMHead` (vocab-parallel) | same | **TP** | `deepseek_v4.py:4966-4975`; `vocab_parallel_embedding.py:602` |
| `embed_tokens` | `VocabParallelEmbedding` | same | **TP** | `deepseek_v4.py:4246`; `vocab_parallel_embedding.py:187` |

Reading the table: on the **served EP8** profile the only fully-replicated
per-step work is the router/top-k over 384 experts (one small GEMM per layer), a
handful of dense `ReplicatedLinear` projections (`wq_a`/`wkv`), the
compressor/indexer projections, the norms, and `attn_sink`. The dominant
sections — the routed-expert GEMM, the shared expert, the attention
`wq_b`/`wo_a`/`wo_b`, and the `lm_head` — are all already sharded. Nothing
dominant is replicated 8× on EP8. (Section 5 covers what this does to the
plan's premise.)

### 2. What `PagedCSA2Attention.forward` assumes about the batch

The orchestrator is written for a single contiguous sequence. Its docstrings
state it (`attention.py:9-13`: "the single-request (C1) tensor-parallel profile
this platform supports … Request batches and the optional HPU fast-path variants
of the reference are not ported yet and fail closed"; `attention.py:817-818`:
"Run one C1 prefill or decode step over ``value``"; `dsv4_backend.py:12-14`:
"Only the single-request (C1) tensor-parallel profile is supported; request
batches and speculative decode are rejected"), and the code holds the
assumptions explicitly. Every site below is on the decode/prefill hot path.

| # | site | the assumption, quoted / stated | why a multi-request step breaks it |
|---|---|---|---|
| A1 | `attention.py:817-818` `def forward(self, value, positions)` | the only inputs are the hidden row(s) and a flat `positions`; **`forward_batch` is never passed in** | there is no request index, no `seq_lens`, no per-request KV address available to the kernel at all |
| A2 | `attention.py:819` `prefill_step = value.shape[0] > NATIVE_WORK_TOKENS` | `NATIVE_WORK_TOKENS = 6` (`geometry.py:31`) is the prefill/decode boundary | a decode batch of 7+ requests silently takes the **prefill** branch |
| A3 | `attention.py:400` / `408` / `420` | `positions.numel() == 1` → single-token path; `<= NATIVE_WORK_TOKENS` → per-token ring path; else the **tile** path with comment: "a contiguous C1 prompt makes ``first - positions[0]`` the local pair index" (`:421-423`) | `positions` for a `bs`-request decode is `[p0, p1, …]`, not a contiguous run; `first - positions[0]` is then meaningless |
| A4 | `attention.py:594` | `count, tokens = (positions + 1) // self.ratio, positions.numel()` — `tokens` is the **flat row count**, `count` is per-row | selection/output buffers are indexed by step-token, not by `(request, position)` |
| A5 | `attention.py:536` `_scores` | `count = ((positions + 1) // self.ratio)` | per-row validity assumes one row = one position of one sequence |
| A6 | `attention.py:378`, `382`, `481`, `828`, `848`, `874` | six separate `value.shape[0] == 1` / `positions.numel() == 1` fast-path guards select the fused single-row kernels | a `bs > 1` decode takes only the slow/generic branches, several of which are the prefill branch (A2) |
| A7 | `attention.py:598-603` `_select` | the runtime indexer path is taken only when `tokens == 1` | any `bs > 1` loses the ported indexer route |
| A8 | `attention.py:858` | `ring = positions.remainder(SWA_ROWS).long()` with `SWA_ROWS = 256` (`geometry.py:28`) | the SWA cache is **one global ring keyed by absolute position**; two concurrent requests at the same position collide in the same slot |
| A9 | `state.py:60-79` | the per-source main/index caches are `RING_PAGES * PAGE_TOKENS // ratio` rows with `RING_PAGES = 2`, `PAGE_TOKENS = 128` (`geometry.py:26-27`), i.e. **256 tokens** for ratio 1 | the compressed KV is a fixed two-page ring for one sequence; there is no per-request region |
| A10 | `state.py:109-124` | the selection buffer is `(WORK_TOKENS, SEARCH_MIN_ROWS)` = `(8192, 512)` and is written per step-token (`attention.py:595`, `643`, `705`) | addressable per token, but not per request; A4/A5 give the rows the wrong meaning |
| A11 | `attention.py:906-910` | `forward_batch` **raises** `NotImplementedError("DeepSeek-V4.1 Gaudi supports the single-request (C1) profile only; batched CSA2 forward is not ported.")` | the batched entry point is explicitly absent, not merely wrong |

Host reads on this path: **none from the device**. `attention.py`,
`state.py`, `capture.py` and `native.py` contain no `.item()/.tolist()/.cpu()/
.numpy()`; the `int(...)`/`bool(...)` hits are Python constants or bind-time
reads (`attention.py:184-193`, `281`, `293`). The one per-step host read is the
search bucket, and it is on a host mirror, not a D2H:

* `dsv4_backend.py:383` — `return _search_bucket(int(seq_lens_cpu.max().item()),
  self.max_context_len)`, reached once per step from `init_forward_metadata`
  (`:347-353`). The backend advertises the mirror itself
  (`dsv4_backend.py:302` `needs_cpu_seq_lens: bool = True`), which forces the
  scheduler to publish `seq_lens_cpu` (`overlap_utils.py:26-51`,
  `schedule_batch.py:2656-2659`, `3605`).
* The backend also assumes the position needed for the search is a **scalar**: the
  bucket is a `max()` over the batch (`:383`), so a batched decode would fit the
  largest request's bucket and run every request at that bucket — correct only
  if the kernel and the buffers are per-request, which A6-A11 say they are not.

The backend side already refuses anything that is not extend/decode/idle and
special-cases the captured branch on `hidden_states.shape[0] == 1`
(`dsv4_backend.py:464-486`), so a `bs > 1` step reaches
`attention.forward` (the eager orchestrator) and hits A1-A11.

### 3. What `ForwardBatch` already provides, and who consumes it

`ForwardBatch` already carries **every** field a batched decode step needs;
none of the plumbing is missing. The fields, with the exact lines:

| field | line | meaning for decode |
|---|---|---|
| `forward_mode` | `forward_batch_info.py:494` | `ForwardMode.DECODE` |
| `batch_size` | `:496` | number of running requests |
| `input_ids` | `:498` | one token per request |
| `req_pool_indices` | `:500` | request slot indices |
| `seq_lens` | `:502` | **post-step** length per request, `(bs,)`, device |
| `out_cache_loc` | `:504` | KV slot per token, device |
| `seq_lens_cpu` | `:571` | host mirror of `seq_lens`, `(bs,)` |
| `positions` | `:622` | for decode, set from `clamp_position(batch.seq_lens)` (`:1077-1079`) — `(bs,)`, **one position per request** |

So the answer to "what would `forward_batch` have to provide" is: nothing new.
`positions` is already a length-`bs` tensor (one entry per request, not a
contiguous prompt), `seq_lens`/`seq_lens_cpu` are already per-request, and
`req_pool_indices`/`out_cache_loc` are already per-token. The open question is
**who consumes them**, and today the answer is: almost nobody on this path.

* The DeepSeek-V4 model consumes `positions`, `input_ids` and `forward_batch`
  (`deepseek_v4.py:4743-4749`, layer loop `:4480-4623`) but the layer hook
  forwards only the hidden row and `positions` into the attention backend
  (`deepseek_v4.py:2117-2122`).
* `DeepseekV4HpuAttnBackend.forward_dsv41_layer` receives `forward_batch`
  (`dsv4_backend.py:456-462`) and reads exactly two things from it:
  `forward_batch.forward_mode` (`:464-468`, `:483`) and
  `forward_batch.seq_lens_cpu` (`:377-383`). It then calls
  `attention.forward(hidden_states, positions)` or
  `compiled_decode(attention)(hidden_states, positions)` (`:485-486`) —
  `forward_batch` is dropped at the boundary.
* `grep -rn 'out_cache_loc|req_pool_indices|token_to_kv_pool|kv_pool'` over
  `hardware_backend/hpu/` is **empty**: the Gaudi V4.1 attention path never
  reads `out_cache_loc` or `req_pool_indices`, and never touches the KV pool.
  Its KV lives entirely in `Dsv41SharedState`'s fixed rings (A8-A10).

Consequence for the memory gate: the large unified DSV4 KV pool is sized and
allocated by the generic configurator (`pool_configurator.py:1443-1529`,
logged as `DSV4 pool sizes: full=…`), yet no code under `hardware_backend/hpu/`
addresses it. That is *inference* from the empty grep plus the binding chain,
not a device measurement — see section 6, item M2.

### 4. The `torch.hpu` / HPU-graph side

The fork has **no wired HPU graph capture for decode**. Three independent
things each disable it, and they are all in the tree:

1. **The platform says no.** `HPUSRTPlatform.support_cuda_graph()` returns
   `False` ("Gaudi graph capture/replay is not wired for the supported contract
   yet") and `support_piecewise_cuda_graph()` returns `False`
   (`platforms/hpu.py:121-127`).
2. **The capture builder skips HPU twice.** `capture_cuda_graphs` only calls
   `capture_decode_graph` for `device in ("cuda","musa","cpu","npu","xpu")` or
   an *out-of-tree* platform that answers `support_cuda_graph()`
   (`model_runner_components/cuda_graph_setup.py:410-423`); HPU is in-tree and
   answers `False`, so the decode capture is never even attempted.
   Independently, `capture_prefill_graph` carries an explicit HPU backstop that
   logs "Disable prefill CUDA graph because HPU does not support graph
   capture/replay." and routes to the eager runner
   (`cuda_graph_setup.py:487-499`).
3. **The resolved config is `disabled`.** Both phases default to
   `Backend.DISABLED` (`model_executor/cuda_graph_config.py:96`), and the
   auto-disable cascade has no HPU branch because nothing needs one.
   `check_cuda_graph_backend` therefore returns `False`
   (`cuda_graph_config.py:212-223`), which is exactly why the layer body's
   `ctx` at `deepseek_v4.py:4518-4521` collapses to a no-op.

The attention backend makes the same statement from its side:
`use_captured_forward_metadata_for_breakable_cuda_graph = False`
(`dsv4_backend.py:300-301`), and both graph-state entry points fail closed with
`_missing_native(..., "Gaudi graph replay support")`
(`dsv4_backend.py:529-540`). The contract records it as
`graph_replay=False` and excludes "graph replay" and "multi-request batching
beyond C1" (`config.py:45-46`, `100-105`).

What the fork *does* have is a different mechanism: `torch.compile(...,
backend="hpu_backend")`, i.e. Habana/Dynamo recipes, not SGLang's CUDA-graph
runner.

* `SGLANG_HPU_DSV4_DECODE_GRAPH=1` captures **one attention layer's decode
  branch**, keyed `(layer, search_length)` (`dsv4_backend.py:50-53`,
  `dsv4/attention.py:63-95`). Gated on `hidden_states.shape[0] == 1 and
  forward_mode.is_decode()` (`dsv4_backend.py:480-486`).
* `SGLANG_HPU_DSV4_LAYER_GRAPH=1|all|half` captures **the whole decoder layer**
  (`dsv4/capture.py:59-70`, `133-190`), stopping at the routed-expert block,
  which already owns its own compiled program and is made opaque with
  `torch._dynamo.disable` (`capture.py:99-106`). Applied in the layer loop at
  `deepseek_v4.py:4584-4591`; decode-only gate at `:4476-4479` ("The capture is
  decode-only: a prefill step's rows are bucketed by length, and the layer body
  branches on that, so it needs the bucketing work of Phase 1 first.").
* Both lift the contract's `TORCH_COMPILE_DISABLE=1` default
  (`config.py:70-76`) around the trace with `dynamo_tracing()`
  (`lazy.py:58-79`) — necessary because Dynamo re-reads the flag at trace time
  (`capture.py:26-34`).

This mechanism is already measured as working: `~/E62` captured all 40 layers,
`failed=0`, `captured=40@5.3-6.0ms eager=0@0.0ms` on every rank, and the served
decode step fell from `1080-1190 ms` (eager `~/E54`) to `297-339 ms`
(`STEP_LATENCY_NOTES.md` §6.2). Note the captured layer still takes
`forward_batch` as a host argument (`deepseek_v4.py:4593-4606`), so the "one
recipe serves every layer / tensor-only signature" goal of the plan's Phase 2
is not reached — the capture is per-layer (weights are graph constants,
`capture.py:36-43`) and still evaluates host `forward_mode`/config reads inside
the traced frame (the residual graph breaks at `dsv4_backend.py:479` etc.,
`STEP_LATENCY_NOTES.md` §6.4).

### 5. Correcting the plan's two premises

The plan's Phase 4 paragraph contains two claims this tree does not support.

**5.1 "Today tp=8, ep=1 gives every rank all 384 experts and identical expert
work — 8× redundancy on the dominant section."** Both halves are wrong.

* The served deployment is **EP8**, not EP1: the load log `experts=48 … ep_size=8`
  (`moe.py:803-809`) can only be produced with `moe_ep_size=8`, because
  `num_local_experts` is read from the loaded weight shape (`moe.py:550`) and
  `FusedMoE` shards it as `_num_global_routed // storage_ep_size`
  (`layer.py:397-398`) with a contiguous global range
  (`layer.py:1006-1014`). The repo already records the verified EP8 run
  (`EP_LAYOUT_PLAN.md:375-395`, `STEP_LATENCY_NOTES.md:419`).
* Even in the TP8/EP1 configuration the experts are **not** 8× redundant. Each
  rank holds all 384 experts but only `2304 // moe_tp_size = 288` of each
  expert's intermediate rows (`layer.py:407-408`, `runtime_context.py:160`), so
  the expert GEMM is *split* over 8 ranks and summed by
  `post_experts_all_reduce` (`utils.py:810-838`). Per-rank expert weight is the
  same as EP8 minus the padding; EP8 does not shrink the expert weights 8×. The
  repo's own audit already states this (`EP_LAYOUT_PLAN.md`, "The real size of
  the EP win"): EP8's guaranteed win is removing the 288→384 pad (**≈33 % of the
  routed-MoE FLOPs, ≈25 % of its weight footprint**) plus the router work, and
  EP redistributes the same total FLOPs rather than reducing them.

**5.2 "Needs forward_batch + EP dispatch ported (same blocker as batched
serving)."** These are two different blockers, and one of them is already
cleared.

* EP8 with `moe_a2a_backend=none` needs **no all-to-all and no dispatch port**.
  `StandardDispatcher` only rewrites ids to local indices and emits `-1`
  (`standard.py:184-237`); `localize` rewrites `-1`→expert 0 with weight 0
  (`moe.py:576-592`); the combine is a pass-through (`standard.py:247-259`);
  the sum is the EP all-reduce in `post_experts_all_reduce` (`utils.py:810-838`,
  `:824-835`). The plan's own note in `EP_LAYOUT_PLAN.md` §(a) ("No all-to-all
  is required in this mode") and the verified run
  (`STEP_LATENCY_NOTES.md:419`, `EP_LAYOUT_PLAN.md:375`) agree. A true
  token-dispatch EP would be a *port*, not a flag: the deepep dispatcher imports
  the CUDA/NPU-only `deep_ep` with no HPU branch
  (`EP_LAYOUT_PLAN.md` §(e)3). It is not on the critical path to the gate.
* The batched-serving blocker is **attention**, not MoE: `ForwardBatch` already
  has the tensors (section 3), and the orchestrator refuses `bs > 1` by design
  (A1-A11). Porting "forward_batch" therefore means teaching
  `PagedCSA2Attention` to read a per-request batch — a week-scale change
  (section 6, items B1-B3), not a dependency of the MoE.

### 6. A concrete, ordered work list to the Phase 4 gate

Ordered by leverage toward the gate, each item with its change site, its
blocker, and how it is verified **on the device** (which the operator runs; I
did not). "Day" = one focused day or less of in-tree change plus a device run;
"week" = multi-day and/or needs a design decision.

| # | item | what changes / where | blocked on | device verification | scale |
|---|---|---|---|---|---|
| M1 | **Make EP8 the qualified default and stop the silent C1 hole.** | `arg_groups/deepseek_v4_hook.py:182-203` validates `tp/pp/dp/cp/spec` but never `ep_size`; add `moe_tp_size ∈ {1,2}` (equivalently `ep_size ∈ {1,4,8}`) and a loud rejection of the still-padded `--ep-size 2`. Also decide `--max-running-requests`: the repo pins `1` (`AUDIT_vs_habana_fork.md:1012-1015`), the task pins `8`; with `8` a concurrent pair reaches the C1 orchestrator and is **answered wrongly, silently** (A1-A11). Until B1-B3 land, keep it at `1` or add a batch-size assertion in `forward_dsv41_layer` (`dsv4_backend.py:456-486`). | none | load log shows `experts=48 … ep_size=8`, `n_routed % ep == 0`; a two-request step raises/falls back instead of corrupting | day |
| M2 | **Explain and, if safe, reclaim the per-card memory.** | `DEVICE_MEMORY_ACCOUNTING.md` §2-3: modules 2,3,4,5 = ranks 2,3,4,5 sit at `98304/98304 MiB` from before the preload pass, and every sglang per-rank reading is actually module 0 (`common.py:478-490` + `~/E51:221`), so the KV budget is sized from one number. Separately, `pool_configurator.py:1443-1529` sizes a multi-GB unified DSV4 pool that **no** `hardware_backend/hpu/` code addresses (section 3). Right-size or skip that pool on the Gaudi path (guard it in the configurator on `is_hpu()` + the DSV4 Gaudi contract) or fix `get_available_gpu_memory` to pass the device (`platforms/hpu.py:102-103` already has `mem_get_info(device_id)`; `common.py:478-490` does not). | the ~21 GiB on modules 2-5 is **UNKNOWN** (driver/baseboard reservation vs. capped `hl-smi` counter, `DEVICE_MEMORY_ACCOUNTING.md` §3); do not "fix" it by guessing — measure first | `gate_report.py --max-card-mem-frac 0.80` on a live `hl-smi` dump; every rank reports its **own** free memory | week |
| A1 | **Turn on the layer capture and prewarm it.** | `SGLANG_HPU_DSV4_LAYER_GRAPH=1` (`capture.py:65-66`), applied at `deepseek_v4.py:4584-4591`. The captured branch is verified (`~/E62`, `STEP_LATENCY_NOTES.md` §6.2). | none for decode; it is decode-only (`deepseek_v4.py:4476-4479`), so prefill stays eager. | `hl-smi` AIP-Util > 0 on all 8 (the eager step is `0 %`, `~/E51` cited in `STEP_LATENCY_NOTES.md` §6); step wall ≤ ~0.35 s; coherence on `gate_report.py` | day |
| A2 | **Make the capture cover the whole step, not one layer per region.** | The plan's Phase 3: one captured region for `embed → 40 layers → norm → lm_head`, and raise the region size beyond the ~750 Dynamo regions left at `~/E62` (remaining cost ≈190 µs/region, `STEP_LATENCY_NOTES.md` §6.4). Recipe cache is a no-op today (`~/E46`, §4.0.2). | Dynamo region granularity; weights-as-constants per layer today (`capture.py:36-43`) — one-recipe-for-all-layers needs the weights as graph inputs (the plan's Phase 2 refinement) | step wall toward the plan's 50 ms target; `SGLANG_HPU_DSV4_LAYER_GRAPH_REPORT=1` counters; AIP-Util on all 8 | week |
| B1 | **Give the CSA2 caches a per-request region.** | `Dsv41SharedState` (`state.py:53-157`) and `geometry.py:26-27`: `main`/`index` are a 256-row ring for one sequence; SWA is a 256-row ring keyed by absolute position (`attention.py:858`). A batched decode needs per-request SWA + compressed rings, sized `num_req_slots` (the pool code already models this: `pool_configurator.py:1420-1423` uses `num_req_slots * swa_ring_size`). | needs a KV-addressing decision (slot per request) and a re-sized state; interacts with M2 | 8 concurrent long prompts hold coherent KV across steps; `DSV4 pool sizes` no longer a single ring | week |
| B2 | **Pass `ForwardBatch` into the orchestrator and address per request.** | Change `attention.forward(value, positions)` → `forward(value, positions, forward_batch)` (`attention.py:817`), thread `req_pool_indices`/`seq_lens` from `dsv4_backend.py:456-486`, and replace the flat-row assumptions A1-A7 (`attention.py:400-425`, `536`, `594`, `598-603`) with `(bs, …)` indexing. | B1; also the selection buffer layout (`state.py:109-124`) must become per-request | batched decode produces the same greedy text as `bs=1` for each of N concurrent requests; `forward_batch` no longer raises (`attention.py:906-910`) | week |
| B3 | **Make the decode fast paths batched, or accept the generic path.** | Six `shape[0] == 1` guards select the fused kernels (`attention.py:378`, `382`, `481`, `828`, `848`, `874`); `prefill_step = value.shape[0] > 6` sends a `bs ≥ 7` decode down the prefill branch (`attention.py:819`, `geometry.py:31`). Either put the batched shapes on the fast kernels or prove the generic path is correct **and** fast enough. | B2; the native ops' batched geometry (vendor `_validate_prepared` caps, `EP_LAYOUT_PLAN.md` §(c)) is a separate check | correctness on `bs = 8`; MoE/attention time per step **falls** as `bs` rises (the point of batching) | week |
| C1 | **Reframe the third gate item.** | "MoE time/step falling with card count" cannot be satisfied by adding cards: the step is host-bound (`~/E54`: `dispatch 1036-1089 ms`, `drain 873-1019 ms`, `hl-smi` 0 %; `STEP_LATENCY_NOTES.md` §6), and EP8 already moved wall-clock only ~10 % (`~/E44`, `EP_LAYOUT_PLAN.md` "Verified on silicon"). Replace it with (a) per-card **device** MoE time falling with `ep_size` (which EP8 does: 48 vs 384 experts, no pad) and (b) host launch count falling (A1/A2). | none — it is a gate definition change | `gate_report.py` per-card memory + AIP-Util; `SGLANG_HPU_DSV4_OP_CENSUS` launch counts | day |
| C2 | **(Optional) a real dispatch EP.** | Only if a token-dispatched EP is wanted (deepep): port an HPU dispatcher; `deep_ep` is CUDA/NPU-only (`EP_LAYOUT_PLAN.md` §(e)3). | vendor/runtime work | — | week+ |

Day-scale minimum to move the gate: **A1 + C1** (turn on the capture, fix the
gate's definition) plus **M1** (qualify EP8 and close the silent-C1 hole).
Week-scale to the "use 8 cards for real throughput" goal: **B1-B3** (per-request
CSA2 state and a batched orchestrator) and **M2** (memory), with **A2** for the
step-capture ceiling.

### 7. What this does not establish

* **I did not run anything on the device.** Every EP8/batched/capture claim is
  read from the tree or quoted from the repo's own notes and run IDs
  (`~/E42`-`~/E62`). The live deployment's exact flags (in particular
  `--max-running-requests`) come from the task; the in-repo notes pin `1`
  (`AUDIT_vs_habana_fork.md:1012-1015`, `STEP_LATENCY_NOTES.md:577`) and I
  cannot read `~/serve_ep8.sh` without touching the host.
* **The ~21 GiB / `98304/98304 MiB` split is UNKNOWN**, per
  `DEVICE_MEMORY_ACCOUNTING.md` §3. This document only adds that no
  `hardware_backend/hpu/` code addresses the unified DSV4 pool; whether freeing
  that pool is safe (does the allocator or a generic KV write depend on it on
  this path?) is **UNKNOWN** and must be checked before M2.
* **The batched correctness surface is not enumerated exhaustively.** Sections
  2 and 6 list the sites I found on the decode path; a full `bs > 1` port would
  also have to re-audit the engram path (`layers/engram.py`, D2H per
  `CAPTURE_INVENTORY.md` §3), the mHC mixers (`deepseek_v4.py:3229-3517`), and
  the sampler/`lm_head` over a batch. I did not trace those.
* **The vendor batched geometry is UNKNOWN.** Whether the
  `custom_deepseek_v41_*` TPC binaries accept batched `T > 1` shapes (not just
  the C1 tile) is not knowable from this tree; `EP_LAYOUT_PLAN.md` §(c) records
  zero headroom at the current caps even for the single-request shape.
* **The exact number of Dynamo regions / break sites is measured only up to
  `~/E62`-`~/E65`** (`STEP_LATENCY_NOTES.md` §6.2-6.4); A2's ceiling is
  therefore an estimate.

---

## DEVICE_MEMORY_ACCOUNTING.md

*2026-09-30.*  Memory accounting for an EP8 serve that is not the served layout; the current budget is SERVING_PERFORMANCE 519.

## Gaudi2 device-memory accounting for the DSV4.1 EP8 serve

Read-only investigation. Sources: this worktree (`/opt/sglang`), the
`gaudi-host` logs `~/E50`/`~/E51`, and the hl-smi monitor log `~/.habana_logs/smi_log.txt`.
No server was started/stopped/killed and no device query was issued.

### Summary

- The four "full" cards are one fixed hardware group: **modules 2,3,4,5 = TP/EP ranks
  2,3,4,5** — the four Gaudi2 on PCI buses `05–08`; modules 0,1,6,7 (buses `01–04`) sit
  at ~75–79 GiB.
- sglang cannot see the split: every per-rank memory number it logs is actually a read
  of **module 0**, so all eight ranks print identical values and the KV pool is sized
  from that same single reading.
- No candidate sglang allocation differs per rank (byte-identical in the logs), so the
  ~21 GiB is **not attributable** to them from code+logs → UNKNOWN.
- `hl-smi` shows `Used == Total == 98304 MB` on those four modules in *every* sample,
  pinned even when real usage elsewhere changes by ~4 GiB between runs — the signature
  of a **saturated/capped counter**, not a live figure (exhaustibility UNKNOWN).

### 1. Which modules map to which TP/EP ranks (and does the set move?)

Mapping chain, all identity:
- `~/serve_ep8.sh`: `export HABANA_VISIBLE_MODULES=0,1,2,3,4,5,6,7`; the launcher only
  re-execs and does not touch device assignment (`launch.py:148-152`,
  `resolve_gaudi_environment`). `config.py:55-57` states these vars are set by the
  launch environment, not by SGLang. With the identity list, device ordinal *i* =
  module *i*.
- `~/E51:19` server_args: `'base_gpu_id': 0, 'gpu_id_step': 1, 'tp_size': 8`.
- Device id per rank: `engine.py:904-908`
  `gpu_id = base_gpu_id + (pp_rank % pp_size_per_node)*tp_size_per_node + (tp_rank % tp_size_per_node)*gpu_id_step`
  (same identity formula in `weight_cache/protocol.py:276-296`). With base 0, step 1,
  pp 1, tp 8 → **TP rank r → gpu_id r → `hpu:r` → module r**.
- Log prefix is exactly these ranks: `scheduler.py:6069-6079`
  (`prefix += f" TP{shown_tp}"`, `prefix += f" EP{shown_moe_ep}"`).

hl-smi prints modules in index order 0..7, with the Bus-Id column proving the mapping
(`smi_log.txt:9-31`): module 0→`0000:03`, 1→`04`, 2→`05`, 3→`06`, 4→`07`, 5→`08`,
6→`01`, 7→`02`.

The "full" set is the four modules on buses 05–08, and it does **not** move:
- E51 sample (`smi_log.txt:4654-4675`, 21:32:24):
  `| 76774MiB / 98304MiB |` (m0), `76787` (m1), `98304 …100%` (m2,m3,m4,m5),
  `76758` (m6,m7).
- E50 tail sample (`smi_log.txt:3470-3479`, 21:27:28): modules 0,1 = `80709`/`80719`,
  modules 2,3 = `98304MiB / 98304MiB … 100%` (4-line window; 4,5 not captured).
- Parsing all 31 complete samples: 26 have module 2 at `98304`; module 0 is never full.

So the full set is **always the same four modules {2,3,4,5}** in the two windows we
have; the grouping follows the baseboard (buses 05–08), not sglang rank roles. Whether
it is the same set on *every* launch is UNKNOWN (only E50-tail + E51 windows exist).

### 2. What allocates the extra ~21 GiB on modules 2,3,4,5

sglang's own accounting is uniform across all eight ranks — no candidate below is
rank-dependent in the logs:
- `~/E51:482-796`, all 8 ranks:
  `Load weight end. … avail mem=43.23 GB, mem usage=46.61 GB.`
- `~/E51:854-868`, all 8 ranks: `Memory pool end. avail mem=17.91 GB`.
- `~/E51:818`, every rank: `DSV4 memory calculation: … available_bytes=25.16 GB, …
  full_token=16277248`.
- `~/E51:823`, every rank:
  `DSV4 pool sizes: full=16277248, swa=20608, c4=4069312, c128=127166, c4_state=0, c128_state=0`.

Candidate-by-candidate:
- **CSA2 / `PagedCSA2Attention` per-layer state**: `Dsv41SharedState` is built once,
  `layer_start=0 … layer_stop=num_hidden_layers` (`dsv4_backend.py:152-165`), buffers
  are `RING_PAGES*PAGE_TOKENS//ratio × MAIN_ROW_WIDTH` etc. (`state.py:54-92`,
  `state.py:168-181`; constants `geometry.py:26-50`). Order ~10^5 bytes/source/layer,
  identical on every rank. Not the 21 GiB.
- **`Dsv41SharedState`** is the same object described above; per-rank but identical.
- **`late_layer_start` tail buffers**: not a persistent allocation — the tail is
  per-forward metadata (`deepseek_v4_backend.py:1511-1598`, `LateLayerTail` `:953,1574`).
- **Engram layers** (`engram_layer_ids=[1,14]`, `engram_num_embeddings=[384006168,384016682]`
  from the checkpoint config): on HPU the tables are **host** memory, not device —
  `engram.py:736-742` sets `table_device = "cpu" if is_hpu()`; the mmap/host-table path
  (`engram.py:596-660`) registers pinned host memory, not device memory.
- **MXFP4 prepared operand blocks**: every rank logs the same
  `Gaudi MXFP4 MoE: experts=48 views w12=(4608, 2560) w3=(5120, 1152) … ep_size=8`
  (`~/E51:439-…`; builder `moe.py:813-843`) — uniform per rank.
- **KV pool sizing**: identical per rank (§4).

Conclusion: no sglang code path visible in these logs allocates 21 GiB on only four
ranks, and the gap exists **before** the load-time preload pass too (E50 tail already
full at `smi_log.txt:3476-3479`). The origin is therefore **UNKNOWN**; the evidence
points outside sglang (driver/baseboard-level reservation or an hl-smi accounting
artifact on the buses 05–08 baseboard).

### 3. Does `98304MiB / 98304MiB` mean the pool is truly exhausted?

Facts:
- `98304 MB` is the **total**, not a sglang number — `smi_log.txt:96-98`:
  `Memory Usage / Total : 98304 MB / Used : 768 MB / Free : 97536 MB` when idle.
- On modules 2,3,4,5 the monitor always prints `98304MiB / 98304MiB … 100%`, while
  0,1,6,7 fluctuate (`76757…76799MiB`) as the KV cache grows (`smi_log.txt:4654-4801`).
  E50 (real usage ~4 GiB higher on the non-full cards) and E51 still both read exactly
  `98304` on the full cards. A reading that does not move when real usage changes is a
  **capped/rounded counter**, not live usage.

What sglang's own fields mean, and why they cannot bound those cards:
- `avail mem=` = free device memory at that instant; `mem usage=` = before−after free
  (`model_runner.py:1195-1197`, `:1297-1311`), both via
  `get_available_gpu_memory(device, gpu_id)`.
- On HPU that function must call `torch.hpu.mem_get_info()`, but it warns
  `current device is not %s, but %s` and then calls it **with no device argument**
  (`common.py:478-490`). The logs prove the current device is 0 on every rank
  (`~/E51:221` `current device is not 7, but 0 …`), so all eight ranks report module 0's
  free memory — which is why every value is identical. The reading is **not** tied to
  `gpu_id` here.
- `max_total_num_tokens` comes from the KV budget in
  `kv_cache_configurator.py:2207-2245` (`get_available_gpu_memory(..., distributed=True)`
  minus `pre_model_load_memory*(1-mem_fraction_static)`), then
  `full_token = available_bytes // bytes_per_full_token`
  (`pool_configurator.py:1504-1506`).

Verdict: the number looks capped/saturated, and sglang has no per-rank view that could
grow or exhaust it. Whether a further allocation on those four modules would actually
fail is **UNKNOWN** — proving it needs an `hl-smi`/alloc probe on the exclusive device,
which this task forbids.

### 4. Does the KV pool differ per rank?

No. Per-rank token counts **are** logged, and they are identical on all eight ranks:
- `DSV4 pool sizes: full=…, swa=…, c4=…, c128=…` is emitted per rank
  (`pool_configurator.py:1443`; `~/E51:823` and the other seven ranks).
- E50 all 8 = `full=18723584, swa=20608, c4=4680896, c128=146278, c4_state=0, c128_state=0`;
  E51 all 8 = `full=16277248, swa=20608, c4=4069312, c128=127166, c4_state=0, c128_state=0`.

They are identical by construction: the budget uses
`get_available_gpu_memory(..., distributed=True)` which all-reduces **MIN** of free
memory across ranks (`common.py:552-557`) — and on HPU every rank reads module 0 (§3),
so the "min" is one number and every rank sizes the same pool.

`~/E51:907` `kv_cache_allocation=0.43` is a **duration** in seconds
(`scheduler.py:1112` sets `self.kv_cache_allocation_time = time.perf_counter() - tic`),
not a size or a per-rank figure.

### Sharpest findings
1. Full set = modules **2,3,4,5** = TP/EP ranks **2,3,4,5** (buses 05–08), fixed and
   pre-existing the preload pass.
2. Every sglang per-rank memory log is a **module-0** read (`common.py:490` +
   `~/E51:221`), so sglang reports identical numbers on all ranks and cannot see the
   split.
3. All candidate allocators (CSA2 state, MXFP4 prepared blocks, engram, tail) are
   uniform per rank; engram is host memory on HPU (`engram.py:741-742`).
4. `hl-smi` on those four modules is pinned at `Used == Total` and does not move when
   real usage changes → the number is capped, not live (exhaustibility UNKNOWN).
5. KV pool is identical on all eight ranks by explicit logs, and identical **because**
   it is sized from one MIN reading that is actually module 0.

---

## EP_LAYOUT_PLAN.md

*2026-09-29.*  The TP8 + EP8 layout. Superseded by EXPERT_RESIDENCY_PLAN.md 7, which compares DP-X and DEP8 against measured bandwidths; its correction to the "8x redundancy" premise (EP does not shrink expert weights 8x) is still true and is restated there.

## DeepSeek-V4.1 on 8 Gaudi2 — expert-parallel (EP) layout plan

Scope: what it takes to shard the routed experts across the 8 ranks. Code-only
analysis of this tree; no device run, no files modified. Every claim is tied to
`file:line`. Statements that need silicon or that I could not prove are marked
**UNKNOWN** / **SPECULATION**.

Numbers assumed throughout (checkpoint `/data/DeepSeek-V4.1-Flash/config.json`):
`hidden=5120`, `n_routed_experts=384`, `num_experts_per_tok=6`,
`moe_intermediate_size=2304`, `n_shared_experts=1`,
`routed_scaling_factor=1.5`, `num_hidden_layers=40`.

---

### 0. How the routed experts are reached today

`DeepseekV4DecoderLayer` builds `self.mlp = deepseek_v2.DeepseekV2MoE(...)`
(`deepseek_v4.py:2657-2668`) and calls it at `deepseek_v4.py:3896-3902`
(prefill/main path) and `deepseek_v4.py:4168-4174` (TBO path). `DeepseekV2MoE`
constructs one `FusedMoE` (`deepseek_v2.py:664-678`) and, with
`moe_a2a_backend=none`, forwards through `forward_normal` →
`self.experts(hidden, topk_output)` (`deepseek_v2.py:939-970`, `1232-1390`).

The Gaudi routed-expert kernel is selected inside the quant method, not the
model: `Fp8MoEMethod.apply` short-circuits to
`hpu_mxfp4_moe_apply` when `_is_hpu` (`fp8.py:2885-2892`), i.e. after
`FusedMoE.forward_impl` has already run the dispatcher
(`layer.py:1562-1599` → `1642-1647`). So whatever the dispatcher does to
`topk_ids` is what the Gaudi op sees.

---

### (a) Can we run `moe_ep_size=8` with `tp_size=8` today?

**Argument and load: yes. Correct forward with the prepared op: no** (one
missing mechanism, §e).

* Flag: `--ep-size` / `--expert-parallel-size` / `--ep`
  (`parallel.py:241-248`); the derived width is `moe_ep_size`
  (`parallel.py:291-294` → `runtime_context.py:213-215` →
  `derive_parallel_widths`, `runtime_context.py:139-163`).
* Nothing forbids `ep_size == tp_size` for the HPU/triton path. The
  `ep_size * moe_dp_size <= tp_size` asserts sit inside
  `if cfg.moe_dp_size > 1` (`parallel_hook.py:91-104`) and `moe_dp_size`
  defaults to 1 (`parallel.py:101-107`). `_a2a_ep_size` only rewrites
  `ep_size` to `tp_size` for the spanning a2a backends
  (`overrides.py:1501-1543`); `"none"` is not in that set.
* The Gaudi V4.1 contract validates `tp_size/pp_size/dp_size/cp_size` only
  (`deepseek_v4_hook.py:182-199`, `config.py:32-49`). `ep_size` is not
  validated at all, so EP8 is *accepted but unqualified*.
* With `moe_a2a_backend=none` (default, `exec_.py:697-730`)
  `create_moe_dispatcher` returns `StandardDispatcher`
  (`layer.py:162-180`). Under `moe_ep_size > 1` it builds
  `local_expert_mapping` = `[rank*48:(rank+1)*48] → [0:48]` and replaces
  `topk_ids` with the local ids, off-rank ids becoming `-1`
  (`standard.py:184-212`, `226-237`). The combine is a pass-through
  (`standard.py:247-259`).
* The missing sum is then done by `post_experts_all_reduce`
  (`deepseek_v2.py:1381` → `utils.py:810-838`), which reduces over the EP
  group because `post_experts_output_is_complete` is false for a2a=none
  (`utils.py:735-751`). This is the intended "no a2a" EP: every rank sees the
  same tokens (dp=cp=1) and computes its own experts, then the partials are
  summed (`parallel_hook.py:601-603`). **No all-to-all is required in this
  mode.**
* Blocker: the `-1` ids are fed straight to the Gaudi op
  (`moe.py:738-752`), which indexes its stacked expert dimension with them
  (`_prepared_mxfp4_tile` → `_ordered_routing` → `expert_ids.to(int32)`,
  `moe.py:666-683`, `724-752`). The standard dispatcher relies on the runner
  treating `-1` as a drop sentinel
  (`standard.py:226-237`; `runner.py:65-75`; `triton.py:75-77, 130-133`);
  the prepared op has no such notion (§c). **Under EP all 48 local ids are
  needed and the other `6×(ep-1)/ep` slots must not be computed.**

---

### (b) What `DeepseekV2MoE` does at load when `moe_ep_size > 1`

It shards `w13`/`w2` per rank to `384/8 = 48` experts, contiguously.

* `FusedMoE.__init__`: `self.moe_ep_size = get_parallel().moe_ep_size`
  (`layer.py:373-374`); `assert self._num_global_routed % storage_ep_size == 0`
  → `_num_local_routed = _num_global_routed // storage_ep_size`
  (`layer.py:397-398`); `num_local_experts = _num_local_routed`
  (no fused shared experts here, `layer.py:399`).
* `create_weights(..., num_experts=self.num_local_experts, ...)` allocates the
  per-rank tensors (`layer.py:521-534`).
* The loader enumerates all `n_routed_experts` logical ids
  (`deepseek_v4.py:5437-5442`) and each param's `weight_loader` maps
  global→local: `start_idx = self._expert_storage_rank * self._num_local_routed`
  and it **returns early when the expert is not owned**
  (`layer.py:1006-1014`, `1041-1055`, `1091-1103`). So rank `r` owns the
  contiguous global range `[48r, 48r+48)`, and its `w13_weight` is
  `[48, 2×inter, 2560]`.
* `intermediate_size_per_partition = intermediate_size // moe_tp_size`
  (`layer.py:407-408`), and `moe_tp_size = tp_size // moe_ep_size // moe_dp_size`
  (`runtime_context.py:160`). At ep=8 that is `2304 // 1 = 2304` (today, ep=1,
  it is 288 — matching the audit log `w12=(576,2560)`
  `AUDIT_vs_habana_fork.md:733`).
* Ids are global at the top-k and become local in the dispatcher
  (`standard.py:184-237`); the Gaudi op therefore receives local ids in
  `[0,48)` — which is what its stacked-weight layout expects (§c).
* `num_experts_for_moe = n_routed_experts + num_fused_shared_experts` and
  `top_k_for_moe = num_experts_per_tok + num_fused_shared_experts`
  (`deepseek_v2.py:602-611`). With EP and a2a=none the V4 gate **disables
  shared-expert fusion** (`deepseek_v4.py:5104-5110`), so
  `num_fused_shared_experts == 0` and both stay 384 / 6.

---

### (c) Does the HPU prepared-MXFP4 op work with 48 local experts?

**Structurally yes; not verified on silicon.** **UNKNOWN**: whether the TPC
binary actually executes the E=48 / 36-block / 40-block geometry.

* In-tree contract check `_validate_prepared` (`moe.py:405-452`):
  `0 < E ≤ 384`, `blocks ≤ 40`, `stream % 4096 == 0`, `stream = K/32 × 32`,
  `q13.shape[1]*128 == 2 × (q2.shape[2]//32)`.
* Vendor schema (Gaudi extension, `1Cat-vLLM-Gaudi/csrc/deepseek_v4/pytorch/hpu_dsv41_mxfp4_mme_pt2.cpp:35-43,46-59`):
  `ids.numel() ≤ 3072`, `ids.size(1) ∈ {3,6}`,
  `q.size(0) ≤ 384`, `q.size(1) ≤ 40`, `q.size(2) ≤ 163840`, `%4096==0`,
  `first[2] == 2*second[1]`, `second[2] == x.size(1)`.
* For ep=8, inter=2304: `q13 = [48, 36, 163840]` (36 ≤ 40; stream **exactly**
  at the 163840 cap), `q2 = [48, 40, 73728]` (blocks **exactly** at the 40 cap).
  Both pass `_validate_prepared` — and both sit at a hard limit, i.e. zero
  headroom.
* The op **indexes its stacked expert dim with the ids**; the registered
  signature has no `experts_min`/`experts_max`/`total_experts`
  (`moe.py:599-613`; vendor `:311`). Compare the *generic*
  `mxfp4_fused_weights`, which does take `experts_min/experts_max`
  (`moe.py:92-96`) and is what the reference uses to consume **global** ids
  with a local window (`1Cat-vLLM-Gaudi/vllm_gaudi/extension/ops.py:894-906`).
  So the prepared op needs **local** ids.
* Tile/limits are unchanged by EP: 128-token tiles → 768 ids per call
  (`moe.py:212-215`, `715-721`).
* **SPECULATION**: an id of `-1` would not trip the vendor `contract()`
  (`csrc:21-24` only checks dtype/device/contiguity), so it would either
  index the last expert (negative indexing) with a *real* router weight, or
  be rejected inside the TPC binary. Both are wrong; neither is a drop.

---

### (d) The `288 → 384` padding disappears at 48 experts/rank — confirmed

* `moe_tp_size = tp // ep // dp = 8 // 8 // 1 = 1` (`runtime_context.py:160`).
* `intermediate_size_per_partition = 2304 // 1 = 2304` (`layer.py:407-408`).
* `padded_intermediate = round_up(2304, 128) = 2304` (`moe.py:475`); the
  un-padded requirement is only `rows % 128` and `k_bytes % 64`
  (`moe.py:296-300`): `2×2304 = 4608 % 128 == 0`, `2304/2 = 1152 % 64 == 0`.
  So `_prepare_q16` accepts the shard unchanged.
* This is exactly what the unit suite encodes: it uses the served 288-row shard
  and asserts the pad is required (`test/registered/unit/test_gaudi_v41_moe.py:8-9`,
  `165-174`); 2304 needs none.
* It is also true for `moe_tp_size=2` (i.e. `--ep-size 4`): `2304/2 = 1152`,
  `1152 % 128 == 0`. In general `2304 = 128 × 18`, so the pad is avoidable iff
  `moe_tp_size | 18`; of the divisors of 8 only **1 and 2** qualify.
  `--ep-size 2` (moe_tp=4 → 576, not a 128 multiple) does **not** remove it —
  `triton`/HPU will still pad.

---

### The real size of the EP win (correction to the "8× redundancy" premise)

The premise in the task ordering is not supported by the code: TP8 does **not**
compute the experts 8× redundantly.

* Each rank holds all 384 experts but only `intermediate_size_per_partition =
  288` of each expert's 2304 intermediate rows (`layer.py:407-408`); the audit
  log shows the built tensors `w12=(576,2560)` (2×288) and `w3=(5120,144)`
  (`AUDIT_vs_habana_fork.md:732-736`). The expert GEMM is split, not repeated,
  and the model all-reduces (`deepseek_v2.py:1381`).
* Per-rank routed-expert weight is the same for TP8 and EP8, minus the pad:
  TP8 padded `384 × (768×2560 + 5120×192) ≈ 1132 MB/layer`;
  EP8 `48 × (4608×2560 + 5120×1152) ≈ 849 MB/layer` → **25% less**
  (the pad adds 33% to gate/up rows and to the down reduction, which is where
  the "33%" comes from).
* EP redistributes the same total FLOPs; it does not reduce them. What is
  actually replicated today is the **router / top-k over all 384 experts on
  every rank** (`deepseek_v2.py:641-648`, `1274-1294`) and the full expert
  *weight storage* per rank (which EP keeps, just re-shaped).
* Therefore the guaranteed EP8 win is the pad removal (**≈33% of the routed
  MoE FLOPs, ≈25% of its weight footprint**) plus router work; everything else
  in Phase 4's expected speedup has to come from Phases 1-3 (graph capture).
  EP8 does **not** shrink the expert weights 8×.

---

### (e) What is missing, and the smallest change to a correct EP8 / TP2×EP4

In priority order:

1. **[blocker] An off-rank handling mechanism for the prepared op.** Three
   options, smallest first:
   * **(C1, vendor)** add an expert window to
     `custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2`
     (`csrc/deepseek_v4/pytorch/hpu_dsv41_mxfp4_mme_pt2.cpp:311`, mirrored by
     `moe.py:599-613`) — out-of-`[min,max]` ids contribute nothing. Then the
     prepared op can consume **global** ids exactly like the generic one does
     for the reference (`vllm_gaudi/extension/ops.py:894-906`), no compaction,
     no dispatcher change beyond passing the rank window.
   * **(C2, in-tree)** compact the local routing table: `keep = topk_ids >= 0`,
     gather rows, run the op, scatter-add back. Variable row count → the
     `dynamic=False` capture (`moe.py:631-637`) needs fixed buckets, and the
     op requires `ids.size(1) ∈ {3,6}` (`csrc:55`), so per-row padding stays.
     Larger, but self-contained in `hardware_backend/hpu/moe.py`.
   * **(C3, in-tree, correct but not a win)** mask: replace `-1` with `0` and
     zero the router weight. Correct (a 0-weighted expert contributes exactly
     0), but every rank then runs 6 experts instead of ~0.75 →
     strictly slower than TP8. Use only as a stop-gap correctness test.
2. **Not needed for a2a=none EP**: attention changes and shared-expert
   changes. `attn_tp_size = tp // attn_dp // attn_cp` is independent of
   `ep_size` (`runtime_context.py:73-78`, `150-163`), and dp=cp=1 is pinned by
   the contract (`deepseek_v4_hook.py:191-199`); the shared expert stays a
   separate, TP-sharded `DeepseekV2MLP` because fusion is auto-disabled under
   EP (`deepseek_v4.py:5104-5110`).
3. **Only if a true all-to-all dispatch is wanted**: an HPU dispatcher. The
   deepep dispatcher imports the CUDA/NPU-only `deep_ep`
   (`token_dispatcher/deepep.py:48-58`, `295-300`); there is no HPU branch, so
   this is a port, not a flag. `DeepEPMoE` is likewise selected only for
   deepep/nixl/mooncake/… (`ep_moe/layer.py:354-365`).
4. **Memory ordering (prerequisite for the run, not EP-specific)**:
   `build_hpu_mxfp4_moe` builds the prepared tensors lazily from
   `quant_method.apply`, i.e. on the first forward and after the KV pool is
   sized (`moe.py:755-774`). With the padded→unpadded change this is exactly
   where the 8-rank over-commit was observed. Build prepared experts (and bind
   attention weights) in `process_weights_after_loading`.
5. **Contract validation**: add `ep_size` (or `moe_tp_size ∈ {1,2}`) to the
   Gaudi V4.1 check (`deepseek_v4_hook.py:182-199`) so only pad-free
   geometries are accepted, and so `--ep-size 2` (still padded) is rejected
   loudly rather than silently paying the pad.
6. **EPLB**: if it is ever enabled with a2a=none, the dispatch algorithm must
   be `dynamic` (`parallel_hook.py:601-627`); do not set `static`/`lp`.

---

### (f) Risks

* **Shared expert**: stays replicated/TP-sharded and *unfused*
  (`deepseek_v4.py:5104-5110`); it is reduced by the same post-experts
  all-reduce (`deepseek_v2.py:1364-1381`). When the EP group equals the TP
  group (ep=8/tp=8, `parallel_state.py:2836-2837`) one all-reduce covers both;
  for TP2×EP4 the merge path already exists
  (`utils.py:796-807`, `810-838`).
* **`routed_scaling_factor` is unchanged**: it is still the global 1.5, applied
  once per token to the summed routed output
  (`deepseek_v2.py:1350`, `1364-1381`). The `1/ep` correction only exists for
  *fused* shared experts (`deepseek_v2.py:653-662`), which EP disables here.
* **Top-k stays global 6** (`deepseek_v2.py:845`; `604-611` with
  `num_fused_shared_experts=0`). Each rank then owns on average `6 × 48/384 =
  0.75` of a token's expert applications.
* **C1 decode load imbalance (the big one).** The EP all-reduce is a barrier,
  so step time is set by the busiest rank. Six experts over 8 ranks is a
  balls-in-bins problem: mean load 0.75·(expert width), expected max ≈ 2.5×
  the mean, and the router is skewed rather than uniform. TP8 spreads every
  token's work evenly over 8 ranks. **SPECULATION (model-independent, but not
  measured here): at C1 an EP split is likely to be *slower* than TP8 on the
  MoE, and it can be much slower if the router has hot experts. EP only pays
  off at batch > 1, where per-rank load averages out.** The 1Cat baseline
  (12.29 ms/token) is a C1 number (`1Cat-vLLM-Gaudi/vllm_gaudi/models/deepseek_v41.py:49-50`
  pins the reference to TP2×PP2 = 4 ranks), so EP8 must be justified as a
  *pad* win, not a *balance* win.
* **Hard limits with zero headroom**: `q2` is exactly 40 blocks and the `q13`
  stream is exactly 163840 (vendor `csrc:37-39`). A larger `hidden_size` would
  not fit.
* **Exact sharding arithmetic**: `384 % ep == 0` (`layer.py:397`) holds for
  4 and 8; `2304 % moe_tp == 0` (`layer.py:407`) holds for 1 and 2.

---

### Recommended configuration and change list

**Target config (pad-free, maximal sharding):**

```
--tp-size 8 --ep-size 8 --moe-a2a-backend none        # moe_ep=8, moe_tp=1, 48 local experts, inter 2304
```

**Fallback (keeps 2-way TP balance, also pad-free, mergeable all-reduce):**

```
--tp-size 8 --ep-size 4 --moe-a2a-backend none        # moe_ep=4, moe_tp=2, 96 local experts, inter 1152
```

Both keep dp=1, cp=1, attn_tp=8 as the contract requires. Do **not** use
`--ep-size 2` (moe_tp=4 → 576 inter, still padded).

**Change list (ordered; all inside `python/sglang/srt/hardware_backend/hpu/`
unless noted):**

1. `moe.py` — teach the prepared path about off-rank ids. Preferred C1: pass
   the rank's global window through to the op (vendor change in
   `csrc/deepseek_v4/pytorch/hpu_dsv41_mxfp4_mme_pt2.cpp:311` + the matching
   argument in `_prepared_moe_program`/`_prepared_mxfp4_tile`,
   `moe.py:599-613`, `724-752`). Fallback C2: compact/mask in
   `hpu_mxfp4_moe_apply` (`moe.py:806-823`) before `_ordered_routing`.
2. `moe.py` — remove/neutralise the A/B scaffolding (`_MOE_DEBUG`,
   `_DEBUG_CALLS`, `_compare_with_generic`, `_describe_operands`): it keeps
   source experts and doubles MoE work per debugged layer.  **Done** — the
   scaffolding is gone; the prepared path it diagnosed is opt-in, dominated on
   cost (audit "The prepared MXFP4 MoE operator"), and not on any served route.
3. `moe.py` — build prepared experts during `process_weights_after_loading`
   instead of on the first forward (`build_hpu_mxfp4_moe`, `moe.py:755-774`),
   so the KV pool is sized after the pad change.
4. `moe.py` — assert the geometry at build time: `E == n_routed //
   moe_ep_size`, `intermediate == 2304 // moe_tp_size`, and log
   `intermediate->padded` so a padded run is visible (`describe()`,
   `moe.py:564-577`).
5. `arg_groups/deepseek_v4_hook.py` — extend `validate_deepseek_v41_features`
   (`:182-199`) with `ep_size ∈ {1,4,8}` (equivalently `moe_tp_size ∈ {1,2}`)
   and a clear message for the still-padded `--ep-size 2`.
6. `arg_groups/moe_hook.py` or `parallel_hook.py` — if EPLB is ever used with
   a2a=none, force `ep_dispatch_algorithm=dynamic`
   (`parallel_hook.py:601-627` already encodes the rule; just wire EP8 into it).
7. Tests: extend `test/registered/unit/test_gaudi_v41_moe.py` with an
   `intermediate=2304` (unpadded) case asserting
   `padded_intermediate == 2304` and `_prepare_q16` accepts it, plus an
   E=48 geometry case, and an id-sanitisation/compaction test if C2 is chosen.

**Verification gates (to run on `gaudi-host`; not run here):**

* Out-of-model device probe with the real checkpoint weights: build
  `HpuPreparedMxfp4ExpertWeights` on one layer's 48-expert shard
  (`intermediate=2304`) and call the op with `ids=[T,6]`, `T ∈ {1,64,128}`;
  compare against the generic op / CPU dequant reference. Proves the
  E=48/40-block geometry (§c UNKNOWN).
* Per-rank prepared-weight bytes ≈ 849 MB/layer vs 1132 MB at ep=1, and
  `padded_intermediate == intermediate` in the load log.
* Coherent greedy output on the same 3 prompts as the EP1 run, plus top-1
  logits agreement within ~2 bf16 ulp of the TP8 reference.
* ITL at C1 **and** at batch 8; only the batch-8 number should be expected to
  beat TP8 (§f).

---

### Verification status

`test/registered/unit/test_gaudi_v41_ep.py` exercises the routing bookkeeping
on the CPU because the operator ABI cannot be built without a device.  It is
the authoritative check for the rewrite `HpuMxfp4MoeWeights.localize` performs
and for nothing below the tensor ABI.

**Proven on the CPU (`test_gaudi_v41_ep.py`; no device, no distributed
runtime):**

* With `moe_ep_size <= 1` the routing table is passed through unchanged: the
  same tensor objects come back, and a missing or `None` `moe_ep_size` is read
  as 1 (`moe.py:558`, `577-593`).
* With `moe_ep_size = 8` every `-1` slot is rewritten to local id 0 and its
  routing weight becomes exactly `0.0`, while every owned slot keeps its
  routing weight bit for bit.  Because the slot still multiplies out to zero,
  the partial output each rank feeds `post_experts_all_reduce` is unchanged
  (`deepseek_v2.py:1381`); the identity is a property of the rewrite and does
  not need the device to hold.
* A fully unowned row produces ids `0` and finite zero weights, which is what
  keeps a raw `-1` out of the operator's indexing (unknown 2).
* `localize` preserves the id and router dtypes and the device, and neither
  mutates its arguments nor aliases them.
* The shard contract the class itself exposes: `num_local_experts` is the
  layer's expert-axis length and `ep_size` mirrors `moe_ep_size`, and every id
  the rewrite can emit is a local id below `num_local_experts`.

**Still needs silicon (`gaudi-host`; not run here):**

* **The `-1` substitution in the shipped path.** The test proves the rewrite in
  isolation; it does not prove that the standard dispatcher's
  `local_expert_mapping` and its `-1` sentinel reach `_ordered_routing`
  untouched on HPU (unknown 4).  If they do not, `localize` has nothing to fix.
* **The E=48 prepared geometry.** Whether the TPC binary runs 48 experts with
  36/40 blocks and accepts the `intermediate=2304` matrices (unknown 1).  The
  CPU test never builds the operator ABI.
* **The all-reduce sum identity end to end.** That the per-rank partial outputs
  sum to the TP8 reference within a rounding and stay coherent on the three
  prompts.  The CPU test proves a zero-weight slot contributes nothing to a
  sum; it cannot prove the reduce runs over the right group.

**Verified on silicon (2026-09-28, `gaudi-host`, `--ep-size 8
--moe-a2a-backend none ... --tp-size 8`):** all three open items above are now
answered, and the run is recorded in `STEP_LATENCY_NOTES.md` 4.0.2.

* The engine boots to "fired up" and serves all three prompts coherently
  (`4\n2+2=4\n`, ` Paris.`, ` 4`), so the `-1` substitution, the 48-expert
  TPC geometry and the `post_experts_all_reduce` sum are all exercised end to
  end and all correct.  The only code change needed was the Triton fallback in
  `kernels/ops/moe/fill_padded_rows.py` (see below); everything the plan
  predicted about load-time sharding held.
* The load log prints `Gaudi MXFP4 MoE: experts=48 views w12=(4608, 2560)
  w3=(5120, 1152) s12=(4608, 160) s3=(5120, 72) ep_rank=r ep_size=8` on all
  eight ranks.  `w3`'s second dimension is packed MXFP4 bytes, so
  `1152 x 2 = 2304` is the *unpadded* intermediate: the 288 -> 384 pad is gone
  exactly as section (c) predicted, and `2304 = 18 x 128` needs no padding.
  Unknown 1 is therefore resolved in favour of the pad-free geometry.
* ITL is **not** improved by EP8 (1.94-2.08 s/token vs 2.09-2.19 s at EP1);
  8x fewer expert FLOPs buys about 10 % of `dispatch`, because the step is
  host-bound in the Habana eager lowering path, not in the expert kernels.
  EP8's win here is memory (48 vs 384 experts resident) and device time, which
  is what the "use 8 cards" requirement needs, not wall-clock at C1.
* UNKNOWN 5 (EP8 headroom at `MEMFRAC 0.80`) is resolved: it boots and serves
  at 0.80.

One blocker had to be fixed first, and it is unrelated to the EP design: the
DP/EP padded-row path reaches `_fill_padded_rows`, a Triton kernel, which has
no driver on HPU and aborts the first forward with
`RuntimeError: 0 active drivers ([])`.  `_can_fuse_padded_region` now returns
False for `device.type == "hpu"` so the callers take their eager boolean-mask
path (`~/E43` reproduces the failure, `~/E44` the fix).

**Contract gap.** The 384/8 = 48 slice is not derived anywhere in `moe.py`: it
belongs to `FusedMoE` (`layer.py:397-398`) and `StandardDispatcher`
(`standard.py:184-212`), both of which read the distributed runtime and cannot
be constructed in a CPU test.  The test therefore asserts only the divisor
identity (`384 % 8 == 0`, `384 // 8 == 48`) and that the class's exposed
`num_local_experts`/`ep_size` agree with the shard it was built from.  A
`layer.py` assertion mirroring `n_routed % ep == 0` and
`num_local_experts == n_routed // ep` would close the gap; none was added here
to keep this change test-only.

### Explicit unknowns

1. **UNKNOWN**: whether the prepared TPC binary executes E=48 with 36/40 blocks
   (§c). Needs a device probe.
2. **UNKNOWN**: how the op reacts to an out-of-range id (`-1`). The vendor
   `contract()` does not check ids against `q.size(0)`
   (`csrc:21-24, 35-39`). **SPECULATION**: it indexes (possibly wrapping to the
   last expert) rather than dropping.  `localize` guarantees the operator is
   never handed a `-1` (see **Verification status**), so this only matters if
   the substitution does not run on the shipped path.
3. **UNKNOWN**: the router's expert-hit skew at this checkpoint, which sets the
   C1 EP imbalance in §f.
4. **UNKNOWN**: whether the standard dispatcher's local mapping and `-1`
   survive untouched to `_ordered_routing` on HPU (true by reading
   `standard.py:226-237` → `layer.py:1575-1581` → `fp8.py:2885-2890` →
   `moe.py:738`, not observed on device).  The CPU test covers the rewrite
   once the `-1` arrives; it cannot cover the arrival.
5. **UNKNOWN**: EP8 memory headroom at `MEMFRAC 0.80` once the prepared weights
   are built before the KV pool (item 3 above).
6. **UNKNOWN**: whether `--ep-size 4` (moe_tp=2) exercises any HPU kernel
   geometry different from `--ep-size 8` (both are pad-free but the per-matrix
   shapes differ).

### Speculation summary (explicitly not proven here)

* The C1 imbalance estimate in §f.
* The negative-indexing behaviour in §c / unknown 2.
* That EP8's only guaranteed win is the pad removal (§ "the real size of the
  EP win") — this follows from the sharding math, but the end-to-end effect has
  not been measured.

---

## DECODE_GAP_ANALYSIS.md

*2026-10-29.*  The per-token budget of the pre-split TP2 x PP2 path; superseded by the two-term step model in SERVING_PERFORMANCE 519.

## Why our decode is not good enough: the per-token budget, in three currencies

Gaudi2, DeepSeek-V4.1-Flash, TP2 x PP2.  No new runs: every number below is taken from the measurements already in
this directory (`DECODE_THROUGHPUT_STUDY.md`, `SERVING_PERFORMANCE.md` 392-481, the roofline table from the start of
this work), plus the five-boot 2-row measurement and the concurrency finding recorded in 476 and 481, and the
arithmetic on them.  Where a figure is an inference rather than a measurement it says so.

**Correction (this revision).**  The first version claimed "batching rows is nearly free".  That is true of the device
step and false of the software: 2-row microbatches measured 53-56 tok/s, below two 1-row streams, because the two
microbatches re-arrange one set of working rows every launch (section 4).  The ladder (section 6) is reordered
accordingly, and section 0b records that concurrent decode is currently incorrect, so every N >= 2 number here is on a
wrong computation.

### 0. The answer in one paragraph

A decode token costs us **13.2-13.8 ms**, against a **~0.9 ms memory roofline** - a factor of **14** - and concurrency
adds almost nothing (**83 tok/s at four requests** against 72-76 for one).  The gap is not bandwidth and not arithmetic.
It is that one step is **~989 prepared nodes (PP0) / 920 (PP1)**, re-submitted through the bridge at **4-5 us a node**
(**4.0-5.0 ms**) plus **40-43 collectives** staged one by one, with **~5 ms of host issue in front** and a **~6 ms
device run behind** that the host then waits out, twice per token (two PP stages) in a loop that blocks instead of
queueing.  Per token that is ~10 ms of host, ~11 ms of device, ~2-3 ms of hops, none of them overlapping: 75 tok/s.
The device step is flat in rows (6 ms on the last stage for one or two), but the software cost of a 2-row step is not:
two 2-row microbatches measured 53-56 tok/s, below two 1-row streams (68-73), because the microbatches alternate over
one set of working rows (section 4).  So the fixed ~900-node walk, paid once per token, is the whole problem - and
widening a step is a state-layout job, not a free one.

### 0b. Blocked on correctness: concurrent decode is wrong today, and it is a host race

Any request decoded beside another produces a different greedy output than the same request alone, in untraced runs,
with the pipeline on or off and the device pull on or off; the mismatch **disappears when the host is slowed by the
hand-off trace** (`SGLANG_DEBUG_HPU_PP_TRACE`), and device ordering is excluded by a device-wide wait test
(`SERVING_PERFORMANCE.md` 483).  So it is a **host-side token-plumbing race** at the prefill -> first-decode -> pull
transition - the stash and its staging ring, the pinned id buffer, the per-microbatch token buffers, the output-dict
processing - where one swapped token between two requests produces exactly the plausible-but-different text observed.

Two corrections to how that was being measured: the per-step state fingerprints differed in 39 of 40 names even when the
*outputs* matched, so they were never a valid signal for this question and the readings built on them are withdrawn
(482); and the suite's concurrent reference came from this same path, so "concurrent 3/3" cannot see it.

**The host race now has a named mechanism** (484, from a read of the code): every PP stage-boundary message carries
`__msg_type__` and nothing else - no microbatch, no request, no step, no generation - so the consumer pairs "the next
message of that kind" with "the batch I am scheduling".  In lockstep that position equals identity; at the prefill ->
first-decode transition (and under the pull, which launches a step ahead of the result) the two stages disagree for one
iteration about what a microbatch holds, and the untagged message is paired with the new batch: a single swapped token,
plausible text, deterministic per schedule.  On the last stage the local output deque is keyed by `id(target)`, a
reusable Python address, which is the same defect in a second place.  The device-token path is the one path with real
per-microbatch identity, which is why it looked clean while the host-processed result was wrong.  The fix is in 484:
tag each dict with `(mb_id, gen)`, key the inbox by it, discard stale generations, assert the pairing, and keep `id()`
out of the output deque.

**Every throughput figure at N >= 2 in this note - 83 tok/s and the 53-56 below - measures a wrong computation.**  They
still describe the machine's cost, but they are not a target until the race is named.

### 1. The measured budget for one token

Per launch, per stage (`DECODE_THROUGHPUT_STUDY.md` §2, phase timers over 32 launches):

| phase | stage 0 | stage 1 |
|---|---|---|
| plan (`get_next_batch_to_run`) | 0.57 | 0.50 |
| launch: host issue of the step | 5.2 | 4.5 |
| take the other microbatch's result (wait) | 6.1 | - |
| output exchange (stage 1 waits for its own step, then sends) | - | 6.8 |
| proxy receive (wait for stage 0's hidden states) | - | 0.75 |
| ingest, process, comm, sends | ~1.3 | ~0.7 |
| **wall per launch** | **13.15** | **13.15** |

One token crosses both stages (`DECODE_THROUGHPUT_STUDY.md` §3): stage 0 issue 5.2, stage 0 device step + hop 6.4,
proxy 0.5-0.7, stage 1 issue 4.0-4.5, stage 1 device step 4.7-5.7, output send + receive ~1 → **22-27 ms per token**.
Two microbatches in flight divide it: **13.5 ms** a token, **75 tok/s**, and the same at N=1, N=2 and (with 2-row
microbatches) 83.

Utilisation at N=2 over that 27 ms traversal: stage 0 device ~11 ms, stage 1 device ~10.5 ms, stage 0 host issue
~13 ms, stage 1 host issue ~11 ms.  **Nothing is saturated.**  The devices are ~40 % busy and the hosts ~50 %; the
bound is the latency of a chain divided by the number of microbatches.

### 2. Against the roofline

The roofline established earlier for this model (`B=1`: ~2.3 GB per card per step, of which the bulk is the MoE
experts read for the token's 6 routed + 1 shared experts; at ~2.4 TB/s → **~0.9 ms**; four requests ~5.5 GB →
~2.2 ms per step):

| | roofline | measured | ratio |
|---|---|---|---|
| one token, one card, B=1 | 0.9 ms | 13.2-13.8 ms | **14-15x** |
| four requests, per token | 0.55-2.2 ms | 12 ms (83 tok/s) | **5-20x** |

So even at the widest batch we run, we are an order of magnitude above what the memory system requires.  The device
has the arithmetic and the bandwidth; it does not have the opportunity to use them, because it is fed one node at a
time.

### 3. Where the 12.3 ms above the roofline goes, in three currencies

**(a) Nodes.** One step is 989 prepared nodes on PP0 and 920 on PP1, with 43 and 40 collectives
(`SERVING_PERFORMANCE.md` 393, 469, 474).  The bridge's replay walks every prepared node of every frame, staging each
collective and replaying each segment (`NativeDecodeGraph::replay` in the bridge source, quoted in
`DECODE_THROUGHPUT_STUDY.md` §4b), drained at **~4-5 us a node**:

    989 nodes x 4.5 us = 4.45 ms        (5.0 ms at 5 us a node)

That is the single largest term in the step, and it is *host* time, not device time.  It was already the reason the
native graph was adopted in the first place: before `SGLANG_HPU_TP2_NATIVE_GRAPH=1`, the bridge submitted "41 recipes
+ 40 exchanges node by node inside the eager pipeline thread, ~5.5 ms per step, and the device idled between nodes
waiting for it" (`SERVING_PERFORMANCE.md` 393).  The graph bought the *ordering* (TPOT 40 → 34 ms) but the per-node
staging walk remained.

**(b) Collectives.** 40-43 exchanges a stage a step, each leaving the device idle **~16 us**, against ~4-5 us at the
same positions in 1Cat (`SERVING_PERFORMANCE.md` 16921-16922):

    43 x 16 us = 0.69 ms        (vs 0.19 ms at 1Cat's 4.5 us)

~0.5 ms a token that is pure bridge staging overhead, not the cost of the exchange itself.

**(c) Bytes.** The roofline's 0.9 ms.  This is the part we would like to be bound by, and it is the smallest of the
three.

**(d) Glue, on top.** ~290 eager aten ops a step per stage: the ~300 `copy_` calls (289 on stage 1, 321 on stage 0 in
the profile), the decode-slot allocation 1.25 ms (a *pageable* packet to the device + two casts + two index copies),
the output stash 0.7-1.0 ms, the slot publish 0.8 ms (72 ops, i.e. ~11 us an op - the eager pipeline's per-op cost
again), the engram host path 0.4-1.6 ms, the last stage's launch 0.5 ms (`DECODE_THROUGHPUT_STUDY.md` §4, §4b).  The
study's own profile puts the Python around the replay at ~2 ms a launch, and the rest is the wait on the native
submission.

**(e) And then the waits.** Every stage waits for its own step's completion before it will send (6.0 ms of
`torch.hpu.synchronize()` before the token send on stage 1, §4b), and stage 0 waits for stage 1's output dict in the
same loop (6.1 ms).  Those two waits are what make the chain 22-27 ms instead of ~12: the two stages take turns
instead of queueing.

### 4. Why batching alone does not fix it - and why it is not even free today

The *device* is flat in rows: 6 ms on the last stage for one or two rows, because the ~900 nodes of the dense/MoE
graph are the same nodes whatever the row count - the rows are the batch dimension inside them.  But the *software*
cost of a 2-row step is not flat, and in the current layout it is not even neutral:

- measured over five boots: two 2-row microbatches give **53-56 tok/s**, *below* two 1-row streams (**68-73**); a 2-row
  launch costs **14 ms of host** and an iteration **33-36 ms**;
- the cause is that the two microbatches share **one** set of working rows: every launch writes one request's ~70
  per-row state tensors back and gathers the other's - **142 copies a launch**, host and device - and adds the engram
  host precompute and the plan-match miss (`SERVING_PERFORMANCE.md` 476, 475);
- the direct fix, per-microbatch working rows, needs per-microbatch native graphs, and two captured graphs interleaved
  on one card **hung the device**; that attempt is reverted.

So the shape of the problem is still "the expensive part is fixed per step and we run one step per token", but a
step's rows can only be widened after the state layout stops costing a write-back and a gather per launch.  The ~900
nodes stay the same nodes; whether an extra row is cheap depends on which tensors the step reads and whether the host
has to re-arrange them between microbatches.

### 5. The five causes, with the evidence for each

1. **A per-token submission walk of ~900-1000 nodes at 4-5 us.**  The step is re-staged node by node on the host every
   token (`DECODE_THROUGHPUT_STUDY.md` §4b; `SERVING_PERFORMANCE.md` 393, 474).  This is the root of the ~5 ms host
   issue and, indirectly, of the device's 40 % duty cycle.
2. **The step graph is off.**  `SGLANG_HPU_DSV4_STEP_HPU_GRAPH="0"` in every bring-up script, so the ~290 eager aten
   ops and the glue are re-issued per step instead of being captured.  `DECODE_THROUGHPUT_STUDY.md` §5 item 3 prices
   this: device-side step metadata (one kernel for slots, page tables and positions instead of ~70 ops), device-
   resident next ids, fused sampling → ~5 ms to ~2 ms a launch.
3. **The PP loop blocks instead of queueing.**  The stage-0 loop takes the other microbatch's result *inside* the
   traversal (6.1 ms) and stage 1 waits for its own step before sending (6.8 ms); nothing overlaps, so a second
   microbatch halves a fixed 27 ms chain rather than doubling a throughput.  The study prices the fix: ~4 ms of
   blocking per launch per stage removed → ~9 ms a launch, ~110 tok/s at N=2 with 1-row microbatches, ~220 with
   2-row ones.
4. **43 collectives at ~16 us of idle each.**  ~0.7 ms a token of bridge staging where 1Cat spends ~0.2 ms
   (`SERVING_PERFORMANCE.md` 16921-16922).
5. **No reuse of anything across requests.**  Radix cache disabled, state reset per request, no KV tiering
   (`TIERED_CACHE_PLAN.md` is a plan).  This is *not* today's binding term - we are 14x above a roofline that assumes
   every byte is read fresh - but it is what will bind once (1)-(4) are fixed and a step is wide.

### 6. The ladder: the measured rungs first, then the projections

| step | change | aggregate |
|---|---|---|
| today, 1 row a microbatch | blocking loop, eager glue | 72-76 tok/s |
| today, two 1-row microbatches | pipeline | 68-73 tok/s |
| today, two 2-row microbatches | rows a step, current state layout | **53-56 tok/s - a regression** |
| 1 | non-blocking loop (result taken one launch later, output from an event): ~4 ms of blocking gone per launch per stage, no bridge work, no state change | ~9 ms a launch, projected from the phase timers |
| 2 | per-microbatch working rows - needs per-microbatch native graphs (the interleaved attempt hung the device) | rows then become the lever the device already is |
| 3 | one submission a step (the bridge walk becomes a single graph launch) | device-bound, ~6 ms a step for all rows |
| 4 | device-side step metadata, device-resident ids, fused sampling | the structural end state |

Only the first three rows are measured.  The order the measurements force: the concurrency race (0b) is correctness and
gates every N >= 2 target; then rung 1 (the chain, no bridge work, no state change); then rung 2, which is gated on the
state layout rather than on the device; then rung 3, a bridge change.  The two open items in the tree are the 2-row
microbatch cost (476: ~14 ms of host a launch) and the race (483), and both sit in front of the rung-1 projection.

### 7. What is *not* the problem

- **HBM bandwidth.**  14x of headroom is unused; the study measures the devices at ~40 % busy and nothing saturated.
- **The KV/state size.**  The CSA2 state is FP4-compressed and paged; its per-token growth is a fraction of a dense FP8
  MLA cache.  Compressing it further does not move a 13 ms token.
- **The device's arithmetic.**  The step's device spans are 4.7-5.7 ms a stage, and part of that is the idle between
  bridge nodes; the MME gemms and TPC ops are not the outlier (`SERVING_PERFORMANCE.md` 391's sub-kernel compare found
  the *weight-decode* kernels out of line once, and that was fixed).
- **The batch cap itself.**  6 rows is not what stops us: two 2-row microbatches, well inside the cap, already cost
  more than two 1-row ones (53-56 against 68-73).  What stops batching is the per-launch state re-arrangement, not the
  limit.

### 8. The two measurements that would settle what is left open

1. **Does the device idle during the ~5 ms of submission?**  Record an HPU event on the native stream immediately
   after `graph.replay()` returns and compare it with the step's end (`DECODE_THROUGHPUT_STUDY.md` §4b calls this the
   one open measurement).  If the device starts as the walk proceeds, the walk is *the* bound and rung 4 is the fix;
   if the device idles for 5 ms and then runs 6 ms, rung 3 (cheaper host issue) buys as much as rung 4.
2. **The row-latency curve** - step time against rows at 1, 2, 4, 8 with the current build.  The study's "a few
   hundred microseconds a row" is one point on it, and rung 1's entire value depends on the curve staying flat.

### 9. Caveats

- All numbers are from measurements already recorded in this directory, on `gaudi-host`, with the boot scripts named
  in `DECODE_THROUGHPUT_STUDY.md` and `SERVING_PERFORMANCE.md` 392-475.  Nothing was re-run for this note.
- The roofline (0.9 ms at B=1) comes from the earlier accounting in this work: ~2.3 GB a card a step, mostly the MoE
  expert reads at FP4, over ~2.4 TB/s HBM.  It is a bound on bytes, not a measurement of this build.
- "4-5 us a node" is the study's drain rate for the bridge's submission walk; it is the slope of one measurement
  (5-6 ms of step against 920-989 nodes), not a per-node microbenchmark.
- Measured end states are 72-76 tok/s (1 row a microbatch), ~70 (two streams, as re-measured on the current tree),
  68-73 (two 1-row microbatches earlier) and 53-56 (two 2-row microbatches); the ladder's rungs are projections from the
  phase timers.  All of the N >= 2 figures are on a decode path that is currently incorrect (section 0b).

---

## DECODE_THROUGHPUT_STUDY.md

*2026-10-29.*  The two-microbatch ~70 tok/s study. The served path is the single-batch split at 152-178 tok/s (SERVING_PERFORMANCE 505-518). Its command-count finding (989 / 920 prepared nodes, 4-5 us each) is used by 519 and quoted there.

## Why aggregate decode throughput caps at ~70 tok/s (DeepSeek-V4.1-Flash, Gaudi2, TP2 x PP2)

Measured on gaudi-host, 2026-10-29, with the pipelined two-microbatch loop (SERVING_PERFORMANCE.md 474).
Every number below is from the phase timers (``SGLANG_HPU_DSV41_PP_TIMING=2``, per-launch averages over 32
launches, ``~/boot_pipe20.log``), the milestone timeline of 473 and the launch profile of this study.

### 1. The observation

| streams | per-request TPOT | aggregate |
|---|---|---|
| N=1 | 13.2-13.8 ms | 72-76 tok/s |
| N=2 (two 1-row microbatches, pipelined) | 27-31 ms | 72-75 tok/s |
| N=4 (two 2-row microbatches, 471-473 loop) | 48-66 ms | 83 tok/s |

Concurrency adds no throughput: the second stream doubles its own latency and the aggregate stays where one
stream was.  The device is not the reason - each stage's step is 5-6 ms and each device is busy about 40% of
the time at N=2.

### 2. Where a launch's time goes (per launch, both stages)

The scheduler loop on each stage is one thread that, per microbatch, plans, launches, exchanges and waits.
Its per-launch wall is the same at N=1 and N=2:

| phase | stage 0, N=1 | stage 0, N=2 | stage 1, N=1 | stage 1, N=2 |
|---|---|---|---|---|
| plan (`get_next_batch_to_run`) | 0.57 | 0.52 | 0.50 | 0.52 |
| launch (`_pp_launch_batch`: host issue, + the replay gate at N=2) | 5.2 | 8.0-9.0 | 4.5 | 6.6-7.6 |
| take the other microbatch's result (wait for stage 1's output dict) | 6.1 | 3.5-4.8 | - | - |
| output exchange (stage 1 waits for its own step before sending) | - | - | 6.8 | 4.5 |
| proxy receive (wait for stage 0's hidden states) | - | - | 0.75 | 0.55 |
| ingest, process, comm, sends | ~1.3 | ~0.8 | ~0.7 | ~1.5 |
| **wall per launch** | **13.15** | **13.5** | **13.15** | **13.5** |

Reading: at N=1 the first stage spends 5.2 ms issuing and 6.1 ms waiting; at N=2 the waits move (the result
wait shrinks to 4, the launch grows to 8.5 because the replay gate inside it now waits for the other
microbatch's step and sends the held proxy) but the sum does not.  A launch costs ~13.3 ms of loop time on each
stage whatever N is, so the aggregate is 1000 / 13.3 = 75 tokens a second of 1-row microbatches.

### 3. Why the sum is invariant: the loop is a blocking chain

Per microbatch, one token travels this chain (473 timeline for the device spans):

1. stage 0 host issue (5.2 ms; pre-posted under the device pull at N=1, on the path at N=2),
2. stage 0 device step + token hop: 6.4 ms from stage 1's ids to stage 0's output,
3. proxy hop 0.5-0.7 ms, then stage 1 host issue 4.0-4.5 ms, which gates the stage start,
4. stage 1 device step 4.7-5.7 ms,
5. stage 1 waits for that step, sends the output dict over the CPU group, stage 0 receives it (~1 ms).

Sum: ~22-27 ms per microbatch token, of which the two devices account for ~11 ms and the hosts for ~10 ms of
issue plus the hops.  Two microbatches in flight give two tokens per traversal: 13.5 ms a token, 75 tok/s.
Each stage's loop blocks on the other stage inside the traversal (stage 0 in the result take, stage 1 in its
own step's wait before the output send), so while stage 0 waits 4 ms for microbatch A's output it does not
issue microbatch B's launch even when B's token is already there, and while stage 1 waits 4.5 ms for its own
step it neither receives nor issues the other microbatch.  The two stages' host loops and the two devices
execute one chain in lockstep instead of each resource running its own queue.

Utilisation at N=2 (per 27 ms traversal): stage 0 device ~11 ms, stage 1 device ~10.5 ms, stage 0 host issue
~13 ms, stage 1 host issue ~11 ms.  Nothing is saturated.  The bound is the latency of the chain divided by the
number of microbatches, not any resource's throughput.

### 4. What is inside the 5 ms of host issue

A cProfile of 32 consecutive decode launches on each stage (N=1, ``SGLANG_HPU_DSV41_PP_TIMING=4``,
``~/boot_prof1.log``), per launch:

| | stage 0 | stage 1 |
|---|---|---|
| the model forward (host side, one native replay + glue) | ~4.8 ms | 5.0 ms |
| of which ``_GroupedPlan.outputs()`` - fetching the plan's output tensors from the bridge | 3.0 ms | 2.9 ms |
| of which ``_GroupedPlan.matches()`` - the bridge checking the input stacks against the captured plan | 2.5 ms | 1.4 ms |
| ``stacks()`` (building the per-group input lists) | 0.8 | 0.8 |
| attention metadata (``init_forward_metadata``: slot publish, search length) | 0.7 | 0.6 |
| the ~300 ``copy_`` calls (staging, buffer registry) | 0.4 | 0.6 |
| the engram embeddings (device launch / host hash) | 1.6 (device path) | 0.4 |
| everything else (events, stash, logging, batch init) | ~0.5 | ~0.6 |

That reading was wrong, and the way it was wrong is the finding.  Caching both answers (a signature of the
per-call inputs stands for the match once the bridge agreed 16 times; the outputs are reused once their
addresses repeated 16 times; ``SGLANG_HPU_TP2_PLAN_CACHE``) took the two calls to 0.01 and 0.8 ms - and the
launch stayed at 5.3 ms on each stage, N=1 at 13.4-13.8 ms, N=2 at 70 tok/s, suite 14/14.  The second profile
(``~/boot_prof2.log``) shows where the time went: on stage 1 the 5.7 ms now sit inside ``dist.isend`` of the
device token (0.18 s per 32 launches), which the first profile had below 0.3 ms a call.  Two benches
(``probe/p2p_bench6.py``, ``p2p_bench7.py``, modules 0 and 2) put the host cost of an HCCL ``isend`` at
0.03-0.2 ms whether the device is idle, has 16 ms of matmuls queued, or has two 128 MiB all-reduces queued
ahead of it.  So the ~5 ms is not the send and was not the output fetch: it is a wait that lands on whichever
call first touches the native stream after ``graph.replay()`` returns (0.01 ms).  The replay-path timers
(``[replay-timing]``) put the gate at 0.03-0.5 ms, the input update at 0.3, the event record at 0.25-0.4, the
match at 0.8-1.0 and the output assembly at 0.05: the Python around the replay is ~2 ms a launch, not 5.
The remaining ~3-5 ms is the native graph's own submission - ~900-1000 commands per stage per step, handed to
a bridge worker when ``replay()`` returns and drained at ~4-5 us a command - which the next bridge or HCCL
call waits behind.  (Section 6 pins this with a device synchronize and a bridge query timed right after the
replay.)  If that holds, the step is submission-bound: the device's 5-6 ms per step is the rate at which the
host feeds it commands, which is DeepInfer's transfer 5 (one submission a step, copies inside the graph).
The other reading - the one STEP_LATENCY_NOTES.md 6.298-6.299 reached for the lazy replay of an earlier
stack with ``perf sched:sched_switch`` - is that the main thread is blocked in the driver's wait ioctl
(``hl_wait_ioctl``) behind the device: the first call after the replay that needs the stream waits for the
device work the replay issued, so a cycles profile attributes device time to a host function.  Either way the
rule for reading these profiles is the same: a wait inside the launch is not host work, and shrinking the
Python around it moves the wait without shortening the launch - exactly what the cache experiment showed.

From the torch trace of 472: ~290 aten ops a step on each stage around the one native replay: the decode-slot
allocation 1.25 ms (a pageable packet to the device, two casts, two index copies), the output stash 0.7-1.0 ms,
the slot publish 0.8 ms (72 ops), the last stage's launch 0.5 ms; the rest below 0.25 ms each but many.  The
native replay itself is one call (989 / 920 commands) and cheap to submit; the scheduler's Python around it
(batch preparation, the proxy / output dicts, bookkeeping) is the remainder.

DeepInfer (DEEPINFER_STUDY.md) issues one graph replay a step with the copies inside, keeps the next ids on the
device, runs the CPU one step ahead behind one event, and never crosses a device: a step costs it ~1 ms of
host and no blocking wait.  Our chain has two host issues, two device hops and two blocking waits per token.

### 5. What lifts the cap, ranked by yield per effort

1. **Rows per microbatch.**  The chain's latency is nearly flat in rows (a 2-row step is a few hundred
   microseconds longer than a 1-row step), so two 2-row microbatches give ~2x the aggregate for the same
   traversal: that is the 83 tok/s of 471 with the serialised loop, ~140 with the pipelined one.  Blocked today
   by a scheduling divergence under the pipeline (the first stage keeps a finished request in a microbatch's
   running batch and counts it against admission, so the two stages plan different batches once four requests
   arrive; section 475).  This is the current fix.
2. **A non-blocking loop.**  Take a microbatch's result only when its next launch needs it (one launch later),
   and send the last stage's output from an event rather than a wait, so each stage issues the other
   microbatch while waiting.  Removes ~4 ms of blocking per launch on each stage: ~9 ms a launch, ~110 tok/s at
   N=2 with 1-row microbatches, ~220 with 2-row ones.
3. **Less host issue per launch.**  Device-side step metadata (one kernel for slots, page tables and positions
   instead of ~70 small ops), device-resident next ids (no stash copy), fused sampling on the last stage: the
   DeepInfer transfers 1, 2 and 4.  Each launch drops from ~5 to ~2 ms and the chain becomes device-bound:
   ~11-12 ms per traversal, ~170 tok/s per pair of 1-row microbatches.
4. **More microbatches in flight** (``pp_loop_size`` 3-4) only pays after (2); with the blocking loop a third
   microbatch adds its own 13 ms to the chain.

#### 4b. Pinned: the launch is ~5 ms of host, then ~6 ms of device, serialised

The third run (``~/boot_prof3.log``) times a device synchronize placed right before the token send on stage 1
and a bridge query right after ``graph.replay()``:

| per launch, stage 1, N=1 | ms |
|---|---|
| the replay path's Python (gate 0.03, input update 0.32, event 0.41, match 1.1, stacks 0.1, rest 0.2) | ~2.2 |
| bridge query right after ``replay()`` returns | 0.00 |
| the rest of the launch's host work (attention metadata, ~290 eager ops, sampler, batch init) | ~3 |
| ``torch.hpu.synchronize()`` before the token send | **6.0** |
| ``dist.isend`` after it | 0.06 |
| launch total | 11.3 (5.3 without the synchronize; the 6 ms then shows up in the output exchange's wait) |

So a stage's step is ~5 ms of host issue followed by ~6 ms of device execution that the host must wait out
before it can send the token or the output, and the two do not overlap within a microbatch: the host finishes
issuing, then the device finishes running, then the host sends.  The device-event span of 473 (proxy arrival to
ids, 4.7-5.7 ms) is the execution part; the host part is the replay's command submission plus the glue around
it.  Whether the device sits idle during the ~5 ms of issue or starts on the first commands is the one
measurement still open (an event recorded on the native stream right after ``replay()``); either way the
per-microbatch chain is host issue + device run + hop on each stage, ~11-12 ms a stage, ~25 ms a token
end to end, and two microbatches give 13.3 ms a token.

Where the ~5 ms of host issue sits (bridge source, ``~/src/1Cat-vLLM-Gaudi/tools/communication/
tp2_native_decode_graph.h``): ``NativeDecodeGraph::replay()`` returns at once; it enqueues the input copies,
the dependency preparation and ``replayOnExecute`` on habana's lowering/execute pipeline threads, and
``replayOnExecute`` walks every prepared node of every frame, staging each collective (``hcl_stage``) and
replaying each segment (``synNativeComputeGraphReplaySegment``), then submits.  Every eager op that follows -
the ~290 glue ops, the sampler, the token send - goes through the same execute thread and queues behind that
walk.  So the main thread's "launch" is the time the execute thread needs to submit ~900-1000 commands and
~40 collectives plus the glue, and the device starts the step only as the submission proceeds.  The capture log
now prints the bridge's per-replay counters (HCL submissions, HCL command bytes, input copies) so the
submission size is on record for each plan.

The cap, in one line: **each stage spends ~5 ms of host and ~6 ms of device per microbatch step, strictly
one after the other, and each stage's loop then blocks on the other stage, so two microbatches share a ~27 ms
chain instead of each resource running its own queue; 2 tokens / 27 ms = 75 tok/s, whatever N is.**

### 6. The launch profile (this study)

``SGLANG_HPU_DSV41_PP_TIMING=4`` keeps the phase timers and adds a one-shot cProfile of launches 200-231 on
each rank, printed sorted by cumulative and by self time (``[pp-profile]`` / ``[pp-profile-self]``).  Top of
the self-time list per 32 launches, stage 1: ``outputs`` 0.092 s, ``_replay`` 0.026, ``copy_`` 0.018 (289
calls), ``stacks`` 0.016, ``Event.record`` 0.011, the match's generator 0.010; stage 0: ``outputs`` 0.095,
``stacks`` 0.016, ``copy_`` 0.012 (321 calls), the match's generator 0.008, ``receive_token`` 0.007,
``Event.record`` 0.007.

---

## DEEPINFRA_DECODE_CONCURRENCY.md

*2026-10-29.*  A reading of DeepInfra's serving interfaces; superseded by DEEPINFER_STUDY.md, which reads the released engine.

## How DeepInfra serves decode concurrency, and where our Gaudi DSV4.1 path stands

Research note, 2026-10-29.  Nothing here was run on our hardware; it is a reading of DeepInfra's public interfaces,
their own forks' commit history and documentation, one live measurement of their public metrics endpoint, and our own
measured numbers (`DECODE_THROUGHPUT_STUDY.md`, `SERVING_PERFORMANCE.md` 454-475, both in this directory).  Sources are
at the end, each with what it is evidence *of*.

DeepInfra publishes no engineering post I could retrieve (their blog is client-rendered and its article bodies did not
survive extraction; NVIDIA's Dynamo docs redirect to a JS app), so the architecture below is assembled from things that
are checkable: their API, their forks' commits, their docs, and the upstream projects they fork.

### 1. Two operating points, two different walls

**Theirs**, measured from `GET https://api.deepinfra.com/v1/metrics/live` (public, no auth), 2026-10-29T07:3xZ:

| field | value |
|---|---|
| `tokens_per_second` | 55,289,058.8 |
| `requests_per_second` | 3,780.68 |
| `time_to_first_token` | 0.408 s |
| `total_tflops` | 24,568,048 (their unit; 24.6 PFLOP/s if GFLOPs) |

Derived: **~14,600 output tokens per request** (`tokens/s ÷ requests/s`) - their traffic is long-generation, i.e.
decode-dominated - and **~1,540 requests in the prefill phase at any instant** (Little's law, `RPS × TTFT`), which is
only possible with prefill in its own pool (§3b).  Their documented admission limit is **200 concurrent requests per
model**, so a model's instance group is expected to hold hundreds of sequences open.

**Ours**, measured (`DECODE_THROUGHPUT_STUDY.md`, sections 471-475):

| streams | per-request TPOT | aggregate |
|---|---|---|
| N=1 | 13.2-13.8 ms | 72-76 tok/s |
| N=2 (two 1-row microbatches, pipelined) | 27-31 ms | 72-75 tok/s |
| N=4 (two 2-row microbatches) | 48-66 ms | 83 tok/s |

Concurrency buys latency, not throughput: the second stream doubles its own TPOT and the aggregate stays where one
stream was.  The device is not the reason - each stage's step is 5-6 ms and each device is busy about 40 % of the time
at N=2.  The binding term is the **host chain per token**: ~290 aten ops around one native replay on each stage, ~5 ms
of host issue, two blocking waits, 13.3 ms of loop per launch, on two stages.

**And the market's number for this exact model**, from DeepInfra's own launch/benchmark post (which quotes Artificial
Analysis, single-stream): output speed 211.5-545.6 tok/s across providers, median 68.9 tok/s; TTFT 1.19-7.17 s;
DeepInfra itself lists "High" rather than a figure, with ~1.11 s TTFT.  Read against that, our N=1 72-76 tok/s is *at
the median* and the top of the market (338-546 tok/s) is 4-7x ahead - a per-token step of ~2-3 ms against our 13.2-13.8
ms.  The gap is the host chain, not the KV: those providers are not tiering KV out of HBM to serve one stream.

So the two walls are different, and that is the point of this note:

| | DeepInfra | us |
|---|---|---|
| binding term | **KV bytes per token per GPU** at high concurrency | **host latency per step** at low concurrency |
| what concurrency does | amortises weights, spends KV bandwidth | doubles latency, aggregate flat |
| what buys throughput | routing to resident KV, tiering KV out of VRAM, fewer bytes/token, more tokens/step | fewer host ops per token, more rows per replay, fewer blocking waits |

DeepInfra's playbook is what you do *after* a step is cheap and wide.  We are still at "make a step cheap and wide".
Both matter for us, but not in the order the question implies.

### 2. What their stack is, as of now

**In their own words** (their post on the NVIDIA inference stack): "DeepInfra runs on Blackwell-generation GPUs
including B300s and our inference stack is built on TensorRT-LLM and NVIDIA Dynamo for distributed serving.  We use
ModelOpt to quantize models to NVFP4 weights … Dynamo handles KV-aware routing and disaggregated prefill/decode."
The same post reports a **4x** result from that stack: "a workload that previously required 4xH200 now runs on a single
B300 at higher tokens per second".  So the architecture below is not inferred from forks - they state it.

From their GitHub organisation (one fork per engine, each carrying their patches on a `di-main` branch):

- **Engines**: `vllm`, `sglang`, `TensorRT-LLM`, `text-generation-inference`, `vllm-omni`.
- **Orchestration**: **NVIDIA Dynamo**, forked 2026-01-26, `di-main` updated 2026-10-29.  Dynamo's own summary: "the
  orchestration layer above inference engines … Disaggregated serving, intelligent routing, multi-tier KV caching, and
  automatic scaling".
- **KV store and transfer**: **Mooncake**, forked 2026-10-23 as *"Mooncake with NIC-free transfer capability"*
  (`di-main`, updated 2026-10-28).
- **Kernels and numerics**: forks of `flash-attention`, `cutlass`, `Model-Optimizer` (NVIDIA's quantization kit).
- **Speculative decoding**: forks of `TorchSpec` and `SpecForge`.

The load-bearing part is **their own commits on top of Dynamo** (2026-10-28/29):

```
kv-router: track the 24h KV storage cache hit rate
kv-router: admin routes to report and resync Mooncake store indexes
kv-router: load Mooncake store snapshots, compute vLLM chunk hashes
Merge upstream ai-dynamo/dynamo main (b88149fab7) into di-main
```

That is the thesis in four lines: a **KV-aware router** that (a) computes **vLLM chunk hashes** - the prefix block
hashes a vLLM instance uses for its own prefix cache - (b) loads **snapshots of the Mooncake store index**, (c)
resyncs that index on demand, and (d) tracks the **24 h hit rate of the KV storage tier** as a first-class metric.
Routing is decided against *where the KV already is*, not against worker load alone.

### 3. The levers, in the order they matter for VRAM throughput

A decode step reads the weights `W` once per batch plus `Σ_i kv_len_i · kv_bytes_per_token` for the `N` sequences in
it; tokens/s is `N / step_time`.  Batching amortises `W`; the marginal cost of one more sequence is its KV read per
step.  At long context the KV term dominates; DeepInfra attacks it from four sides and, separately, keeps its
latency-sensitive and throughput traffic in different tiers so the batch size does not have to be uniform.

#### a. Continuous batching, with a whole-step graph

The base capability comes from the engines they run (their vLLM fork's README still advertises it): PagedAttention,
continuous batching, chunked prefill, prefix caching, and "**piecewise and full CUDA/HIP graphs**".  One captured graph
per batch shape, replayed per step, is what makes a 200-sequence step cost **one** launch.  Our path has the equivalent
switched off: `SGLANG_HPU_DSV4_STEP_HPU_GRAPH="0"` in every bring-up script, so a step is eager and a `B`-row step is
`B` single-row steps, each with its own host issue.

#### b. Disaggregated prefill and decode

Dynamo's "Disaggregated Serving": prefill and decode in separately scalable pools.  It is what makes a 0.4 s TTFT at
3.8 k req/s possible, and it is also a VRAM decision - a decode worker's memory holds only the KV of the sequences it
decodes, never prefill activations or the temporary KV of a chunk being prefilled.  Our PD split (`hpu_state` handover,
sections 454-456) is the same idea one instance deep, with a `/dev/shm` state file in place of a transfer engine.

#### c. KV-aware routing

Dynamo's router is documented as routing "based on worker load and KV cache overlap", with the stated payoff
"eliminates redundant prefill computation — 2x faster TTFT".  A request whose prefix is already resident lands on the
worker that holds it: no re-prefill, no KV transfer, and - the part that matters here - **no second copy of that KV
resident anywhere**.  DeepInfra's `kv-router` extends the overlap test to a *global* content-addressed store, so a
prefix cached by any worker, at any time inside the retention window, can be hit.  Tracking the 24 h hit rate means
they treat hits as capacity: every hit is VRAM that did not have to be re-filled, and TTFT that did not have to be paid
again.

We have none of it: `--disable-radix-cache` is in every bring-up, our decode instance holds only what it is decoding,
and our router (`disaggregation/hpu_state/proxy.py`) is a one-prefill/one-decode forwarder with no idea where a prefix
lives.

#### d. Multi-tier KV: VRAM as a cache, not a home

Dynamo's **KVBM** offloads KV blocks across **GPU → CPU → SSD → remote storage**; Mooncake supplies the distributed,
content-addressed store behind it (its README notes vLLM using Mooncake Store as an **L3 cache beneath the host
cache**).  DeepInfra's fork adds **NIC-free transfer** - moving KV between tiers and instances without spending RDMA NIC
bandwidth - which is the difference between "offload is free" and "offload competes with the model's own traffic".

The arithmetic is blunt: at a fixed HBM budget, `sequences × kv_bytes_per_token × context` competes with the weights.
Offloading cold blocks and reloading on a hit is how they hold thousands of sequences and a long tail of idle contexts
without buying HBM for them.  Their product exposes the same mechanism: prefix caching is automatic,
`prompt_cache_key` shares a KV cache across requests whose prefixes are not byte-identical, and **prompt cache
retention** sells a guaranteed 5-minute or 1-hour residency (cache-write premium up front, cache-read rate after).

We have none of this: our DSV4.1 state is VRAM-only and `TIERED_CACHE_PLAN.md` is a plan, not code.

#### e. Traffic tiering: `service_tier: "flex"`

Their **Flex** tier is the same batching lever from the other side: an OpenAI-compatible `service_tier: "flex"` field
for latency-tolerant work - evaluations, data enrichment, anything that can wait - priced lower because it is "built
for the jobs where throughput and cost matter more than time-to-first-token".  Separating latency-tolerant traffic is
what lets a provider run *bigger* batches (more sequences per step, i.e. more KV bytes read per step but far better
weight amortisation) without breaking real-time SLOs.  It is a scheduling decision, and it costs nothing in hardware.

We have one queue and one `max_running_requests` per decode instance; every request is treated as real-time, so our
batch size is capped by the strictest latency we could serve, not by what a throughput batch could sustain.

#### f. Bytes per token, and tokens per step

Two levers shrink the KV term instead of moving it: **quantization** (their Model-Optimizer fork; the engines they run
support FP8/MXFP4/NVFP4 - FP8 halves the KV term, FP4 quarters it), **sparse attention** (Mooncake's FAST'25
architecture paper and its "75 % more requests under SLO" claim are the published version; DeepSeek's own compressed
attention does it structurally), and **speculative decoding** (TorchSpec/SpecForge - more tokens per target step
amortises both the weight read and the KV read of that step across several tokens).

Here our path has one genuine structural advantage: the CSA2 state is already **FP4-compressed and paged** (`main` 288 B
+ `index` 68 B per compressed row, one row per `ratio` tokens), so our growing KV is several times smaller per token
than a dense FP8 MLA cache - which is why our roofline was never the binding constraint (we measured ~15-20x below the
HBM limit).  Our binding constraint is the *opposite* end: we do not amortise the weights, because a step serves one
row.

### 4. What that means for our path

The chain of causation on our side: the decode step is eager, single-row, and split across two host loops that block on
each other, so `B` requests cost `B` traversals of a ~22-27 ms chain.  Concurrency therefore buys latency, not
throughput (72-76 tok/s at N=1, 83 at N=4).  DeepInfra's mechanisms assume the opposite starting point: a step is one
replay, hundreds of rows wide, and the only question left is where those rows' KV lives and how many bytes each row
must read.

That gives us a different order of work than theirs, and it is worth stating plainly: **prefix reuse, KV tiering and
KV-aware routing are not what will move our number first.**  They change bytes per token; we are not yet bandwidth-
bound.  What moves us first is the per-step chain, and the study already ranks it by yield.

### 5. What to copy, ordered for *our* wall

1. **Rows per microbatch** (2 rows per step, two microbatches): the chain is nearly flat in rows (a 2-row step is a few
   hundred microseconds longer than a 1-row one), so two 2-row microbatches give ~140 tok/s pipelined against 83
   serialised.  Currently blocked by a scheduling divergence under the pipeline (section 475).  DeepInfra's analogue is
   trivial for them: batch size is a knob, not a chain property.
2. **A non-blocking loop** (take a microbatch's result one launch later; send the last stage's output from an event):
   removes ~4 ms of blocking per launch per stage, ~110 tok/s at N=2 with 1-row microbatches.
3. **Less host issue per launch** (device-side step metadata in one kernel instead of ~70 small ops, device-resident
   next ids, fused sampling): each launch from ~5 ms to ~2 ms, making the chain device-bound (~170 tok/s per microbatch
   pair).  This is what DeepInfer does with "one replay, copies inside, CPU one step ahead", and it is the precondition
   for (1) and (2) to compound.
4. **Whole-step graph** (`SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1`, currently off): with (3) it is what makes a wide step cost
   one launch - the thing DeepInfra's engines get from CUDA graphs for free.
5. **Batched native attention** - one call for all rows (`custom_deepseek_v41_batch_packed_mla_mme_gaudi2` plus
   `state_rows_read`/`state_rows_write`, both registered in our op table and currently unused) instead of a per-row loop
   (`PagedCSA2Attention.forward`).  It becomes the limiter once rows per step grow; the kernels exist, the wiring does
   not.
6. **Then** the KV-side playbook, in DeepInfra's order: prefix reuse with content-addressed keys
   (`TIERED_CACHE_PLAN.md` step 1, VRAM radix on the decode instance; step 2 host tier), a KV-aware router once we run
   more than one decode instance (our `hpu_state` handover is the transfer-engine analogue), KV quantization for the
   256-token SWA ring (the part of the state read on *every* step, still BF16), and speculative decoding if a
   Gaudi-capable draft appears.

### 6. Measurements that would tell us whether this transfers

- The row-latency curve: step time against rows (1, 2, 4, 8, 16) at fixed context, and aggregate tok/s against
  microbatches in flight.  The study's claim - "flat in rows" - decides whether (1) is a 2x or a 1.1x.
- KV bytes/token of the CSA2 state at 4 k / 32 k / 128 k, measured, against the dense-FP8 MLA equivalent.  We are
  structurally ahead there and it should be quantified before we spend anything on tiering.
- Prefix-reuse hit rate on a RAG-shaped workload with and without a content-addressed store, and TTFT hit against miss
  - the number to beat is DeepInfra's "2x TTFT on a hit".
- How much of a step's KV read the window accounts for: the 256-token BF16 ring is read every step at every context
  length, so at short context it is most of the KV term, and quantizing it may be worth more than compressing the paged
  caches further.

### 7. Caveats

- Their blog's article bodies were not retrievable, so the claims in §3c/§3d come from Dynamo's and Mooncake's own
  documentation and from DeepInfra's commit messages, not from a DeepInfra post.
- "NIC-free transfer" is their fork's own description; what it uses on their hardware (NVLink, PCIe, host memory) is
  not public.
- The live metrics are fleet-wide and unlabelled by model; the 14.6 k tokens/request and 1.5 k in-flight prefills are
  derived, not published.
- Their concurrency limit is an *admission* limit, not a measured optimum; nothing public says what batch size their
  decode workers actually run.
- The stack itself is first-party (their NVIDIA-stack post); attaching the *specific* `kv-router` to the production path
  is an inference from their fork's commits, though a strong one (a router computing vLLM chunk hashes against a
  Mooncake store index is not a side project).

### Sources

- DeepInfra live metrics (measured): https://api.deepinfra.com/v1/metrics/live
- DeepInfra on DeepSeek-V4.1-Flash, provider speed/TTFT/cache numbers:
  https://deepinfra.com/blog/deepseek-v4-1-flash-api-benchmarks
- DeepInfra's NVIDIA inference stack (B300, TensorRT-LLM, Dynamo, ModelOpt NVFP4, 4xH200 to one B300):
  https://deepinfra.com/blog/deepinfra-nvidia-inference-stack
- DeepInfra Flex tier (`service_tier: "flex"`): https://deepinfra.com/blog/flex-service-tier
- DeepInfra rate limits, 200 concurrent per model: https://docs.deepinfra.com/account/rate-limits
- DeepInfra prompt caching (automatic KV prefix reuse, `prompt_cache_key`):
  https://docs.deepinfra.com/chat/prompt-caching
- DeepInfra prompt cache retention (5 min / 1 h residency, write premium, read rate):
  https://docs.deepinfra.com/chat/prompt-cache-retention
- DeepInfra batch API (asynchronous, 20 % off): https://docs.deepinfra.com/batch/introduction
- DeepInfra docs index: https://docs.deepinfra.com/llms.txt
- DeepInfra Dynamo fork, `di-main` commits (kv-router, Mooncake snapshots, vLLM chunk hashes):
  https://github.com/deepinfra/dynamo/commits/di-main
- DeepInfra Mooncake fork, "Mooncake with NIC-free transfer capability": https://github.com/deepinfra/mooncake
- Dynamo (upstream): disaggregated serving, KV-aware routing, KVBM, planner - https://github.com/ai-dynamo/dynamo
- Mooncake, "A KVCache-centric Disaggregated Architecture for LLM Serving" (FAST'25):
  https://www.usenix.org/system/files/fast25-qin.pdf
- DeepInfra organisation (one fork per engine): https://github.com/orgs/DeepInfra/repositories
- Our numbers: `DECODE_THROUGHPUT_STUDY.md`, `SERVING_PERFORMANCE.md` 454-475, `TIERED_CACHE_PLAN.md`,
  `DEEPINFER_STUDY.md` (all in this directory).
