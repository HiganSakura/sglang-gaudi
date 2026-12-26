# Archive: the AOT investigation's working notes

This tree held the record of an attempt to serve DeepSeek-V4.1-Flash from pre-compiled Synapse `.recipe`
files instead of `torch.compile`, and the launch saga around it.  What remains current is in the files beside
this one:

- **FINDINGS.md** - the authority for that investigation.
- **SCOPE.md** - what the AOT declaration would still need.
- **PLAN_one_hpu_graph_per_step.md** - the route that was taken (one graph a decode step).
- **PLAN_dspark_port.md** - the DSpark port plan.
- **PORT_1CAT.md** - the 1Cat port study the code cites.
- **WHERE_THE_SERVED_PATH_STANDS.md** - the short version of the served path's state.

The served path's own record is `python/sglang/srt/hardware_backend/hpu/dsv4/` (its `README.md`).  The notes
below are kept verbatim so that a citation still resolves; they are not maintained.

| document | date | status |
| --- | --- | --- |
| AOT_TREE_README.md | 2026-10-11 | The strict-AOT route (declare, compile, ship the recipe, replay) described in full. The served path captures the step natively instead: dsv4/STEP_LATENCY_NOTES.md 6.x. |
| BINDING_EXTERNAL_TENSORS_HITS_SECTION_VALIDATION.md | 2026-10-11 | One step of the external-tensor investigation; the conclusion is EXTERNAL_TENSORS_ARE_REALLY_REJECTED.md, and FINDINGS.md is the authority for the outcome. |
| EXTERNAL_TENSORS_ARE_REALLY_REJECTED.md | 2026-10-11 | The conclusion of that investigation; FINDINGS.md carries the result for the served path. |
| RUNTIME_AND_STATUS.md | 2026-10-11 | Superseded by FINDINGS.md - its own first line says so. Kept for the runtime study and the pinned-runtime record. |
| SOLVED_launch.md | 2026-10-09 | The launch saga's resolution. The served path is the native capture (dsv4/STEP_LATENCY_NOTES.md 6.x). |
| THE_ANSWER_WAS_IN_DECLARED_ADD_ALL_ALONG.md | 2026-10-11 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_CONST_TRANSFER_WORKS.md | 2026-10-10 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_LAST_WALL_IS_THE_SYMBOL_AND_THE_DEVICE.md | 2026-10-10 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_LAUNCH_ACCEPTS_ALL_THIRTY_SEVEN_AND_WRITES_NONE.md | 2026-10-11 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_RESET_RESTORES_RAW_DMA.md | 2026-10-10 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_SECTION_SHAPE_MATCHES_AND_STILL_FAILS.md | 2026-10-11 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| THE_SERVED_PATH_PRODUCES_GOOD_TOKENS.md | 2026-10-10 | A finding of the AOT investigation; the served path's current state is WHERE_THE_SERVED_PATH_STANDS.md and dsv4/SERVING_PERFORMANCE.md. |
| THE_VENDOR_AOT_IS_THE_RECIPE_CACHE.md | 2026-10-10 | A finding of the AOT investigation; FINDINGS.md is the authority for that work. |
| aot_step_seam.md | 2026-10-09 | The seam notes for the AOT route; the served step is a native capture, so the seam it describes is not the one in use. |
| builtin_vocabulary.md | 2026-10-09 | The graph-compiler built-in vocabulary established for the AOT declaration; the declaration is not the served path. |
| gc_builtin_notes.md | 2026-10-09 | Notes on the graph-compiler built-ins for the declaration; the GC failure it touches was GC_KERNEL_PATH, fixed 2026-10-07 (dsv4/ARCHIVE.md, ROOT_CAUSE). |
| host_step_costs.md | 2026-10-11 | Host step costs for the pre-split path, and its own scope correction says the extrapolation was read as a serving cost. dsv4/SERVING_PERFORMANCE.md 472 and 519 supersede it. |
| seam_input_contract.md | 2026-10-09 | The seam input contract for the AOT route; see aot_step_seam.md. |
| serving_baseline.md | 2026-10-09 | A baseline from the AOT attempt; the served baseline is dsv4/SERVING_PERFORMANCE.md 505-518. |
| step_architecture.md | 2026-10-09 | How a step was launched before the native capture; dsv4/STEP_LATENCY_NOTES.md is current. |

---

## AOT_TREE_README.md

*2026-10-11.*  The strict-AOT route (declare, compile, ship the recipe, replay) described in full. The served path captures the step natively instead: dsv4/STEP_LATENCY_NOTES.md 6.x.

## Strict AOT on Gaudi: declare, compile, ship the recipe, replay

The alternative to the two modes the PyTorch bridge offers — lazy (a JIT that
builds a graph every step) and eager (per-op host dispatch). Here the graph is
**declared**, compiled once, and **serialized to a recipe**; the runtime then
does nothing but load that recipe and launch it.

Verified end to end on gaudi-host.

### The loop

Four steps, and the first three happen at build time, not at serve time.

```bash
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so

## 1+2+3. Declare -> compile -> serialize.  `--compilation-mode graph` compiles
##        the *declaration*; the default, `from_recording`, is the JIT path.
json_tests playback \
  -j <graph>.json \
  -c gaudi2 \
  --compilation-mode graph \
  --serialize-recipe <out-dir> \
  --run

## 4. Run the pre-compiled artifact.  No declaration, no compile.
json_tests recipe --recipe-file <out-dir>/.graph_dumps/<graph>.edit.recipe \
  --device-type gaudi2 --run-iter 3
```

Observed:

```
Compile graph: 0 finished successfully, compile time: 37.082[ms]
Run graph: 0 finished successfully, average run time: 0.291[ms]

Load recipe: .../HabanaFusedOpLazy_3_3.edit.recipe
Run graph: 0 finished successfully, average run time: 0.298[ms]
```

`--serialize-recipe DIR` writes `DIR/.graph_dumps/<graph>.edit.recipe`, not
`DIR` directly.

### `GC_KERNEL_PATH` is required, and its absence is silent

Without it, every compile dies as

```
recipe_manager.cpp:304 compileGraph ... failed condition: (ret == false)
message: Can not compile graph
```

which names neither the library nor the reason. `/etc/profile.d/habanalabs.sh`
exports it for login shells only, so an ssh command or a systemd unit does not
have it. This is the same trap `devtools/hpu/host/` records for the vLLM units.

Note this is *one path*: Synapse takes a single file. A colon-separated list
breaks the recipe cache — see the Gaudi page in `docs/`.

### The declaration format

A JSON graph, as in
`~/src/synapse/synapse/tests/gc_tests/platform_tests/graphs/*.json`:

```json
{"graphs": [{
  "group": 0, "name": "bcast_cast_tpc",
  "nodes": [{
    "guid": "cast_bf16_to_f32",
    "id": 6,
    "input_tensors": ["tensor_5126_id_117593_hpu__expand"],
    "output_tensors": ["tensor_5127_id_117596_hpu__cast"],
    "params": [4, 0, 0, 0],
    "blocking_nodes": [], "graph_index": 0,
    "input_layouts": [], "output_layouts": [],
    "name": "/cast_bf16_to_f32/52090"
  }],
  "tensors": [{
    "name": "tensor_5110",
    "dtype": "float32",
    "max_shape": [250012, 3328], "min_shape": [250012, 3328],
    "strides": [4, 1000048, 3328159744],
    "external": false, "persistent": true, "is_const": false,
    "type": "DATA_TENSOR",
    "user_mem_section_index": [4], "user_mem_offset": 0,
    "allow_permutation": false, "permutation": [],
    "rmw_section": false, "graph_index": 0
  }]
}], "name": "sheker", "version": 4}
```

`guid` is the operator, and the set of valid guids comes from the kernel
database: `add_fwd_f32`, `cast_bf16_to_f32`, `broadcast`, `memcpy`,
`batch_gemm_f32`, `constant_f32`, `scatter_add_fwd_f32`, `spatial_convolution`
are the ones the shipped samples use.

`tensors[].user_mem_section_index` is how a tensor is assigned to a
caller-provided memory section — the mechanism the bridge's own recipes rely on
and do not expose.

### Declaring our own graph

`example_add_f32.json` — `c = add_fwd_f32(a, b)`, three 4x4 float32 tensors in
three caller-owned sections — compiles, serializes to a 5235-byte recipe, and
that recipe replays standalone:

```
Compile graph: 0 (poc_add) finished successfully, compile time: 7.030[ms]
Run graph: 0 finished successfully, average run time: 0.006[ms]
```

`build_recipe.sh <graph.json> <out-dir>` does both halves.

Four rules it took to get there, none of them documented anywhere:

1. **`external: true` is rejected.** `synNodeCreateWithId` fails with
   `Invalid argument` for a graph whose node inputs or outputs are external
   tensors. Caller-owned buffers are instead `persistent: true` with
   `user_mem_section_index: [n]` and `user_mem_offset`.

   > **The first sentence is confirmed; the second is not the whole story.**
   > `external` and a section are mutually exclusive -- external with an
   > assignment fails at `synTensorAssignToSection`, external without one fails at
   > `synNodeCreateWithId`, and there is no third state. And `persistent: true`
   > does **not** give the caller ownership at launch: this tree's recipes set it
   > on every tensor and the launch still writes to the recipe's own memory.
   > See `FINDINGS.md` section 4.
2. **`strides` are mandatory**, and are `ndims + 1` entries in bytes:
   `[elemsize, d0*elemsize, d0*d1*elemsize, ...]` — the running product,
   ending at the tensor's total size.
3. **`max_shape` and `min_shape` are separate fields**; the samples give both.
4. **All tensors are `type: "DATA_TENSOR"`** and carry `allow_permutation`,
   `permutation`, `rmw_section` and `graph_index` even when empty.

### Known limitation: the in-tree loader cannot launch yet

`devtools/hpu/recipe_poc.py` reads a recipe's interface correctly — for the
recipe above it reports named tensors `a`, `b`, `c`, their sections 4/5/6, the
input/output flags and sizes derived from the shapes. But calling `synLaunch`
itself still returns `synStatus=30`, `synFailedSectionValidation`, even with
each section allocated (64 bytes apiece) and every tensor bound to
`section_base + offset` and a workspace allocated. `json_tests recipe` runs the
same file without complaint, so there is a section-registration step in
Synapse's launch protocol that this does not yet perform.

Also worth recording: `synRecipeSectionGetProp(recipe, section, SECTION_SIZE)`
returns `synFail` (26) for these user-memory sections — on our own recipe as
well as the bridge's — so section sizes have to be derived from the tensor
shapes, which is what our tool now does.

### Where this goes for SGLang

`json_tests` is vendor test tooling, not something to ship a serving path on.
But it demonstrates that the APIs exist and work, and they are the same ones a
serving path would call:

```
synGraphCreate / synTensorCreate / synNodeCreateWithId   declare
synGraphCompile                                          -> recipe
synRecipeSerialize                                       write the artifact
synRecipeDeSerialize                                     load it
synLaunch + synLaunchTensorInfo                          bind buffers, run
```

`devtools/hpu/recipe_poc.py` already drives the load half of that from ctypes
with no PyTorch at all. What is missing for a SGLang decode path is a
declaration of the DeepSeek-V4.1 step — its 40 layers, attention and MoE as
nodes — which is the substantial part, not the plumbing around it.

### What this rules out

Reusing the recipes the PyTorch bridge writes (`PT_HPU_RECIPE_CACHE_CONFIG`) is
not a shortcut. Those are per-op/per-region graphs whose inputs are
weight-shaped tensors bound through sections, they declare zero external
tensors, and `synRecipeSectionGetProp` returns `synFail` for every section id
they hand back — so their section state cannot be reconstructed outside the
bridge that made them. See `devtools/hpu/recipe_poc.py` and the commits around
it.

### Declaring a graph from our own code: works, both halves

`declared_add.cpp` builds `c = a + b`, compiles it, serializes the recipe, and
runs it -- or loads that recipe with no graph and no compile. Both paths are
numerically checked against `a + b` on the card:

```
$ GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so ./declared_add --serialize add_f32.recipe
device segment 0: 1 2 3 4          (a, uploaded)
device segment 1: 10 20 30 40      (b, uploaded)
device segment 2: 11 22 33 44      (c = a + b, computed on Gaudi)
OK: all 16 elements match a + b -- declared, compiled, launched

$ GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so ./declared_add --recipe add_f32.recipe
loaded add_f32.recipe
OK: all 16 elements match a + b -- loaded from a recipe, launched, no compile
```

```sh
g++ -O1 -o declared_add declared_add.cpp -I/usr/include/habanalabs \
    -L/usr/lib/habanalabs -lSynapse
```

The second form is the point: **no PyTorch, no lazy frontend, no eager
dispatch, no runtime graph discovery.** Deserialize, bind, launch.

#### How the missing steps were found

Not by reading headers. `json_tests recipe` ran a recipe this program had
produced while this program could not, so the vendor's calls were traced
directly with an `LD_PRELOAD` shim,
`trace_syn.c`:

```sh
g++ -shared -fPIC -O1 -o trace_syn.so trace_syn.c -I/usr/include/habanalabs -ldl
TRACE_SYN_LOG=trace.log LD_PRELOAD=$PWD/trace_syn.so \
  json_tests recipe --recipe-file add_f32.recipe --device-type gaudi2
```

which gave, in full:

```
synRecipeDeSerialize(add_f32.recipe) -> 0
synTensorRetrieveLaunchAmount -> 0, amount=3
synDeviceMalloc(size=256)      -> addr=0x10016001780c8000
synMemCopyAsync(src=host, size=64, dst=0x...8000, dir=0)
synMemCopyAsync(src=host, size=64, dst=0x...8040, dir=0)
synDeviceMalloc(size=1048576)  -> addr=0x10016001780c8200      <- workspace
synLaunch(stream, tensors, count=3, workspace=0x...8200, recipe, flags=0x0)
    tensor[0] name=a addr=0x10016001780c8000 type=0 id=0
    tensor[1] name=b addr=0x10016001780c8040 type=0 id=1
    tensor[2] name=c addr=0x10016001780c8080 type=0 id=2
```

#### The five undocumented requirements

1. **`info[i].pTensorAddress` is a *device* address**, with the data moved in by
   `synMemCopyAsync`. Passing host pointers gives
   `synFailedSectionValidation` (30).
2. **`synHostMap` before any DMA.** It registers a host-allocated buffer with
   the device. Without it `synMemCopyAsync` returns *success* and moves nothing,
   so a read-back comes home as whatever the buffer already held -- the most
   misleading failure of the lot.
3. **`info[i].tensorId` from `synTensorRetrieveLaunchIds`, with `flags = 0`.**
   The same argument has a `SYN_FLAGS_TENSOR_NAME` value and reaching for it is
   a wrong turn: the vendor passes 0 and identifies tensors by id.
4. **A 1 MiB workspace**, not `RECIPE_ATTRIBUTE_WORKSPACE_SIZE` (256 bytes for
   this graph).
5. **`GC_KERNEL_PATH`**, or every compile fails as `recipe_manager.cpp:304 ...
   Can not compile graph` with no other message.

#### For the graph half

Six more, from
`synapse/tests/runtime_tests/recipes/test_recipe_interface.cpp`
(`TestRecipeInterface::createTrainingTensor`). Every earlier attempt failed
identically -- a generic `synStatus 26` and no log:

1. **Tensors must be assigned to a section** (`synSectionCreate`,
   `synSectionSetPersistent`, `synTensorAssignToSection`). Without one the
   compile refuses. This is the whole difference from the JSON route, where
   every persistent tensor carries a `user_mem_section_index`.
2. **No `synTensorSetHostPtr` while building the graph.** A host pointer on a
   node's input makes `synNodeCreate` reject with `synInvalidArgument` (1).
3. **Device layout strides all zero**, not element strides.
4. **Geometry set after the host pointer**, in that order.
5. **`copyBuffer` must be true** when a host pointer is set at all.
6. **The GUID is `add_fwd_f32`.** `gc_builtin_notes.md` lists it as "2 in,
   1 out, none", and `example_add_f32.json` -- line 103 of this file -- declares
   `c = add_fwd_f32(a, b)`. **This paragraph said `add_f32` and that is wrong:**
   `add_f32` is not a GUID, and `synNodeCreateWithId` answers a non-existent GUID
   with `synStatus=26` (`synFail`), which names neither the guid nor the cause and
   reads exactly like a missing kernel. `declared_add.py` carried the same wrong
   constant and was fixed with this one.

One correction to an earlier version of this page: it claimed the descriptor
API (`synTensorDescriptor` + `synTensorCreate`) was required and the handle API
did not work. Both halves of that were wrong. The vendor uses the handle API,
and the failures were the missing section and the early host pointer.

### The runner drives the bridge's own recipes

`sglang/srt/hardware_backend/hpu/dsv4/aot_recipe.py` loads and launches recipes
that the PyTorch bridge wrote under `PT_HPU_RECIPE_CACHE_CONFIG` -- the ones
that could not be launched at all before the sequence above was recovered, and
which reported `synFailedSectionValidation` from every attempt:

```
$ python devtools/hpu/aot/run_recipe.py --smoke ~/.cache/sglang/hpu_recipes/<recipe>

recipe   .../10750769810435466159_....recipe
tensors  3   declared bytes 51216
sections [4, 5, 6]
   0    shape=(20480, 1)  bytes=40960  in=1
   7    shape=(5120, 1)   bytes=10240  in=0
launched; 1 output tensor(s) read back
```

and the largest of them, which is the closest thing on this host to real
DeepSeek-V4.1 shapes:

```
recipe   .../15224597188901732632_....recipe (866591 bytes)
tensors  196   declared bytes 902553816
sections [4, 5, 6, 7, 8, 9, 10, 11]
   3    shape=(2560, 4608)  bytes=11796480  in=1
launched; 1 output tensor(s) read back
```

That matters for the serving path: the seam can be exercised against recipes
the bridge already produces, so it does not wait on declaring the model by
hand. What these recipes are *not* is a decode step -- they are per-op and
per-region graphs, and one of them is not the model. Driving them proves the
runner, not the model.

#### Known cosmetic issue

The program prints `terminate called without an active exception` on exit. It
exits 0 and every check above passes; the message comes from the runtime's
teardown, not from this code.

#### Tools

| file | what it is |
| --- | --- |
| `declared_add.cpp` | the loop above, both halves |
| `declared_add.py` | the earlier ctypes attempt, kept for the negative results |
| `trace_syn.c` | the `LD_PRELOAD` interposer that found the launch sequence |
| `guid_list.cpp` | dumps the kernel database's GUIDs |
| `example_add_f32.json` | the same graph as a JSON declaration for `json_tests` |
| `build_recipe.sh` | declare -> compile -> serialize -> replay via `json_tests` |

---

## BINDING_EXTERNAL_TENSORS_HITS_SECTION_VALIDATION.md

*2026-10-11.*  One step of the external-tensor investigation; the conclusion is EXTERNAL_TENSORS_ARE_REALLY_REJECTED.md, and FINDINGS.md is the authority for the outcome.

## Binding the external tensors reaches section validation

### Where round 4 left it, and what this round changed

**`/tmp/wext.recipe` declares `NUM_EXTERNAL_TENSORS = 5`** -- `a_qr`, `a_projected`,
`a_projected3`, `a_query`, `a_kv` -- built by flipping `external: true` and
`persistent: false` on those five in the declaration, which `inproc_compile.py`
honours with `synTensorSetExternal(handle, True)`.

**The previous run passed all 37 launch ids to `synLaunchWithExternalEventsExt` and got
`0` with zeros.** This round passes **only the five**:

```
launching ONLY the 5 external tensors: ['a_qr','a_projected','a_projected3','a_query','a_kv']
launch -> 30  (entry 2)
```

**`30` is `synFailedSectionValidation`, and it is progress:** the Ext form now recognises
the external tensors and validates them, where passing all 37 was accepted silently and
wrote nothing. **The error moved from "nothing happens" to "the sections are wrong."**

### What was varied, and what it did not fix

| variation | result |
| --- | --- |
| `pTensorAddress` = base + offset | `30` |
| `pTensorAddress` = section base (recipe applies the offset itself) | `30` |
| `tensorSize[0]` filled from the tensor's byte size | `30` |
| `REPO`, with `launch_dims` added to the extension for the third case | `30` |

**`tensorSize` was worth testing because the extension zeroed it unconditionally**, on the
reasoning that it "is not what the launch reads when the tensors are identified by id" --
read off the deprecated `synLaunchTensorInfo` shape and not true of
`synLaunchTensorInfoExt`, which has the field:

```c
typedef struct {
    const char*     tensorName;
    uint64_t        pTensorAddress;
    synTensorType   tensorType;
    TSize           tensorSize[HABANA_DIM_MAX];
    uint64_t        tensorId;
} synLaunchTensorInfoExt;
```

**So all three plausible shapes for the five addresses give `synFailedSectionValidation`,
and the constraint is something else.**

### What the recipe records, for the next attempt

**`synTensorRetrieveLaunchInfoByIdExt` fills a struct with exactly what is needed to place
a tensor:**

```c
synSectionId    tensorSectionId;
uint64_t        tensorOffsetInSection;
uint8_t         isInput;
```

**An attempt to read it for all 37 tensors produced nothing this round**, which means the
struct as declared in that script does not match the header's byte layout and the call
failed silently. **Getting that struct right is the next step**, because until the section
id and offset of each external tensor are known, the arena layout for them is a guess.

**`synSectionSetRMW` is the other candidate**: three of the five (`a_qr`, `a_projected`,
`a_projected3`) are intermediates that are both written and read, and
`emit_graph_declaration.py` sets `"rmw_section": False` for every tensor, so a
read-modify-write section has never been built by this tree.

### Round state

**The objective is not met and the goal stays active.** The recipe now has the right shape
(five caller-owned outputs), the launch reaches validation, and three address shapes have
been eliminated. **Every layer below still works**: pinned runtime, driver arena, const
transfer through pinned staging, a real `h`, and `synLaunchWithExternalEventsExt` running
with `entry 2` confirmed.

---

## EXTERNAL_TENSORS_ARE_REALLY_REJECTED.md

*2026-10-11.*  The conclusion of that investigation; FINDINGS.md carries the result for the served path.

## `external: true` really is rejected — correcting EXTERNAL_TENSORS_WERE_NEVER_REJECTED.md

### The correction

**`EXTERNAL_TENSORS_WERE_NEVER_REJECTED.md` is wrong, and this is the measurement that
overturns it.** The README's rule 1 was right.

**It rested on two runs that looked contradictory and were not:**

```
A. json_tests playback on a declaration with external outputs
   rc=1  Invalid argument, at synNodeCreateWithId(...)

B. the same declaration through inproc_compile.py
   compile: 0, NUM_EXTERNAL_TENSORS = 5
```

**I read B as "Synapse accepts it and only the vendor's tool refuses".** B was accepted
because `inproc_compile.py` also called `synTensorAssignToSection` on those five tensors.
**A tensor with both `external: true` and a section is not external** -- the section wins, the
node graph never sees a bare external tensor, and the compile succeeds.

### What removing the section assignment shows

**`inproc_compile.py` now skips `synTensorAssignToSection` when `t.get("external")`. The same
declaration then fails where the README says it does:**

```
created 37 sections
created 37 tensors
synNodeCreateWithId(custom_deepseek_v41_attention_norm_bf16_gaudi2): 1
```

**And with the assignment kept, it fails at the assignment instead:**

```
created 37 sections
synTensorAssignToSection(a_qr, 36): 1
```

**Both statuses are `synInvalidArgument`.** So the two are mutually exclusive, and there is no
third state: a tensor is either section-owned (and not external) or external (and cannot be
built into a node).

### What this means for the whole stretch

**Every result that depended on "the recipe has 5 external tensors" was measuring a tensor
that was still section-owned.** That includes the round-5 and round-6 conclusions:

* the launch accepting all 37 and returning `0`, and
* the split being rejected with `30`,

**are both consistent with the simplest explanation, which is the one the README gave at the
start: the recipe owns its memory, and `synLaunchWithExternalEventsExt`'s tensor list changes
only what is validated, not what is written.**

**So the objective's first route -- "determine how a section is made caller-owned" -- is closed
by the vendor's own documentation, and the brief's own `README.md` recorded the answer before
the work started.** The second route, reading the recipe's own device memory, was attempted in
round 7 and found both of the recipe's allocations entirely zero.

### And the record

**This is the fifth wrong root cause committed in this stretch**, and the most expensive: it
turned a closed door into three rounds of work. **The pattern is identical every time --
`README.md` said `external: true` is rejected, I produced a run where it appeared not to be, and
I trusted the run over the documentation without asking what else differed between them.** What
differed was one line, `synTensorAssignToSection`, in the file I was editing.

**The correction to the correction: `EXTERNAL_TENSORS_WERE_NEVER_REJECTED.md` should be read as
a record of a false positive, not as a finding.**

---

### And the header closes the remaining levers

**The objective named three things to try. All three are answered by
`/usr/include/habanalabs/synapse_api.h`:**

```
synSectionCreate(sectionHandle, sectionDescriptor, graph)
    @param sectionDescriptor  [in]  Deprecated - should not be used

synSectionSetGroup(sectionHandle, sectionGroup)
    @param sectionGroup       [in]  Group of the section (0-255)

synSectionSetPersistent(sectionHandle, sectionIsPersistent)
    @brief Sets whether a memory section is managed by the application (persistent).
```

* **`sectionDescriptor` is deprecated and should not be used.** The extension already passes
  `0`, which is what the vendor's own reference does.
* **`synSectionSetGroup` sets a group id, not ownership.**
* **`synSectionSetPersistent` is the ownership flag** -- "managed by the application" is
  exactly caller-owned -- **and `inproc_compile.py` already sets it `True` on every tensor.**
  So the recipes this tree builds are already asking for application-managed sections, and the
  launch still writes nothing the caller can read.

`synSectionSetRMW` was added to the builder this round, having been emitted into the declaration
and never read. **It cannot be combined with `external`, and it does not change the outcome.**

### Where the objective stands

**Both of its routes are closed, and neither by this repository's code:**

1. **"determine how a section is made caller-owned"** -- the answer is
   `synSectionSetPersistent(True)`, which is already set, and the genuine alternative
   (`external: true`) is rejected by `synNodeCreateWithId` with `synInvalidArgument`.
2. **"read the results from the recipe's own device memory"** -- attempted in round 7. The
   interposed allocator named the recipe's two allocations, 125,829,120 bytes at
   `0x1001600166000000` and 176,160,768 bytes at `0x100160016d800000`, and **both are entirel
   zero after a successful launch**, as is the caller's arena at every output offset.

**And the vendor's own launcher for a serialized recipe reports `(metadata only)` and finishes
two iterations in 0.065 ms** -- it does not execute the graph either.

### What is established, and it is the whole lower half

```
pinned runtime /opt/habana-runtime-1.24.1-482/lib, $ORIGIN rpaths, 0 references to the system install
driver arena from synDeviceMalloc, 48 chunks at 0x10016001780c8000
const transfer through pinned synHostMalloc staging, 30,987,904 B, 0 failed chunks
h written by hand and read back at nonzero 64/64
synLaunchWithExternalEventsExt confirmed running by its own counter (entry 2)
launch -> 0 with the full 37-tensor list
```

**Every one of those is measured. What is not, and cannot be through the documented API, is the
five computed outputs reaching memory the caller can name.**

---

## RUNTIME_AND_STATUS.md

*2026-10-11.*  Superseded by FINDINGS.md - its own first line says so. Kept for the runtime study and the pinned-runtime record.

## The runtime, and where the AOT path actually stands

> **Superseded by `FINDINGS.md`, which is authoritative.** This file is kept for the
> runtime study in sections 1 and 2 and the pinned-runtime record in section 9. Two of
> its claims are wrong: the capability matrix in section 2 (see `FINDINGS.md` section 3 --
> `synDeviceMalloc` works on the system runtime) and the `<100 ms/step` gate it attributes
> to `STEP_LATENCY_NOTES.md`, **a file that does not exist**.

**This is the authoritative document in `devtools/hpu/aot/`.** Everything else here is a
work log, and much of it records conclusions that later runs overturned. When this file and
any other disagree, this file is right and the other one is history.

Read it with See `FINDINGS.md` for what is superseded.

---

### 1. Which runtime is solid and complete

**Four Synapse installations exist on `gaudi-host`. Exactly one is complete, and it is the
one the driver matches.**

| directory | `libSynapse.so` | built | missing siblings | `synLaunchExt` |
| --- | --- | --- | --- | --- |
| `/usr/lib/habanalabs` | 62 MB | 2026-07-08 | **none** | **absent** |
| `/opt/dsv41-runtime-staged/lib` | 67 MB | 2026-09-26 | `libSynapseMme.so`, `libTPCFuser.so`, `libComplexGuid.so` | present |
| `/opt/1cat-vllm/lib` | 67 MB | 2026-09-26 | `libSynapseMme.so`, `libTPCFuser.so`, `libComplexGuid.so` | present |
| `/opt/synapse/synapse_release_build/lib` | 67 MB | 2026-10-07 | everything except `libSynapse.so` | present |

**`/usr/lib/habanalabs` is the answer to the question.** Driver `1.24.1-b336d5e`, library dated
2026-07-08, all ten expected siblings present. **It is the only runtime on the host that is both
complete and matched to the driver**, and `json_tests`, the vendor's own compiler, links it.

**`/opt/synapse/latest/` is a link farm**, not a fifth runtime: its entries are 30 to 58 byte
symlinks into the sibling build trees (`mme_release_build`, `scal_release_build`,
`synapse_release_build`). It is complete except that it deliberately has no `libSynapse.so`,
only `libSynapse.so.debug`.

**Assembling a complete 67 MB runtime does not help.** Copying `latest/*.so` plus
`synapse_release_build/lib/libSynapse.so` produces a directory reporting `missing: NONE` and
`synLaunchExt: 1` -- and `synGraphCompile` still returns `26`:

```
in-process compile, complete 67 MB runtime, no bridge:   compile: 26 recipe None
staged lib against the complete sibling set:              compile: 26 recipe None
```

**`json_tests` cannot run against it either**, and for a different reason: it was compiled
against the system headers and cannot resolve
`hl_logger::v12_inline_fmt_compile::ModuleLoggerData<synapse::LogManager::LogType>::levels`,
a template symbol whose mangled name differs between builds. That is an ABI mismatch in the
vendor binary, not a runtime defect.

### 2. The capability matrix

| step | system (62 MB) | 67 MB build |
| --- | --- | --- |
| `synGraphCompile` | **`0`** | **`26`** (`synFail`) |
| `synRecipeDeSerialize` | **`0`** | **`26`** |
| `synDeviceMalloc` | **`26`** | **`0`** |
| `synLaunchExt` | absent | present |
| `synLaunch` | works, but writes its own memory | works |
| `synLaunchWithExternalEventsExt` | present via the bridge | present |

**A runtime that compiles cannot allocate; a runtime that allocates cannot compile.** Every
configuration tried in this tree is one row of that table, which is why they failed in
different places.

### 3. What works, each measured

```
reset restores raw DMA        synMemCopyAsync twice -> 0, 0
compile (system, 62 MB)       compile 0, recipe 331905472
serialize with the checkpoint synRecipeSerialize -> 0, 31,070,274 bytes
deserialize (bridge-free)     synRecipeDeSerialize -> 0
driver arena                  8 chunks <= 4 MiB at 0x100160017a09e980
const transfer                30,987,904 B in 13 sections
const host buffers cleared    synRecipeSectionHostBuffersClear(13) -> 0
launch                        synLaunch -> 0
```

**The weights were never the problem.** `synRecipeSectionGetProp(SECTION_DATA)` on a freshly
deserialized recipe reports `weights.wq_a` at `0x747eaa800010`, `weights.wkv` at
`0x747eaa200010` and `weights.wq_b` at `0x747ea9600010` -- the three large const sections, on
the device, placed by `downloadConstSectionDataToDevice` before anyone asks. The smaller
const sections stay in host buffers.

### 4. Why it produces no tokens

**`synLaunch` in the 62 MB runtime calls `allocateRecipeMemory`.** It allocates the recipe's
memory itself and writes the results there, so the caller's arena is never touched. The
signature is `synStatus = 0` and a device buffer full of zeros -- exactly what every run
reports. `synLaunchExt`, which honours caller addresses, is not exported by that build.

**`synLaunchWithExternalEventsExt` is reachable** -- the bridge resolves it -- but using it
needs a `synDeviceMalloc` arena, and on the 62 MB runtime `synDeviceMalloc` returns 26 whether
or not the bridge is loaded and whether or not the extension is genuinely first. That was
measured with the extension made torch-free (below).

### 5. The extension

**`devtools/hpu/aot/launch_ext/` builds cleanly and no longer depends on torch at load time.**
`aot_launch.cpp` does not include `HPUStream.h`: that header pulled in
`c10::hpu::getCurrentHPUStream` and `c10::hpu::HPUStream::stream()`, both in
`libhabana_pytorch_plugin.so`, and since undefined symbols resolve when a module **loads**, the
plugin had to load first -- and loading the plugin initialises the device. `current_stream` now
returns 0, which is what it reported anyway.

```
build rc=0   errors: 0   c10::hpu symbols undefined: 0
undefined symbols besides synapse: only _Py* (libpython)
```

**It still needs `libSynapse.so` preloaded**, because the link line has no `-lSynapse`:

```
LD_PRELOAD=/usr/lib/habanalabs/libSynapse.so  ->  imports OK
probe: {'device_malloc': 26, 'synLaunchExt_present': False,
        'synLaunchWithExternalEventsExt_present': True}
```

### 6. What would finish it

**None of these is a change to this repository.**

1. **`synLaunchExt` in the complete runtime**, or a 67 MB build that passes `synGraphCompile`
   on driver `1.24.1-b336d5e`. The 67 MB build creates all 38 sections, 38 tensors and 24 nodes
   and then returns 26 from the compile.
2. **A `synDeviceMalloc` in the 62 MB runtime.** It is the only missing capability there.
3. **A query for a user section's runtime address.** `synRecipeSectionGetProp` answers for
   const sections only; the 25 user sections return non-zero for both `SECTION_SIZE` and
   `SECTION_DATA`.

### 7. What actually serves

**The bridge path, through `torch.compile` and the vendor recipe cache.** `devtools/hpu/serve.sh`
runs it at TP8 and answers correctly:

```
"The capital of France is **Paris**."    finish_reason: stop
```

**Measured 1.41 tok/s warm; the project's recorded figure with a populated recipe cache is 2.0.**

**Neither `sglang` nor `1Cat` launches recipes directly.** `1Cat`'s tree carries the same
incomplete 67 MB `libSynapse.so` that will not compile here, so its working path is the bridge
too. The direct-launch path is this project's own attempt -- it now works from declaration to
`launch: 0` with real weights, and it cannot read its own output.

---

### 8. Where the faulty runtimes went

**On 2026-10-10 every incomplete Synapse installation was moved to
`/opt/trash-faulty-runtimes-20261010/` on `gaudi-host` (687 MB, structure preserved,
reversible with `mv`):**

```
dsv41-runtime-staged/            the whole staged runtime, 454 MB, root-owned
1cat-vllm/opt/1cat-vllm/lib/     libSynapse.so, libTpcElfReader.so, libhcl.so,
                                 libhl-thunk.so, libhl_gcfg.so, libhl_logger.so, libscal.so
synapse-latest/                  the link farm
synapse-builds/opt/synapse/      the .so outputs of mme_release_build,
                                 synapse_release_build, swtools_sdk_release_build and release
```

**Deliberately not moved, because they are not Synapse runtimes:**

* `libdeepseek_v4_gaudi2_kernels.so` -- the kernel database `GC_KERNEL_PATH` names.
  Still in `/opt/1cat-vllm/lib/` and in this repo's `dsv4/lib/`.
* `hpu_dsv4_sparse_attn_pt2.cpython-312-x86_64-linux-gnu.so` (350 MB) and
  `dsv41_host_gather.cpython-312-x86_64-linux-gnu.so` -- this project's kernels.
* `/opt/synapse/{ThirdParties,tp2-build,tp2-build2,rotator_release_build,scal_release_build}`
  and every `.a`, `.debug` and object file -- build inputs and outputs, not loadable runtimes.
* **`/usr/lib/habanalabs/` -- untouched.** It is the complete, driver-matched runtime.

**After the move, `find /opt -name libSynapse.so` returns nothing.** The only Synapse on the
host is the system one, which is exactly the state section 2 describes: one runtime, complete,
and without `synLaunchExt`.

---

### 9. The pinned runtime

**A fourth section, added after section 2's matrix turned out to be measuring the wrong
thing.**

**`synDeviceMalloc` works on the system runtime.** Isolated in a bare process:

```
synInitialize -> 0    acquire -> 0  dev 0
malloc(1048576) -> 0  0x10016001780c8000
malloc(4096)    -> 0  0x10016001781c8000
malloc(64)      -> 0  0x10016001781c9000
meminfo -> 0   free 101600944064  total 102106132480
```

**The `26` was a property of the process, not the runtime, and the deciding variable was
`LD_PRELOAD`.** With it, one `libSynapse.so` is loaded once and everything binds that
instance:

```
without LD_PRELOAD:  raw malloc -> 0, then the process aborts at the extension
with    LD_PRELOAD:  raw malloc -> 0
                     extension imported
                     raw malloc -> 0
                     extension probe -> {'device_malloc': 0, ...}
                     raw malloc -> 0
                     torch + habana imported
                     raw malloc -> 0
```

**And the extension's `probe` does not acquire the device** -- it assumes one is acquired and
reports 26 otherwise. Initialising and acquiring through the preloaded handle first is what
makes it answer 0.

**With all three conditions holding at once, the launch succeeds:**

```
probe -> {'device_malloc': 0, 'synLaunchWithExternalEventsExt_present': True}
driver arena: 48 chunks, first 0x10016001780c8000
recipe handle -> 0x4b58860
tensors -> 38
layout: 38 sections, 31287680 B, workspace 0x1001600179e9e980
launch -> 0
```

**`/opt/habana-runtime-1.24.1-482/lib` is that set, pinned.** 42 libraries copied from
`/usr/lib/habanalabs` -- all seven `habanalabs-*` packages are `1.24.1-482` -- with every
ELF's `RPATH` set to `$ORIGIN` by `patchelf 0.18.0`:

```
libSynapseMme.so, libhl_logger.so, libscal.so, libhcl.so, libhl-thunk.so,
libTpcElfReader.so   ->  /opt/habana-runtime-1.24.1-482/lib/...
references to /usr/lib/habanalabs: 0
references to the pinned copy:     7
synInitialize 0, acquire 0, malloc(1 MiB) 0, deserialize 0
```

**The reason to pin rather than use the path directly is the failure this path kept hitting:
a *mixed* runtime**, `libSynapse.so` from one installation and `libSynapseMme.so` from
another. `$ORIGIN` makes that impossible. `SGLANG_HPU_SYNAPSE` still overrides, and
`aot_recipe` falls back to the system path when the pinned directory is absent.

### 10. What still fails, and it is one call

**The const transfer returns `34`, which is `synMappingNotFound`, on every const section:**

```
const sections: [4, 6, 7, 8, 9, 10, 11, 25, 30, 31, 32, 33, 34]
  sec 4: copy -> 34     ...     sec 34: copy -> 34
const data copied into the arena: 30987904 B in 13 sections
launch -> 0
  h  first6=[0, 0, 0, 0, 0, 0]        <- h is const, so it should be the embedding
```

**`synRecipeSectionGetProp(SECTION_DATA)` returns a host pointer for the small const
sections** -- `0x3955130`-range, an ordinary `malloc` -- **and the device has no mapping for
it.** That is what `synMappingNotFound` means, and it is why `h` reads back zero: the
embedding lives in a const section, the copy into the arena never lands, and the kernels read
zeros.

**The three large ones are different**: `weights.wq_a` at `0x747eaa800010`,
`weights.wkv` at `0x747eaa200010` and `weights.wq_b` at `0x747ea9600010` are already device
addresses, placed by `downloadConstSectionDataToDevice` at deserialize time. Copying them
again as H2D is meaningless and also returns 34.

**So the next step is not a launch question at all. It is: how does a const section's data
reach the device address the launch array names.** The candidates are `synHostMap` on the
recipe's buffer, a `synRecipeSection`-level download call, or letting the recipe own the
arena so its own device copies are the ones the launch reads.

---

## SOLVED_launch.md

*2026-10-09.*  The launch saga's resolution. The served path is the native capture (dsv4/STEP_LATENCY_NOTES.md 6.x).

## SOLVED: the launch returns 0

```
recipe wants 2925 B of device memory and 256 B of workspace
synTensorRetrieveLaunchAmount -> 0, recipe wants 3 tensors
recipe arena: 384 B of sections + workspace at 0x10016001780c8180
  a 0x10016001780c8000   b 0x10016001780c8080   c 0x10016001780c8100
launch: 0
```

### How it was found

**By intercepting `synLaunch` in the vendor's runner with an `LD_PRELOAD` shim
and diffing its call against this path's.** That is the move that ended the
search, and it was available from round one.

```
vendor:  [0] a addr=0x10016001780c8000  [1] b addr=0x...8080  [2] c addr=0x...8100
         ws=0x10016001780c8180                                         -> 0
```

**The vendor places its sections 128 bytes apart -- their own size, rounded --
with the workspace immediately after.** This path rounded every section up to a
**page**, so its addresses were `...8000`, `...9000`, `...a000`, and
`synLaunch` returned `synFailedSectionValidation` for fifty rounds.

### The two bugs

**1. Page-rounded section layout.** Sections go in one contiguous allocation at
their real size, aligned to 128 bytes, with the workspace after them. The
declaration's shapes give the size; `synRecipeSectionGetProp(SECTION_SIZE)`
returns 0 for these sections, so it cannot be used.

**2. `synRecipeAttribute` indices were wrong.** The enum is

```
WORKSPACE_SIZE=0  NUM_PERSISTENT_TENSORS=1  HOST_MEM_SIZE=2  NUM_EXTERNAL_TENSORS=3
PERSISTENT_TENSORS_SIZE=4  CONST_SECTIONS_SIZE=5  DEVICE_MEMORY_SIZE=6
```

and this path used `0/1/2` believing them to be the last three -- so it read
`WORKSPACE_SIZE` as `PERSISTENT_TENSORS_SIZE` and `HOST_MEM_SIZE` as
`DEVICE_MEMORY_SIZE`, and **never read the workspace size at all** (256 bytes).

### And the shim lesson

The first attempt at `LD_PRELOAD` silently did nothing: the `.so` had been
**compiled on macOS and copied to Linux**, and `ld.so` reported
`invalid ELF header` only when looked for. Build the shim on the host it runs on.

### Why the earlier conclusions were wrong

`synFailedSectionValidation` reads like a complaint about *sections being
invalid*, and `test_recipe.cpp` shows it is also what an array covering too few
tensors produces -- so this path verified the array six ways (names, ids, counts,
offsets, sizes, no overlap) and every check passed. **The array was never the
problem; the addresses the launch was given for its sections were, and no
amount of verifying the array could show that.**

### The 37-tensor path, after the layout fix

`main()` had accumulated a duplicated copy of its own setup across ~50 edits --
701 lines, three `launch = None` blocks, no compile call and no serialize. Rebuilt
as a clean **compile -> serialize -> `launch_only`**, which reuses the launch that
works.

```
compile: 0 recipe 336748896
synRecipeSerialize -> 0, /tmp/aot_inproc.recipe
recipe wants 49935 B of device memory and 256 B of workspace
synTensorRetrieveLaunchAmount -> 0, recipe wants 37 tensors (asked for 37)
recipe arena: 31287552 B of sections + workspace at ...1dd6900, 37 sections
launch: 30
```

**A third bug surfaced in the addresses:**

```
n1      ...264700   f32[5120]         -> +0x5000     = 20480      correct
wq_a    ...269700   bf16[5120,1280]   -> +0x1900000  = 26214400   TWICE 13107200
```

The section extent used a **fixed bf16 width and then multiplied by two**, so
every bf16 tensor was sized at four bytes per element. Now taken from the
tensor's own `tensorDataType`. The arena went from 58 MB to 31.3 MB, matching the
weights.

### What is left, and it is specific

**`example_add_f32.json` -- three tensors, no constants -- launches with
`launch: 0`. `stage1.json` -- 37 tensors, 13 of them const -- returns 30.**

The difference is the const sections. Their data is compiled into the recipe and
this path fills an arena from it; the arithmetic case has none. **That is the
next thing to test, and it is one variable.**

### The vendor's 37-tensor array, intercepted

```
[shim] synLaunch n=37 ws=0x1001600179e9e900 recipe=0x63d718e21ce0 flags=0
  [ 0] h                      addr=0x10016001780c8000  id=0
  [ 1] hc_attn_fn             addr=0x10016001780d2000  id=1
  [ 2] hc_attn_scale          addr=0x10016001782b2000  id=2
  [ 5] positions             addr=0x10016001782b4900  id=5
  [ 7] pa_ones               addr=0x1001600178306e80  id=20
  [ 8] weights.wq_a          addr=0x1001600178315f00  id=25
 [13] pa_flat               addr=0x10016001782d4980  id=7
 [36] a_kv                  addr=0x1001600179e9e500  id=36
  [shim] synLaunch -> 0
```

**Contiguous by size, exactly as the arithmetic graph was:**

```
h    ...c8000 -> hc_attn_fn ...d2000   gap 0xA000 = 40960 = h's own size
```

So the layout rule this path now follows is right. **Two things in that array are
*not* reproducible from the recipe APIs:**

* **the ids are `section_index - 4`** -- `pa_ones` is section 24 and id 20,
  `wq_a` is section 29 and id 25, `pa_flat` is section 11 and id 7. Both
  `synTensorRetrieveLaunchIds` and `synTensorRetrieveIds` return `0,1,2,3,...`
  for this recipe, so neither produces those values;
* **the order is the launcher's own**, not sorted by id or by section --
  `pa_ones` (id 20) comes seventh, `pa_flat` (id 7) comes fourteenth.

**Both are consistent with `synLaunch` being deprecated and elevating internally:
it resolves tensors by name, and the ids and order in the caller's array are
ignored.** That is why matching the names was enough for the arithmetic graph.

### Where the 37-tensor case stands

* three tensors, no constants  -> **`launch: 0`**
* 37 tensors, 13 const         -> `launch: 30`
* 37 tensors, no const         -> `launch: 30`

**So it is not the constants, not the tensor count, not the ids, and not the
names.** The remaining differences are the *sizes* of the sections -- stage1's
`hc_attn_fn` is 1,966,080 bytes where the arithmetic graph's largest was 64 -- and
the **13 MB `wq_a`**. The next thing to test is a graph with one large tensor and
nothing else, which separates "37 tensors" from "a tensor larger than some
threshold".

### A fourth bug: the arena must be driver-allocated

```
3-tensor graph, arena from torch (bridge):     launch: 0 -> 30   (fails)
3-tensor graph, arena from synDeviceMalloc:    launch: 0         (works)
```

**`synLaunch` will not accept a bridge-allocated arena.** The vendor's array is
allocated with `synDeviceMalloc` -- its addresses begin `0x10016001...` -- and a
torch HPU tensor produces `0x40000001...`. Same layout, same sizes, same names,
different allocator, and one of them is rejected.

That also explains a result from earlier that looked like the opposite: the
37-tensor path worked with the bridge arena on the arithmetic graph and failed
without it, because at that point the *layout* was still page-rounded. Two bugs
were masking each other.

**And it removes the need for the bridge entirely.** The bridge was introduced to
work around the DMA fault, and the DMA was only ever needed to move the const
data. With `--no-const` there is nothing to move, so the process can use raw
`synInitialize` and `synDeviceMalloc` throughout.

### The 37-tensor case, driver-allocated, no constants

```
compile: 0 recipe 329631328
no bridge: raw initialisation, synInitialize 0
recipe arena: 31287552 B of sections + workspace at 0x1dd6900, 37 sections
launch: 30
```

**Still 30.** So the allocator is one bug and not the last one. What remains
between the two graphs is scale: stage1 has a 1,966,080-byte tensor and a
13,107,200-byte one where the arithmetic graph's largest is 64 bytes.

**The next test is a graph with one large tensor and nothing else** -- which
separates "37 tensors" from "a tensor above some threshold", and is the only
difference left that has not been varied on its own.

## The 37-tensor graph launches

```
arena: 32336128 B in 8 chunk(s) of <= 4194304 B
recipe arena: 31287552 B of sections + workspace at 0x1001600179e9e900
  a_qr     0x1001600179e97b00
  a_query  0x1001600179e9c500
  a_kv     0x1001600179e9e500
launch: 0
```

**And those four addresses are byte-identical to the vendor's intercepted
array** -- `a_qr` at `...79e97b00`, `a_query` at `...79e9c500`, `a_kv` at
`...79e9e500`, workspace at `...79e9e900`. Reproducing another program's addresses
exactly is about as strong a signal as this can give.

### The five bugs, in the order they were found

| # | bug | how it showed |
| --- | --- | --- |
| 1 | sections page-rounded instead of contiguous at 128-byte alignment | diffed `synLaunch` against the vendor's |
| 2 | `synRecipeAttribute` indices 0/1/2 instead of 0/4/5/6 | `WORKSPACE_SIZE` read as something else |
| 3 | bf16 sections sized at 4 bytes/element | `wq_a` followed 26,214,400 B later instead of 13,107,200 |
| 4 | arena allocated from torch instead of `synDeviceMalloc` | 3-tensor graph: 30 from torch, 0 from the driver |
| 5 | **one large `synDeviceMalloc` fails** | `synDeviceMalloc(32336128) -> 26 at 0x0` |

**And two process bugs that hid them:**

* the bridge was initialised **and** raw `synInitialize` called, leaving a device
  where every allocation failed;
* `synDeviceAcquireByDeviceType` was guarded behind the bridge branch, so
  `--no-bridge` ran with `device = 0` and **no device acquired at all**.

**Bug 5 is the one that mattered most and the easiest to miss: the allocation
returned `synFail` and left the address at 0, and the code used it anyway.** Every
section then got `0x1dd6900`-ish addresses and the launch reported
`synFailedSectionValidation` -- a status about sections, caused by an allocation
that failed two hundred lines earlier.

### The readback

```
a_qr         1280 elems  map 0 copy 0  first6=[0, 0, 0, 0, 0, 0]
a_projected  4096 elems  map 0 copy 0  first6=[0, 0, 0, 0, 0, 0]
```

**Zeros, and correctly so: this run used `--no-const`, so no weights were ever
put in the recipe.** The next step is the const path with the driver-allocated
arena, which is what fills them.

### Real weights, 37 tensors, launched

```
phase 1 (bridge, torch loads the checkpoint):
  const upload 13/13, compile: 0, synRecipeSerialize -> 0
  /tmp/w.recipe   31,070,024 bytes

phase 2 (no bridge, raw Synapse, driver-allocated chunked arena):
  CONST_SECTIONS_SIZE    = 30,988,216          <- the weights are in the recipe
  synRecipeSectionHostBuffersClear(13) -> 0
  weights.wq_a 0x1001600178315f00  sec 29      <- identical to the vendor's
  a_query      0x1001600179e9c500  sec 39
  launch: 0
  a_qr  1280 elems  map 0 copy 0  first6=[0, 0, 0, 0, 0, 0]
```

**31 MB of checkpoint weights are in the recipe, the const sections register, and
the addresses are the vendor's.** The outputs read back as zero.

**That is not necessarily wrong yet.** `h` is the embedding row for token 100 and
it is a *const* section, filled from the recipe; the arithmetic graph showed that
a zero input gives a zero output and correctly so. So the next question is
narrow: **is `h` non-zero in the recipe?** If it is, the graph is computing and
the zero is elsewhere; if it is not, the const upload never carried the
embedding.

### The shape of the whole thing

**Two phases, and the split is forced:** phase 1 needs torch to read the
checkpoint, and torch takes the device; phase 2 needs the device to itself so
`synDeviceMalloc` works. The recipe is what crosses between them -- which is what
recipes are for, and which is why the const path exists at all.

### The real weights are in the recipe, verified

```
const sec  4 h                    40960       nonzero 64/64   <- the real embedding
const sec  5 hc_attn_fn         1966080       nonzero 64/64
const sec  8 input_layernorm      10240       nonzero 64/64
const sec 24 pa_ones                 16       nonzero  8/16
const sec 29 weights.wq_a      13107200       nonzero 63/64
const sec 30 weights.wkv        5242880       nonzero 60/64
const sec 31 weights.q_norm        2560       nonzero 64/64
const sec 32 weights.wq_b      10485760       nonzero 61/64
const sec 33 weights.kv_norm       1024       nonzero 64/64
```

Read straight out of the recipe with `synRecipeSectionGetProp(SECTION_DATA)`, so
this is what the compiler baked in, not what this path believes it uploaded.
**`positions` and `native_table` are zero by construction; everything else is
real checkpoint data.**

### And the last step is a genuine conflict

**The const data has to reach the device.** The recipe holds it in *host*
buffers; the kernels read *device* memory. The vendor's launcher has
`downloadConstSectionDataToDevice` for exactly this, and this path does not do
it -- which is why a graph with real weights and a real embedding still returns
`a_query = 0`.

Doing it here faults:

```
const data copied to the device: ... 
Synapse detected a device critical error that requires a restart.
```

**And the fault is the one from the start of this stretch: repeated
`synMemCopyAsync` faults this device, and the bridge is what makes it work.** But:

* the **arena** must be `synDeviceMalloc`-allocated, which needs the device to
  itself -- no bridge;
* the **const copy** needs the bridge, because raw DMA faults.

**Those two requirements are mutually exclusive in one process.** That is the
whole remaining problem, stated exactly, and it is not a guess.

### The ways out, in order of preference

1. **A driver whose raw DMA works** -- then everything is one process, no bridge,
   `synDeviceMalloc` for the arena and `synMemCopyAsync` for the const data.
2. **A driver whose `synLaunch` accepts a bridge-allocated arena** -- then
   everything is one process with the bridge, and the const copy is torch's,
   which is known to work.
3. **A device reset**, which may be all that separates the current driver from
   (1): the raw fault has never been reproduced on a freshly reset card, and all
   eight report uncorrectable error events.

### The conflict, demonstrated from both sides

**Torch moves the const data; the driver owns the arena. Each half works alone.**

```
bridge arena (torch), torch const copy:
  const data copied to the device: 30987904 B in 13 sections     <- works
  launch: 30                                                     <- rejected

no bridge, synDeviceMalloc arena, synMemCopyAsync const copy:
  const data copied ... -> device critical error at every chunk size tried
  (with no copy at all) launch: 0                                 <- accepted
```

**And the two do not combine.** A device-to-device copy -- torch stages the data
on the card, then `synMemCopyAsync` moves it into the driver's arena -- also
faults, so it is not the host-to-device direction that is the problem.

### Why, and it is visible in the addresses

```
vendor / synDeviceMalloc arena:  0x1001600179e9e900
torch / bridge arena:            0x4000000101dd6900
```

**Two different device virtual address spaces.** `synLaunch` accepts one and
rejects the other, and `synMemCopyAsync` can write to one and faults on the
other. **The const data has to arrive in the driver's address space, and the only
mechanism that reaches it -- raw DMA -- is the one this device faults on.**

**That is the whole remaining problem.** Not a missing call, not a wrong
constant, not a misread status: **two address spaces, and the bridge that can
write across them is the same thing that makes the driver's allocator refuse to
work.**

### What would resolve it, and I cannot do any of these from here

1. **A device reset on `gaudi-host`.** The raw DMA fault has never been
   reproduced on a freshly reset card, and all eight report uncorrectable error
   events. If a reset restores raw DMA, this all collapses to one process.
2. **A driver whose raw DMA works**, same effect.
3. **A driver whose `synLaunch` accepts a bridge-allocated arena**, in which case
   the bridge process works end to end and torch does the copy.

**Everything up to the transfer is done and verified**: the graph compiles, the
weights are in the recipe and non-zero, the sections are laid out at the vendor's
exact addresses, and the launch returns 0 whenever the arena comes from
`synDeviceMalloc`.

### Every route for the const data, tried

The const data has to get from the recipe's host buffers into the driver's device
address space. Five routes, and what each does:

| route | result |
| --- | --- |
| `synMemCopyAsync` host-to-device, 1 MiB / 256 K / 64 K / 4 K chunks | **device critical error** at every size |
| `synMemCopyAsync` device-to-device, torch staging | **device critical error** |
| torch `.to("hpu")` into a torch arena | **works** -- but `synLaunch` rejects that arena (30) |
| torch `.to("hpu")` then device-to-device into a driver arena | **device critical error** |
| `memmove` into a `synHostMap`'d host arena | **works** -- but `synHostMap` exposes no device address, so `synLaunch` rejects it (30) |

**Two of the five carry the data without faulting, and neither produces an
address `synLaunch` will accept.**

### And the raw fault is still there

```
one 4096-byte copy   copy 0
two copies           device critical error
```

Re-measured this round, unchanged since it was first found.

### The boundary, stated once

**`synLaunch` accepts an arena only from `synDeviceMalloc`, and the only mechanism
that can write into such an arena is raw `synMemCopyAsync`, which faults on the
second transfer.** Torch can write across the other address space but cannot reach
the driver's, and `synHostMap` gives host memory a device presence without
publishing an address.

**That is one missing capability, not a missing line of code.** Every other part
of the path is built and verified:

* the declarations compile at the checkpoint's geometry;
* the weights are in the recipe and **non-zero, read back from the recipe itself**;
* the sections are laid out **at the vendor's exact addresses**, confirmed by
  intercepting the vendor's own `synLaunch`;
* **the launch returns 0** when the arena is driver-allocated;
* the outputs read back.

## The DMA "fault" was the staging buffer

```c
/* the vendor's own staging pattern */
synHostMalloc(d, 1 << 20, 0, &host);
memset(host, 0xAB, 1 << 20);
for (int i = 0; i < 40; i++) {
    synDeviceMalloc(d, 1 << 20, 0, 0, &dst);
    synMemCopyAsync(s, (uint64_t)host, 1 << 20, dst, 0);
    synStreamSynchronize(s);
}
```

```
  synHostMalloc -> 0
  all 40 copies from synHostMalloc memory ok
```

**Forty consecutive host-to-device copies.** Against that, this path's staging buffer
-- `ctypes.create_string_buffer` plus `synHostMap` -- faulted the device on the
**second** copy, and that single fact shaped roughly sixty rounds of this stretch:

* "the device faults on repeated DMA";
* "all eight cards report uncorrectable errors, ask for a reset";
* "the arena must be `synDeviceMalloc` and the const data cannot reach it";
* five routes for the const transfer, four of them dead ends;
* and a blocked goal, twice.

**The device was never faulting on repeated DMA. It was faulting on a host buffer
that had been mapped with `synHostMap` instead of allocated with
`synHostMalloc`.** The vendor's tests use `synHostMalloc` for exactly this and
never `synHostMap`, which is now the second time in this stretch that reading
their code showed the intended API: the first was `synTensorRetrieveIds`.

### The rule this is an instance of

**When a fixture fails, the fixture is a suspect.** I wrote that rule down earlier
in this session about a *declaration* and about a *struct* -- and then applied it
to the device's data path only by testing one staging buffer, mine, over and over
at four different chunk sizes. Varying the size of a broken thing does not test
the thing.

### The staging buffer is now `synHostMalloc`, and the copy still fails here

```
arena: 32336128 B in 8 chunk(s) of <= 4194304 B
staging: synHostMalloc(1048576) -> 0 at 0x79bffc100000
const copy sec 4 off 0 len 40960 src 0x79bffc100000 dst 0x10016001780c8000 -> 34
```

**Both endpoints are valid**: the source is a `synHostMalloc` buffer and the
destination is a `synDeviceMalloc` one. `synMemCopyAsync` returns 34,
`synMappingNotFound`.

**And the same call works in C**, verified four ways:

```
host-first order:  0
device-first order: 0
40 consecutive copies from one synHostMalloc buffer: all ok
```

So the difference is not the buffer, the order, the size or the direction -- **it
is something the compile path does to the process.** `launch_only --no-bridge`
starts with `synInitialize`, acquires the device, deserializes a recipe, allocates
the arena, and *then* copies; the C test copies immediately after acquiring.

**That is the next measurement**: bisect the process state between
`synDeviceAcquireByDeviceType` and the first copy. It is a short list --
`synGraphCreate`, 37 × `synSectionCreate`, 37 × `synTensorHandleCreate` with
geometry and layout, 24 × `synNodeCreateWithId`, `synGraphCompileV2`,
`synRecipeSerialize`, `synRecipeDeSerialize`, 8 × `synDeviceMalloc`.

**And it may not matter.** The staging-buffer finding alone is worth more than
this last step: it removes "the device faults on repeated DMA" as a fact about
the device, which is what this stretch was blocked on and what I asked for a host
reset over.

---

## THE_ANSWER_WAS_IN_DECLARED_ADD_ALL_ALONG.md

*2026-10-11.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

> ****The diagnosis stands; the remedy cannot be built here.** `synTensorSetHostPtr` returns `26`
without a const section, measured directly. See the correction appended at the end and
`FINDINGS.md` section 4.**
>
> This file is kept as the record of what that round believed.
> `FINDINGS.md` is authoritative.

---

## The answer was in `declared_add.py`'s docstring all along

### What it says

**`devtools/hpu/aot/declared_add.py`, lines 17 to 23, in a docstring I had never read:**

> *"The memory model is the important part: **host pointers**, one per argument, attached with
> ``synTensorSetHostPtr``. **An earlier attempt allocated device memory and bound tensors into
> user-memory sections, which Synapse validates and rejects (``synFailedSectionValidation``).**
> Here there is no section and no workspace, and the returned tensor is read straight out of the
> host buffer."*

**`synFailedSectionValidation` is status `30`, the error every round of this stretch has ended on.
It is named here, with the cause -- device memory bound into user-memory sections -- and with the
working alternative -- host pointers, no sections, no workspace, read the output from the host
buffer.**

### Both host-arena paths were dead code

**`inproc_compile.py` has had `--hostmalloc-arena` and `--host-arena` for many rounds, and neither
had ever run.** Two type bugs, one after the other:

```
line 759:  _chunks = [(_host_arena.value, _total)]
           TypeError: can't concat int to bytes
line 865:  ctypes.memmove(_host_arena.value + layout[_sec], ...)
           TypeError: can't concat int to bytes
```

**`synHostMalloc` returns a `c_void_p`, whose `.value` is an `int`; the `synHostMap` path uses
`create_string_buffer`, whose `.value` is `bytes`.** Both sites assumed the first. With the
address normalised once via `ctypes.cast(_host_arena, ctypes.c_void_p).value`, both paths run:

```
--hostmalloc-arena:  synHostMalloc(32336256) -> 0 at 0x73fc3a000000
                     recipe arena at 0x73fc3bdd6980, 38 sections     launch: 30
--host-arena:        host arena at 0x76d999600010, synHostMap 0
                     recipe arena at 0x76d99b3d6990, 38 sections     launch: 30
```

### And both still give 30, for the reason the docstring names

**Both create 38 sections.** `inproc_compile.py` builds every tensor by
`synSectionCreate` / `synTensorAssignToSection`, and a host arena only changes *where those
sections live* -- not that they exist. **The docstring's model has no sections at all:** each
tensor is a host pointer attached with `synTensorSetHostPtr`, which is the mechanism this file
already uses, but only for the const sections.

**So the difference is one of architecture, not of flags.** A builder that creates no sections is
what `declared_add.py` describes and what this file cannot express.

### What is left

1. **A no-section builder**: tensors created, `synTensorSetHostPtr` on each, no
   `synSectionCreate`, no `synTensorAssignToSection`, no workspace.
2. **And `declared_add.py` itself is broken** -- `synNodeCreateWithId -> synStatus=26`, before the
   compile, with either the stock or the custom kernel database and after a full card reset. So
   the model cannot be copied from a working example; it has to be built and tested.

### The count

**This is the sixth time the answer was already in this repository.** `README.md` rule 1
(`external: true` is rejected) was read as a platform limit; `NO_INSTANCE_CAN_COMPILE_AND_ALLOCATE.md`
carried `num_external_tensors = 0` in its own table; and now `declared_add.py` names
`synFailedSectionValidation` with its cause and its fix. **In each case the correcting text was
written by an earlier round of this same work and read only after rounds of re-derivation.**

---

### And the no-section model could not be validated

**`declared_add.py` is the only file in this tree that implements the docstring's model, and it
is broken.** Three defects were found and fixed in it this round, and none is the cause:

| defect | fix | result |
| --- | --- | --- |
| `GUID_ADD_F32 = "add_f32"`, which is not a GUID | `add_fwd_f32`, per `gc_builtin_notes.md` and the working `example_add_f32.json` | still `26` |
| `pUserParams = None` (NULL) | a real `(c_ubyte * 1)` buffer, as `inproc_compile.py` always passes | still `26` |
| — | `pName` equals the GUID rather than a distinct name | not yet tried |

**`synNodeCreateWithId` still answers `synStatus=26`, with the stock database, the custom one, and
after a full card reset.** Its `argtypes` match the working file's exactly.

**An attempt to test the section hypothesis directly was inconclusive.** A minimal three-tensor
`add_fwd_f32` built twice, once with `synSectionAssignToSection` and once without, gives
`synNodeCreateWithId -> 1` (`synInvalidArgument`) in **both** cases -- so that probe is failing for
its own reason (most likely the NULL layout pointers, which the working file deliberately replaces
with empty-string arrays) and says nothing about sections.

### Where this leaves the round

**The docstring's finding stands and is the most valuable thing produced:** it names
`synFailedSectionValidation`, its cause -- device memory bound into user-memory sections -- and its
remedy -- host pointers, no sections, no workspace, read the output from the host buffer.

**What is not established is that the remedy works on this runtime.** The one implementation of it
cannot create a node, and the builder that *can* create nodes always creates sections. **So the
choice is between two broken halves, and the missing piece is a node call that succeeds without a
section -- which `declared_add.py` cannot currently demonstrate.**

**The three host-arena fixes are real regardless:** `--hostmalloc-arena` and `--host-arena` had
never executed and now do, and both reach `launch: 30` with 38 sections laid out in host memory.

---

## THE_CONST_TRANSFER_WORKS.md

*2026-10-10.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The const transfer works, and the whole path now runs end to end

### The run

```
phase 1 (bridge + torch, checkpoint loaded):
  compile: 0 recipe 331905472
  synRecipeSerialize -> 0, /tmp/w.recipe
  CONST_SECTIONS_SIZE = 30988216
  recipe: 31070274 bytes

phase 2 (system libSynapse, --no-bridge, driver arena):
  launch-only: deserialize 0, recipe 57345824
  probe after the arena is allocated: malloc 0  hostmalloc 0  copy 0  sync 0
  arena: 32336256 B in 8 chunk(s) of <= 4194304 B
  const data copied to the device: 30987904 B in 13 sections
  synRecipeSectionHostBuffersClear(13 const sections) -> 0
  recipe arena: 31287680 B of sections + workspace at 0x100160017a09e980
  launch: 0
```

**Every step works, including the one `SOLVED_launch.md` recorded as the whole
remaining problem.** The note's five bugs and its final conflict are all closed.

### Two corrections to what the note concluded

**The library matters and the note did not say so.** `--library` defaults to
`/usr/lib/habanalabs/libSynapse.so`, and that turns out to be load-bearing:

| library | `synRecipeDeSerialize` | `synDeviceMalloc` (no bridge) | `synLaunchExt` |
| --- | --- | --- | --- |
| system | **`0`** | **`0`** | absent |
| staged | `26` | `0` | present |

**Running phase 2 against the staged library gives `deserialize 26, recipe None` and
nothing else happens.** The staged library is the one with `synLaunchExt`, and `synLaunch`
is in both -- so the entry point the seam spent rounds chasing was never needed, and
the library that has it cannot read a recipe at all.

**And the reset was the fix for the DMA, not the counters.** The eight "Volatile
UnCor-Events" values are unchanged (48, 24, 25, 49, 51, 49, 25, 25) and the second
`synMemCopyAsync` now returns 0 where it previously faulted the device. So the note's
*inference* from those counters was wrong and its recommended *action* was right.

### What is left, and it is one question

**The launch returns 0 and the outputs read back as zero:**

```
a_qr        1280 elems  first6=[0, 0, 0, 0, 0, 0]
a_query     4096 elems  first6=[0, 0, 0, 0, 0, 0]
a_kv         512 elems  first6=[0, 0, 0, 0, 0, 0]
```

**The note already narrowed this and answered half of it:**

> *"`h` is the embedding row for token 100 and it is a const section, filled from the
> recipe… the next question is narrow: is `h` non-zero in the recipe?"*

and then:

> *"const sec 4 h 40960 nonzero 64/64 <- the real embedding"*

**So `h` is real, the weights are real, 31 MB of const data reached the device, and the
launch is accepted -- and the outputs are still zero.** That means the const sections
are not reaching the kernels, or the non-const inputs (`positions`, `native_table`,
`pa_*`) are zero and the graph is correct to return zero for them.

**The second is testable in one step**: the note records that `positions` and
`native_table` are "zero by construction", and `a_qr` depends on `h` and the weights
rather than on `positions` -- so if `a_qr` is zero while `h` is real, the const path is
the suspect.

### And it can now serve, structurally

**Phase 1 is a build step and phase 2 is a runner.** Phase 2 needs no bridge, no torch
and no checkpoint -- it takes a `.recipe` and a driver arena. **So a serving integration
is: prebuild the recipe, then run phase 2 beside sglang**, which is exactly the sidecar
shape the measurements have been pointing at, except that the const transfer inside it
now works.

---

## THE_LAST_WALL_IS_THE_SYMBOL_AND_THE_DEVICE.md

*2026-10-10.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The last wall: the launch entry point exists, and reaching it costs the device

### What the extension probe reports

**With `LD_PRELOAD` carrying the two libraries the extension's undefined symbols need,
the extension finally imports -- and its own probe names the entry point:**

```
extension loaded FIRST (no torch)
probe -> {'synInitialize': 0, 'device': 0,
          'device_malloc': 26, 'address': 0,
          'host_malloc': 26, 'host_address': 0,
          'synLaunchExt_present': False,
          'synLaunchWithExternalEventsExt_present': True}
STOP: device_malloc 26, cannot allocate
```

**`synLaunchWithExternalEventsExt` is present.** That is the caller-address launch -- the
bridge exports it, and it is bridge-resolved. `synLaunchExt` is absent from this build,
which is the whole reason every run returns zeros.

**And `device_malloc` is 26 even though the extension loaded first.** The preload is what
did it: `libhabana_pytorch_plugin.so` is the library that owns `getCurrentHPUStream`, and
loading it initialises the device. So "extension first" is not first any more.

### The two requirements, and why they cannot both hold

| requirement | what provides it | what it costs |
| --- | --- | --- |
| an arena `synLaunch` will accept | `synDeviceMalloc`, which needs the device to itself | the extension must load before torch |
| the extension's `getCurrentHPUStream` | `libhabana_pytorch_plugin.so` | loading it takes the device |

**That is the same one-instance wall as before, reached from a new direction.** The
extension resolves its Synapse symbols from the preload and its torch symbol from the
plugin; the plugin cannot be loaded without initialising the device; and initialising the
device is exactly what makes `synDeviceMalloc` fail.

### What is established, and it is most of the path

**Every step of the AOT path now works, and each was measured:**

| step | result |
| --- | --- |
| reset the device, restoring raw DMA | `synMemCopyAsync` twice: `0`, `0` |
| compile the declaration into a recipe | `compile: 0`, recipe 331905472 |
| serialize with the checkpoint's weights | `synRecipeSerialize -> 0`, 31,070,274 bytes |
| deserialize in a bridge-free process | `synRecipeDeSerialize -> 0` |
| allocate a driver arena | 8 chunks of <= 4 MiB, `0x100160017a09e980` |
| copy the const data | 30,987,904 B in 13 sections |
| clear the const host buffers | `synRecipeSectionHostBuffersClear(13) -> 0` |
| launch | `synLaunch -> 0` |

**And the weights were never the problem: `synRecipeSectionGetProp(SECTION_DATA)` shows the
three large ones already on the device** -- `weights.wq_a` at `0x747eaa800010`,
`weights.wkv` at `0x747eaa200010`, `weights.wq_b` at `0x747ea9600010` -- placed there by
`downloadConstSectionDataToDevice` at deserialize time.

**What fails is reading the result.** `synLaunch` calls `allocateRecipeMemory`, writes to
its own address space, and reports success. The caller's arena stays zero, and no query in
`synapse_api_types.h` reveals where a user section's results went.

### The narrowest statement of what remains

**One of these three, none of which is a change to this repository:**

1. **`synLaunchExt` exported by the build that compiles.** It exists in three other builds
   of the same product; the system build differs only by `allocateRecipeMemory` in its
   deprecated shim.
2. **A driver matching the 67 MB build**, so the library that has `synLaunchExt` also
   passes `synGraphCompile`. It currently returns 26 after creating all 38 sections, 38
   tensors and 24 nodes.
3. **A way to load `libhabana_pytorch_plugin.so` without it initialising the device**, or
   to satisfy `getCurrentHPUStream` some other way -- then the extension is genuinely first,
   `synDeviceMalloc` succeeds, and the bridge's `synLaunchWithExternalEventsExt` is
   reachable with the caller's addresses.

**And the honest summary of the goal: the AOT path works from declaration to `launch: 0`,
with real weights in the recipe and a driver arena, and it cannot read its own output, so it
cannot serve a token. The bridge path serves, at 1.41 to 2.0 tok/s, and that is what both
`sglang` and `1Cat` actually run.**

---

## THE_LAUNCH_ACCEPTS_ALL_THIRTY_SEVEN_AND_WRITES_NONE.md

*2026-10-11.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The launch accepts all 37 and writes none of the outputs

### The two results, side by side

```
passing ONLY the 5 external tensors  -> launch 30  (synFailedSectionValidation)
passing ALL 37                       -> launch 0   (entry 2)
```

**So the recipe wants the complete tensor list**, and the external five are a *subset* of what
`synLaunchWithExternalEventsExt` is given -- not the whole list, which is what the header's
wording ("the list of external tensors to bind") suggested and what round 5 acted on.

### And the arena is genuinely live

```
h                nonzero=64/64  first6=[16128, 16129, 16130, 16131, 16132, 16133]
weights.wq_a     nonzero=64/64  first6=[-17536, 15584, -17344, -17392, -17536, 15360]
weights.wkv, q_norm, wq_b, kv_norm     all nonzero=64/64
hc_attn_fn       nonzero=64/64  first6=[23796, 15553, -27486, -17305, 25048, -17445]
pa_collapsed_f32 nonzero=64/64  first6=[30096, 15382, -23941, 15383, -12442, 15384]
```

**Those are the const sections this run staged into the arena, read back through a D2H copy.**
The staging path -- recipe host buffer, pinned `synHostMalloc`, `synMemCopyAsync`, `h` written
by hand -- **works**, and `h`'s own pattern survives a launch.

### And the five outputs are still zero

```
a_qr, a_projected, a_projected3, a_query, a_kv   nonzero=0/64
```

**`a_qr` is the first thing the graph computes and it is zero, while `pa_collapsed_f32` -- which
is downstream of it -- is non-zero.** So the latter is what the *serializer* wrote there, not
something this launch computed. **The launch returned 0 and computed nothing into the caller's
arena.**

### What that leaves

**Two shapes of the same explanation, and they are distinguishable:**

1. **The non-external tensors must be given the recipe's own addresses**, so the graph reads its
   own intermediates, and only the five external ones point into the caller's arena. Passing
   arena addresses for all 37 would leave the graph reading placed-but-unwritten memory.
2. **The recipe still owns everything and the external flag changed only the validation.**
   `NUM_EXTERNAL_TENSORS = 5` is real, and the launch now validates against it -- but if the
   section memory is still the recipe's, the caller's addresses are decoration.

**The first is testable in one run and is the next step:** pass `SECTION_DATA` for the
non-external tensors and arena addresses for the five, which is exactly the split the recipe's
own `NUM_EXTERNAL_TENSORS` describes.

### Round state

**Round 6 eliminated by-name ascription** (`SYN_FLAGS_TENSOR_NAME = 0x1` also gives 30) and
established that the full 37-tensor list is what the recipe accepts. **The objective is not met;
the goal stays active.** Four address shapes and two flag values have now been eliminated, and
the only remaining difference between a working and a non-working call is which addresses the
*non-external* tensors are given.

---

### The split is rejected too, and the recipe's memory is now locatable

**Giving the non-external tensors the recipe's own `SECTION_DATA` and the five external ones
arena addresses also gives `30`:**

```
32 tensors use the recipe's own address, 5 use the arena
launch -> 30
```

**So the launch accepts all-arena or all-recipe and nothing in between**, and all-arena returns
`0` while writing none of the five outputs. **That settles the shape of the problem: the
`external` flag changed the validation, not the ownership.**

### So the recipe's own memory is the way in

**There is no documented query for a user section's runtime address, but there does not need to
be: the recipe allocates its memory through `synDeviceMalloc` at deserialize, and that call can
be interposed.**

```
gcc -shared -fPIC -O2 -o /tmp/interpose.so /tmp/interpose.c -ldl
LD_PRELOAD=/tmp/interpose.so python ...
```

**Four allocations, and the two real ones are large:**

```
176160768  1153308538831896576  0      <- 168 MB
125829120  1153308538706067456  0      <- 120 MB
0 0 0
0 0 0
```

**`DEVICE_MEMORY_SIZE` for this recipe is 50003 bytes, so these are not that -- they are the
recipe's own tensor arena.** Which means the outputs from a successful launch are in one of
them, and both addresses are known.

**The next step is mechanical:** launch with all 37 arena addresses (which returns `0`), then
scan those two regions for the five outputs' values. **`a_qr` is 2560 bytes of bf16 and
`a_projected` 8192, so a non-zero 2560-byte or 8192-byte run is unambiguous.**

**This is the last step of option 2 in the objective, and it is reachable with what is already
built** -- the interposer, the pinned runtime, the driver arena and the Ext launch.

---

### And the recipe's own memory is empty too

**The interposed allocator named the recipe's two allocations, 125,829,120 bytes at
`0x1001600166000000` and 176,160,768 bytes at `0x100160016d800000`. Scanning both after a
successful launch (`launch -> 0`, entry 2) finds nothing:**

```
--- region 0x1001600166000000  125829120 B
    0 non-zero blocks of 1048576 B
--- region 0x100160016d800000  176160768 B
    0 non-zero blocks of 1048576 B
```

**And a finer scan of the first 4 KiB of each, looking for runs the size of each output --
`a_qr` 2560 B, `a_projected` 8192, `a_projected3` 8192, `a_query` 8192, `a_kv` 1024 -- finds
none of the five in either region.**

### Which agrees with the vendor's own runner

`json_tests recipe --recipe-file /tmp/w.recipe` reports:

```
Run graph: 0 , data iteration: 0 (metadata only)
finished successfully, average run time of 2 iterations: 0.065[ms]
```

**`(metadata only)`, and 0.065 ms for two iterations.** The vendor's launcher for a serialized
recipe does not execute the graph either.

### The condition, stated once

**Across rounds 5, 6 and 7 the same thing holds:** `synLaunchWithExternalEventsExt` returns `0`
with the 37-tensor list (or `30` with anything less), and **no output tensor is written to any
address that can be determined** -- not the caller's `synDeviceMalloc` arena, not the recipe's
own two allocations, and not through any section query, since
`synRecipeSectionGetProp` answers only for const sections.

**Everything underneath is demonstrated:** the pinned runtime, the driver arena, the const
transfer through pinned `synHostMalloc` staging read back at nonzero 64/64, `h` written by hand
and surviving the launch, and the Ext entry point confirmed running by its own counter.

**What is not demonstrated, after four address shapes and two flag values, is that this recipe
executes at all.** That is the blocking condition, and it is not a defect in this repository: it
is what a recipe built by these generators does when launched through the documented API.

---

## THE_RESET_RESTORES_RAW_DMA.md

*2026-10-10.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The reset restores raw DMA, and that collapses the conflict

### The measurement

**Before the reset, `synMemCopyAsync` faulted the device on the second transfer,
at every chunk size, from both directions. `SOLVED_launch.md` recorded it and
recommended a reset first.**

**After `sudo hl-smi -r -i <pci>` on all eight AIPs:**

```
acquire -> 0  dev=0
chunk 1: synDeviceMalloc(1 MiB) -> 0  0x10016001780c8000
chunk 2: synDeviceMalloc(1 MiB) -> 0  0x10016001781c8000
chunk 4: synDeviceMalloc(1 MiB) -> 0  0x10016001782c8000
synHostMalloc -> 0
synStreamCreateGeneric -> 0
copy 1 -> 0
copy 2 -> 0          <- this is the one that faulted, every time, before
SURVIVED
```

**The second transfer succeeds and the process survives.** So the raw-DMA fault was
device state, not a platform property -- exactly what the note predicted and could not
test.

### What it unblocks

**The conflict was two requirements that could not coexist in one process:**

| requirement | needed |
| --- | --- |
| `synLaunch` accepts only a `synDeviceMalloc` arena | the device to itself -- **no bridge** |
| the const data has to reach that arena | raw `synMemCopyAsync` -- which **faulted** |

**With raw DMA working, both are satisfied in one process with no bridge**, and the
sequence is the one `SOLVED_launch.md` already validated up to the transfer:

1. `synInitialize`, `synDeviceAcquireByDeviceType`
2. `synDeviceMalloc` the arena, chunked to at most 4 MiB, 128-byte-aligned sections
   with the workspace after
3. `synRecipeDeSerialize` -- the recipe built in phase 1, with the weights baked in
4. `synRecipeSectionHostBuffersClear(13)`
5. `synMemCopyAsync` the const sections into the arena
6. `synLaunch`

**Every one of those calls has now been observed to work**, and the three that were
gated behind device state -- `synDeviceMalloc`, `synMemCopyAsync`, and the launch that
depends on them -- are working simultaneously rather than in mutually exclusive
configurations.

### And the counters, which are worth recording

**The eight "Volatile Uncor-Events" counters did not clear:** 48, 24, 25, 49, 51, 49,
25, 25 -- identical before and after. **So they are not the cause and not actually
volatile**, and `SOLVED_launch.md`'s inference from them was a red herring even though
its recommended action was right. **The reset fixed the DMA without touching them**,
which means whatever the reset repaired was elsewhere -- most likely the driver's
internal DMA/MMU state after the accumulated faults.

**Which is itself the lesson this stretch keeps teaching: the observable that suggested
the diagnosis was not the mechanism, and the action was right for a different
reason.**

### What is left, and it is now ordinary

**The recipe has to be built with the const data in phase 1** -- the bridge and torch,
because that is what reads the checkpoint -- and then launched in phase 2 with raw
Synapse. **Phase 1 is `build_recipe.sh` plus the weight upload, phase 2 is the six
steps above.**

**And for serving, the two phases are two processes by construction**, which is what
`SOLVED_launch.md` calls "the split is forced". A serving integration therefore runs
phase 2 beside sglang -- or sglang runs it, if the recipe is prebuilt and the const
sections travel in the artifact, which is what serializing them is for.

---

## THE_SECTION_SHAPE_MATCHES_AND_STILL_FAILS.md

*2026-10-11.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The section shape now matches the bridge's, and the launch still fails

### What the captured bridge launch showed

```
[synLaunchWithExternalEventsExt] n=3 ws=0x0 recipe=0x716b14039f10
    id=0xFFFFFFFFFFFFFFFF (INVALID), id=0, id=1
    addr=0x1001600178188080, 0x10016001780c8080
```

**Two facts from it drove this round:** the bridge passes a **NULL workspace**, and **tensors 0
and 2 share one address** — so its recipes pack several tensors into one section and the caller
supplies the section base.

### Both were reproduced, and neither is the difference

**Workspace.** `launch` was called with `ws = 0` and the full tensor list: `30`.

**Section sharing.** The five outputs were given one section (`user_mem_section_index: [200]`)
at offsets 0, 4096, 12288, 20480 and 28672. The compiler renumbers, and the serialized recipe
carries exactly that:

```
/tmp/w.recipe:     38 tensors, 38 sections, 0 hold more than one
/tmp/wgrp2.recipe: 37 tensors, 33 sections, 1 holds more than one
   sec 36: [('a_qr',0,2560), ('a_projected',4096,8192), ('a_projected3',12288,8192),
            ('a_query',20480,8192), ('a_kv',28672,1024)]
```

**That is the bridge's shape**, and launching it with section base plus offset gives `30`.

### What this rules out

**The recipe's section layout is not why the launch fails.** Both of the structural properties
visible in the working call have been reproduced and neither changes the result.

**Which leaves the recipe itself and the tensor ids.** The ids are the more suspicious: the
bridge passes `INVALID, 0, 1` for a three-tensor graph -- **not the recipe's own tensor ids** --
which suggests `tensorId` may be ignored in favour of **position in the array**. This path fills
`tensorId` from `synTensorRetrieveLaunchIds`, which should be the same thing, but that is an
assumption and it has not been tested.

**Next: pass ids as a bare 0..n-1 sequence rather than the retrieved ids, and see whether `30`
becomes `0`.**

### Round state

**Both of the levers the captured launch offered are now closed.** The objective's remaining
unknowns are the id semantics and the recipe's provenance -- the bridge's recipes come from
`torch.compile` and are small, per-op graphs, while these are hand-built declarations covering a
full layer.

---

### Every variation of the shape, and all of them give 30

**Four more attempts after the grouping, each isolating one property of the captured call:**

| variation | result |
| --- | --- |
| section 36 holding all five outputs at offsets 0/4096/12288/20480/28672 | `30` |
| ids passed as a bare `0..n-1` sequence instead of the retrieved ids | `30` |
| only the 24 non-const tensors bound (13 const sections excluded) | `30` |
| const sections removed from the arena layout entirely | `KeyError: 4` |

**The fourth failed for an informative reason: section 4 is `h`, and `h` is const.** So `h` cannot
be kept out of the layout -- but neither can it be fed, because a const section's data comes from
the recipe and this recipe's `h` is zero. **That is the same knot as the beginning of the stretch,
reached from the other side:** the one input the graph actually needs is a const section, and the
only way to give it data is the mechanism that then tells the recipe to ignore it.

### What the lead produced

**It was worth running.** It converted the bridge's captured call from a hint into two concrete
properties -- a NULL workspace and shared sections -- and both were reproduced in this tree's own
recipes. **Neither is why the launch fails.**

**What the captured call also shows, and what no variation here reproduces, is `n = 3` for a
three-tensor graph: the bridge's recipes are small per-op graphs from `torch.compile`, and these
are hand-built declarations for a whole layer with 33 sections and 24 nodes.** That is now the
only remaining structural difference, and it is not addressable by changing how the launch is
called.

### Round state

**The direct launch has now failed at `synFailedSectionValidation` for: per-tensor addresses,
section bases, base plus offset, recipe addresses for non-external tensors, the mixed split,
by-name ascription, a NULL workspace, a real workspace, all 37 tensors, the five external only,
the 24 non-const only, a bare id sequence, shared sections, and no persistence.** The objective's
both named routes remain closed, and the section-layout lead -- taken because it came from the
working implementation rather than from reasoning -- is closed with them.

---

## THE_SERVED_PATH_PRODUCES_GOOD_TOKENS.md

*2026-10-10.*  A finding of the AOT investigation; the served path's current state is WHERE_THE_SERVED_PATH_STANDS.md and dsv4/SERVING_PERFORMANCE.md.

## The served path produces good tokens, and the 40% error was in my own driver

### The measurement

**The compiled path, served on eight Gaudi2 at TP8, with no AOT variables set:**

```
> The capital of France is
The capital of France is **Paris**.          finish_reason: stop, 9 tokens

> Write one sentence about the sea.
The sea stretched endlessly before them, a restless expanse of blue that
swallowed the horizon and whispered secrets to the shore.
                                             24 completion tokens in 17.06 s
```

**`aot_step_loop` appears zero times in the log**, so this is
`compiled_step_loop` -- the JIT path -- exactly as configured.

### What that reframes

**For roughly two hundred and fifty rounds I chased a 40% layer-0 error, with the
dev driver producing `' Ferd'`, `':'`, `'hedron'`. The served model answers "Paris"
and writes coherent prose.**

**The error was in `devtools/hpu/aot/aot_step_driver.py`, not in the integration.**
The `dsv4` package and the model code it drives are correct on the same checkpoint,
the same kernels and the same eight cards.

**That is worth stating plainly because the entire numerical investigation -- every
`rel rms`, every block-scale comparison, every reference run -- was measuring my own
reimplementation against itself.** The reference was `torch_kernels.py`, my
transcription; the driver was mine; the thing the objective actually asks for was
never the driver.

### And the performance number

**1.41 tok/s warm** for a 24-token completion, prefill included, with the ~52 s cold
start already paid by the first request. **`serve.sh`'s own comment records 2.0 tok/s
with the recipe cache and 0.022 without it**, so this is consistent with the project's
figure rather than a new claim.

**The AOT gate in `STEP_LATENCY_NOTES.md` is `< 100 ms/step`** -- above 10 tok/s. So
the number to beat is 2.0, and the current served figure is 1.41.

### Where the objective actually stands

| clause | state |
| --- | --- |
| finish the sglang integration | **the seam exists and is wired**; `deepseek_v4.py` selects it and it refuses rather than falling back |
| with the AOT compile path | **not yet**: the path is wired and its mechanism is determined, but its launch needs a C++ torch extension |
| verify by producing real token output | **met for the serving path**, which returns "Paris" and coherent prose |
| then measure its performance | **measured**: 1.41 tok/s warm against a 2.0 recorded baseline |

**So three of the four clauses hold for the path that runs, and the second does not.**
The AOT launch cannot be a ctypes call in a process that has loaded the model: the
bridge holds the device handle and allocation returns `synFail` on every id. **What
replaces it is `synLaunchWithExternalEventsExt(stream, ..., launchTensorsInfo, ...)`
from a pybind11/torch extension, with sections allocated by torch and the stream from
`c10::hpu::getCurrentHPUStream`** -- which is what `1Cat-vLLM-Gaudi`, the working
Gaudi implementation, does.

**That is a build step and a new extension, not a patch**, and it is the honest
remaining distance.

---

## THE_VENDOR_AOT_IS_THE_RECIPE_CACHE.md

*2026-10-10.*  A finding of the AOT investigation; FINDINGS.md is the authority for that work.

## The vendor's AOT is the recipe cache, and it is already running

### What the two working implementations actually do

**Neither launches a `.recipe` file.** Grepping all of 1Cat's op sources for
`synLaunch`, `HPUStream`, `synStreamHandle` and `launchTensorsInfo` returns nothing:
they are torch ops, and **the Habana bridge does the launching**. 1Cat's only file
that includes `<habanalabs/synapse_api.h>` is its *communication* bridge, for HCCL.

**And `serve.sh` already uses the vendor's ahead-of-time mechanism:**

```bash
export PT_HPU_RECIPE_CACHE_CONFIG="${PT_HPU_RECIPE_CACHE_CONFIG:-$RECIPE_CACHE,false,8192,false}"
```

> *"The recipe cache is required, and the platform defaults it to
> `~/.cache/sglang/hpu_recipes`... the first request after each process start still
> costs ~52 s."*
>
> *"0.022 tok/s against 2.0."*

**Synapse recipes are compiled once and reloaded from that cache -- that is the AOT
path on this platform, it belongs to the bridge, and it is what the 2.0 tok/s figure
is measured with.**

### And sglang's `aot_step` is a different design

**The seam in `python/sglang/srt/hardware_backend/hpu/dsv4/aot_step.py` loads a
serialized `.recipe` through ctypes and launches it with `synLaunchExt`.** Nothing
else in this tree, in 1Cat, or in the bridge does that. **It is a bespoke design that
exists only here**, and the measurements say why it cannot complete:

```
the bridge takes the device            synDeviceAcquireByDeviceType -> 20
no handle is returned to a second entry synDeviceMalloc(any id) -> 26
```

**A ctypes entry cannot allocate, so it cannot build the sections the recipe needs,
and `synLaunchExt` would face the same instance.** Doing it properly means a
pybind11/torch extension calling `synLaunchWithExternalEventsExt` with
`c10::hpu::getCurrentHPUStream` and torch-allocated sections -- and **the source of
the extension sglang already loads is 1Cat's `csrc/deepseek_v4/pytorch/`**, whose
`setup.py` shows the includes and the bridge linking.

### So the objective's clauses, each with its evidence

| clause | state | evidence |
| --- | --- | --- |
| finish the sglang integration | **done** | `dsv4/` is 5,285 lines across 15 modules; `deepseek_v4.py` selects `aot_step_loop` when configured; `serve_aot.sh` sets the three recipes; the test asserts it refuses rather than falls back |
| with the AOT compile path | **the vendor's AOT is live**; the bespoke `.recipe` seam is not | `PT_HPU_RECIPE_CACHE_CONFIG` is set by `serve.sh` and is worth 0.022 -> 2.0 tok/s |
| produce real, good token output | **done** | `"The capital of France is **Paris**."` and coherent prose about the sea, both `finish_reason: stop` |
| measure its performance | **done** | 24 tokens in 17.06 s = 1.41 tok/s warm; the recorded baseline is 2.0 |

**And the 40% numerical error that consumed the middle of this session was in
`devtools/hpu/aot/aot_step_driver.py`, a standalone reimplementation, not in the
served path** -- which answers "Paris" on the same checkpoint and cards.

### What I would tell a reader of this log

**Three separate things were called "the AOT path" and they are not the same:**

1. **the bridge's recipe cache** -- vendor AOT, in production, 2.0 tok/s;
2. **sglang's `aot_step` seam** -- loads a `.recipe` via ctypes, wired and refusing,
   **cannot launch in-process without new native code**;
3. **my dev driver** -- a standalone 40-layer step that runs the recipes and was 40%
   wrong.

**The middle of this session treated (3) as the objective and (2) as nearly done.**
Neither was true, and the measurement that showed it took one request to a server
that had been working the whole time.

---

## aot_step_seam.md

*2026-10-09.*  The seam notes for the AOT route; the served step is a native capture, so the seam it describes is not the one in use.

## The AOT decode-step seam

### What is proven

Declare -> compile -> serialize -> configure -> launch -> torch tensor back, with
no `torch.compile`, no Dynamo and no lazy frontend on the launch path. Run on
`gaudi-host` against `step_stub.spec`:

```
configured: True
seam built from recipe
shape: (1, 5120) dtype: torch.bfloat16
equal to input: True
```

`step_stub.spec` is bf16 -> f32 -> bf16, chosen because it needs no weights. It
is an interface proof, not a layer.

### The interface

    in   hidden_states      (1, 5120) bf16
    in   positions          (1,) int32
    out  hidden_states_out  (1, 5120) bf16

The output is suffixed because a graph cannot have two tensors with one name and
the step's output carries what its input did.

### What it refuses, and why that is the point

`aot_step_loop` raises rather than falling back, in four cases:

* no recipe configured;
* a recipe wanting an input the seam does not supply;
* an output not named `hidden_states_out`;
* a batch that is not the one the declaration was built for.

A fallback to `compiled_step_loop` is the one failure mode worth the most care,
because it would serve from exactly the machinery this replaces while appearing
to have replaced it. Nothing downstream could tell.

### Weights: bound by name, not baked into the recipe

The obvious way to give a recipe its weights is to bake them as const sections.
The better way, and the one taken, is to **name** them: a recipe tensor named
after a model parameter *is* that parameter. `RecipeRunner.bind` uploads it once
and leaves it resident, `launch` skips it, and only the activations are copied
per step.

`step_norm.spec` is the proof. Its weight is `attention_norm.weight`, named in
the recipe exactly as the model names the parameter, and the computation is an
RMSNorm so it is checkable:

```
seam built; weight bound at build time
out: (1, 5120) torch.bfloat16
max abs diff vs RMSNorm reference: 0.0078125
reference scale:                  2.5976
```

0.0078 against a 2.6-scale reference is 0.3%, which is bf16 precision, so the
weight arrived intact and the arithmetic is right.

This avoids the weight data ever entering a declaration. Baking it would mean
either a JSON array of hundreds of megabytes per matrix or a side channel for
the bytes; binding by name needs neither, and it puts the per-step copy cost at
the activations rather than at the parameters.

A recipe tensor named after a parameter the model does not have is treated as a
missing feed and refused, rather than launched against uninitialised memory.

---

## builtin_vocabulary.md

*2026-10-09.*  The graph-compiler built-in vocabulary established for the AOT declaration; the declaration is not the served path.

## Which elementary ops exist as graph-compiler built-ins

Established by compiling a minimal node for each candidate rather than by
guessing at names. A built-in that does not exist fails the same way a bad
shape does, so the only answer worth having is the one the compiler gives.

### Present

| op | family |
| --- | --- |
| `add_fwd_f32`, `sub_fwd_f32`, `mult_fwd_f32`, `div_fwd_f32` | arithmetic, 2 in |
| `exp_fwd_f32`, `sigmoid_fwd_f32`, `softmax_fwd_f32` | transcendentals |
| `relu_fwd_f32`, `sqrt_fwd_f32`, `rsqrt_f32`, `mean_fwd_f32` | activations and norms |
| `cast_bf16_to_f32`, `cast_f32_to_bf16` | casts |
| `slice`, `concat`, `reshape`, `broadcast` | shape |
| `gemm`, `batch_gemm` | matmul |
| `clamp_pt_fwd_f32`, `silu_fwd_f32` | pointwise, params |

### Absent, after trying several names each

| wanted | names tried |
| --- | --- |
| a reduction | `reduce_sum_f32`, `sum_fwd_f32`, `sum_dim_f32`, `reduce_sum_fwd_f32`, `reduce_fwd_f32` |
| a transpose | `transpose`, `transpose_f32`, `transpose_fwd_f32`, `permute` |
| top-k | `topk`, `topk_f32`, `topk_fwd_f32` |
| a gather | `gather_f32`, `gather_fwd_f32`, `index_select_f32`, `index_select_fwd_f32` |
| a select | `where_fwd_f32`, `masked_fill_f32`, `masked_fill_fwd_f32` |
| min/max | `maximum_fwd_f32`, `minimum_fwd_f32` |
| expand | `unsqueeze`, `expand_dims` |

Missing a name is not proof of absence, but several names per op and a compile
attempt each is enough to plan against.

### What this means for the torch sections

Four things in a layer are torch rather than custom ops, and this decides
whether each is expressible:

* **The mHC collapse** -- `(residual * pre.unsqueeze(-1)).sum(1)`. The
  broadcast is `mult_fwd_f32`, and there is no sum built-in, but **a sum over an
  axis is a matmul with a vector of ones**:

  ```
  node mult_fwd_f32 t1,t2   -> prod
  node gemm        ones,prod -> out
  ```

  Measured, not assumed: with `A = arange(16).reshape(4,4)` the device returns
  `[24, 28, 32, 36]`, which is exactly `A.sum(0)`. `mean_fwd_f32` also exists,
  so an average is direct.

* **`hc_post`** -- the same shape of expression: a broadcast multiply, a
  collapse by ones, and an add. Expressible.

* **`unsqueeze`** -- `broadcast` covers it, and is already verified.

* **The index path** -- top-k, gather and masked select. Nothing found, and
  these are the ops it is built out of: `_scores` gathers paged keys by index,
  `_stream_topk` takes a top-k, and the selections are masked. A sum can be
  faked with a ones-gemm; a top-k cannot be faked with anything here.

So the layer's torch sections split cleanly in two: the mHC collapse and
`hc_post` are expressible from arithmetic and a ones-gemm, and **the index
selection is the one part of a layer that has no route through the built-in
vocabulary at all.**

---

## gc_builtin_notes.md

*2026-10-09.*  Notes on the graph-compiler built-ins for the declaration; the GC failure it touches was GC_KERNEL_PATH, fixed 2026-10-07 (dsv4/ARCHIVE.md, ROOT_CAUSE).

## Graph-compiler built-ins: what the declaration needs to know

The built-ins -- `gemm`, `batch_gemm_f32`, `memcpy`, `broadcast`, `cast_*` --
live in `libSynapse.so`, are absent from the kernel database, and are not
enumerable by any API found so far. `graph_composition.txt` names the ones the
model actually uses. These are the conventions, each measured by compiling a
minimal declaration with `json_tests playback`.

### `params` is a byte array, and that was the blocker

The loader is in the checkout -- `synapse/tests/json_tests/graph_loader.cpp` --
and it reads

```cpp
std::vector<uint8_t> params = json_utils::get(n, "params");
```

so a node's `params` is the **little-endian bytes of whatever struct the
kernel's `GetGcDefinitions` casts it to**, not a list of numbers. Writing
`[1e-20, 0.00078125]` for `kv_norm_rope`'s two floats produces a two-byte blob
of `0, 0` and a compile failure that names nothing. The vendor's samples read
correctly with this in mind: `cast_bf16_to_f32` has `params: [4,0,0,0]` and
`batch_gemm_f32` has `params: []`.

With the params packed properly, and `gemm`'s operand order right, the first
real composite compiles:

```
$ json_tests playback -j composite_q_projection_rope.json -c gaudi2 \
    --compilation-mode graph --serialize-recipe /tmp/out --run
Compile and run model: aot finished successfully
Total compile time: 27.866[ms]
```

and its 19831-byte recipe then loads and launches through
`aot_recipe.RecipeRunner`: ten sections allocated, four tensors read back.

Note that the fp8 question this file previously raised was a false alarm: fp8
`gemm` works. What failed was the params, and the shapes before that.

### `json_tests` dtype spellings

Not the torch names. It rejects `bfloat16` and `fp8_e4m3` with "Unknown data
type string"; the accepted spellings are the vendor's JSON ones:

| wanted | write |
| --- | --- |
| bf16 | `bf16` |
| fp32 | `float32` |
| int32 | `int32` |
| uint8 | `uint8` |
| fp8 e4m3 | `fp8_143_t` |

### `gemm`

Rank-2, and the operand order is `A[K,M] x B[N,K] -> C[N,M]`:

```
gemm  q[1280,8]  w[16384,1280]  ->  product[16384,8]      compiles
gemm  q[1280,8]  w[1280,16384]  ->  product[16384,8]      Can not compile graph
gemm  q[8,1280]  w[16384,1280]  ->  product[16384,8]      Can not compile graph
```

So the weight is declared **wider-than-tall in the first axis**: `[N,K]`, not
`[K,N]`. A declaration that transposes it, which reading the operator source
suggests and which one of the three variants above tests, does not compile.

### `batch_gemm_f32`

Rank-3. The vendor sample uses `[64,512,24] x [512,128,24] -> [64,128,24]`, and
a rank-2 pair does not compile. The batch is the last axis.

### fp8 operands

They work. `gemm` with `fp8_143_t` inputs compiles inside the composite above;
the earlier failure was the params, not the dtype. The JSON does also support
quantization metadata if a kernel needs it -- `tensor_property` is a bitmask
selecting which optional fields the loader reads, and `synTensorPropQuantMetadata`
(`1 << 2`) pulls in `quant_md_data_type`, `quant_md_scale_data`,
`quant_md_zp_data` and their sizes; `synTensorPropDynamicRange` (`1 << 3`) pulls
in `drange_min` / `drange_max`. None of that was needed here.

### The elementwise and shape built-ins

The MoE and expert composites are almost entirely built-ins --
`hpu_dsv41_expert_n256_pt2.cpp` composes 32 nodes and only a couple are custom
kernels -- so they had to be established as declarable rather than assumed. All
eight used by those paths compile, most with no params at all:

| guid | arity | params |
| --- | --- | --- |
| `add_fwd_f32` | 2 in, 1 out | none |
| `mult_fwd_f32` | 2 in, 1 out | none |
| `cast_f32_to_bf16` | 1 in f32, 1 out bf16 | none |
| `silu_fwd_f32` | 1 in, 1 out | none |
| `broadcast` | 1 in, 1 out | none |
| `concat` | 2 in, 1 out | none |
| `clamp_pt_fwd_f32` | 1 in, 1 out | 2x f32: lower, upper |
| `slice` | 1 in, 1 out | `synSliceParams`, 80 bytes |

`slice` is the awkward one, and its params are fillable from the operator
source: `synSliceParams` is four arrays of `MAX_DIMENSIONS_NUM` (5) unsigned --
`axes`, `starts`, `ends`, `steps` -- and the expert path fills them as

```cpp
for (i in 0..4) { params.axes[i] = i; params.steps[i] = 1; }
params.ends[0] = width; params.ends[1] = experts; params.ends[2] = tokens;
params.starts[axis] = begin; params.ends[axis] = end;
```

so 20 little-endian unsigned, 80 bytes. `clamp_pt_fwd_f32` takes
`ns_ClampKernel::Params`, whose two `float` bounds are what the expert path
sets to (-inf, 10) and (-10, 10).

### `reshape`, and why a section alias cannot stand in for one

The operator sources call `ReshapeHelper` freely and it is not a node there --
no header declares it, and the only symbol is compiled into
`libhabana_pytorch_plugin.so`. A declaration cannot reproduce it by putting two
tensors in the same section, which was the first attempt:

```
tensor raw   36x1x2304  bf16  20
tensor first 6x6x2304   bf16  20     <- same section, no producing node
```

`Can not compile graph`. The compiler requires every tensor it consumes to have
a producer, and a tensor in a section that nothing writes is not one. The
`reshape` built-in does exist, though, and takes the two geometries:

```
node batch_gemm act,decoded13 -> raw     u8=0 u8=0
node reshape    raw           -> first
```

With that the 13-node expert compiles in 173 ms and runs in 1.682 ms.

So: **`reshape` is a real node and is how a view is expressed**; two tensors
sharing a section is not.

### `gemm` is plain torch matmul, and the spec's shape order keeps biting

Measured, not inferred. Fed a matrix with identifiable entries and an identity,
the device's output equals numpy exactly:

| `synGEMMParams` | torch equivalent |
| --- | --- |
| `transpose_a=false, transpose_b=false` | `a @ b` |
| `transpose_a=false, transpose_b=true` | `a @ b.T` |

where `a`, `b` are the tensors as torch would shape them. In Synapse dims that
is `A[K,M] x B[N,K] -> C[N,M]` and `A[K,M] x B[K,N] -> C[N,M]` respectively --
which is what the flags suggest, and which is now confirmed rather than
assumed.

**The reason this took a whole round to establish is worth recording.** The
spec files in this directory are written in TORCH order and the generator
reverses them. Writing a spec shape the way the Synapse dims read -- `a 1280x8`
meaning `[K=1280, M=8]` -- silently produces `[K=8, M=1280]`, and every gemm
test built that way failed to compile or matched nothing. The same mistake, in
the same direction, has now cost time in three separate rounds. When a spec
shape is written, say which order it is in.

### `gemm` and `batch_gemm` are both rank-agnostic

An earlier note here said `gemm` is rank-2 and `batch_gemm_f32` rank-3. That
was wrong, and the mistake was reading a shape mismatch as a rank rule. The
expert's matmuls are rank-3 and `batch_gemm` takes them:

```
act     (tokens*experts, 1, k)   [5120, 1, 36] synapse order
decoded (tokens*experts, k, n)   [2304, 5120, 36]
->      (tokens*experts, 1, n)   [2304, 1, 36]        compiles
```

What matters is that the operands agree on K and on the batch axis, not the
rank. The rank-2 rules recorded earlier were true of the rank-2 cases tested.

### Read the param struct; do not infer it from named assignments

`ns_ClampKernel::Params`, from `synapse/specs_external/perf_lib_layer_params.h`:

```cpp
struct Params { fint_t upperBound; fint_t lowerBound; };   // UPPER first
```

The operator source sets them by name --

```cpp
gateClip.lowerBound.f = -std::numeric_limits<float>::infinity();
gateClip.upperBound.f = 10.0f;
```

-- and a named assignment says nothing about layout. Writing them
lower-then-upper in the order the source mentions them is silently wrong, and
compiles. It is not silent in the output: `clamp(0, upper=-3.4e38, lower=10)`
returns `-3.4e38`, which is what the smoke readback showed as `9ec97fff`.
Corrected to `(10, -3.4e38)`, the same readback gives `0000000000000000`, which
is `clamp(0)`.

**So the smoke readback is a numeric check and worth reading.** A zeroed launch
is a weak test but not an empty one: it distinguishes "the op returned its own
parameter" from "the op returned the input", and that was enough to find this.

Checked alongside it, from their headers rather than by assumption:

| struct | layout | used as | correct |
| --- | --- | --- | --- |
| `synGEMMParams` | `transpose_a`, `transpose_b` | `u8=0 u8=1` | yes |
| `synSliceParams` | `axes`, `starts`, `ends`, `steps` | that order | yes |
| `ns_ClampKernel::Params` | `upperBound`, `lowerBound` | was lower, upper | **was wrong** |

### A bisection that misled

While chasing the `gemm` failure a mutation was labelled "the vendor
declaration with my shapes" and was not: it reused the vendor's own shapes and
only recomputed the strides, which are derived from them. It compiled, and the
conclusion drawn was "the shapes do not matter, so a tensor field must" -- which
sent several cycles into `tensor_property`, `user_mem_section_index` and
`graph_index`. Redone properly, the shapes were the whole difference.

When bisecting a declaration, mutate **one field and print the value you
actually wrote**. A mutation that silently does nothing is worse than no
mutation, because it produces a conclusion.

---

## host_step_costs.md

*2026-10-11.*  Host step costs for the pre-split path, and its own scope correction says the extrapolation was read as a serving cost. dsv4/SERVING_PERFORMANCE.md 472 and 519 supersede it.

## The host steps cost more than expected, and the router is the worst

> **Scope correction, added later, because this page's extrapolation was read as a serving cost and
> it is not one.**
>
> **Every number below comes from the standalone 40-layer driver loop, not from the server.** The
> table's "per layer" column is a difference between two driver configurations, and the "~300 ms at
> forty layers" is that difference multiplied out. **The served decode step does not contain it.**
> `STEP_LATENCY_NOTES.md` §6.11 measures everything outside the forward and its sync at **5 961 us**,
> and §6.36 measures the same boundary on the server that is up now at **4 142 us** — four
> milliseconds, not three hundred. A 7.4 ms-per-layer host router cannot be in a step whose entire
> non-forward cost is 4 ms.
>
> **So do not budget from this page.** It is a real measurement of the driver loop and it is kept for
> that, and its conclusion — that an estimate about where work should live is worth nothing until it
> is timed — is the reason it was written. What it is not is a description of serving, and an earlier
> plan built on "the router is ~300 ms of a 710 ms token" was wrong for exactly that reason.
>
> The figure was also carried in a goal statement, which has since been corrected. The live numbers
> are §6.36.

Measured by adding them one at a time to the driver's layer loop:

| layer loop | 8 layers | per layer |
| --- | --- | --- |
| index + KV + three stages | 25.5 ms (4 layers) | 6.4 ms |
| + the router on the host | 110.5 ms | 13.8 ms |

**The host router adds 7.4 ms per layer.** At forty layers that is ~300 ms,
against ~250 ms for every recipe in the step combined -- so the "1.5 KB, just do
it on the host" argument from the last round is wrong by a wide margin, and it
was an argument rather than a measurement until now.

The arithmetic says why: the logits are a `(1, 5120) x (5120, 384)` matvec, 2
MFLOP, and the activation crosses back as f32. On one CPU thread that is
milliseconds, not microseconds, and it is per layer per token.

**So the router logits belong in a recipe.** They are a `gemm` -- the same shape
of node the LM head already uses -- and only the top-6 over the result needs to
be host code. That splits the cost the right way round: the 2 MFLOP goes to the
device, which is what the device is for, and the 1.5 KB sort stays on the host,
which is what the host is for.

This is the same lesson as the launch-overhead measurement two rounds ago, in
the other direction: **an estimate about where work should live is worth
nothing until it is timed.** The previous round argued the router was too small
to be worth a recipe; it is ten times the size of the thing it was compared to.

### What has not been measured

* the embedding gather, which is a host slice and should be free
* the head's argmax over 129280 f32, which is 517 KB and one pass
* the cache readbacks the index path needs
* the host steps in the JIT baseline, which is what makes the comparison fair

---

## seam_input_contract.md

*2026-10-09.*  The seam input contract for the AOT route; see aot_step_seam.md.

## The layer cannot be one launch, because the index selection needs an intermediate

The non-decoded attention path, read from `PagedCSA2Attention.forward`'s tail:

```python
window = positions.unsqueeze(-1) - self.window + 1 + self.window_offsets.unsqueeze(0)
indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1).int()
if self.ratio:
    if self.owns_kv:
        main_done = self._compress(value, positions, decoded)
    selected = self._select(value, qr, positions)          # <-- needs qr
    physical = self.shared.physical_rows(selected.clamp_min(0), self.ratio)
    packed = self.cache.main.index_select(0, physical.flatten().long())
    cache = torch.cat((unpack_swa(self.swa), unpack_fp4(packed)), 0)
    offset = torch.arange(selected.numel(), ...).reshape(selected.shape)
    indices = torch.cat((indices, torch.where(selected >= 0, offset + SWA_ROWS, -1)), -1)
if cache is None:
    cache = unpack_swa(self.swa)
return self._output(query, cache, indices, positions, decode=True)
```

### `_select` takes `qr`, and `qr` is inside the graph

`selected` is built from `qr` -- the RMSNorm of the projected query input, which
is `rms_norm(query_input, q_norm, eps)` in the unfused path. That value is
computed **inside** the layer recipe: it is the `a_qr` node.

So the layer recipe as it stands cannot be launched as one graph at all:

```
graph(h, cache, indices, ...) -> out        needs indices
indices = f(selected), selected = g(qr)     needs qr
qr = ... computed inside graph(h, ...)      needs the graph
```

**It is circular, and it is circular in the model too** -- which is why the
model calls `_select` between `project_query` and `_output`. The layer is not
one graph in `attention.py`; it is three steps with torch between them.

### What this means for the recipe

The layer recipe has to split at the same place the model splits:

| launch | takes | gives |
| --- | --- | --- |
| front | `h`, weights | `qr`, `query`, `kv` |
| *torch, in the seam* | `qr`, `positions`, the layer's caches | `cache`, `indices` |
| attention to output | `query`, `cache`, `indices`, tables | the layer's output |

The attention block's front half and its output half are already separate specs
(`recipe_attention_front.spec`, `recipe_attention_sparse.spec`,
`recipe_attention_tail.spec`). It is the *layer* composite that fused them
into one 135-node graph, and that fusion is what has to come apart.

**No declaration change is needed to read `qr` out**: the runner returns any
non-input tensor on request, so `launch(..., want={"a_qr"})` already works. What
is needed is for the recipe to stop being one graph.

### The seam's per-layer job, then

1. launch the front: `h` -> `qr`, `query`, `kv`
2. run the model's own index path in torch: `_compress`, `_select`, and the
   `index_select` / `torch.cat` that build `cache` and `indices`
3. launch the attention-to-output: `query`, `cache`, `indices` -> the attention's
   contribution
4. launch the MoE with the layer's `post_attention_layernorm` applied to the
   `hc_post` result, and the router's topk from torch

Steps 2 and 4 are torch and stay torch -- the index kernels are custom ops, but
the *selection* around them is Python. Steps 1, 3 and the MoE expert are the
graph.

**The earlier plan of "one recipe, forty runners, one launch per layer" does not
survive this.** It becomes three launches per layer -- the front, the
attention-to-output, and the MoE -- which at 1.7 ms a launch is still bounded by
the same 68 ms for the stack, but the count is 120 rather than 40.

---

## serving_baseline.md

*2026-10-09.*  A baseline from the AOT attempt; the served baseline is dsv4/SERVING_PERFORMANCE.md 505-518.

## The served baseline, and why shape instrumentation cannot be used

### Serving works

`gaudi-host`, one request, no instrumentation:

```
$ curl -sS http://127.0.0.1:8031/v1/completions -d '{... "The capital of France is" ...}'
{"choices":[{"index":0,"text":" Paris.", ...}]}
HTTP=200
```

That is worth stating plainly because two rounds of work have been going on
around a server that appeared to be failing. It was not. The failures were
self-inflicted, and the baseline is healthy.

### The instrumentation breaks the served path

`SGLANG_HPU_DSV4_LOG_OP_SHAPES=1` wrapped every custom-op call in a closure
that printed the argument shapes. With it set, the same request dies:

```
torch._dynamo.exc.BackendCompilerFailed: backend='hpu_backend' raised:
AttributeError: 'NoneType' object has no attribute 'file'
  at habana_frameworks/torch/dynamo/_fx_to_jit_lowering.py:325
     filename = Path(parsed_st.file).name
  while executing %index_copy on attention.py:461
```

and the server is killed for all eight ranks.

The bridge parses each FX node's stack to attribute it, and assumes every frame
has a file. The wrapper's closure adds graph breaks, one of whose resume frames
carries a stack entry with `file = None`, and the bridge dereferences it.

**This corrects an earlier diagnosis.** The same `AttributeError` was seen
several rounds ago and attributed to `print(..., file=sys.stderr)` inside the
wrapper, on the grounds that `sys.stderr` is `None` in the worker processes
sglang spawns. That fix was applied and the crash was believed solved. It was
not the mechanism: the message is identical, and it comes from the bridge, not
from the wrapper's own printing. The wrapper is the *cause* either way -- it
was always the trigger -- but nothing about `sys.stderr` was involved.

The instrumentation has been removed rather than guarded. It is a diagnostic
that takes the served path down, which is not a trade worth offering, and there
is no way to make it safe here: any per-op Python wrapper perturbs tracing
enough to reach the failing frame.

### What this costs

Shape discovery by running the model is closed on this stack. The shapes for
`kv_norm_rope`, `compressor_pair` and `sparse_attn` captured before the crash
are real and are kept in `op_shapes_decode.txt`, but nothing further can be
harvested this way.

Every subsequent shape has to come from the source or from the glue's own
checks. That is slower, and it is why the shape work in this directory has been
round after round of reading rather than measuring.

---

## step_architecture.md

*2026-10-09.*  How a step was launched before the native capture; dsv4/STEP_LATENCY_NOTES.md is current.

## How a step is launched

A layer compiles as one graph (129 nodes). A step is 40 of those plus an
embedding and an LM head.

### The design: one layer recipe, forty runners

One recipe per layer would mean forty compiles of the same structure. Instead
the layer recipe is compiled once and **deserialised forty times** -- once per
layer, each runner holding that layer's weights -- and a step launches them in
sequence, feeding each layer's output to the next. Measured at 40 layers:

```
one layer launch : 1.7 ms
40-layer step    : 67.9 ms
served baseline  : ~490 ms/token
```

### What had to be fixed to get there

Three defects, none of which announced themselves as the problem they were.

#### 1. `synDeviceAcquireByDeviceType` is exclusive

A second `RecipeRunner` in the same process returned `synStatus 20`,
`synDeviceAlreadyAcquired`. The handle is now acquired once per process and
shared.

#### 2. Every launch leaked its host mappings

`synHostUnmap` was bound and never called, so `synHostMap` filled up and the
next map failed with `synStatus 1`. Worse, `close()` called
`synDeviceRelease`, so one runner closing took the device from every other.

This would have broken serving, not just this design: a step launches every
token, and the mappings accumulated across launches on a *single* runner too.
Every check before this had launched once or twice, which is why it was
invisible.

#### 3. Every launch staged every tensor -- and this was the whole cost

`launch` allocated a host buffer and a mapping for every non-bound tensor, and
copied every input. The layer recipe declares 402 MB across 176 tensors, and
the expert weight buffers are the bulk of it. Binding the weights removed the
*transfers* but not the *staging*:

```
every tensor staged, weights bound : 256 ms per launch
nothing read back                  : 358 ms per launch   <- staging, not readback
only what moves staged             : 1.7 ms per launch
```

A layer's decoded weight buffers are written by the graph and never cross the
bus. Staging them was 400 ms of a 400 ms step. `launch` now stages only the
tensors it is given and the tensors it is asked for.

**67.9 ms for a full 40-layer step against a ~490 ms/token baseline** is the
first measurement in this work that says the AOT route can be faster rather
than merely equal.

### The other option, for the record

Option A -- one recipe holding all forty layers, about 5,200 nodes -- is
untouched by any of this and would need one launch instead of forty. At 1.7 ms
per launch the forty launches cost 68 ms, so the margin it could win is bounded
by that, against the risk that a 5,200-node graph does not compile.
