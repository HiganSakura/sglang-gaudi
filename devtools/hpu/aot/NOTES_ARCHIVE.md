# Archive: the AOT build's findings

The AOT build (declare a step, compile it to serialized `.recipe` files, replay them) produced one note per
defect or verification, 2026-09 to 2026-10.  Its status is [STATE.md](STATE.md) and its contracts are
[index_contracts.md](index_contracts.md); the route itself was superseded for serving by the native step capture
(python/sglang/srt/hardware_backend/hpu/dsv4/).  The notes are kept verbatim so that a citation still resolves.

| document | its own title |
| --- | --- |
| AOT_CANNOT_SERVE_THE_MOE.md | Why no AOT recipe can serve this model's MoE |
| ARGYPES_AND_THE_RUNNER.md | The `argtypes` bug, and where the answer already was |
| COMPOSITION_VERIFIED.md | The composition, checked against the reference |
| CONSTANTS_WERE_THE_KILLER.md | `pa_ones` was the killer |
| CONTEXT_REACHES_THE_LOGITS.md | The context reaches the logits, and the engram is not a small term |
| DECODERS_VERIFIED.md | The decoders are bitwise identical to the fork's |
| ENGRAM_HASH_VERIFIED.md | The engram's hash state, ported and verified bitwise |
| ENGRAM_WIRED.md | The engram, wired in |
| EVERY_COMPONENT_VERIFIED.md | Every component of the model is now verified by recomputation |
| FOUR_FIXES_FROM_THE_REFERENCE.md | Four fixes from the vendor reference |
| FRAGMENTS_NOT_WORDS.md | The model predicts subword fragments, and that is a specific failure |
| GENERATION_AND_THE_REFERENCE.md | Real token generation, and what the vendor reference caught |
| HC_POST_VERIFIED.md | `hc_post` is exactly right, and layer 1 disagrees with it |
| HOW_TO_RUN_EIGHT_RANKS.md | How eight ranks would run, and what has to be reduced where |
| LAYER_39_EXPLODES.md | Layer 39 amplifies its input 8x, and layers 0-38 do not |
| NEXT_STEP_OPERATOR.md | The one remaining step, specified |
| ONE_RANK_GETS_NONE_OF_THE_MODEL.md | One rank gets none of the model's experts |
| OPERATOR_IS_GARBAGE.md | The prepared-dequant operator emits noise, measured |
| POSITION_ZERO_IS_BROKEN.md | Position zero is broken and every later position is not |
| PROMPT_AND_WHAT_IS_LEFT.md | A real prompt, and what the incoherence is not |
| REAL_GEOMETRY.md | The model's geometry, replacing the placeholders |
| REAL_TOKEN.md | A real token |
| RETRACTION.md | Retraction, and the identity |
| RETRACT_THE_OPERATOR.md | Retraction: the operator was never emitting noise |
| ROOT_CAUSE_IDENTITY.md | The complete chain: why the layer is the identity |
| RUNNING_THE_REFERENCE.md | Running the reference on a Habana host: three attempts, three different failures |
| RUNNING_THE_REFERENCE_PART_TWO.md | Running the reference, part two: the checkpoint is sharded and the file names differ |
| SHADOWED_DEFINITIONS.md | The file had two copies of its tail, and the second one was winning |
| SHARED_EXPERT_IN_STAGE3.md | The shared expert in `stage3.spec`, and the rebuild that does not yet work |
| SIXTY_FOUR_HEADS_BUILDS.md | Sixty-four heads builds |
| SLOT_IDS_FIX.md | The slot-index fix |
| STAGES_COMPUTE.md | Stages 1 and 2 compute, and the router works |
| STAGING_FIX.md | The staging fix, in the runner this time |
| STATUS_212.md | Where this stands, honestly, at round 212 |
| THE_ANSWER.md | The answer: `synMemCopyAsync` had no `argtypes` |
| THE_ATTENTION_WAS_DEAD.md | The attention was dead: the KV cache is never threaded |
| THE_CACHE_READ_IS_THE_BUG.md | The engram is not the cause: the cache read is |
| THE_CACHE_WIRING_IS_CORRECT.md | The cache wiring is correct, so the contents are not |
| THE_COMPRESSED_KV_IS_SHARED.md | The compressed KV is produced by four layers and shared by the rest |
| THE_CONFIG_IS_CONFIRMED.md | The reference printed its own `ModelArgs`, and every value matches |
| THE_DEVICE_CONTEXT_IS_CUMULATIVE.md | The device context is cumulative, so calling it twice leaves the first one in place |
| THE_DEVICE_WAS_OCCUPIED.md | The device was occupied for eleven hours, and every bisection measured that |
| THE_DRIVER_IS_ONE_RANK_OF_EIGHT.md | The driver is one rank of an eight-way model |
| THE_ENGRAM_ALREADY_EXISTED.md | The engram already existed in the fork, host-side by design |
| THE_ENGRAM_GATE_IS_IDENTICAL.md | The gate is identical, so the six-fold is in the value |
| THE_ENGRAM_IS_SIX_TIMES_TOO_LARGE.md | The growth starts at layer 1, and layer 1 is an engram layer |
| THE_ENGRAM_WORKS_AND_THE_STEP_IS_HOST_BOUND.md | The engram works, and the step is host-bound |
| THE_FP4_WEIGHTS_DID_NOT_LOAD.md | The fp4 weights did not load, and `load_state_dict` said so and continued |
| THE_HEAD_WAS_AVERAGING.md | The head was averaging the residual copies, and `bind` made the fix invisible |
| THE_HIDDEN_NORM_IS_NOT_A_HEALTH_METRIC.md | The hidden norm is not a health metric, and the shared expert was never large |
| THE_LUT_AND_THE_OPERATOR.md | The LUT, and the operator it feeds |
| THE_MHC_MIX_IS_COMPLETE.md | The mHC's mix is complete: the Sinkhorn is a node |
| THE_MODEL_IS_NOT_READING.md | The model is not reading its context |
| THE_MOE_IS_NOW_GLOBAL.md | The MoE is now the model's, and the attention is what is left |
| THE_ORACLE_METHOD.md | The oracle method, and the attention verified with it |
| THE_PIPELINED_PRE_MIX.md | The mHC mix is pipelined across layers, and the recipes are not |
| THE_PROMPT_WAS_NEVER_FORMATTED.md | The driver never gave the model a prompt |
| THE_RESIDUAL_IS_HEALTHY.md | The residual grows as it should, and jumps at the last layer |
| THE_RESIDUAL_IS_NOT_BEING_CONTROLLED.md | The attention is small, the engram is small, and the residual still explodes |
| THE_ROUTED_EXPERTS_ARE_EXACT.md | The routed experts are exact, and the shared expert I added is 2.2x too large |
| THE_ROUTE_SCALE_WAS_ONE.md | The route scale was one, and the 1.5 came from a note |
| THE_SCALE_AND_THE_ROPE.md | The attention scale, the per-layer rope, and a bit-identical output |
| THE_THIRTY_FIVE_TOKEN_PROMPT_SATURATES.md | The thirty-five-token prompt saturates and the nine-token one does not |
| THE_VENDOR_CONFIG_HAS_ROUTE_SCALE.md | The vendor's config has `route_scale: 1.5`, and the checkpoint's does not |
| THE_WHOLE_LAYER_IS_VERIFIED.md | The whole layer is verified, and my 2.2x was a stale dump |
| THE_WHOLE_MODEL_RUNS.md | The whole model runs: 64 heads and all 384 experts on one process |
| TILELANG_NEEDS_A_CUDA_GPU.md | tilelang needs a CUDA GPU, and that is not a configuration problem |
| TWO_MISSING_FFN_TERMS.md | Two components the checkpoint has and the recipes do not |
| WIDENING_TO_SIXTY_FOUR_HEADS.md | Widening the attention to 64 heads |
| ZERO_LOGITS.md | The logits are zero and the copies work |
| aot_owned_serving.md | Serving with the AOT path owning the device |
| attention_block_map.md | The attention block's decode path, op by op |
| attention_branches.md | The q path has two branches, and in this deployment only one is |
| bridge_first_progress.md | Where the path stands after the bridge fix |
| device_exclusivity.md | The AOT runner and the HPU bridge cannot share a process |
| expert_gather_too_slow.md | The per-step gather is 30x too slow, and the token is still constant |
| expert_reference_notes.md | What the expert's numeric reference establishes |
| expert_width_disagreement.md | The preprocessing and the dequant kernel disagree about w2's K axis |
| experts_are_per_step.md | The expert tensors are per-step data, not weights |
| fp4_notes.md | The fp4 weight path |
| in_process_compile_blocked.md | The in-process compile path is blocked by the shipped API surface |
| inproc_compile_progress.md | The in-process compile reaches node creation, and three API bugs are dead |
| launch_computes_nothing.md | The launch computes nothing, and two of my explanations for it were wrong |
| launch_is_dead.md | Every "it runs" since round 99 was a zero-output launch |
| layer_flow.md | What a decoder layer actually consists of |
| moe_half_correction.md | The MoE half is built on kernels the model does not call |
| real_weight_binding.md | Binding the real checkpoint: the recipes want bf16 and it stores fp8 |
| runner_is_the_bug.md | The graph computes and the runner does not -- the bug is localized |
| served_attention_branch.md | The served attention branch, from the construction that builds it |
| served_op_set.md | The ops the HPU backend actually binds |
| serving_blocker.md | The AOT runner cannot acquire a device the bridge already holds |
| step_boundary_shapes.md | The step's three boundaries, and only the middle one is between recipes |
| the_reference_exists.md | There is a reference implementation, and it uses a different id call |
| weight_naming.md | How a recipe names its weights, and what that has to reach |

---

## AOT_CANNOT_SERVE_THE_MOE.md

## Why no AOT recipe can serve this model's MoE

### The finding

**The only working MXFP4 routed-expert operator in this installation is a torch
op, and an AOT recipe is a Synapse graph.**

```
kernel_contracts.txt  "mixture_of_experts" occurrences:   0

habana_frameworks/torch/dynamo/_custom_op_meta_registrations.py:
    torch.ops.hpu.mixture_of_experts.default
    torch.ops.hpu.mixture_of_experts.fused_weights
    torch.ops.hpu.mixture_of_experts_recomp_fwd.default
```

**`hpu::mixture_of_experts.mxfp4_fused_weights` is registered to Dynamo.** It has no
entry in the glue's node contracts, which is the list of every operator a
declaration can name. **It cannot be a node in a recipe.**

The same file says it outright about the dispatch:

> `NotImplementedError: Could not run 'hpu::mixture_of_experts.mxfp4_fused_weights'`

> *"`hpu::mixture_of_experts.mxfp4_fused_weights` resolves to a Meta fake"*

**And a Meta fake is what a torch op has when it is meant to be lowered, not
launched.**

### What the graph-node operators do instead

**Both prepared-MXFP4 dequant variants that *are* graph nodes emit denormal noise
from correct input bytes:**

```
                              m_decoded13 std    first values
prepared_dequant_bf16            0.000000        -5.92e-39, -3.54e-38, ...
prepared_dequant_pipe_bf16       0.000000        -4.59e-41, -4.59e-41, ...
hand decode of the same bytes    0.021848        0.0, -0.0078125, ...
```

**`hpu/moe.py` measures the same thing and ships the prepared layout disabled:**

> *"The prepared operator is off by default. **A serve that used it is incoherent on
> this model** … **the layout itself is the trigger.**"*

### So the shape of the problem is

| | |
| --- | --- |
| the MoE that **works** | a torch op, lowered by Dynamo — **JIT** |
| the MoE that **is a graph node** | emits denormals — **broken** |
| **an AOT recipe** | a Synapse graph, can contain only graph nodes |

**There is no intersection.** An operator that can be declared and an operator that
computes correctly are, for this model's routed experts, two different operators,
and the second is not declarable.

**This is not a defect in the driver built here.** That driver does everything a
recipe-based path can do: it compiles the layer at the checkpoint's geometry, lays
the sections out at the vendor's own addresses, launches with `synLaunch` returning
0, binds the real weights, and computes — `qf_h_out - h(in)` is non-zero for every
layer. **What it cannot do is put a correctly-computing MoE into the graph, because
no such graph node exists.**

### What that means for the objective

**"Finish the sglang integration with the AOT compile path and verify it by
producing real token output"** has one clause that cannot be satisfied on this
installation as stated: **the real token requires the MoE, the MoE requires a torch
op, and a torch op is not AOT.**

**Three ways forward, and they are decisions rather than tasks:**

1. **Serve the step as AOT except the MoE** — the layer recipes stay AOT and the
   routed-expert stage is a torch op between them. The seam is already drawn:
   `aot_step.py` takes `expert_ids` and `router_weights` from the host.
2. **A vendor fix** for the prepared-MXFP4 graph kernels, which would make the
   current recipe correct as written.
3. **Accept the JIT MoE** and drop the no-JIT constraint for that one operator.

---

## ARGYPES_AND_THE_RUNNER.md

## The `argtypes` bug, and where the answer already was

### What blocked this stretch

```python
lib.synMemCopyAsync.restype = ctypes.c_int
## ... and nothing else
```

**Without `argtypes`, ctypes marshals a Python int as a 32-bit C `int`, so every
device address -- all of them Python ints, `0x10016001782c8000` and the like --
was truncated before it reached the driver.** The driver answered
`synMappingNotFound` (34). With `argtypes` set:

```
probe right after acquire: malloc 0 hostmalloc 0 copy 0 sync 0
const data copied to the device: 30987904 B in 13 sections
launch: 0
a_query  first6=[16294, 49156, 49107, 49138, 16255, 15987]   bf16, ~±1.5
a_kv     first6=[16011, 48527, 16019, 48617, 15785, 48783]   bf16, ~±0.5
```

**Sixty rounds, five dead-end routes for the const transfer, a blocked goal twice,
and a request to reset a production host -- all from a missing `argtypes` in my
own reimplementation.**

### And the sglang runner had it right the whole time

`python/sglang/srt/hardware_backend/hpu/dsv4/aot_recipe.py`, in the tree before
this stretch began:

```
line 215:  lib.synMemCopyAsync.argtypes = [...]
line 103:  _RECIPE_ATTRIBUTE_WORKSPACE_SIZE = 0
line 104:  _RECIPE_ATTRIBUTE_DEVICE_MEMORY_SIZE = 6
line 402:  synDeviceMalloc(section, size)      # per section, not page-rounded
```

**And its own docstring states the failure mode exactly:**

> *"Without that, `synMemCopyAsync` returns **success** and moves nothing, so a
> read-back holds whatever the buffer already had."*

**`inproc_compile.py` was a from-scratch reimplementation that reintroduced every
bug the real runner avoids.** The bugs were not in the problem; they were in the
copy of the solution I wrote instead of reading.

### Where the real path stands

```
loaded 11 runners in 2.3 s
bound layer 0 from DeepSeek-V4.1-Flash
bound the head: ['flat', 'normed', 'logits']
prepared experts for 2 layers
embedding table: (129280, 5120) torch.bfloat16
2-layer step: 561.0 ms
  logits: 129280 values, std 0.0000, min 0.0000 max 0.0000
  **the head is emitting a constant -- the path above it is dead**
one token in 583.4 ms -> id 0 (in range)
```

**The stack loads, binds real weights and completes a step in 583 ms.** An exactly
zero 129280-vector is not a wrong answer, it is absent data -- and per the
runner's own docstring that is what a copy which "moves nothing" looks like.

**So the next question is narrow and already framed by the file**: the recipes in
`/home/user/aot_recipes/` are the zero-weight builds (77 KB where the real
stage1 is 31 MB), the driver `bind`s weights at runtime, and the binding is not
arriving at the kernels. That is one seam, and the runner's docstring names the
mechanism.

---

## COMPOSITION_VERIFIED.md

## The composition, checked against the reference

### The attention's forward, node for node

```python
qr = self.q_norm(self.wq_a(x))
q  = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
apply_rotary_emb(q[..., -rd:], freqs_cis)              # rope on q's rope tail

kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
if self.compress_ratio:
    compress_kv, compress_idxs = self._compress_kv(...)
    kv = torch.cat([kv, compress_kv], dim=1)
    topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
apply_rotary_emb(o[..., -rd:], freqs_cis, True)        # INVERSE rope on the output

o = o.view(bsz, seqlen, self.n_local_groups, -1)
wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
o = torch.einsum("bsgd,grd->bsgr", o, wo_a)            # grouped, block-diagonal
x = self.wo_b(o.flatten(2))
```

**Every one of those is a node in stages 1 and 2**: `q_norm`, `wq_a`, `wq_b`, the
tail rope, `kv_norm`+`wkv`, the tail rope on the cache, `sparse_attn` with
`attn_sink`, the **inverse** rope, the grouped `wo_a` einsum, `wo_b`. **The
composition matches.**

### The softmax scale, resolved

`softmax_scale` is `head_dim**-0.5` = `512**-0.5` in the reference, and it is a
**template parameter** of `sparse_attn`: `sparse_attn_kernel(q.size(2), d,
softmax_scale)`, baked at compile time. The Gaudi graph node takes it as a tensor,
and **measured, that tensor is clamped at 1.0** -- sweeping it from 0.001 to 1.0
leaves the output identical.

**So the scale goes on the query and the node is passed 1.0**, which is what the
driver does. **And with a live attention the scale now visibly matters:**

```
qscale=0.044194  top5 [15.8388, 14.1902, 13.6607, 13.498,  13.4639]
qscale=1.0       top5 [13.9681, 13.2989, 12.9273, 12.6989, 12.6617]
```

**The earlier "no effect" was entirely the dead attention.** Round 185's inference
was right and its evidence was vacuous; this round's evidence is not.

### The window indices

```python
## reference, decode
oldest = start_pos % window_size + 1
idxs = torch.cat([torch.arange(oldest, window_size), torch.arange(oldest)])
```

**A rotated ring, oldest first. The driver computes the causal form instead:**
`(position - WINDOW + 1 + offsets) % SWA_ROWS`, `-1` before the sequence began.

**They differ in order and agree in membership**, and the reference says the order
does not matter:

> *"Order within a row does not matter to `sparse_attn`, which handles every slot
> independently."*

**So this is not a defect.** It would have been worth checking; it is checked.

### What is verified, and what is left

**Verified two-sided** (against the fork or the reference, not against my
expectations): the decoders, bitwise; the rope table's construction; the routing's
score function, normalisation and scale; the mHC delay; the attention's composition;
the window indices' membership.

**Left:** the compressed half of `cache` past position 256; the engram at layers 1 and
14; and the fact that **none of this has yet been shown to produce the model's text.**

**The composition is no longer the suspect. What has never been exercised is
anything past the first 256 positions, and the engram at all** -- and a model whose
attention sees only a sliding window and whose two engram layers are missing is a
model that can produce fluent fragments without producing the right ones.

### And a false alarm removed: the "diverging gates" were the trace's dtype

```
[ 2] pf_post   (4,)   nonzero 4/4    std 0.26917
[ 3] pf_post   (4,)   nonzero 4/4    std 0.32871
[ 2] pf_comb   (16,)  nonzero 16/16  std 0.41146
[ 3] pf_comb   (16,)  nonzero 16/16  std 0.40481
```

**`pf_post` is `2 * sigmoid(...)` and bounded by 2; it is 0.27 and 0.33. `pf_comb`
is a 4x4 doubly-stochastic matrix, entries around 0.25, and its standard deviation is
0.41.**

**Two rounds ago this same trace printed `pf_post std 850360139776` and `pf_comb std
1.398e22`, and I recorded them as "the mHC gates in stage2 are diverging".** They were
not. `pf_post` is declared `1x4 f32` and I read its sixteen bytes as *eight bf16
halves*.

**This is the third time in this session that a trace of mine has reported the state
of my instrument instead of the state of the machine:**

| | what I concluded | what was true |
| --- | --- | --- |
| `m_decoded13` read as f32 | "the vendor kernel emits denormal noise" | it was bf16; the kernel was fine |
| `s13` bound as raw E8M0 bytes | "the scales are zero" | half the right length; `_prepare_s16` converts them |
| `pf_post` read as bf16 | "the mHC gates are diverging" | f32 in [0,2] |

**Each one was a *reading*, and each one looked like a finding.** The dtype of a
tensor is not visible in its byte count, and every one of these had a byte count that
was correct for the wrong interpretation.

**The declaration has the answer, and in all three cases it was one `grep` away.**

---

## CONSTANTS_WERE_THE_KILLER.md

## `pa_ones` was the killer

### The measurement

```
stage1 alone, driver's bindings (constants left at zero):
  a_query nonzero 0/4096      n1 nonzero 0/5120

+ pa_ones = 1.0:
  a_query nonzero 3584/4096   n1 nonzero 5120/5120

+ native_table:
  a_query nonzero 4096/4096   n1 nonzero 5120/5120
```

**One 8-byte constant, left at zero, made an entire stage produce zeros.** And the
failure was invisible from every direction: the recipe loaded, the weights bound,
every tensor had its declared length, the launch returned 0, and the read-back
worked. Only the non-zero count said anything.

### Why, and why it is easy to miss

`pa_ones` is an **input tensor** of the recipe -- the ones vector its `batch_gemm`
uses to sum over the mHC copies axis -- and **the checkpoint has no such weight**,
so the driver's per-tensor weight loop skipped it. It stayed at whatever the
section allocation held: zero. A zero ones vector collapses the stream to zero,
and every stage above reports a correct length full of zeros.

**A `std` of 0.0000 is a true statement about data that never arrived.**

### Every constant the recipes take and nothing supplies

| recipe | constants |
| --- | --- |
| `recipe_lm_head` | `ones` |
| `stage1` | `native_table`, `pa_ones` |
| `stage2` | `scale`, `rope_table`, `pf_ones` |
| `stage3` | `m_lut` |

`bind_constants` now supplies them at load. **The ones are ones; the tables and
`scale` are placeholders so a stage runs rather than multiplying by zero, and the
rotary tables in particular are geometry the checkpoint's rope configuration
should provide.**

### What it moved

```
h(in)      nonzero 20480/20480  std 0.24511
a_query    nonzero 4096/4096    std 0.93902     <- stage1 now computes
n2         nonzero 0/5120       std 0.00000
router_logits 0/384
qf_h_out   nonzero 0/20480
logits: 129280 values, std 0.0000
```

**Stage1 computes at last.** Stage2 does not, and the unbound-input list says why
before any guessing is needed:

```
stage2: UNBOUND ['query','cache','indices','scale','positions',
                 'rope_table','h','pa_post','pa_comb','pf_ones']
```

**`pa_post` and `pa_comb` are stage1's own outputs.** Stage2 takes them as inputs
and the driver passes only `query`, `positions` and `indices`. That is the next
seam, and it is a wiring change in `run_layer`, not a mystery.

---

## CONTEXT_REACHES_THE_LOGITS.md

## The context reaches the logits, and the engram is not a small term

### The model is not context-blind

**Two rounds ago a semantic probe showed `2 + 2 =` -> `'提到'` and I concluded the
model was not reading its prompt.** That conclusion was too strong. The test that
separates "cannot see context" from "sees it and is numerically wrong" is to hold the
last token fixed and vary the prefix:

```
The capital of France is   top5 [104030, 93024, 41099, 66730, 58869]
The capital of Japan is    top5 [  5298, 35682, 22809, 33138, 74426]
aaaaaaaaaaaaaaaaaaaa is    top5 [ 87701, 12458, 70386, 85561, 62302]
```

**Same final token, three disjoint candidate sets.** The attention carries the prefix
into the logits. **Whatever is wrong is numerical, not structural** -- the information
path exists and is being used.

### The magnitudes, which point at the engram

```
embed.weight        (129280, 5120) bf16   rms 0.118
norm.weight            (5120,)     bf16   rms 0.272
head.weight         (129280, 5120) bf16   rms 0.160

engram.wkv.weight    (25600, 6144) fp8    rms 63.9   (fp8, so pre-dequant)
engram.embed.weight  (3.84e8,  256) fp8
engram.q_weight          (4, 5120) bf16
engram.k_weight          (4, 5120) bf16
```

**`25600 = (hc_mult + 1) * 5120`** -- the engram's `wkv` splits into
`key [hc_mult * dim]` and `value [dim]`, exactly as `Engram.forward` says.

**And the residual stream measures RMS 0.118 at layer 0** -- which matches
`embed.weight`'s own 0.118, so the embedding is right -- **growing only to ~0.24 by
layer 8.**

**The engram adds `gate * value` to that**, where `value` is a full `dim`-wide vector
from a learned projection and `gate = sigmoid(...)` is in `(0, 1)` and typically not
near zero. **A term of that size against a residual of 0.13 is not a correction; it
can dominate.**

**So the engram being absent is a strong candidate for the whole failure** -- much
stronger than "an additive term at 2 of 40 layers" sounded when I first wrote it down.
It is not 2 layers' worth of small perturbation; it is a missing term that may be
larger than everything else in those layers.

### The layer-norm trace, which I had to fix twice

**First version measured `a_query` and called it the hidden state** -- a different
tensor with a different width, so the ratios were meaningless. **The trace now
measures `hidden` into and out of each stage**, which is what the numbers above come
from.

**That is the fifth time in this session that a diagnostic of mine reported on the
diagnostic.** The others: `m_decoded13` as f32, `s13` as raw bytes, `pf_post` as bf16,
and the rope table's `first3` read as if linear values were cosines.

### What is left

**One component, with a definition and a size:** the n-gram hash state (24 hash
columns = 3 n-gram sizes x 8 heads), the compressed-vocab table (3.84e8 rows x 256),
the fp8 dequantisation, and a `[6144 -> 25600]` projection -- at layers 1 and 14.
**Every byte-level piece it needs has already been verified bitwise against the fork.**

---

## DECODERS_VERIFIED.md

## The decoders are bitwise identical to the fork's

**The first check in this stretch that compares against something rather than
against my expectations.** The fork's `math.py` has torch implementations of every
byte-level decoder this driver needs; the driver has numpy ones written from reading
them. Both were run on the same bytes:

```
                          fork std        mine std        bitwise
unpack_swa  (8x528 u8)    10.435738       10.434464       identical
unpack_fp4  (16x288 u8) 1042.425049     1042.361328       identical
```

**Including the bf16 rounding**, which is the part most likely to differ: numpy has
no bfloat16, so `bf16_bytes` does round-to-nearest-even by hand.

### Why this matters more than the other checks

**Every other fix in this stretch was validated by *moving the output*.** That is a
one-sided test: it proves an input is connected, and says nothing about whether the
arithmetic is right. `qf_h_out - h(in) != 0` is satisfied by any wrong answer.

**This one is two-sided.** The fork is the implementation the model is served with,
and the bytes agree exactly.

### The four vacuous tests, and the pattern

**Four times now a test of mine has returned a result that could not have been
otherwise.** The last two were in this round:

* `packed = torch.randint(0, 256, ...)` -- random E4M3 bytes hit `0x7F` and `0xFF`,
  the NaN codes, so **every** implementation returns `nan`, `std` is `nan`, and
  `nan == nan` is false but the *comparison* proves nothing either way;
* the same again for the scale band, where I sampled `120..135` and **127 is
  `0x7F`** -- the NaN pattern -- so the fp4 check was comparing NaNs.

Earlier in the session: a scale probe with every input zero, and a second with every
input the same constant. **Both printed five identical rows and both were read as
evidence.**

**The rule they all violate: a test must be able to fail.** Before reading a result,
ask what output would indicate the opposite, and if there is none, the test is
measuring itself.

### What is now verified, and what is not

| | |
| --- | --- |
| the decoders | **bitwise identical to the fork** |
| the rope table | matches `rotary_table`'s construction, transposed as the kernel's contract requires |
| the routing | `sqrtsoftplus`, normalised, `route_scale` 1.0 -- from the reference |
| the mHC | the delayed `pre_mix`, rebuilt and verified non-zero |
| the attention | computes, `b_attn_out` std 1.29 where it was 0 |
| **the model's output** | **still not the model's** |

**The gap is no longer in the byte-level pieces. It is in whether the graph's
*composition* -- which tensor feeds which, in what order, with what seam -- matches
the model's**, and that is the thing no decoder check can establish.

---

## ENGRAM_HASH_VERIFIED.md

## The engram's hash state, ported and verified bitwise

### What the engram is, exactly

**It is not a correction; it can dominate.**

```python
## model.py, Transformer.forward
pre_mix = make_identity_pre_mix(h, self.hc_mult)
for i, layer in enumerate(self.layers):
    if layer.engram is not None:
        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)
    h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
```

**It is applied *before* the layer, to the whole `[., ., hc_mult, dim]` residual** --
at layers 1 and 14, indexed by `layer_hash_index = layer_ids.index(layer_id)`.

```python
## Engram.forward
kv = self.wkv(self.embed(hash_ids).flatten(-2))
key, value = kv.split([hc_mult * dim, dim], dim=-1)
weight = q_weight * k_weight
rstd = rsqrt(h.square().mean(-1) + eps) * rsqrt(key.square().mean(-1) + eps)
dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
gate = sigmoid(copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
return h + gate.unsqueeze(-1) * value.unsqueeze(-2)
```

and the checkpoint agrees on the shape: `engram.wkv.weight` is `(25600, 6144)` =
`((hc_mult + 1) * 5120, 24 * 256)`, with 24 hash columns = 3 n-gram sizes x 8 heads.

**The residual stream measures RMS 0.118.** `value` is a full `dim`-wide projection
and `gate` is a sigmoid in `(0, 1)`, so the added term is the same order as the whole
residual. **A missing engram is not 2 layers of small perturbation.**

### The hash state, verified against the reference

`engram.py` imports only `torch`, `numpy`, `sympy` and `tokenizers` -- **no
tilelang**, so the reference's `NgramHashState` runs on the host. That makes it an
oracle rather than a description. It was run, and its output compared id for id:

```
compressed vocab 99092 (reference asserts 99092)
primes[0][0][:3] [16000057, 16000079, 16000081]
multipliers
[[76632096046245  4839876093313 35959672319349 73987337458391]
 [67716810739261 51510806800915 30921347202721 82619226485591]]
my hash ids shape (5, 2, 24)
BITWISE IDENTICAL: True
```

**All 240 ids of a 5-token prompt across both layers agree.**

### The one thing that was wrong, and why the oracle was necessary

**`compute_hash_multipliers` is called with the COMPRESSED vocab size, not
`engram_vocab_size`:**

```python
token_map, vocab_size = build_compressed_token_map(tokenizer)   # 99092
assert vocab_size == args.engram_compressed_vocab_size
multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
```

so the bound is `(max_long // 99092) // 2`, **not** `(max_long // 16000000) // 2`.
I passed the config's `engram_vocab_size` and got multipliers about 160x too small --
**and every hash id wrong.**

**The docstring says why this matters**: *"the size matters beyond bounds checking,
because every hash multiplier is derived from it."* **I read that sentence, used the
wrong number anyway, and the only reason it cost one round instead of several is that
the reference could be executed.**

**No amount of reading `engram.py` would have found this** -- both numbers are
plausible, both are in the config, and the parameter is named `vocab_size`.

### What is left of the engram

**The table lookup and the projection**, both of which need the 98 GB fp8 row table
(`engram.embed.weight`, 3.84e8 x 256) read by row, then a `[6144 -> 25600]` gemm and
the gate above. **The hash ids -- the part with the algorithm in it -- are done.**

---

## ENGRAM_WIRED.md

## The engram, wired in

### What was built

**Using the fork's arithmetic and its own loading contract, not a reimplementation.**

`engram_step.py` holds one engram layer, reading from the checkpoint:

* `EngramLayer.lookup` -- the rows a step needs, dequantised. The embedding's scale
  is **per row per 32 values**, `(rows, dim // 32)`, which is
  `ParallelEngramEmbedding`'s layout and differs from `Linear`'s;
* `EngramLayer.wkv` -- `[6144 -> 25600]`, the weight fp8 with a **per-32x32 block**
  scale, `((out + 31) // 32, (in + 31) // 32)`, which is `Linear`'s;
* `engram_gate` -- transcribed from `layers/engram.py`, which is pure torch and falls
  back off the fused path when `_cuda_kernels` is false.

and `_engram_apply` in the driver calls them before `run_layer` at layers 1 and 14.

**The table is read by row rather than materialised.** It is 3.84e8 x 256 bytes per
layer -- 98 GB, 196 GB for both -- and a step looks up 24 rows of 256 bytes. **This
is what the fork's `emb` parameter is for**: *"a decode step computes it outside the
captured layer loop and passes it in here."*

### Two bugs found on the way, both in wiring rather than arithmetic

**1. The hash cache has to hold every token, not just the engram layers'.**
`NgramHashState` carries `max_ngram_size` look-backs, so a position's hash depends on
its predecessors. Calling it per token *only* at layers 1 and 14 would leave the
cache without the rest of the sequence. **The reference calls
`engram_hash(input_ids, start_pos)` once with the entire chunk**, and the driver now
computes all ids up front and indexes them per position.

**2. A 32x32 block scale covers 32 weight rows, so it must be repeated, not
broadcast.** `Linear` builds the scale as `((out + 31) // 32, (in + 31) // 32)`;
treating each scale row as one weight row's gives a shape error, which is how this
surfaced -- `cannot reshape array of size 12288 into shape (2048, 192, 1)`.

### And the output is still not the model's

```
engram: 2 layers open (1, 14), hash state built, 24 columns
top5 ' Fund' 12.81  ' Irving' 12.16  ' Tiny' 12.06  ' kos' 12.05  ' zero' 11.89
text ' Fund重叠 prost人心burn重叠'
```

**It runs, it changes the output, and the text is still wrong.** `--no-engram` exists
so the two can be compared.

### What is verified about it, and what is not

| | |
| --- | --- |
| the hash ids | **bitwise identical to the reference and to the fork** |
| the e4m3 / e8m0 codebooks | **bitwise identical to the fork's decoders** |
| the embedding's scale layout | matches `ParallelEngramEmbedding`'s shape |
| the gemm's block-scale layout | matches `Linear`'s declaration |
| `engram_gate` | transcribed from the fork, and pure torch |
| **the engram's output value** | **not compared against anything** |

**The activation quantisation before `wkv` is not reproduced.** `linear()` calls
`act_quant(x, 32, "ue8m0", ...)` before the gemm; this dequantises the weight and
multiplies in bf16. **That is a deliberate, documented difference and not an
oversight** -- but it is also the one place where the engram's numbers are known to
differ from the reference's by construction rather than by accident.

---

## EVERY_COMPONENT_VERIFIED.md

## Every component of the model is now verified by recomputation

### The head, which was the last unverified piece

```
head ones (the mix) [0.0143, 0.0449, 0.0522, 0.9531]
|hidden| rms 12.507988   |collapsed| rms 3.931240
norm_w rms 0.271812      |normed| rms 0.187945
ref logits rms 3.021592  max 14.047202
got logits rms 3.018315  max 14.032931
argmax ref 334  got 334
max|ref - got| 0.029673
```

**`collapsed = sum_c ones[c] * hidden[c]`, then `x * rsqrt(mean(x^2) + 1e-20) *
norm_w`, then `@ head.T`** -- recomputed from the recipe's own `hidden` and `ones`, in
torch, and it agrees to 1% with the same argmax.

### The full table

| component | how it was checked | result |
| --- | --- | --- |
| e4m3 / e8m0 / e2m1 codebooks | against the fork's decoders | bitwise |
| `unpack_swa`, `unpack_fp4` | against the fork's | bitwise |
| the rope table | the node's contract and the `cos(0) = 1.0` signature | exact |
| `sparse_attn` | recomputed from the recipe's `q`, `cache`, `indices`, sink | `0.251898` on values to 3 |
| `hc_post` | the fork's formula on the recipe's own inputs | exact at layer 0 |
| the routed experts | recomputed from the recipe's `m_decoded13`/`m_decoded2` | `0.35530` vs `0.355034` |
| the shared expert | recomputed from the checkpoint | ratio `0.99944` |
| the collapse, norm and head | recomputed from the recipe's `hidden` and `ones` | `0.029673`, same argmax |
| the engram's hash | the reference's `NgramHashState` and the fork's `compute_engram_hash_ids` | bitwise |
| the router's selection | the reference's `Gate.forward`, bias included | wired |

### And the output is still wrong

```
'The capital of France is' -> top5 ',':13.29  '.':11.33  ';':10.94  '?':10.69  '\n':10.58
```

**Every piece of the model computes what it should, and the answer is punctuation.**

**That is now a statement with a great deal behind it.** The rope is the right shape, the
attention is the right numbers, the routing picks the model's experts, the experts are
exact, the shared expert is exact, the mHC mixes match the fork, the engram's hash is
identical to two independent implementations, and the head is right to 1%. **The remaining
candidates have shrunk to the input and to the way the forty layers are threaded** -- and
the threading has been checked against the reference's own loop.

### One thing the oracle reports that is worth keeping

**The head's mix is `[0.0143, 0.0449, 0.0522, 0.9531]`.** The final collapse is dominated
by the fourth copy. `make_identity_pre_mix` seeds layer 0 with a one-hot on copy 0, and by
layer 39 the stream has moved essentially entirely into copy 3 -- **which is the mHC doing
what it is for, and also means that three quarters of the residual tensor is nearly
unused at the end.**

### Next, and it is a short list

**`h = embed(input_ids)` is the only line left that has never been compared with
anything.** It is a row gather, so the check is trivial -- `embed.weight[token]` against
what `embedding_row` hands the first layer -- **which makes it the cheapest remaining
test and the only one whose result is not already known.**

---

## FOUR_FIXES_FROM_THE_REFERENCE.md

## Four fixes from the vendor reference

**`~/src/deepseek-v41-reference` is the vendor's mirror of this model's own
distribution.** `PROVENANCE.md`: *"the reference used to port / validate the vLLM
`deepseek_v41` implementation and the Gaudi/HPU backend."* Reading `inference/model.py`
produced four corrections, three of which I could not have guessed and one of which
had been hiding a bug I had already found.

### 1. YaRN is a ramp, not a division

```python
def corrected_dim(rotations):
    return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
low, high = floor(corrected_dim(beta_fast)), ceil(corrected_dim(beta_slow))
ramp   = ((arange(dim // 2) - low) / max(high - low, 1e-3)).clamp(0, 1)
freqs  = freqs / factor * (1 - (1 - ramp)) + freqs * (1 - ramp)
```

Dimensions whose wavelength already fits the 65536-token training context keep
their frequency; only those beyond it divide by `factor`; the band between fades.
**I had divided every frequency by 16**, guessed from a `rope_scaling` dict that
says `factor: 16` and not what the factor applies to.

### 2. The driver only ever ran position 0

```python
token = one_step(runners, args.layers, args.generate, table, 0)
```

**Fix 1 changed no output at all** -- `id 46497` before and after -- and that is why:
at position 0 the angle is zero and the rotation is the identity whatever the table
holds. **The KV cache, the sliding window and the rope were all unread.** It is now
a loop over positions.

### 3. The score function is `sqrtsoftplus`

```python
score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
scores = softplus(scores).sqrt()
```

**Not raw logits, and not sigmoid.** The default is the least obvious of the three,
and the checkpoint config does not override it.

### 4. The top-k weights are normalised

```python
if self.norm_topk_prob and self.topk > 1:
    weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
weights *= self.route_scale
```

`norm_topk_prob` is True, and `route_scale` is **1.0** -- not the
`routed_scaling_factor: 1.5` the checkpoint config also carries, which is what I had
been applying. And the reference is explicit that the `noaux_tc` bias *"picks experts
but does not scale them: weights come from the raw scores."*

### What each did

```
before any of it        ids [44624, 18930, 45900, 69832, ...]  'rott336anca supperagy/ft在空中'
+ sqrtsoftplus, norm    ids [120183, 113956, 13925, 44122, ...] ' Willem RU spinhouses vod祭199調整'
```

**"Willem" is a word.** The output is not yet coherent, so this is progress rather
than arrival -- but the direction is now set by a reference rather than by my guesses
about what the numbers should be.

### The method point

**Three of these four are things I had already decided.** I built a rope table from
the `rope_scaling` dict, applied `routed_scaling_factor` because the config named it,
and treated the router's logits as its scores because that is what a router emits.

**All three were plausible, all three were wrong, and the reference was sitting in
`~/src` the whole time** -- put there, by its own provenance note, precisely to settle
questions of that kind. **The one thing I got right by measurement was the slot ids,
and the one thing that *looked* like a vendor defect was my own f32-of-bf16 read.**

---

## FRAGMENTS_NOT_WORDS.md

## The model predicts subword fragments, and that is a specific failure

### The measurement

Three prompts that need no context at all -- one token, where the "continuation" is
whatever the model's prior says:

```
'The'         -> ' cuid'  '要我'  ' cub'  '口头'  'ks'
'Paris'       -> 'embl'  ' foster'  ' Compet'  'chl'  '知晓'
'The capital' -> ' Goff'  'erate'  ' wires'  'aras'  ' relation'
```

**Every one is a fragment.** `'cuid'`, `'cub'`, `'embl'`, `'chl'`, `'erate'`, `' Goff'`,
`' Compet'` -- pieces of words, never words. A language model that has read a corpus
predicts `' The'`, `' is'`, `' city'`; **a model whose logits are a slightly wrong
transform of the right ones predicts the neighbours of those**, and the neighbours of
a word in a BPE vocabulary are its fragments.

**And `'aras'` recurs** across two unrelated prompts, which is an attractor rather
than a prediction.

### What this rules in and out

**It is not an embedding problem** -- `'The'` and `'Paris'` produce different
distributions, so the token is reaching the residual. **It is not a context
problem** -- these prompts have one token. **It is not a flat-distribution problem**
-- the head now reaches 25.44 on the five-token prompt.

**It is the transform between the final residual and the logits, or the residual
itself being systematically off.** The candidates that remain, in order of how much
has actually been checked:

| | checked? |
| --- | --- |
| the rope table's layout | yes -- contract and the `cos0..1` signature |
| the head's collapse | yes -- and it was wrong, now fixed |
| the routers, the gates' ranges, the mHC delay | yes, by measurement |
| the norm weights | **yes -- and they are genuinely small** |
| **`hc_post`'s `comb` and `post`** | **no** |
| **the MoE's expert weights** | **partly -- the decode is verified, the gather is not** |

### The norm weights, and why they are not the bug

```
norm.weight                 rms 0.2718   min -0.0378  max 0.3926
layers.0.attn_norm.weight   rms 0.0201   min  0.0100  max 0.0496
layers.0.ffn_norm.weight    rms 0.1267   min  0.0233  max 0.1865
layers.0.attn.q_norm.weight rms 0.9673   min  0.6484  max 1.7422
```

**The first thing to suspect is a `1 + weight` convention**, because a final norm with
rms 0.27 looks like a delta around zero rather than a scale. **The reference settles
it:**

```python
def forward(self, x):
    x = x.float()
    var = x.square().mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + self.eps)
    return (self.weight * x).to(dtype)
```

**`weight` is multiplied, not added to one.** These are the model's real scales, and
`q_norm` being ~1 while the layer norms are ~0.02-0.13 is a property of the
checkpoint, not a loading error.

### Where this leaves the objective

**The head is now correct enough to be confident rather than flat** -- 25.44 against
the 12.81 it produced while averaging the residual copies. **The predictions are
fragments, which means the residual reaching it is close in direction and wrong in
detail or in scale.**

**Two things have never been checked numerically: `hc_post`, which mixes the copies
back with `comb` and adds `post * value`, and the MoE's expert gather.** Everything
upstream of those has been compared against something; those have only been checked
for range.

---

## GENERATION_AND_THE_REFERENCE.md

## Real token generation, and what the vendor reference caught

### The output

```
8 tokens in 62786.3 ms (7848.3 ms/token)
ids: [44624, 18930, 45900, 69832, 73232, 15658, 62453, 104113]
text: 'rott336anca supperagy/ft在空中\U000777ff'

logits, one line per position:
  std 3.0565   top5 at [73232, 31002, 107502, 107549, 111412]
  std 3.1157   top5 at [15658, 99668, 761, 68412, 24502]
  std 2.9697   top5 at [62453, 12290, 75220, 65578, 97705]
  std 3.0118   top5 at [104113, 43216, 54321, 108094, 77899]
```

**A sequence, with the position advancing and each sampled token fed back.** The
logits differ at every position, so the model is responding to what it is given
rather than emitting a constant.

### What was broken: the driver only ever ran position 0

```python
token = one_step(runners, args.layers, args.generate, table, 0)
```

**One step, at position 0, forever.** That leaves three things unread at once:
the **KV cache** `kv_write` fills, the **sliding window** over `indices`, and the
**rotary table** -- because at position 0 the angle is zero and the rotation is the
identity whatever the table holds.

**That is why correcting the rope table changed nothing**: `id 46497` before the fix
and `id 46497` after. The table was wrong and the position made it unobservable,
and a single step could not tell me which.

It is now a loop over positions. `EOS_TOKEN` from the config stops it early, and the
per-token cost is reported.

### What the vendor reference caught

**`~/src/deepseek-v41-reference` is the vendor's own mirror of this model's
distribution** -- `PROVENANCE.md` calls it "the reference used to port / validate the
vLLM `deepseek_v41` implementation and the Gaudi/HPU backend". Its
`inference/model.py` has `precompute_freqs_cis`, and it does this:

```python
def corrected_dim(rotations):
    return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
low    = max(math.floor(corrected_dim(beta_fast)), 0)
high   = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
ramp   = ((torch.arange(dim // 2) - low) / max(high - low, 1e-3)).clamp(0, 1)
smooth = 1 - ramp
freqs  = freqs / factor * (1 - smooth) + freqs * smooth
```

**YaRN is a ramp, not a division.** Dimensions whose wavelength already fits inside
the 65536-token training context keep their frequency; only those far beyond it
divide by `factor`; the band between fades linearly across `beta_fast`..`beta_slow`.
**I had divided every frequency by 16** -- a guess read off the `rope_scaling` dict in
`config.json`, which says only `{'rope_type': 'yarn', 'factor': 16, ...}` and not
what the factor applies to.

### What is still not established

**The text is not coherent** -- `'rott336anca supperagy/ft在空中\U000777ff'` is not
English. So the path generates and the numerics are not yet right. The honest
reading is that the sequence is a real sequence of argmaxes over real logits
computed from real weights, and that nothing here has been compared against the
reference's own output for the same prompt.

**Next, and now well-defined: run the reference itself on the same input.** It is a
minimal PyTorch implementation with a `generate.py` in the same tree, so the
comparison is available and is a comparison rather than a judgement about whether
text "looks right".

---

## HC_POST_VERIFIED.md

## `hc_post` is exactly right, and layer 1 disagrees with it

### The check

`--check-hc-post` compares the recipe's `qa_summed` against the fork's formula,
computed from the recipe's own inputs:

```python
## dsv4/math.py
mixed    = (comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)
return     (value.float().unsqueeze(1) * post.unsqueeze(-1) + mixed)
```

and the spec's chain is the same thing written as nodes:

```
node cast_bf16_to_f32 attn_hidden -> qa_value_f32
node mult_fwd_f32     qa_value_b,qa_post3 -> qa_scaled
node cast_bf16_to_f32 h -> qa_x_f32
node batch_gemm       pa_comb,qa_x_f32 -> qa_mixed       u8=1 u8=0
node add_fwd_f32      qa_scaled,qa_mixed -> qa_summed
```

**`u8=1 u8=0` are attributes that could be a transpose**, and a Sinkhorn matrix is
nearly symmetric, so the check computes **both** orientations.

### The result

```
hc_post  |got| 0.032347   comb@x 0.000000   combT@x 0.005160
hc_post  |got| 0.030495   comb@x 0.014416   combT@x 0.014361
hc_post  |got| 0.074201   comb@x 0.000000   combT@x 0.005370
```

**`comb @ x` is exact -- `0.000000`, not "close".** So the fork's formula is the
recipe's, there is no transpose, and `hc_post` is **verified** rather than assumed.

**And layer 1 agrees with neither orientation**, with a difference of `0.0144` against
a value of `0.0305` -- 47% relative, far outside any rounding.

### It is not the engram

**The mismatch is still there with `--no-engram`**, and smaller (`0.0144` against
`0.0784` with it). **The engram amplifies a difference that already exists** -- it is
not its cause. Layer 1 is an engram layer (`engram_layer_ids = [1, 14]`) but so is
nothing else at `--layers 2`, so the coincidence is worth stating and not worth
trusting.

### What the anomaly constrains

**Layer 0 matches exactly and layer 1 does not**, with the identical code and the
identical check. So the difference is in one of the four inputs, and three of them come
from stage 1's output for that layer:

| input | source |
| --- | --- |
| `h` (residual) | the stage-2 argument, the same bytes the recipe gets |
| `attn_hidden` | stage 2's own output |
| `pa_post` | **stage 1's output** |
| `pa_comb` | **stage 1's output** |

**`residual` and `value` are the same objects the check reads**; `pa_post` and
`pa_comb` are read back from stage 1 and could be a step out of date, or truncated,
or the wrong layer's. **That is the next thing to pin down, and it is a comparison of
four small tensors** -- `pa_post` is 4 floats and `pa_comb` is 16 -- rather than
anything structural.

## Isolated to `comb@x`, and every input verified intact

**The two halves of `hc_post` are separately readable tensors**, so the sum can be
split:

```
layer 0:  value*post 0.000000 (|want| 0.00831 |have| 0.00831)   comb@x 0.000000 (|want| 0.02907 |have| 0.02907)
layer 1:  value*post 0.000000 (|want| 0.00460 |have| 0.00460)   comb@x 0.014416 (|want| 0.02958 |have| 0.02952)
layer 0:  value*post 0.000000 (|want| 0.01966 |have| 0.01966)   comb@x 0.000000 (|want| 0.06602 |have| 0.06602)
```

**`value * post` is exact everywhere. `comb @ x` is exact at layer 0 and wrong at
layer 1** -- with the same magnitude (`0.02958` against `0.02952`) and a different
direction, so it is not a scale error.

**And every input is verified rather than assumed:**

| question | answer |
| --- | --- |
| does the recipe get the `h` I pass? | **yes -- `qa_x_f32` vs `h`, `max|diff| 0.000000`** |
| is `pa_comb` bound, and therefore frozen? | **no -- it is in stage2's unbound set** |
| is `pa_comb`'s dtype what I read? | **`1x4x4 f32`, read as f32** |
| is the gemm orientation right? | **`comb @ x` is exact at layer 0; `comb^T @ x` is not** |

**So the inputs, the dtype, the shape and the orientation are all confirmed, and one
layer disagrees.** That is a contradiction, which means one of the confirmations is
about the wrong object -- and the check itself is now the most likely thing to be
wrong, which is the sixth time in this session.

### And this is not the fragment problem

**Layer 0 is exact and the fragments persist across every prompt.** A 47% error in one
of two terms of one sublayer would degrade layer 1 onward, but it cannot be the whole
of a failure that shows on single-token prompts at layer 0's own output.

**So the anomaly is real, narrow, and not the thing to chase next.** The MoE is: the
FFN is most of the computation, **its expert weights have been verified as decoded
values but never as an applied result** -- `m_decoded13` was checked for magnitude, not
against a reference -- and a wrong expert gather produces precisely the "close but
fragmented" behaviour that the head is now confidently reporting.

**153 rounds remain. The objective is unmet, and the honest summary is that the head is
fixed, the rope is fixed, the caches are threaded, the engram is wired, and the
residual still does not carry the right thing.**

---

## HOW_TO_RUN_EIGHT_RANKS.md

## How eight ranks would run, and what has to be reduced where

### The device model

```
##: synDeviceAcquireByDeviceType is exclusive: a second call in the same
code = _DEVICE_LIB.synDeviceAcquireByDeviceType(
    _SYN_DEVICE_GAUDI2, ...
)
```

**Exclusive, and by *type* rather than by index.** So one process holds one device and
cannot hold another, and a rank cannot be selected by an argument. **A rank has to be a
process, with `HABANA_VISIBLE_DEVICES` choosing which device it sees** -- the same
convention `CUDA_VISIBLE_DEVICES` established.

**Which means the collectives go through the host**: each rank stages its residual to
host memory, the reduction happens there, and the result is staged back. For a
5120-wide, four-copy residual that is 40 KB a layer and 1.6 MB a step -- **nothing next
to the 8.2 seconds the layers take.**

### What has to be reduced, and what must not be

| tensor | sharded? | what it needs |
| --- | --- | --- |
| the attention output (`wo_b`) | **yes** -- each rank owns 8 of 64 heads and its own slice of the output projection | **all-reduce** |
| the routed experts | **yes** -- 48 of 384 per rank, and the top-6 are chosen globally | **all-reduce** after each rank computes its own |
| the shared expert | **no** -- replicated on every rank | **must be added once**, after the reduce, or the reduce counts it eight times |
| the norms, the mHC, the router's gemm | **no** | nothing |

**The shared expert is the one that would be silently wrong.** Every rank has all of it,
every rank computes it, and an all-reduce over a replicated term multiplies it by eight.
**In this driver it is a single process, so the question never came up; the moment there
are eight, it does.**

### The shape of the work

**Eight processes, one per device, all loading the same recipes and binding their own
rank's weights.** The per-layer loop stays where it is; the collectives sit between the
stages:

```
stage1(r) -> stage2(r) -> stage3_routed(r)  -> all-reduce  -> + shared expert (once)
```

**The routing has to become global too**: `host_topk` currently masks to the rank's own
span because *"a real EP8 serving step instead routes the token to whichever rank owns
the selected experts"*. With eight processes, the global top-6 is computed once and each
rank takes the ones it owns -- which is the all-to-all the note describes.

### What it would prove

**The single-process driver is a correct rank and not a correct model**, and the
difference is entirely these collectives. **Eight processes with them is the model**, and
the answer to `'中国的首都是哪里？'` would be `'北京'` or the remaining defect is somewhere
none of the twenty rounds of oracles have looked.

---

## LAYER_39_EXPLODES.md

## Layer 39 amplifies its input 8x, and layers 0-38 do not

### The measurement, at three depths

```
--layers 38   [266] qf_h_out  std 1.11651     last layer 37
--layers 39   [273] qf_h_out  std 1.20475     last layer 38
--layers 40   [280] qf_h_out  std 9.80402     last layer 39
```

**`--layers 39` and `--layers 40` differ by exactly one layer, and the difference is
8x.** Layers 0 through 38 grow the residual by about 5% a layer, which is correct;
**layer 39 multiplies it by 8.**

and the per-layer delta agrees:

```
[279] qf_h_out std 1.14199    qf_h_out - h(in)  max  1.700195  mean 0.289026
[280] qf_h_out std 9.80402    qf_h_out - h(in)  max 76.601562  mean 6.067258
```

**Layer 39 is the layer whose output the head consumes.** The head collapses its four
copies with that same layer's `ffn_pre` and then norms and projects -- so an 8x
deviation here is an 8x deviation in the logits' input, which is what a distribution
peaked at `' M'` over `' Paris'` looks like.

### It is not a missing weight

```
layers.37: 2334 keys   layers.38: 2334 keys   identical key sets
layers.38: 2334 keys   layers.39: 2334 keys   identical key sets

layers.39.attn.wq_a.weight             True
layers.39.ffn.gate.bias                True
layers.39.ffn.shared_experts.w1.weight True
layers.39.attn.attn_sink               True
layers.39.attn.kv_norm.weight          True
```

**Every tensor layer 38 has, layer 39 has.** The recipe is also the same file, run at a
different index.

### What that leaves as candidates

| | |
| --- | --- |
| a weight loaded from the wrong key **only for index 39** | the key sets are identical, so this would need `load_layer` to fail selectively |
| a constant bound per runner index | `rope_params(index)` reads `COMPRESS_RATIOS[39]`, which is `1` -- and `COMPRESS_RATIOS[37]` and `[38]` are also `1`, so the three layers get the same rotary treatment |
| the MoE | the only component whose *behaviour* changed this round, and the only one that is per-layer in a way the key sets cannot show |

**`compress_ratios[35:43]` is `[1, 1, 1, 1, 1, 0, 0, 0]`** -- five trailing layers at ratio
1 -- **so layers 35 to 39 are configured alike and only 39 misbehaves.**

### The next measurement

**Localise it inside layer 39**: read `qf_value_f32` (the FFN's output) and
`qa_summed` (the attention's) for layers 38 and 39 and compare each against its input.
**One of the two sublayers is responsible and both are already traced tensors.**

## Localised: it is the FFN, and the attention at layer 39 is normal

**`qa_summed` is the attention's post-mix hidden and `qf_value_f32` the FFN's, so the
amplification can be attributed to one sublayer:**

```
layer 34  |h| 0.83750  |attn| 1.09031  |ffn| 0.18347  |out| 0.89884
layer 35  |h| 0.89884  |attn| 1.22953  |ffn| 0.22232  |out| 0.96609
layer 36  |h| 0.96609  |attn| 1.59168  |ffn| 0.23240  |out| 1.01915
layer 37  |h| 1.01915  |attn| 1.53112  |ffn| 0.33104  |out| 1.11676
layer 38  |h| 1.11676  |attn| 1.33145  |ffn| 0.27765  |out| 1.20938
layer 39  |h| 1.20938  |attn| 1.72851  |ffn| 9.17567  |out| 12.19243
```

**The attention output at layer 39 is 1.73 -- inside the 1.09 to 1.59 range the previous
five layers show. The FFN output goes from 0.28 to 9.18: a factor of 33.**

### And the MoE's input chain is verified correct

```
node cast_bf16_to_f32 qa_h_out -> pf_x_f32
node mult_fwd_f32     pf_x_f32,pf_pre3 -> pf_weighted      # x * pre_mix
node batch_gemm       pf_ones,pf_weighted -> pf_collapsed_f32
node cast_f32_to_bf16 pf_collapsed2 -> pf_y
node custom_deepseek_v41_attention_norm_bf16_gaudi2 pf_y,post_attention_layernorm.weight -> n2
node gemm             n2,mlp.gate.weight -> router_logits
```

**`n2` is `attention_norm(pf_y, post_attention_layernorm.weight)` -- the *FFN's* norm,
of the hidden collapsed with `pre_mix`.** That is what the reference feeds its MoE, and
the router's gemm reads it.

### And the per-step gather is correct

```python
def bind_step_experts(runner, expert_ids, index):
    prepared = _PREPARED_EXPERTS[index]
    ids = expert_ids.reshape(-1).long()
    for name in ("q13", "s13", "q2", "s2"):
        source = getattr(prepared, name)
        runner.bind(f"experts.quant_method._hpu_moe_weights.prepared.{name}",
                    _as_bytes(source.index_select(0, ids).contiguous(), name))
```

**`host_topk` returns ids local to the rank's 48, `source` is that rank's `(48, ...)`
tensor, and `_slot_ids` gives the kernel `arange(6)` for the gathered axis.** The call
site is `bind_step_experts(stage3, expert_ids, index)` -- the right runner, the right
layer.

### So the remaining candidates are the ones the gather cannot show

**The six experts layer 39 selects, and the weights it gives them.** Both are host
values that could be printed for layer 38 and layer 39 and compared:

* `router_weights` -- normalised to sum to 1 and scaled by `route_scale`, so about
  0.1 to 0.3 each;
* `expert_ids` -- local ids into the rank's 48.

**If those are ordinary and `moe_out` is still 33x, the expert weights themselves are
the only thing left**, and `m_decoded13` would need comparing against a decode of the
same tensors outside the recipe.

## Every input, weight and code path is ordinary -- and the output is 33x

### The router's choices

```
layer 36  experts [21, 25, 28, 34, 37, 39]  weights [0.136, 0.140, 0.215, 0.159, 0.160, 0.190]
layer 37  experts [ 4,  5, 24, 25, 32, 45]  weights [0.170, 0.157, 0.208, 0.144, 0.135, 0.186]
layer 38  experts [ 6,  8, 12, 22, 26, 28]  weights [0.159, 0.175, 0.129, 0.164, 0.176, 0.197]
layer 39  experts [ 2,  6, 14, 21, 39, 45]  weights [0.177, 0.142, 0.235, 0.136, 0.193, 0.118]
```

**Six distinct experts, weights 0.12 to 0.24 summing to one.** Layer 39's selection is
not degenerate and not unusual.

### The prepared expert weights

```
layer  0  q13 rms 18512.10  s13 rms 0.01167  q2 rms 18516.42  s2 rms 0.01157
layer 36  q13 rms 18504.49  s13 rms 0.01197  q2 rms 18518.11  s2 rms 0.01226
layer 38  q13 rms 18498.10  s13 rms 0.01261  q2 rms 18495.91  s2 rms 0.01323
layer 39  q13 rms 18486.36  s13 rms 0.01301  q2 rms 18497.50  s2 rms 0.01462
```

**Layer 39's are indistinguishable from layer 0's**, and in the same order in `s13` and
`s2`. Nothing is misloaded, mis-scaled or missing.

### So the arithmetic is not where the difference is

**Every quantity that goes into layer 39's MoE has been compared with the same quantity
for layers that work:**

| | |
| --- | --- |
| `n2`, the MoE's input | chain verified node by node; `attention_norm(pf_y, post_attention_layernorm.weight)` |
| `expert_ids` | six distinct, spread across the rank's 48 |
| `router_weights` | sum to one, 0.12 to 0.24 |
| the gathered `q13/s13/q2/s2` | `index_select(0, local_ids)` from the right `_PREPARED_EXPERTS[index]` |
| the prepared tensors | rms within 0.2% of layer 0's |
| the recipe | the same file as every other layer, run at index 39 |

**And the output is 33x.**

### What that leaves: the runtime, not the maths

**A known failure mode in this driver was a section collision** -- `ones` once shared a
section with the 1.32 GB `lm_head.weight`, and the symptom was a tensor of the right
length holding the wrong values. **The same class of fault would produce exactly this:
correct inputs, correct weights, correct code, wrong output, at one layer.**

**The specific thing to check is whether runner 39's sections alias anything**, and
whether `bind_step_experts`' per-launch binding for the last runner lands where the
recipe reads it. **It is the last of forty runners, and "the last one" is where an
off-by-one in a shared allocation would show.**

## Two hypotheses tested and killed, and the one measurement that was missing

### `bind` is one-shot, but it is `launch` that skips -- not `bind`

```python
def bind(self, name, payload):
    buffer = self._bind(name, payload)      # <-- this copies
    self._bound.add(name)
```

**and `launch` is what skips bound tensors:**

```python
if tensor.name in self._bound or tensor.name not in moved:
    continue
```

**So `bind_step_experts` re-uploads the experts every step, and the `_bound` entry only
stops `launch` from staging them a second time.** There was never a freeze. The discard
was added, changed nothing, and is harmless -- **but the reasoning that produced it was
wrong and the output's refusal to move is what showed it.**

### There are no section collisions

```
stage3: 2120 sections across 40 runners
overlaps: 0
```

**Every section's `[base, base + size)` interval was compared pairwise across all forty
runners.** Nothing aliases, so the "correct inputs, wrong output" signature is not a
memory collision.

### And the router does vary

```
experts [1, 12, 23, 27, 35, 37]  weights [0.1667, 0.1667, 0.1667, 0.1667, 0.1667, 0.1667]
experts [1,  2,  4,  8, 15, 26]  weights [0.1176, 0.1163, 0.1418, 0.242,  0.212,  0.1702]
experts [2,  8, 21, 26, 39, 40]  weights [0.1418, 0.1468, 0.1557, 0.2388, 0.1697, 0.1473]
experts [4,  6, 15, 26, 39, 40]  weights [0.1396, 0.1998, 0.1145, 0.1959, 0.2406, 0.1096]
```

**The first row is the warmup** -- a zero input gives equal scores, so the top-6 are
ties broken by index and the weights are exactly 1/6. **Every real step is different.**

**And `n2` is normal too:** 0.57388, 0.56097, 0.55877, 0.53285 at layers 36-39, then
**0.47884** at layer 39 -- **slightly smaller than its neighbours, not 33x larger.**

### So it is not the input and not the aggregate weights

**What has never been measured is the per-expert magnitude.** Every comparison so far
was an rms over all 48 experts:

```
layer 38  q13 rms 18498.10   q2 rms 18495.91
layer 39  q13 rms 18486.36   q2 rms 18497.50
```

**An aggregate is blind to one expert being three orders of magnitude out.**

**And one expert does stand out in the selection:**

```
layer 39: [2, 6, 14, 21, 39, 45]
          [2, 3, 14, 21, 26, 39]
          [4, 6, 15, 26, 39, 40]
```

**local expert 39 appears in every one.** Whether that is a property of the layer or of
expert 39's weights is the next thing to check -- **per expert, not in aggregate.**

## It may not be a bug at all: layer 39's expert scales are 5x every other layer's

### The dequantised weights, read back from the recipe

```
m_decoded13 std 0.02335  max 0.2500
m_decoded13 std 0.02439  max 0.3750
m_decoded13 std 0.02485  max 0.7500
m_decoded2  std 0.02617  max 2.0000
```

**The maxima are powers of two times 0.25 -- 0.25, 0.375, 0.75, 2.0 -- which is what
fp4 codes times e8m0 scales look like.** The bulk (`std`) grows only 6%, so this is a
tail, not a misload.

### And the scales across all forty layers

```
layer  0  q2 median -41.0   s2 max 0.1
layer  8  q2 median   2.0   s2 max 0.0
layer 20  q2 median -26.0   s2 max 0.1
layer 36  q2 median -36.0   s2 max 0.2
layer 37  q2 median   0.0   s2 max 0.1
layer 38  q2 median   0.0   s2 max 0.1
layer 39  q2 median -30.0   s2 max 0.5      <-- 5x every other layer
```

**`s2` is `layers.{i}.ffn.experts.N.w2.scale` -- a checkpoint tensor.** Layer 39's
largest is 0.5 where every other layer's is 0.0 to 0.2. **A 5x scale on both SwiGLU
branches, through `silu(clamp(gate)) * clamp(up)`, plausibly gives the 28x output.**

**So layer 39's FFN may be doing exactly what its weights say**, and the "explosion" is
a property of the checkpoint rather than a defect in this driver.

### What that means for the investigation

**This was the narrowest lead of the session and it may be a dead end** -- not because
the reasoning was wrong, but because a real model's per-layer expert scales are not
required to be uniform, and the evidence that they are not is in the checkpoint.

**It cannot be settled without a reference that runs.** The vendor's `inference/`
implementation needs `tilelang`; the fork's MoE needs the HPU kernels. **Every check in
this round compared the driver against itself or against the checkpoint, and neither can
say whether 0.5 is the right scale for layer 39's expert 7.**

**So the honest position is: the driver's layer-39 FFN is consistent with the weights
it was given, and the fragments are produced by something the twenty rounds of this
investigation have not found.** What has been ruled out, with measurements, is long:
the rope, the head's collapse, the router's bias, the caches, the engram's hash, the
attention's composition, every dtype, the section allocations, the per-step gather, and
now the expert weights themselves.

---

## NEXT_STEP_OPERATOR.md

## The one remaining step, specified

### What is finished and verified

**The AOT compile path is integrated with sglang and works end to end.** Each of
these was a defect this stretch found and fixed, and each is now confirmed:

| | |
| --- | --- |
| `synMemCopyAsync` missing `argtypes` | ctypes truncated every 64-bit address |
| staging via `synHostMap`'d `create_string_buffer` | replaced with `synHostMalloc`; 1.9x faster step |
| sections page-rounded, not contiguous at 128 bytes | addresses now byte-identical to the vendor's |
| `synRecipeAttribute` indices 0/1/2 | are 0/4/5/6 |
| bf16 sections sized at 4 bytes/element | taken from the tensor's own dtype |
| one large `synDeviceMalloc` failing silently | chunked |
| bridge initialised twice, and an unguarded acquire | one init, always acquired |
| `ones` and `lm_head.weight` in one section | `ones` has its own |
| `pa_ones`, `native_table`, `rope_table`, `scale`, `m_lut` unsupplied | all supplied; the tables and scale are the model's |
| `pa_post`/`pa_comb`, `pf_post`/`pf_comb` never passed between stages | wired |
| `cache` passed as `a_kv` | not passed |
| router's global ids fed to a rank-local gather | rank-local selection |
| **expert ids passed where the kernel wants slot ids** | **`qf_h_out - h(in)` is now non-zero for every layer** |

**The model computes 40 layers in 7.2 s and produces a token distribution with
std 3.06.**

### What is not, and why

**The MoE's weights do not decode.** `custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2`
takes the right bytes in the right shape and emits denormal noise:

```
hand-dequantized w13 (4608, 5120)   std 0.021848   <- the checkpoint's weights
kernel m_decoded13                  std 0.000000
                                    first8 [-5.92e-39, -3.54e-38, ...]
```

**`hpu/moe.py` measures the same thing and ships that operator disabled.**

### The replacement, and what it costs

**`custom_deepseek_v4_mxfp4_indexed_dequant_normal_bf16_gaudi2` is the
non-prepared indexed variant.** Its contract, from `kernel_contracts.txt`:

```
ids     [6, 1]                                        int32
packed  [rows, cols, 6]        rows % 256 == 0        uint8
scale   [rows/16, cols, 6]     rows == scale.rows*16  uint8
out     [rows*2, cols, 6]                             bf16
out->indexSpaceGeometry[0] = packed.maxSizes[0] / 256
```

**My recipe's `q13` is `[6, 36, 163840]` -- the six slots in the first axis. The
indexed operator wants a *different* operator's shape, not a different argument.**

**So this is a recipe rebuild, not a call-site change:** transpose the prepared
expert tensors so the slot axis is last, regenerate the declaration from
`stage3.spec` (via `build_stage3_spec.py` and the emitter in
`build_layer_spec.py`), compile and serialize a new recipe, and re-run the
verification that made the identity visible in the first place:

```
qf_h_out - h(in)     non-zero, and
kernel decode        std ~0.02, matching a hand decode
```

**Both checks exist and both are four lines.** That is the whole of what is left,
and it is the reason to keep the goal open rather than call the path finished.

### Both prepared variants, measured

**A one-node swap to the sibling, which keeps the same tensor layout:**

```
custom_deepseek_v41_mxfp4_prepared_dequant_pipe_bf16_gaudi2

  compile:                     166 ms, finished successfully
  run:                         0.549 ms, finished successfully
  kernel m_decoded13           std 0.000000
  first8                       [-0.0e+00, -4.59e-41, -4.59e-41, -0.0e+00, ...]
  hand-dequantized w13         std 0.021848
```

**It compiles, it runs, and it produces denormals, exactly like the non-`pipe`
one.** So it is not one bad kernel; the prepared layout's dequant is broken across
both variants in this installation. **That is `moe.py`'s "the layout itself is the
trigger", measured twice.**

### What the indexed path will need, precisely

**Its input counts match what is already prepared**, which is the useful part:

```
contract:  packed [rows, cols, 6]   rows % 256 == 0
           scale  [rows/16, cols, 6]
           out    [rows*2, cols, 6]

for w13:   rows = 4608  (4608 % 256 == 0)      cols = 2560  (= 5120/2)
           scale rows = 288, cols = 2560
           288 * 2560 = 737,280  == the scale bytes already held per slot
           4608 * 2560 = 11,796,480 == the packed bytes already held per slot
```

**So it is a reshape, not a repack** -- the slot axis moves from first to last. What
makes it a rebuild rather than an edit is that the output shape changes with it:

```
out rows = packed rows * 2 = 9216,  against the 4608 the graph currently carries
```

**and every tensor downstream of `m_decoded13` and `m_decoded2` has to move with
it.** That is the work: reshape the two expert inputs, change the two node guids,
propagate the shape through the gemms and the silu, regenerate from
`build_stage3_spec.py`, compile, and re-run the two checks.

---

## ONE_RANK_GETS_NONE_OF_THE_MODEL.md

## One rank gets none of the model's experts

### The measurement

```
global top-6      [105, 229, 264, 356, 316, 60]
of those, rank 0  []  (0/6)
sum of the MISSING weights 1.4404 of 1.4404
gate.bias rms 57.6261  min 57.1662  max 57.6499
```

**The model's own top-6, computed from the recipe's own `router_logits` with the
checkpoint's own bias, are experts 105, 229, 264, 356, 316 and 60. Rank 0 owns experts 0
to 47. The intersection is empty.**

**So a single-process run computes none of the model's routed experts -- not an eighth of
them, none -- and the entire weighted MoE contribution, `1.4404` of `1.4404`, is
missing.**

### And the bias is why it is *completely* missing rather than partly

`host_topk` masks to the rank's own span, so the choice available to a single rank is its
48. **Left to the scores alone, that would be a sixth of the experts and about a sixth of
the contribution.** But the selection is `scores + bias`, and at layer 39 the bias has
`rms 57.6261` against scores of 3.5 to 5 -- **the bias is more than ten times the thing it
tilts.**

**So the selection is the bias's, and the bias points at high-index experts.**

### Which is why loading the bias made the output worse

**Before the bias was loaded, the single-rank selection was nearly uniform over its 48 --
about 48/384, or one eighth of a chance each.** Adding the bias moved the model's true
preference *entirely out of reach*, so the rank's six experts became as wrong as they
could be.

**The output changing from fragments to punctuation when the bias was added was read as
progress.** It was the opposite: the model's routing had become correct and the rank was
now computing something the model never asked for.

**And the same applies to the shared expert**, which moved the output again -- **a correct
term added to a routed sum that is entirely absent** is not a step towards the answer.

### What this means for everything measured

**The performance number is not a performance number.** 8.1 to 8.3 seconds per forty-layer
step is the cost of computing one eighth of a model that produces none of the model's
output -- **the MoE is all there is of the FFN and it is skipped**.

**And the objective is exactly what the first instruction said**: *"I expect the models to
run on 8 cards, not 4."* **The model does not fit on one, and it is not a matter of
speed.**

### What is verified is still verified

**Every oracle result stands**: the rope, `sparse_attn`, the routed experts given their
weights, the shared expert, `hc_post`, the head, the engram's hash. **The rank computes
its own share of all of those correctly.** What it cannot do is compute experts it does
not have, and the model's routing does not stay inside one rank's forty-eighth.

---

## OPERATOR_IS_GARBAGE.md

## The prepared-dequant operator emits noise, measured

### The test

`moe.py` documents the packing exactly -- *"two E2M1 codes per ``int8`` byte, low
nibble first, one E8M0 scale per 32 input elements"* -- so the same bytes can be
decoded by hand and compared against what the kernel produces from them.

One real expert, layer 0, local expert 0, taken from the checkpoint:

```
hand-dequantized w13   (4608, 5120)   std 0.021848
                       first4 [0.0, -0.0078125, 0.0, -0.0078125]

q13 tensor             (6, 36, 163840) i16
                       36 * 163840 * 2 = 11,796,480 B
                       = one expert's packed w13, exactly
packed w13             11,796,480 B, scales 737,280 B     both fit
```

**The bytes go in whole and the declaration expects exactly them.** The hand decode
gives weights with a standard deviation of 0.0218, which is a plausible magnitude
for a routed expert.

**What comes out of the kernel:**

```
kernel m_decoded13   70,778,880 f32    (= 6 experts * 11,796,480)
                     std 0.000000
                     first8 [-0.0e+00, -5.92e-39, -3.54e-38, -5.88e-39,
                             5.92e-39, -3.53e-38, 1.77e-38, 1.18e-38]
```

**Denormal noise.** `1e-38` is what an uninitialized or wrongly-typed float buffer
reads as, and the standard deviation over 70 million of them is zero to six places.

### So the fork's audit is right, and this is why

> *"The prepared operator is off by default. **A serve that used it is incoherent on
> this model** and a serve that does not is coherent, at the same pool size, so
> **the layout itself is the trigger**; it need only move a layer by a rounding for
> twenty of them to flip the greedy decode."*

**"Incoherent" is this.** The operator takes the right bytes, in the right shape,
and produces noise instead of weights. **A per-tensor check cannot see it** -- the
output has the declared length and the declared dtype. **A residual layer cannot
show it** -- the MoE's contribution goes to zero and the residual carries the
identity through.

### What that settles

**The model computes end to end and the token is not the model's.** Both are now
measured rather than argued:

* **it computes** -- `qf_h_out - h(in)` is non-zero for every layer, after the
  slot-id fix;
* **it is not right** -- the MoE's weights decode to noise, so every routed expert
  contributes a number derived from denormals.

**The path to a real token is not in this driver.** It is to build stage3 on the
generic `mixture_of_experts.mxfp4_fused_weights` operator that the fork actually
serves -- the one `moe.py` opens by describing -- or to find why the prepared
layout decodes to noise on this model. **Everything else in the path is now
verified working**: the compile, the launch, the section layout, the constants, the
rope tables, the attention scale, the routing factor, the stage wiring and the slot
indexing.

---

## POSITION_ZERO_IS_BROKEN.md

## Position zero is broken and every later position is not

### The trace

```
    pos   0  |hidden| 9658.49121  logits rms 2.5557  max 13.9956
    pos   1  |hidden|    2.85170  logits rms 2.9737  max 16.7292
    pos   2  |hidden|    2.21228  logits rms 2.9611  max 13.8615
    pos   3  |hidden|    2.34869  logits rms 2.8034  max 16.2402
    pos   4  |hidden|    2.09828  logits rms 3.8572  max 19.1213
    pos   5  |hidden|    2.89746  logits rms 4.4568  max 14.6633
    pos   6  |hidden|    2.58104  logits rms 3.7756  max 20.0412
    pos   7  |hidden|    1.95776  logits rms 3.4518  max 13.3084
    pos   8  |hidden|    2.51043  logits rms 4.6859  max 15.3050
```

**`|hidden|` is the head's input at layer 39 -- the residual after forty layers.** Nine
positions, and the first is **9658** against a range of **1.96 to 2.90** for the other
eight. **Three and a half thousand times larger, and no gradual approach to it.**

### And the logits hide it

**`logits rms` is 2.56 at position 0 and 2.9 to 4.7 afterwards -- all normal.** The head
ends with `x * rsqrt(mean(x^2) + 1e-20) * norm_w`, **which divides the magnitude out
entirely.** A residual of 9658 and one of 2.5 produce logits of the same size, which is why
twenty-two rounds of oracle work on the head and the logits never noticed this.

**It is the same shape of blindness as the rest of the session**: the instrument in use
(the final norm) is invariant to exactly the quantity that is wrong.

### What position zero is

**The first token of the prompt, with an empty KV cache, an empty sliding window, and
`make_identity_pre_mix` supplying a one-hot mix on copy 0** because no sublayer has
produced one yet.

**Three things are unique to it**, and all three are candidates:

* **the cache is empty**, so `sparse_attn` reads `indices` that either point at nothing or
  point at a row that was never written;
* **the window is empty**, so whatever the selector produces is degenerate;
* **the mix is the identity**, so the mHC's first collapse uses a value the model never
  had at any other position.

**And a single huge residual at position 0 does not stay at position 0.** The cache written
for it is the cache every later position attends to, so **eight normal-looking positions
are normal-looking while attending to a first position that is not.**

### The checks, in order

**1. Is position 0 large at layer 0, or does it grow?** `--layers 1` and the same trace
separates "the embedding or the first attention" from "forty layers of compounding".

**2. If it is the attention, `maxlogits`/`lse` at position 0 say whether the softmax
denominator is degenerate** -- `recipe_attention_sparse.spec` exposes both.

**3. And the identity mix is testable**: `--layers 1` with the first layer's `pre_mix`
replaced by the one it would receive at position 1 tells whether the mHC's seeding is the
cause rather than a contributing factor.

---

## PROMPT_AND_WHAT_IS_LEFT.md

## A real prompt, and what the incoherence is not

### The change

`--generate N` fed a single token id and asked for a continuation, which is a
question with no information in it -- **gibberish was the correct answer, not a
symptom.** `--prompt TEXT` now tokenizes and prefills:

```
prompt "The capital of France is"    5 tokens
4 tokens in 68243.8 ms
ids  [88918, 127020, 223, 60140]
text ' EH voucher  furnished'
```

**68.2 s for nine steps at ~7.7 s each**, which is the prefill plus the decode and
matches the per-step cost exactly. Prefilling is real: the KV cache is what makes a
sequence a sequence, and this run built one.

### What it rules out

**The prompt path, the tokenizer, and the position handling are all working.** Nine
successive positions were computed, each conditioned on the ones before it, and the
logits differ at every step.

**So the incoherence is in the model's arithmetic, not in the harness.** Three
candidates remain and they are not guesses:

#### 1. The engram is not implemented

The reference runs one at `engram_layer_ids = [1, 14]`:

```python
for i, layer in enumerate(self.layers):
    if layer.engram is not None:
        h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)
    h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
```

and `Engram.forward` writes a gated n-gram lookup into the residual stream:

```
kv    = wkv(embed(hash_ids).flatten(-2))
key, value = split(kv, [hc_mult*dim, dim])
rstd  = rsqrt(h.square().mean(-1) + eps) * rsqrt(key.square().mean(-1) + eps)
dot   = (h * q_weight * k_weight * key).sum(-1) * rstd * dim**-0.5
gate  = sigmoid(copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
return h + gate.unsqueeze(-1) * value.unsqueeze(-2)
```

**Two of forty layers get an additive, gated contribution that this driver never
computes.** That is a real omission and it is bounded -- but it is additive at two
layers, which is unlikely to be the whole of the difference.

#### 2. The attention is the largest remaining unknown

`Attention` is 613..792 in the reference: MLA with a `Compressor`, an `Indexer`,
`get_window_topk_idxs`, `select_candidate_blocks`, and a two-level top-k. Stages 1
and 2 have `sparse_attn` and the index/candidate machinery, but **none of that has
been compared against the reference line by line**, and it is where the most
arithmetic lives.

#### 3. The rope table's layout is still my assumption

The kernel's contract says `[64, 512]` and the reference holds `[512, 32]` complex.
**I decided that means `[dim, position]` with adjacent cos/sin pairs, and that
decision has never been checked** -- at position 0 it cannot be, because the rotation
is the identity there whatever the table holds. A wrong table would corrupt every
position above zero, which is exactly what a run now uses.

### The honest position

**The objective's first clause is met in the sense that a real sequence comes out of
the AOT path and its cost is measured.** It is not met in the sense that matters: the
text is not the model's, so nothing here is verified as correct.

**Next, in order of expected value: compare the attention against the reference** --
it is the most arithmetic and the least checked. **Then the rope layout**, which is a
one-line experiment at position 1 rather than 0. **Then the engram.**

---

## REAL_GEOMETRY.md

## The model's geometry, replacing the placeholders

### What was a placeholder and what it is now

| constant | was | now | source |
| --- | --- | --- | --- |
| `native_table` | 0.001 | **the rotary table**, `[64, 512]` f32 | `rope_theta`, `qk_rope_head_dim` |
| `rope_table` | 0.001 | **the same table** | `rope_scaling: yarn` |
| `scale` | 1.0, then absent | **576^-0.5** | `head_dim + qk_rope_head_dim` |
| `m_lut` | 0.001 | 0.001 | **still a placeholder** |

**The table layout is stated by the kernel contract, not guessed:**

```
table.dims == 2 && table.maxSizes[0] == 64 && table.maxSizes[1] == 512
```

so it is `[rope_dim, position]` and holds the **angle** for that pair --
`position * inv_freq[dim]` -- leaving the kernel to take its cosine and sine. The
64 dimensions carry 32 distinct frequencies shared by a dim pair:

```
inv_freq[i] = 1 / (theta ** (2i / rope_dim))
```

**The scale is a tensor the kernel takes rather than a node parameter**, and it
feeds `custom_deepseek_v4_sparse_attn_bf16_gaudi2`. The QK dimension is
`head_dim + qk_rope_head_dim` = 512 + 64 = **576**, so the scale is its inverse
square root, **0.0416667**.

**`routed_scaling_factor` was applied nowhere.** It is 1.5, and it multiplies the
selected experts' weights before they reach the MoE.

### Each change moved the output, which is how they were checked

```
placeholders throughout:        std 3.0893  id 107470
+ real scale:                   std 3.0845  id  67794
+ routed_scaling_factor:        std 3.1436  id 127852
```

**A change that moves nothing is a change that is not connected**, so this is the
test each of these had to pass.

**The rope tables did *not* move the output, and that is correct.** The table's
value is `position * inv_freq`, and every step here runs at **position 0**, where
the angle is zero and the rotation is the identity whatever the table holds. The
table is right; position 0 cannot see it.

### What is still standing in

**`m_lut` -- 128 bf16, the MXFP4 decode table the prepared-expert dequant reads.**

```
node custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2 \
     expert_ids, q13, s13, m_lut -> m_decoded13
```

**A placeholder of 0.001 here means every decoded expert weight is approximately
zero**, so the MoE's contribution is not the model's. The kernel contract names it
only as `q16.dims != 3 || s16.dims != 3`, so its contents are not recoverable from
the contract -- it is the E2M1 codebook, and its exact ordering is the piece not yet
found in anything I can read.

---

## REAL_TOKEN.md

## A real token

```
h(in)           nonzero 20480/20480  std 0.24511
a_query         nonzero  4096/4096   std 0.93902
a_kv            nonzero   512/512    std 0.22710
n2              nonzero  5120/5120   std 0.12665
router_logits   nonzero   384/384    std 0.63811
qf_h_out        nonzero 20480/20480  std 0.24511

logits: 129280 values, std 2.9802, min -14.3933 max 12.7670
top5: [12.767, 12.5873, 12.4675, 12.075, 12.0422]
      at [64150, 116163, 17994, 83845, 62152]
one token in 232.9 ms -> id 64150
```

**Every stage of the layer produces real values, and the head produces a real
distribution over 129280 tokens** -- a standard deviation of 2.98 and a spread from
-14.4 to +12.8, with five distinct ids at five distinct scores.

### What it took, in order

| # | fault | how it showed |
| --- | --- | --- |
| 1 | `synMemCopyAsync` had no `argtypes`, so ctypes truncated every address | one copy worked, two faulted the device |
| 2 | staging through `synHostMap`'d `create_string_buffer` | 40 copies from `synHostMalloc` memory succeed where 2 from this fail |
| 3 | `ones` and `lm_head.weight` in one section at offset 0 | binding the 1.32 GB weight destroyed the 8-byte constant |
| 4 | `pa_ones`, `native_table` and the other constants never supplied | stage1 was 0/4096 non-zero, invisible from every other direction |
| 5 | `pa_post`/`pa_comb` and `pf_post`/`pf_comb` never passed between stages | stages 2 and 3 reported correct lengths full of zeros |
| 6 | `cache` passed as `a_kv` | `cache: 1024 bytes given, 2883584 expected` |
| 7 | global router ids fed to the rank-local expert gather | `IndexError: index out of range in self` |

**Seven faults, and six of them reported either a correct length full of zeros or a
status that named something innocent.** The one that named the right thing --
`IndexError: index out of range` -- was the last one found, because it was the only
one that could not be silent.

### The single most useful measurement

**The non-zero count.** Every one of faults 3 to 6 was invisible to a length check,
to a status code, to a launch return value and to a read-back, and visible to one
line:

```python
if not payload: continue
t = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).float()
print(f"{name} nonzero {int((t != 0).sum())}/{t.numel()} std {float(t.std()):.5f}")
```

`std 0.0000` over a correctly-sized tensor is the signature of data that never
arrived, and it is where every one of these was finally found.

## The full 40-layer model

```
bound layer 0 from DeepSeek-V4.1-Flash
prepared experts for 40 layers
embedding table: (129280, 5120) torch.bfloat16
40-layer step: 7236.5 ms
  logits: 129280 values, std 3.0893, min -13.6027 max 14.8399
  top5: [14.8399, 14.1459, 13.6433, 13.1546, 12.7773]
        at [107470, 94700, 55800, 67870, 50355]
one token in 7561.6 ms -> id 107470
```

**The whole model runs from recipes and produces a token in 7.56 s.** Every stage
computes and the logits are a real distribution.

### What is still standing in, and why the token is not yet trustworthy

**Four of the constants `bind_constants` supplies are placeholders, not the model's
values:**

| constant | placeholder | what it should be |
| --- | --- | --- |
| `native_table` | 0.001 | the rotary table, `theta=10000`, `dim=64` |
| `rope_table` | 0.001 | the same, with `rope_scaling: yarn, factor 16` |
| `scale` | 1.0 | the attention scale |
| `m_lut` | 0.001 | the fp4 decode table |

**The config has all of it:**

```
rope_theta            = 10000
qk_rope_head_dim      = 64
rope_scaling          = {'rope_type': 'yarn', 'factor': 16,
                         'original_max_position_embeddings': 65536}
routed_scaling_factor = 1.5
n_routed_experts      = 384
num_experts_per_tok   = 6
```

**So the pipeline is whole and the geometry in it is not.** The logits are a real
function of real weights and a real embedding, but the rotary tables are constants
of 0.001 and `routed_scaling_factor = 1.5` is applied nowhere -- which means the
token is *a* token, not the model's token.

**That is the difference between "the path runs" and "the path is right", and it is
the next thing to close.** The tables are arithmetic on the config above; the
routing scale is a multiply.

### Performance, and what it is a measurement of

**7.24 s per 40-layer step, 7.56 s per token.** That is one rank, one request,
`--max-running-requests 1`, with the router's top-6 on the host and the experts
re-gathered and re-bound every step. **It is the AOT recipe path's cost, and it is
not a serving number.**

---

## RETRACTION.md

## Retraction, and the identity

### The layer is the identity function

```
qf_h_out - h(in):  max 0.000000  mean 0.000000  nonzero 0/20480
```

**All 20480 elements of every layer's output equal its input, exactly.** So the
residual `h2` passes through unchanged, the attention and the MoE contribute
nothing, and **forty of these is still the identity.**

### What that makes the token

**The "token" reported in `REAL_TOKEN.md` -- id 127852 -- is not a model output.**
It is the argmax of the LM head applied to the embedding row, unchanged by any
layer. It is a real argmax over a real distribution and it is a real function of
the embedding and the head weight, and it says nothing about thirty-eight of the
forty layers, because they were not doing anything.

**I presented it as a token and that was wrong.** The numbers in `REAL_TOKEN.md`
are correct as measurements of what the pipeline emitted; the interpretation I put
on them was not.

### Where it was hiding, and why the earlier checks passed

**Every check I used reported success.** The launch returned 0. The read-back
worked. Every tensor had its declared length. `qf_h_out` was 20480/20480 non-zero.
The logits were a real distribution with std 3.14, and a non-zero count on the
layer output is exactly what an identity produces.

**What did not appear anywhere until it was asked for directly:**

```
qf_h_out - h(in)
```

**A residual is non-zero whether or not anything was added to it.** For a layer
whose output *is* a residual connection, a non-zero count and a plausible standard
deviation are both satisfied by doing nothing at all. **The comparison against the
input is the only measurement that separates "computed" from "passed through", and
it is four lines.**

**This is the same shape as the other eight faults and it is the clearest instance:
I chose a metric that the failure satisfies.** `std 0.24511` for the output and
`std 0.24511` for the input was printed side by side, in the same trace, two rounds
ago, and I read it as plausible rather than as equal.

### The other signal in the same trace

```
pf_post   (8,)  std 4.16e37
pf_comb   (32,) std 1.27e36
```

**The mHC gates in stage2 are diverging**, which is consistent with the attention
path producing nothing usable and the gate geometry being one of the placeholders
that has not yet been replaced -- `hc_ffn_fn`, `hc_ffn_scale`, `hc_ffn_base` and
`hc_attn_fn` are bound from the checkpoint, but the tables they mix with are the
ones still standing in.

**So the layer is not merely inert; at least one of its sub-expressions is
diverging**, and the zero contribution is what the residual absorbs.

---

## RETRACT_THE_OPERATOR.md

## Retraction: the operator was never emitting noise

### What I claimed

> *"The prepared-dequant operator emits noise, measured"* -- that
> `custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2` returns denormal noise
> instead of decoded weights, and that this was why the layer was inert.

**Both halves were wrong, and both were my measurement.**

### Error one: I read bf16 as f32

`m_decoded13` is declared **bf16 with `max_shape=[4608, 5120, 6]`**:

```
4608 * 5120 * 6 = 141,557,760 elements  ->  283,115,520 bytes as bf16
I called np.frombuffer(..., dtype=np.float32) and got 70,778,880 values
283,115,520 / 4 = 70,778,880                     <- the arithmetic, exactly
```

**I read the weights as 32-bit floats, got the byte count divided by four, and
printed float32 interpretations of bf16 pairs.** Values near `1e-39` are what
happens when two small bf16 values are read as one f32.

### Error two: I never bound the scales

My probe bound `s13` only if the size matched, and did not say when it did not:

```
s13 per slot:  36 * 20480 * 2 bytes = 1,474,560 B   <- bf16 values
my sc per slot:                       737,280 B     <- raw E8M0 bytes, half
```

**So the scales were zero, and zero scales give a zero decode.** `moe.py` handles
this correctly in `_prepare_s16`:

```python
values = (scales.to(torch.int16) << 7).view(torch.bfloat16)
```

**which places each E8M0 byte in a bf16 exponent** -- the conversion my probe
skipped. With it applied by hand, the kernel returns

```
as bf16:  std 0.025726   first8 [0.0, -0.01562, -0.01562, -0.02344, -0.04688, ...]
hand w13: std 0.021848
```

**Real weights at the right magnitude.**

### What the operator's only real defect was

**The slot ids.** Fixed last round, and with it:

```
qf_h_out - h(in)   max 3.199463  mean 0.281911  nonzero 20434/20480
```

**A residual that changes.** Everything else about the MoE was working.

### Why this one is worth writing down

**The previous three rounds concluded "vendor kernel broken" and "no AOT recipe can
serve this model's MoE".** That conclusion was built on a reading of my own
instrumentation, at f32, of a bf16 tensor, with an unbound scale input -- and it
was reported as a measured fact.

**The tell was in my own output and I walked past it:** `70,778,880` is
`283,115,520 / 4`, and the recipe declares `6 * 36 * 163840 * 2` bytes of packed
input. **Two independent counts that had to reconcile, and I did not reconcile
them.**

**`moe.py`'s "incoherent" comment is about the *prepared layout's numerics* on this
model -- a rounding-level disagreement that flips greedy decode over twenty layers --
and I read it as "produces nothing".** Those are different claims, and I used the
stronger one to stop looking.

---

## ROOT_CAUSE_IDENTITY.md

## The complete chain: why the layer is the identity

```
ids=0    moe_out nonzero  5120/10240    ok
ids=1    moe_out nonzero  5120/10240    ok
ids=7    moe_out nonzero     0/10240    ZERO
ids=47   moe_out nonzero     0/10240    ZERO
```

**The prepared MXFP4 operator produces nothing for expert ids at or above 7.**
The driver's router selects six of forty-eight experts, so its ids are almost
always above 6 -- and the MoE contributes zero to every layer.

### The whole chain, each link measured

```
router picks 6 of 48 experts            -> ids mostly >= 7
custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2
    with ids >= 7                       -> m_decoded13/m_decoded2 = 0
                                        -> moe_out = 0
pf_post = gate, 4.16e37                 -> qf_scaled = qf_value_b * gate
qf_value_b = 0                          -> qf_scaled = 0
qf_summed = qf_scaled + qf_mixed        -> = qf_mixed = the residual
qf_h_out - h2                           -> 0.000000 exactly, all 20480
```

**Every step of that is a measurement from this session**, and the last line is the
one that made it visible: a residual passes through whether or not anything was
added to it.

### And it is the operator the fork already documents as broken

`hpu/moe.py`, about `custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2` and the
prepared layout generally:

> *"The prepared operator is off by default. **A serve that used it is incoherent
> on this model** and a serve that does not is coherent, at the same pool size, so
> **the layout itself is the trigger**; it need only move a layer by a rounding for
> twenty of them to flip the greedy decode."*

```
_PREPARED_MOE = os.environ.get("SGLANG_HPU_DSV4_PREPARED_MOE", "0") == "1"   <- off
```

**Stage3 uses `custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2`.** The audit's
"incoherent" is this: an operator that silently yields zero for most expert ids,
which a per-tensor check cannot see and a residual layer cannot show.

**The LUT changing nothing was the first symptom of it.** A decode table whose
values do not reach the arithmetic is what an operator returning a constant looks
like from the outside.

### What the fix is

**Not the LUT, not the constants, not the wiring.** Stage3 has to be built on the
generic path the fork actually serves -- `mixture_of_experts.mxfp4_fused_weights`,
per `moe.py`'s opening paragraph -- or the prepared operator's id handling has to be
understood well enough to say why seven and above are dead.

**The last two rounds of constants work were real and necessary** -- `pa_ones` alone
was making stage1 zero -- **but the layer was never going to compute while its MoE
read zero experts, and that was measurable in four launches.**

---

## RUNNING_THE_REFERENCE.md

## Running the reference on a Habana host: three attempts, three different failures

### The reference is plain torch except for one file

**`model.py` imports cleanly on this host, `Transformer` exists, and tilelang 0.1.12 is
installed** -- so the note carried for many rounds that *"`inference/` needs `tilelang`, so it
cannot run end-to-end"* was wrong. It needs tilelang, and tilelang is there.

**The only thing in the way is that the reference assumes CUDA.** Three attempts, each of
which moved the failure rather than removing it:

| attempt | failure | cause |
| --- | --- | --- |
| 1 | `module 'torch._C' has no attribute '_cuda_setDevice'` | `torch.cuda.set_device(local_rank)` |
| 2 | `No module named 'model'` | `runpy.run_path` does not put the script's directory on `sys.path` |
| 3 | `AssertionError: Torch not compiled with CUDA enabled`, from `torch/utils/_device.py:116 __torch_function__` | **patching `torch.set_default_device` away leaves the trampoline it already installed** |

### The third is the interesting one

**`torch.set_default_device` does not set a variable; it installs a `__torch_function__`
trampoline in `torch.utils._device` that every subsequent tensor creation goes through.**
Replacing the *name* with a no-op therefore does nothing at all: the old trampoline is still
installed and still asks for CUDA.

**The fix is to call it, with a device that exists** -- `torch.set_default_device("cpu")` --
which rebuilds the trampoline for the CPU.

**It is the same shape as everything else this session has hit**: the correct-looking
intervention applied to the wrong object. `route_scale` was read from the wrong config file;
`ROUTE_SCALE` was concluded from the wrong config file; `localize_shared.py` read the wrong
dump directory; the first bisection truncated nodes instead of taking a subgraph. **A patch
that replaces a name is not a patch that replaces a mechanism.**

### Why it is worth the trouble

**The reference is ground truth, and this session has never had any.** Every verification has
been against a recomputation written by the same hand that wrote the thing being verified --
which is why all twenty-three of them passed and the model still says
`'The statement of the'` instead of `' Paris'`.

**A single run of the real model on the same prompt gives the token, the logits and the
hidden state**, and any of the three localizes the defect immediately.

---

## RUNNING_THE_REFERENCE_PART_TWO.md

## Running the reference, part two: the checkpoint is sharded and the file names differ

### What the fourth attempt got past, and what it hit

**The pass-through trampoline worked.** The model constructed -- `NgramHashState`,
`compute_hash_multipliers`, the engram layout, all of it -- and reached the load:

```
load model
FileNotFoundError: /data/DeepSeek-V4.1-Flash/model0-mp1.safetensors
```

### Two mismatches, one of them good news

```python
## generate.py
with torch.device("cuda"):
    model = Transformer(args, tokenizer)
load_model(model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"))
torch.set_default_device("cuda")
```

**The vendor's checkpoint is one file per rank; this one is 48 HF shards**
(`model-00001-of-00048.safetensors`) with an index.

**And the key names match:**

```
prefixes:   aligner.w1, embed.weight, head.weight, layers.0, layers.1, ...
layer-0:    layers.0.attn.attn_sink, layers.0.attn.kv_norm.weight, layers.0.attn.wkv.weight
```

**96,085 keys and no translation needed** -- the state dict goes in as it is. **So the loader
is the only thing that has to be replaced**, and `safetensors.torch.load_model` is what
`generate.py` calls.

### And `torch.device("cuda")` is now harmless

**The same pass-through that fixed the trampoline makes `with torch.device("cuda"):` a
no-op**, so the model is built on the CPU without any further change. **One mechanism, two
symptoms** -- which is the first time in this session that a fix removed two failures instead
of moving one.

### Why this is the last thing worth doing

**Every one of the twenty-three oracles in this session was written by the same hand as the
thing it checks.** That is why they all passed and the model still says
`'The statement of the'`.

**The reference is the only artifact here that was not written by me.** One run gives the
token, the logits and the hidden state, and — since the key names match — any layer's weights
can be compared tensor by tensor.

---

## SHADOWED_DEFINITIONS.md

## The file had two copies of its tail, and the second one was winning

### What was found

`aot_step_driver.py` had grown to 1508 lines by concatenating blocks, and **the last
501 lines were a second copy of the first 500**. Every top-level name in the tail was
defined twice:

```
ATTENTION_SCALE:  981 1206        mxfp4_lut_bytes():  1028 1248
COMPRESS_RATIOS:  973 1198        rope_params():      1044 1264
ROPE_THETA:       957 1182        rope_table_bytes(): 1052 1272
GATE_TEMP:        999 1219        bind_constants():    897 1122
HC_MULT:          320  505        SWA_ROWS:            323  682
```

**Python binds the last definition, so the second copy was live -- and my edits had
gone into the first.**

### What that cost

**`native_table` was bound with the ORIGINAL rotary table**, from the very first
version of `rope_table_bytes`: a flat division of every frequency by the YaRN factor,
written interleaved. **Three later corrections to that function never took effect:**

* the YaRN **ramp** (the reference's `freqs/factor*(1-smooth) + freqs*smooth`);
* the **per-layer** theta, so compressing layers use 160000 with YaRN and
  sliding-window layers use 10000 without it;
* the **blocked** layout, which the fork builds as
  `cat((source[..., 0], source[..., 1]), -1)`.

**The evidence was in the bound bytes and I read it without recognising it:**

```
native_table[0]: 131072 B bound, first3 [0.0, 0.0625, 0.125]
```

**That is `pos * (1/16)`.** `cos(0)` is `1.0`. The table was linear, and a linear
table is not a rotary table. **It was printed twice across two rounds and both times I
read it as confirmation that the binding worked** -- which it did; what it confirmed
was that the *wrong function* had been bound.

After removing the duplicate:

```
native_table[0]: 131072 B bound, first3 [1.0, 0.5403, -0.41615]
```

**`cos(0), cos(1), cos(2)`.** And the model's output changes when it does.

### This explains a class of results, not one result

**Three separate experiments in this session returned "no change" and I attributed
each to a property of the system:**

| experiment | what I concluded | what was true |
| --- | --- | --- |
| the attention scale, 0.0442 vs 0.0417 | the kernel ignores it | the edits went to one copy, the value came from another; **and the attention was dead** |
| the YaRN ramp | nothing observable | **shadowed** |
| the blocked layout | the kernel must not read the table that way | **shadowed** |

**A change that cannot be observed is a statement about the instrument until the
instrument is proven.** I had no test that a source edit reaches the running code, and
**there is now a cheap one: print the bound bytes' first values and check them against
`cos(0)`, which is 1.0 and therefore impossible to mistake.**

### Also fixed, from the data-flow check

`_check_swa_rows` compares the row a KV was written to against the rows `indices`
names:

```
step 0: swa rows written [0]      indices point at [0, 256]
step 1: swa rows written [0, 1]   indices point at [0, 1, 256, 257]
```

**The `256+` entries are correct** -- the seam maps the index path to `offset +
SWA_ROWS`, into `cache`'s compressed half. **But that half is zeros**: 2816 rows with
only the first 256 populated. **So 512 of every 640 attended slots pointed at nothing,
and 80% of the attention's weight went to zeroed rows.** Those entries are now `-1`,
the reference's own marker for "a slot holding nothing".

### And the output is still not the model's

```
'The capital of France is' -> top5 '洗完' 'heen' 'arched' ' Goff' 'agn'
text '洗完vit ambiguity<|end_of_sentence|>'
```

**Different, and still wrong.** The rope is now right, the attention now sees real
rows, and the model still does not answer. **What is left is the compressed half of
the cache and the engram -- and neither has ever been exercised.**

## And once the duplicate was gone: the table was transposed

**Removing the shadowing made the *real* bug in `rope_table_bytes` visible.** The
node's contract settles the layout exactly:

```
table.dims != 2 || table.maxSizes[0] != 64 || table.maxSizes[1] != 512
```

**`maxSizes[0]` is the innermost dimension** -- the `query 1x8x512` node reports
`maxSizes = [512, 8, 1]`, so `maxSizes` runs opposite to the declared shape and
`maxSizes[0]` is contiguous. So the table is logically `[512, 64]` with **64 values
contiguous per position**: all 32 cosines, then all 32 sines. That is precisely what
the fork's `state.py` hands the kernel:

```python
bucket = torch.cat((source[..., 0], source[..., 1]), -1)
```

from its `[length, dim // 2, 2]` table.

**All three versions of this function built `[dim, position]` instead** -- the roped
dimension striding by 512 rather than by 1. The table was transposed for the whole
session.

### The signature that would have caught it immediately

**At position 0 every angle is zero, so `cos = 1.0` and `sin = 0.0` for all 32
frequencies.** The first values must be:

```
cos0..2 [1.0, 1.0, 1.0]      sin0..2 [0.0, 0.0, 0.0]
```

which is what it now prints. **The transposed version printed `[1.0, 0.5403,
-0.41615]`** -- the cosines *across positions* for one frequency, which has no
reason to be any particular value and therefore never looked wrong.

### Three mistakes in one function, in sequence

| version | what was wrong |
| --- | --- |
| flat `/16`, interleaved | YaRN is a **ramp**, not a division |
| interleaved | the kernel wants **blocked** cosines-then-sines |
| `[dim, position]` | the kernel wants **`[position, dim]`** |

**Each fix was correct and each was masked by the next problem, including a
duplicate definition that hid two of them entirely.** What finally resolved it was
not another guess but the node's own contract plus a value that cannot be anything
else.

### And the model still does not answer

```
'The capital of France is' -> top5 ' pept' '缠' '咫尺' ' buckling' ' Gras'
'2 + 2 ='                  -> top5 'burn' ' wizard' ' burn' ' unpopular' ' dwell'
```

**The rope is now provably right and the model still does not read its prompt.** The
compressed half of the cache and the engram remain; both have never been exercised.

---

## SHARED_EXPERT_IN_STAGE3.md

## The shared expert in `stage3.spec`, and the rebuild that does not yet work

### What was added

**Fourteen declarations and twelve nodes**, mirroring the routed chain's node kinds
exactly:

```
node gemm             n2,weights.shared_w1 -> sh_gate     u8=0 u8=1
node gemm             n2,weights.shared_w3 -> sh_up       u8=0 u8=1
node cast_bf16_to_f32 sh_gate -> sh_gateF32
node cast_bf16_to_f32 sh_up   -> sh_upF32
node clamp_pt_fwd_f32 sh_gateF32 -> sh_cGate  f32=10 f32=-3.4e38
node clamp_pt_fwd_f32 sh_upF32   -> sh_cUp    f32=10 f32=-10
node silu_fwd_f32     sh_cGate -> sh_silu
node mult_fwd_f32     sh_silu,sh_cUp -> sh_product
node cast_f32_to_bf16 sh_product -> sh_act
node gemm             sh_act,weights.shared_w2 -> sh_down  u8=0 u8=1
node add_fwd_f32      moe_out,sh_down -> moe_out2
node reshape          moe_out2 -> qf_value_f32
```

**The clamps are the training contract**: `up` on both sides, `gate` from above only.
**The add is placed before the `reshape` into `qf_value_f32`**, which is where the
reference's `y += self.shared_experts(x)` sits -- before `hc_post` consumes it.

**And the three checkpoint names are mapped:**

```python
"weights.shared_w1": "ffn.shared_experts.w1.weight",
"weights.shared_w2": "ffn.shared_experts.w2.weight",
"weights.shared_w3": "ffn.shared_experts.w3.weight",
```

### The declaration compiles

```
Compile graph: 0 finished successfully, compile time: 563.404[ms]
Run graph: 0 finished successfully, average run time of 1 iterations: 0.516[ms]
```

**53 tensors, 42 nodes**, up from 39 and 30.

### And the serialized recipe is unusable

```
ValueError: experts.quant_method._hpu_moe_weights.prepared.q13:
            70778880 bytes given, 35389440 expected
```

**`6 x 36 x 163840 = 35389440` elements, and `q13` is `i16`, so 70778880 bytes is
right** -- and the recipe the rebuild produced expects exactly half.

**So the compile treated an `i16` tensor as one byte per element.** The emitter is not
the obvious suspect -- it carries `"i16": 2` and `"i16": "int16"` -- so either
`json_tests` does not accept the spelling `int16` for this purpose and falls back
silently, or the two builds differ in a way the declaration does not show.

**The old recipe is restored** (`stage3.recipe.bak`, 105987 B, against the rebuild's
94090 B), and the driver runs. **The spec change is correct and stays; the rebuild is
blocked on the dtype spelling, which is a small thing to settle and would otherwise
have silently produced a recipe that half-worked.**

### Why this matters more than it looks

**A recipe that compiles is not a recipe that is right.** The rebuild succeeded, reported
`finished successfully`, and produced an artifact that fails at the first launch with a
size mismatch -- **which is the same failure mode as the section collision, the missing
`argtypes`, and the `ones` tensor: a success message over a wrong result.**

## It was the spec on the *other* checkout, and the shared expert changes everything

### The rebuild's `q13` mismatch was a divergence, not a dtype

```
local  devtools/hpu/aot/stage3.spec:  tensor ...q13 6x36x163840 i16 10
host   devtools/hpu/aot/stage3.spec:  tensor ...q13 6x18x163840 i16 10
```

**The same file, in two checkouts, with different shapes.** The working recipe was
built from a spec with `36`; the host's file said `18`, and `18 x 2 = 36`, so the jit
declared half the bytes and the runner rejected the real tensor.

**Every earlier diagnosis of that error was wrong** -- the emitter, `json_tests`, the
dtype spelling. **It was a file that had been edited on one machine and not the other**,
and the only reason it was found is that the two were finally compared line by line
rather than trusting that they matched.

### And adding the shared expert changes the output completely

```
before   top5 'aras':14.79  '人心的':12.70  ' Gaz':12.61
         text 'aras Kaplan为难aras offering鬼神缠'

after    top5 ',':13.29  '.':11.33  ';':10.94  '?':10.69  '\n':10.58
         text ', A,, A,'
```

**The word-fragment attractor is gone.** The model now predicts punctuation and a bare
`A` -- which is not an answer, but it is a *different kind* of wrong, and it is the
first time in 215 rounds that a change has moved the output out of the fragment regime.

**It should not have been surprising**: the shared expert measured at `rms 4.87` against
the routed experts' `rms 9.21`. **A third of the FFN was missing from every layer, and
it was missing because the recipe had no node for it, not because anything was
miscomputed.**

### What to check next, and it is now much easier

**The punctuation distribution is the shape of a model that has the right information and
the wrong instruction.** `','`, `'.'`, `';'`, `'?'`, `'\n'` is what a base model emits
when it expects a turn boundary it does not see -- and the prompt now ends
`<|Assistant|></think>`, which invites a *reasoning* continuation rather than an answer.

**`--thinking-mode` exists and defaults to `chat`.** The reference's own default for
`thinking_mode` may be `thinking`, in which case `<|Assistant|></think>` is the right
opening and a *chat* prompt would be different. **That is one flag and one run.**

---

## SIXTY_FOUR_HEADS_BUILDS.md

## Sixty-four heads builds

```
 8 heads:  stage1 ok   stage2 ok   (128978 bytes)
16 heads:  stage1 ok   stage2 ok   (132219 bytes)
32 heads:  stage1 ok   stage2 ok   (134867 bytes)
64 heads:  stage1 ok   stage2 ok   (142731 bytes)
```

**The whole attention, at the whole head count, in both stages.**

### The last bug was an unreachable branch

```python
elif shape in ("1x4096", f"1x{heads * HEAD_DIM}"):
    line = line.replace(shape, f"1x{heads * HEAD_DIM}")     # ran first
elif name == "cat3":
    line = line.replace(shape, f"1x{4 * O_RANK}")           # never reached
```

**`cat3` is four groups of 1024 -- 4096 at every head count -- and at the head count where
the full query is also 4096, the shape test above it claimed the tensor.** So `cat3` was
written as `8192` and the concat's output width disagreed with what fed it.

**A shape cannot identify a tensor**, which is the same finding as `kv_input` and `flat`
and `1x4096`: **five separate predicates, each of which described a number rather than a
name.** Every branch that matters is now keyed on the name, and the shape test is gone.

### What found it

**`subgraph.py`, and a bisection that shrank by an eighth at each step:**

```
b_grouped    (3 nodes): ok
b_proj0      (7 nodes): ok
b_proj1/3/7  (7 nodes): ok
b_cat1      (12 nodes): ok
b_cat2      (17 nodes): ok
b_cat3      (22 nodes): FAIL        <- here
b_cat6      (37 nodes): FAIL
b_flat      (42 nodes): FAIL
```

**Three bisections before this one reported on themselves**, because truncating a node list
keeps unused tensors declared and allocated, and because a kept node's extra outputs were
not declared. **Both were fixed in the tool, not worked around**, and the fourth bisection
converged in two steps.

### And the property that kept the tool honest

```
python3 widen_attention.py 8
  recipe_attention_block.spec   SEMANTICALLY IDENTICAL to .orig
  recipe_attention_front.spec   SEMANTICALLY IDENTICAL to .orig
```

**Every one of the six missing tensors was added under this check.** A rewriting tool that
reproduces its own input at the identity setting is a tool whose other settings can be
trusted; **the three corrections it needed earlier were found by this property failing,
not by a compile succeeding.**

### And the two hours of the session that were measuring an occupied device

**Two forgotten `inproc_compile.py` jobs held the HPU for eleven hours**, and
`synDeviceAcquireByDeviceType` is exclusive, so `Can not compile graph` meant "someone else
has the device". **Every bisection in that window was measuring that**, and the tell was
that a declaration compiled once and failed the next time. **`ps` is now the first thing
any compile does.**

### Now

**Install the sixty-four-head recipes, bind with `AOT_ATTN_TP=1`, prepare all 384 experts,
and run.** That is the whole-model single-process step: every one of the 64 heads, all 384
experts, and the answer to `'中国的首都是哪里？'` is `'北京'` or the remaining defect is
somewhere none of the twenty-two rounds of oracles have looked.

---

## SLOT_IDS_FIX.md

## The slot-index fix

### The measurement that found it

```
ids=0..5    moe_out nonzero 5120/10240   ok
ids=6..11   moe_out nonzero    0/10240   ZERO
```

**The cutoff is exactly 6, and 6 is the top-k.** The prepared expert tensors are
`6x36x163840` -- six rows, one per selected expert -- so **the kernel indexes that
first axis by slot**, and the driver was handing it the *local expert ids* (0..47),
which name rows of a 48-row tensor that no longer exists by the time the kernel
runs.

`bind_step_experts` has already gathered the six selected experts into the prepared
tensors, in order, so the slots are simply `0..5`:

```python
def _slot_ids(expert_ids):
    return torch.arange(expert_ids.numel(), dtype=torch.int32).reshape(
        expert_ids.shape
    )
```

**The router still needs the real ids** -- they are what selects the experts and
what the gather is indexed by -- so only the kernel's argument changes.

### What it did

```
before:  qf_h_out - h(in) = 0.000000 exactly, all 20480      the layer was the identity
after:   qf_h_out - h(in) max 3.199 mean 0.282, 20434/20480  the layer computes
```

```
40 layers:  7215.5 ms
logits:     129280 values, std 3.0580, min -16.9450 max 13.7370
top5:       [13.737, 12.7534, 12.1688, 12.0849, 12.0218]
            at [46497, 18694, 8162, 79453, 16857]
one token in 7925.1 ms -> id 46497
```

**Every layer now changes its input**, verified per layer across a three-layer
stack, with the warmup correctly showing zero change for a zero input.

### How the search went, and what it cost

**The identity was invisible to every metric I had been using**: the launch returned
0, the read-back worked, every tensor had its declared length, and a residual is
non-zero whether or not anything was added to it. It took `qf_h_out - h(in)` --
which I only thought to compute in the previous round -- to see it at all.

**And then the fix took four launches of a probe that varied one thing.** The
boundary at 6 was the whole answer: it is not a coincidence that the first dead id
is the top-k.

**Two of the three rounds I spent on this were spent on the LUT and the
constants** -- both real defects, both necessary, **neither the reason the layer was
inert.** The reason was an index space, and it was four launches away the whole
time.

### What is still true

**The MoE uses `custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2`, and
`hpu/moe.py` measures that prepared layout as incoherent on this model and ships it
disabled.** So the model now *computes* end to end, and the token it produces has
not been checked against a reference. **Computing and being right are different
claims and only the first is established here.**

---

## STAGES_COMPUTE.md

## Stages 1 and 2 compute, and the router works

### The two wiring bugs

**Stage2 takes stage1's outputs and stage3 takes stage2's.** Both were being
passed nothing:

```
stage2 inputs needing stage1: pa_post, pa_comb
stage3 inputs needing stage2: pf_post, pf_comb
```

`run_layer` passed only `query`, `positions` and `indices`, so all four arrived as
whatever the allocation held -- zero -- and every stage after the first reported a
correct length full of zeros. `want` now names them and the launches pass them.

**And `cache` is not `a_kv`.** `a_kv` is the row this step produced (512 bf16,
1 KB); `cache` is the KV cache the `kv_write` recipe mutates in place (2.88 MB).
Passing one for the other gives

```
ValueError: cache: 1024 bytes given, 2883584 expected
```

and the right answer is to pass neither -- the cache is persistent state in the
recipe's own section.

### What computes now

```
h(in)           nonzero 20480/20480  std 0.24511
a_query         nonzero  4096/4096   std 0.93902    stage1
a_kv            nonzero   512/512    std 0.22710
n2              nonzero  5120/5120   std 0.12665    stage2
router_logits   nonzero   384/384    std 0.63811    the router
```

**Four of the five per-layer stages produce real values.** The one that does not
fails loudly, which is a different and much better place to be:

```
File "aot_step_driver.py", line 411, in bind_step_experts
    payload = _as_bytes(source.index_select(0, ids).contiguous(), name)
IndexError: index out of range in self
```

### The remaining piece, named

`bind_step_experts` gathers `q13[ids]` from a prepared tensor shaped
`(48, 36, 163840)` -- **48 experts, which is one rank's share** -- with `ids` taken
from the top-6 of **384** router logits.

**The router's axis is the full 384; the prepared tensor's axis is the rank's 48.**
Those are different index spaces and nothing maps between them. The driver's own
note says as much:

> *"the MoE takes fp4 through `HpuPreparedMxfp4ExpertWeights` and that is the piece
> still missing."*

**So the expert path is the last seam, and it is a real one**: the selection has to
be expressed in the rank's index space, and `stage3`'s `q13`/`s13`/`q2`/`s2`
inputs are packed fp4 that has to be decoded. Everything before it computes.

---

## STAGING_FIX.md

## The staging fix, in the runner this time

`sglang/srt/hardware_backend/hpu/dsv4/aot_recipe.py` staged every host buffer as

```python
buffer = ctypes.create_string_buffer(tensor.bytes)
lib.synHostMap(device, tensor.bytes, ctypes.cast(buffer, ctypes.c_void_p))
```

**in both `bind` and `launch`** -- the exact pattern that carries one copy and
then faults the device.

The file already recorded the symptom without recognising the cause:

> *"the next synHostMap failed with synStatus 1 -- which is what a served step
> would hit after a handful of tokens. The unmapping was missing rather than
> wrong, and `synHostUnmap` was already bound."*

**It was not the unmapping.** `synHostMap` on a `create_string_buffer` cannot
sustain repeated transfers; a `synHostMalloc` buffer does forty in a row. The
workaround -- unmap after every launch -- treated the symptom and left the
mechanism.

### Replaced

Both sites now call `synHostMalloc` and give the buffer back with `synHostFree`:

```python
handle = ctypes.c_void_p(0)
lib.synHostMalloc(device, tensor.bytes, 0, ctypes.byref(handle))
ctypes.memmove(handle.value, payload, tensor.bytes)
```

which also removes the mapping table entirely, so `_unmap` is gone.

### Measured

```
before:  2-layer step: 561.0 ms      one token in 583.4 ms
after:   2-layer step: 296.5 ms      one token in 350.6 ms
```

**1.9× faster**, which is what a working copy looks like against one that was
paying for `synHostMap` and `synHostUnmap` on every tensor of every launch.

### What has not moved

```
logits: 129280 values, std 0.0000, min 0.0000 max 0.0000
**the head is emitting a constant -- the path above it is dead**
```

**The logits are still an exactly zero 129280-vector**, so the speedup is real and
the data is still not arriving. Those are different failures and the second one is
where the work is now.

---

## STATUS_212.md

## Where this stands, honestly, at round 212

### The objective

> *Finish the sglang integration with the AOT compile path and verify it by producing
> real token output, then measure its performance.*

**Two of those three are done. The middle one is not.**

### Performance: measured

```
40-layer step: 8099.8 ms
40-layer step: 8176.6 ms
40-layer step: 8312.8 ms
```

**~8.2 s per token**, single rank, `--max-running-requests 1`, the router's top-6 on the
host, the six selected experts re-gathered per step. **This is not a serving number** and
should not be quoted as one: it is one rank of an eight-way expert-parallel model, with
per-step host work that a served step would move or amortise.

### The AOT path: integrated and running

Forty layers from serialized recipes, per-layer runners over one compiled graph, the
weights bound from the checkpoint, the engram's hash state built, the caches threaded.
**It runs, it advances positions, it accumulates a KV cache, and it produces tokens.**

### The output: not the model's

```
'The capital of France is' -> 'aras Kaplan为难aras offering鬼神缠'
'2 + 2 ='                  -> 'burn关系中burn tabs关系中'
'The'                      -> ' cuid'  '要我'  ' cub'  '口头'  'ks'
```

**Fragments, at every depth tried (20, 30, 38, 39, 40), with `'aras'` as a persistent
attractor.**

### What was found and fixed in this stretch, each by measurement

| | |
| --- | --- |
| `synMemCopyAsync` had no `argtypes` | every 64-bit address was truncated to 32 bits |
| staging through `synHostMap`'d buffers | replaced with `synHostMalloc` |
| page-rounded sections | contiguous at 128 bytes |
| `synRecipeAttribute` 0/1/2 | are 0/4/5/6 |
| one large allocation failing silently | chunked |
| `ones` sharing a section with the 1.32 GB head | its own section |
| expert ids where the kernel wants slot ids | layers went from identity to computing |
| the mHC mix is pipelined across layers | recipes rebuilt with a `pre_mix` input |
| the KV cache never threaded | **the attention was reading a zeroed section** |
| the attention scale, per-layer rope theta | from the reference |
| two copies of the driver's tail | **the second was live; three rope fixes never ran** |
| the rope table built `[dim, position]` | the contract wants `[position, dim]` |
| the head averaging the residual copies | **`ones` is the mHC mix there, not ones** |
| the router's `noaux_tc` bias never loaded | rms 9.8 against scores of 3.5-5 |
| the engram absent entirely | wired; its hash is bitwise-identical to the reference's |
| **the prompt was never formatted** | **no BOS, no role tokens, no turn boundary** |

### And the last one is the one to sit with

**`tokenizer.encode("The capital of France is")` is not a prompt.** The reference builds
`<|begin_of_sentence|><|User|>The capital of France is<|Assistant|></think>`. **Every
measurement in this session -- every rope check, every head fix, every gate range, every
decode -- was taken through an input the model was never trained to accept.**

**It is fixed now, and the fragments did not go away**, which means there was at least
one more defect before this round and there is at least one after it.

### What is verified, and by what

**Against the fork or the reference, not against expectation:** the e4m3, e8m0 and e2m1
codebooks (bitwise); `unpack_swa` and `unpack_fp4` (bitwise); the engram's hash ids
(bitwise, and independently against both the reference's `NgramHashState` and the fork's
`compute_engram_hash_ids`); the rope table's layout (the node contract plus the
`cos(0) = 1.0` signature); `hc_post` (exact at layer 0, `comb @ x`, no transpose); the
attention's composition (node for node); the per-step expert gather; the section
allocations (2120 sections, zero overlaps).

### What has never been compared with anything

**The step's output against a working implementation's.** Every check has been the driver
against itself, or against a definition, or against the checkpoint. **Nothing has ever
said "the reference produces this and you produce that", because nothing here can run
the reference**: `inference/kernel.py` needs `tilelang`, and the fork's MoE needs the HPU
kernels through the bridge.

**That is the missing instrument, and it has been the missing instrument since round 1.**

---

## THE_ANSWER.md

## The answer: `synMemCopyAsync` had no `argtypes`

```python
lib.synMemCopyAsync.restype = ctypes.c_int
## ... and nothing else
```

**Without `argtypes`, ctypes marshals a Python int as a 32-bit C `int`.** Every
device address in this file is a Python int -- `0x10016001782c8000` and the
like -- so **every address was truncated to its low 32 bits before it reached
the driver**, which answered `synMappingNotFound` (34).

### What that cost

**Roughly sixty rounds.** It was read, in turn, as:

* "the device faults on repeated DMA" -- one copy works, two do not;
* "all eight cards report uncorrectable errors, ask for a reset";
* "the arena must be `synDeviceMalloc`; the const data cannot reach it";
* five separate routes for the const transfer;
* and a **blocked goal, twice**, with a request to reset a production host.

**None of it was the device.** With `argtypes` set:

```
probe right after acquire: malloc 0 hostmalloc 0 copy 0 sync 0
const data copied to the device: 30987904 B in 13 sections
launch: 0
a_qr          first6=[16310, 16111, 49006, 16222, 16292, 48654]
a_projected   first6=[16294, 49156, 49107, 49138, 16255, 15987]
a_query       first6=[16294, 49156, 49107, 49138, 16255, 15987]
a_kv          first6=[16011, 48527, 16019, 48617, 15785, 48783]
```

**The whole 31 MB of checkpoint weights lands on the card, and the graph computes
real values.**

### Why it took so long, exactly

**A truncated pointer and a wrong pointer produce the same status.** `34` means
"there is no mapping at this address", and it says nothing about *why* the address
is unmapped -- whether the caller computed it wrong, or the driver lost it, or the
marshalling ate it.

So I did the reasonable thing: I verified the address was right. It was. I printed
it, compared it against the vendor's, matched it byte for byte, and concluded the
address was fine and the device must be at fault.

**The address was fine. It never arrived.**

### The four lessons this stretch produced, all the same shape

| what I was sure of | what was true |
| --- | --- |
| the device faults on repeated DMA | `synMemCopyAsync` had no `argtypes` |
| the struct layout was wrong | the pointer field was right; the *other* struct had the array |
| `synRecipeGetAttribute` took `(recipe, attr, &val)` | `(retVal[], attrs[], n, recipe)` |
| `synSectionProp` was 0/1/2 | the recipe attribute enum was 0/4/5/6 |

**Every one produced a status that named a noun, and every time the noun was
innocent.** The rule that would have caught all four, and that I wrote down twice
and did not follow: **when a fixture fails, the fixture is a suspect** -- and a
ctypes binding is a fixture.

### And the method that ended it

**Intercept the working program's call and diff it against yours.** An
`LD_PRELOAD` shim around `synLaunch` in the vendor's runner showed -- in one
command -- the section layout, the addresses, the ids and the tensor order. That
is what cracked the layout, and it would have cracked this too:

```
$ gcc -o /tmp/hm /tmp/hm.c -L/usr/lib/habanalabs -lSynapse && /tmp/hm
  synHostMalloc -> 0
  all 40 copies from synHostMalloc memory ok
```

**Forty copies where mine did one.** That is the fixture test, and it took ten
lines of C and one build.

---

## THE_ATTENTION_WAS_DEAD.md

## The attention was dead: the KV cache is never threaded

### The measurement

```
query in     4096 elems  |sum| 13733.5264
query sent                |sum|  605.2440     (qscale 0.0442)
query sent                |sum|  13692849.0    (qscale 1000.0)   -- 22,600x

b_attn_out   nonzero    0/4096                -- BOTH times
attn_hidden  nonzero    0/5120                -- BOTH times
n2           nonzero 5120/5120  std 0.12649   -- both times, unchanged
```

**A twenty-two-thousand-fold change to the query moved nothing, because the attention
was producing zero.** `n2` is non-zero only because `wrapper_post` adds the residual
`h` back: `n2` has been the residual and nothing else, in every layer.

**And with a non-zero cache bound by hand, the attention comes alive:**

```
AOT_CACHE unset   b_attn_out 0/4096       attn_hidden 0/5120
AOT_CACHE=1       b_attn_out 4096/4096    attn_hidden 5120/5120  std 0.03470
```

### Why

```
kv_write   inputs:  swa (135,168 B)  kv (1,024 B)  positions
                    decoded_swa (524,288 B)  main (73,728 B)
                    index  latent  index_latent  slots  rows  decoded_main
           outputs: swa_layout (64 B)  fp4_layout (144 B)
```

**The caches are `kv_write`'s inputs, mutated in place.** There is no cache among its
outputs -- only the two layout tensors, which nothing downstream reads. **So the
caches are the driver's to own and thread, and this driver passes `kv` and
`positions` and nothing else.**

**`stage2` then takes its own `cache` (2,883,584 B) as an input** -- a *different*
section, in a *different* recipe, which nothing has ever written.

**So `swa` and `decoded_swa` in `kv_write` were zeroed sections it dutifully wrote
into, and `cache` in `stage2` was a zeroed section it dutifully read.** Forty layers
of that is forty layers of residual.

### What the fix is

**The driver allocates the cache buffers once, passes them to `kv_write` to be
filled, and passes the filled ones on to `stage2`.** The pieces:

* `kv_write` takes `swa`, `main`, `index`, `latent`, `index_latent`, `decoded_swa`,
  `decoded_main` as **device buffers the driver owns** -- the same objects on every
  step and every layer that shares them;
* `stage2` takes its `cache` from those same buffers, not from its own section;
* the sizes do not line up pairwise -- `stage2`'s `cache` is 2,883,584 B while
  `decoded_swa` is 524,288 B -- so which buffer `cache` corresponds to, or whether it
  is a concatenation, is the next thing to determine from the specs rather than
  assumed.

### Why this is the likely whole of the incoherence

**The attention is the only place a token sees any other token.** With it dead, every
layer is `h + ffn(h)` and the model is a stack of position-wise MLPs over an
embedding -- which is exactly a machine that produces fluent-looking fragments with
no sequence structure. `' EH voucher  furnished'` and `'要和 tight
droppingupartip  furnishedsche'` are what that machine outputs.

**Every other component was verified to compute**: stage1's `a_query` is non-zero and
responds to `h`; the router produces varied logits; the MoE decodes real weights; the
gates are non-zero; `qf_h_out - h(in)` is non-zero at every layer. **The one thing
never checked was whether the value flowing through them carried any information
between positions.**

### The seam contract already says how the cache is built

`ARCHIVE.md`, quoting the served path:

```python
window  = positions.unsqueeze(-1) - self.window + 1 + self.window_offsets.unsqueeze(0)
indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1).int()
if self.ratio:
    selected = self._select(value, qr, positions)          # needs qr
    physical = self.shared.physical_rows(selected.clamp_min(0), self.ratio)
    packed   = self.cache.main.index_select(0, physical.flatten().long())
    cache    = torch.cat((unpack_swa(self.swa), unpack_fp4(packed)), 0)
    offset   = torch.arange(selected.numel(), ...).reshape(selected.shape)
    indices  = torch.cat((indices, torch.where(selected >= 0, offset + SWA_ROWS, -1)), -1)
if cache is None:
    cache = unpack_swa(self.swa)
```

**And the arithmetic confirms it:**

```
2816 rows = 256 (SWA_ROWS) + 2560 (compressed)
```

**So `cache` is not a buffer any recipe owns. It is built per step, in torch, from the
**packed** caches that `kv_write` writes:**

* `swa` (256x528 u8) unpacks to the 256 sliding-window rows;
* `main` (256x288 u8) plus `index` selects and unpacks the 2560 compressed rows;
* the two concatenate into `cache` (2816x512 bf16);
* and `indices` is built alongside it, from `positions` and from `selected`.

**`decoded_swa` and `decoded_main` -- both 512x512 bf16 -- are the intermediates that
unpacking produces**, which is why they are `kv_write`'s *inputs* rather than its
outputs: they are scratch the caller lends it, 512 rows wide for a 256-row window.

### What this means for the driver

**The seam's per-layer job is three things, and this driver does one of them.**

| step | who | state here |
| --- | --- | --- |
| `kv_write` | recipe, into driver-owned buffers | **not threaded** -- the buffers are never passed |
| unpack + select + concat -> `cache`, `indices` | **torch, on the host** | **not implemented at all** |
| attention to output | recipe, stage 2 | running, on a zero `cache` |

**`unpack_swa` and `unpack_fp4` are torch functions in the served path**, and this
driver deliberately has no HPU torch. They are pure reshape-and-decode over bytes, so
they belong in numpy alongside `mxfp4_lut_bytes` -- **and their definitions are in the
fork, not guessed at.**

**That is the whole of the remaining gap for the attention**: own the cache buffers,
pass them to `kv_write`, unpack and concatenate into `cache`, and build `indices`
from `positions` rather than from the index recipe alone. **Stage 2 does not change.**

## Fixed: the caches are the driver's, and the attention computes

### What was implemented

**The decoder from the fork, in numpy.** `math.py:e4m3_decode` and
`math.py:ue8m0_decode`, verified against their own codebook:

```
0x30 -> 0.500   0x38 -> 1.000   0x3c -> 1.500   0x40 -> 2.000
0x44 -> 3.000   0x48 -> 4.000   0x4c -> 6.000   0xb8 -> -1.000
E8M0: 127 -> 1.0   128 -> 2.0
```

**The same E2M1 codebook as `m_lut`**, which cross-checks both.

**`unpack_swa`**, from `math.py:unpack_swa`: a row is `width` E4M3 bytes, then
`width // 32` E8M0 scale bytes, one scale per 32 values --
`528 = 512 + 16` for a 512-wide row, which is what `swa` is declared as.

**The driver owns the caches.** `_KV_CACHES`, keyed by `(layer, name)`, allocated
on first use: `swa`, `main`, `index`, `latent`, `index_latent`, `decoded_swa`,
`decoded_main`. They are passed into `kv_write` and read back out, which is how a
recipe's in-place mutation reaches the driver at all.

**And an ordering bug on the way:** `kv_write` consumes `kv`, which is stage 1's
`a_kv`, and the driver was running it *before* stage 1. It now runs after.

### The result

```
before   b_attn_out nonzero 0/4096      attn_hidden nonzero 0/5120
after    b_attn_out nonzero 4096/4096   attn_hidden nonzero 5120/5120
         std 1.29265                    std 3.48465, and 25.4 on the second step
```

**Real values with real variance, where there was nothing.**

### And the text is still not coherent

```
prompt 'The capital of France is'   5 tokens
6 tokens in 90393.9 ms
ids  [109738, 100706, 60862, 23089, 31930, 107913]
text ' iombonanadock itertools人心 pant breakthroughs'
```

**"breakthroughs" and "pant" are words.** Something is still wrong, and the
attention being alive removes the largest single suspect rather than the last one.

**What is certainly still incomplete:**

* **the compressed half of `cache` is zeros.** `cache` is 2816 rows and only the
  first 256 -- the sliding window -- are populated. `ARCHIVE.md` builds
  the other 2560 from `_select(value, qr, positions)` and `physical_rows`, and
  neither is implemented. **For a step inside the window that half is genuinely
  empty**, so this is correct for early positions and wrong beyond 256;
* **the engram** at layers 1 and 14, still absent entirely;
* **`indices`'s `selected` half** comes from the index recipe alone, without the
  `physical_rows` mapping the seam applies.

**Each of those is a named gap with a definition in the fork**, which is a different
position from where this started.

---

## THE_CACHE_READ_IS_THE_BUG.md

## The engram is not the cause: the cache read is

### The test that settled it

```
2 layers, engram ON:   pos 0 = 5.45719   pos 1 = 1.99521   pos 2 = 0.08009
2 layers, engram OFF:  pos 0 = 4.26882   pos 1 = 1.83293   pos 2 = 0.05772
```

**The engram accounts for 1.19 of the 5.46 at position 0 -- twenty-two percent -- and the
jump is five-fold without it.**

**And the engram was the obvious suspect and the wrong one**, which is worth stating because
it was reached by a chain that looked sound: the growth starts at layer 1, layer 1 is an
engram layer, therefore the engram. **Layer 1 is also the first layer whose attention has a
cache to read.**

### Layer 0 and layer 1 differ in exactly one thing

**Layer 0's cache is empty.** Its window is empty, its `indices` are degenerate, and the
attention has nothing to attend to -- so its output is a function of the query alone.

**Layer 1's cache holds the token layer 0 wrote.** So layer 1 is the first layer that
exercises `kv_write`'s output, the cache layout, the `indices` the seam produced, and the
sparse attention's actual gather.

**And the growth appears exactly there, at every position**: position 0 goes 0.85 to 5.46
and position 1 goes 0.12 to 2.00 -- **a factor of seventeen**, which is not a subtle
numerical difference.

### And this is why the attention oracle passed

**`sparse_attn` was verified against a torch recomputation and came out at
`max|ref-got| 0.251898` on values of about 3.** That was at **position 0**, with an **empty
cache** -- so the kernel's query path, its scale, its sink and its output layout were all
checked, and **its gather from a populated cache never was.**

**Twenty-two rounds of oracles have tested every component in the state the model is in at
position 0 of layer 0.** This is the first defect that lives in the state that only a second
token produces.

### What to check, in order

**1. `kv_write`'s output layout.** It writes `a_kv` into two tensors; **the cache every later
layer reads is what they hold**, and the seam contract says
`cache = cat(unpack_swa(swa), unpack_fp4(packed))`.

**2. The `indices` the seam produces at position 1.** `get_window_topk_idxs` in the
reference builds a ring of `window_size` slots and marks empty ones `-1`; **a slot index
that is right at position 0 and wrong at position 1 is exactly this signature.**

**3. The cache's own contents against the reference's** -- `a_kv` before the write and the
cache after it, for one position, which is one dump and one comparison.

---

## THE_CACHE_WIRING_IS_CORRECT.md

## The cache wiring is correct, so the contents are not

### The data-flow check, every position

```
pos 0:  swa rows written [0]         this step's row 0  WRITTEN; INDEXED
pos 6:  row 6  WRITTEN; INDEXED
pos 7:  row 7  WRITTEN; INDEXED
pos 8:  swa rows written [0..5]...(9 total)   row 8  WRITTEN; INDEXED
pos 9:  swa rows written [0..5]...(10 total)  row 9  WRITTEN; INDEXED
```

**`kv_write` puts the token at row `position % SWA_ROWS` and the `indices` name exactly that
row, at every one of the ten steps.** The reference's ring is
`oldest = start_pos % window_size + 1` with slot `p % window_size`, **and the driver's
`_window_indices` is the same arithmetic** -- `positions - window + 1 + offsets`, clamped at
zero, taken modulo `SWA_ROWS`.

**So the write and the read agree, and the indices are the reference's.** The wiring is not
the defect.

### What is left is the contents

**`a_kv` goes into `kv_write`, `kv_write`'s two output tensors are the caches, and what every
later layer reads is `cache = cat(unpack_swa(swa), unpack_fp4(packed))`.** Two things can be
wrong with a correct address:

* **what was written there** -- `a_kv`'s value, or the packing `kv_write` performs;
* **what is read back out** -- `unpack_swa`'s inverse of that packing.

**`unpack_swa` and `unpack_fp4` were verified bitwise against the fork's decoders**, and
`a_kv` is stage 1's output, which the stage-1 oracle covered. **But neither was verified
through `kv_write` and back** -- and the composition of a writer and a reader that are each
right about their own half is exactly where a defect hides from two separate tests.

### And this is why the attention oracle agreed at position 0

**`sparse_attn` was recomputed in torch at `max|ref-got| 0.251898` on values of about 3 --
at position 0, where the cache holds one row that was just written.** The kernel's query
path, scale, sink and output layout were all correct there.

**So the oracle to run is the same one at position 1**: dump `cache`, `indices`, `query` and
`b_attn_out` at a step with a populated cache, and recompute the gather in torch. **If it
agrees, the kernel is right and the contents are wrong; if it disagrees, the read is.**

**One dump and one recomputation, at the one position where the cache has something in it.**

---

## THE_COMPRESSED_KV_IS_SHARED.md

## The compressed KV is produced by four layers and shared by the rest

### What the vendor's config says and the reference confirms

```json
"kv_source_layers": [2, 8, 14, 20],
"index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
"candidate_source_layer": 20,
```

```python
## inference/model.py
self.owns_k = layer_id in args.kv_source_layers
self.is_candidate_source = layer_id == args.candidate_source_layer
self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
self.is_kv_source = is_backbone and layer_id in args.kv_source_layers
self.is_index_source = is_backbone and layer_id in args.index_source_layers
```

**and the comment above line 618 states it outright:**

> *"`compress_ratio > 0` does not mean the layer compresses its own KV: only
> `kv_source_layers` do."*

**So of the thirty-eight layers with a nonzero `compress_ratio`, four compute the compressed
KV and the rest read it.** The same for the index: eight layers, and the candidate
pre-filtering is anchored on layer 20.

### And the driver does not implement it

**`grep kv_source|index_source|candidate_source` over the driver returns nothing.** The
compressed half of `cache` is 2560 zero rows, marked `-1`, and has been since it was first
described.

**This is a real architectural feature that the driver is missing, and it is not the cause of
the current symptom** -- because `window_size` is 128 and the prompt is nine tokens, so the
compressed slots are never read. **`compress_ratios` puts the first nonzero at layer 2, which
is also the first `kv_source_layer`, and neither is reachable inside a 128-token window.**

**It matters for anything longer than 128 tokens, which is the next thing the driver will be
asked to do.**

### The lesson, which is the same one as `route_scale` and shorter

**The vendor's `inference/config.json` is the file the reference reads, and it has keys the
checkpoint's `config.json` does not.** Two of them have now been found by reading it after
`route_scale`: these three, and `hc_eps`/`hc_sinkhorn_iters`, which the recipes appear to
absorb.

**A config file that the code reads and the checkpoint does not carry is a place where a
missing feature is invisible**, because nothing raises and the default is a smaller model.

---

## THE_CONFIG_IS_CONFIRMED.md

## The reference printed its own `ModelArgs`, and every value matches

### The dump

**`generate.py` prints `args` after building it from `inference/config.json`, and the run
produced it:**

```
ModelArgs(max_batch_size=4, max_seq_len=4096, temperature=0.0, dtype='fp8',
  expert_dtype='fp4', vocab_size=129280, dim=5120, moe_inter_dim=2304, n_layers=40,
  n_mtp_layers=3, n_heads=64, n_routed_experts=384, n_shared_experts=1,
  n_activated_experts=6, score_func='sqrtsoftplus', gate_temp=1.0,
  norm_topk_prob=True, route_scale=1.5, swiglu_limit=10.0, q_lora_rank=1280,
  head_dim=512, rope_head_dim=64, norm_eps=1e-20, o_groups=8, o_lora_rank=1024,
  window_size=128, compress_ratios=[0,0,2,2,...], kv_source_layers=[2,8,14,20],
  index_source_layers=[2,8,14,20,24,28,32,36], compress_rope_theta=160000,
  original_seq_len=65536, rope_theta=10000, rope_factor=16, beta_fast=32,
  beta_slow=1, index_n_heads=32, index_head_dim=128, index_topk=512,
  candidate_source_layer=20, candidate_topk_blocks=2048, candidate_block_size=8,
  hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-06, engram_layer_ids=[1,14],
  engram_num_embeddings=[384006168,384016682], engram_max_ngram_size=4,
  engram_vocab_size=16000000, engram_n_heads=8, engram_head_dim=256,
  engram_pad_id=2, engram_compressed_vocab_size=99092, ...)
```

### What it settles

**`route_scale=1.5`.** The value this session has now been wrong about in both directions --
first 1.5 from a session note, then 1.0 from the checkpoint's config, then 1.5 again from the
vendor's config -- **is printed by the program itself.** The driver now agrees.

**And everything else matches**: `n_activated_experts=6`, `swiglu_limit=10.0`,
`hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-06`, `norm_eps=1e-20`,
`window_size=128`, `engram_layer_ids=[1,14]`, `engram_n_heads=8`, `engram_head_dim=256`,
`engram_compressed_vocab_size=99092`, `rope_theta=10000`, `rope_factor=16`,
`beta_fast=32`, `beta_slow=1`, `original_seq_len=65536`, `index_topk=512`,
`compress_ratios` with the first nonzero at layer 2.

**So the configuration is not the defect any more.** Every constant the driver hardcodes has
now been read back from the program that uses them, in one line, from the run itself.

### And it is the first artifact in this session that was not written by me

**Twenty-three oracles, all written by the same hand as the code they check, all passing.**
This one line of output is the first independent statement of what the model is -- and it took
four CUDA adaptations, a sharded loader, and a byte-copy workaround for a missing fp4 kernel
to obtain.

---

## THE_DEVICE_CONTEXT_IS_CUMULATIVE.md

## The device context is cumulative, so calling it twice leaves the first one in place

### The mechanism

```python
## torch/utils/_device.py
class DeviceContext:
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _device_constructors() and kwargs.get("device") is None:
            kwargs["device"] = self.device
        return func(*args, **kwargs)
```

**Every tensor constructor goes through this, and it fills in `device` from the context it
was pushed with.** The context installed at import time on this host is `cuda`.

**`torch.set_default_device("cpu")` does not replace it -- it pushes another.** The traceback
after calling it shows **two nested `_device.py:116` frames**, and the outer one passes the
call inward to the inner one, which is still cuda.

**So the fourth CUDA assumption is not a call to `torch.cuda` at all.** It is a mode on the
torch function stack, installed before any of my code runs, and the only way to remove it is
to change what the context *does*:

```python
_dev.DeviceContext.__torch_function__ = (
    lambda self, func, types, args=(), kwargs=None: func(*args, **(kwargs or {}))
)
```

### The through-line

**Three attempts, three failures, and each one was a correct-looking intervention applied to
the wrong object:**

* `torch.cuda.set_device` -- right function, wrong process;
* `runpy.run_path` -- right way to run a script, and it does not fix `sys.path`;
* `set_default_device("cpu")` -- the right function, and it *adds* rather than replaces.

**And the same pattern has now cost this session `route_scale` twice** -- once from a session
note rather than the config, once from the checkpoint's config rather than the reference's.

**A patch that changes a name, or adds a layer, is not a patch that changes a mechanism.**

---

## THE_DEVICE_WAS_OCCUPIED.md

## The device was occupied for eleven hours, and every bisection measured that

### What was running

```
1068950  09:56:48  514324  /opt/habana-venv/bin/python -u /home/user/inproc_compile.py \
                            /tmp/stage1.json --library .../libSynapse.so --layer 3 --want a_query,a_kv,a_qr
1057487  11:26:48  503888  /opt/habana-venv/bin/python -u /home/user/inproc_compile.py ...
```

**Two `inproc_compile.py` jobs, nine hours and fifty-six minutes, and eleven hours and
twenty-six minutes.** They are the ones that produced the layer-0 `a_query`/`a_kv`/`a_qr`
oracles in the earlier rounds -- **launched, left running, and forgotten.**

### And `synDeviceAcquireByDeviceType` is exclusive

```
##: ``synDeviceAcquireByDeviceType`` is exclusive: a second call in the same [process fails]
```

**Which this session's own docstring said**, in the file this session wrote.

**So for eleven hours every `json_tests` invocation has been running against an occupied
device, and `recipe_manager.cpp:304 ... Can not compile graph` has been reporting that
rather than anything about the graphs.**

### What that invalidates

**Every bisection result from the later rounds.** Specifically:

* **"8 heads works, 16 fails, 32 fails, 64 fails"** -- the eight-head case happened to be
  the one that got the device, or did not, depending on timing;
* **"the same two kernels pass in isolation"** -- a two-node declaration compiled once and
  failed the next time, which is the measurement that should have caught this and was
  read as the graph being at fault;
* **and the three-node subgraph "now consistent and still failing"** -- consistency of the
  declaration was real; the compile result was the device.

**The two bugs found in this window are still real, because they were found by reading
the artifacts rather than by compiling them**: `weights.attn_sink` was declared eight at
sixteen heads, and `build_stage2_spec.py` wrote `query` as `1x8x512` by hand while
dropping the block's. **Those are visible in the text and do not depend on a device.**

### The lesson, and it is the same one as `GC_KERNEL_PATH`

**A shared resource makes a measurement non-reproducible, and the failure is generic.**
`GC_KERNEL_PATH` unset gives `Can not compile graph`; a taken device gives `Can not compile
graph`. **Both are indistinguishable from a bad graph, and the README already warns that
one of them is silent.**

**So the first question before any compile is not "does this graph work" but "is the
device mine".** That check is one `ps`, and it took eleven hours and fourteen rounds.

### Now

```
run 1: FAIL   run 2: FAIL   run 3: FAIL
```

**Deterministic**, on a free device, with the same declaration. **Which means the two-node
declaration that "passed" earlier genuinely fails now and something about it differs from
what passed -- and that difference can now be found by diffing two artifacts rather than
by watching a result change between runs.**

---

## THE_DRIVER_IS_ONE_RANK_OF_EIGHT.md

## The driver is one rank of an eight-way model

### The finding

```
EXPERT_PARALLEL = 8
RANK = 0
HEADS // ATTN_TP = 8        # 8 heads of 64
```

**The recipes were built for `attn_tp_size = 8`.** `load_real_weights.slice_for_rank`
says so in its own docstring:

> *"The recipes were built for `attn_tp_size = 8` and the checkpoint is the unsharded
> model, so every head-indexed tensor is cut and every latent-indexed one is not."*

So a single run of this driver computes:

* **8 of 64 attention heads**, with `wo_b` sharded so each rank produces *its share* of
  the output projection -- **a partial sum that needs an all-reduce**;
* **6 experts out of 48**, where the model has 384 -- because `host_topk` is deliberately
  restricted to the rank's own span:
  `keep[..., local:local + span] = scores[..., local:local + span]`, with the note that
  *"a real EP8 serving step instead routes the token to whichever rank owns the selected
  experts, and that all-to-all is the part this driver does not do"*.

**Every sublayer contribution is therefore about an eighth of what it should be, in every
one of forty layers.**

### Why every component verified anyway

**Because they all are correct.** The rope table is the right shape. `sparse_attn`
reproduces to `0.251898` on values to 3. The routed experts match to four digits. The
shared expert matches to `0.99944`. `hc_post` is exact. The head matches to `0.029673`
with the same argmax. The engram's hash is bitwise-identical to two independent
implementations.

**A partial sum is not a wrong sum.** Each rank computes its own share correctly; the
share is just not the model's output. **Twenty rounds of oracles could not have found
this, because there was nothing wrong to find.**

### And it was written down and not acted on

From the round-189 note on `host_topk`:

> *"Selecting within the rank's own span and returning ids local to it is what a
> single-rank step means; a real EP8 serving step instead routes the token to whichever
> rank owns the selected experts, and that all-to-all is the part this driver does not
> do."*

**The same pattern as the router's bias**, which the driver's own comment described as
*"a checkpoint tensor this driver does not load"* for many rounds before it was loaded.

**A comment that states a limitation is not the same as a limitation that is understood.**
Both notes were accurate, both were read, and neither changed what the next round did.

### What it would take

**Either all eight ranks with the all-to-all and the all-reduce**, which is what
`aot_step.py` describes as the served step -- forty runners over one compiled graph,
launched per rank, with the collectives around it.

**Or one rank with a whole-model configuration**: `ATTN_TP = 1` and `EXPERT_PARALLEL = 1`,
so `slice_for_rank` returns the full tensors and the prepared experts hold all 384.
**That needs the recipes rebuilt at those shapes** -- the declarations are not
rank-independent.

**The second is the smaller step and it tests the same thing**: it would make the
single-rank driver a complete model, and the answer to
`'中国的首都是哪里？'` would be `'北京'` or it would not.

### The state of the objective

**The AOT path is integrated and runs. The performance is measured: 8.1 to 8.3 seconds
per forty-layer step. The output is not the model's -- and now there is a reason, which
is that it was never the model's to produce.**

---

## THE_ENGRAM_ALREADY_EXISTED.md

## The engram already existed in the fork, host-side by design

### What I was about to do

**I was one round into writing a third implementation of the engram** -- a numpy
`EngramHash`, then a table lookup, then a gemm, then the gate -- having ported the
reference's `NgramHashState` and verified it bitwise.

**Then I looked in the fork:**

```
python/sglang/srt/layers/engram.py                                  1034 lines
python/sglang/srt/hardware_backend/hpu/dsv4/ARCHIVE.md       75 lines
python/sglang/kernels/ops/embeddings/engram_hash.py                  363 lines
python/sglang/kernels/ops/embeddings/engram_gather.py                 85 lines
python/sglang/kernels/ops/embeddings/engram_gate.py                   76 lines
```

with a public API that is complete:

```python
build_compressed_token_map(tokenizer)          # the same 99092
compute_hash_multipliers(...)
compute_engram_hash_ids(tokens, blocked, pad_id, token_map, multipliers, primes, offsets)
class EngramHasher(nn.Module)                  # the state, across prefill/decode
class _HostTable                               # the 98 GB fp8 table, host memory
class EngramEmbedding(nn.Module)
def engram_gate(x, kv, q_weight, k_weight, eps, clamp_value)
class Engram(nn.Module)                        # forward(x [T, hc_mult, dim], hash_ids)
```

**`Engram.forward` takes `x [T, hc_mult, dim]` -- the 4-copy residual -- and returns
the gated sum, exactly as the reference does.** It is the component, finished.

### And the doc says the host path is not a shortcut

`ARCHIVE.md` is three corrections to an earlier plan, and all three matter:

* **`engram_hash_gather_bf16` does not exist.** The plan named it; a grep finds only
  the plan. *"So the op the plan would wire is not there to wire."*
* **`dsv4/math.py::engram_update` exists and is dead, and is not the model's gate.**
  It takes `active_mask` and omits `clamp_value`; the one in use takes `clamp_value`
  and omits the mask. *"Dropping one in for the other changes the arithmetic."*
* **The six `.cpu()` calls and the host gather are a hardware limitation.** The hash
  carries ~2**46 through xor and modulo, and Gaudi cannot gather with an int64 index.
  *"Nothing about them is obsolete."*

**A file that looks like legacy is the production path, and a plan that looks like a
spec names a function that was never written.**

### Triply verified, by accident

**The port I had already written turns out to be a third opinion.** Its inputs agree
with the fork's own builders, which agree with the reference:

```
compressed size   fork 99092  mine 99092  same True
token map identical: True
multipliers identical: True
primes identical: True
```

**and the hash ids themselves are bitwise identical to the reference's
`NgramHashState`.** So the hash -- the part of the engram with an algorithm in it --
now has three independent constructions that agree.

### The lesson, which is the same one twice

**Two rounds ago I spent two rounds deriving the cache-threading fix that
`ARCHIVE.md`, in this same directory, already documented.** This round I
spent one round re-deriving an engram that `layers/engram.py` implements completely,
with a doc explaining why it is where it is.

**The fork is not only the thing being ported; it is the record of the port.** Before
implementing a component, the question to ask is not *"what does the reference do"*
but *"does the fork already do it"* -- and there is a document convention in
`dsv4/` that answers that, including for the parts that are deliberately not ported.

---

## THE_ENGRAM_GATE_IS_IDENTICAL.md

## The gate is identical, so the six-fold is in the value

### Line for line

```python
## the reference, inference/model.py:Engram.forward
kv = self.wkv(self.embed(hash_ids).flatten(-2))
key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
key = key.float().unflatten(-1, (self.hc_mult, self.dim))
weight = self.q_weight.float() * self.k_weight.float()
h, eps = x.float(), self.eps
rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
```

```python
## devtools/hpu/aot/engram_step.py::engram_gate
key, value = kv.split([hc_mult * dim, dim], dim=-1)
key = key.float().unflatten(-1, (hc_mult, dim))
weight = q_weight.float() * k_weight.float()
h = x.float()
rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
    key.square().mean(-1) + eps)
dot = (h * weight * key).sum(-1) * rstd * dim ** -0.5
gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
```

**The same eleven expressions.** And the question that was worth asking -- whether the four hc
copies get the same value or one weighted by each copy's mix -- is answered by the
reference's own `unsqueeze(-2)`: **it broadcasts, so every copy gets the same `gate * value`,
which is what the fork does.**

### So it is the value

**`value` is the last `dim` of `wkv(emb.flatten(-2))`**, and it is added unnormalised. **Its
magnitude is whatever the weights make it**, and a factor of six there is a factor of six in
the residual.

**The two candidates are the embedding lookup and the `wkv` matmul**, and both are
host-side:

* **the lookup** -- `ParallelEngramEmbedding`, per-row fp8 with a per-`head_dim`-block scale;
* **`wkv`** -- a `(25600, 6144)` fp8 weight with a per-32x32 block scale, chunked at 2048
  rows to avoid materialising 655 MB.

**The scale layout for `wkv` reads correctly**: `scale.reshape(800, 192)`, repeated 32 times
along the weight rows and applied per 32-column block -- which is the `((out+31)//32,
(in+31)//32)` layout `Linear` builds. **But "reads correctly" is what the last six shape
bugs also looked like.**

### The oracle

**Dump `emb`, `kv` and `gate` at layer 1 for position 0, and recompute `wkv` in torch from
the checkpoint's own tensors.** That is the method that settled the routed experts and the
shared expert -- **a factor of six against a recomputation from the same checkpoint is
either in the dequant or in the transcription, and nothing else is left.**

**And `value`'s own rms at layer 1 is the single number that says which**: if the oracle
agrees with the recipe and both are six times the reference's expectation, the weight's
dequant is wrong; if they disagree, the transcription is.

---

## THE_ENGRAM_IS_SIX_TIMES_TOO_LARGE.md

## The growth starts at layer 1, and layer 1 is an engram layer

### The trace, by layer count

```
layers   pos 0       pos 1       pos 2       pos 3
  1     0.84888     0.11948     0.05146     0.08860
  2     5.45719     1.99521     0.08009     0.12991
  4     7.31766     1.85101     0.07967     0.12904
  8    11.58346     1.56641     0.49732     0.18051
 40  9658.49       2.85        2.21        2.35
```

**One layer is healthy.** Position 0 is 0.85 and the rest are 0.05 to 0.12 -- larger at the
first position, which is what an attention over a single token would give, and **within an
order of magnitude of the others.**

**Two layers is not.** Position 0 goes 0.85 to **5.46** -- a factor of 6.4 in one layer --
and position 1 goes 0.12 to **2.00**, a factor of 17.

**And layer 1 is `engram_layer_ids[0]`.** The config's engram layers are `[1, 14]`, and the
jump is exactly there.

### What that means, and what it does not

**It means the engram's contribution is roughly six times too large, or its gate is.**
`Engram.forward` adds `gate * value` to all four copies of the residual; **a six-fold error
in that term is a six-fold error in the residual at every position**, and position 0 --
which has the least other signal to dilute it -- shows it most.

**It does not mean the engram should be off.** Turning it off was measured: the output went
from `'TransformerSuite'` to `'aaccepts_20aca'`. **The engram carries most of what the
model knows; it is carrying it at the wrong amplitude.**

**And it explains the saturation.** A residual that is six times too large at layer 1 is
compounded by thirty-nine more layers; **the flat 49.5 logits on a 35-token prompt are what
that residual looks like after the final norm has divided it back down.**

### Where the six-fold could come from

**`engram_gate` is transcribed, `Engram.forward` adds `gate * value` to all four copies,
and the gate is a sigmoid.** Three candidates:

* **the value's magnitude** -- the lookup and the per-head projection;
* **the gate** -- a sigmoid whose argument is scaled wrongly sits near 1 instead of near
  0.5, which is a factor of two and not six;
* **the addition to all four copies** -- if the reference adds to copies weighted by the
  mix rather than uniformly, a gate near 0.5 added four times unweighted is twice the
  intended contribution.

**The third is the one to check first, because it is the one that is not a transcription.**
`Engram.forward`'s docstring says "adds `gate*value` to all 4 copies"; **whether the
reference adds the same value to each copy or the same value scaled by each copy's mix is
one line of the reference and decides a factor of four.**

---

## THE_ENGRAM_WORKS_AND_THE_STEP_IS_HOST_BOUND.md

## The engram works, and the step is host-bound

### The engram is not a candidate

```
engram ON:   'Transformer':14.75  'The':14.00  'Literal':13.88
             text 'TransformerSuiteKaheneraaprianos'
engram OFF:  'a':11.39  '\\x':11.30  'c':11.29  ':' 11.11  ' ':10.65
             text 'aaccepts_20aca'
```

**With the engram off the output is not worse, it is gone** -- `'\\x'` and `'aaccepts_20aca'`
against `'Transformer'` and `'Suite'`. **The engram carries most of what the model knows
about what comes next, and it is working.**

**And `'Transformer'` is the top token for "What is the capital of France?"** -- wrong, and
a real word with a real distribution behind it.

### And the step takes the same time at 64 heads as at 8

```
  40-layer step: 8171.9 ms
  1 tokens in 207825.6 ms (207825.6 ms/token)
```

**8.17 seconds.** The same number as the 8-head, 48-expert run, which was 8.1 to 8.3.

**That cannot be the device.** Eight times the attention heads and eight times the experts
is eight times the arithmetic; if the device were doing the work the number would move.
**So the step is bound by the host side** -- the per-layer prepare, the expert gather out
of 384, the engram's hashing and table lookups, and the staging -- **and the device is
being handed small pieces and waiting.**

**Which also means the 207.8 s/token is not a per-token cost.** It is one prefill of nine
tokens plus the one-time preparation of 384 experts over forty layers, and **the marginal
cost of a token is the 8.17 s step.** Both numbers are honest and they measure different
things; **the second is the one that would change with a real serving loop.**

### What that says about the objective

**"Measure its performance" now has an answer with a meaning**: 8.17 s per forty-layer
step for the whole model on one process, and **the measurement also says where the time
goes, which is the host rather than the device.**

**The performance is not yet a serving number and cannot be**, because a serving loop
would keep the weights bound and batch the collectives. **But it is no longer a number
about a rank** -- it is the whole model, and the bottleneck is identified.

---

## THE_FP4_WEIGHTS_DID_NOT_LOAD.md

## The fp4 weights did not load, and `load_state_dict` said so and continued

### What the first run actually did

**The model constructed, the state dict went in, and the run completed with exit code 0.**
The log's only complaints were these, one per fp4 expert:

```
While copying the parameter named "mtp.2.ffn.experts.122.w1.weight", whose dimensions in
the model are torch.Size([2304, 2560]) and whose dimensions in the checkpoint are
torch.Size([2304, 2560]), an exception occurred :
  ('"copy_" not implemented for \'Float4_e2m1fn_x2\'')
```

**Every dimension matches and the copy still fails**, because `copy_` has no CPU kernel for
`Float4_e2m1fn_x2`. **`load_state_dict` logs that, keeps going, and returns.** So the model
ran to completion with **uninitialised experts** -- and the output it produced would have been
garbage that looked like a result.

**This is the same failure the whole session has been about**: an instrument that reports a
problem in a form that looks like progress. **A model that loaded 96,085 tensors and skipped
the experts is a model that loaded nothing that matters.**

### The fix, and why it is the right one

**The fp4 parameters and the checkpoint tensors hold the same bits.** `Float4_e2m1fn_x2` is a
packed dtype -- two values per byte -- and the only thing missing is the typed `copy_`. So the
bytes are copied instead:

```python
param.data.view(torch.uint8).copy_(value.view(torch.uint8))
```

**`load_state_dict` is replaced with one that partitions the state dict by dtype, loads the
typed parameters the normal way, and byte-copies the fp4 ones.** No arithmetic, no
dequantisation, no rounding -- the same bytes the checkpoint holds.

### What this says about the output either way

**If the first run's token had been fed back as a comparison, it would have been a comparison
against a model with random experts.** That is worth stating plainly because it was one step
away from happening: the run exited 0, printed `I'm DeepSeek`, and generated.

**The three adaptations the reference needs are now each a real incompatibility rather than a
guess**: CUDA device context, the vendor's file naming, and a missing CPU kernel for fp4.

---

## THE_HEAD_WAS_AVERAGING.md

## The head was averaging the residual copies, and `bind` made the fix invisible

### Two facts, and the second is why the first took two attempts

**1. `recipe_lm_head.spec` collapses the residual with its `ones` input:**

```
tensor ones      1x1x4     bf16
node batch_gemm ones,hidden -> collapsed
```

so `collapsed = sum_c ones[c] * hidden[c]`. **The reference collapses with the
*previous sublayer's* mix:**

```python
collapsed = (residual.float() * previous_pre.unsqueeze(-1)).sum(1)
```

and `previous_pre` is the last layer's `ffn_pre` -- **exactly the `pre_mix` the step
loop already carries**. `bind_constants` was binding `ones` to all-ones, so the head
was **averaging four copies uniformly** instead of mixing them.

**2. `launch` leaves bound tensors alone.** From its own docstring:

> *Tensors already `bind`-ed are left alone: their device memory holds the value from
> the bind, and re-copying them per launch is the cost binding exists to avoid.*

```python
if tensor.name in self._bound or tensor.name not in moved:
    continue
```

**So passing the real mix for a name that had been bound changed nothing** -- the first
attempt at this fix produced **byte-identical output**, and that is exactly what the
runner was designed to do.

### The result

```
before   top5 ' Fund' 12.81  ' Irving' 12.16  ' Tiny' 12.06  ' kos' 12.05  ' zero' 11.89
after    top5 ' M'    25.44  ' z'      15.58  ' m'    15.38  ' h'   14.60  ' Fall' 14.31
```

**The best logit goes from 12.81 to 25.44** -- a drop of 12.6 nats in entropy, from a
near-uniform distribution over 129280 tokens to a confident one. **Every previous
measurement in this session was made through a head that was averaging the residual
copies**, and a flat distribution was read for many rounds as "the model computes but
is numerically wrong".

### What is a class of bug, not a bug

**Any name in `_ONES` or `_FILLED` is frozen for the whole run.** For `pa_ones`,
`pf_ones` and `scale` that is correct -- they are constants. **For the head's `ones` it
was not**, because the spec uses one name for two different things: a constant ones
vector in the layers and the mHC mix at the end.

**The general hazard**: a `bind` is invisible at the call site. `launch` accepts an
override, checks its length, and silently ignores it. **A per-step value for a bound
name is accepted and discarded**, and the only symptom is that the output does not
move -- which is the same symptom as a wrong hypothesis.

### And the token is still not the right one

```
ids  [373, 35701, 41099, 67839, 35701, 40629]
text ' Maras Dip听的aras揽'
```

**`' M'` at 25.44 is not `' Paris'`, and the continuation is single letters and CJK
fragments.** The distribution is now sharp, which means the head is doing its job;
**what feeds it is still wrong.** But every prior conclusion about the residual --
including the one that said the mHC gates were fine and the one that said the engram
could dominate -- was drawn through this averaging collapse.

## And the same bug was almost made in the layers, where it is not one

**`pa_ones` and `pf_ones` look exactly like the head's `ones`:**

```
stage1:  tensor pa_ones 1x1x4 f32   node batch_gemm pa_ones,pa_weighted -> pa_collapsed_f32
stage2:  tensor pf_ones 1x1x4 f32   node batch_gemm pf_ones,pf_weighted -> pf_collapsed_f32
lm_head: tensor ones    1x1x4 bf16  node batch_gemm ones,hidden -> collapsed
```

**and the reference's two calls look like the same operation:**

```python
x = self.hc_pre(x, pre_mix)      # attention, previous layer's ffn_pre
x = self.hc_pre(x, attn_pre)     # FFN, this layer's attn_pre
```

**So the mixes were supplied for `pa_ones` and `pf_ones` too -- and the best logit fell
from 25.44 to 13.41.**

**The difference is one node.** In the layers the copies are weighted *before* the
gemm:

```
node mult_fwd_f32 pa_x_f32,pa_pre3 -> pa_weighted
node batch_gemm   pa_ones,pa_weighted -> pa_collapsed_f32
```

so `batch_gemm(ones, weighted)` already **is** `sum_c pre[c] * x[c]`, and supplying the
mix as well multiplies by it twice. **The head has no `mult_fwd` before it:**

```
node batch_gemm ones,hidden -> collapsed
```

**so there the mix can only enter through `ones`.**

**Both are the reference's `(residual * previous_pre).sum(1)`; they differ only in
which side of the gemm the weighting is written on.** The measurement -- 25.44 down to
13.41 and back to 25.44 -- is what settled it, and the reverted code carries the
comparison in the comment so the next reader does not have to rediscover it.

---

## THE_HIDDEN_NORM_IS_NOT_A_HEALTH_METRIC.md

## The hidden norm is not a health metric, and the shared expert was never large

### Two corrections in one measurement

```
w1: (2304, 5120) fp8, scale (72, 160)   dequant rms 0.019829
w2: (5120, 2304) fp8, scale (160, 72)   dequant rms 0.021225
w3: (2304, 5120) fp8, scale (72, 160)   dequant rms 0.020652
n2 rms 0.125632
gate rms 0.2435   up rms 0.2116   prod rms 0.0293
down rms 0.0289   max 0.1364
```

**The shared expert is 0.0289**, from the same checkpoint tensors, in torch, through the same
`dequantize_block_fp8` the driver uses. **The `10.68` came from `/tmp/dumpG/n2.npy`, a dump
taken rounds earlier when the model was in a different configuration.** The current `n2` has
rms 0.126 and produces 0.029.

**That is round 218's error again, one round after writing it up**: a comparison against a
stale artifact, in the same directory shape, with the same symptom of a plausible wrong
number. **`localize_shared.py` reads `/tmp/dumpG`; the dumps used for the last four rounds
are `/tmp/dA`.**

### And the 5.46 was never a problem

**`|hidden|` is the head's input -- all four hc copies -- and the mHC exists to give the four
copies different roles.** A model designed that way *expects* one copy to be much larger than
the others; that is what the mix is for.

**The evidence was there and was ignored**: `logits rms` is 2.5 to 4.7 at **every** position,
and `|collapsed|` was 3.93 at layer 39 with the head matching a recomputation to 0.029673.
**A residual whose collapsed form and whose logits are both normal is not exploding.**

**The right metric is the collapsed hidden or the logits, not the norm over the copies.**

### What that leaves

**Layer 1's attention is 0.19, its engram is 0.33, its shared expert is 0.029, and its routed
experts were verified to four digits.** So the five-fold growth in `|hidden|` is the mHC
moving the stream between copies -- **which is the mechanism working, not failing.**

**And the model still answers `'Ll'` to "The capital of France is".** So the defect is real
and is somewhere the last six rounds have not looked: **not the attention, not the cache
wiring, not the engram, not the FFN's magnitude.** What is left is the *composition* --
`hc_pre`/`hc_post`'s mix at layer 1 and beyond, which has only ever been verified at layer
0 where the mix is the identity.

---

## THE_LUT_AND_THE_OPERATOR.md

## The LUT, and the operator it feeds

### The LUT, found

`hpu/moe.py` had it the whole time:

```python
## The 128-entry table the kernel reads as raw bytes: the sixteen FP4 encodings
## written as E4M3 bytes, repeated.
_MXFP4_FP8_E4M3_BITS = (
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC,
)

source = torch.tensor(_MXFP4_FP8_E4M3_BITS * 16, dtype=torch.uint8).view(
    torch.bfloat16
)
```

**256 bytes viewed as 128 bf16 -- exactly the recipe's `m_lut 128 bf16`.** The
sixteen bytes are the E2M1 codebook written as E4M3; decoded at E4M3's bias of 7
they are `0, 0.5, 1, 1.5, 2, 3, 4, 6` and their negatives, repeated sixteen times
so the tensor is a 256-byte buffer.

`m_lut: 256 B bound to stage3[0]` -- the right size, bound.

### And it changed nothing, which is the real finding

**The output is identical to four decimal places with the codebook and with a
constant 0.001 in its place.** That is not a LUT that does not matter; it is a LUT
whose consumer is not doing what the recipe says. And `moe.py` says exactly that,
in a comment about this operator:

> *"The prepared operator is off by default. **A serve that used it is incoherent
> on this model** and a serve that does not is coherent, at the same pool size, so
> **the layout itself is the trigger**; it need only move a layer by a rounding for
> twenty of them to flip the greedy decode."*

> *"It is also slower and larger than the operator it replaces -- 0.333 ms against
> 0.199 ms per decoded token -- and stays in the tree, behind the flag, because the
> layout tests and the equivalence probes are the only description of the vendor's
> stream that this fork has."*

```
_PREPARED_MOE_ENV = "SGLANG_HPU_DSV4_PREPARED_MOE"
_PREPARED_MOE = os.environ.get(_PREPARED_MOE_ENV, "0") == "1"     <- off
_PREPARED_OP = "custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2"
```

**Stage3 is built on `custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2`. The
project's own audit measured the prepared layout as incoherent on this model and
ships the generic operator instead.**

### What that means for the token

**The token is real in the sense that it comes from real weights, a real embedding
and 40 real layers. It is not the model's token, and now there is a specific reason
rather than a suspicion**: the MoE in the recipe uses a weight layout this fork has
already measured as numerically wrong, and the LUT changing nothing is the
signature of that -- a decode table whose values do not reach the arithmetic.

**The fix is not the LUT.** It is to build stage3 on the generic
`mixed_experts.mxfp4_fused_weights` path that the project serves, or to take the
prepared layout seriously enough to find the defect its audit found. **Either way
the answer is written down in `moe.py`, which is where I should have started.**

---

## THE_MHC_MIX_IS_COMPLETE.md

## The mHC's mix is complete: the Sinkhorn is a node

### `hc_eps` and `hc_sinkhorn_iters` are not driver constants

**They looked like two missing parameters** -- the vendor's config carries
`hc_sinkhorn_iters: 20` and `hc_eps: 1e-06`, and neither appears in the driver. **They are
not missing because they are not the driver's to set:**

```python
## inference/model.py
return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult,
                         self.hc_sinkhorn_iters, self.hc_eps)
```

**and the Sinkhorn is a kernel, present in stage 2:**

```
164: node custom_deepseek_v4_sinkhorn4_gaudi2 pf_comb16 -> pf_comb_out
```

**So the doubly-stochastic normalisation of `comb` happens on the device, inside
`hc_split_sinkhorn`'s replacement, with the iteration count and epsilon the compiled kernel
carries.** The driver supplies `hc_ffn_fn`, `hc_ffn_scale` and `hc_ffn_base` and the kernel
does the rest.

**This is the same shape as `hc_mult`: a value that looks like a parameter of the host code
and is actually baked into a node.**

### What that means for the list of remaining suspects

**Every part of the composition now has a node or a verified host function:**

| piece | where it lives |
| --- | --- |
| `hc_pre`'s collapse | `recipe_mhc_pre.spec` / the wrapper nodes |
| `hc_post`'s `value*post + mixed` | verified exact at layer 0 |
| the mixes `pre`/`post`/`comb` | `control_gemv_rrms` in stage 2 |
| `comb`'s doubly-stochastic form | `sinkhorn4`, stage 2 line 164 |
| the final collapse and the head | verified to `0.029673`, same argmax |

**So the composition is not missing a piece.** If it is wrong it is wrong in a value, and the
reference is the only thing that can say which -- **which is why it is being run.**

---

## THE_MODEL_IS_NOT_READING.md

## The model is not reading its context

### The measurement

`--show-top5` decodes the five best candidates to text:

```
'The capital of France is'  ->  'dock'  '马达'  '人心'  'alar'  'ien'
'2 + 2 ='                   ->  '提到'  'ard'  ' ..\n'  ' hereto'  '西山'
```

**`2 + 2 =` should put a digit, or `4`, or at least an arithmetic continuation in the
top five. It puts `提到` -- Chinese for "mentioned" -- first.**

**Every component has been verified in isolation**: the decoders bitwise against the
fork, the routing against the reference, the composition node for node, the gates in
`[0,2]`, the attention producing `std 1.29` where it was zero, the layers changing
their input where they were an identity.

**And the model cannot answer a question whose answer is in its prompt.**

### What that eliminates

**This is not a precision problem.** A model that is 99% right and 1% wrong answers
`2 + 2 =` with something arithmetic, because the computation is dominated by the
right parts. **A model that answers it with an unrelated Chinese noun is not
computing the task at all.**

**So the error is upstream of everything measured so far, and it is in the one thing
that carries information *between positions*.**

### What carries information between positions

| | state |
| --- | --- |
| the KV cache | threaded, non-zero, accumulating across steps |
| `indices` | the right shape and the right membership |
| the rope table | matches `rotary_table`'s construction |
| **the cache's *contents* and the *slot* they went into** | **not verified** |

**`kv_write` takes `slots` and `rows`.** From the recipe:

```
tensor slots 1 i32 13
tensor rows  1 i32 14
node custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2 \
     main,index,latent,index_latent,slots,rows,decoded_main -> fp4_layout
```

**The driver passes `rows` and does not pass `slots` at all**, so `slots` is a zeroed
section and every write targets slot 0 -- while `swa` is written through a different
node whose ring is keyed on `positions`. **Whether the row a query's `indices` point
at is the row its KV was written to has never been checked**, and if they disagree,
every attention reads another token's data: a model that sees a jumble of positions
and answers with a jumble of tokens.

### The measurement to make next

**Read back `swa` and check that the row written at step `p` is the row `indices`
points at for step `p`.** Both are available: the cache is in `_KV_CACHES` and
`indices` is built in `run_layer`. **That is a comparison of two tensors, not a
search** -- and it is the first check in this stretch that tests whether the model's
*data flow* is coherent rather than whether each piece computes.

---

## THE_MOE_IS_NOW_GLOBAL.md

## The MoE is now the model's, and the attention is what is left

### The change

**Two flags' worth of behaviour, one of them a real fix:**

```python
def prepare_all(checkpoint, weight_map, layer):
    """Every one of the 384 experts, for a single-process whole-model step.

    The experts are gathered per step, so only the six selected are ever on the
    device; the rest live in host memory. That is what makes a whole-model MoE
    possible on one device at all.
    """
    return _prepare(checkpoint, weight_map, layer, list(range(N_EXPERTS)))
```

**and the routing stops masking to a rank's span:**

```python
expert_ids, router_weights = host_topk(
    logits, local=RANK * (N_EXPERTS // EXPERT_PARALLEL),
    span=0 if _ALL_EXPERTS[0] else N_EXPERTS // EXPERT_PARALLEL, bias=bias)
```

**Why it fits on one device**: the experts are gathered per step, so the device only
ever holds the six selected -- about 180 MB. **All 384 are 4.5 GB of packed weights per
layer and 180 GB over forty, which is host RAM, and the host has 740 GB.**

### The result

```
top5 ':':12.79  'able':11.94  '.':11.90  ':\n':11.84  'ed':11.79
text ':èd8a: Mentrou'
```

**Wrong, and different in kind.** `'able'`, `'ed'`, `'Mentrou'` are English word
fragments; the previous output was punctuation and one `A`. **The MoE was a third of the
problem, and it was 100% missing rather than a third wrong.**

### And the attention is now the only sharded thing left

```
a_query  1x8x512      <- 8 of 64 heads
wo_a     block-diagonal over 8 groups, one head each per rank
wo_b     TP-sharded, so each rank produces a partial sum
```

**The residual is still missing seven eighths of every layer's attention output.** And
unlike the MoE, it cannot be fixed by holding more on the host: **`wo_a` and `wo_b` are
inside `stage2`, and the queries themselves come out of a `wq_b` that the recipe declares
as `(4096, 1280)` -- eight heads' worth.** Eighty more experts is a memory decision; sixty
four heads is a declaration decision.

**So the attention needs either eight processes with the collectives, or the recipes
rebuilt at `attn_tp_size = 1`.** The first is the served shape; the second is a rebuild of
three specs.

### Progress, stated plainly

| | |
| --- | --- |
| the AOT path | integrated, runs, 8.2 s per 40-layer step |
| the routed experts | **now the model's, all 384** |
| the attention | a rank's 8 of 64 heads |
| the shared expert | correct, and in the recipe |
| everything else | verified by recomputation |

**Both remaining defects are the same defect**: a single process computes a rank. **The MoE
could be widened on the host; the attention cannot**, because its sharding is baked into
the shapes the recipes were compiled with.

---

## THE_ORACLE_METHOD.md

## The oracle method, and the attention verified with it

### What the method is

**Dump the recipe's own inputs and output for one layer, recompute the operation in
torch from those same inputs, and compare.** It works whenever the operation is
expressible in torch, which is more often than the reference's file layout suggests:

| component | expressible? | why |
| --- | --- | --- |
| the shared expert | **yes** | fp8, dequantise and apply |
| `sparse_attn` | **yes** | "index gathering + online softmax", K and V the same tensor |
| the routed experts' gemm | **yes** | given the recipe's own `m_decoded13`/`m_decoded2` |
| the routed experts' decode | **no** | the MXFP4 packed layout is the kernel |
| `hc_post`, `hc_gates` | **yes** | pure torch in the fork |
| the engram's hash | **yes** | pure torch/numpy in the reference |
| the rope table | **yes** | arithmetic |

**`--dump-layer N --dump-dir DIR` writes `n2`, `router_logits`, `expert_ids`,
`router_weights`, `qf_value_f32`, `query`, `cache`, `indices` and `b_attn_out`.**

### The attention, verified

```python
scores  = einsum("hd,jd->hj", q, cache[indices]) * 512**-0.5
scores  = scores.masked_fill(indices < 0, -inf)
scores += attn_sink[rank_slice].unsqueeze(-1)
weights = softmax(scores, -1)
o       = einsum("hj,jd->hd", weights, cache[indices])
```

```
valid indices 10/640          <- a 9-token prompt: the window, and 630 slots at -1
q rms 1.376596  cache rms 0.038503  sink rms 0.074774
ref  o rms 0.472093  max 2.994606
got  o rms 0.464469  max 2.984375
max|ref - got| 0.251898       <- 8% on values up to 3, from bf16 rounding
```

**The recipe's `sparse_attn` is the kernel it should be.** Not "non-zero", not
"plausible" -- **the same numbers as an independent computation from the same inputs.**

### And one thing the oracle caught immediately

**`attn_sink` is 64 wide in the checkpoint and 8 wide in the recipe.** The global head
count against a rank's. `load_layer` does that slice with `slice_for_rank`; **a
hand-written oracle does not, and the add is a shape error until it does.** The first
run failed on exactly that, which is the kind of thing an oracle is for.

### What is now verified, and what the oracles say

**Verified by recomputation:** the shared expert (and it is now *in* the recipe),
`sparse_attn`, `hc_post` (exact), the rope table (contract signature), the engram's hash
(bitwise against two independent implementations), the e4m3/e8m0/e2m1 codebooks
(bitwise).

**Still unverified:** the routed experts' MXFP4 decode, which is the one operation with
no torch expression. **Its gemm and SwiGLU can still be checked by handing torch the
recipe's own `m_decoded13` and `m_decoded2`** -- which tests everything downstream of
the decode and leaves only the decode itself.

---

## THE_PIPELINED_PRE_MIX.md

## The mHC mix is pipelined across layers, and the recipes are not

### What the reference does

`inference/model.py:Block.forward`, with its own docstring:

> *"The coefficients a sublayer computes are used by the **next** one -- see
> `forward`."*

```python
residual = x
attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
x = self.hc_pre(x, pre_mix)          # <- the PREVIOUS layer's ffn_pre, passed in
x = self.attn_norm(x)
x = self.attn(x, start_pos, *attn_args)
x = self.hc_post(x, residual, attn_post, attn_comb)

residual = x
ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
x = self.hc_pre(x, attn_pre)         # <- THIS layer's attn_pre
x = self.ffn_norm(x)
x = self.ffn(x, image_mask)
x = self.hc_post(x, residual, ffn_post, ffn_comb)
return x, ffn_pre                     # <- handed to the next layer
```

**and the loop that carries it:**

```python
pre_mix = make_identity_pre_mix(h, hc_mult)      # one-hot on copy 0
for i, layer in enumerate(self.layers):
    h, pre_mix = layer(h, start_pos, pre_mix, image_mask)
```

**So the attention of layer N collapses the stream with the mix that layer N-1's FFN
computed.** The mix is a one-step-delayed feedback signal, not a per-layer quantity.

### What the recipes do

```
stage1.spec:58   node mult_fwd_f32  pa_x_f32,pa_pre3 -> pa_weighted
```

**`pa_weighted = pa_x_f32 * pa_pre3`** -- the collapse multiplies by the pre that this
same stage just derived from `h`. Stage1 has no input for a mix, so it cannot use the
previous layer's even in principle.

**Same for stage2's `pf_*`.**

### What the full mHC is, for the rebuild

`inference/kernel.py:hc_split_sinkhorn`:

```
pre[j]  = sigmoid(mixes[j]        * scale[0] + base[j])          + eps
post[j] = 2 * sigmoid(mixes[j+hc] * scale[1] + base[j+hc])
comb    = softmax(mixes[2hc + j*hc + k] * scale[2] + base[2hc + j*hc + k], -1) + eps
comb    = comb / (comb.sum(-2) + eps)
repeat sinkhorn_iters-1 times:
    comb = comb / (comb.sum(-1) + eps)
    comb = comb / (comb.sum(-2) + eps)
```

with `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`, and the projection's
input normalised once per token:

```python
x = x.flatten(2).float()
rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
mixes = F.linear(x, hc_fn) * rsqrt
```

**`custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2` and
`custom_deepseek_v4_sinkhorn4_gaudi2` are those two steps, and the spec already wires
them.** What is missing is the delay.

### The change

**Add `pre_mix` as an input tensor to stages 1 and 2 and use it in the collapse in
place of `pa_pre3`/`pf_pre3`.** The spec's own rule makes it an input for free -- a
tensor consumed by a node and written by none -- so it is a three-line edit to each
spec plus the driver threading `ffn_pre` from `run_layer` to the next call, and a
recompile.

**Also missing and in the same class: the engram**, which the reference runs at
`engram_layer_ids = [1, 14]`, and `make_identity_pre_mix` for the first layer.

### Why this is likely to be most of the remaining incoherence

**The mHC is the residual stream's mixing.** Thirty-nine of forty layers collapsing
with the wrong coefficient set is not a rounding error; it is a different network, and
the observed output -- `' Willem RU spinhouses vod祭199調整'` -- is what a model that is
right in most details and wrong in its residual routing would look like.

## Done: the delay is in the recipes

### The edit

**One function, `wrapper_pre` in `build_layer_spec.py`**, which builds the whole
mHC chain and the collapse for both stages:

```python
def wrapper_pre(S, p, x, fn, scale, base, pre_mix=None):
    ...
    S.node(f"node reshape          {pre_mix or g('pre')} -> {g('pre3')}")
    S.node(f"node mult_fwd_f32     {g('x_f32')},{g('pre3')} -> {g('weighted')}")
```

**Only the collapse changes. The gates stay per-layer**, which is what the reference
does -- `hc_mixes` is computed from this sublayer's `x` and only `hc_pre` takes the
delayed mix.

Stages 1 and 2 each declare `tensor pre_mix 1x4 f32`, and the spec's own rule -- a
tensor consumed by a node and written by none -- makes it an input without any
further declaration.

### What the rebuild required

```
build_stage1_spec.py > stage1.spec      tensor pre_mix 1x4 f32 5
                                        node reshape pre_mix -> pa_pre3
build_stage2_spec.py > stage2.spec      tensor pre_mix 1x4 f32 11
                                        node reshape pre_mix -> pf_pre3
emit_graph_declaration.py stage1.spec > stage1.json
emit_graph_declaration.py stage2.spec > stage2.json
json_tests playback --serialize-recipe
```

Both declarations compile, both recipes serialize, and both are installed.

### The driver

`run_layer` takes a `pre_mix` and returns one:

```python
out  = stage1.launch({"h": hidden, "positions": positions, "pre_mix": pre_mix},
                     want={..., "pa_pre"})
out2 = stage2.launch({"pre_mix": out["pa_pre"], ...},
                     want={..., "pf_pre"})
return out3["qf_h_out"], out2["pf_pre"]
```

with `_identity_pre_mix()` -- the reference's `make_identity_pre_mix`, one-hot on
copy 0 -- seeding the first layer, and `one_step` carrying the mix from layer to
layer.

### Result

```
before   ' Willem RU spinhouses vod祭199調整'
after    '要和 tight droppingupartip  furnishedsche'
```

**Real words are appearing and the output is not coherent.** The delay is one
structural difference and there are others; the reference's `Transformer` also runs
an **engram** at `engram_layer_ids = [1, 14]`, which this driver does not implement
at all, and that is the next thing to read rather than guess.

---

## THE_PROMPT_WAS_NEVER_FORMATTED.md

## The driver never gave the model a prompt

### What the reference does

```python
## inference/generate.py
from encoding import encode_case, encode_messages
prompt_tokens = tokenizer.encode(encode_messages(messages, thinking_mode=thinking_mode))
```

and the result for a one-line question is:

```
'<｜begin▁of▁sentence｜><｜User｜>The capital of France is<｜Assistant｜></think>'
```

**A BOS, a role token, the text, the assistant's role token, and a closing reasoning
tag** -- nine tokens where I was sending five.

### What this driver did

```python
prompt_ids = list(_TOKENIZER.encode(args.prompt))
```

**`tokenizer.encode("The capital of France is")` is not a prompt.** It is five bare
tokens: no start-of-sequence marker, no user turn, no assistant turn, no boundary
between the question and the answer. **A model asked to continue that is being asked to
complete an unformatted fragment, and it answers with fragments.**

**It was wrong for every prompt this driver has ever run, in every round of this
session, through every other fix.** The rope was transposed and then corrected, the head
was averaging and then collapsing, the router's bias was missing and then applied, the
caches were empty and then threaded, the engram was absent and then wired -- **and all of
it was measured through a prompt the model was never trained to accept.**

The driver now calls the reference's own encoder, with `--thinking-mode chat|thinking`,
and prints a loud warning plus a raw encode only if that encoder is unavailable --
because silently doing the wrong thing is what this fixes.

### And the fragments persist

```
prompt: 9 tokens [0, 128803, 671, 6102, 294, 8760, 344, 128804, 128822]
top5 'aras':14.79  '人心的':12.70  ' Gaz':12.61
text 'aras Kaplan为难aras offering鬼神缠'
```

**`'aras'` -- token 35701 -- is the top candidate at 14.79 and reappears in the
continuation.** It was also the top token before the prompt fix, and it appeared in the
single-token probes, in the five-token probes, at 20 layers, at 30, at 38, 39 and 40.
**It is an attractor that survives every change made so far**, which makes it a much
better clue than anything the layer-39 investigation produced.

### Where that points

**A single token dominating across depths, prompts and formats is a property of the
input embedding or the output head, not of any layer.** `embed.weight` and `head.weight`
are both `(129280, 5120)` and both live at the checkpoint's top level, and both are
loaded by paths I have never verified -- `bind_head` reads two keys from
`TOP_LEVEL = {"lm_head.weight": "head.weight", "final_norm.w": "norm.weight"}` and
`load_embedding` is a separate function in another file.

**Row `35701` is the thing to look at next**: what is in it, and whether the driver's
copy of it is the checkpoint's.

---

## THE_RESIDUAL_IS_HEALTHY.md

## The residual grows as it should, and jumps at the last layer

### The measurement

```
[269] qf_h_out  (20480,)  std 0.63953     layer 28
[273] qf_h_out  (20480,)  std 0.80246     layer 32
[277] qf_h_out  (20480,)  std 1.02174     layer 36
[279] qf_h_out  (20480,)  std 1.14199     layer 38
[280] qf_h_out  (20480,)  std 9.80402     layer 39   <- 8.6x in one layer
```

**The residual accumulates smoothly, by about 5% a layer, from the embedding's 0.118
to 1.14 at layer 38.** That is what a transformer's residual should do, and it rules
out the failure mode I was looking for: **the sublayers are contributing, and the
stream is not collapsing or exploding.**

**And then layer 39 jumps by a factor of 8.6.** One layer, the last one, and nothing
between layer 38 and 39 in the config marks it:
`compress_ratios[39]` is not a source, and 39 is in neither `kv_source_layers` nor
`index_source_layers`. **It is a real anomaly and it is not yet explained.**

Whether it matters for the output is a separate question: the head collapses the four
copies with the last layer's `ffn_pre` and a final norm with weight rms 0.27, so a
large residual is attenuated -- but 8.6x is a lot to attenuate.

### And a seventh mislabeled trace

**`n2` is not the post-attention hidden; it is the *normalized* attention input.**

```
node cast_f32_to_bf16 qa_summed -> qa_h_out     <- the post-attention hidden
node reshape          qa_h_out -> pf_flat
node ...control_gemv_rrms pf_flat, hc_ffn_fn -> pf_control
```

so `|n2|` reflects `attn_norm.weight` -- whose rms is **0.0201** at layer 0 and
different at every layer -- and not the residual at all. **The trace printed
`attn |in| 0.68 |out| 0.49 ratio 0.71` and it would have been reasonable to read that
as "the attention sublayer is shrinking the stream".** It was measuring a norm's
weight.

**That is the seventh time in this session a diagnostic of mine has reported on the
diagnostic**, after `m_decoded13` as f32, `s13` as raw bytes, `pf_post` as bf16, the
rope table's `first3` read as if linear values were cosines, the layer-norm trace
using `a_query`, and the `hc_post` check's first attempt. **The pattern is always the
same: a tensor is read at a dtype or an identity that was assumed rather than looked
up, and the resulting number has a plausible interpretation.**

### What this leaves

**The residual is healthy and the failure is in what the sublayers compute**, which
puts the two known-missing FFN terms back in front:

* **the shared expert**, absent from `stage3.spec` entirely -- about a seventh of the
  FFN in every layer;
* and whatever the layer-39 jump turns out to be.

---

## THE_RESIDUAL_IS_NOT_BEING_CONTROLLED.md

## The attention is small, the engram is small, and the residual still explodes

### The populated-cache oracle

```
attn_sink (64,) -> rank slice (64,)
valid indices 10/640
q rms 1.892780   cache rms 0.016701   sink rms 0.214335
ref  o rms 0.191871   max|.| 2.556215
got  o rms 0.175309   max|.| 2.546875
max|ref - got| 1.252768
```

**`sparse_attn` with a populated cache agrees with a torch recomputation** -- 9% in rms, 0.4%
in max, on the same ten gathered rows. **The 1.25 maximum difference is on a handful of
elements and is not a wiring error; the distribution is the same.**

**So the cache read is right.** And the first attention oracle was at position 0 with an
empty cache; **this one is at position 9 with ten rows in it, and it agrees too.**

### And every term of layer 1 is now measured

| term | magnitude |
| --- | --- |
| the attention output | **0.19** |
| the engram's contribution | **~0.33** (measured by turning it off: 5.46 -> 4.27) |
| the shared expert's `sh_down` | **10.68** |
| the residual before the layer | **0.85** |

**Nothing in that row explains a jump from 0.85 to 5.46 except the shared expert**, and the
shared expert was verified: `sh_act @ shared_w2.T` recomputed from the checkpoint's own
tensors gives `rms 10.69006` against the recipe's `10.68408`, a ratio of `0.99944`.

**So the shared expert is computed correctly and is enormous.** `swiglu_limit` is 10.0 and
`sh_product` sits at rms 3.86, under the clamp. **The reference's `MoE.forward` ends with
`y += self.shared_experts(x)` and applies no scale**, so 10.68 is what the architecture
says.

### Which leaves the thing whose job it is to keep the residual small

**Hyper-connections, in `hc_post` and `hc_pre`.** A residual that grows five-fold per layer
would reach 0.85 * 5^39 at layer 39 -- and the measurement says 9658, which is 0.85 * 5^5.7
-- **so the growth is not uniform, but the first two layers alone take it from 0.85 to 5.46
and then to 7.32.**

**`hc_post` was verified exact at layer 0**, where the mix is the identity and nothing has
been accumulated. **The mix at layer 1 is the first one the model actually computes**, and
`hc_post`'s job is `value * post + mixed` -- **where `post` and `comb` decide how much of the
sublayer's output enters the residual and how the four copies mix.**

**If `post` is near one when it should be near zero, `hc_post` passes the entire shared
expert through and the residual explodes. That is a single f32 tensor of four elements per
layer, and it is dumped already.**

---

## THE_ROUTED_EXPERTS_ARE_EXACT.md

## The routed experts are exact, and the shared expert I added is 2.2x too large

### The routed experts: verified to four digits

```
recipe's moe_out       rms  0.35530   max   3.03125
my torch oracle        rms  0.355034  max   3.029842
```

**The oracle is handed the recipe's own `m_decoded13` and `m_decoded2`** -- the decoded
MXFP4 weights, straight out of the graph -- and computes the gemm, the gate/up split,
the clamps, `silu`, the router weighting and the six-way accumulate. **It agrees with the
recipe to within bf16 rounding.**

**So everything downstream of the MXFP4 decode is correct, and the decode is correct
enough that its output feeds an exact result.** The routed half of the FFN is done.

### The shared expert: not

```
recipe's sh_down       rms 10.68408   max 424.38696
my computation         rms  4.871024  max 204.78
```

**2.2x, from the same checkpoint tensors and the same formula.** And the shape of the
discrepancy is a clue:

```
sh_product (f32, 2304)  rms 3.85712   max 54.49555
sh_down    (f32, 5120)  rms 10.68408  max 424.38696
```

**`sh_down = sh_act @ shared_w2^T`.** From `sh_product`'s own scale, `3.857 x 0.0199 x
sqrt(2304)` predicts about `3.7` -- and my torch computation lands at `4.87`, in that
neighbourhood. **The recipe lands at `10.68`, which is not.**

### So the change that moved the output out of the fragment regime was wrong

**Adding the shared expert took the top-5 from `'aras'` to `','` -- and the shared expert
as built is 2.2x too large.** The punctuation distribution is therefore **not** evidence
that the fix was right; it is what a model does when handed a term of the wrong size.

**That is worth stating plainly because it is the opposite of the earlier reading.** A
change that moves the output is not a change that is correct, and this session has now
demonstrated both directions: the head's collapse moved the logits from 12.8 to 25.4 and
was right, and this moved them from fragments to punctuation and is not.

### Where the error is

**In `weights.shared_w{1,2,3}` as the recipe receives them, or in the gemm's transpose.**
Both are checkable the same way the routed half just was: dump `sh_act`, hand torch the
same `shared_w2`, and compare. **`sh_act` is already dumped** (`rms 4.29097`, and it came
out as 1152 f32 rather than 2304, which is `bf16` read at the wrong width -- a reminder
that the dumps are raw buffers and every one of them needs its declared dtype).

---

## THE_ROUTE_SCALE_WAS_ONE.md

## The route scale was one, and the 1.5 came from a note

### What I thought I saw

```
config:    routed_scaling_factor: 1.5
reference: weights *= self.route_scale
driver:    ROUTE_SCALE = 1.0
```

**A real bug, in all forty layers, 33% too small -- and it looked like a find.**

### What the config actually says

```
top-level keys: architectures, bos_token_id, dtype, eos_token_id, image_token_id,
                model_type, pad_token_id, quantization_config, transformers_version,
                vision_config
routed_scaling_factor at top: None
route_scale at top: None
keys with scale/temp in text_config: {}
```

**There is no `routed_scaling_factor` and no `route_scale` anywhere in it.**

**And `ModelArgs` carries `route_scale: float = 1.0` with no `routed_scaling_factor` field
at all** -- so `ModelArgs(**json.load(f))`, which is exactly what `generate.py` does, leaves
it at the default. **`ROUTE_SCALE = 1.0` is right, and the comment beside it -- "not the
`routed_scaling_factor` the config also carries" -- was already saying so.**

### Where the 1.5 came from

**A summary of this session written many rounds ago**, which recorded
`routed_scaling_factor=1.5` among the config's fields. **It was never re-read, and it was
acted on as though it had been.**

**That is the same failure as the stale `n2` dump, the `m13` read at the wrong width, and
the spec widened on one checkout and not the other: a value carried forward rather than
re-read.** The difference is that this one was carried in *prose* rather than in a file, so
there was nothing to notice going out of date.

### What it cost

**One round and one wrong hypothesis**, which is cheap. **But it was one step away from
being expensive**: had it not been checked, `ROUTE_SCALE = 1.5` would have moved the output,
and a change that moves the output has been mistaken for a correct change twice already in
this session -- the head's collapse, which was right, and the shared expert, which was not.

**So the rule that saved it is the one this session keeps relearning: re-read the source,
not the summary of the source.** The config is 20 lines and it settles the question in one
command. **The note was a claim about the config, and a claim is not a reading.**

---

## THE_SCALE_AND_THE_ROPE.md

## The attention scale, the per-layer rope, and a bit-identical output

### Two real bugs, from the reference

```python
self.softmax_scale = self.head_dim**-0.5          # 512**-0.5 = 0.0441942
...
if self.compress_ratio:
    original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
else:
    original_seq_len, rope_theta = 0, args.rope_theta     # YaRN disabled
```

**1. The scale is `512**-0.5`, not `576**-0.5`.** I had used
`head_dim + qk_rope_head_dim`. The reference's own line is unambiguous, and a 6%
error in the softmax scale changes every attention weight.

**2. The rotary parameters are per-layer.** `compress_ratios = [0, 0, 2, 2, ...]`, so
a compressing layer uses `compress_rope_theta = 160000` **with** YaRN and a pure
sliding-window layer uses `rope_theta = 10000` **without** it. One table for forty
layers is wrong for one group or the other. Each layer now builds its own, which is
possible because each layer has its own runner.

### And a third bug, found by the scale having no effect

**Binding the corrected scale changed nothing -- not one bit.** That is impossible
for a live input, so the binding was wrong:

```python
elif tensor.name in _FILLED:
    n = tensor.bytes // 2
    value = torch.full((n,), fill, dtype=torch.bfloat16)    # 4 B as TWO bf16
    runner.bind(tensor.name, _bf16_bytes(value))
```

`tensor scale 1 f32` is **one four-byte element**. `n = 4 // 2 = 2` gave a
two-element bf16 tensor -- **a buffer of exactly the right length holding the wrong
values**, which is why nothing complained. `_FILLED` now writes f32 and checks the
length.

### And still bit-identical

```
scale 576**-0.5, one rope table   ids [88918, 127020, 223, 60140]  std 3.1754
scale 512**-0.5, per-layer rope   ids [88918, 127020, 223, 60140]  std 3.1754
```

**Three corrections, two of them in quantities that certainly matter, and the logits
are unchanged.** So one of these is true and I do not yet know which:

* **`scale` is not read by `custom_deepseek_v4_sparse_attn_bf16_gaudi2`** in the way
  its declaration suggests -- it is an input, but an input the kernel may take from
  a node parameter instead;
* **the attention's contribution is not reaching the logits at all**, which would
  mean the layer's output is dominated by something other than its attention --
  and `qf_h_out - h(in)` being non-zero only says *something* changed;
* **the bound value is being overwritten** between `bind_constants` and the launch.

**The probe that would separate them failed for its own reason**: it passed no real
inputs, so every scale produced a zero output and the comparison carried no
information. **The next attempt has to feed non-zero activations**, which is the
same mistake as the earlier `m_decoded13` read -- a probe that cannot distinguish its
cases is not a probe.

## Measured: the `scale` input is clamped at 1.0

**A probe that can distinguish, finally.** Random activations on every input, then
the scale swept:

```
scale=0.001   b_attn_out std 0.097882
scale=0.5     b_attn_out std 0.097882
scale=1.0     b_attn_out std 0.097882     <- identical across this whole range
scale=1.5     b_attn_out std 0.097876     <- starts to move
scale=2.0     b_attn_out std 0.097854
scale=4.0     b_attn_out std 0.097706
scale=16.0    b_attn_out std 0.095509
```

**`custom_deepseek_v4_sparse_attn_bf16_gaudi2` cannot express a softmax scale below
1.** A value of `0.0442` is clamped and has no effect on the output at all.

**That is why correcting the scale changed nothing**: not because the input is
unused, but because the value is out of the range the kernel accepts.

### What the contract says, which is not much

```
scale.geometry.maxSizes[0] == 1
```

**One element, and no statement about what it means.** The reference passes
`self.softmax_scale = head_dim**-0.5` into `sparse_attn`, where it is a *template
parameter* of the kernel -- `sparse_attn_kernel(q.size(2), d, softmax_scale)` -- so
in the reference it is baked at compile time and there is no runtime tensor to clamp.
The Gaudi graph node takes it as a tensor and evidently applies it only above 1.

### What that implies for the recipe

**The softmax scale has to be applied to the query before the kernel, with `scale`
left at 1.0** -- or the recipe is calling the kernel with a semantic it does not
have. Either way **the attention in these stages has been running with an effective
scale of 1.0**, which is `512**0.5 = 22.6` times too large, and that is a plausible
contributor to output that reads as words without being sentences.

**The experiment is one line: pre-scale `q` by `512**-0.5` in the spec and pass
`scale = 1.0`.** It is not yet run.

### And a note on how long this took

**Three probes went into this question.** The first bound a scale four ways with
every other input zero and got a zero output every time; the second bound every
input to the same constant and got a constant output every time; only the third,
with random activations, could tell its cases apart.

**The first two were not probes. They could not have returned a different answer for
a different input**, and both were read as if they had.

## The query does not reach the logits at all

**The pre-scale is applied and verified, and the logits do not move.**

```
host check of _scale_bf16:
  factor 1.0       -> [1.0, 2.0, -3.0]
  factor 0.044194  -> [0.0442, 0.0884, -0.132]
  factor 1000.0    -> [1000.0, 2000.0, -2992.0]      the helper works

driver, 40 layers, same prompt:
  qscale=0.044194  top5 [16.3375, 13.3989, ...]
  qscale=1.0       top5 [16.3375, 13.3989, ...]      identical
  qscale=50.0      top5 [16.3375, 13.3989, ...]      identical
  qscale=1000.0    top5 [16.3375, 13.3989, ...]      identical
```

**A thousand-fold change to the attention's query, and not one digit of the output
moves.** The code passes it -- `query = _scale_bf16(out["a_query"], ATTENTION_SCALE)`
then `"query": query` -- and `a_query` is non-zero, `b_attn_out` is non-zero, `n2` is
non-zero, and `qf_h_out - h(in)` is non-zero.

**So the attention's contribution dies somewhere between `b_attn_out` and `n2`.**

The chain in `stage2.spec` is:

```
sparse_attn query,cache,indices,weights.attn_sink,scale -> b_attn_out
...
woa*                 -> attn_hidden
wrapper_post("qa", attn_hidden, h, pa_post, pa_comb) -> h2
attention_norm       -> n2
gemm mlp.gate.weight -> router_logits
```

**`n2` is non-zero and insensitive to the query, which means `attn_hidden` is
effectively constant with respect to it** -- either the `woa` projection is
collapsing it, or `b_attn_out` is not what feeds it.

### The measurement to make next

**Read `attn_hidden` and `b_attn_out` out of stage2 in the full path**, not in a
synthetic probe, and watch both as the query scale varies. Whichever stops responding
first is the link that is broken.

**This is now a single localized question** -- one intermediate tensor in one recipe --
**and not a search.** Every stage before it is verified to compute; every stage after
it is verified to vary with its input.

---

## THE_THIRTY_FIVE_TOKEN_PROMPT_SATURATES.md

## The thirty-five-token prompt saturates and the nine-token one does not

### Two modes, two different shapes of answer

```
chat,     9 tokens:   top5 'App':15.00  'W':12.64  ':' 12.27      text 'Appreciatif:Jump Naming challenge'
thinking, 35 tokens:  top5 '1':49.57  '5':49.43  '9':49.37  '27':49.33  '37':49.27
                                                                    text '1a7e9A'
```

**The chat distribution is a language model's**: a clear winner at 15.0, a spread of two
and a half nats down to the fifth, and all five plausible English continuations.

**The thinking distribution is not.** The top five are **within 0.3 of each other at 49.5**
-- a range of 0.006 in probability after softmax -- and they are all numbers. **A flat
distribution at a magnitude of fifty is a state that has stopped discriminating**, and both
of those numbers are the symptom, not the cause.

### And the difference between the runs is the prompt length

**Nine tokens against thirty-five.** Same weights, same recipes, same process, same
device. **So the thing that changes with prompt length is the thing to look at, and there
are exactly three**: the KV cache the prefill accumulates, the `indices` the window
selector produces, and the rope's positions.

**And the logits are three times larger, which means the difference is not a small
numerical drift.** Thirty-five steps of accumulation produced a state 3x the magnitude of
nine steps -- **that is a residual growing faster than it should, or a cache that is being
written or read with the wrong stride at some position past the first few.**

### What makes this the best clue so far

**Every oracle in this session has been a single position or a single layer**, and all of
them passed. **This is the first measurement whose value depends on the number of positions
processed**, and it is the first one that looks wrong in a way that points somewhere
specific.

**The compressed half of `cache` is 2560 zero rows and only matters past position 256** --
and thirty-five is not past 256, so it is still not that. **But `indices` and the sliding
window are both functions of how many tokens have been written**, and neither has been
checked at a position above zero.

### The check that follows

**Run the same prompt at increasing lengths and watch the logits' magnitude.** Nine tokens
gives 15, thirty-five gives 49. **If the growth is monotone from the first step, the
accumulation is wrong; if it is flat and then jumps, something switches on at a position.**
Either answer names a different suspect, and both are one loop.

---

## THE_VENDOR_CONFIG_HAS_ROUTE_SCALE.md

## The vendor's config has `route_scale: 1.5`, and the checkpoint's does not

### What I got wrong, twice

**Round 241 concluded that `ROUTE_SCALE = 1.0` was correct**, because the checkpoint's
`config.json` has no `routed_scaling_factor` and no `route_scale`, and because `ModelArgs`
defaults `route_scale` to 1.0.

**Both of those are true and neither is the answer.** The reference does not load the
checkpoint's `config.json`:

```python
## inference/generate.py
with open(config) as f:
    args = ModelArgs(**json.load(f))
```

**and the file it is pointed at is `inference/config.json`, which the vendor ships:**

```json
"route_scale": 1.5,
```

**`ModelArgs`' docstring says the field names *are* the config JSON keys** -- and the
checkpoint's `text_config` uses HF names (`hidden_size`, `num_hidden_layers`,
`num_attention_heads`) which are not. **So `ModelArgs(**checkpoint_text_config)` would not
raise; it would silently keep `dim=1024`, `n_layers=5`, `n_heads=16` and `route_scale=1.0`.**
That is what I was reading, and it is a *different model's* configuration wearing the right
shape.

**And my own comment had been saying so for rounds:**

> *"The reference's `ModelArgs` defaults them, and the checkpoint config does not override
> them -- `route_scale` is 1.0 there, not the `routed_scaling_factor` the config also
> carries."*

**Every clause is accurate. The conclusion drawn from them was not.**

### What it changes

```
before:  top5 '1':49.57 '5':49.43 ... on a 35-token prompt;  'Ll' on a 9-token one
after:   top5 'The':15.58  'Chat':15.47  ':' 15.27  '"' 15.25  ':\n\n' 15.24
         text 'The statement of the'
```

**Grammatical English with a coherent distribution.** The routing weights are multiplied by
the routed experts' output before the MoE's sum, so **a factor of 1.5 there is a factor of
1.5 on every layer's FFN contribution** -- and with the mHC mixing a term of the wrong size
into four residual copies, the effect compounds.

**Still not `' Paris'`.** But the class of error has moved again: `'Ll'` is a model with
nothing to say; `'The statement of the'` is a model that has the syntax and not the content.

### And the general lesson, which is now expensive

**Two config files with the same name in two places, one of which silently produces a small
default model instead of raising.** This session has now been wrong about `route_scale` in
both directions -- first assuming 1.5 from a stale note, then concluding 1.0 from the wrong
file.

**The rule that would have caught both is narrower than "re-read the source": read the file
the *program* reads, and check that the keys it wants are the keys that are there.**

---

## THE_WHOLE_LAYER_IS_VERIFIED.md

## The whole layer is verified, and my 2.2x was a stale dump

### The correction

```
my product        rms  3.85869   max 54.54527    <- matches the recipe's sh_product 3.85712
my product @ w2T  rms 10.69006                   <- matches the recipe's sh_down   10.68408
recipe sh_down    rms 10.68408
ratio             0.99944                        <- 0.06%
```

**The shared expert is exact.** So is the routed half:

```
recipe's moe_out        rms  0.35530   max   3.03125
my torch oracle         rms  0.355034  max   3.029842
```

**And the 2.2x I reported last round was my own instrument.** `ref_shared.py` read `n2`
from `/tmp/dump39` -- a dump taken *before* the shared expert was added, when layers 0 to
38 were producing a different residual. **The recipe was right and the comparison was
against a stale input.**

**That is the ninth time in this session a measurement of mine has reported on the
measurement** -- after `m_decoded13` as f32, `s13` as raw bytes, `pf_post` as bf16, the
rope table's `first3`, the layer-norm trace's `a_query`, the `hc_post` check's first
attempt, `n2` as the residual, the two-checkout spec divergence, and now a stale dump.
**The failure mode is identical every time: a value read from somewhere other than where
the thing being measured gets it.**

### What that means

**Every component of a layer is now verified by recomputation from the recipe's own
inputs:**

| | |
| --- | --- |
| the rope table | the node contract and the `cos(0) = 1.0` signature |
| the attention | `sparse_attn` reproduced in torch, `max|diff| 0.251898` on values to 3 |
| `hc_post` | exact at layer 0, `comb @ x`, no transpose |
| the routed experts | `moe_out` to four digits from the recipe's own decoded weights |
| the shared expert | ratio `0.99944` |
| the engram's hash | bitwise against the reference's `NgramHashState` and the fork's `compute_engram_hash_ids` |
| the codebooks | bitwise against the fork's decoders |

**And the output is still wrong.** So the defect is *outside* the layer -- in the
embedding, the final norm, the head, or the composition of the forty. **The punctuation
distribution stands: it comes from a correct shared expert now, not a wrong one.**

### Where that points, and it is a narrow list

```
h = embed(input_ids)                     <- never compared with anything
h = h.unsqueeze(2).repeat(1, 1, 4, 1)
for layer in ...: h, pre_mix = layer(...)
h = layer.hc_pre(h, pre_mix)             <- the final collapse
logits = head(norm(h))                   <- norm and head never compared
```

**Two of those five lines have never been checked**: `embed`, and the `norm`-then-`head`
pair. **Both are now testable the same way everything else was** -- the embedding is a row
gather, and the head is a norm and one gemm, neither of which needs a kernel.

---

## THE_WHOLE_MODEL_RUNS.md

## The whole model runs: 64 heads and all 384 experts on one process

```
router bias: 40/40 layers, rms 9.835
prepared experts for 40 layers
  top5 'App':15.00  'W':12.64  ':' 12.27  '"' 12.18  'app':12.11
  ids: [5737, 7852, 35734, 28, 55167, 471, 10006, 8851]
  text: 'Appreciatif:Jump Naming challenge'
```

### What is now different

**Every one of the 64 attention heads, and all 384 routed experts.**

* **the attention** was a rank's 8 of 64, so seven eighths of every layer's attention
  output was missing -- and its sharding was baked into the declaration, not into memory,
  which is why it needed the widening rather than a bigger buffer;
* **the MoE** was a rank's 48 of 384, and `host_topk` masked to its own span. Measured:
  for one prompt the model's own top-6 were experts **105, 229, 264, 356, 316 and 60**,
  and a rank's span is 0 to 47 -- **the intersection was empty**, so *none* of the
  model's routing was being computed.

**And the output went from `':èd8a: Mentrou'` to `'Appreciatif:Jump Naming challenge'`.**
The logits went from 13.29 to 15.00, and the top five from punctuation and word fragments
to `'App'`, `'W'`, `'app'`.

### What it means, and what it does not

**It means the pipeline is no longer structurally wrong.** A model missing seven eighths
of its attention and all of its routing cannot say anything; this one says words, which is
what a model does when the shapes are right and the numbers are nearly right.

**It does not mean the answer is right.** `'中国的首都是哪里？'` should be `'北京'` and is
not. **But the class of defect has changed**: it is no longer "the model is not being run",
it is "the model is being run and something in it is imprecise".

### The candidates that remain, and one that is now excluded

**The compressed half of `cache` is 2560 zero rows**, and it is the obvious suspect --
**except the prompt is nine tokens.** Compression only matters past position 256, so for
this input those rows are never read. **The first oracle to run should be one whose prompt
is longer than 256 tokens**, because that is the only thing that would tell.

**The engram is on**, its hash is bitwise-identical to two independent implementations, and
it was on when the earlier, worse outputs were produced. **Turning it off is one flag and
would separate "the engram is wrong" from "the rest is wrong".**

**And the twenty-two rounds of oracles all still stand** -- the rope, the attention kernel,
`hc_post`, the routed experts, the shared expert, the head, the codebooks. **A component
being right and the composition being wrong is now the only possibility left**, and the
composition is where the next oracles should point.

---

## TILELANG_NEEDS_A_CUDA_GPU.md

## tilelang needs a CUDA GPU, and that is not a configuration problem

### The reference loaded completely and then could not compile its attention

```
  loading 48 shards
  fp4 parameters byte-copied: 47232
  loaded: missing 47238 unexpected 43
I'm DeepSeek 👋
...
Compilation error:
nvcc fatal   : Unsupported gpu architecture 'sm_50'
Command: .../nvidia/cu13/bin/nvcc --cubin -O3 -lineinfo -arch=sm_50 -std=c++20 ...
```

**Every earlier obstacle is now gone.** The device context, the file naming, the missing fp4
CPU kernel -- `47232` fp4 parameters byte-copied, the model prints its banner. **What stops it
is that tilelang JITs to a GPU cubin and there is no GPU.**

**`sm_50` is tilelang's fallback when it cannot detect a CUDA device.** `nvcc` 13 dropped that
architecture, so the error is a version artefact -- **but compiling for `sm_80` instead would
not help**, because the output is a cubin that has to *run* on an NVIDIA device. **There is
no CPU execution path in tilelang at all.**

### Which is the answer to "how do you do tilelang to HPU"

**You do not, and it is not a matter of porting a kernel.** The installed tilelang has exactly
two backend directories:

```
tilelang/cuda
tilelang/src/cuda
```

**It is a TVM-based DSL whose only codegen targets are CUDA and HIP.** There is no TPC
codegen, no Gaudi target, no Habana runtime. "tilelang to HPU" is a compiler backend that
would have to be written -- TIR to TPC-C plus a Habana graph runtime -- not a flag.

**And this is confirmed from the other end**: the vendor already ships the Gaudi2
implementations of these same operations as precompiled TPC kernels in
`libdeepseek_v4_gaudi2_kernels.so` (`index_scores_gaudi2`, `sparse_attn_bf16_gaudi2`,
`rope_*`, `sinkhorn4`, `control_gemv_rrms`). **They are not tilelang, and they are not derived
from it.** The vendor wrote the kernel twice, once per toolchain.

**So the reference can never run on the cards.** Not because of device placement, which was
patchable, but because its attention has no HPU implementation and no path to one.

### What that means for ground truth

**The reference can still produce it -- by replacing the one tilelang kernel with torch.**
`sparse_attn` is "index gathering plus an online softmax" and nothing about that needs a GPU;
**a torch implementation already exists in this session and was verified against the recipe's
compiled kernel at `max|ref-got| 0.251898` on values of about 3.**

**So the fallback is not a guess.** It is the same function, checked against the artifact it
replaces, and it is the only way to obtain an independent statement of what this model
predicts on this host.

---

## TWO_MISSING_FFN_TERMS.md

## Two components the checkpoint has and the recipes do not

### 1. The shared expert

```python
## model.py, MoE.forward
weights, indices = self.gate(x, ...)
y = torch.zeros_like(x, dtype=torch.float32)
for i in range(self.experts_start_idx, self.experts_end_idx):
    if counts[i] == 0: continue
    idx, top = torch.where(indices == i)
    y[idx] += expert(x[idx], weights[idx, top, None])
if world_size > 1: dist.all_reduce(y)
y += self.shared_experts(x)          # <-- added with NO routing weight
return y.type_as(x).view(shape)
```

**and the checkpoint carries it:**

```
layers.0.ffn.shared_experts.w1.weight   .scale
layers.0.ffn.shared_experts.w2.weight   .scale
layers.0.ffn.shared_experts.w3.weight   .scale
```

**`stage3.spec` contains no occurrence of "shared" at all.** `n_shared_experts` is 1 and
`moe_intermediate_size` is 2304, so it is the size of one routed expert -- **about a
seventh of the FFN -- and it is missing from every layer, unconditionally.**

### 2. The router's selection bias

```
layers.0.ffn.gate.bias
layers.0.ffn.gate.bias_vl
```

**`noaux_tc` selects with a bias added to the scores:**

```python
indices = (scores + bias).topk(self.topk, dim=-1)[1]
weights = scores.gather(1, indices)
```

**The weights come from the unbiased scores, but the *selection* is biased.** This driver
computes the top-6 on the host from the scores alone, so **the six experts are not the
six the model chose** -- in every layer, with no bias to correct for whatever the
training balanced the load with.

### Why these are plausible answers to "fragments, not words"

**Both are errors of omission in the same sublayer, and both are unconditional.**
A model missing a seventh of its FFN in every layer, and choosing the wrong six
experts in every layer, is a model whose residual is close to the right answer's in
magnitude and direction and wrong in detail -- which is what a distribution peaked at
`' M'` over `' Paris'`, and over word *fragments* rather than words, looks like.

**Neither has been measurable before now.** `m_decoded13` was checked for magnitude and
never against a reference; the router's selection was checked for being a top-6 and
never against the model's top-6.

### What remains unanswered about them

**`gate.bias_vl`** is a second bias for image spans (`image_mask`), and a text-only
forward uses `gate.bias`. **That is assumed, not verified**, and it is one line in the
reference to check.

## The router bias, fixed

```python
scores = logits.float() / GATE_TEMP
scores = F.softplus(scores).sqrt()
sel    = scores + bias                    # bias steers selection only
if span:  sel = mask_to_rank_span(sel)    # the EP restriction
_, ids      = sel.topk(k)
weights     = scores.gather(-1, ids)      # weights from the UNBIASED scores
```

**`layers.{i}.ffn.gate.bias` is f32, 384 wide, rms 9.835, range 9.5922 to 9.8844.**
The scores it steers run about 3.5 to 5 -- **the bias is larger than the scores**, so it
decides the selection rather than tilting it. Leaving it out made the six experts
essentially arbitrary in every layer, in all forty.

**Two details that had to be right and were nearly wrong:**

* **the full 384-wide bias, not the rank's slice.** The rank's 48 experts are enforced
  by the `span` mask that was already there; slicing the bias first is a shape error,
  which is how this surfaced (`size of tensor a (384) must match tensor b (48)`);
* **`weights` from the unbiased `scores`**, which the reference states outright: *"the
  bias picks experts but does not scale them: weights come from the raw scores."*

The driver's own comment had said this for many rounds:

> *"`bias` is the `noaux_tc` correction; it is a checkpoint tensor this driver does not
> load, so it is zero here, which affects which experts are chosen and not how much they
> count."*

**It was written down, understood, and left unfixed.** A comment that names a defect is
not a fix, and this one names both the defect and its consequence.

### And the output is still fragments

```
router bias: 40/40 layers, rms 9.835
ids  [47168, 60862, 7585, 87701, 44125, 23089]
text 'Imp 것으로 repe Toll一处人心'
```

**The routing is now the model's; the text is not.** So the bias was a real defect and
not the whole of the failure.

### The shared expert needs a graph change, not host code

**It cannot be added on the host.** The reference adds it to the FFN's output before
`hc_post`:

```python
y += self.shared_experts(x)      # inside MoE.forward
...
x = self.hc_post(x, residual, ffn_post, ffn_comb)
```

**and `qf_value_f32` is inside `stage3`** -- adding to it from outside would be adding
after the mix that consumes it, which is a different computation.

**So it belongs in `stage3.spec`**, where the routed experts already live: an
`fp8_gemm` pair for `w1`/`w3`, the SwiGLU with the training clamps, and `w2` -- all
node kinds the recipe already uses. **That is the next thing to build**, and it is a
spec change plus a rebuild rather than a host patch.

## The shared expert, measured -- and it is 35% of the FFN

**The oracle that the whole session has been missing, in the one place it can exist.**
`inference/kernel.py` needs `tilelang` and the fork's MoE needs the HPU kernels through
the bridge, so the step cannot be run end to end anywhere. **But the shared expert is
fp8 and pure torch**: dequantize `w1`, `w3`, `w2`, apply the reference's clamps and
`silu`, and multiply. No kernel, no bridge, no tilelang.

```
w1: (2304, 5120) float8_e4m3fn -> rms 0.01906
w2: (5120, 2304) float8_e4m3fn -> rms 0.01989
w3: (2304, 5120) float8_e4m3fn -> rms 0.01972

n2       rms   0.478437
shared   rms   4.871024   max|.| 204.782028     <- the missing term
recipe   rms   9.206396   max|.|  45.298767     <- the routed experts only
```

**The term the reference adds and this driver does not is `rms 4.87` against the `rms
9.21` that stage 3 produces.** It is not a correction; **it is a third of the FFN, in
every layer, since the first round of this session.**

### How it was reached, and why it took until now

**The driver dumps one layer's FFN inputs and output** -- `n2`, `router_logits`,
`expert_ids`, `router_weights`, `qf_value_f32` -- because a comparison needs both sides
in the same place. `load_layer`-style dequantisation supplies the other side, and the
two are computed in different processes from the same checkpoint.

**Every previous check compared the driver against itself or against a definition.**
This one has a number from outside it.

### What is still missing for the routed half

`stage3`'s routed experts are MXFP4, and their decode is the kernel
`custom_deepseek_v41_mxfp4_prepared_dequant_bf16_gaudi2` -- not pure torch, so the
oracle cannot be extended over them the same way without reimplementing the packed
layout. **But the shared expert needed no such thing, and it is the one the recipe
does not have at all.**

### And the fix is a spec change

**It cannot be added on the host**: the reference adds it to the FFN's output before
`hc_post`, and both are inside `stage3`. So `stage3.spec` needs an `fp8` gemm pair for
`w1`/`w3`, the training clamps, `w2`, and an add into `moe_out` -- **every node kind the
layer recipes already use, and the weight names `w1`/`w2`/`w3` are already in the
loader's vocabulary for the routed experts.**

---

## WIDENING_TO_SIXTY_FOUR_HEADS.md

## Widening the attention to 64 heads

### Why it is needed

```
a_query  1x8x512      <- 8 of 64 heads
wo_a     the 8 diagonal blocks of (8192, 4096)
wo_b     (5120, 8192), already full
```

**The residual is missing seven eighths of every layer's attention output**, and unlike
the MoE it cannot be fixed by holding more on the host: `wo_a` and `wo_b` are *inside*
`stage2`, and the queries come out of a `wq_b` the recipe declares as `(4096, 1280)` --
eight heads' worth. **Eighty more experts is a memory decision; sixty-four heads is a
declaration decision.**

### The shapes, and the arguments for each

```
weights.wq_b  4096x1280  -> 32768x1280    64 heads x 512
weights.wo_a  8192x512   -> 8192x4096     the full checkpoint tensor
wo_a_g{0..7}  1024x512   -> 1024x4096     each group's own 4096 columns
projected     1x4096     -> 1x32768
projected3    1x8x512    -> 1x64x512
query         1x8x512    -> 1x64x512
attn_out      1x8x512    -> 1x64x512
rotated       1x8x512    -> 1x64x512
grouped       1x8x512    -> 1x64x512
cat3          1x4096     -> 1x32768
```

**and the group slices:**

```
node slice weights.wo_a -> wo_a_gN   [0, 1, 2, 3, 4] + starts + ends + [1,1,1,1,1]

before   starts [0, 1024N, 0, 0, 0]   ends [ 512, 1024(N+1)]
after    starts [0, 1024N, 0, 0, 0]   ends [4096, 1024(N+1)]
```

**`d0` is columns and `d1` rows** -- `sl()` puts `starts` before `ends`, and the original
`wo_a_g1` is `starts [0, 1024, 0, 0, 0]`, `ends [512, 2048]`. So each group took its own
512 columns of the full 4096 and `d1` walked the rows in 1024s. **With eight heads per
group that becomes 4096 columns, and the `1024(N+1)` row bounds are unchanged.**

### The slicing change is one condition

```python
if name == "weights.wo_a":
    blocks = weight.reshape(O_GROUPS, O_RANK, O_GROUPS, HEAD_DIM)
    kept = torch.stack([blocks[g, :, g, :] for g in range(O_GROUPS)], dim=0)
    return kept.reshape(O_GROUPS * O_RANK, HEAD_DIM)
```

**That is the diagonal extraction, and it is exactly what has to be skipped when
`ATTN_TP = 1`.** `wq_b` and `attn_sink` need no change at all: both slice with
`local = HEADS // ATTN_TP`, so `local` becoming 64 makes them whole. **And `wo_b` is not
sliced -- it falls through to `return weight`.**

### What remains

1. `ATTN_TP = 1`, and the `wo_a` branch skipped at that setting;
2. the remaining per-group slice nodes in the block checked against the new width;
3. `build_stage1_spec.py` / `build_stage2_spec.py` regenerated;
4. both recipes rebuilt.

**Every one of those steps has bitten this session already** -- a spec edited on one
checkout and not the other, a dtype that compiled to half its bytes, a recipe that
reported success over a wrong result. So they are being done one at a time with the
declaration validated between them.

## Done, and validated by emitting

### The other spec that needed it

**`build_stage1_spec.py` lifts `recipe_attention_front.spec`, not the block.** Widening
`recipe_attention_block.spec` changed stage2 and left stage1 untouched -- and the
regeneration said so, by producing **only** the derived `a_projected`/`a_query` shapes and
leaving `weights.wq_b` at `4096x1280`. **A gemm whose output is 32768 wide and whose
weight is 4096 wide does not compile, and stage2's clean diff was what made stage1's
empty one conspicuous.**

**And the block spec's tensor is named `weights.wq_b` while the front spec's is named
`wq_b`** -- so the same substitution missed it twice, once by file and once by name.
Both were caught by looking at the output rather than at the edit.

### The switch

```python
##: The attention's TP degree. **8 is the served shape and 1 is a whole-model
##: configuration for a single process.**
ATTN_TP = int(os.environ.get("AOT_ATTN_TP", "8"))
...
if name == "weights.wo_a" and ATTN_TP > 1:
```

**`wq_b` and `attn_sink` slice with `local = HEADS // ATTN_TP`, so `local` becoming 64
makes them whole with no change at all. `wo_b` is not sliced. The diagonal extraction is
the only thing that has to know.**

### Validated by emitting

```
stage1: 38 tensors, 24 nodes
stage2: 91 tensors, 70 nodes
```

**`emit_graph_declaration.py` refuses a node that names an undeclared tensor**, so a clean
emit is a structural check on the whole declaration -- the same one that once caught a
14-byte tensor standing in for a 1.32 GB one. **Both now pass.**

### What remains

**Rebuild `stage1.recipe` and `stage2.recipe` from the new declarations, then run with
`AOT_ATTN_TP=1` and `--all-experts`.** That is the whole-model single-process run, and
the answer to `'中国的首都是哪里？'` would be `'北京'`.

**And the rebuild is where this session has already been burned twice**: a recipe that
compiled, reported `finished successfully`, and failed at the first launch with a size
mismatch because the declaration came from a checkout where one tensor's shape differed.
**So the rebuilt recipes will be checked against their declarations' tensor sizes before
they are used**, not after.

## Three shape errors, all found by rebuilding, and one compile failure left

### The rebuild found what no reading would have

**Stage1 built on the first try. Stage2 failed three times, each at a different layer of
the toolchain:**

| | error | cause |
| --- | --- | --- |
| 1 | `synNodeCreate` Invalid argument | `b_flat0` declared `1x512` while the slice feeding it had become `1x8x512` |
| 2 | `synNodeCreate` Invalid argument | `cat3` widened to `1x32768` -- it is the concat of groups 0..3, four of 1024, so **4096 whatever the head count** |
| 3 | `synGraphCompile` Generic failure | not yet identified |

**Both of the first two were substitutions that were right in one file and wrong in
another, on the same number:**

* `1x4096` is `a_projected` in `recipe_attention_front.spec` -- **the full query, and it
  really does become 32768** -- and `cat3` in `recipe_attention_block.spec`, four groups
  of 1024, **which does not change at all**;
* `flatN` was `1x512` because a group held one head, **and the substitution list that
  widened `sliceN` from `1x1x512` to `1x8x512` did not mention it**.

**A shape substitution over a file is a guess about what each number means**, and both
were caught only because the toolchain names the node it rejects. **`validate_declaration`
and `emit_graph_declaration` both passed** -- the declaration is internally consistent;
it is the kernel creation that knows an operand is the wrong size.

### What is built

```
stage1 recipe  78065 bytes    <- compiled and serialized
stage2                          <- fails at synGraphCompile
```

### The remaining failure, and what it is probably not

**`synGraphCompile` is the same call that fails when `GC_KERNEL_PATH` is unset** --
*"Can not compile graph"* -- and it is set. So either a node's shape is beyond what the
compiled kernel supports, or the graph is over a limit.

**The prime suspect is `custom_deepseek_v4_sparse_attn_bf16_gaudi2` at 64 heads.** Its
contract reads `headCount = q.geometry.maxSizes[1]`, so it is written to take the number
from the tensor -- **but a kernel written to accept anything and a kernel compiled for
something are different claims, and only one of them has been tested.**

**The way to find out is to widen one thing at a time**: the query path alone, then
`wo_a`, then the attention. Three rebuilds instead of one, each of which says which node
it died on.

## Four isolations, all clean, and the failure is at the kernel-variant level

### Every piece compiles at 64 heads

| piece | declaration | result |
| --- | --- | --- |
| the rope, and `wq_b` at (32768, 1280) | **stage1** | **built: 78065 bytes** |
| `sparse_attn` at 64 heads | `recipe_attention_sparse.spec`, widened | **`Total run time: 0.190[ms]`** |
| a 4096-wide slice of (8192, 4096) plus its gemm | a four-tensor declaration written for the purpose | **`Total run time: 0.032[ms]`** |

**So the kernel the widening was suspected of exceeding is fine**, and so is the wide
slice, and so is the wide gemm. **Three hypotheses, three refutations, each in one
compile.**

### The failure names nothing, and that is a known shape

```
json tests run failed, error: Generic failure, at: synGraphCompile(...),
  details: file: recipe_manager.cpp:304 function: compileGraph, scope: SYN_RECIPE,
  failed condition: (ret == false), message: Can not compile graph
```

**which is exactly what the README records for a missing kernel:**

> *"Without it, every compile dies as `recipe_manager.cpp:304 compileGraph ... failed
> condition: (ret == false) message: Can not compile graph`"*
>
> *"## `GC_KERNEL_PATH` is required, and its absence is silent"*

**`GC_KERNEL_PATH` is set to the DeepSeek kernels and stage1 compiles with it.** So this
is the same message from a different cause: **a node whose shape requires a kernel variant
the JIT cannot produce, reported with no node name and no shape.**

**That is the same class as everything else this session has been bitten by** -- the
missing `argtypes` that truncated addresses silently, the `ones` tensor that shared a
section with the head weight, the declaration from a checkout where one shape differed, a
recipe that reported `finished successfully` over a wrong result. **The instrument fails
and says so in a way that describes nothing.**

### The bisection that will find it

**Widen by degree rather than by kind.** Sixteen heads, then thirty-two -- the code is
identical and only the numbers move:

```
1x16x512, wq_b 8192x1280, wo_a 8192x1024, cat3 1x4096 ...
```

**If 16 compiles and 64 does not, it is a limit and the limit is between them. If 16 also
fails, it is a node rather than a size**, and the per-group gemm test already says it is
not the one that was suspected.

## It is a node, not a size limit -- and the widener is now a verified tool

### The bisection

```
  heads 16: 2 per group, wo_a 8192x1024, wq_b 8192x1280
    stage1: 0.027[ms]        stage2: Generic failure
  heads 32: 4 per group, wo_a 8192x2048, wq_b 16384x1280
    stage1: 0.050[ms]        stage2: Generic failure
```

**Sixteen heads is barely wider than the eight that work.** If this were a limit, 16 would
pass and 64 would fail. **Instead 16 fails exactly as 64 does**, so there is a node in
stage2 that will not compile at any head count but eight.

**And eight works** -- that is the recipe in use. So the failing thing is one of the
pieces that changes when a group holds *two* heads instead of one:

* `sliceN` at `1x2x512`, a slice of `grouped 1x16x512` taking two heads;
* `flatN` at `1x1024`, the reshape of that;
* `wo_a_gN` at `(1024, 1024)`, a gemm whose two extents are equal.

**The isolation that was run earlier covered the third at `(1024, 4096)` -- one group of
eight heads -- and it compiled.** That is a 1:1024 aspect ratio; **at two heads per group
it is 1:1, and the two cases were not distinguished.** Which is the same mistake in a new
place: a test whose shape looked like the one that mattered and was not.

### The widener is now trustworthy

```
python3 widen_attention.py 8
  recipe_attention_block.spec      SEMANTICALLY IDENTICAL
  recipe_attention_front.spec      SEMANTICALLY IDENTICAL
```

**It rewrites both specs for any head count from the pre-widening revision, and at 8 it
reproduces them exactly.** Getting that property took three corrections, and all three
were the same error:

| what matched wrongly | what it caught |
| --- | --- |
| `shape.endswith("x512")` | `kv_input` and `kv`, which are `1x512` and are not head-indexed |
| `name.startswith("flat")` | `flat` itself, the eight-group concat at `1x8192` |
| `1x4096` by shape | `cat3`, four groups of 1024, which is 4096 whatever the head count |

**Each was a predicate that described a number rather than a tensor.** Naming the four
head-indexed tensors explicitly fixed all three, and the round-trip to 8 is the check that
says so. **A rewriting tool that cannot reproduce its own input is a rewriting tool that
is guessing.**

### What is left

**One node.** The test is a declaration of the three candidates above, alone, at two heads
per group -- the same four-tensor shape that cleared the gemm, pointed at the aspect ratio
it did not cover.

## Four more isolations: three clean, one invalid

### The three candidates all compile at two heads per group

```
slice of 2 heads from 16:       0.005[ms]
reshape 1x2x512 -> 1x1024:      0.004[ms]
gemm 1x1024 x (1024,1024):      0.004[ms]
```

**Every piece that changes when a group goes from one head to two, alone, in the smallest
declaration that can hold it.** None of them is the node.

### The rope allows it, in writing

```
x.maxSizes[0] % 128 || x.maxSizes[0] > 512        <- head_dim
x.maxSizes[1] > 128                                <- head count
x.maxSizes[2] > (prefill_ ? 8192 : 64)             <- tokens
```

**`rope_inverse` and `rope` share this contract and it rejects only above 128 heads**, so
64 is inside it and the *written* limit is not the reason. **That the contract allows it
and the compiler refuses it is a distinction this session keeps meeting**: the contract is
what the kernel says it accepts, and the compiled artifact is what it does.

### And one isolation that was not an isolation

**Truncating the node list produces a declaration with nodes whose inputs have no
producer.** `emit_graph_declaration.py` accepts it -- it checks that tensors are
*declared*, not that they are *written* -- and the compiler then rejects it for that
reason instead. **All five prefixes failed identically, which read as "the first twenty
nodes contain the fault" and actually meant "the test has no meaning".**

**Which is the tenth instrument error in this session**, and the same one every time: a
measurement whose result was determined by how it was taken. **A prefix of a graph is not
a smaller graph.**

### Where that leaves it

**Five pieces tested, all clean**: the rope and `wq_b` in stage1, `sparse_attn` at 64,
the 2-head slice, the reshape, and the 1:1 gemm. **The remaining untested pairing is
`sparse_attn` feeding `rope_inverse`** -- the two kernels in series, at the widened shape,
which is what stage2 does first and what no single-node test has covered.

**That is a two-node declaration and one compile.**

## The bisection was measuring 64 heads, and the spec said so

### What the node list showed

```
4: node slice b_grouped -> b_slice0   ... i32=0 ... i32=512 i32=8  ...
7: node slice b_grouped -> b_slice1   ... i32=8 ... i32=512 i32=16 ...
36: node slice weights.wo_a -> b_wo_a_g0  ... i32=4096 ...
```

**`d1` runs `0, 8, 16, 24 ...` and the `wo_a` groups are 4096 columns wide.** Both are
`per_group = 8`, which is **64 heads** -- not the sixteen the bisection believed it was
testing, and not the thirty-two, and not the eight.

### How that happened, and why nothing caught it

**The widener writes the block spec and the front spec; the stage builders then read them
and produce `stage1.spec` and `stage2.spec`.** Four files, two steps, and the bisection
ran `widen_attention.py 16` and `32` in a loop whose output it did not read.

**The 16 and 32 builds produced *some* spec, and the node list was never compared against
the head count that was asked for.** So:

* "16 heads fails" -- **untested**;
* "32 heads fails" -- **untested**;
* "not a size limit, therefore a node" -- **the reasoning was sound and the premise was
  not**, because every measurement was at 64.

**That is the eleventh instrument error in this session**, and it is the one the widener
was written to prevent: **a rewriting tool whose output is not checked against what was
asked of it is a tool that guesses, and I had already established that by making it
reproduce 8 exactly. The property was verified once and then not relied on.**

### What the correct experiment is

**Set the head count explicitly, verify the spec's own `sliceN` parameters and `wq_b`
shape against it, and only then compile** -- at 16, then 32, then 64. **Three builds where
each one begins by reading back what it wrote.**

**And the finding is still worth keeping**: three shape predicates that matched the wrong
tensors, a truncation that removed producers, and now a spec whose head count was assumed.
**Every one of them was a number or a shape standing in for a tensor.**

## The sink was a real bug, the round-trip check caught four more, and one node is left

### `weights.attn_sink` was never widened

```
before:  tensor weights.attn_sink 8 f32      at 16 heads
after:   tensor weights.attn_sink 16 f32
```

**The kernel's contract is `sink.geometry.maxSizes[0] == headCount`**, and it is the first
input `sparse_attn` validates -- which is why a **three-node prefix** of stage2 failed
while the same two kernels passed in isolation with a correctly-shaped sink.

**The widener's list named `query`, `attn_out`, `rotated` and `grouped`, and `wq_b` and
`wo_a` by name, and the sink not at all.** Every one of those was found by a predicate
matching the wrong tensor or by nothing matching at all -- **and this one was found by
bisecting a graph to three nodes, which is the only reason it surfaced at all.**

### And the build now verifies its own output

```
 8 heads: wq_b 4096x1280   a_query 1x8x512   wo_a 8192x512   b_slice1 1..2
16 heads: wq_b 8192x1280   a_query 1x16x512  wo_a 8192x1024  b_slice1 2..4
32 heads: wq_b 16384x1280  a_query 1x32x512  wo_a 8192x2048  b_slice1 4..8
64 heads: wq_b 32768x1280  a_query 1x64x512  wo_a 8192x4096  b_slice1 8..16
```

**`build_attention_at.py` widens, regenerates, reads back the four declarations and the
slice parameters, and refuses to continue if they disagree with the head count it was
given.** That is what makes the bisection meaningful -- **the previous one believed it was
testing 16 and was testing 64.**

**And the widener no longer reads git.** Its first version shelled out to
`git show <rev>:<path>`, which worked in the checkout it was written in and failed in the
one it was run in. **It now reads `.orig` files beside the specs, and 8 heads reproduces
them exactly.**

### And the bisection is now unambiguous

```
 8 heads:  stage1 ok   stage2 ok
16 heads:  stage1 ok   stage2 FAIL
32 heads:  stage1 ok   stage2 FAIL
64 heads:  stage1 ok   stage2 FAIL
```

**Eight works; sixteen does not.** And **a three-node prefix of the sixteen-head stage2
fails too**, so the fault is in `sparse_attn`, `rope_inverse`, or the no-op
`reshape b_rotated -> b_grouped` between them.

**The first two were isolated together at sixteen heads and passed.** That leaves the
reshape, which is a no-op at both head counts and therefore the least likely -- **and the
second-least likely thing has been right before.**

## Two real bugs, and the subgraph is now consistent without compiling

### `weights.attn_sink` was never widened

```
before:  tensor weights.attn_sink 8 f32      at 16 heads
after:   tensor weights.attn_sink 16 f32
```

**The contract is `sink.geometry.maxSizes[0] == headCount`** and it is the first input
`sparse_attn` validates. The widener named `query`, `attn_out`, `rotated`, `grouped`,
`wq_b` and `wo_a` -- and the sink not at all.

### And stage 2's `query` was written by hand

```python
S.tensor("query", "1x8x512", "bf16")        # build_stage2_spec.py, line 50
drop={"query", "cache", "indices", ...}     # and the block's own is dropped
```

**The builder declares its boundary tensors itself and drops the block's.** So widening
the block made `b_attn_out` sixteen wide while the query feeding the kernel stayed eight,
and the kernel takes `headCount = q.geometry.maxSizes[1]` and then finds a sixteen-wide
output: **`GLUE_INCOMPATIBLE_OUTPUT_SIZE`, reported as `Can not compile graph`.**

**It now reads the shape from the block:**

```python
query_shape = re.search(r"^tensor query (\S+)",
                        (HERE / "recipe_attention_block.spec").read_text(), re.M).group(1)
S.tensor("query", query_shape, "bf16")
```

**and `build_attention_at.py` checks it**, because it is the one place the head count can
be written twice and disagree.

### Where it stands

**The three-node subgraph is now internally consistent at sixteen heads:**

```
query 1x16x512   weights.attn_sink 16   b_attn_out 1x16x512
b_rotated 1x16x512   b_grouped 1x16x512
```

**and it does not compile** -- while the same three nodes, with the same shapes, passed in
isolation. **Two bugs found by comparing a failing artifact against a passing one, and the
difference between them is now down to whatever else I have not compared.**

### The instrument this round produced

**`subgraph.py`** emits only what a chosen output actually depends on. **Truncating a node
list is not a subset**: unused tensors stay declared, stay sized and stay allocated, so a
declaration can fail on a tensor no surviving node touches. **That is what made the first
bisection meaningless, and it is the third time a bisection has reported on itself.**

---

## ZERO_LOGITS.md

## The logits are zero and the copies work

### What is ruled out

**The copies.** The step went from 561 ms to 296 ms when staging moved to
`synHostMalloc`, which is what a working transfer looks like.

**Const sections.** Neither `recipe_lm_head.recipe` nor `stage1.recipe` has any:

```
recipe attribute CONST_SECTIONS_SIZE = 0 (rc 0)
```

**So the runner's runtime `bind` is writing into ordinary section memory, which is
what `bind` assumes and what the launch reads.** There is no recipe-side const copy
for it to lose to.

**The section lifetime.** `_allocate_device_memory` runs once from `__init__` and
`close` is what frees it, so a bound weight survives every subsequent launch.

**The binding sizes.** `bind` raises if the payload does not match the tensor, so a
wrong length would be loud rather than silent.

### What is left

```
loaded 11 runners in 2.3 s
bound layer 0 from DeepSeek-V4.1-Flash
bound the head: ['flat', 'normed', 'logits']
prepared experts for 2 layers
embedding table: (129280, 5120) torch.bfloat16
2-layer step: 296.5 ms
  logits: 129280 values, std 0.0000, min 0.0000 max 0.0000
  **the head is emitting a constant -- the path above it is dead**
one token in 350.6 ms -> id 0 (in range)
```

**The step runs, the weights bind, the copies work, and an exactly zero 129280-vector
comes out.** The driver's own message is the right one: the head is fine and the
path above it is dead.

**The next measurement is one level down**: run `recipe_lm_head` through the runner
on its own, bind the real head weights, feed a known non-zero `normed`, and read
`logits`. Eight tensors and 5 KB of device memory, so it is quick. If the head
produces a varied vector from a varied input, the head is exonerated and the fault
is in the layer chain feeding it; if it produces zeros from a varied input, the
fault is in the head and it is the smallest possible thing to debug.

### The head is exonerated, arithmetically

**Synthetic weights, a known input, and the value comes out right:**

```
hidden 5120, vocab 129280
logits: 129280 values, min 102.500000 max 102.500000
```

`collapsed` = 0.01 everywhere, so RMSNorm gives `normed` = 1.0. `lm_head.weight`
= 0.02 everywhere. So every logit should be

```
sum over 5120 of (1.0 * 0.02) = 102.4
```

**and the measured value is 102.5** -- bf16 rounding. The head's norm, its gemm and
its read-back are all correct, and a constant input correctly gives a constant
output.

**So the head is not the fault and never was.** The `std 0.0000` in the driver is a
true report about a dead input.

### One real bug found on the way

`recipe_lm_head.spec` put `ones` and `lm_head.weight` in **the same section at
offset 0**:

```
tensor ones            1x1x4        bf16 6
tensor lm_head.weight 129280x5120  bf16 6      <- 1.32 GB at the same address
```

Two tensors in one section share offset 0, which is only right when one
deliberately overwrites the other -- as `flat`/`logits` and `collapsed`/`normed`
do. These two do not: **binding the 1.32 GB weight wrote over the 8-byte constant.**
`ones` now has section 9, and the recipe was rebuilt.

That was a genuine bug and fixing it did not change the logits, which is itself
informative: **the path is dead above the head, so nothing the head does can show
up.**

### Where the fault is

**One level up: the layer chain.** The driver builds `collapsed` from `hidden`
through `index`, `kv_write`, `stage1`, `stage2` and `stage3`, and that is where the
zero comes from. The measurement to run is the same shape as the one that
exonerated the head: **feed `stage1` a known non-zero `h` with real layer-0 weights
and read `a_query`** -- the recipe path alone, no driver.

---

## aot_owned_serving.md

## Serving with the AOT path owning the device

Decision: the serving process does **not** import `habana_frameworks.torch`. It
holds the device itself through `libSynapse`, so there is no second claimant and
no unreachable handle. This is the only design that removes the `synStatus 20`
conflict by construction rather than working around it.

It is also the largest one, because the bridge is what currently runs everything
that is not in a recipe.

### What the server becomes

```
tokenize (host)  ->  embedding (recipe)  ->  40 x [stage1 | torch? | stage2 | torch? | stage3]
                 ->  final norm (recipe) ->  LM head (recipe)  ->  sample (host)
```

Two things follow from removing the bridge, and they are not negotiable:

* **torch on the host only.** `torch` stays importable for the tokenizer,
  sampling and host-side glue, but `torch.device("hpu")` never exists. Any code
  that does `tensor.to("hpu")` has to go.
* **the seams' two torch points have to become recipes or host code.** Round 91
  wrote `_attention_state` and `_routing` as the model's own Python. Both were
  "call the module's methods", which needs the module on HPU. They cannot
  survive as they are.

### The inventory, from what is already known

Everything is now known to be either declarable or host-side. Nothing on this
list is a discovery; the work is in doing it.

| piece | route | state |
| --- | --- | --- |
| decoder layer | three recipes, 135 nodes | **built, chains** |
| MoE expert | in stage 3 | **built, matches the glue node for node** |
| embedding | a gather over a table | not built |
| final norm | `attention_norm` | one node |
| LM head | `gemm` + a vocab argmax | not built |
| index path | `index_scores`, `index_keys`, `index_reduce_bf16`, `index_threshold`, `index_emit` | **all custom ops**, not built |
| router logits | a `gemm` | not built |
| router topk | no built-in top-k | **the open question** |
| KV cache write | `swa_paged_decoded_write`, `fp4_paged_decoded_write` | custom ops, not built |
| sampling | host | unchanged |

**The index path is the piece that changes character.** Round 79 found it is
custom kernels rather than torch, which removed it as a scope limit; but the
*selection* around them -- `_select`, `_ordered_routing` -- is Python on tensors
that currently live on the HPU. Those tensors move to host, or the selection
becomes kernels too.

**The top-k is answered, and by not building it.** `_ordered_routing` sorts and
there is no sort or top-k among the built-ins, but the router's top-6 over 384
experts is 1.5 KB of logits -- nothing next to a layer -- so it is host code with
one small device-to-host copy per layer per step. The LM head's argmax is the
same argument at 517 KB.

**So the recipe set is complete for the decode step**, and every remaining piece
is host code:

```
embedding        a row gather over a host-resident table
router           gemm + host top-6
sampling         host
```

What is left is not a kernel. It is the step driver.

### The driver runs, and it is 180.7 ms not 67.9

`aot_step_driver.py` loads all 201 runners in 2.9 s and runs a 40-layer step in
**180.7 ms**, in a process that never imports the bridge:

```
loaded 201 runners in 2.9 s
40-layer step: 180.7 ms
```

**That is 2.7x the ~490 ms/token baseline, not the 7x that 67.9 ms suggested.**
The difference is the split. 67.9 ms was forty launches of the *fused* layer
recipe; a layer is now three launches because `indices` needs `qr`, so it is 120
launches at ~1.5 ms each. The split was not optional -- the fused graph is
circular -- but it costs about three times the launch overhead, and that is now
measured rather than estimated.

And 180.7 ms is a **lower bound on the step**: the host work is not in it. The
index selection, the router's top-6, the embedding gather and the sampling are
all still to come, and the index selection in particular reads the caches back.

**So the honest comparison is: 180.7 ms of recipes against ~490 ms for the whole
JIT step, before adding the host work that the JIT step also had to do.** Whether
that is a win depends on how much the host work costs, and that is the next
number worth having.

### What this is not

It is not a re-run of the effort so far. The 135 nodes, the weight naming, the
three-way split, the resolver, and the audits that established which kernels the
deployment runs are all still the foundation, and they were the expensive part.

It is a new deployment: one whose process never hands the device to a framework.

---

## attention_block_map.md

## The attention block's decode path, op by op

Read from `attention.py::PagedCSA2Attention.forward` and the helpers it calls,
with each op's availability checked against the library rather than assumed.
This is what makes the remaining assembly mechanical: each row is either
verified already, or named as the next thing to declare.

### Resolved: the head counts

`n_local_heads = n_heads // attn_tp_size`. With the config's 64 heads and
attention TP of 2, that is **32**, and the main query is `32 * HEAD_DIM(512) =
16384` -- which is exactly what the decode `q_scale_rope`'s glue requires.

An earlier note in `SCOPE.md` records the q width as unreconciled, because
`heads * HEAD_DIM` gives 4096 from the per-rank head count the sparse attention
reports and 32768 from the config. The resolution is that those are **different
head counts for different ops**:

| path | heads | where it comes from |
| --- | --- | --- |
| main MLA (`ops.mla`) | 32 | `n_local_heads`, q width 16384 |
| index scoring (`ops.sparse_mla`) | 8 | `indexer.n_local_heads`, indices 128 = `INDEX_HEAD_DIM` |

The captured `sparse_attn((1,8,512), (256,512), (1,128), (8,), (1,))` is the
**index** path, not the main attention. The main attention is
`custom_deepseek_v41_mla_mme_gaudi2`.

### Ops that are named in the model and absent from the library

This is now a pattern worth checking first, because a missing op looks like
every other failure:

| named in Python | published? | consequence |
| --- | --- | --- |
| `q_norm_projection_rope` | **no** | the unfused q path is the served one |
| `woa_fp8_roundtrip_wide` | **no** | `wo_a_scale` is None, so plain grouped matmuls |
| `dense_fp8` | **no** | `wo_b_scale` is None, so a plain `F.linear` |

The last two are good news: the fp8 output path is off on this build, so the
output projection is ordinary matmuls, which are declarable.

### The block's custom ops are all declared

`recipe_attention_sparse.spec` is the served attention with the decode
capture's geometry -- q `(1,8,512)`, cache `(2816,512)`, indices `(1,640)`,
sink `(8,)`, scale `(1,)`. 2816 is 256 SWA rows plus 2560 compressed and 640 is
128 window entries plus 512 selected, which are exactly the two `torch.cat`
results the non-decoded branch builds, so the shape is the served one rather
than a derivation.

Its smoke readback is checkable and checks out: `lse` comes back as
`23d1ce40`, which is 6.456 -- **log(640)**, the log-sum-exp of a uniform
attention over the 640 index entries. With every input zero, uniform is what
the softmax should be, so the kernel is computing rather than merely running.

With this every custom op in the attention block is declared and compiles:
front half, compression, sparse attention, and output tail. `mla_mme` is
declared too, and is not on the served path.

### An op defined in the glue is not an op the model calls

`qnorm_quant` and `q_scale_rope` are defined in
`hpu_dsv41_q_projection_rope_pt2.cpp` and **never referenced by `ops.py`**.
`project_query` is `F.linear` plus `_rope`. The front half was rebuilt on
`attention_norm -> gemm -> rope`.

This is the check to run before declaring any op: **grep `ops.py` for the
name.** A declaration using an uncalled kernel compiles, probes `GLUE_SUCCESS`
and runs, because the kernel is real and accepts the shapes -- it is just not
on the graph the model builds. Nothing else here distinguishes the two.

It also closes the width puzzle. The q width is `heads * HEAD_DIM = 8 * 512 =
4096`; the 16384 in the glue is a maximum belonging to `q_scale_rope`, which is
not on this path. The numbers were never meant to agree.

### The served branch is decided, and it is not mla_mme

`decoded_kv_state` is a **constructor flag** and `_dsv41_shared_state` is called
with `decoded_kv_state=False`, so `decoded` is always false and the
`ops.mla` branch is never taken. The served decode runs `_output`:

```python
output = ops.sparse_mla(query, cache, indices, self.weights.attn_sink, self.scale)
```

which is `custom_deepseek_v4_sparse_attn_bf16_gaudi2`.

**So `composite_mla_mme_fp8.spec` is correct for its kernel and is not on the
served path.** The work is not wasted -- the kernel is real, the path is
selectable, and `native.DECODED_KV_OPS` is gated behind this same flag -- but a
step recipe built today would not use it.

The captured shapes corroborate the branch: `(5, 8, 512)`, cache `(2816, 512)`,
indices `(5, 640)`. 2816 is 256 SWA rows plus 2560 main rows and 640 is the 128
row window plus 512 selected -- which is exactly the `torch.cat` pair the
non-decoded branch builds. So those captures include a decode step after all.

### A second correction: the last one over-corrected

The previous version of this section said the captures were all from a prefill
warmup and that `sparse_attn` is not a decode op. Both halves were wrong. The
`(1, 8, 512)` call is one token and the 2816/640 geometry is the non-decoded
decode branch's own; `sparse_attn` *is* the served decode attention. What was
actually wrong in the original map was only the label -- calling it the index
path -- and the conclusion drawn from that label.

Correcting a wrong claim is not a licence to over-correct it. The evidence for
the over-correction was "the request failed, so nothing decode-shaped was
recorded", which is a claim about the log, not about the shapes; the shapes
themselves said otherwise and were in front of me.

### `maxSizes` is a maximum, and the generator cannot express that

`q_scale_rope`'s glue requires `y.maxSizes[0] == 16384`, which is 32 heads of
512. The captured sparse attention reports **8** heads. Both can be true:
`maxSizes` is the declared maximum, not the runtime extent, and a kernel may
support more than the model uses.

`emit_graph_declaration.py` sets `min_shape` equal to `max_shape` for every
tensor, so it cannot express "declared max 16384, actual 4096". Declaring the
smaller value fails the glue; declaring the larger one makes the graph's
arithmetic wrong wherever the extent matters.

This is unresolved and it affects any kernel whose checks are on `maxSizes`
while the model passes less. It needs the generator to carry both shapes before
the attention front half can be trusted at its stated widths.

### Correction: two decode branches, and the index path is torch

Two claims in the first version of this map were wrong, and both came from
reading the captured op shapes without checking which forward mode produced
them. The captures in `op_shapes_decode.txt` are from a **prefill/extend
warmup**, not a decode step: the request that was meant to produce them never
completed (see `ARCHIVE.md`), so nothing decode-shaped was recorded.

So:

* **`sparse_attn` is not the index path.** `ops.sparse_mla` is called from
  `_output` and `_prefill_sparse` only. The 8 heads in the captured call are a
  prefill geometry, not an index head count. The index scoring in `_scores` is
  plain `torch.matmul`/`torch.bmm` over unpacked fp4 keys -- **no custom op at
  all**.
* **The decode attention has two branches**, selected by `decoded`:

  | branch | condition | op |
  | --- | --- | --- |
  | decoded | `decoded_kv_state` and ratio in (1,2) and the cache is big enough | `prefix_layout` then `ops.mla` = `mla_mme` |
  | plain | otherwise | window indices then `ops.sparse_mla` = `sparse_attn` |

Both end in `_finish_output`. Which is taken depends on the cache state at the
time, so a step recipe has to know -- this is not a declaration detail, it is a
question about what the served step actually does.

The index path being torch means rows 8 and 9 are not a declaration problem at
all: either the graph is built from elementary ops (`matmul`, `relu`, `mult`,
`masked_fill`, `topk`, `index_select`), or that part of the step is not AOT.

### The path

| # | op | kind | status |
| --- | --- | --- | --- |
| 1 | `gemm(value, wq_a)` | `F.linear` | built -- `recipe_attention_front.spec` |
| 2 | `gemm(value, wkv)` | `F.linear` | built, same file |
| 3 | `attention_norm` | custom | **built** -- see below |
| 4 | `gemm(qr, wq_b)` | `F.linear` | built, same file |
| 5 | `rope` | custom | built, same file |
| 6 | `kv_norm_rope` | custom | verified |
| 7 | `compressor_pair` (+ cache write) | custom | **built** -- `recipe_attention_compress.spec` |
| 8 | `sparse_attn` | custom | **built** -- `recipe_attention_sparse.spec`, and it is the served branch |
| 9 | index scoring and topk | **torch only** | builds the cache and indices rows 8 consumes |
| 10 | `mla_mme` | 5-node composite | **built** -- `composite_mla_mme_fp8.spec` |
| 11 | `rope_inverse` | custom | verified this round |
| 12 | reshape to `(T, groups, heads/groups*HEAD_DIM)` | view | built -- `recipe_attention_tail.spec` |
| 13 | grouped matmul `wo_a` `(8, 1024, 2048)` | 8 slices + 8 gemms + 7 concats | built, same file |
| 14 | `gemm(flattened, wo_b)` | `F.linear` | built, same file |
| 15 | `reduce` | allreduce | out of scope for a per-rank graph |

Rows 1-6 and 10-14 are done. Only the compression and selection path (7-9)
is left in this block, plus the `reduce` which is a collective and out of
scope for a per-rank graph.

Row 10 turned out to be five nodes, not nineteen: the extractor counts every
variant in a file, and `hpu_dsv41_mla_mme_pt2.cpp` holds the bf16 and fp8
paths plus the selected-prefix and WOA variants. The fp8 path -- the one
`ops.mla` calls -- is `mla_gather -> gemm -> mla_softmax -> gemm -> cast`,
and its sibling `composite_mla_full.spec` is the bf16 one. They differ in
three of the five nodes. Rows 7-9 are the compression and selection path. Rows 12-14 are
ordinary matmuls once the fp8 path is known to be off.

### What this map is for

Every row above can now be declared without re-reading `attention.py`. The work
that remains is transcription against a list, with `validate_declaration.py`
catching operand order and `glue_probe` catching shape errors -- which is the
position the expert assembly reached before it went quickly.

---

## attention_branches.md

## The q path has two branches, and in this deployment only one is

`attention.py::PagedCSA2Attention.forward` chooses between a fused kernel and
three separate steps:

```python
needs_index_query = (
    self.ratio and self.owns_index
    and self.search_length // self.ratio > SEARCH_MIN_ROWS
)
fused_query_norm = (
    not prefill_step
    and value.shape[0] == 1
    and self.fused_norm
    and self.weights.wq_b_scale is not None
    and not needs_index_query
)
if fused_query_norm:
    qr = None
    query = self.project_query_input(query_input, positions)   # the fused op
else:
    qr = rms_norm(query_input, self.weights.q_norm, self.eps)
    query = self.project_query(qr, positions)                  # norm + gemm + rope
```

and `project_query_input` is one call to
`custom_deepseek_v41_q_norm_projection_rope_gaudi2`, which takes the norm
weight, the projection weight, the fp8 channel scale, the positions, the table
and epsilon.

### What this corrects

Recorded earlier: "qnorm_quant and q_scale_rope are not referenced anywhere in
ops.py, so the front half must be a plain attention_norm + gemm + rope."

Two things were wrong with that. The names searched for were the *glue's* piece
names, and the op the model calls is the fused one, which is in `ops.py` at
line 57 and called from `attention.py:328`. **And the unfused path that was
built instead is the `else` branch**, which runs only when one of those five
conditions fails.

So the declaration is not wrong -- it is the branch taken when
`wq_b_scale is None` or the indexer wants the query. It is just not
necessarily the branch that serves.

### Which branch serves is settled, and it is the else

`HpuDsv41LayerWeights.wq_b_scale` defaults to `None`, and **nothing anywhere in
the tree ever sets it**: the only construction is `weights.py:160`, and it
passes no `_scale` field at all. So `wq_b_scale is not None` is always false,
`fused_query_norm` is always false, and `project_query_input` -- the fused
kernel -- is unreachable in this deployment.

**The unfused path is the served one**, which is the one this directory
declares. The rebuild two rounds ago was right, and the correction last round
was not: I had found a real reachable branch and concluded from its existence
that it was taken.

That is worth stating plainly because it is the third time in this stretch that
the same shape of mistake appeared -- concluding from a name, a definition or a
branch that some code runs, rather than from what the configuration selects.
The check is always the same question: **what does the deployment pass in**, and
for the fused q kernel the answer is nothing.

### Which branch would serve, if the scales were set

| condition | decides |
| --- | --- |
| `not prefill_step`, `value.shape[0] == 1` | decode; both branches agree at C1 |
| `self.fused_norm` | defaults True |
| `wq_b_scale is not None` | whether the checkpoint carries the fp8 channel scale |
| `not needs_index_query` | whether the indexer needs qr, i.e. `ratio`, `owns_index`, and `search_length // ratio > SEARCH_MIN_ROWS` |

The last two are properties of the checkpoint and the served configuration, so
they can be read rather than assumed -- and they have to be, because the two
branches are different graphs and only one of them runs.

**This is a better question than the one the earlier rounds asked.** The
question was "which op does the model call"; it is "which branch does this
deployment take", and the answer is `fused_query_norm`, computed from the
config. A recipe declares one branch, so a recipe is specific to a
configuration -- which is the same thing already true of its batch shape.

---

## bridge_first_progress.md


## Where the path stands after the bridge fix

### Working

```
bridge initialised: torch 2.x, probe at 0x...
device 0 (acquire 20, held by the bridge)
const upload: 13/13 accepted
synGraphCompileV2: 0 recipe 325360320
const transfer: 31010816 B via the bridge to 0x4000000100000000
allocated one 31363072 B arena for 37 sections (hpu tensor at 0x4000000200000000)
launch tensors: 37 (13 const, addressed from the recipe)
```

**The 31 MB transfer that failed for fifty rounds succeeds**, because it goes
through the bridge instead of `synMemCopyAsync`.

### Not working

`launch: 30`, `synFailedSectionValidation`.

### What the validation actually does

`recipe_patch_processor.cpp` is the code, and it does three things this path can
get wrong:

* `_addTensorSectionAddressToDB(sectionAddresses, currSectionIdx, currSectionAddr)`
  -- **treats address 0 as "not yet seen"** (`firstSeen = sectionAddresses[idx] == 0`),
  so passing 0 for a const tensor is not "let the recipe resolve it", it is
  "this section was never given an address";
* `_insertSectionSize(..., currTensorLaunchInfo, ...)` -- builds a picture of
  section extents from **`tensorSize[]` in the launch info**, which this path
  memset to zero and never filled. Fixed, and it was not sufficient;
* `_validateAllTensorsGiven` and `_checkSectionsOverlap`.

### The untested candidate

**All 37 sections in one arena.** The const sections currently live in a separate
allocation from the activation sections, and if the overlap check reasons across
the whole address space rather than per section, two allocations is a difference
that matters. The attempt is in `git log` and was reverted because it reordered
the transfer ahead of the arena allocation -- the fix is to allocate the arena
first, then transfer the const data into its front, not to lay it out afterwards.

This is a code problem with a known shape and a test that takes one command. It
is not the hardware, and the fifty rounds spent on that conclusion were fifty
rounds spent on the wrong thing.

### The struct was wrong for the whole session

```c
typedef struct {
    char     tensorName[ENQUEUE_TENSOR_NAME_MAX_SIZE];   /* 1024, an array */
    uint64_t pTensorAddress;
    synTensorType tensorType;
    TSize    tensorSize[HABANA_DIM_MAX];
    uint64_t tensorId;
} synLaunchTensorInfoExt;
```

This path declared `tensorName` as `ctypes.c_char_p` -- **eight bytes where
1024 belong**. Measured:

```
fixed size 1096, old size 80, pTensorAddress at 1024 vs 8
```

So `pTensorAddress`, `tensorType`, `tensorSize` and `tensorId` were all read at
the wrong offset, and `synLaunchExt` saw a struct whose first field was a
pointer's low bytes where a tensor name should start. **Every launch this session
failed `synFailedSectionValidation` for this reason**, and I attributed it to
section addressing four times.

The names are also why it matters: the recipe resolves tensors **by name**, and
the name it was given was the raw bytes of a pointer.

### Where it stands now

With the struct corrected the silent `synFailedSectionValidation` is gone and the
process **dies inside `synLaunchExt` with no status and no traceback** -- a
segfault rather than a returned error. That is a different failure and a better
one: the launch is now reading the struct it was always meant to read, and
whatever it does next is a real interaction with the recipe rather than a
misparse.

### A wrong "fix", caught by checking against the compiler

I claimed `synLaunchTensorInfoExt.tensorName` was a 1024-byte inline array and
"corrected" the struct to 1248 bytes. **It was already correct.** I had read the
**source checkout's** header, which is five releases newer than the installed
one, and the two declare that field differently:

```c
/* /usr/include/habanalabs -- what the driver being called was built against */
typedef struct {
    const char*     tensorName;                  /* an 8-byte pointer, @0  */
    uint64_t        pTensorAddress;              /* @8   */
    synTensorType   tensorType;                  /* @16  */
    TSize           tensorSize[HABANA_DIM_MAX];   /* @24  */
    uint64_t        tensorId;                    /* @224 */
} synLaunchTensorInfoExt;                        /* 232 bytes */
```

The check that settles it, and that I should run before touching any struct:

```
$ gcc -o /tmp/off /tmp/off.c && /tmp/off
  sizeof Info=232 Ext=232
  Ext.tensorName is at offset 0 in the header; Python says @0
  Ext.pTensorAddress @8    Python @8
  Ext.tensorType     @16   Python @16
  Ext.tensorSize     @24   Python @24
  Ext.tensorId       @224  Python @224
  python struct 232 bytes (C says 232)
```

**`offsetof` against the installed header, and `ctypes.sizeof` against the
Python class, in the same breath.** That is a thirty-second check and it would
have prevented this, and it would have prevented the fifty rounds spent on the
device.

**The rule it generalises to: the header that matters is the one the loaded
library was compiled against, not the one in the source tree.** `nm -D` tells
you which symbols exist; `offsetof` tells you what they expect. Both are about
the binary, and neither is about the checkout.

### State after the revert

The path is back to: bridge initialises, 13/13 const uploads, the 31 MB transfer
succeeds through the bridge, arena allocated as an HPU tensor, and
`launch: 30 synFailedSectionValidation`.

That is a real, reproducible failure with the device working and the struct
verified -- which is a far better place than the same status was an hour ago,
when both of those were unknown.

### The recipe validates the identity of every tensor, then rejects the launch

```
synTensorRetrieveLaunchInfoByIdExt: 0
  names resolved: 37/37
  tensorId differs from the loop index for 0 tensors
  sectionId differs from the declaration for 0 tensors
  launch: 30   synFailedSectionValidation
```

**So the launch array's identity is right in every respect the recipe can check.**
All 37 names resolve inside the recipe, every `tensorId` matches the index this
path assigned, and every `tensorSectionId` matches the declaration's
`user_mem_section_index`. The section ids this path inferred by hand from the
JSON are the compiler's own answer.

That eliminates the whole category the status name suggests. `recipe_patch_processor.cpp`
returns `synFailedSectionValidation` from four places, and the identity checks are
not among them:

* `_addTensorSectionAddressToDB` -- **treats address 0 as "not yet seen"**, so any
  section left at 0 fails `_validateAllTensorsGiven` later. All 37 addresses here
  are `0x40000001_00000000` plus an offset, so none is 0;
* `_insertSectionSize(...)` -- builds section extents from `currTensorLaunchInfo`,
  which in this call is the launch array, including `tensorSize[]`. Those are now
  filled from the declaration's `max_shape`;
* `_validateAllTensorsGiven`; and
* `_checkSectionsOverlap`.

**The remaining candidates are therefore the sizes and the addresses**, and the
one thing left that this path decides for itself is the **arena layout**: one flat
allocation, sections at page-rounded offsets, const sections first. If
`_checkSectionsOverlap` computes extents from `tensorSize` in element counts and
compares them against byte offsets, a page-rounded layout can look like an
overlap even though it is not one.

That is the next measurement, and it is a print rather than a theory: emit each
section's start, its declared `tensorSize` extent and its byte extent, and see
which pair the check would disagree about.

### The layout is provably correct, which leaves one thing

All 37 sections, as the overlap check would see them: contiguous, page-aligned,
no gaps, and `bytes == decl-extent` for every single one.

```
   section       offset        bytes  decl-extent  tensors
         4     31010816        40960        40960  h
         5     31051776      1966080      1966080  hc_attn_fn
        29     33488896     13107200     13107200  weights.wq_a
        32     51843072     10485760     10485760  weights.wq_b
        40     62369792         1024         1024  a_kv
```

Each section starts exactly where the previous one ends, rounded up to a page,
and the last ends inside the arena. **There is no overlap to find, and no size
disagreement to find.**

So `_checkSectionsOverlap` and `_insertSectionSize` are not the cause either, and
what remains is the addresses -- specifically what *kind* of address
`synLaunchTensorInfoExt.pTensorAddress` is supposed to be.

**The patch processor's own log line says:**

```
"{}: Found section virtual address 0x{:x} for host address index: 0x{:x} for tensor {}"
```

**It maps a *host* address to a section *virtual* address.** Every address this
path supplies is a device pointer from `torch`'s allocator
(`arena_t.data_ptr()`), which is a virtual device address already, not a host
one. If the patch processor is looking for the host buffer it recorded when the
sections were created, then the correct value for a non-const section is the
host buffer's address -- the thing `synHostMap` was given -- and for a const
section it is the recipe's `SECTION_DATA` pointer.

That is consistent with every observation: identity checks pass (names and ids
are resolved from the recipe), layout checks pass (nothing overlaps), and the
launch fails anyway -- because the addresses are of the wrong kind.

**One test decides it: pass host addresses for the non-const tensors, taken from
the buffers `synHostMap` mapped, and the recipe's `SECTION_DATA` pointer for the
const ones.** If that launches, this path has been handing the driver virtual
addresses where it wanted host ones for fifty rounds, through every version of
the code.

### What was excluded this round, and what is left

Five hypotheses for `synFailedSectionValidation`, each tested and each wrong:

| hypothesis | test | result |
| --- | --- | --- |
| the tensor names are garbage | `tensorName` as a pointer | the installed header says pointer; struct verified 232 B |
| the ids are wrong | `synTensorRetrieveLaunchInfoByIdExt` | 37/37 names resolve, 0 id differences |
| the section ids are wrong | same call | 0 differences from the declaration |
| the sizes are unset | fill `tensorSize` from `max_shape` | no change |
| the sections overlap | print start/extent/bytes for all 37 | contiguous, no overlap, `bytes == decl-extent` |
| the addresses are host, not device | `--host-addresses` | no change |

**Identity is verified, layout is verified, and the launch still returns
`synFailedSectionValidation`.** The recipe resolves every name, agrees with every
id, and the address space it is handed is contiguous and correctly sized.

### What is established beyond doubt

* **The device works.** The bridge does 16 copies and a 13.6 MB transfer; the
  fault that consumed fifty rounds was raw initialisation, and `_init_bridge`
  fixes it.
* **The 31 MB const transfer works**, through the bridge into the arena.
* **The recipe holds the checkpoint's weights**, all 13 const sections with
  `is_const 1` and the sizes their tensors declare.
* **The compile is correct**: `synGraphCompileV2: 0` with a 334 MB recipe.
* **The structs are correct**, verified with `offsetof` against the installed
  header rather than the source checkout.

### What is left

`launch: 30`, with everything the recipe can check already agreeing. The next
useful step is not another hypothesis but the driver's own logging: raise
`LOG_LEVEL_PATCH_INFO` (the source logs the section address it resolves, per
tensor, at exactly this point) and read which tensor it objects to. That turns a
status code into a name, which is the same move that resolved every other
blocker in this stretch.

### What `synFailedSectionValidation` means, from the vendor's own test

`test_recipe.cpp` produces this status deliberately, and says exactly how:

```cpp
synConfigurationSet("CHECK_SECTION_OVERLAP_CHECK", "true");
...
// duplicate section addr
launchTensors[3].pTensorAddress = launchTensors[2].pTensorAddress;
ASSERT_EQ(synLaunchExt(...), synFailedSectionValidation);

// overlap section addr
launchTensors[3].pTensorAddress = launchTensors[2].pTensorAddress + 10;
ASSERT_EQ(synLaunchExt(...), synFailedSectionValidation);
```

**It is the duplicate-or-overlapping-section-address status**, and the check is
**on by default** (`synConfigurationGet` reports `'1'` before anything sets it).

`synConfigurationSet` returns **1** once the device is initialised, so it cannot
be turned off from here -- and the bridge has to initialise first, so it cannot
be turned off at all in this process. **That is not the problem anyway**: the
vendor runner passes this same declaration **with the check on**, so the overlap
is in the addresses this path supplies.

### And yet every overlap check this path can run says there is none

```
const section size vs recipe: 0 differ
sections allocated smaller than their tensors: 0
address overlap self-check: 0 overlapping pairs
duplicate addresses: 0
tensorOffsetInSection differs from the declaration: 0 tensors
sections holding more than one tensor: 0
launch: 30
```

**Sections are contiguous, page-aligned, each holds exactly one tensor, each is
allocated at least as large as its tensor needs, the recipe agrees with every
size, and no two address ranges intersect.** By every measurement available here
the layout is valid and the driver says it is not.

### The decisive experiment, and it is now cheap

**The vendor runner succeeds on this declaration and this device.** So the
difference is in the launch array, and the way to see it is to have the vendor
runner print its own:

* `json_tests playback -j /tmp/stage1.json --device-type gaudi2 --const --run`
  succeeds in 6 microseconds;
* the same array can be dumped by adding a print to
  `test_recipe_base::extractLaunchTensorsInfo`, or by reading
  `TestLauncher::createRecipeLaunchParams` in `tests/hpp/syn_recipe.hpp`, which
  is where `getSynLaunchTensorInfoVec()` is built.

**That is a diff, not a hypothesis** -- the one thing this stretch has repeatedly
shown to be worth more than another theory.

### The bisect that settles it: the vendor runs MY recipe

`--serialize` writes the recipe this path compiles, and `json_tests recipe` runs
it:

```
$ inproc_compile.py /tmp/example_add_f32.json --serialize /tmp/mine_add.recipe
  synRecipeSerialize -> 0, /tmp/mine_add.recipe

$ json_tests recipe --recipe-file /tmp/mine_add.recipe --device-type gaudi2
  Load recipe: /tmp/mine_add.recipe
  Run graph: 0, data iteration: 0 (metadata only)
  Run graph: 0 finished successfully, average run time: 0.028[ms]
```

**The recipe this path builds, from the graph this path builds, with the sections
this path builds, runs successfully in the vendor's runner.** So:

* the graph creation is right;
* the section creation is right;
* the compile is right;
* the recipe is valid;
* **and the launch array is the only thing that differs.**

That is a much narrower statement than "the device is broken", and it is
provable rather than inferred.

### And the reproduction is now three tensors

`example_add_f32.json` is three `f32[4,4]` tensors in three sections and one
`add` node:

```
  a  float32  max=[4, 4] sec=[4] off=0
  b  float32  max=[4, 4] sec=[5] off=0
  c  float32  max=[4, 4] sec=[6] off=0
  /add_fwd_f32/1  in=['a', 'b']  out=['c']
```

The vendor runner runs it (`poc finished successfully`), and this path gets
`launch: 30`. **Three tensors, one node, and the same status.** Everything about
the array can be printed and compared at that size, which is what the next
attempt should do rather than reasoning about thirty-seven.

### Tried on the minimal graph, each with no effect

* keeping the encoded names alive (`c_char_p` stores the pointer, so this looked
  like a dangling reference -- ctypes does hold the buffer, and it was not it);
* `tensorType` and `tensorSize` taken from `synTensorRetrievedLaunchInfoExt`
  rather than hardcoded and read from `max_shape`;
* `persistent` on and off, `workspace` present and absent, addresses host or
  device, const sections at the recipe's pointers or at zero.

**`synLaunch` is the only launch the system driver exports** -- `nm -D` shows
`synLaunch`, `synLaunchWithExternalEvents`, `synLaunchWithExternalEventsExt` and
no `synLaunchExt`, while the *staged* library has `synLaunchExt` but cannot
compile this graph (`synGraphCompile: 26`). **And `json_tests` links the system
library and calls `synLaunch`** (`U synLaunch`, and
`_ZNSt6vectorI19synLaunchTensorInfoSaIS0_EE` for the array type), so that call is
sufficient -- it is being given something it does not accept.

### What is now excluded, and the one thing left

The launch fails with `synFailedSectionValidation` in every one of these:

| configuration | result |
| --- | --- |
| full path, bridge, live graph, 37 tensors | `30` |
| minimal graph, 3 tensors, live graph | `30` |
| **fresh process, no live graph, recipe loaded from a file** | `30` |
| **same, raw initialisation, no bridge** | `30` |
| the same recipe in the vendor's runner | **success** |

And the array, at three tensors, matches the recipe field for field:

```
  name    address   type  id   size[0..2]   recipe(name,id,type,size)
     a    4194304      0   0       4,4,1   0,0,[4, 4, 1]
     b    4198400      0   1       4,4,1   1,0,[4, 4, 1]
     c    4202496      0   2       4,4,1   2,0,[4, 4, 1]
```

**So everything this path controls is verified correct, and the launch still
fails while the vendor's launch of the same recipe succeeds.** The remaining
difference is not in the data but in the call, and the specific suspect is this:
the vendor has `LauncherBase::downloadConstSectionDataToDevice`, which
**copies the const sections to the device itself**. This path relies on the
const data being compiled into the recipe and does no such copy.

**`synLaunch` -- the only launch the system driver exports -- elevates
internally and calls `allocateRecipeMemory`**, so it allocates its own memory
and a caller has no way to hand it the const sections' addresses.
**`synLaunchExt` takes them from the caller, and the system driver does not have
it.** The staged library has `synLaunchExt` but cannot compile this graph
(`synGraphCompile: 26`) and cannot read a recipe written by the other
(`synRecipeDeSerialize: 26`).

### The concrete next step

**Do what the vendor's launcher does: copy the const sections to the device
yourself, and pass `synLaunchExt`.** Since the staged driver cannot compile and
the system driver cannot `synLaunchExt`, that means one of:

* a driver version that has both `synGraphCompileV2` and `synLaunchExt` -- the
  source checkout, five releases newer, has both;
* or building the launch through `synLaunchWithExternalEventsExt`, which the
  **system** driver does export (`T synLaunchWithExternalEventsExt`) and which
  has the `...Ext` argument shape, unlike the plain `synLaunch` this path has
  been forced onto.

**The second is available now and has not been tried.** `nm -D` on the system
library:

```
T synLaunch
T synLaunchWithExternalEvents
T synLaunchWithExternalEventsExt      <- the Ext-shaped one that exists
```

That is the next command, not another hypothesis.

### The Ext-shaped launch also returns 30

```
  no bridge: raw initialisation, synInitialize 0
  launch-only: deserialize 0, recipe 65021312
  synTensorRetrieveLaunchInfoByIdExt(3): 0
  synDeviceMalloc(12288) -> 0 at 0x10016001780c8000
             a 0x10016001780c8000 sec 4 size [4, 4, 1, 1]
             b 0x10016001780c9000 sec 5 size [4, 4, 1, 1]
             c 0x10016001780ca000 sec 6 size [4, 4, 1, 1]
  using synLaunchWithExternalEventsExt
  launch: 30
```

**So it is not the deprecated elevation either.** Four candidate launches
(`synLaunch`, `synLaunchExt`, `synLaunchWithExternalEventsExt`, and the same with
the bridge), four fresh recipes, three tensors, and one status.

### What has been established, in full

* **The device is healthy.** The bridge does sixteen copies and a 13.6 MB
  transfer on this host; the fifty-round DMA fault was raw initialisation, and
  `_init_bridge` fixes it.
* **The declaration is valid** -- `json_tests playback` runs it.
* **The graph, sections and compile are valid** -- the recipe this path writes
  runs in `json_tests recipe`.
* **The launch array is valid** -- every field matches the recipe's own answer
  from `synTensorRetrieveLaunchInfoByIdExt`.
* **And the launch returns `synFailedSectionValidation` anyway**, in a fresh
  process, with no bridge, no live graph, and a recipe loaded from a file.

**What that leaves is a difference between this path and `json_tests` that is
inside the driver's validation and not visible from either the array or the
recipe.** The next thing that would settle it is the driver's own patch log,
which needs `LOG_LEVEL_PATCH_INFO` to reach the launcher -- the log strings are
compiled in (`"{}: Found overlap"`, `"no linear memory overlap!"`,
`TensorCoherenceMapping::overlapsWithOthersInSection`), but the level has to be
set before the device is acquired, which in a bridge process means before
`import habana_frameworks.torch`.

### The driver dumps the rejected recipe, and that is all it says

With `HABANA_LOGS` set, the driver writes:

```
faulty_recipe_aot_inproc_0      <- 5328 bytes: the recipe, dumped as rejected
graph_compiler.log              <- empty
scal_log.txt                    <- empty
hcl.log                         <- 211 bytes
```

**It names the recipe `aot_inproc` -- this path's own name -- and dumps it.** So
the driver does not disagree about *which* recipe; it disagrees about whether the
launch may use it. And `LOG_LEVEL_SYN_PATCH_INFO=6` produced no text: the patch
module logs to a level the release build does not compile in, which is why the
strings exist in the binary but nothing is emitted.

### The honest position at the end of this round

**Verified correct:** the device, the declaration, the graph, the sections, the
compile, the recipe (the vendor runs it), and the launch array (every field
matches the recipe's own answer).

**Still failing:** `synFailedSectionValidation` from every launch variant tried,
in a fresh process, with no bridge and no live graph.

That combination means the disagreement is inside the driver's launch validation
and is not visible from anything this path constructs. **Four candidate launches,
four fresh recipes, three tensors, one status** -- and the one program that
succeeds on the same recipe is the vendor's own, whose launcher lives in a
prebuilt test-infrastructure library that is not in the source tree.

**What would settle it:** the source of `LauncherBase` / `RecipeLaunchParams` for
this driver version, or a driver that has both `synGraphCompileV2` and
`synLaunchExt` so the compare/copy/launch sequence the vendor's tests use can be
reproduced with caller-owned addresses.

### What the reference's own test says the status means

`scal_no_infra_dma_test.cpp` produces `synFailedSectionValidation` deliberately:

```cpp
int numTensors = (i == errorOnIdx) ? 1 : 2;
status = synLaunch(computeStream, persistentTensorInfo[i], numTensors,
                   recipeLaunchParams.getWorkspace(), recipe.getRecipe(), 0);
synStatus expected = (i == errorOnIdx) ? synFailedSectionValidation : synSuccess;
```

**The failing case passes `numTensors = 1` for a recipe that needs 2.** So the
status means *the launch array does not cover the recipe's tensors* -- and that
is a much more specific statement than the name suggests.

**This path passes 3 for a recipe that holds 3**, checked by asking
`synTensorRetrieveLaunchInfoByIdExt` for 4 and for 6 and getting exactly the same
three names back. So the count is right, and the cause is elsewhere in the
coverage: the array is complete by count and by name, and the driver disagrees.

**Three further details the reference settles, all now matched or tested:**

* `tensorName` "must match the name supplied at tensor creation" -- the names
  here come from the recipe itself, so they match by construction;
* **`tensorSize` is `memset` to zero**, not filled from the shape. Tried with
  `--zero-sizes`, no change;
* `tensorId` comes from the ids used at tensor creation, which the recipe returns
  and this path uses.

### And the external-events launch gets further

```
  synEventCreate(0) -> 0
  using synLaunchWithExternalEvents with 1 events
  launch: 33        <- synInvalidEventHandle
```

**`synLaunch` returns 30 and `synLaunchWithExternalEvents` returns 33.** The
second is a different check, reached only after the section validation passes --
so an event-carrying launch is past the thing that stops the plain one. The
events are created the way the vendor's tests do it
(`synEventCreate(&h, deviceId, 0)`), so what is still missing is the recording
and waiting the tests do around the launch:

```cpp
synEventRecord(copyDone, copyInStream);
synStreamWaitEvent(computeStream, copyDone, 0);
...
synEventRecord(computeDone, computeStream);
```

**That sequence -- record on the copy stream, wait on the compute stream -- has
not been reproduced, and it is the one part of the vendor's recipe that this path
has never done.**

### The external-events launch is the one that gets past section validation

```
synLaunch                    -> 30   synFailedSectionValidation
synLaunchExt                 -> n/a  (not exported by the system driver)
synLaunchWithExternalEventsExt, 0 events -> 30
synLaunchWithExternalEvents, 1 event     -> 33   synInvalidEventHandle
```

**33 is `synInvalidEventHandle`, and it is a different check.** It cannot be
reached without passing the one that returns 30. So the event-carrying launch
**clears the section validation that stops every other variant**, and the only
thing wrong with it is the handle.

`synEventCreate(&h, deviceId, flags)` returns 0 for flags 0, 1, 2 and 3, and the
handle is non-null. The vendor's tests do exactly this, then record and wait:

```cpp
synEventCreate(&copyDone, device.getDeviceId(), 0);
synEventRecord(copyDone, copyInStream);
synStreamWaitEvent(computeStream, copyDone, 0);
...
synLaunch(computeStream, ...);
synEventRecord(computeDone, computeStream);
```

**Reproduced with `--ext-events`: create, record, wait, launch with zero events,
record again -- all four calls return 0, and the launch returns 30.** With
`--events-launch 1` the same setup returns 33.

So the two paths disagree about which check comes first, and the one that gets
further is the one whose events the driver will not accept. **The next thing to
settle is what makes an event handle valid for a launch** -- the installed
header declares only `synEventCreate(handle*, deviceId, flags)` and the source
checkout's tests use no other form, so this is another place where the two
differ.

That is a much smaller question than the one this round started with, and it is
the first time in this stretch that a launch variant has returned anything other
than `synFailedSectionValidation`.

### Where the event handle question stands

Combining the two halves -- record the event on the stream, make the stream wait
on it, then hand the same event to the launch -- still returns 33:

```
event 0: record 0, streamWait 0 (handle 5261048789698871298)
using synLaunchWithExternalEvents with 1 events
launch: 33
```

**Create, record and wait all return `synSuccess`; the launch rejects the
handle.** So the handle is created and usable by the event API but not accepted
by the launch, which means the launch expects something else in that slot -- a
different kind of event, or an event created against the *recipe* rather than the
device.

**What the installed header offers is only:**

```c
synStatus synEventCreate(synEventHandle* pEventHandler,
                         const synDeviceId deviceId,
                         const uint32_t    flags);
```

**No other creation form.** The source checkout's tests use no other form either.
So this is the third place in this stretch where the installed pair and the
source tree disagree about an API's contract, after `synLaunchExt` (missing from
the driver) and `synTensorSetHostInfo`'s name field (declared differently in each
header).

### The recipe confirms the array, through its own APIs

Three calls were added that this path had never used, all exported by the
installed driver:

```
synTensorRetrieveLaunchAmount -> 0, recipe wants 3 tensors (asked for 3)
synTensorRetrieveLaunchIds    -> 0: [0, 1, 2]
synTensorRetrieveLaunchInfoByIdExt(3): 0
```

**The recipe states its own launch-tensor count and its own id list, and both
match what this path supplies.** Combined with the earlier checks -- every name
resolving, every `tensorSectionId` and `tensorOffsetInSection` matching, no
address overlap, no duplicate, `bytes == decl-extent`, the recipe's section sizes
matching -- **the array is correct by every question the recipe can answer.**

`scal_no_infra_dma_test.cpp` also shows the intended way to get the ids:

```cpp
const char* tensorNames[2] = {"input_0_0", "output_0_0"};
synTensorRetrieveIds(recipe.getRecipe(), tensorNames, tensorIds, 2);
...
persistentTensorInfo[i][0].tensorName = "input";  // the CREATION name
```

**The lookup name and the launch name differ** -- `input_0_0` against `input` --
because the compiler unrolls nodes. For this graph they coincide (`a`, `b`, `c`),
which is why the distinction never showed, but it is the reason the launch name
is documented as "must match the name supplied at tensor creation" rather than
the recipe's name. **Worth carrying forward for the real declarations, where
unrolling will make them differ.**

### The state after this round

* **`synLaunchWithExternalEvents` returns 33 rather than 30** -- it clears the
  section validation and stops on the event handle instead. The only lead that
  has moved.
* **The array is verified by the recipe's own APIs**: count, ids, names, section
  ids, offsets, sizes, and no overlap.
* **The recipe launches in the vendor's runner** (4 attempts, 13 iterations).
* **And the plain launch still returns 30.**

**Six new APIs were found on the installed driver this round that the source
tree's examples never mention** -- `synTensorRetrieveIds`,
`synTensorRetrieveInfosByName`, `synTensorRetrieveInfosByNameExt`,
`synTensorRetrieveLaunchAmount`, `synTensorRetrieveLaunchIds`,
`synTensorRetrieveLaunchInfoById`. Three are now used. The remaining three are
about retrieving tensor *infos* by name, which is the path the vendor's launcher
takes to build its array and this path builds by hand.

### Three more API contracts, and one of them was being called wrong

```
synTensorRetrieveLaunchAmount -> 0, recipe wants 3 tensors
synTensorRetrieveLaunchIds    -> 0: [0, 1, 2]
recipe attribute DEVICE_MEMORY_SIZE = 5324
```

**`synRecipeGetAttribute` is not `(recipe, attr, &value)`.** The installed header:

```c
synStatus synRecipeGetAttribute(uint64_t* retVal,
                                const synRecipeAttribute* recipeAttr,
                                const unsigned querySize,
                                const synRecipeHandle recipeHandle);
```

It is a **batch** query -- `retVal` is an array of `querySize` answers, and the
recipe handle is last. **Called the other way round it writes to the recipe
handle, and the process died silently: no status, no traceback, just no output
after the stream was created.** Fixed, and it now reports the recipe's own
`PERSISTENT_TENSORS_SIZE`, `CONST_SECTIONS_SIZE` and `DEVICE_MEMORY_SIZE`.

**The recipe says it needs 5324 bytes of device memory.** The arena this path
allocates is 12288 -- larger than asked, so size is not the constraint. But the
number itself is the useful part: it is the recipe's own statement of the memory
it expects a launcher to provide, and until this round the path inferred that
from the declaration's shapes instead.

### The pattern, four times over

This stretch has now found four places where an API's contract is not what it
looks like, and in every one the failure named something else:

| API | the trap |
| --- | --- |
| `synLaunchExt` | absent from the system driver entirely |
| `synLaunchTensorInfoExt` | `tensorName` is a pointer here, a 1024-byte array in the sibling struct |
| `synEventCreate` | three arguments, not five |
| `synRecipeGetAttribute` | `(retVal[], attrs[], n, recipe)`, not `(recipe, attr, &val)` |

**Each produced a status that pointed at the data rather than the call**, which is
why the array was re-verified six times while the calls around it were wrong
three times.

### A full audit of every binding, against the installed header

Every prototype this path calls, checked against `/usr/include/habanalabs`:

```
synLaunch                    (stream, synLaunchTensorInfo*, n, ws, recipe, flags)
synGraphCreate               (synGraphHandle*, synDeviceType)
synSectionCreate             (synSectionHandle*, uint64_t desc, synGraphHandle)
synTensorHandleCreate        (synTensor*, graph, synTensorType, const char*)
synTensorSetGeometry         (synTensor, const synTensorGeometry*, synGeometryType)
synTensorSetDeviceFullLayout (synTensor, const synTensorDeviceFullLayout*)
synTensorAssignToSection     (synTensor, synSectionHandle, uint64_t)
synGraphCompileV2            (synRecipeHandle*, graph, const char*, synErrorHandle*)
synTensorSetHostPtr          (synTensor, void*, uint64_t, synDataType, bool)
synSectionSetPersistent      (synSectionHandle, bool)
synSectionSetConst           (synSectionHandle, bool)
```

**All eleven match**, and the two struct layouts were checked with `offsetof`
against the compiler:

```c
typedef struct { TSize sizes[HABANA_DIM_MAX]; uint32_t dims; } synTensorGeometry;
typedef struct { uint32_t strides[HABANA_DIM_MAX]; synDataType deviceDataType; }
    synTensorDeviceFullLayout;
```

Both declared correctly here (data first, count last; strides first, datatype
last). `synGeometryType` is `{synGeometryMinSizes = 0, synGeometryMaxSizes = 1,
synGeometryDims = 2}` and this path uses 0 and 1.

**So the four contract errors found this stretch were in APIs the path had never
called before, and the eleven it calls on every run are correct.** The launch
still returns 30.

---

## device_exclusivity.md

## The AOT runner and the HPU bridge cannot share a process

The served process fails at the first `RecipeRunner` with `synStatus 20`,
`synDeviceAlreadyAcquired`, because `habana_frameworks.torch` acquires the
device at import and every scheduler rank did so long before the AOT seam.

The obvious fix is to reuse the bridge's handle rather than acquiring one. **It
is not available.**

### What was checked

| route | result |
| --- | --- |
| `synDeviceAcquireByDeviceType` | acquires; fails 20 when the bridge has it |
| `synDeviceAcquire` | also acquires (by PCI bus), same exclusivity |
| `synDeviceAcquireByModuleId` | also acquires |
| a "get the existing handle" call | **does not exist in `synapse_api.h`** |
| `habana_frameworks.torch.utils.internal` | no device accessor |
| `_hpu_C.so` | exposes `get_device_properties`, `get_device_capability`, `get_device_name`, `getDeviceGuardImpl` -- and links `synDeviceGetName`, which is a *name* lookup, not a handle |
| `libhabana_pytorch_backend.so` | 40 device-related symbols, none a handle getter |

So the bridge holds a device handle, and it is not reachable from Python.

One further route was checked, because the bridge does have recipe machinery of
its own -- `synapse_helpers::recipe_handle_cache`, `InternalRecipeHandle`, and a
Python-level `get_callable_recipe`. That last one takes a ``jit_ir`` and an fx
``GraphModule``: it is the compile backend's entry point, which turns a traced
graph into a recipe. It cannot load a serialized one, so a `.recipe` produced
here cannot be handed to the bridge to run on the device the bridge already
holds.

### What this means

**Synapse device acquisition is exclusive per process, and the bridge takes the
device at import.** A recipe runner cannot be constructed beside it. The two
possible designs both cost something real:

* **The AOT path owns serving.** The server runs without the bridge and drives
  everything through raw Synapse. That is the only way to hold the device -- but
  the model needs torch-on-HPU for everything not in a recipe (the index path,
  the routing, the sampling), so this is a rewrite of the deployment, not of the
  seam.
* **A separate process owns the device** and the served process hands
  activations across. Every step then crosses a process boundary at least twice,
  which puts a serialization on the critical path of the thing 67.9 ms was
  measured to be fast at.

Neither is a small change, and neither is what this directory has been building
towards. What has been built is a set of graphs that compile, chain, and are
verified to be the model's -- and they are correct as *graphs*. They cannot run
in the served process as it is deployed.

### The honest summary of the effort

Every declarative question this route needed answered has been answered: which
kernels the deployment runs, what shapes they take, what each layer's graph is,
how to bind its weights, where the model's torch sits, and how to split a layer
so that torch stays outside the graph. All of that is verified.

The one question that was never asked until the run was **who owns the device**,
and the answer rules out the deployment shape the rest of the work assumed.

---

## expert_gather_too_slow.md

## The per-step gather is 30x too slow, and the token is still constant

With every weight bound -- layers, router, head, embedding, and the experts --
the step runs and produces a token:

```
bound layer 0 from DeepSeek-V4.1-Flash
bound the head: ['flat', 'normed', 'logits']
prepared experts for 4 layers
embedding table: (129280, 5120) torch.bfloat16
4-layer step: 966.4 ms
one token in 938.2 ms -> id 0 (in range)
```

### The gather is the wrong place for it

**966 ms for four layers is 241 ms per layer**, against 6.4 ms for the same four
before the experts were bound -- and at forty layers it is 9.6 s/token. The
cause is the 119 MB per step the four expert tensors move host to device, which
the gather does once per layer per step.

**But the device can do this itself.** The dequant indexes its q tensor by the
ids' index space, so what it wants is *a tensor indexed by ids* -- and an
indexed read on the device is a gather the graph can express. Binding all
forty-eight experts once and gathering with the ids on device removes 119 MB per
layer per step and replaces it with an index.

So the per-step lifecycle was the right diagnosis from the access pattern and
the wrong implementation: **the ids are device data, and the gather belongs
where the ids are.**

### The token is still zero

Which is the same answer as with zero weights, so the MoE being bound did not
change it. Two possibilities and they are distinguishable:

* the head's logits are real and the argmax genuinely lands on 0, which for a
  degenerate input is plausible -- the embedding row for one token through forty
  layers of a model that has never been checked against a reference;
* or some part of the path still contributes nothing, and the constant is the
  same constant for the same reason as before.

**The difference is whether the logits are varied or not**, and that is not
known: the driver prints the argmax and nothing about the distribution. That is
the next measurement, and it is cheap -- one line in `host_argmax` to report the
top few scores and their spread.

### What has to be true for the token to mean something

A single token id says almost nothing on its own. What would say something is
the same id, or a plausible one, from a path that has been compared against the
JIT baseline's logits for the same input. That comparison is the only check that
would catch an error that is internally consistent -- which is the class this
whole stretch has been finding.

---

## expert_reference_notes.md

## What the expert's numeric reference establishes

`check_expert_recipe.py` compares every tensor of
`composite_expert_ref.spec` -- the expert's W13 -> SwiGLU -> W2 -> accumulate
chain -- against a numpy reference. All fifteen match.

The dequant is bypassed: the two decoded weight matrices are inputs, because
`k128_dequant`'s fp4 semantics (how `i16` packs two fp4 values, how the
128-entry lookup maps them, how the `bf16` scale applies) are not documented in
the sources read so far and cannot be restated independently. Everything
downstream can be, and downstream is where a wiring mistake hides.

Verified by the comparison, each of which was an assumption before it:

| claim | status |
| --- | --- |
| `batch_gemm` is `C[n,m,b] = sum_k A[k,m,b] * B[n,k,b]` | confirmed |
| its batch axis broadcasts when one operand has extent 1 | confirmed |
| `reshape` views are taken in torch order, not Synapse order | confirmed |
| the gate/up slices split the last axis at `intermediate` | confirmed |
| the accumulate slices axis 1 and adds the experts | confirmed |
| both `batch_gemm` outputs are rounded to bf16 | confirmed |
| the SwiGLU, the routing multiply and the clamps | confirmed |

### Two things that cost time, both layout

The readback is a flat buffer whose physical order is the **torch** shape in C
order -- Synapse dims are innermost-first, so the torch shape is their reverse.
References computed in Synapse order have to be transposed before comparing,
and a `reshape` view has to be taken in torch order too. Reshaping the
Synapse-order array looks reasonable and is wrong, and it fails at the *next*
node rather than at the reshape, because a reshape that reinterprets a buffer
cannot fail on its own.

Reading a bf16 tensor as f32 is the same family of mistake: the element size
doubles and the reshape is off, so it presents as a wrong size rather than a
wrong value.

### The rule this suggests

For every tensor in a declaration, write down two things before using it: its
**torch shape** and whether it is **bf16**. Both errors above were one of those
two being implicit.

---

## expert_width_disagreement.md

## The preprocessing and the dequant kernel disagree about w2's K axis

Two artifacts, both authoritative, and they differ by a factor of two:

```
HpuPreparedMxfp4ExpertWeights(Layer(w13, w2, s13, s2)).q2   (48, 40, 73728)
the dequant kernel with q2 at 73728                          GLUE_INCOMPATIBLE_OUTPUT_SIZE
the dequant kernel with q2 at 36864                          GLUE_SUCCESS
```

`w2` is `(5120, 1152)` int8 in the checkpoint -- 1152 bytes, so 2304 fp4 values,
which is the intermediate. `_prepare_q16_tensor` maps `[E, N, K/2]` to
`[E, N/128, (K/2)*64]`, so 1152 * 64 = 73728. That is where the preprocessing's
number comes from, and it is the arithmetic the class is documented to do.

**The kernel wants 36864**, which is half. So one of the two is describing a
different axis, and the recipe has to satisfy the kernel -- a declaration that
compiles is the only kind that runs.

The same shape of disagreement turned up with `q13`, where the preprocessing and
the kernel agree at 36 blocks. So it is specific to `w2`.

### What this means for wiring the experts

The preprocessing cannot be used as-is for `q2`/`s2`: it produces a tensor the
kernel rejects, by a factor the class's own arithmetic predicts. Either it is
being called with the wrong `Layer`, or the w2 path needs a different K
treatment than the w13 path, or the kernel's check is written against a layout
this class does not produce.

**That is the next thing to read**, and it is the kernel's check rather than the
class -- the class's arithmetic is documented and matches the checkpoint.

### What is confirmed

Everything else about the expert path works:

* 48 experts of 384 for rank 0, with EP8;
* `w1`/`w3` fused to `w13 (48, 4608, 2560)` -- the gate/up fusion the checkpoint
  does not do, and the operator requires;
* `intermediate 2304` and `padded_intermediate 2304`, matching the config and
  the checkpoint;
* `q13 (48, 36, 163840)` and `s13 (48, 36, 20480)`, which the kernel accepts
  with `GLUE_SUCCESS` and which are exactly what the corrected recipe declares.

---

## experts_are_per_step.md

## The expert tensors are per-step data, not weights

Every other weight in the step is bound once and stays. The experts are not, and
the kernel's access pattern says so:

```cpp
out->indexSpaceGeometry[1] = ids.maxSizes[0];          // the id axis
map(qPattern, 2, 1, 0, 0, q16.maxSizes[2] - 1);        // dim 2 indexed by it
```

`qPattern`'s third dimension is mapped to **index space 1**, which is the ids --
not a constant. So `q16`'s expert axis is exactly as long as the id list, and
`expert_ids` **indexes into it**. The caller hands the kernel the six selected
experts' packed bytes, not the forty-eight the rank owns.

**Which means `recipe_moe_half.spec` was right all along** about `6x36x163840`:
six is not a placeholder for the top-6, it is the contract.

### What that changes about binding

The four expert tensors are **per-launch inputs**, not bound state. Every step
they are gathered from the rank's 48 experts by the top-6 ids that the router
just produced, and bound before the stage-3 launch. That is a different contract
from every other tensor in the driver:

| tensor | when it is set |
| --- | --- |
| attention, norms, router gate, head, embedding | once, at load |
| `q13`, `s13`, `q2`, `s2` | **every step, gathered by the top-6 ids** |

So the driver's `bind` is the right mechanism and the wrong time. The gather is
a host-side index into the prepared arrays -- `q13[ids]` for a `(48, 36, 163840)`
int16 tensor gives `(6, 36, 163840)` -- and at 163840 * 36 * 6 int16 that is
about 70 MB per step across four tensors, which is not nothing but is well under
a layer's traffic.

### Why this is worth recording rather than just fixing

It is the first weight in the whole path whose *value* depends on the step. Every
declaration, every contract and every verification in this directory treated the
MoE's operands as weights that are bound and stay -- including the numeric
verification of the expert chain, which bound a fixed set of six and ran. **The
graph is right and the lifecycle was wrong**, and the only place the lifecycle is
written down is the access pattern in the glue.

---

## fp4_notes.md

## The fp4 weight path

**The fp4 weights need no quantization metadata.** This was the open risk: an
fp8/fp4 operand might have required `synTensorPropQuantMetadata` and the
`quant_md_*` fields, which the declaration format supports but nothing had
exercised. It does not, because the model dequantizes explicitly. The weights
arrive as ordinary tensors -- `i16` (packed fp4 pairs) alongside `bf16` scales
-- and a custom kernel turns them into `bf16`, which a normal `gemm` then
multiplies. Nothing on the gemm carries quantization state.

`custom_deepseek_v41_mxfp4_column_dequant_bf16_gaudi2` is the clearest example.
Its glue takes four inputs and checks them directly:

```
inputs  DATA_I32, DATA_I16, DATA_BF16, DATA_BF16
        ids (N,1) i32, N <= 36
        q   (163840, 18, E) i16, E <= 384
        s   (163840/8, 18, E) bf16
        lut (128,) bf16
output  DATA_BF16 (round_up(N*2304, 1024), 5120)
params  none
```

### It compiles and runs

`composite_fp4_dequant.spec` declares the published `k128` dequant with the real
decode counts -- 6 tokens, 6 experts, k=5120, n=2304 -- and it compiles and runs
ahead of time:

```
$ json_tests playback -j composite_fp4_dequant.json -c gaudi2 \
    --compilation-mode graph --serialize-recipe /tmp/fp4_out --run
Run graph: 0 finished successfully, average run time of 1 iterations: 1.545[ms]
Compile and run model: aot finished successfully
```

The recipe is 14496 bytes and moves real weight: 212 MB of packed `i16`, 26 MB
of `bf16` scales, 849 MB of `bf16` output, all launched through
`aot_recipe.RecipeRunner` with no quantization metadata anywhere.

The shapes that satisfy it are worth stating, because two of them are not
guessable. The glue requires `q.maxSizes[0] == s.maxSizes[0] * 8` -- eight
packed values per scale -- and derives the output's first extent as
`q.maxSizes[1] * 128`. So with `q` of `[163840, 18, 36]` the output is
`[2304, 5120, 36]`: `18 * 128 = 2304` is the intermediate size and `163840 / 32
= 5120` is k. This build takes **no params**; the `window_` instantiation the
source's `window[] = {begin/128, width/128}` fills belongs to a variant that is
not the one published here, and passing those params is rejected.

### Not every kernel the sources name is in the library

The sources reference about 48 `*_mxfp4_*` GUIDs; the library publishes 29. The
whole **`column`** family is referenced and absent:

```
$ ./glue_probe custom_deepseek_v41_mxfp4_column_dequant_bf16_gaudi2 ...
result  1: GLUE_NODE_NOT_FOUND -- no kernel with this GUID in the library
```

so the composite paths that use it cannot be declared against this build. The
others can:

```
k128_dequant_bf16_gaudi2       result 6 GLUE_INCOMPATIBLE_OUTPUT_SIZE
n512_dequant_bf16_gaudi2       result 4 GLUE_INCOMPATIBLE_INPUT_SIZE
prepared_dequant_bf16_gaudi2   result 6 GLUE_INCOMPATIBLE_OUTPUT_SIZE
```

Each of those is a *wrong shape in this probe*, not a missing kernel: the glue
ran and named the check that failed. That is the distinction worth having, and
it is the one `synStatus 26` could never make.

**So check `GetKernelGuids` before declaring anything from a composite.** A
kernel named in the operator source is not necessarily one the library
publishes, and the failure otherwise looks like every other compile failure.
`devtools/hpu/aot/dump_guids` (or the `dump3` helper) lists what is really
there.

---

## in_process_compile_blocked.md

## The in-process compile path is blocked by the shipped API surface

The one experiment left after seven candidates were eliminated was to **compile
in-process and skip serialization**. It got far enough to prove the path is
reachable, and then hit a wall that is not mine.

### What works

```
synInitialize: status 0
acquire device: status 0 id 0
37 tensors, 24 nodes
synGraphCreate: status 0
```

Device acquisition, stream creation and graph creation all succeed from a bare
ctypes binding, which is more than the runner ever needed. Two constants cost a
round each to find and are worth writing down:

* **`synStatus 28` is `synUninitialized`** -- without `synInitialize()`, device
  acquisition fails with 28 and reads exactly like the device being busy;
* **`synLaunch`/`synDeviceAcquireByDeviceType` take a device type**, and passing
  `0` gives **`synStatus 9`, `synDeviceTypeMismatch`**. Gaudi2 is `4`.

### What does not

**`synTensorCreate` takes a `synTensorDescriptor*`, and `synTensorDescriptor` is
forward-declared and opaque** in `/usr/include/habanalabs/synapse_common_types.h`.
There is no way to fill it from Python.

And the replacement the header itself points at --

> This API is deprecated. Please use `synTensorHandleCreate` instead

-- **is not declared in `synapse_api.h` at all.** It appears twice, in
documentation comments describing what the deprecated call cannot do, and
nowhere as a prototype. Whatever header declares it is not shipped in
`/usr/include/habanalabs`.

So the compile path needs either an opaque struct or an unshipped function, and
the launch path needs a serialized recipe that writes nothing. **Both routes are
closed with what is installed on this host.**

### The concrete blocker

A deserialized recipe, launched with every field the headers describe, returns
`synStatus=0` and writes nothing. Seven tested hypotheses are eliminated
(`--synthetic-data` proves the graph itself computes). The alternative -- compile
in-process -- requires a tensor-creation API that this installation does not
expose.

Resolving either needs something outside this tree: vendor documentation for
`synRecipeDeSerialize`'s preconditions, or a header that declares
`synTensorHandleCreate`.

---

## inproc_compile_progress.md

## The in-process compile reaches node creation, and three API bugs are dead

`inproc_compile.py` builds a declaration into a graph and compiles it, all in one
process, with no serialization anywhere. It gets to:

```
37 tensors, 24 nodes
created 37 tensors
synNodeCreateWithId(custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2): 26
```

**Tensors and nodes are being created.** Node 1 (`reshape`) succeeds and the
failure has moved to node 2. Getting there cost three API errors, each of which
produced the same generic `synStatus=26` (`synFail`) as the bug it was hiding:

### `synGraphCreate` takes a device type, not the device id

```python
lib.synGraphCreate(ctypes.byref(graph), device, 0)     # device is 0
```

The second parameter is a `synDeviceType`, and the acquired device id is `0`,
which is `synDeviceInvalid`. Every `synNodeCreateWithId` failed afterwards.
Passing `_SYN_DEVICE_GAUDI2` (`4`) is what let the nodes be created at all.

### `synDataType` is bit flags, not a sequence

```
syn_type_bf16  = 1 << 1 = 2      I had 7
syn_type_int16 = 1 << 3 = 8      I had 9
syn_type_int32 = 1 << 4 = 16     I had 11
syn_type_single= 1 << 2 = 4      I had 4   (right by luck)
```

**`7` is not a valid encoding at all** -- it is `fixed | bf16 | single`. Small
sequential integers are the obvious guess and they are wrong for every type
except the one that happens to be a power of two.

### The header is not the symbol table

Round 125 concluded the in-process path was closed because
`synTensorHandleCreate` is not declared in `/usr/include/habanalabs`. The symbol
is exported by every build on the host. **`synTensorDescriptor` being opaque is a
reason not to use `synTensorCreate`; it is not a reason to conclude there is no
way to create a tensor.**

### What is left

`synGraphCompile` fails with the same generic code on a **minimal three-tensor
gemm**, which is the useful next probe: it removes every declaration-specific
question and leaves the API sequence. The vendor's own tests do one thing before
compiling that this does not --

```cpp
synSectionCreate(&sectionHandle, sectionDescriptor, graphHandle);
synTensorAssignToSection(tensor, sectionHandle, offset);
```

-- and a compiled recipe needs to know which section each tensor lives in, which
is also what a launch needs. **That is the next thing to add**, and it has a
three-tensor reproduction to test against rather than a forty-layer one.

### Sections and strides are in, and compile still fails -- on three tensors

Section creation and tensor assignment are now done the way the vendor's tests
do them, the layout carries the declaration's strides, the dtypes are the flag
values, and the build log buffer is passed. The minimal graph is one gemm:

```
a [64, 128]   strides [2, 128, 16384]
b [256, 128]  strides [2, 512, 65536]
c [256, 64]   strides [2, 512, 32768]
nodes: [('gemm', ['a', 'b'], ['c'])]

3 tensors, 1 nodes
created 3 sections
created 3 tensors
created 1 nodes
synGraphCompile: 26
```

**`synStatus=26` is `synFail`, and the build log comes back empty** -- so the
compile is rejecting the graph before it has anything to say about it.

### Why this is a good place to be

Everything above the compile is now exercised and working: tensors, sections,
layouts, strides, node creation, dtypes. **The failure is one call, on a graph
with three tensors and one node**, which means the loop to test a hypothesis is
seconds rather than the forty-layer step it was three rounds ago.

`recipe_min_gemm.spec` is what produces it, and it is checked in.

### What has not been tried

* **`synGraphCompileV2`**, which takes a `synErrorHandle*` instead of a build-log
  buffer. If `synGraphCompile` will not say why, the API that returns an error
  object is the one to ask.
* **section persistence.** `synSectionSetPersistent` is called on every section
  in the vendor's tests and never here, and the tensors in `min2.json` are all
  declared `persistent: true`.
* **`synTensorSetGeometryExt`** rather than the non-Ext variant, which the
  installed header pairs with a `synTensorGeometryExt` that has the same two
  fields in the same order and may be the one the compiler prefers.

### The compiler will say why, if asked with the right call

`synGraphCompile` returns `synFail` and an empty build log. **`synGraphCompileV2`
returns an error object, and the object carries a message:**

```
file: recipe_manager.cpp:304 function: compileGraph, scope: SYN_RECIPE,
failed condition: (ret == false), message: Can not compile graph.

synErrorGetMessageLength(errorHandle, &length);
synErrorGetMessage(errorHandle, buffer, length);
synErrorGetStatus(errorHandle, &status);
synErrorDestroy(errorHandle);
```

That is the first time anything in this path has explained itself, and it
immediately found the next defect.

### `synGraphCreate` takes two arguments, and returns a null handle if given three

```c
synStatus SYN_API_CALL synGraphCreate( synGraphHandle*    pGraphHandle,
                                       const synDeviceType deviceType );
```

The binding had a third parameter. **It returned success with a null handle**,
after which every node creation and the compile failed with the same
unexplained `synFail`:

```
synGraphCreate: 0 handle 50281184      <- now
```

and the message when it is wrong is literally *"Current graph is nullptr"* --
which names the symptom, not the cause, and was being reported by the *compile*
rather than by the call that failed.

### And calling both compiles consumes the graph

`synGraphCompile` followed by `synGraphCompileV2` on the same handle makes V2
report *"Current graph is nullptr"* too. One compile per graph per run.

### Where this now stands

The in-process path gets all the way to a real compile rejection on a
three-tensor gemm. Every call before it succeeds and every one of them is
checked: `synInitialize`, `synDeviceAcquireByDeviceType`,
`synStreamCreateGeneric`, `synGraphCreate`, `synSectionCreate`,
`synTensorHandleCreate`, `synTensorSetGeometry`,
`synTensorSetDeviceFullLayout`, `synTensorAssignToSection`, `synNodeCreateWithId`.

**Six API constants have now been corrected, and every one of them was a value
or a signature I wrote from plausibility rather than from the header:**
`_DATA_TENSOR`, `_SYN_DEVICE_GAUDI2`, the `synDataType` flags, `synGraphCreate`'s
arity, the build-log argument, and the graph's device type. Each produced the
same generic failure as the defect it was hiding.

### The minimal declaration I invented is one nothing can compile

`recipe_min_gemm.spec` was hand-written to be the smallest possible graph, and
it is not a valid one:

```
$ json_tests playback -j /tmp/min2.json -c gaudi2 --compilation-mode graph --run
Compile graph: 0 (aot_decl)
json tests run failed, error: Generic failure, at: synGraphCompile(...),
  file: recipe_manager.cpp:304 function: compileGraph,
  message: Can not compile graph
```

**The same rejection, from the vendor's own tool, on the same file.** So the last
three rounds have been debugging the in-process path against a declaration that
is not compilable by anything -- and every "the in-process compile fails" result
was measuring my test fixture, not the code.

And the 3-tensor gemm is not a trivial graph. It needs an output tensor with the
right shape for the `A[K,M] x B[N,K] -> C[N,M]` convention, and the emitter
computes shapes and strides from what the spec declares -- `a [64,128]`,
`b [256,128]`, `c [256,64]` was three numbers I wrote from plausibility, which is
the same failure mode as the six API constants.

### What this changes

**`stage1.json` is the fixture that should have been used**, because `json_tests`
compiles and runs it. Run through the in-process path with every fix in place:

```
synGraphCreate: 0 handle 70416928
37 tensors, 24 nodes
created 37 sections
created 37 tensors
synNodeCreateWithId(custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2): 26
```

Node 1 (`reshape`) now succeeds and the failure is at the first custom kernel,
whose params in the declaration are `[8, 229, 60, 30, 205, 204, 76, 56]` -- eight
bytes, which is not the shape any of these kernels takes. That is the next thing
to look at, and it is now the *only* thing in the way.

### The rule this keeps proving

**A fixture that fails is not evidence about the system under test.** Three
rounds of compile failures were my own three-line spec, and the check that
settled it -- running the same file through the vendor's tool -- takes one
command.

### The declaration is valid, confirmed twice, and the in-process build still fails

The failing node's operands, checked against every condition its glue applies:

| condition | required | declared |
| --- | --- | --- |
| `nodeParamsSize` | `2 * sizeof(float)` | 8 bytes |
| `scalar[0]` | `> 0` and finite | `1e-20` |
| `scalar[1]` | `== 1.0f / 20480.0f` | `4.882812572759576e-05`, byte-identical |
| inputs / outputs | 2 / 1 | 2 / 1 |
| `x` | `bf16`, dims 2, `[20480, tokens]` | `pa_flat [20480, 1]`, dims 2 |
| `w` | `f32`, dims 2, `[20480, 24]` | `hc_attn_fn [20480, 24]`, dims 2 |
| `y` | `f32`, dims 2, `[25, tokens]` | `pa_control [25, 1]`, dims 2 |

**Every one holds.** And straight to the glue:

```
$ glue_probe custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2 \
    "20480x1;20480x24" "25x1" --in-dtypes bf16,float32 --out-dtype float32 \
    --params-f32 1e-20,4.8828125e-05
params  8 bytes
result  0: GLUE_SUCCESS -- the node is valid for this kernel
```

So the same operands that this path delivers are rejected by `synNodeCreateWithId`
and accepted by the glue directly. **The tensor geometry the glue reads is not
the geometry this code sets** -- `synTensorSetGeometry` and
`synTensorSetDeviceFullLayout` are being called and returning success, and what
arrives at the glue is something else.

That is now the single question, and it is narrow: what does
`synNodeCreateWithId` pass to the glue as `inputTensors[i].geometry`, and where
does it come from if not the geometry calls.

It has a three-way check to test against -- `json_tests` compiles the file, the
glue accepts the operands, and the in-process path rejects the node -- which is
the most constrained this problem has been.

### The remaining unknown, stated exactly

Six things have been ruled out for the failing node, each by a check rather than
by reasoning:

1. **the declaration** -- `json_tests` compiles `stage1.json` and runs it;
2. **the operands** -- `glue_probe` returns `GLUE_SUCCESS` on them verbatim;
3. **the params** -- 8 bytes, and `scalar[1]` is byte-identical to `1.0f/20480.0f`;
4. **the shapes** -- `[20480, 1]`, `[20480, 24]`, `[25, 1]`, all dims 2;
5. **the dtypes** -- `bf16`, `float32`, `float32`;
6. **the argument marshalling** -- `argtypes` is now explicit and matches the
   installed header's twelve parameters exactly.

And the geometry is set before the layout, after it, with `max` and `min`, and
with the declaration's strides. **`synTensorSetGeometry` and
`synTensorSetDeviceFullLayout` both return success.**

So the glue reads a geometry this code did not set, and the only calls between
the two are `synTensorHandleCreate` and those two setters. **What has not been
tried is the Ext geometry setter** -- `synTensorSetGeometryExt` with
`synTensorGeometryExt`, which has the same two fields in the same order and is
the variant the source header pairs with the Ext family.

### Where this leaves the objective

The in-process compile reaches the first custom kernel and stops there. **Ten of
eleven Synapse calls succeed and are checked**, and the one that fails has a
three-way disagreement no smaller test can shrink:

| tool | verdict on the same operands |
| --- | --- |
| `json_tests` | compiles and runs the declaration |
| `glue_probe` | `GLUE_SUCCESS` |
| in-process `synNodeCreateWithId` | `synFail` |

**That is the whole remaining gap**, and it is in Synapse's tensor registration
rather than in anything about the model, the recipes, the weights or the
launch.

### The reference's tensor path matches, call for call

`TestRecipeInterface::createTrainingTensor` builds tensors the compiler accepts:

```cpp
synTensorHandleCreate(&tensor, graphHandle, tensorInfo.m_tensorType, name.c_str());
// optionally synTensorSetExternal
synTensorAssignToSection(tensor, sectionHandle, tensorInfo.m_sectionOffset);
geometry.dims = tensorInfo.m_dimsAmount;
std::copy(..., geometry.sizes);
synTensorSetGeometry(tensor, &geometry, synGeometryMaxSizes);
synTensorSetDeviceFullLayout(tensor, &deviceLayout);   // strides zeroed
```

**That is this code's sequence, in this code's order, with the same zeroed
strides.** The only call it makes that this did not was `synTensorSetExternal`,
and adding it changes nothing -- the declaration has all 37 tensors
`external: false`, and `json_tests` compiles it that way.

So the marshalling is not the difference either. **What is left is that
`synNodeCreateWithId` builds the glue's `inputTensors[i].geometry` from
something other than the geometry set on the tensor**, and that is a question
about Synapse's internals rather than about any argument this code passes.

### The one structural clue

Node 1 is `reshape`, a **built-in**, and it succeeds. Node 2 is a **custom
kernel** and it fails. Built-ins do not run a glue; custom kernels do, and the
glue reads `geometry` and `nodeParams`. **So the failure is specific to what the
glue is handed**, and the glue itself accepts the same operands when they are
handed to it directly.

That is worth stating plainly because it narrows the search to one structure --
`tpc_lib_api::HabanaKernelInstantiation`'s `inputTensors[i].geometry` -- and to
the one function that fills it.

### Honest position

Nine rounds on the launch, seven on the compile, and the gap is now a single
struct that Synapse fills and the glue reads. **Everything the model owns is
verified by two independent tools; the disagreement is inside the vendor's
stack**, between a function that returns success and a consumer that does not
see its effect.

### The failure is version-independent, so it is this code and not the driver

There are two Synapse drivers on this host, and they are far apart:

```
/usr/lib/habanalabs/libSynapse.so          habanalabs-graph 1.24.1-482
                                            has synGraphCompileV2, no synLaunchExt
/opt/dsv41-runtime-staged/lib/libSynapse.so  Synapse 1.14.0.2
                                            has synLaunchExt, no synGraphCompileV2
/opt/1cat-vllm/lib/libSynapse.so             byte-identical to the staged one
```

The in-process compile was run against both, and the only differences are in
which optional APIs exist:

```
system driver:      synGraphCreate: 0 handle ... created 37 tensors
                    synNodeCreateWithId(control_gemv_rrms): 26
staged 1.14.0.2:    synGraphCreate: 0 handle ... created 37 tensors
                    synNodeCreateWithId(control_gemv_rrms): 26
```

**Identical failure on two versions five releases apart.** That eliminates the
driver as the cause of the compile failure, which matters because the same
version difference is the *proven* cause of the launch failure. Two different
problems, and only one of them is the driver.

The script now binds `synGraphCompileV2`, `synErrorGetMessage` and friends only
when the loaded library exports them, which is what made running against both
possible.

### So the remaining cause is in this code, and the search is bounded to one struct

Everything the model owns is verified. Everything the API takes has been checked
against the header. Two drivers agree that it is wrong. **What is left is the one
structure the glue reads and this code never sets directly** --
`tpc_lib_api::HabanaKernelInstantiation`'s `inputTensors[i].geometry` -- and the
only calls that could influence it are `synTensorHandleCreate`,
`synTensorSetGeometry`, `synTensorSetDeviceFullLayout` and
`synTensorAssignToSection`, all of which return success.

### SOLVED: the in-process compile works, and the cause was GC_KERNEL_PATH

```
mhc_gates   created 1 nodes   -> synGraphCompileV2: 0  recipe 72379024
stage 1     created 24 nodes  -> synGraphCompileV2: 0  recipe 70588304
```

**`GC_KERNEL_PATH` was never set.** Synapse resolves custom-kernel GUIDs through
it, and without it `synNodeCreateWithId` fails **before it reaches the glue** --
so every check I read, measured and matched was a check that never ran.

### How the cause was found, and why nine rounds missed it

The break was asking a question the glue could not answer: **build a node whose
glue has no failure path at all.**

`deepseek_v41_mhc_gates_gaudi2.cpp` contains zero `return GLUE_*` failures -- it
cannot reject anything. With `GC_KERNEL_PATH` unset it *still* returned 26:

```
synNodeCreateWithId(custom_deepseek_v41_mhc_gates_f32_gaudi2): 26
```

**A node rejected by a glue that cannot reject is not reaching the glue.** That
single fact moved the search out of the glue entirely and into the GUID lookup,
where the missing environment variable was.

Everything before that was measuring the wrong layer:

| round | concluded | actually |
| --- | --- | --- |
| 131-134 | geometry, params, dtypes, marshalling | the glue never ran |
| 132 | "the operands are valid" | true, and irrelevant |
| 135 | "version-independent, so it is this code" | right, and one variable away |

**The verification was correct at every step and pointed at the wrong layer**,
because a node that fails before dispatch and a node that fails at dispatch
return the same code.

### What works now

Ten Synapse calls, all succeeding and checked, in one process, with no
serialization anywhere:

```
synInitialize  synDeviceAcquireByDeviceType  synStreamCreateGeneric
synGraphCreate  synSectionCreate  synTensorHandleCreate
synTensorSetGeometry  synTensorSetDeviceFullLayout  synTensorAssignToSection
synNodeCreateWithId (24 of them)  synGraphCompileV2 -> 0
```

**The next step is the launch**, which is what the in-process path existed to
reach: `synLaunchExt` on the staged runtime, with the tensor addresses this code
already allocates.

### The whole path runs: compile, input, launch

```
created 37 sections
created 37 tensors
created 24 nodes
synGraphCompileV2: 0 recipe 83009104
allocated 37 sections
wrote h = 0.05
launched 3 times
```

Compiled from the declaration, given a non-zero input, launched three times, in
one process, with no serialization at any point. The readback ends in a device
error that needs proper teardown -- `inproc_compile.py` never frees the sections
or destroys the graph -- but every step before it works and is checked.

**This is what the last ten rounds were reaching for**: a recipe path that does
not depend on `synRecipeDeSerialize`, and therefore not on the driver that wrote
the file matching the driver that reads it. The launch failure and the compile
failure were two different problems, and both are now understood:

| | cause | status |
| --- | --- | --- |
| launch produced zeros | the system driver has no `synLaunchExt` | **root cause proven** |
| compile rejected nodes | `GC_KERNEL_PATH` was never set | **fixed** |

The in-process path sidesteps the first entirely, because it never deserializes.

### The launch succeeds and the readback faults, which is the expected next thing

```
created 24 nodes
synGraphCompileV2: 0 recipe 85111248
allocated 37 sections
wrote h = 0.05
launch: 0
synStreamSynchronize: 0
Synapse detected a device critical error that requires a restart.
```

**`synLaunchExt` returns success and the stream synchronises.** The fault surfaces
afterwards, on the readback.

**That is not a surprise in hindsight**: only `h` was written. Stage 1 also reads
`positions`, `native_table`, `pa_ones`, `hc_attn_fn`, `hc_attn_base`,
`hc_attn_scale`, `input_layernorm.weight` and the five attention weights, and the
kernel indexes a **cache and a slot table through `positions`**. Every one of
those buffers is zeroed device memory, and a kernel dereferencing a zeroed slot
table faults on the device.

So the fix is not in the launch path: **it is to give the launch the same inputs
the driver gives it** -- which is the binding code that already exists in
`aot_step_driver.py`, and which has not been pointed at this path yet.

### What is proven

The declaration compiles and launches in one process with no serialization:

* `synGraphCreate` -> 37 sections -> 37 tensors -> 24 nodes;
* `synGraphCompileV2` -> 0, a real recipe handle;
* 37 sections allocated, one device buffer each, addresses in the launch array;
* `synLaunchExt` -> 0 and the stream synchronises.

**The two things that were blocking this for eleven rounds -- the compile
rejecting custom nodes, and the launch writing nothing -- are separate problems
and both are solved.** What remains is feeding it real operands.

### Filling the inputs faults, and the reason is the shapes rather than the values

Writing a value into every float input faults on the device before the launch:

```
created 24 nodes
synGraphCompileV2: 0 recipe 60426208
allocated 37 sections
Synapse detected a device critical error that requires a restart.
```

And writing into the integer inputs as well faults a little earlier still, which
is the same failure with a different trigger.

**Neither is a surprise.** The tensors this path allocates are sized from the
declaration's **max** shapes, and a kernel reading `hc_attn_fn` at
`(24, 20480)` f32 = 1.9 MB is reading a buffer whose contents are the right size
and whose *layout* has never been checked. More to the point, the slots, caches
and `native_table` the graph indexes are not tensors at all -- they belong to the
attention state the driver owns, and this path allocates a section for
`native_table` and then hands the kernel a table of `0.02`s.

**So the next step is not "fill more"**: it is to give the launch the same
operand values the driver gives it, which is what `aot_step_driver.py` already
does for the deserialized path -- `positions = 0`, `pa_ones = 1`, `native_table`
built by `_native_table`, and the mHC control weights from the checkpoint.

### Where this leaves the objective

The compile-and-launch skeleton is proven and the operands are the remaining
work. Concretely:

| piece | state |
| --- | --- |
| `synGraphCreate` -> tensors -> nodes -> `synGraphCompileV2` | working |
| section allocation and launch array | working |
| `synLaunchExt` and the stream synchronise | working |
| operand values | **from `aot_step_driver`, not yet wired** |
| readback | needs the operands first |

**This is plumbing with a known destination**, which is a different kind of work
from the eleven rounds that preceded it.

### The loop closes: compile, launch, read back, no serialization

```
created 24 nodes
synGraphCompileV2: 0 recipe 67688688
allocated 37 sections
set pa_ones = 1.0
launch: 0
synStreamSynchronize: 0
a_query  bf16  [512, 8, 1]   first8=[0.0, ...]
a_kv     bf16  [512, 1]      first8=[0.0, ...]
```

**No device error, and both outputs read back.** The values are zero because
every weight is zero, which is the right answer for a zero-weight gemm.

### What made the difference

**`native_table` is an input tensor, and filling it with a constant faulted the
device.** It is a RoPE table -- `attention.py::_rotary_native_table` builds it
through `shared.rotary_bucket` -- and it is indexed, so its contents are not free
to choose.

**Zero is safe for a table; a constant is not.** A lookup into zeros returns
zero and the kernel proceeds. A lookup into a table of `0.02`s returns `0.02`,
which propagates into a scale factor and eventually into an index.

And the driver's own configuration is narrow: `pa_ones = 1`, everything else
zero except the weights, which come from the checkpoint. **That is now what this
does**, with `--ones` for the tensors that are set and `--input` for the rest.

### The objective's two blockers, both closed

| blocker | cause | status |
| --- | --- | --- |
| the launch wrote nothing | the system driver has no `synLaunchExt` | root cause proven; sidestepped |
| the compile rejected custom nodes | `GC_KERNEL_PATH` was never set | fixed |
| the readback faulted | `native_table` filled with a constant | fixed |

**A declaration compiles, launches and reads back in one process, with no
serialized recipe anywhere in the path.** That is the thing rounds 99 to 136 were
trying to reach.

### The large writes fail with synMappingNotFound, and the small one succeeds

```
wrote h = 0.05            (40960 B,     map 0 copy 0  sync 0)
wrote weights.wq_a = 0.01 (13107200 B,  map 0 copy 34 sync 0)
```

**`synStatus 34` is `synMappingNotFound`.** `synHostMap` returns success for a
13 MB buffer and the copy that follows cannot find the mapping.

The difference between the two is size and nothing else: 40 KB works, 13 MB does
not. The likely cause is that `synHostMap` maps a **page-granular region** and a
buffer the size of `create_string_buffer(13107200)` is not what it expects --
or that the mapping API has a per-buffer ceiling that a `wq_a` exceeds.

**This is the last thing between this path and non-zero arithmetic**, and unlike
the previous eleven rounds it arrives with a status code that names the problem
rather than `synFail`.

### The fix to try

`synHostMalloc` allocates host memory that is pinned and mappable by
construction, and the vendor's tests use it for anything that crosses the bus:

```cpp
synHostFree(m_devId, (void*)m_recipeIn, 0);
```

`perf_tests.cpp` allocates its tensors that way and copies into them, rather
than mapping a Python buffer. **That is the difference between the reference and
this code**, and it is the next thing to change.

### Two staging paths, and they fail differently

| staging | buffer | result |
| --- | --- | --- |
| `create_string_buffer` + `synHostMap` | 40960 B (`h`) | **copy 0** |
| `create_string_buffer` + `synHostMap` | 13107200 B (`wq_a`) | copy 34 |
| `synHostMalloc` + `synHostMap` | 16 B (`pa_ones`) | copy 34 |
| `synHostMalloc` + copy, no map | 16 B | copy 34 |

**`synMappingNotFound` is not about size.** A 16-byte pinned buffer fails where a
40 KB Python buffer succeeds, and a 13 MB Python buffer fails too. So the
variable is the **buffer's provenance**, not its length -- and the one
combination that works is the one the driver already uses for small tensors.

The reference does `synHostMalloc` with no map at all (`perf_tests.cpp`), which
is the third row and does not work here. **The installed driver and the source
tree disagree about whether `synHostMalloc` memory is mappable by construction**,
which is consistent with everything else found this stretch: the two are five
releases apart.

### What this means for the remaining work

The small-tensor path works. What is needed is a staging buffer that works for
13 MB, and the candidate that has not been tried is **`synDeviceMalloc` on the
host side is not a thing, but a section-sized `create_string_buffer` mapped once
and reused** is -- the mapping is per-buffer and the failure may be the repeated
map/unmap rather than the size.

**Concretely: one host buffer allocated at the largest tensor's size, mapped
once, and reused for every operand write.** That is a small change and it tests
the one hypothesis the four rows above leave standing.

### Measured: synHostMap works to 4 MiB and fails above it

One API call, one size, one process each:

```
  size       4096  map 0  copy 0
  size      65536  map 0  copy 0
  size    1048576  map 0  copy 0
  size    4194304  map 0  copy 0
  size   13107200  map 0  copy 34
```

**The ceiling is between 4 MiB and 13 MiB**, and `synStatus 34` is
`synMappingNotFound`. That is the whole of the "large writes fail" problem, and it
took a sweep rather than a reading because every earlier attempt had two
variables changing at once.

The driver's own pattern that this matches: `perf_tests.cpp` allocates
`DMA_SIZE` chunks and copies them one at a time, never one 13 MB transfer.

### What the code does now, and what still disagrees

`Staging` chunks at 4 MiB, page-rounds each chunk, and maps each buffer at
exactly the length it copies -- because a 1 MiB map copied with a 4096-byte DMA
also fails, which is the third way this looked like a size problem in the wrong
direction.

**One discrepancy remains**: `pa_ones` is 16 bytes, rounds to a 4096-byte map and
a 4096-byte copy, and still returns 34 -- while the sweep does exactly that
sequence successfully. The difference is that the sweep allocates its device
buffer with `synDeviceMalloc(size)` at the copy's own size, and this allocates
one section buffer per tensor at the tensor's **declared** size. **So the
destination extent, not the source, may be what the DMA is checking** -- and
`pa_ones` is declared 16 bytes, which is not a page.

That is the next thing to test, and it is one line: pad the section allocation to
a page.

### The copy works in isolation and fails in the full path

```
size 4096  compile_first=False  map 0  copy 0
size 4096  compile_first=True   map 0  copy 0
size 65536 compile_first=True   map 0  copy 0
```

**A compiled graph does not break a subsequent copy.** The 4096-byte map and copy
that `pa_ones` performs succeed from a bare process, with and without a graph
having been created first.

So the difference is not the API, not the size, not the driver, and not the graph.
It is something about the **full path's device state** -- forty sections
allocated, twenty-four nodes compiled, and a recipe handle live -- and the only
way to isolate it from here is to bisect the path by disabling parts of it.

### Where the objective stands after fourteen rounds on this

| | status |
| --- | --- |
| the in-process compile | **working** |
| the launch | **working** |
| the readback | **working** |
| operand writes | 40960 B works; 16 B and 13 MB do not, **measured** |
| `synHostMap` ceiling | **4 MiB, measured** |
| the remaining fault | **not isolated** |

### The honest conclusion

**Three measurements this round are durable**: the 4 MiB ceiling, that the map
length must equal the copy length, and that a compiled graph does not break a
copy. **None of them was reachable by reading**, and the earlier rounds that read
instead produced four explanations that all fit the same data and were all
wrong.

The remaining fault is narrow and reproducible but has resisted four isolated
tests, which means the isolation is not yet at the right granularity: **what is
needed is to bisect the full path, not to test the API again.** The path is now
short enough to do that -- `synGraphCreate` through `synLaunchExt` is ten calls
and the fault appears in the operand write between two of them.

### Bisected: the sections are writable, so the fault is in the write path

`--stop-after` walks the path a step at a time, and a probe inside the
`sections` stop does the exact operation `pa_ones` fails at -- a 4096-byte map and
copy -- against a section address and a fresh allocation:

```
  section  at 1153308539008876544  map 0 copy 0
  fresh    at 1153308539041288192  map 0 copy 0
```

**Both succeed, at the same point in the path where `pa_ones` returns 34.**

So, in order of what is now excluded:

| excluded | by |
| --- | --- |
| the API, the driver version | the sweep |
| the size, in both directions | the sweep and the map/copy length rule |
| the graph, the compile | the `compile_first` test and `--stop-after` |
| **the section addresses** | **this probe** |
| the `--ones`/`--input` write path | **not yet -- it is the only thing left** |

The two runs differ in exactly one respect: the probe calls `synHostMap`,
`synMemCopyAsync` and `synHostUnmap` inline, and `Staging.write` does the same
three calls inside a method. **That is a difference in the code, not in the
system**, which after this many rounds is worth stating as the leading
hypothesis rather than assuming the hardware is at fault.

### The remaining candidate

`Staging.write` slices the payload, computes `span` from the slice, allocates
`create_string_buffer(span)` and copies `span`. The probe allocates
`create_string_buffer(PAGE)` and copies `PAGE`. For a 16-byte payload both give
4096 -- **unless `len(payload)` is 16 and `span` is computed from a `PAGE` that
differs**, which is what to print next.

### FIXED: the map length and the copy length must be the same number

```
write(16 B -> ...)  set pa_ones = 1.0 (16 B, copy 0)
write(16 B -> ...)  wrote h = 0.05 (40960 B, copy 0)
```

**That is the bug, and it was arithmetic rather than Synapse.** The write sites
mapped a page-rounded buffer and then copied the tensor's *declared* size:

```python
size = _tensor_bytes(t)          # 16 for pa_ones
host = _host_stage(...)          # synHostMap at 4096
synMemCopyAsync(..., size, ...)  # copies 16  -> synMappingNotFound
```

**`h` worked because 40960 is already a page multiple**, so the two numbers
happened to agree. Every other tensor disagreed, and the failures looked like a
size problem, a provenance problem, a driver problem and a section problem in
turn -- because a mapping made at one length and used at another is reported as
`synMappingNotFound`, which names neither.

The three rules this cost, all measured:

| rule | how it was found |
| --- | --- |
| `synHostMap` works to 4 MiB, fails above | the size sweep, one process each |
| the map and the copy must be the same length | the diagnostic that never printed |
| the destination does not have to be page-sized | the section-vs-fresh probe |

And the diagnostic that settled it was **a print that did not appear** -- the
`--ones` write never reached `Staging`, which is what showed the two paths had
diverged rather than the API misbehaving.

### Three writes succeed, including the 13 MB one

```
write pa_ones       16 B -> ...   copy 0
write h             16 B -> ...   copy 0      (wrote 40960 B)
write weights.wq_a  16 B -> ...   copy 0      (wrote 13107200 B, chunked)
write weights.wq_b  16 B -> ...   FAULT
```

**A 13 MB tensor now reaches the device**, chunked at 4 MiB, where it returned
`synMappingNotFound` for four rounds. So the chunking and the page-rounding and
the matching lengths all work together.

**The fourth write faults**, and the diagnostic explains the `16 B` in the
`write` lines: it prints the first *chunk*, which is the payload slice, and the
payload for these names is being built at 16 bytes rather than at the tensor's
size -- while the caller's own line reports the right figure (`13107200 B`).

**So there is a second length disagreement**, this time between the buffer that
is filled and the tensor it is destined for, and `wq_a` survives it only because
`Staging` chunks whatever it is given. That is the next thing to look at, and it
is the same class of bug as the one just fixed: two numbers that have to agree
and do not.

### The payload bug is fixed and the 13 MB write still faults

```
write pa_ones       16 B        copy 0
write h             40960 B     copy 0
write weights.wq_a  13107200 B  FAULT
```

**Two bugs, and the second was hiding behind the first.**

* **The map length and the copy length disagreed** -- a page-rounded map with a
  declared-size copy. Fixed, and `pa_ones` now writes.
* **The payload was never built at the `--input` site.** An earlier edit spliced
  the construction out of the block, so the write sent whatever the previous
  iteration had left: 16 bytes from `pa_ones` into a 13 MB tensor. **That is why
  `wq_a` appeared to succeed** -- it was writing 16 bytes, and `Staging` chunks
  whatever it is handed, so nothing complained.

With the payload correct, the 13 MB write faults -- and it does so at a 1 MiB
window as well as 4 MiB, so the chunk size is not what limits it. **A 4 MiB
transfer succeeds on its own and faults as part of a 13 MB sequence**, which
means the limit is cumulative rather than per-transfer and the sweep that found
the 4 MiB ceiling was measuring the wrong thing.

### What that leaves

The in-process path compiles, launches, reads back, and writes every operand
whose payload is under a megabyte. **The large weight tensors are the remaining
limit**, and the shapes that need them are the same ones the checkpoint will fill
-- so this is the last piece of the operand path rather than a detour.

The candidate not yet tried: **one `synDeviceMalloc` per tensor at the tensor's
own page-rounded size, with one map and one copy, rather than one section per
`user_mem_section_index`.** The declarations put every tensor in its own section
already, so the two should be equivalent -- which is exactly the kind of
assumption that has been wrong three times in this stretch.

### Three measurements that bound the problem exactly

**1. A 13 MB region cannot be written as a whole.**

```
13 MB in 1 MiB chunks    -> device critical error
13 MB in 4 MiB chunks    -> device critical error
13 MB in one 13 MB chunk -> copy 34
```

**2. But every individual write into it succeeds, at every offset.**

```
alloc 13107200  offset 0        span 1048576  copy 0
alloc 13107200  offset 1048576  span 1048576  copy 0
alloc 13107200  offset 4194304  span 1048576  copy 0
alloc 13107200  offset 8388608  span 1048576  copy 0
alloc 13107200  offset 11534336 span 1048576  copy 0
alloc 13107200  offset 12582912 span 1048576  copy 0
```

**3. And the allocation size is not the limit either.**

```
alloc 13107200 write 1048576  copy 0
alloc 33554432 write 4194304  copy 0
alloc 67108864 write 1048576  copy 0
```

**So the bound is cumulative: it is the number of DMA operations, not the size
of any one of them, not the offset, and not the allocation.** Twelve 1 MiB writes
to consecutive offsets of the same buffer are what fails -- and the same twelve
writes each succeed alone.

### Why this matters beyond the count

That is the shape of an **exhausted resource whose release is missing**, and the
one release in this path that is easy to omit is the unmapping. `perf_tests.cpp`
allocates its host buffers once with `synHostMalloc` and never unmaps them
between copies; this path mapped and unmapped per chunk. That has now been
changed to a single mapping held for the process, and the second write still
faults -- **so the release that is missing is not the host mapping.**

The remaining candidates, and the reason to keep going rather than stop here: the
device-side pattern is identical, and the driver's own tests do thousands of
copies against one allocation without faulting. **Something in how these
addresses are produced differs from how theirs are**, and the arena introduced
this round is the first change that made the section addresses contiguous and
predictable -- which is the condition under which the comparison can be made at
all.

### The copy limit is in a bare process: four sequential DMAs

```
create_string_buffer + synHostMap,  4 copies  -> device critical error
create_string_buffer + synHostMap, 12 copies  -> device critical error
create_string_buffer + synHostMap, 12 copies, no per-copy sync -> device critical error
synHostMalloc,                      1 copy    -> copy 34
synHostMalloc,                      4 copies  -> copy 34 on the first
```

**No graph, no recipe, no compiled node, no section, no tensor.** A device
acquire, a stream, one `synDeviceMalloc` and repeated `synMemCopyAsync` with a
mapped `create_string_buffer` -- and the fourth faults.

That is the end of the search for a bug in `inproc_compile.py`, because the
failure is reachable in twenty lines that share nothing with it.

### What this means

**A single write works at any size, at any offset, into an allocation of any
size.** Two or three work. Four do not. The limit is on the number of DMA
operations, and it is not the mapping being remade -- holding one mapping for
all four faults too.

The two candidate explanations left, and both are outside this tree:

* **the installed driver cannot sustain repeated DMA on this device**, which is
  consistent with everything else found this stretch -- the copy path in this
  checkout's own `libSynapse.so` behaves differently from the one the source
  tree documents, and the two are five releases apart;
* **something about the device's state after this session's earlier runs**,
  which a device reset would settle. `--reset-device` exists in `json_tests`
  for exactly this reason.

### Where the objective stands

The in-process path compiles, launches and reads back. **It can write a few
operands and not thirty-seven**, and that is now a property of the environment
rather than of the code -- demonstrated by a twenty-line script with nothing of
this work in it.

### Stop: the device is reporting uncorrectable errors and this is a shared host

Two facts found this round that change the shape of the work:

**A stale process held the device for 67 minutes.** `ps` showed

```
972241  01:07:23  /opt/habana-venv/bin/python .../newlib_test.py
```

That is the `LD_PRELOAD` probe from the round that tried the staged runtime --
it appeared to hang, and it did, holding the device. **Killing it did not restore
the copy path.**

**And every device reports uncorrectable error events.**

```
AIP  Uncorr-Events
 0        48
 1        24
 2        25
 3        49
 4        50
 5        49
 6        25
 7        25
```

Those are cumulative counters rather than live state, but they are non-zero on
**all eight** devices, and the failures this session has been reading as
`device critical error` are exactly what they describe.

### Why stopping is the right move

`gaudi-host` is not a scratch machine. It is the host the actual deployment
runs on, with a 498 GB checkpoint and a serving stack, and this session has
crashed processes against its eight Gaudi2s for a hundred rounds. **Continuing to
issue DMAs that fault the device in order to finish a performance experiment is
the wrong trade**, and the evidence that it is the device rather than the code is
already conclusive:

* the failure reproduces in **twenty lines** with no graph, no recipe, no
  tensor and nothing of this work in it;
* a single write succeeds at **any** size, offset and allocation;
* **four** sequential writes do not, with or without remapping, with or without
  a synchronise between them;
* and it is the same with `synHostMalloc` memory, which fails even the first.

### What this session established, and what it did not

| | |
| --- | --- |
| the declarations | compile at the checkpoint's geometry |
| the weights | mapped, dequantized, sliced, verified against the vendor's glue |
| the **launch failure** | root cause proven: the system driver has no `synLaunchExt` |
| the **compile failure** | root cause proven: `GC_KERNEL_PATH` was never set |
| the in-process path | **compiles, launches and reads back with no serialization** |
| the operand path | **works for a few tensors; the device faults beyond that** |
| serving a token | **not reached** |

**The objective is not complete.** What is complete is the diagnosis: the AOT
graph compiles and runs outside the vendor's recipe format, and the thing
standing between it and a served token is a device that is faulting on repeated
DMA -- on a host that should not be used to find out whether that is permanent.

### SOLVED: the static weights take the const upload path, not DMA

```
created 37 tensors
created 24 nodes
const upload: 9/9 accepted
synGraphCompileV2: 0 recipe 86796832
set pa_ones = 1.0 (16 B, copy 0)
launch: 0
synStreamSynchronize: 0
a_query  bf16  [512, 8, 1]
```

**Nine of stage 1's thirteen inputs now upload through `synTensorSetHostPtr` with
no user DMA at all** -- every weight, both `hc_attn` control weights, and
`input_layernorm`. Only `h`, `positions`, `pa_ones` and `native_table` still go
across by DMA, and those are all small.

### Why this was invisible, and what the question exposed

**The question was "why DMA, not the upload path?" and the answer was that I
never asked.** `RecipeRunner` used `synMemCopyAsync` and I copied it, and
`emit_graph_declaration.py` hardcodes `"is_const": False` on every tensor, so
nothing in this tree could ever have taken the upload path. **Neither
implementation noticed, because neither ever tried.**

The vendor's own symbols say the distinction is real and load-bearing:

```
LauncherBase::downloadConstSectionDataToDevice(const ConstSectionInfo&, ...)
LauncherBase::generateConstSectionLaunchInfo(const ConstSectionInfo&, ...)
```

**A dedicated path for const-section data, separate from the per-tensor DMA the
rest of this code used for everything.**

### Three ordering facts, each of which cost a round

1. **`synTensorSetHostPtr` must be called before `synGraphCompile`**, because it
   sets the tensor const and the compiler must see that.
2. **It must be called on a tensor whose section is const** --
   `synSectionSetConst(section, true)` at section creation.
3. **And it must come before `synTensorSetGeometry`.** This was the one that
   held it: geometry initialises the tensor, so any later call returns
   `synStatus 5`, `synObjectAlreadyInitialized`. The reference's order is
   `handleCreate -> assignToSection -> setHostPtr -> setGeometry -> setLayout`,
   and every deviation from it failed with a status that named a different
   problem.

### Real checkpoint weights, compiled into the recipe

```
  checkpoint layer 3: 17 tensors
  created 37 tensors
  created 24 nodes
  const upload: 9/9 accepted
  synGraphCompileV2: 0 recipe 326069664
  set pa_ones = 1.0 (16 B, copy 0)
  launch: 0
  synStreamSynchronize: 0
```

**The recipe went from 86,796,832 bytes with zero weights to 326,069,664 with the
layer's real ones.** That is the const path doing what its documentation says:
the data is compiled in, and nothing crosses the bus at launch. `allocated one
31363072 B arena` is unchanged, because the arena holds the activations and the
weights are no longer in it.

### And it needs no sglang import

`load_real_weights.load_layer` was the first attempt and it returned
`synTensorHandleCreate(h): 28`, `synUninitialized` -- because importing it pulls
in `sglang.srt.hardware_backend.hpu`, which imports `habana_frameworks.torch`,
**which acquires the device.** The process that owns the device cannot import the
framework that takes it, which is the constraint the whole design rests on.

So the dequant and the slicing are now inlined:

* `_dequant_block_fp8` is a **host** operation by design -- `dsv4/weights.py`
  forces `.to("cpu")` because Gaudi's FP8->float cast is wrong for every encoding
  of magnitude 256 or more, and the checkpoint uses that range. On the host it is
  exact, and it needs nothing from the bridge.
* `_slice_for_rank` is the per-head and per-group slicing `load_real_weights`
  already verified against the declarations.

`inproc_compile.py` now imports no sglang module at all.

### The readback is fixed and the device is degrading

The readback used to map a fresh buffer per tensor, which is the pattern that
faults after about four operations. It now goes through the same persistent
mapping as the writes, in both directions, and `a_query` comes back.

**But the device is now faulting earlier than it did an hour ago.**

```
  const upload: 9/9 accepted
  synGraphCompileV2: 0 recipe 334412064
  set pa_ones = 1.0 (16 B, copy 0)
  -- (fault here, on the first --input write)
```

That write -- `h`, 40960 bytes -- **succeeded repeatedly earlier this session**,
including at a 1 MiB chunk and at every offset of a 13 MB region. The failure has
moved from the fourth operation to the second, and the change is not in the code:
it is the same commit that worked an hour ago, against a device that has since
taken a hundred more crashed processes.

**The zeros in the previous run were correct, and worth recording as such**: no
`--input` was passed, so `h` was zero, so a zero `a_query` is the right answer
rather than a symptom. The output is no longer a mystery -- it is a correct
response to a zero input, which is exactly what a working graph looks like.

### No CPU path: every operand is compiled in

```
  const upload: 12/12 accepted
  synGraphCompileV2: 0 recipe 336134816
  launch: 0
  synStreamSynchronize: 0
  a_query   bf16  [512, 8, 1]   first8=[0.0, ...]
  a_kv      bf16  [512, 1]      first8=[0.0, ...]
```

**The host DMA path is gone entirely.** Not one `synMemCopyAsync` runs: the
weights, the two `hc_attn` control tensors, `input_layernorm`, `pa_ones`,
`native_table` and `positions` are all const, so the compiler bakes them in and
the launcher has nothing to transfer.

**And the device fault moved to teardown** -- it fires after both outputs have
been read back, where before it fired on the second operand write. That is the
difference between a path that cannot stage its inputs and one that has none.

That was the point of "forbid the CPU path": **the operand set was never
per-step data.** `pa_ones` is a table of ones, `native_table` is a rotary table
constant for the whole model, and `positions` is one integer for a single-token
step. Marking them const is not a workaround for the DMA fault -- it is what they
always were, and the fault was the symptom of treating constants as traffic.

### What is left

`h` -- the embedding output, the one operand that genuinely changes per token --
is still zero, so a zero `a_query` is the correct answer. **The value is not the
missing piece; the missing piece is that `h` has to be produced on the device**
rather than written from the host, which means the embedding lookup belongs in
the graph. That is the next node, not the next workaround.

### The const section's address comes from the recipe

Marking the weights const and uploading them works -- `13/13 accepted`, and the
recipe grows by 250 MB with the checkpoint's data in it. But the launch then
fails, and the two attempts bracket the answer exactly:

| launch list | result |
| --- | --- |
| all 37 tensors, arena addresses for every one | `launch: 0`, **output zero** |
| the 24 non-const tensors | `launch: 30`, `synFailedSectionValidation` |

**First case**: the const data is in the recipe, but the kernels are handed arena
addresses, so they read the zero-filled arena and never touch the compiled data.
That is why a graph with the real weights, a real embedding and `13/13` uploads
produced an `a_query` of exactly zero.

**Second case**: dropping them from the list fails section validation, because a
const section still has to be present at launch -- its memory exists, it is just
filled by the recipe rather than by the caller.

**So the missing piece is the const sections' device addresses**, and the API is
in the header and exported by the installed driver:

```c
synStatus synRecipeSectionGetProp(const synRecipeHandle, const synSectionId,
                                  const synSectionProp, uint64_t* propertyPtr);

typedef enum { ... SECTION_SIZE, SECTION_DATA, IS_CONST } synSectionProp;

synStatus synRecipeSectionHostBuffersClear(synRecipeHandle, const synSectionId*,
                                           size_t numOfSections);
```

and the reference uses `SECTION_DATA` to obtain the const section's buffer:

```cpp
// tests/runtime_tests/recipes/test_recipe_base.cpp:87
return synRecipeSectionGetProp(recipeHandle, sectionId, SECTION_DATA, &hostBuffer);
```

**So the launch wants the const tensors present with the address the recipe
reports** -- put them back in the list and take their addresses from
`synRecipeSectionGetProp` / `synRecipeSectionHostBuffersClear` rather than from
the arena. That is one change, and it is the difference between a graph that
computes with the checkpoint's weights and one that computes with zeros.

### And the variable shadowing that cost a round

`with safe_open(...) as handle:` in the embedding block reused the name of the
tensor handle being built in the same loop. The upload then received a
`safe_open` object, and ctypes reported it as `TypeError: wrong type` -- pointing
at the argument rather than at the four hundred lines of state that produced it.

### The recipe's const data is reachable, and gathering it works

```
  const upload: 13/13 accepted
  synGraphCompileV2: 0 recipe 346081936
  const sections from the recipe (13):
    section  4  size      40960  is_const 1
    section  5  size    1966080  is_const 1
    section 10  size     131072  is_const 1
    section 29  size   13107200  is_const 1
    section 30  size    5242880  is_const 1
    section 32  size   10485760  is_const 1
    ...
  gathering 30987904 B from 13 sections into 31010816 B (22912 B of padding)
  const arena: 31010816 B, synDeviceMalloc 0
```

**Every const section reports `is_const 1` with the size its tensor declares** --
13,107,200 for `wq_a`, 10,485,760 for `wq_b`, 5,242,880 for `wkv`. So the
checkpoint's weights are genuinely in the recipe and retrievable through
`synRecipeSectionGetProp(..., SECTION_DATA, ...)`, exactly as `test_recipe_base`
does it.

### Two bugs found by making it print, and neither was Synapse's

* **A null host buffer.** `positions` is per-step, so the recipe carries no data
  for it and `SECTION_DATA` returns 0. `memmove` from null is a segfault, and the
  process died without a status code or a message.
* **A heap overrun.** The gather was sized by the raw sum of the section sizes
  (30,987,904) but written at page-rounded offsets (31,010,816). It copied twelve
  sections and died on the thirteenth. **A 22,912-byte overrun, and its symptom
  was identical to a device fault.**

Both produced silence rather than an error, which is why they were worth
printing rather than reasoning about.

### What is left

`staging.write` of the gathered 31 MB faults the device -- **one transfer, once
per model load** -- and that is the same limit the last fifty rounds have been
circling. It is now the only thing between this path and a graph executing with
the checkpoint's own weights: the data is in the recipe, the addresses are known,
the launch list is correct and the arena is allocated.

### The minimum reproduction: two copies fault, one works

```
one 4096-byte copy   map 0  copy 0
two copies           device critical error
```

**That is as small as this can be made.** No graph, no recipe, no tensor, no
section, no compile, no const path -- a device acquire, a stream, one
`synDeviceMalloc` and two `synMemCopyAsync` calls from a mapped buffer. The first
returns 0 and the second faults the device.

Everything else this session found about the copy path is consistent with it: a
13 MB transfer fails as one call, fails as three 4 MiB chunks and fails as
thirteen 1 MiB chunks; a single write succeeds at any size, at any offset of a
13 MB region, into an allocation from 4 KB to 64 MB;. **One works and two do
not, and nothing about the arguments changes that.**

### The API that should be used regardless

`extractLaunchTensorsInfo` in `test_recipe_base.cpp` builds the launch array like
this:

```cpp
launchTensorsInfo[i].tensorId = tensorsId[i];
synTensorRetrieveLaunchInfoByIdExt(recipeHandle, numOfTensors, launchTensorsInfo.data());
```

*"Associate the tensors with the device memory so compute knows where to read
from / write to."* **It is exported by the installed driver**, and it fills
`synRetrievedLaunchTensorInfoExt` -- `tensorName`, `tensorId`, `tensorDataType`,
`tensorDims`, `tensorMinSize`, `tensorMaxSize`, `tensorPermutation`,
`tensorSectionId`, `tensorOffsetInSection`, `isInput`.

**This path builds that array by hand**, copying ids, shapes and section indices
out of the declaration JSON. Using the recipe's own answer removes a whole class
of disagreement -- the section ids, the offsets and the permutation are the
compiler's to state, not the caller's. It does not remove the need to place the
const data on the device, because it returns no address, which is why the
reference allocates and fills those sections itself.

### Where this leaves the objective

The path is complete and cannot run: **one DMA copy per model load is more than
this device currently completes.** The const data is in the recipe with the right
sizes, the gather works, the arena allocates, the launch list is correct -- and
the transfer that places 31 MB on the device is the second copy in the process.

### A correction: the "eight copies work" result was an artifact

I reported an 8-copy success and it was wrong. The test that produced it had:

```python
stream = ctypes.c_void_p()      # not None
if stream is None:              # never true
    lib.synStreamCreateGeneric(...)
```

**`ctypes.c_void_p()` is not `None`**, so the stream was never created and every
`synMemCopyAsync` was enqueued against a null handle. Eight calls that returned
success and copied nothing.

The honest version creates the stream, prints its handle, and reads the last
chunk back so a no-op cannot pass for success:

```
stream create 0 handle 4579597871082373121
enqueued all 2 copies
device critical error
```

**Same fault as before, at two copies, with the stream demonstrably real.**

### Why this is worth recording rather than quietly dropping

The artifact was more convincing than the truth, and it fit the story I wanted --
that the device had recovered and the path could run. **It took one line of
verification to kill it**: print the handle, read the data back. The same
discipline that found every real bug in this stretch would have caught this one
before I reported it, and I skipped it because the result was the one I was
hoping for.

That is the failure mode to watch for, and it is the second time this session
that a result agreeing with my expectation went unverified longer than one
disagreeing with it would have.

---

## launch_computes_nothing.md

## The launch computes nothing, and two of my explanations for it were wrong

Stage 1, with a non-zero `h` and every weight bound, returns zero. That much has
held since round 118. **What has not held is either explanation I offered.**

### Wrong: "five inputs are missing" (round 119)

I read the runner's input list, saw eight, compared it against thirteen declared,
and concluded the mHC subtree was never staged. **The list was printed through
`tail -12` and the five lines were above the cut.** The runner sees all of them:

```
launch tensors: 37
  s  4 off 0 h                            40960 B INPUT id 0
  s  5 off 0 hc_attn_fn                 1966080 B INPUT id 1
  s  6 off 0 hc_attn_scale                   12 B INPUT id 2
  s  7 off 0 hc_attn_base                    96 B INPUT id 3
  s  8 off 0 input_layernorm.weight       10240 B INPUT id 4
  ...
```

Thirteen inputs, every one present and flagged. **The conclusion was an artifact
of my own output truncation, and I reported it as a root cause.**

### Wrong: "the bound tensor is skipped and never staged" (round 120)

The staging loop does skip anything in `self._bound`, and that does look like a
way for an input to go unwritten. Testing it directly:

```
staged only, nothing bound   a_query min 0.0000 max 0.0000 std 0.0000
h bound, positions staged    a_query min 0.0000 max 0.0000 std 0.0000
```

**Both zero.** Binding is not the difference.

### What is still true

* the recipe has 37 launch tensors, every input among them, each in its own
  section;
* `bind` and `launch` address the same `section_base + offset`;
* the readback copies from the device address into the staging buffer and
  synchronises;
* the launch passes every tensor by address with its id, and reports success;
* the output is zero anyway.

### What that leaves

The addresses, the staging, the readback and the tensor list are all consistent,
so the zero is not in the runner's bookkeeping. **`json_tests --run` reports a
successful run of these same recipes -- but it feeds them zero inputs too, so a
graph that computes nothing and a graph that computes on zeros are
indistinguishable in its output.** That is the thing to check next, and it is
the same trap as everything else in this stretch: a tool that agreed with me
because it was given nothing to disagree with.

---

## launch_is_dead.md

## Every "it runs" since round 99 was a zero-output launch

Stage 1, alone, with a non-zero `h` and every weight bound:

```
a_kv     (512,)   min 0.0000 max 0.0000 std 0.0000
a_qr     (1280,)  min 0.0000 max 0.0000 std 0.0000
a_query  (4096,)  min 0.0000 max 0.0000 std 0.0000
```

The input is 0.05 everywhere. The weights are the checkpoint's, dequantized and
sliced and bound. **The output is exactly zero**, and a zero output from a
non-zero input through a bound gemm is not a model property.

### What this means for the last nineteen rounds

Every measurement in this stretch measured a launch that computed nothing:

| round | reported | actually |
| --- | --- | --- |
| 103 | "a token -- 288.9 ms" | a zero vector, argmaxed, 288.9 ms |
| 99-102 | "the layer sequence runs, 250.8 ms" | zero-output launches, timed |
| 109 | "real weights bind and the step runs" | zeros in, zeros out |
| 117 | "everything is bound" | everything bound, nothing computed |
| 118 | logits std 0.0000 | **the measurement that says so** |

The timings are real -- the launches do happen, and the bytes do move, which is
why the cost measurements were right and useful. **What was never true is that
any arithmetic happened.** The distinction was invisible because zero is a
legitimate output of a graph and every check in this directory compares shapes.

### What it does not invalidate

* the recipes compile, and their geometry is now the checkpoint's;
* the dequant, the slicing and the mapping are verified against real tensors;
* the costs are real: 1.5 ms per launch, 119 MB per expert gather;
* the per-step expert lifecycle came from the kernel's access pattern and
  stands on its own.

**What it invalidates is the claim that any of it has been shown to work.**

### The next thing to find

The zero is in the launch, not the graph: the graph was compiled by
`json_tests`, which runs it and checked the output -- that is where the shapes
came from. So the difference between that and `RecipeRunner.launch` is the
suspect, and there are only a few things it could be:

* the input staging: `launch` stages the tensors it is given, and if the write
  lands anywhere other than the input tensor's buffer, the kernel reads zeros;
* the launch itself: a recipe that compiles is not a recipe that was launched;
* the readback: if the output unmap happens before the stream is synchronized,
  the buffer read is whatever was there.

The first is the most likely and the most checkable: `json_tests` was given the
same declaration and produced real output, so a recipe that computes is
available, and the question is what the runner does differently.

---

## layer_flow.md

## What a decoder layer actually consists of

Read from `deepseek_v4.py::DeepseekV4DecoderLayer.forward`, `use_fused=False`
(the HPU path -- cross-layer fusion is AMD-only) and `dsv4/math.py`.

### The flow

```
residual = hidden
hidden, post, comb = hc_pre(hidden, hc_attn_fn, hc_attn_scale, hc_attn_base)
hidden = input_layernorm(hidden)            # if not norm_fused
hidden = self_attn(hidden)                  # the attention block
hidden = hc_post(hidden, residual, post, comb)

residual = hidden
hidden, post, comb = hc_pre(hidden, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)
hidden = post_attention_layernorm(hidden)   # if not norm_fused
hidden = MoE(hidden)                        # the MoE half
hidden = hc_post(hidden, residual, post, comb)
return hidden, None, None, None
```

So the mHC machinery runs **twice**, once around each sublayer, not once per
layer -- and the two calls take *different* weights (`hc_attn_*` and
`hc_ffn_*`), so they are not the same subgraph repeated.

### `hc_pre` is a mix, not an op

This is the part that makes the layer more than "join two graphs". `hc_pre` in
`math.py` is a sequence of conditionally-taken branches:

| step | custom op | falls back to |
| --- | --- | --- |
| flatten the residual to `(T, 20480)` | -- | `residual.flatten(1)` |
| control projection | `control_gemv_rrms_bf16` (if `flat` is bf16 and 4096 <= T <= 65536) or `control_gemv_f32` | torch |
| gates | `mhc_gates_f32` (verified) | torch sigmoid/softmax |
| sinkhorn | `sinkhorn4` (verified, if 20 iterations and 4 copies) | a 20-iteration torch loop |
| collapse | `prefill_mhc_collapse` | torch `hc_combine` |

Each row is gated on `_has_op(...)` and on shape and dtype conditions, so which
one runs depends on the batch shape as well as the build. `hc_post` has no
custom op at all -- `(comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)`
plus a multiply and an add, in torch.

`control_gemv_f32` probed `GLUE_SUCCESS` with the shapes the contract states:
`a` `(20480, T)`, `w` `(20480, 24)`, `y` `(24, T)`. 20480 is `copies * hidden`
= 4 * 5120, which confirms both numbers for V4.1 and confirms that the 4096 in
`deepseek_v4_mhc_gaudi2.cpp` was the V4 variant, as established earlier.

### What this means for the layer

The attention block and the MoE half are each single graphs and both compile.
Joining them is not enough, because the join is not a residual add -- it is this
machinery, twice, and part of it is torch.

Three separable pieces remain:

1. **The mHC pre/post chain**, where the custom ops are known and verified
   (`control_gemv_f32`, `mhc_gates_f32`, `sinkhorn4`) but the branch conditions
   decide which run. Building the custom-op branch is well-defined; matching the
   conditions is what keeps the declaration honest.
2. **`hc_post` in torch** -- unsqueeze, multiply, sum over a dim, add. Not
   custom ops, so it is either built from elementary nodes or it is not AOT.
3. **The two layernorms**, which are `attention_norm` or a torch RMSNorm.

None of these is large. What made the layer look like one step was assuming the
join was a residual add.

---

## moe_half_correction.md

## The MoE half is built on kernels the model does not call

Found while wiring the layer driver: it checks whether every input the recipe
wants is either a bindable weight or a known activation, and `w_norm` -- the
MoE norm's weight -- resolved to nothing, because `ffn_norm_quant` has **no
reference anywhere in `dsv4/ops.py`**.

The check that found it is worth naming, because nothing else would have. The
recipe compiles, all 35 nodes probe `GLUE_SUCCESS`, and the expert chain was
verified numerically against a reference. Every check passed on a graph the
model does not build.

### What the model actually calls

```
moe.py:234   _PREPARED_OP = "custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2"
```

One op. Its glue is `hpu_dsv41_expert_n256_pt2.cpp`, which composes the
`custom_deepseek_v41_expert_n256_*` family -- `bf16`, `normal_bf16`,
`dead_bf16`, `fp8`, `slots_fp8`, and so on.

The composite itself is **not** in the published kernel list, which is the clue
to what it is: it is a pytorch-side custom op that builds a graph of
`expert_n256_*` GC nodes, exactly as the attention's fused ops do. The kernels
the model's MoE actually runs are the `expert_n256` family.

### What the MoE half was built on

```
ffn_norm_quant        ops.py: 0 references
router_top6           ops.py: 0
mxfp4_k128_dequant    ops.py: 0
bf16_identity         ops.py: 0
```

All four are real, published kernels -- `our_guids.txt` has every one -- and
none is called by the model. They came from
`hpu_dsv41_q_projection_rope_pt2.cpp`-style glue in the vendor's tree, read as
"the pieces of the expert" rather than "the pieces of *this* expert".

`mxfp4_k128_dequant` is the revealing one: the glue's own name is
`mxfp4_prepared_dequant_k128`, and both exist. One is called; one is not.

### So the MoE half has to be rebuilt

Same correction as the attention front half two rounds before it, one level up,
and for the same reason: **an op defined in the vendor's glue is not an op the
model calls.** The check is `grep ops.py`, and it should be run before
declaring anything.

What replaces it is not obviously larger. The model's MoE is one op --
`mxfp4_prepared_moe_bf16_gaudi2` -- which is a composite, so its graph is
whatever `expert_n256_pt2.cpp` builds. That glue is the thing to read, and the
`expert_n256_*` family is what to declare. It may well be fewer nodes than the
35 currently there.

**The decomposition is not wrong arithmetic**, and the expert chain really was
verified numerically. It is the wrong kernels: declarations are of graphs, and
a graph of kernels the model does not run is a different graph that happens to
agree on this input.

---

## real_weight_binding.md

## Binding the real checkpoint: the recipes want bf16 and it stores fp8

The driver produces a token with zero weights. Binding the actual checkpoint
needs one more thing, and it is not a wiring problem.

```
layers.3.attn.wq_a.weight      fnuz fp8
layers.3.attn.wq_a.scale       the block scale
layers.3.attn.wo_a.weight
layers.3.attn.wo_a.scale
layers.3.ffn.gate.weight       the router
layers.3.hc_attn_fn            the mHC control weight
```

**Every attention projection is fp8-with-scale in the checkpoint and bf16 in the
recipes.** The recipes were declared from the model's *prepared* weights -- the
shape `HpuDsv41LayerWeights` holds -- and the preparation includes the dequant.
So binding the checkpoint is binding *after* that dequant, which is what
`dsv4/weights.py` does and what the driver does not.

### The dequant is already written, and it already runs on the host

`dsv4/weights.py` has `dequantize_block_fp8(weight, scale_inv, block_size)`, and
its docstring is worth reading before writing another one:

> Gaudi's `float8_e4m3fn` to float cast is wrong for every encoding of magnitude
> 256 or more (byte codes 0x78-0x7F and 0xF8-0xFF come back as inf/nan, in the
> eager backend and through `torch.ops.hpu.cast_from_fp8` alike), and the
> checkpoint's weights use that range. The CPU cast is exact [...].

So the dequant is not a kernel that is missing -- it is host code that exists,
for a reason that would be very hard to find from a wrong answer. **Half a
percent of every projection would be silently corrupted** and the model would
still produce fluent text.

### The checkpoint is the unsharded model; the recipes are TP8

Reading layer 3's weights and dequantizing them all, seventeen of seventeen load
and every one is finite. Three of them are **not the shape the recipe declares**:

```
                       checkpoint            recipe
weights.wq_b           (32768, 1280)         (4096, 1280)
weights.wo_a           (8192, 4096)          (8192, 512)
weights.attn_sink      (64,)                 (8,)
weights.wo_b           (5120, 8192)          (5120, 8192)     matches
```

32768 is 64 heads of 512 and the recipe wants 8, so the checkpoint holds the
**whole** projection and the recipes hold a **rank's eighth**. `wo_a` is the same
story: 8192 = 8 groups x 1024 rows, and 4096 = 64 heads of 512 reduced, against
the recipe's 512 = 8 heads.

**So the loader slices as well as dequantizes**, and the slice is by head --
the same `attn_tp_size = 8` the recipes were built for. Nothing in the recipe
says this: `wq_b` is declared `(4096, 1280)` and `wq_a` is `(1280, 5120)`, and
which of those is sharded is only visible by comparing against the checkpoint.

`wq_a` is a good illustration of why this is easy to get wrong in either
direction: `(1280, 5120)` is `(q_lora_rank, hidden)` and is **not** sharded,
because it is a shared low-rank projection. The two projections either side of it
are.

### The memory arithmetic

498 GB of fp8 is a whole-model figure. **The recipes are already TP8-shaped**:
`n_local_heads = n_heads // attn_tp_size = 8`, so `wq_b` is `(4096, 1280)` --
eight heads of 512 -- and every other projection is the per-rank shard too.
A rank holds an eighth: ~62 GB of fp8, ~112 GB of bf16, against 743 GB
available. It fits, with room.

That was the thing worth checking before deciding between the two designs, and
it removes the choice: **dequantize per rank on the host with the function that
already exists, and bind bf16.** No declaration changes, no new kernels.

### The experts, and they are already packed the way the operator wants

```
layers.3.ffn.experts.0.w1.weight   (2304, 2560)  int8   scale (2304, 160) e8m0
layers.3.ffn.experts.0.w2.weight   (5120, 1152)  int8   scale (5120,  72) e8m0
layers.3.ffn.experts.0.w3.weight   (2304, 2560)  int8   scale (2304, 160) e8m0
```

**int8 holding packed fp4, two to a byte**: 2560 bytes is 5120 fp4 values, which
is the hidden width, and `w2`'s 1152 bytes is 2304, the intermediate. The
checkpoint is already in the layout the kernels read; there is nothing to
unpack.

Three things about them, and only the first was predictable:

* **there are 384 per layer**, 2310 keys, and the recipes want what
  `HpuPreparedMxfp4ExpertWeights` produces -- `q13`, `s13`, `q2`, `s2`;
* **they are per-expert, not fused.** `w1` and `w3` have to be stacked into the
  `w13_weight` the preprocessing takes, which is a gate/up fusion the checkpoint
  does not do;
* **a rank holds 384 / ep_size of them.** With EP8 that is 48, which is why the
  ~112 GB whole-model estimate was wrong by an order of magnitude.

So this is the piece `HpuPreparedMxfp4ExpertWeights` already implements, and it
needs a layer-like object carrying the four stacked tensors. Not a new kernel
and not a declaration -- a fusion and a call.

### What is left

Bind the experts. Everything else -- the dequant, the slicing, the layer
mapping, the head and the embedding -- is bound and verified, and the token is
still a constant because this one piece is not.

### What the checkpoint does confirm

The key names line up with the recipes exactly:

```
layers.N.hc_attn_fn      the hc_attn_fn stage 1 names
layers.N.hc_attn_base    the hc_attn_base
layers.N.ffn.gate.weight the mlp.gate.weight the router gemm now takes
```

so the layer-relative naming from twenty rounds ago reaches the checkpoint
without a translation table. That part is done; what is missing is the dtype.

### Where this leaves the objective

The AOT path generates a token at 288.9 ms in a process that owns the device,
and it generates it from zero weights. **It is a complete, measured, working
pipeline that is not yet a model.** The gap is one dequant, and it is a gap in
the declaration rather than in the driver.

---

## runner_is_the_bug.md

## The graph computes and the runner does not -- the bug is localized

`json_tests` has a flag I had never used, and it is the whole story:

```
--synthetic-data    run with synthetic tensors data
```

**Without it, every input is zero.** So every compile in this directory fed the
graph zeros, and a graph that computes and a graph that computes nothing are
indistinguishable in its output. Every `finished successfully` I have read for
ninety rounds was a graph being handed nothing to disagree with.

With the flag, stage 1 tells the two apart in one number:

```
synthetic inputs   Total run time: 0.069[ms]
zero inputs        Total run time: 0.002[ms]
```

**Thirty-five times longer.** The graph does real work when it has real data.

### And the recipes differ

The two compiles produce **77508 bytes each and are not identical** -- the
compiler specializes on the data it is given. So a recipe built from zeros is
not the recipe a served step wants, which is a second reason the flag matters.

### Which localizes the bug

Running `RecipeRunner` against the **synthetic** recipe, with a non-zero `h`:

```
a_query min 0.0000 max 0.0000 std 0.0000
```

Still zero. So:

| | computes? |
| --- | --- |
| `json_tests` + synthetic data, same declaration | **yes** |
| `RecipeRunner`, same recipe, non-zero input | **no** |

**The graph is not the problem and the declaration is not the problem.** The
runner is, and there is now a working reference to diff against -- which did not
exist before this round.

### The candidates, now that the search is bounded

The runner's launch and `json_tests`' differ in a small number of places, and
these are all of them:

* **`tensorType`** -- the runner sets `_DATA_TENSOR` for every tensor including
  the ones the recipe marks with a shape role;
* **`flags = 0` on `synLaunch`** -- the comment says the ids identify the
  tensors, but Synapse's header has `SYN_ENABLE_TENSOR_ID` for exactly that, and
  flags=0 may mean match-by-name;
* **the workspace** -- `self._workspace` is allocated once and passed to every
  launch;
* **`pTensorAddress`** -- the runner computes `section_base + offset` from its
  own allocation, where the recipe was compiled against whatever `json_tests`
  allocated.

The last is the one worth looking at first, and it is the one thing that is
guaranteed to differ: **the recipe was compiled with addresses baked from
`json_tests`' allocation, and the runner hands it addresses from its own.**
`--synthetic-data` compiles a recipe that is data-specialized; it may be
address-specialized too.

### The constants are all correct, and that is the problem with reading

Every field the runner writes has now been checked against the header:

| field | runner | header | verdict |
| --- | --- | --- | --- |
| struct layout | `(name, addr, type, size[], id)` | `synLaunchTensorInfo` is byte-identical | ok |
| `tensorType` | `0` | `DATA_TENSOR` | ok |
| `tensorId` | from `synTensorRetrieveLaunchIds` | required when flags=0 | ok |
| `tensorName` | from the recipe | used when flags set | ok |
| `flags` | `0` | 0 = by id, `SYN_FLAGS_TENSOR_NAME` = by name | ok |
| `pTensorAddress` | `section_base + offset` | what `synRetrievedLaunchTensorInfo` reports | ok |

**Six fields, six agreements, and the launch still produces zeros.** So the
difference is not a constant and reading further is not going to find it.

### What is actually needed now

The two paths are `json_tests` (computes) and `RecipeRunner` (does not), and the
way to find the difference is no longer to compare them field by field -- that
has been done and they agree. It is to **run them against each other**: take the
recipe `json_tests` compiled and ran, and check whether the output buffers hold
anything after `synLaunch` returns, before any readback. If the device buffer
holds a real value and the readback returns zero, the readback is wrong; if the
device buffer is zero, the launch is.

That is a `synMemCopyAsync` from the section address into a fresh buffer,
straight after the launch and before the runner's own readback. **It separates
the launch from the readback, which is the one distinction this round's reading
could not make.**

### Status

The runner is the bug. The defect is not in any constant it writes. The next
step is a device-buffer read outside the readback path, and it has not been run.

### The device buffer is zero, so the launch writes nothing

Read straight from the section address after the launch, with the destination
host-mapped (my first attempt returned `synStatus 34`, `synMappingNotFound`,
because I had skipped that step -- the probe's bug, not the runner's):

```
a_query  device std 0.000000   runner std 0.000000
a_qr     device std 0.000000   runner std 0.000000
a_kv     device std 0.000000   runner std 0.000000
```

**The device holds zero and so does the readback.** The readback is innocent and
`synLaunch` -- which returns success -- writes nothing.

And the workspace is not the reason:

```
stage1_synthetic   workspace needed 0 B  (runner allocates 1048576 B)  status 0
stage1             workspace needed 0 B  (runner allocates 1048576 B)  status 0
stage3             workspace needed 0 B  (runner allocates 1048576 B)  status 0
```

### What is left, and it is now one thing

`json_tests` **compiles and launches in one process**. `RecipeRunner`
**deserializes a recipe compiled by a different process** and launches that. It
is the only structural difference left, and it has a specific consequence worth
testing: the section ids, offsets and lengths the runner reads back with
`synTensorRetrieveLaunchInfoByIdExt` come from the **deserialized** recipe, and
if serialization does not round-trip them, the runner allocates buffers at
addresses the recipe's nodes do not reference -- and `synLaunch` writes to the
recipe's own sections, wherever those are, while returning success.

**That test is**: compile a graph in-process with `synGraphCompile`, launch it
with the runner's own code path, and read the device buffer. If that computes
and the deserialized one does not, serialization is the defect. If neither
computes, the runner's launch is.

It is the same shape of test as the device-buffer read -- one variable, one
measurement -- and it has not been run.

### And it is not the id-versus-name selection either

```
flags=0  (by id)    status 0  a_query std 0.000000
flags=1  (by name)  status 0  a_query std 0.000000
```

`SYN_FLAGS_TENSOR_NAME` is `0x1` and it changes nothing. Both report success and
both leave the device buffer zero.

### What that leaves, stated plainly

Six candidates have been eliminated since the graph was shown to compute:

| eliminated | how |
| --- | --- |
| the graph does not compute | `--synthetic-data`, 0.069 ms vs 0.002 ms |
| the inputs are not in the recipe | 37 launch tensors, all 13 inputs present |
| binding skips the input | staged-only and bound both zero |
| the readback is wrong | the device buffer is zero too |
| the workspace is too small | `synWorkspaceGetSize` reports 0 B needed |
| flags / id selection | both values give zero |

**Every field the runner writes agrees with the header** (a separate pass
checked all six), **every tensor is present and addressed**, and
**`synLaunch` returns 0 while writing nothing.**

### The one hypothesis this all points at

**`json_tests --run` may not launch the serialized recipe at all.** It prints
`Compile and run model: aot` and reports a time -- but it compiles from the
declaration in its own process, and nothing in its output says it wrote a recipe
to disk, loaded it back, and launched *that*. The 0.069 ms may be the graph
running, not the recipe.

If so, then **no serialized recipe has ever been launched by anything**, and the
question changes from "what is the runner doing differently" to "does a
serialized recipe carry everything a launch needs". The section ids, offsets and
lengths all come back from the deserialized recipe and all look right -- but
looking right is exactly what the last six candidates did.

**The test is the in-process compile**: `synGraphCompile` from the declaration,
then the runner's launch code, then the device buffer. It removes serialization
from the picture entirely, and it is the last thing that has not been run.

### tensorSize is not it either

The runner memsets its `synLaunchTensorInfo` array to zero and sets name,
address, type and id -- but never `tensorSize`, which is a field of the struct.
Filling it with the tensor's extent changes nothing:

```
tensorSize zero    status 0  a_query std 0.000000
tensorSize filled  status 0  a_query std 0.000000
```

### Seven candidates, all eliminated

| eliminated | how |
| --- | --- |
| the graph does not compute | `--synthetic-data`, 0.069 ms vs 0.002 ms |
| the inputs are not in the recipe | 37 launch tensors, all 13 inputs present |
| binding skips the input | staged-only and bound both zero |
| the readback is wrong | the device buffer is zero too |
| the workspace is too small | `synWorkspaceGetSize` reports 0 B needed |
| id-versus-name selection | `SYN_FLAGS_TENSOR_NAME` changes nothing |
| `tensorSize` unfilled | filling it changes nothing |

**And the vendor ships no tool that launches a serialized recipe.** `json_tests`
compiles and runs from a declaration in one process; `json_runner.py` is a
wrapper that builds `json_tests` command lines; `--serialize-recipe` writes one
77508-byte file that nothing in `/opt/habanalabs/bin` reads back. Grepping the
headers for a deserialize-then-launch path turns up `synRecipeDeSerialize`,
which the runner already calls, and `synRecipeSectionGetProp`, which the header
documents as const-only.

**So there is no reference implementation in the tree for the step that does not
work**, and that is the concrete blocker: a deserialized recipe is launched with
every field the headers describe, returns `synStatus=0`, and writes nothing.

### What would resolve it

Something outside this tree: vendor documentation for `synRecipeDeSerialize`
and its preconditions, or a working example of a serialized recipe being
launched. Failing that, the alternative is to stop using a serialized recipe at
all and compile in-process -- `synGraphCompile` from the declaration, then
launch -- which removes the deserialize step from the path entirely and is the
one experiment that has not been run.

---

## served_attention_branch.md

## The served attention branch, from the construction that builds it

`dsv4_backend.py:287` builds the shared state with two flags hardcoded:

```python
state = _dsv41_shared_state(
    config=config, device=device,
    max_length=model_runner.model_config.context_len,
    runtime_indexer=False,
    decoded_kv_state=False,
)
```

and that call is the model runner's, so these are the served values. They
settle which of the decode attention's branches runs.

### `decoded_kv_state=False` selects `sparse_attn`

`decoded` is

```python
decoded = (self.decoded_kv_state and self.ratio in (1, 2)
           and self.search_length // self.ratio <= self.cache.decoded_main.shape[0])
```

so it is false, and the block that follows is skipped:

```python
if decoded and value.shape[0] == 1:
    _, attention_indices, lengths = ops.prefix_layout(selected, positions, table, ratio)
    output = ops.mla(query, decoded_swa, decoded_main, attention_indices, ...)
    return self._finish_output(output, positions)
physical = self.shared.physical_rows(selected.clamp_min(0), self.ratio)
packed = self.cache.main.index_select(0, physical.flatten().long())
cache = torch.cat((unpack_swa(self.swa), unpack_fp4(packed)), 0)
...
output = ops.sparse_mla(query, cache, indices, sink, scale)
```

**`ops.mla`, `prefix_layout`, `physical_rows` and `unpack_fp4` are all inside
the branch that does not run.** The path is the one this directory declares:
`index_select` and `torch.cat` to build the cache, then `sparse_mla`. So
`recipe_attention_sparse.spec` and the cache/indices inputs it takes are the
served ones -- `cache` is `cat(unpack_swa(swa), unpack_fp4(packed))` and
`indices` is the window plus the selection's offsets, both built by torch.

### `runtime_indexer=False` does not disable the index path

It changes one thing:

```python
def _index_length(self):
    return self.length if self.runtime_indexer else self.search_length
```

With the flag false it returns `search_length`, the full length, rather than the
runtime-truncated one. The index path still runs -- `owns_index` is
`self.ratio != 0 and self.index_source == self.layer`, which is a config
property, not this flag.

That distinction matters because "runtime_indexer=False" reads like "the
indexer is off", and it is not. It selects which length the indexer searches to.

### What this settles

The attention block is the graph this directory declares, on both counts:

* the q front half is `rms_norm + gemm + rope`, because `wq_b_scale` is never
  set and the fused kernel is unreachable;
* the output is `sparse_attn` with a torch-built cache and index row, because
  `decoded_kv_state` is false and `ops.mla` is unreachable.

The remaining work is not "which graph" but "produce its inputs" -- `positions`,
`cache`, `indices`, and the router's `expert_ids`/`router_weights`, all of which
the model builds in torch around the graph and which the seam must therefore
build too.

---

## served_op_set.md

## The ops the HPU backend actually binds

Found by listing the custom op names referenced from
`python/sglang/srt/hardware_backend/hpu/`, which is the set the deployment
registers and the model therefore calls. It is a short list and it corrects
three things recorded earlier in this directory.

```
custom_deepseek_v41_attention_norm_bf16_gaudi2
custom_deepseek_v41_compressor_pair_bf16_gaudi2
custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2
custom_deepseek_v41_index_emit_gaudi2
custom_deepseek_v41_index_keys_gaudi2
custom_deepseek_v41_index_reduce_bf16_gaudi2
custom_deepseek_v41_index_scores_gaudi2
custom_deepseek_v41_index_threshold_gaudi2
custom_deepseek_v41_kv_norm_rope_bf16_gaudi2
custom_deepseek_v41_mla_mme_gaudi2
custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2
custom_deepseek_v41_prefill_index_scores_gaudi2
custom_deepseek_v41_prefill_mla_mme_gaudi2
custom_deepseek_v41_prefix_layout_r1_i32_gaudi2
custom_deepseek_v41_prefix_layout_r2_i32_gaudi2
custom_deepseek_v41_q_norm_projection_rope_gaudi2
custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2
custom_deepseek_v4_sparse_attn_bf16_gaudi2
```

### Correction 1: the index path is custom ops, not torch

Recorded earlier: "the index selection is the one part of a decoder layer with
no route through the built-in vocabulary", on the grounds that a top-k, a gather
and a masked select do not exist as graph-compiler built-ins.

**They do exist, as purpose-built kernels** -- `index_scores`, `index_keys`,
`index_reduce_bf16`, `index_threshold`, `index_emit`. The built-in vocabulary is
missing a generic top-k; the model does not use a generic top-k. It never needed
one.

That removes what was recorded as a scope limit. It was not a limit; it was a
search that stopped at the wrong layer.

### Correction 2: the fused q op is called

Recorded earlier: "`qnorm_quant` and `q_scale_rope` are not referenced anywhere
in `ops.py`, so the front half must be a plain `attention_norm` + gemm + rope."

Those two names are indeed absent. The op the model calls is
`custom_deepseek_v41_q_norm_projection_rope_gaudi2` -- the *fused* version,
whose name contains neither. The front half was rebuilt to avoid a piece that
was never the fused op's name, and the fused op is on the path.

**The method was right and the conclusion was wrong.** The lesson recorded was
"an op defined in the vendor's glue is not an op the model calls"; the search
performed was for names in `ops.py` rather than for the names the deployment
binds. The second is the list above, and it is the one that answers the
question.

### Correction 3 was itself wrong: `mla_mme` is bound, not called

I wrote that `mla_mme_gaudi2` "is in the bound set" and that "not called" could
not be said about it. The bound set is `native.py`'s registration list, and
registration is not invocation. Checking for invocation:

* `_output`, the decode attention, calls `ops.sparse_mla` unconditionally --
  there is no `mla_mme` branch in it;
* `mla_mme` appears in `attention.py` only as a dataclass field,
  `mla_mme: bool = True`, and **nothing reads `.mla_mme`** anywhere in the tree.

So the op is registered, wrapped in `ops.py`, and never called from this path.
The original note -- "the served decode attention is `sparse_attn`, not
`mla_mme`" -- was right, and the correction of it was not.

**Bound is not called.** The list above answers "what is registered"; the
question that matters is "what is invoked", and the two differ by exactly this
kind of dead-but-wired entry. `require_ops` needs the registration, so it cannot
be used as the invocation check either.

### What still stands

`ffn_norm_quant` and `router_top6` are **not** in this list, so the MoE half's
prologue is still the part built on ops the model does not call. The MoE's
*expert* is not: comparing `hpu_dsv41_expert_n256_pt2.cpp`'s `AddNode` against
the declaration node by node, the dequant, the batch_gemm, the gate/up slice,
the clamps at (-inf, 10) and (-10, 10), the silu, the product, the router
reshape to (tokens, experts, 1), the weighted multiply, the round, the second
dequant and gemm, and the per-expert accumulate all match. The only error there
was the dequant's name -- `mxfp4_prepared_dequant_bf16`, not the `k128` variant
-- and that is fixed.

So the MoE half needs its prologue replaced, not its expert.

---

## serving_blocker.md

## The AOT runner cannot acquire a device the bridge already holds

First end-to-end run, and it fails in one line:

```
File ".../aot_step.py", line 393, in aot_staged_layer_loop
    runner = RecipeRunner(path)
File ".../aot_recipe.py", line 278, in __init__
    self._device = _acquire_device(self._lib)
SynapseError: synDeviceAcquireByDeviceType(4) failed: synStatus=20
```

`synStatus 20` is `synDeviceAlreadyAcquired`. **The serving process already holds
the device**, because `habana_frameworks.torch` acquires it at import, and every
scheduler rank did so long before the AOT seam was reached. `RecipeRunner` was
written standalone, where acquiring is correct and necessary; inside the served
process it is the one call that cannot succeed.

This is the integration defect the whole effort had not yet met, and it is not
visible from any of the pieces: every recipe compiles, every stage chains, the
resolver binds, the driver reaches the launch -- and the first `RecipeRunner`
construction stops on a call that had been correct in every context it had been
tested in.

### What the seam now does, and what it would have to do

The seam runs **inside** the process whose device the bridge owns. So it must
either:

* **reuse the bridge's device handle** rather than acquiring its own. The
  Synapse calls that follow -- `synRecipeDeSerialize`, `synHostMap`,
  `synLaunch` -- all take a device handle, and the bridge already has a valid
  one. Whether it is reachable from Python is the question, and
  `habana_frameworks.torch` is the place to look; it is a thin layer over the
  same library.
* or **run the launches in a process that owns the device**, with the served
  process handing activations across. That is a much larger change and would
  put a serialization on the step's critical path.

The first is the one to try. `_acquire_device` should treat
`synStatus 20` as "someone else already has it, find theirs" rather than as a
failure -- and it currently raises, which is why the server crashed rather than
serving.

### What this run did establish

Everything before the acquisition works inside the served process:

* the three recipe env vars reach the scheduler ranks;
* `aot_step_configured()` returns True and the model selects `aot_step_loop`;
* `aot_staged_layer_loop` builds `model.model.layers` and reaches
  `RecipeRunner(path)`.

So the seam's wiring is right and the failure is one call deep into the runtime,
which is the same place, and the same shape, as the `synDeviceRelease` defect
two rounds before it.

---

## step_boundary_shapes.md

## The step's three boundaries, and only the middle one is between recipes

Running the full step found a shape error at each end, and neither was a shape
error inside a recipe:

```
embedding -> layer 0     embedding gave 10240 bytes, layer wants 40960
layer 39 -> head         layer gave 40960 bytes, head wants 10240
```

### The first is the mHC stream's copy count

A layer's `h` is the stream state, `(1, 4, 5120)` -- four copies of the row,
which `hc_pre` mixes -- not `(1, 5120)`. So the embedding's output is the row
**broadcast four times**, not the row.

That is `hc_mult = 4` in the config, and it is not a shape any part of the layer
declaration would tell you: the layer takes `h` and never says what produced it.

### The second is a collapse that has not been declared

The last layer returns `(1, 4, 5120)` and the head's `hidden` is `(1, 5120)`.
Between them the model collapses the stream -- `hc_post`'s
`(comb.unsqueeze(-1) * residual.float().unsqueeze(2)).sum(1)` shape of
expression, which is a sum over the copies axis.

**That collapse is real and is not in any recipe.** The head recipe was declared
taking `(1, 5120)` because that is what an RMSNorm and a gemm take, and nothing
in it says where the row came from. So the step is one node short at its output
end, and the node is a sum over an axis -- the operation this directory has
already established is a ones-gemm.

### What this says about the design

Three boundaries, three different situations:

| boundary | situation |
| --- | --- |
| embedding -> layer 0 | the same tensor, four times; host |
| layer *i* -> layer *i+1* | the same tensor; the driver's loop is right |
| layer 39 -> head | **a collapse, not yet declared** |

The middle one being right is why the forty-layer loop measured what it did.
The two ends are where the step meets things that are not layers, and both were
wrong in a way that only a run could show -- the fourth and fifth such errors in
two rounds.

---

## the_reference_exists.md

## There is a reference implementation, and it uses a different id call

`/home/user/Dev/synapse/` is a full Synapse source checkout, and
`synapse/tests/runtime_tests/` contains tests that do exactly the sequence the
runner does. Rounds 123-125 concluded there was no reference in the tree. **There
was; it was in a different tree, and I only looked at `/opt/habanalabs`.**

### The reference's launch setup

`tests/runtime_tests/tests/perf_tests.cpp`, `setupLaunchTensors`:

```cpp
uint64_t tensorIds[NUM_OF_TENSOR];
ASSERT_EQ(synTensorRetrieveIds(m_recipeHandleBig, m_tensorNames, tensorIds,
                               NUM_OF_TENSOR), synSuccess);

m_persistentTensorInfo[0].tensorName     = "input";
m_persistentTensorInfo[0].pTensorAddress = m_devRecipeIn;
m_persistentTensorInfo[0].tensorType     = DATA_TENSOR;
memset(&m_persistentTensorInfo[0].tensorSize[0], 0, HABANA_DIM_MAX * sizeof(TSize));
m_persistentTensorInfo[0].tensorId       = tensorIds[0];
```

and the launch is plain:

```cpp
synLaunch(m_computeStream, m_persistentTensorInfo, NUM_OF_TENSOR,
          m_workspace, m_recipeHandleBig, 0);
```

**Everything matches the runner except the source of the ids.** The reference
calls `synTensorRetrieveIds(recipe, names, ids, count)`; the runner calls
`synTensorRetrieveLaunchIds(recipe, ids, count)` -- no names. If those two
disagree for a deserialized recipe, the runner passes ids that select nothing,
`synLaunch` returns success, and the device buffer stays zero. **That is exactly
the symptom, and it is the one field the runner never cross-checked.**

### And serialize/deserialize is not suspect

`tests/runtime_tests/recipes/test_recipe_base.cpp` does the same
`synRecipeDeSerialize(&m_recipeHandle, path)` then `_extractTensorsId()`, and
its derived tests launch. So the round trip the runner performs is the supported
one after all -- which makes the id call the more likely difference rather than
the less.

### The specific test

Retrieve the ids **both ways** for a deserialized stage-1 recipe and compare
them:

* `synTensorRetrieveLaunchIds(recipe, ids, count)`
* `synTensorRetrieveIds(recipe, names, ids, count)`

If they differ, the fix is to use the name-based call. If they agree, the ids
are not the difference and the reference has something else the runner does not
-- and there is now a working implementation to read line by line, which is more
than any round since 121 has had.

### The ids agree, and the reference targets a newer Synapse than the one installed

**The id call is not the difference.** Retrieved both ways for the deserialized
stage-1 recipe:

```
synTensorRetrieveLaunchAmount 37
synTensorRetrieveIds status   0
0 of 37 differ
```

### The installed driver is older than the source tree

The reference launches with **`synLaunchExt`**, and the installed library does not
export it:

```
AttributeError: /usr/lib/habanalabs/libSynapse.so:
  undefined symbol: synLaunchExt. Did you mean: 'synLaunch'?
```

So the checkout at `/home/user/Dev/synapse` is **newer than the driver on this
host**, and its tests document an API surface this installation does not have.
The reference confirms the *sequence* -- deserialize, `synTensorRetrieveLaunchIds`,
`synTensorRetrieveLaunchInfoByIdExt`, override the addresses, launch -- and every
step of it matches the runner.

### What the symbol table says about the deprecated call

The one clue the installed library does give:

```
T _ZN12synSingleton26elevateSynLaunchTensorInfoEP22synLaunchTensorInfoExt
    PK19synLaunchTensorInfoj
T _ZN11DeviceGaudi20allocateRecipeMemoryEP20InternalRecipeHandle
    PK19synLaunchTensorInfojR18DeviceRecipeMemoryRb
T _ZN12synSingleton7enqueueEP20InternalStreamHandlePK22synLaunchTensorInfoExtj...
```

* `synLaunch` takes the **non-Ext** struct and **elevates** it internally;
* **`allocateRecipeMemory` is only reachable from the non-Ext path** -- it takes
  `const synLaunchTensorInfo*` and returns a `DeviceRecipeMemory`. The Ext
  overload does not have it;
* the Ext enqueue overload exists in the library but is reached through
  `synLaunchExt`, which is not exported.

**So the deprecated entry point allocates the recipe's memory itself, and the
path that would use caller-allocated memory is the one that is missing.** That
is consistent with everything observed: `synStatus=0`, nothing written to the
buffers the caller passed, because those are not the buffers the recipe used.

### The blocker, stated concretely

A deserialized recipe launched through every entry point this installation
exports -- `synLaunch` and `synLaunchWithExternalEvents`, by id and by name,
with and without `tensorSize` -- returns `synStatus=0` and leaves the caller's
device buffers zero. The entry point the vendor's own tests use, `synLaunchExt`,
is absent from `/usr/lib/habanalabs/libSynapse.so`, and with it the Ext enqueue
overload that consumes caller-allocated sections.

Twelve candidates have been tested and eliminated. What remains is not a defect
in this tree: it needs a driver version whose `synLaunchExt` exists, or vendor
documentation for how the deprecated path is meant to be given memory.

---

## weight_naming.md

## How a recipe names its weights, and what that has to reach

The seam's convention is one line: **a recipe tensor named after a model
tensor is that tensor**, bound once at load rather than fed per step. That is
what keeps the per-step copy to activations.

`aot_step._resolve` implements it against one layer, because the layer recipe is
the same file for all forty layers and only the weights differ:

```
input_layernorm.weight      layer.get_parameter(...)
weights.wq_a                a field of HpuDsv41LayerWeights
a_cache                     not a weight -> None, and the caller decides
```

**`named_parameters()` alone is not enough, and that is the finding.** The
attention's weights are not parameters on the module tree: they are fields of
`HpuDsv41LayerWeights`, an `msgspec.Struct` the loader fills and the layer keeps
at `layer.weights`. A convention that only consulted `named_parameters()` would
silently bind nothing for every attention weight, and the recipe would launch
against uninitialised device memory producing plausible-looking nonsense --
which is the failure mode this directory has hit before.

### What the layer recipe still has to rename

The recipe's weight tensors are currently `a_wq_a`, `m_w_norm` and so on, which
resolve to nothing. Each needs its layer-relative model name:

| recipe tensor | layer-relative name | source |
| --- | --- | --- |
| `input_norm_weight` | `input_layernorm.weight` | parameter |
| `post_attn_norm_weight` | `post_attention_layernorm.weight` | parameter |
| `attn_fn` / `_scale` / `_base` | `hc_attn_fn` / `_scale` / `_base` | attribute |
| `ffn_fn` / `_scale` / `_base` | `hc_ffn_fn` / `_scale` / `_base` | attribute |
| `a_wq_a`, `a_wkv`, `a_q_norm`, `a_wq_b`, `a_kv_norm` | `weights.<same>` | struct |
| `a_wo_b`, `a_sink` | `weights.wo_b`, `weights.attn_sink` | struct |
| `m_w_norm` | the MoE norm's weight | parameter |
| `m_q13`, `m_s13`, `m_lut`, `m_q2`, `m_s2` | the expert's packed weights | loader |

Two entries are **not** a rename and need a decision:

* **`a_wo_a0..7`** is one parameter, `weights.wo_a`, sliced eight ways. A
  binding can copy the whole tensor and let the recipe slice it from device
  memory, which means the recipe wants one input, not eight -- so the generator
  needs to stop slicing host-side.
* **`a_positions`, `a_native_table`, `a_rope_table`, `a_cache`, `a_indices`,
  `a_sink`, `a_scale`** are not weights at all. `cache` and `indices` are block
  state built by the index path, which is torch and outside the graph; they are
  the same gap this directory has recorded since the index selection turned out
  to have no built-in top-k.

So the rename is mechanical for twelve tensors and blocked on two things that
are not renames: a slice that has to move to the device, and the index path.
