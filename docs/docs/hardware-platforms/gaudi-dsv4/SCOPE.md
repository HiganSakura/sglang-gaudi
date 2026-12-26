# What it would take to declare DeepSeek-V4.1 for the AOT path

**Status:** the AOT loop works and lives in sglang; the GUID vocabulary the
declaration needs is verified present. This is the scope of the remaining work,
measured rather than guessed.

## What already works

* **Declare → compile → serialize → replay**, in our own code, with the result
  checked numerically against `a + b` on the card:
  `devtools/hpu/aot/declared_add.cpp`.
* **The serve-time half, inside sglang**:
  `python/sglang/srt/hardware_backend/hpu/dsv4/aot_recipe.py` loads a `.recipe`
  and launches it with no graph, no compile, and neither `torch` nor
  `habana_frameworks` imported.
* **It drives the bridge's own recipes**, including the largest on this host:
  196 tensors, eight sections, 900 MB of declared buffers, real 2560x4608
  weight shapes.

## The GUID vocabulary, measured

Two sources, and only one of them is enumerable by API:

| source | count | how to enumerate |
| --- | --- | --- |
| `libtpc_kernels.so` (stock TPC kernels) | 3,250 | `GetKernelGuids`, via `guid_list.cpp` |
| our `libdeepseek_v4_gaudi2_kernels.so` | **3,431**, of which **181 are `custom_deepseek_v41_*`** | same call |
| `libSynapse.so` graph-compiler built-ins (gemm, conv, memcpy, broadcast) | ~27 names found by string search | **no API** — `strings` only |

Two consequences worth stating plainly:

* **The model's custom kernels are resolvable.** Our library exports
  `GetKernelGuids`, `InstantiateTpcKernel`, `GetShapeInference` and
  `GetLibVersion` — the glue interface the graph compiler loads through
  `GC_KERNEL_PATH` — and publishes the 181 `custom_deepseek_v41_*` GUIDs. There
  is no need to hand-write glue, and `native.configure_kernel_database()` already
  puts that library where Synapse looks.
* **The built-in vocabulary is not enumerable.** `batch_gemm_f32`, `broadcast`,
  `memcpy` and `spatial_convolution` are absent from the kernel database and
  present only as strings in `libSynapse.so`. They are usable — the shipped JSON
  samples compile with them — but the set cannot be queried, so a node using one
  has to be written against a name learned from a sample or a vendor test.

## The node count, and why it is smaller than it looks

The eager path launches roughly 12,500 operators per decode step. A declared
graph would not, because the model's arithmetic is already fused into custom
kernels. `native.REQUIRED_OPS` is the authoritative list of what the supported
C1 prefill+decode path needs, and it is **nine**:

```
custom_deepseek_v41_prefill_mla_mme_gaudi2      custom_deepseek_v41_mla_mme_gaudi2
custom_deepseek_v4_sparse_attn_bf16_gaudi2      custom_deepseek_v41_q_norm_projection_rope_gaudi2
custom_deepseek_v41_kv_norm_rope_bf16_gaudi2    custom_deepseek_v41_attention_norm_bf16_gaudi2
custom_deepseek_v41_compressor_pair_bf16_gaudi2 custom_deepseek_v41_index_keys_gaudi2
custom_deepseek_v41_prefill_index_scores_gaudi2
```

plus the optional runtime-indexer and decoded-KV profiles. So a layer is on the
order of a handful of nodes — an MLA/MME attention node, a norm+RoPE node, a
sparse-attention node, a compressor node, the MoE node, the mHC mixers — rather
than hundreds of primitive ops. Forty layers at, say, eight nodes each is
**~320 nodes**, against 12,500 launches. That is the difference the fusion
already bought, and it is why this is a tractable project rather than a rewrite.

## The declaration route is open

A custom DeepSeek-V4.1 kernel declares as a Synapse node and compiles ahead of
time. Verified with the tool in this directory:

```
$ GC_KERNEL_PATH=<kernel lib> ./declare_node \
    custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 \
    "512x1;512;1;64x512" "512x1" --dtype bf16 \
    --in-dtypes bf16,bf16,i32,f32 --out-dtype bf16 \
    --params-f32 1e-20,0.001953125
COMPILED: the GUID resolved and the graph is valid.

$ ./declare_node custom_deepseek_v41_attention_norm_bf16_gaudi2 \
    "512x1;512" "512x1" --dtype bf16 --params-f32 1e-20
COMPILED: the GUID resolved and the graph is valid.
```

Two things had made this look like a wall, and both are general rules rather
than quirks of one kernel:

1. **Synapse tensor dimensions are reversed relative to torch.** The op is
   called with `(1, 512)`; the node must be declared `512x1`. Every shape in a
   declaration is the torch shape with its axes in the other order.
2. **Scalar params must match the kernel's `nodeParamsSize` exactly, and the
   kernels validate their values.** `kv_norm_rope` takes two floats --
   `epsilon` and a hard-coded `1/512` that the glue checks with `!=` -- so
   passing four bytes fails with `GLUE_FAILED` and no explanation.

### Declared so far, and how

| kernel | status |
| --- | --- |
| `custom_deepseek_v41_kv_norm_rope_bf16_gaudi2` | compiles |
| `custom_deepseek_v41_attention_norm_bf16_gaudi2` | compiles |
| `custom_deepseek_v41_compressor_pair_bf16_gaudi2` | compiles |
| `custom_deepseek_v41_index_keys_gaudi2` | compiles |
| `custom_deepseek_v4_sparse_attn_bf16_gaudi2` | compiles |

Five of the nine kernels the C1 decode path requires -- attention, KV
norm+RoPE, attention norm, the compressor pair, the index keys and the sparse
attention itself. `sparse_attn` needed multi-output support (it produces the
output, the max logits and the softmax LSE) and passed the probe on the first
attempt once the contract was read.

Still to declare: `mla_mme` and `q_norm_projection_rope`. Both are declared as
pytorch operators in `csrc/deepseek_v4/pytorch/` and their glue sits elsewhere,
so the GUID-to-file mapping has to be untangled before they can be probed.
`prefill_*` is not on the decode path.

Four of the nine kernels the C1 decode path requires, each declared from its
glue contract and compiled. `index_keys` passed the probe on the first attempt
once the contract was read -- 3 inputs (`u8` at 68 wide, `i32` pages, `i32`
rows), a rank-3 `bf16` output, and one `int` param -- which is the workflow
working as intended rather than as a hope.

`glue_probe.cpp` is what turned this from bisection into a workflow. On a
compile failure it calls the kernel library's `InstantiateTpcKernel` -- the
same `GetGcDefinitions` the compiler calls -- and prints the `GlueCodeReturn`:

```
$ ./glue_probe custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 \
    "512x1;512;1;64x512" "512x1" --in-dtypes bf16,bf16,i32,f32 \
    --out-dtype bf16 --params-f32 1e-20,0.001953125
result  0: GLUE_SUCCESS -- the node is valid for this kernel
        elf 37084 bytes, 2 scalar param(s), index space rank 1

$ ./glue_probe custom_deepseek_v41_compressor_pair_bf16_gaudi2 \
    "512x8;512x8;512x1;512x1;1" "512x1" --in-dtypes f32,f32,f32,f32,i32
result  6: GLUE_INCOMPATIBLE_OUTPUT_SIZE -- an output's rank or extent is wrong
```

`GLUE_INCOMPATIBLE_OUTPUT_SIZE` against `GLUE_INCOMPATIBLE_INPUT_SIZE` against
`GLUE_FAILED` is a fix, where `synStatus 26` was a search. The compressor's
glue then states the answer outright -- inputs `DATA_F32` at rows 8, 8, 1, 1,
`DATA_I32` at 1, and an output of `DATA_BF16` -- and it compiled on the next
try. Same CLI as `declare_node`, so a failing declaration pastes straight in.

### The mHC residual machinery, and a variant trap

`composite_mhc_v41.spec` declares the residual machinery with the kernels that
actually fit this model:

```
ro, co, rms = v41_mhc_post_prepare(x, r, p, c, n)
g           = mhc_gates_f32(projection, rms, scale, base)
```

It replaces an earlier version that used
`custom_deepseek_v4_mhc_post_prepare_gaudi2`. **That kernel compiles, runs, and
carries a hard-coded `kHiddenSize` of 4096** -- it is the DeepSeek-V4 variant,
not V4.1. V4.1-Flash's config says `hc_mult: 4` and `hidden_size: 5120`, so it
cannot be the kernel the model uses, and nothing in the toolchain says so: the
declaration compiled and launched without complaint.

This is the most dangerous failure mode found so far, because every check in
this directory passes it. It was caught only by comparing the kernel's
constant against the model's config -- which is not something any of the
compile, probe or numeric checks would ever do.

The V4.1 op checks `maxSizes[0] == 5120` directly, takes five inputs and
returns three. It is named `prefill_` in the library, and it is the only
V4.1-sized mHC post/pre published, so either it serves the decode path too or
the decode path has no AOT mHC at all -- worth settling rather than assuming.

### The mHC residual machinery

`composite_mhc_post_pre.spec` declares the three-op chain that residuals flow
through -- the post that folds a branch back into the streams, the gates that
decide how, and the pre that re-splits for the next branch:

```
h, big, rrms   = mhc_post_prepare(x, r, post, comb)
g              = mhc_gates_f32(projection, rrms, scale, base)
out0,out1,out2 = mhc_pre_emit(h, g, rrms, scale, base)
```

Compiles in 29 ms to a 44675-byte recipe that runs in 0.038 ms and reads back
through sglang's runner.

`kHiddenSize` is **4096** for these ops, not the model's 5120 -- which is what
made the first probe of `mhc_post_prepare` fail with
`GLUE_INCOMPATIBLE_INPUT_SIZE` and no hint as to which extent was wrong.
`kStreams` is 4 and `kMixes` 24.

The `projection` input stands in for a matmul: `post_prepare` emits a
`(4*4096, T)` f32 matrix and the gates want `(24, T)`, so a gemm with the
layer's `hc_fn` sits between them. Leaving it out keeps this declaration about
the mHC structure rather than about the layer's weights.

With this, every part of a decode layer is declared: input norm+quant, q
projection, MLA attention, output projection, the mHC mixer and residual
machinery, the router, and the experts.

### The mHC mixer's gates and Sinkhorn

`composite_mhc_gates.spec` declares the layer's mixer, which is what the
residual connections run through:

```
gates = mhc_gates_f32(projection, rrms, scale, base)   -- (tokens, 24)
comb  = sinkhorn4(slice(gates, 8..24) reshaped)
```

From `deepseek_v4.py::_hc_mix_stats`'s fused path;
`custom_deepseek_v41_mhc_gates_f32_gaudi2` folds the pre/post split and the
Sinkhorn iterations into one operator there, and `sinkhorn4` is kept separate
because the model reshapes `comb` to `(tokens, 4, 4)` before normalising it.
Compiles in 29 ms to a 26820-byte recipe that runs in 0.019 ms.

The smoke readback is informative rather than empty: `gates` comes back as
`1100003f1100003f`, which is 0.5000000 twice. With every input zero, the gates
saturate at the middle of their sigmoid -- a plausible value for a mixer gate,
not a leaked parameter.

### The expert's whole chain is numerically verified

`check_expert_recipe.py` compares all fifteen tensors of
`composite_expert_ref.spec` -- the expert's W13 -> SwiGLU -> W2 -> accumulate
chain -- against a numpy reference, and they all match. See
`NOTES_ARCHIVE.md`.

That confirms seven things that were assumptions: `batch_gemm`'s operand order
and batch broadcast, the reshape views, both slice ranges, the accumulate, the
bf16 rounding at each gemm, and the SwiGLU and routing arithmetic.

### The attention block's output tail

`recipe_attention_tail.spec` closes the block from the MLA result back to the
hidden state:

```
rotated = rope_inverse(mla_out, positions, table)
grouped = rotated.reshape(T, groups, heads//groups * HEAD_DIM)
proj_g  = grouped[:, g] @ wo_a[g].T        -- one per group
flat    = cat(proj_0..proj_7, dim=1)
out     = F.linear(flat, wo_b)
```

34 nodes -- one rope, 8 slices, 8 reshapes, 8 gemms, 7 concats and a final
gemm. Compiles in 37 ms to a 33342-byte recipe that runs in 0.011 ms.

The grouped form is the *branch the model takes*: `project_output` uses
`woa_fp8_roundtrip_wide` only when `wo_a_scale` is set, and that op is not in
the library, so it falls through to per-group matmuls. The same holds for
`dense_fp8` and `wo_b_scale`, leaving a plain `F.linear`. Finding those two
absent last round is what made this tail ordinary matmuls instead of an fp8
path with no declaration.

With this the block is done except the compression and selection path (rows 7-9
of `NOTES_ARCHIVE.md`) and the `reduce`, which is a collective and out of
scope for a per-rank graph.

### The main attention is declared

`composite_mla_mme_fp8.spec` is `custom_deepseek_v41_mla_mme_gaudi2` -- the
attention the new token actually goes through, and the largest single gap left
in the block:

```
kv0,kv1,kv2 = mla_gather(in1,in2,in3,in6,in7,in8)
logits      = gemm(q, kv0)      synGEMMParams{false,true}
probs       = mla_softmax(logits, kv2, sink, scale)
product     = gemm(probs, kv1)  synGEMMParams{false,false}
out         = cast_f32_to_bf16(product)
```

36 ms to compile, 0.052 ms to run, 31158 bytes. Both custom nodes probed
`GLUE_SUCCESS` first try and both gemms pass `validate_declaration.py`.

**It is five nodes, not nineteen.** The composition extractor counts every
variant in a file, and `hpu_dsv41_mla_mme_pt2.cpp` holds the bf16 and fp8 paths
plus the selected-prefix and WOA variants. The fp8 path is the one `ops.mla`
calls; `composite_mla_full.spec` is its bf16 sibling, and they differ in three
of the five nodes.

### The attention block's map, and the head counts resolved

`NOTES_ARCHIVE.md` lists the block's decode path op by op, with each op's
availability checked against the library rather than assumed, and each row
marked as verified or still to declare.

It resolves the q-width puzzle recorded below. `n_local_heads` is
`n_heads // attn_tp_size` = 64 // 2 = **32**, and `32 * 512 = 16384` is exactly
what the decode `q_scale_rope` requires. The 8 heads the captured sparse
attention reports are the **index** path's heads, a different count for a
different op -- the main attention is `mla_mme`. Neither derivation in the
earlier note was wrong about its own op; they were counts for two different
paths.

And it establishes a pattern worth checking first: ops named in the model's
Python that are **absent from the built library**.

| named | published | consequence |
| --- | --- | --- |
| `q_norm_projection_rope` | no | the unfused q path is the served one |
| `woa_fp8_roundtrip_wide` | no | `wo_a_scale` is None, so plain grouped matmuls |
| `dense_fp8` | no | `wo_b_scale` is None, so a plain `F.linear` |

The last two are good news -- the fp8 output path is off, so the output
projection is ordinary matmuls.

### The attention block's front half

`recipe_attention_front.spec` joins the verified composites into the first real
piece of a layer -- and it is the first declaration built with **real weight
shapes** rather than scaled-down ones:

```
query_input = gemm(hidden_states, wq_a)
kv_input    = gemm(hidden_states, wkv)
q, qs       = qnorm_quant(query_input, q_norm)
projected   = gemm(q, wq_b)
query       = q_scale_rope(projected, channel, qs, positions, table)
kv          = kv_norm_rope(kv_input, kv_norm, positions, table)
```

Compiles in 33 ms to a 29944-byte recipe that runs in 0.039 ms.

Three things it settled, each of which would have produced a graph that
compiles and is wrong:

* **The fused path does not exist.** `q_norm_projection_rope`, which folds the
  norm, the projection and the RoPE into one operator, is named in
  `hpu_dsv41_q_projection_rope_pt2.cpp` and is **not in the library** --
  probing it returns `GLUE_NODE_NOT_FOUND`. The served path is the unfused one
  declared here, which is why the captured op log never showed the fused call.
* **The q width is 16384, and neither derivation gives it.** `heads * HEAD_DIM`
  is 8 * 512 = 4096 by the per-rank head count the sparse attention reports,
  and 64 * 512 = 32768 by the config. The decode `q_scale_rope`'s glue requires
  `maxSizes[0] == 16384`, and a kernel's own constant is what the model has to
  satisfy.
* **Every projection is `transpose_b=true`.** `F.linear(x, W)` is `x @ W.T`, so
  the weight is declared in torch `(out, in)` order and the flag is set.
  Declaring it transposed with the flag clear also balances arithmetically and
  would be a different graph from the one the model builds --
  `validate_declaration.py` caught exactly that here, before compiling.

### Serving works, and the shape instrumentation is gone

A request against `gaudi-host` returns `HTTP=200` and " Paris.". The served
baseline is healthy; the failures seen while capturing op shapes were
self-inflicted. See `ARCHIVE.md`.

`SGLANG_HPU_DSV4_LOG_OP_SHAPES` has been **removed**, because it takes the
served path down: the wrapper's closure adds a graph break whose resume frame
has no attributing file, and the Habana bridge dereferences it
(`_fx_to_jit_lowering.py:325`). This also corrects an earlier diagnosis -- that
crash was attributed to `print(file=sys.stderr)` and "fixed", but the message
came from the bridge and nothing about `sys.stderr` was involved.

The cost is that shape discovery by running the model is closed here. The
shapes already captured are real and kept; everything since has to come from
the source, which is why the shape work has been reading rather than measuring.

### The AOT decode-step seam runs end to end

`step_stub.spec` declares a recipe with the interface `aot_step.py` expects, and
the seam launches it: `hidden_states` goes in as a torch tensor, a torch tensor
comes back with the declared shape and contents identical to the input. No
`torch.compile`, no Dynamo, no lazy frontend. See `ARCHIVE.md`.

**It also exposes the next real blocker.** A declaration classifies every tensor
it does not produce as an input, so a recipe using weights demands feeds the
seam does not have. A step recipe therefore needs its weights **baked as const
sections**, which the declaration format supports (`is_const`, `data`) and the
generator does not emit. Until it does, step recipes can only be weightless --
the seam is proven and the recipe it needs is not yet expressible.

### Numerics are checked, not just liveness

`check_swiglu_recipe.py` fills a recipe's inputs with known values and
recomputes every intermediate in numpy. Against the SwiGLU recipe:

```
   gateF32   ok      silu      ok
   upF32     ok      product   ok
   cGate     ok      weighted  ok
   cUp       ok      out       ok
OK: 768 elements of the SwiGLU chain match an independent numpy reference,
    node by node, from a recipe via sglang's runner
```

and against a recipe built with the clamp bounds deliberately swapped, the same
check fails and says where:

```
   cGate   got -3.3999999521443642e+38 want -16.25
   cUp     ok
   silu    MISMATCH at [12, 13, 14]
   ...
FAILED: 5 tensor(s) disagree with the reference
```

That is the bug found by hand several rounds ago, reproduced on demand, with
the failing node named and the correctly-ordered clamp next to it passing.

This closes the gap that `--smoke` could not: a zeroed launch catches a value
equal to a node's own parameter, which is how the clamp inversion was found,
but it cannot check arithmetic. Checking every intermediate rather than only
the final output is what makes a failure name a node instead of a symptom.

### The norm and router that join a layer's halves

`composite_norm_router.spec` declares the two single-kernel composites that sit
between the attention block and the expert:

| guid | in | out |
| --- | --- | --- |
| `ffn_norm_quant_gaudi2` | x bf16, weight bf16 | bf16, fp8, f32 scale |
| `router_top6_gaudi2` | scores f32, text, image, **i8** mask | i32 top-6, f32 weights |

They compile together in 27 ms to a 37687-byte recipe that runs in 0.012 ms.

The router's `mask` is the trap. torch declares it bool, but the glue wants
`DATA_I8` -- and `TensorDataType` has no boolean at all, so the obvious reading
of "one byte is u8" is rejected with `GLUE_INCOMPATIBLE_INPUT_SIZE`.

### One complete expert runs ahead of time

`composite_expert_full.spec` is a **whole DeepSeek-V4.1 MoE expert** -- 32 nodes,
matching the count extracted from `hpu_dsv41_expert_n256_pt2.cpp` -- covering
both packed-fp4 weight matrices, the SwiGLU, the routing multiply and the
expert accumulation:

```
k128_dequant -> batch_gemm -> reshape -> slice(gate)/slice(up)
  -> cast -> clamp -> silu -> mult -> mult(router) -> cast
  -> reshape -> bf16_identity -> reshape          (the W2 boundary)
  -> k128_dequant -> batch_gemm -> reshape -> cast
  -> 5x (slice, add)                               (accumulate over experts)
```

It compiles in 180 ms to a 117129-byte recipe and runs in 2.520 ms, and
sglang's runner loads it, allocates it and reads all 32 tensors back. From
packed weights to the routed, accumulated activation -- the first complete
unit of the model to run ahead of time.

The bug that cost this round is worth stating because it is the third of its
kind. `slice()` sets `params.ends[0] = width` and *then* `params.ends[axis] =
end`, so when `axis == 0` the second assignment overwrites the first and
`ends[0]` is the slice's end, not the tensor's width. Generating the params
from the field meanings rather than from the assignment order produced a gate
slice that simply did not create -- `synNodeCreateWithId` invalid argument,
which names neither the node nor the field.

### The fp4 path is declarable, with one gap

The open risk -- that fp4 weights would need quantization metadata the
declaration could not express -- is settled: they do not, because the model
dequantizes explicitly. Weights arrive as `i16` with `bf16` scales and a custom
kernel makes `bf16` for a normal `gemm`. See `NOTES_ARCHIVE.md`.

The one real gap: the sources name about 48 `*_mxfp4_*` GUIDs and the library
publishes 29. The `column` family is referenced and absent, so composites using
it cannot be declared against this build. Others can, and the probe proves it
by naming a shape error rather than a missing node.

### The complete MLA decode attention path compiles

`composite_mla_full.spec` is the whole bf16 MLA decode path from
`hpu_dsv41_mla_mme_pt2.cpp` -- five nodes including both `gemm`s:

```
mla_shared_kv -> gemm -> mla_exp_bf16 -> gemm -> mla_normalize_bf16
```

It compiles in 31 ms to a 26000-byte recipe that sglang's runner loads and
launches. This is the attention core of the model, ahead of time.

The one thing that had to be worked around: `ReshapeHelper`, which the operator
uses to view `syn_in(0)` as `{heads,512}`, exists only as a symbol in the
compiled `libhabana_pytorch_plugin.so` -- there is no header for it. It does not
compute anything, though; it reinterprets a tensor's geometry, and `syn_in(0)`
is an input this declaration owns, so `q` is simply declared with the shape the
`gemm` needs. If that ever proves wrong, the failure will be in the first `gemm`
and easy to localise.

Getting the two `gemm`s right meant reading their flags rather than guessing:
`synGEMMParams{transpose_a, transpose_b}`. The first is `{false,true}`, so its
second operand is `[K,N]`; the second is `{false,false}`, so its second operand
is `[N,K]`. Both take `kv0`, in opposite orders.

### The attention core's kernels compile as a chain

`composite_mla_nodes.spec` declares the three custom kernels of the
bf16 MLA decode path -- the sequence in `hpu_dsv41_mla_mme_pt2.cpp`'s bf16
branch -- and they compile as a chained graph into a 19274-byte recipe that
sglang's runner then launches:

| kernel | shape | result |
| --- | --- | --- |
| `mla_shared_kv_gaudi2` | 6 in, 2 out, 3 int params | `GLUE_SUCCESS`, elf 12496 |
| `mla_exp_bf16_gaudi2` | 4 in, 2 out | `GLUE_SUCCESS`, elf 34568 |
| `mla_normalize_bf16_gaudi2` | 2 in, 1 out | `GLUE_SUCCESS`, elf 10668 |

The `gemm` built-ins that sit between them are not declared here: they take
their operands from the chain, so they belong in the full assembly rather than
in a node-by-node check.

**One silent trap, now written into the spec's header.** The spec's shapes are
torch order and the generator reverses them; the glue's checks are in Synapse
order, so `maxSizes[0] == width` has to be written `width` *last*. Written the
other way round a rank-2 tensor simply arrives transposed and the compile fails
with nothing said -- which cost most of a round, after a `declare_node` run of
the same node had already succeeded and made the single node look proven.

### First real composite: two of three nodes valid

`composite_q_projection_rope.spec` declares
`custom_deepseek_v41_q_norm_projection_rope_gaudi2` -- the fused-norm decode
path, three nodes: `qnorm_quant -> gemm -> q_scale_rope`.

Both custom nodes pass `glue_probe` with `GLUE_SUCCESS`. The `gemm` between them
is what fails, and `ARCHIVE.md` records what it needs and one wrong
turn taken while finding out.

### The assembly chain is complete

```
spec.txt --emit_graph_declaration.py--> graph.json
         --json_tests playback --compilation-mode graph--> recipe
         --aot_recipe.RecipeRunner (in sglang)--> launch
```

Every link is verified. `example_two_node.spec` is the smallest graph that is
more than one node -- `out = (a + b) + c` as two `add_f32` nodes -- and it
compiles to a recipe in 71 ms which sglang's runner then loads and launches.

The generator exists because the JSON declaration format is tedious and easy to
get wrong: `strides` are `ndims + 1` byte values, `max_shape` and `min_shape`
are separate fields, and dimensions are reversed relative to torch. The spec
format is written the way torch reports shapes and the reversal happens on the
way out.

So declaring a composite operator is now: write its tensor shapes and its node
sequence from `graph_composition.txt`, generate, compile, and iterate with
`glue_probe` when a node is rejected.

### The composition is written down too

The composite operators are not kernels, and that took a round to find. In
`csrc/deepseek_v4/pytorch/`, `custom_deepseek_v41_mla_mme_gaudi2` and its
siblings each **build a graph** out of primitives with
`BuildNode(this, graph, {guid, inputs, outputs})`. The MLA decode path, for
instance, is

```
mla_shared_kv -> mla_gather -> gemm -> mla_exp_bf16 / mla_softmax
              -> gemm -> mla_normalize_bf16 / cast_f32_to_bf16
```

`graph_composition.txt` extracts all of it: **56 operator sources, 23 composing
a graph, 150 nodes, 59 distinct GUIDs**, with the node sequence per operator.
That is the model's graph, written down by the vendor, and it settles the last
open risk in this file.

Two things it changes:

* **150 nodes, not ~320.** The earlier estimate assumed a layer of opaque
  kernels; it is a smaller graph of smaller pieces.
* **The built-in vocabulary is no longer unenumerable.** The 59 GUIDs the model
  uses are all named, built-ins included -- `batch_gemm` (25 uses), `gemm` (12),
  `slice`, `mult_fwd_f32`, `broadcast`, `add_fwd_f32`, `clamp_pt_fwd_f32`,
  `concat`, `cast_f32_to_bf16` -- so "a node using one has to be written against
  a name learned from a sample" no longer applies to the nodes that matter.

### The authoritative spec is now transcribed### The mHC residual machinery, and a variant trap

`composite_mhc_v41.spec` declares the residual machinery with the kernels that
actually fit this model:

```
ro, co, rms = v41_mhc_post_prepare(x, r, p, c, n)
g           = mhc_gates_f32(projection, rms, scale, base)
```

It replaces an earlier version that used
`custom_deepseek_v4_mhc_post_prepare_gaudi2`. **That kernel compiles, runs, and
carries a hard-coded `kHiddenSize` of 4096** -- it is the DeepSeek-V4 variant,
not V4.1. V4.1-Flash's config says `hc_mult: 4` and `hidden_size: 5120`, so it
cannot be the kernel the model uses, and nothing in the toolchain says so: the
declaration compiled and launched without complaint.

This is the most dangerous failure mode found so far, because every check in
this directory passes it. It was caught only by comparing the kernel's
constant against the model's config -- which is not something any of the
compile, probe or numeric checks would ever do.

The V4.1 op checks `maxSizes[0] == 5120` directly, takes five inputs and
returns three. It is named `prefill_` in the library, and it is the only
V4.1-sized mHC post/pre published, so either it serves the decode path too or
the decode path has no AOT mHC at all -- worth settling rather than assuming.

### The mHC residual machinery

`composite_mhc_post_pre.spec` declares the three-op chain that residuals flow
through -- the post that folds a branch back into the streams, the gates that
decide how, and the pre that re-splits for the next branch:

```
h, big, rrms   = mhc_post_prepare(x, r, post, comb)
g              = mhc_gates_f32(projection, rrms, scale, base)
out0,out1,out2 = mhc_pre_emit(h, g, rrms, scale, base)
```

Compiles in 29 ms to a 44675-byte recipe that runs in 0.038 ms and reads back
through sglang's runner.

`kHiddenSize` is **4096** for these ops, not the model's 5120 -- which is what
made the first probe of `mhc_post_prepare` fail with
`GLUE_INCOMPATIBLE_INPUT_SIZE` and no hint as to which extent was wrong.
`kStreams` is 4 and `kMixes` 24.

The `projection` input stands in for a matmul: `post_prepare` emits a
`(4*4096, T)` f32 matrix and the gates want `(24, T)`, so a gemm with the
layer's `hc_fn` sits between them. Leaving it out keeps this declaration about
the mHC structure rather than about the layer's weights.

With this, every part of a decode layer is declared: input norm+quant, q
projection, MLA attention, output projection, the mHC mixer and residual
machinery, the router, and the experts.

### The mHC mixer's gates and Sinkhorn

`composite_mhc_gates.spec` declares the layer's mixer, which is what the
residual connections run through:

```
gates = mhc_gates_f32(projection, rrms, scale, base)   -- (tokens, 24)
comb  = sinkhorn4(slice(gates, 8..24) reshaped)
```

From `deepseek_v4.py::_hc_mix_stats`'s fused path;
`custom_deepseek_v41_mhc_gates_f32_gaudi2` folds the pre/post split and the
Sinkhorn iterations into one operator there, and `sinkhorn4` is kept separate
because the model reshapes `comb` to `(tokens, 4, 4)` before normalising it.
Compiles in 29 ms to a 26820-byte recipe that runs in 0.019 ms.

The smoke readback is informative rather than empty: `gates` comes back as
`1100003f1100003f`, which is 0.5000000 twice. With every input zero, the gates
saturate at the middle of their sigmoid -- a plausible value for a mixer gate,
not a leaked parameter.

### The expert's whole chain is numerically verified

`check_expert_recipe.py` compares all fifteen tensors of
`composite_expert_ref.spec` -- the expert's W13 -> SwiGLU -> W2 -> accumulate
chain -- against a numpy reference, and they all match. See
`NOTES_ARCHIVE.md`.

That confirms seven things that were assumptions: `batch_gemm`'s operand order
and batch broadcast, the reshape views, both slice ranges, the accumulate, the
bf16 rounding at each gemm, and the SwiGLU and routing arithmetic.

### The attention block's output tail

`recipe_attention_tail.spec` closes the block from the MLA result back to the
hidden state:

```
rotated = rope_inverse(mla_out, positions, table)
grouped = rotated.reshape(T, groups, heads//groups * HEAD_DIM)
proj_g  = grouped[:, g] @ wo_a[g].T        -- one per group
flat    = cat(proj_0..proj_7, dim=1)
out     = F.linear(flat, wo_b)
```

34 nodes -- one rope, 8 slices, 8 reshapes, 8 gemms, 7 concats and a final
gemm. Compiles in 37 ms to a 33342-byte recipe that runs in 0.011 ms.

The grouped form is the *branch the model takes*: `project_output` uses
`woa_fp8_roundtrip_wide` only when `wo_a_scale` is set, and that op is not in
the library, so it falls through to per-group matmuls. The same holds for
`dense_fp8` and `wo_b_scale`, leaving a plain `F.linear`. Finding those two
absent last round is what made this tail ordinary matmuls instead of an fp8
path with no declaration.

With this the block is done except the compression and selection path (rows 7-9
of `NOTES_ARCHIVE.md`) and the `reduce`, which is a collective and out of
scope for a per-rank graph.

### The main attention is declared

`composite_mla_mme_fp8.spec` is `custom_deepseek_v41_mla_mme_gaudi2` -- the
attention the new token actually goes through, and the largest single gap left
in the block:

```
kv0,kv1,kv2 = mla_gather(in1,in2,in3,in6,in7,in8)
logits      = gemm(q, kv0)      synGEMMParams{false,true}
probs       = mla_softmax(logits, kv2, sink, scale)
product     = gemm(probs, kv1)  synGEMMParams{false,false}
out         = cast_f32_to_bf16(product)
```

36 ms to compile, 0.052 ms to run, 31158 bytes. Both custom nodes probed
`GLUE_SUCCESS` first try and both gemms pass `validate_declaration.py`.

**It is five nodes, not nineteen.** The composition extractor counts every
variant in a file, and `hpu_dsv41_mla_mme_pt2.cpp` holds the bf16 and fp8 paths
plus the selected-prefix and WOA variants. The fp8 path is the one `ops.mla`
calls; `composite_mla_full.spec` is its bf16 sibling, and they differ in three
of the five nodes.

### The attention block's map, and the head counts resolved

`NOTES_ARCHIVE.md` lists the block's decode path op by op, with each op's
availability checked against the library rather than assumed, and each row
marked as verified or still to declare.

It resolves the q-width puzzle recorded below. `n_local_heads` is
`n_heads // attn_tp_size` = 64 // 2 = **32**, and `32 * 512 = 16384` is exactly
what the decode `q_scale_rope` requires. The 8 heads the captured sparse
attention reports are the **index** path's heads, a different count for a
different op -- the main attention is `mla_mme`. Neither derivation in the
earlier note was wrong about its own op; they were counts for two different
paths.

And it establishes a pattern worth checking first: ops named in the model's
Python that are **absent from the built library**.

| named | published | consequence |
| --- | --- | --- |
| `q_norm_projection_rope` | no | the unfused q path is the served one |
| `woa_fp8_roundtrip_wide` | no | `wo_a_scale` is None, so plain grouped matmuls |
| `dense_fp8` | no | `wo_b_scale` is None, so a plain `F.linear` |

The last two are good news -- the fp8 output path is off, so the output
projection is ordinary matmuls.

### The attention block's front half

`recipe_attention_front.spec` joins the verified composites into the first real
piece of a layer -- and it is the first declaration built with **real weight
shapes** rather than scaled-down ones:

```
query_input = gemm(hidden_states, wq_a)
kv_input    = gemm(hidden_states, wkv)
q, qs       = qnorm_quant(query_input, q_norm)
projected   = gemm(q, wq_b)
query       = q_scale_rope(projected, channel, qs, positions, table)
kv          = kv_norm_rope(kv_input, kv_norm, positions, table)
```

Compiles in 33 ms to a 29944-byte recipe that runs in 0.039 ms.

Three things it settled, each of which would have produced a graph that
compiles and is wrong:

* **The fused path does not exist.** `q_norm_projection_rope`, which folds the
  norm, the projection and the RoPE into one operator, is named in
  `hpu_dsv41_q_projection_rope_pt2.cpp` and is **not in the library** --
  probing it returns `GLUE_NODE_NOT_FOUND`. The served path is the unfused one
  declared here, which is why the captured op log never showed the fused call.
* **The q width is 16384, and neither derivation gives it.** `heads * HEAD_DIM`
  is 8 * 512 = 4096 by the per-rank head count the sparse attention reports,
  and 64 * 512 = 32768 by the config. The decode `q_scale_rope`'s glue requires
  `maxSizes[0] == 16384`, and a kernel's own constant is what the model has to
  satisfy.
* **Every projection is `transpose_b=true`.** `F.linear(x, W)` is `x @ W.T`, so
  the weight is declared in torch `(out, in)` order and the flag is set.
  Declaring it transposed with the flag clear also balances arithmetically and
  would be a different graph from the one the model builds --
  `validate_declaration.py` caught exactly that here, before compiling.

### Serving works, and the shape instrumentation is gone

A request against `gaudi-host` returns `HTTP=200` and " Paris.". The served
baseline is healthy; the failures seen while capturing op shapes were
self-inflicted. See `ARCHIVE.md`.

`SGLANG_HPU_DSV4_LOG_OP_SHAPES` has been **removed**, because it takes the
served path down: the wrapper's closure adds a graph break whose resume frame
has no attributing file, and the Habana bridge dereferences it
(`_fx_to_jit_lowering.py:325`). This also corrects an earlier diagnosis -- that
crash was attributed to `print(file=sys.stderr)` and "fixed", but the message
came from the bridge and nothing about `sys.stderr` was involved.

The cost is that shape discovery by running the model is closed here. The
shapes already captured are real and kept; everything since has to come from
the source, which is why the shape work has been reading rather than measuring.

### The AOT decode-step seam runs end to end

`step_stub.spec` declares a recipe with the interface `aot_step.py` expects, and
the seam launches it: `hidden_states` goes in as a torch tensor, a torch tensor
comes back with the declared shape and contents identical to the input. No
`torch.compile`, no Dynamo, no lazy frontend. See `ARCHIVE.md`.

**It also exposes the next real blocker.** A declaration classifies every tensor
it does not produce as an input, so a recipe using weights demands feeds the
seam does not have. A step recipe therefore needs its weights **baked as const
sections**, which the declaration format supports (`is_const`, `data`) and the
generator does not emit. Until it does, step recipes can only be weightless --
the seam is proven and the recipe it needs is not yet expressible.

### Numerics are checked, not just liveness

`check_swiglu_recipe.py` fills a recipe's inputs with known values and
recomputes every intermediate in numpy. Against the SwiGLU recipe:

```
   gateF32   ok      silu      ok
   upF32     ok      product   ok
   cGate     ok      weighted  ok
   cUp       ok      out       ok
OK: 768 elements of the SwiGLU chain match an independent numpy reference,
    node by node, from a recipe via sglang's runner
```

and against a recipe built with the clamp bounds deliberately swapped, the same
check fails and says where:

```
   cGate   got -3.3999999521443642e+38 want -16.25
   cUp     ok
   silu    MISMATCH at [12, 13, 14]
   ...
FAILED: 5 tensor(s) disagree with the reference
```

That is the bug found by hand several rounds ago, reproduced on demand, with
the failing node named and the correctly-ordered clamp next to it passing.

This closes the gap that `--smoke` could not: a zeroed launch catches a value
equal to a node's own parameter, which is how the clamp inversion was found,
but it cannot check arithmetic. Checking every intermediate rather than only
the final output is what makes a failure name a node instead of a symptom.

### The norm and router that join a layer's halves

`composite_norm_router.spec` declares the two single-kernel composites that sit
between the attention block and the expert:

| guid | in | out |
| --- | --- | --- |
| `ffn_norm_quant_gaudi2` | x bf16, weight bf16 | bf16, fp8, f32 scale |
| `router_top6_gaudi2` | scores f32, text, image, **i8** mask | i32 top-6, f32 weights |

They compile together in 27 ms to a 37687-byte recipe that runs in 0.012 ms.

The router's `mask` is the trap. torch declares it bool, but the glue wants
`DATA_I8` -- and `TensorDataType` has no boolean at all, so the obvious reading
of "one byte is u8" is rejected with `GLUE_INCOMPATIBLE_INPUT_SIZE`.

### One complete expert runs ahead of time

`composite_expert_full.spec` is a **whole DeepSeek-V4.1 MoE expert** -- 32 nodes,
matching the count extracted from `hpu_dsv41_expert_n256_pt2.cpp` -- covering
both packed-fp4 weight matrices, the SwiGLU, the routing multiply and the
expert accumulation:

```
k128_dequant -> batch_gemm -> reshape -> slice(gate)/slice(up)
  -> cast -> clamp -> silu -> mult -> mult(router) -> cast
  -> reshape -> bf16_identity -> reshape          (the W2 boundary)
  -> k128_dequant -> batch_gemm -> reshape -> cast
  -> 5x (slice, add)                               (accumulate over experts)
```

It compiles in 180 ms to a 117129-byte recipe and runs in 2.520 ms, and
sglang's runner loads it, allocates it and reads all 32 tensors back. From
packed weights to the routed, accumulated activation -- the first complete
unit of the model to run ahead of time.

The bug that cost this round is worth stating because it is the third of its
kind. `slice()` sets `params.ends[0] = width` and *then* `params.ends[axis] =
end`, so when `axis == 0` the second assignment overwrites the first and
`ends[0]` is the slice's end, not the tensor's width. Generating the params
from the field meanings rather than from the assignment order produced a gate
slice that simply did not create -- `synNodeCreateWithId` invalid argument,
which names neither the node nor the field.

### The fp4 path is declarable, with one gap

The open risk -- that fp4 weights would need quantization metadata the
declaration could not express -- is settled: they do not, because the model
dequantizes explicitly. Weights arrive as `i16` with `bf16` scales and a custom
kernel makes `bf16` for a normal `gemm`. See `NOTES_ARCHIVE.md`.

The one real gap: the sources name about 48 `*_mxfp4_*` GUIDs and the library
publishes 29. The `column` family is referenced and absent, so composites using
it cannot be declared against this build. Others can, and the probe proves it
by naming a shape error rather than a missing node.

### The complete MLA decode attention path compiles

`composite_mla_full.spec` is the whole bf16 MLA decode path from
`hpu_dsv41_mla_mme_pt2.cpp` -- five nodes including both `gemm`s:

```
mla_shared_kv -> gemm -> mla_exp_bf16 -> gemm -> mla_normalize_bf16
```

It compiles in 31 ms to a 26000-byte recipe that sglang's runner loads and
launches. This is the attention core of the model, ahead of time.

The one thing that had to be worked around: `ReshapeHelper`, which the operator
uses to view `syn_in(0)` as `{heads,512}`, exists only as a symbol in the
compiled `libhabana_pytorch_plugin.so` -- there is no header for it. It does not
compute anything, though; it reinterprets a tensor's geometry, and `syn_in(0)`
is an input this declaration owns, so `q` is simply declared with the shape the
`gemm` needs. If that ever proves wrong, the failure will be in the first `gemm`
and easy to localise.

Getting the two `gemm`s right meant reading their flags rather than guessing:
`synGEMMParams{transpose_a, transpose_b}`. The first is `{false,true}`, so its
second operand is `[K,N]`; the second is `{false,false}`, so its second operand
is `[N,K]`. Both take `kv0`, in opposite orders.

### The attention core's kernels compile as a chain

`composite_mla_nodes.spec` declares the three custom kernels of the
bf16 MLA decode path -- the sequence in `hpu_dsv41_mla_mme_pt2.cpp`'s bf16
branch -- and they compile as a chained graph into a 19274-byte recipe that
sglang's runner then launches:

| kernel | shape | result |
| --- | --- | --- |
| `mla_shared_kv_gaudi2` | 6 in, 2 out, 3 int params | `GLUE_SUCCESS`, elf 12496 |
| `mla_exp_bf16_gaudi2` | 4 in, 2 out | `GLUE_SUCCESS`, elf 34568 |
| `mla_normalize_bf16_gaudi2` | 2 in, 1 out | `GLUE_SUCCESS`, elf 10668 |

The `gemm` built-ins that sit between them are not declared here: they take
their operands from the chain, so they belong in the full assembly rather than
in a node-by-node check.

**One silent trap, now written into the spec's header.** The spec's shapes are
torch order and the generator reverses them; the glue's checks are in Synapse
order, so `maxSizes[0] == width` has to be written `width` *last*. Written the
other way round a rank-2 tensor simply arrives transposed and the compile fails
with nothing said -- which cost most of a round, after a `declare_node` run of
the same node had already succeeded and made the single node look proven.

### First real composite: two of three nodes valid

`composite_q_projection_rope.spec` declares
`custom_deepseek_v41_q_norm_projection_rope_gaudi2` -- the fused-norm decode
path, three nodes: `qnorm_quant -> gemm -> q_scale_rope`.

Both custom nodes pass `glue_probe` with `GLUE_SUCCESS`. The `gemm` between them
is what fails, and `ARCHIVE.md` records what it needs and one wrong
turn taken while finding out.

### The assembly chain is complete

```
spec.txt --emit_graph_declaration.py--> graph.json
         --json_tests playback --compilation-mode graph--> recipe
         --aot_recipe.RecipeRunner (in sglang)--> launch
```

Every link is verified. `example_two_node.spec` is the smallest graph that is
more than one node -- `out = (a + b) + c` as two `add_f32` nodes -- and it
compiles to a recipe in 71 ms which sglang's runner then loads and launches.

The generator exists because the JSON declaration format is tedious and easy to
get wrong: `strides` are `ndims + 1` byte values, `max_shape` and `min_shape`
are separate fields, and dimensions are reversed relative to torch. The spec
format is written the way torch reports shapes and the reversal happens on the
way out.

So declaring a composite operator is now: write its tensor shapes and its node
sequence from `graph_composition.txt`, generate, compile, and iterate with
`glue_probe` when a node is rejected.

### The composition is written down too

The composite operators are not kernels, and that took a round to find. In
`csrc/deepseek_v4/pytorch/`, `custom_deepseek_v41_mla_mme_gaudi2` and its
siblings each **build a graph** out of primitives with
`BuildNode(this, graph, {guid, inputs, outputs})`. The MLA decode path, for
instance, is

```
mla_shared_kv -> mla_gather -> gemm -> mla_exp_bf16 / mla_softmax
              -> gemm -> mla_normalize_bf16 / cast_f32_to_bf16
```

`graph_composition.txt` extracts all of it: **56 operator sources, 23 composing
a graph, 150 nodes, 59 distinct GUIDs**, with the node sequence per operator.
That is the model's graph, written down by the vendor, and it settles the last
open risk in this file.

Two things it changes:

* **150 nodes, not ~320.** The earlier estimate assumed a layer of opaque
  kernels; it is a smaller graph of smaller pieces.
* **The built-in vocabulary is no longer unenumerable.** The 59 GUIDs the model
  uses are all named, built-ins included -- `batch_gemm` (25 uses), `gemm` (12),
  `slice`, `mult_fwd_f32`, `broadcast`, `add_fwd_f32`, `clamp_pt_fwd_f32`,
  `concat`, `cast_f32_to_bf16` -- so "a node using one has to be written against
  a name learned from a sample" no longer applies to the nodes that matter.

### The authoritative spec is now transcribed

`kernel_contracts.txt` holds all 72 kernels' constraints, extracted from the
glue by `extract_kernel_contracts.py`: tensor counts, dtypes, extents, the
required `nodeParamsSize`, and the scalar values each glue function compares.
It is generated, so it can be refreshed when the kernels change, and it is what
a declaration should be written against.

### Where it came from

`~/src/1Cat-vLLM-Gaudi/csrc/deepseek_v4/host/<kernel>.cpp` implements
`GetGcDefinitions` for every custom kernel, and it validates and reports
everything a declaration needs: input and output tensor counts, each tensor's
dtype, rank and extents, the required `nodeParamsSize`, the scalar values it
checks, the index space, and the access patterns. Reading it is how both
failures above were found, and it is what turns declaring the remaining nodes
from guesswork into transcription.

## What the first probe found

`declare_node.cpp` declares one node of any GUID and shapes and compiles it,
validated against `add_f32` (compiles) to be sure the tool itself is sound.
Pointed at `custom_deepseek_v41_kv_norm_rope_bf16_gaudi2` with the shapes a real
decode step gives it -- `op_shapes_decode.txt`, captured with
`SGLANG_HPU_DSV4_LOG_OP_SHAPES=1` -- the node is created and the compile fails
with the generic `synStatus 26`.

The GUID is not the problem: our kernel library publishes it, as one of 138
`custom_deepseek_v41_*` names out of 3431. So the failure is either the scalar
params struct the kernel's glue expects (this passed four bytes for `eps`) or
the graph compiler not consulting that library for custom GUIDs at all. The two
are not distinguishable from outside, and telling them apart is the next thing
to do -- the glue interface exposes `GetShapeInference` and
`InstantiateTpcKernel` per GUID, which would answer it directly.

## What is still missing

1. **The per-layer node list, with GUID and params for each.** This is the real
   work, and it is a translation of `models/deepseek_v4.py` and the
   `hardware_backend/hpu` layer code into graph nodes. The custom kernels'
   parameter layouts are the custom-op signatures the tree already calls, which
   is the good news; the built-ins are the uncertain part.
2. **A step-level recipe.** The bridge's recipe cache holds per-op and
   per-region graphs, not a decode step: a step is ~52 regions plus eager ops
   between them. Those recipes are useful for exercising the runner but they are
   not the model.
3. **The decode-runner seam in sglang** — `model_runner` selecting an AOT
   runner in place of `compiled_step_loop`.
4. **A static, tensor-only per-step batch.** A recipe has fixed I/O, so the KV
   cache, attention metadata and sampled-output buffers must be stable across
   steps. This is the same prerequisite the lazy-mode graph replay needed, and
   it is a change in `forward_batch_info` / the model runner, not in the graph.
5. **Glue for the sparse-attention extension.** That `.so` carries the
   `custom_deepseek_v4_sparse_attn` GUID string but exports none of the glue
   entry points. It may be covered by the kernels library; if not, it needs its
   own.

## Order I would do it in

1. **The seam and the static batch** (items 3 and 4). Ordinary work, unblocks
   everything, and testable today against recipes that already exist.
2. **One layer, declared.** Pick a single decoder layer, declare it, compile it,
   and compare its output against the eager path on the same inputs. That is the
   first real correctness question and it answers the built-in-vocabulary risk
   on a small scale.
3. **All forty layers, then the embedding and the LM head.**
4. **Ship the recipe**: compile once, serialize, and have serving load it.

The estimate that matters is step 2. If a single layer declares and matches, the
rest is repetition; if the built-ins turn out to be undocumented beyond what the
samples show, that is where the cost lands.
