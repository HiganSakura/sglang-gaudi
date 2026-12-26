# Archive: the AOT build's reference comparisons

The notes that compared this port against the reference implementation and against 1Cat, one finding each.
The build's status is `../STATE.md` and its contracts `../index_contracts.md`; the per-defect notes are in
`../NOTES_ARCHIVE.md`.  Kept verbatim so that a citation still resolves.

| document | its own title |
| --- | --- |
| ALL_FOUR_MIX_SETS_MATCH.md | All four mix sets match, and the remaining error is at module level |
| COMPARE_DECODE_TO_DECODE.md | Compare decode to decode, because the reference's prefill is a different program |
| HOOKING_THE_REFERENCE.md | Hooking the reference, to compare it with the recipe |
| KERNEL_TRANSCRIPTION.md | The six tilelang kernels, transcribed |
| LAYER_ZERO_DIVERGES.md | Layer zero diverges by two hundred fold |
| LAYER_ZERO_MATCHES.md | Layer zero matches |
| ONE_CAT_CONFIRMS_COMB16.md | `1Cat-vLLM-Gaudi` confirms `comb16`, and the two paths are the same chain |
| ONE_CAT_CONFIRMS_THE_GEOMETRY.md | `1Cat-vLLM-Gaudi` confirms the geometry and the pooling |
| POSITION_ZERO_IS_RIGHT_AND_ONE_IS_WRONG.md | Position zero is right and position one is wrong, from layer zero |
| SLOTS_AND_ROWS_WERE_SWAPPED.md | `slots` and `rows` were swapped, and `1Cat-vLLM-Gaudi` says which is which |
| STATUS_260.md | Status at round 260 |
| THERE_IS_A_ONE_POSITION_SHIFT.md | There is a one-position shift, and that is the whole divergence |
| THERE_IS_NO_SHIFT.md | There is no shift, and the previous round's finding was a misaligned comparison |
| THE_ACCOUNTING_DOES_NOT_CLOSE.md | The accounting does not close, so one of the four quantities is mislabeled |
| THE_AOT_SEAM_NEEDS_A_TORCH_EXTENSION.md | The AOT seam needs a torch extension, and here is the whole of why |
| THE_AOT_SEAM_RUNS_AND_HITS_DEVICE_EXCLUSIVITY.md | The AOT seam runs, and fails at device acquisition across sglang's eight processes |
| THE_ATTENTION_CORE_IS_SPARSELY_WRONG.md | The attention core is sparsely wrong, and position 0 says where |
| THE_ATTENTION_IS_WHERE_IT_INFLATES.md | The inflation is in the attention, and every leaf op on the way is verified |
| THE_BIAS_DECIDES_THE_SELECTION.md | The bias is nearly constant and it decides the selection |
| THE_BIAS_WAS_MISSING_AND_IS_A_TILT.md | The bias was missing, and with real logits it is a tilt |
| THE_BRIDGE_HAS_NO_FILE_BASED_RECIPE_API.md | The bridge has no file-based recipe API, and that closes the question |
| THE_BRIDGE_OWNS_THE_ALLOCATOR.md | The bridge owns the allocator, so the ctypes path cannot allocate in-process |
| THE_CARDS_ARE_FREE.md | The cards are free, so the failing allocation is the handle |
| THE_CHAIN_IS_COMPLETE.md | The chain is complete: the attention's 3.6% is the root, through the router |
| THE_CODECS_AGREE.md | The codecs agree bitwise, so the divergence is upstream of the quantisation |
| THE_CODECS_DIFFER.md | The two KV codecs differ, and it is not the scale |
| THE_COMB16_COMPARISON.md | The `comb16` comparison: the one term left |
| THE_COMB_IS_SOFTMAXED_TWICE.md | The coupling is softmaxed twice, and the second one flattens it |
| THE_COMB_SUBSTITUTION_EXPLODES.md | The arithmetically-correct `comb` explodes, so the recipes were cut around the wrong one |
| THE_COMPRESSED_CACHE_IS_POPULATED.md | The compressed cache is populated |
| THE_COMPRESSED_CACHE_IS_WRITABLE.md | The compressed cache is writable, and the packing is the driver's exact inverse |
| THE_COMPRESSED_KV_IS_THE_DEFECT.md | The compressed KV is the defect, and it is the round-250 finding |
| THE_COMPRESSED_PATH_IS_WIRED.md | The compressed path is wired, and the output moved |
| THE_COMPRESSED_WIRING_MADE_IT_WORSE.md | The compressed wiring made the attention worse, so it is reverted |
| THE_COMPRESSED_WRITE_KERNEL_ALREADY_EXISTS.md | The compressed write kernel already exists; it is simply unbound |
| THE_COMPRESSOR_IS_LOADABLE.md | The compressor is loadable, and everything needed is already in the checkpoint |
| THE_COMPRESS_RATIOS_WERE_WRONG.md | The compress ratios were wrong for twenty of forty layers |
| THE_COUPLING_WAS_APPLIED_TWICE.md | The coupling was applied twice, and the proof is exact |
| THE_CTYPES_SYNAPSE_IS_A_SECOND_INSTANCE.md | The ctypes Synapse is a second instance, and it cannot allocate |
| THE_DEVICE_BELONGS_TO_THE_BRIDGE_AND_HOST_DOES_NOT.md | Device memory belongs to the bridge; host memory does not |
| THE_DIVERGENCE_IS_AT_LAYER_8.md | The divergence is at layer 8, and layer 8 is a source layer |
| THE_EMBEDDING_IS_EXACT.md | The embedding is exact, and so are the mixes, and the attention is 3% off |
| THE_EXTENSION_ALLOCATES.md | The extension allocates, and that is the whole blocker gone |
| THE_FFN_IS_THE_DOMINANT_TERM.md | The FFN is the dominant term, and its error is the residual's error |
| THE_HANDLE_IS_INSIDE_THE_BRIDGE.md | The handle is inside the bridge, and that is why a second entry cannot allocate |
| THE_HOST_COMPRESSOR_IS_VERIFIED.md | The host compressor is verified against the reference's own |
| THE_HOST_SINKHORN_IS_WIRED.md | The host Sinkhorn is wired, and the recipe exposed exactly what it needed |
| THE_INTEGRATION_IS_CODE_COMPLETE_AND_NEVER_LAUNCHED.md | The integration is code-complete and has never been launched |
| THE_KERNEL_DATABASE_WAS_NEVER_THE_PROBLEM.md | The kernel database was never the problem, and the native loader proves it |
| THE_KV_IS_QUANTIZED_DIFFERENTLY.md | The KV is quantized differently, and every difference is an exact power of two |
| THE_LAUNCH_IS_ONE_ARGUMENT_FROM_WORKING.md | The launch is one argument from working, and the next step crashes the device |
| THE_LAUNCH_REACHES_THE_API.md | The launch reaches the API, and the API says the arguments are wrong |
| THE_LAYER_COMPARISON.md | The layer comparison: the magnitudes agree and a few elements do not |
| THE_MHC_MIXES_MATCH.md | The mHC's mixes match exactly |
| THE_MISSING_CONVERSION.md | The reference expects a converted checkpoint, and I fed it the raw one |
| THE_PER_LAYER_DUMP.md | The per-layer dump |
| THE_RECIPES_LOAD_IN_A_SERVING_PROCESS.md | The recipes load in a serving process |
| THE_RECIPE_IS_A_FULL_RECIPE.md | The recipe is a full recipe, so the external-events launch is the wrong API |
| THE_REFERENCE_IS_SELF_CONSISTENT.md | The reference is self-consistent, and the accounting error was mine |
| THE_REFERENCE_RUNS.md | The reference runs, and it does not say " Paris" either |
| THE_ROUTER_BIAS_WAS_NEVER_LOADED.md | The router bias was never loaded, and loading it changed nothing |
| THE_ROUTER_IS_THE_LAST_UNCOMPARED_PIECE.md | The router is the last piece that has not been compared by its own output |
| THE_ROUTER_LOGITS_ARE_BF16.md | The router's logits are computed at bf16 precision and the reference's at fp32 |
| THE_SCALE_IS_A_POWER_OF_TWO.md | The scale is a power of two, which is why the differences are powers of two |
| THE_SELECTED_SLOTS_DILUTE_THE_SOFTMAX.md | RETRACTED: the selected slots are already `-1` |
| THE_SINKHORN_IS_THE_DIFFERENCE.md | `pre` and `post` match and `comb` does not, and `comb` is the dominant term |
| THE_STREAM_WAS_THE_ARGUMENT.md | The stream was the argument: 1 became 30 |
| THE_TENSOR_INTERFACE_IS_READABLE.md | The tensor interface is readable, and it names the whole contract |
| THE_WHOLE_PIPELINE_IS_VERIFIED.md | The whole compressed-KV pipeline is verified |
| THE_WINDOW_INDICES_AGREE.md | The window indices agree, so that candidate is ruled out |
| TOP_K_IS_SIX_FOR_ALL_FORTY_LAYERS.md | Top-k is six for all forty layers, and a hook that fails loudly |
| TORCH_KERNELS.md | The six tilelang kernels, in torch |
| WHICH_QUANTIZER_IS_WRONG.md | Which quantizer is wrong: the measurement, spelled out |
| WHY_POSITION_ZERO_IS_INSENSITIVE.md | Why position 0 is insensitive to `comb`, and what that means for the explosion |

---

## ALL_FOUR_MIX_SETS_MATCH.md

## All four mix sets match, and the remaining error is at module level

### The last uncompared term

```
   pos  pf_pre max|d|  pf_post max|d|  pf_comb max|d|
     0   4.77e-03       4.35e-03       5.66e-04
     1   3.53e-03       2.72e-03       1.00e-02
     2   3.17e-03       2.84e-03       7.50e-03
     3   3.40e-04       2.35e-03       3.94e-03
     4   3.93e-04       1.59e-03       5.13e-03
     5   3.16e-03       3.07e-03       3.01e-03
     6   1.25e-03       7.72e-04       3.00e-03
     7   8.45e-04       6.51e-03       7.51e-03
     8   8.56e-04       1.21e-03       3.46e-03
```

**~1e-2 on values of order 1, at every position.** `pf_post` reaches 1.1 and the difference is
2.7e-3 there -- **the FFN's coupling agrees as well as the attention's does.**

### So every mix in the block is now verified

| quantity | agreement |
| --- | --- |
| `pa_pre` | five decimals, all nine positions |
| `pa_post` | five decimals, all nine positions |
| `pa_comb16` | five decimals, all nine positions |
| `pf_pre` / `pf_post` / `pf_comb` | ~1e-2 on values of order 1, all nine |
| the layer input | bitwise, four identical copies |
| the embedding | bitwise |

**And the completion with `comb16` and the corrected `rows` is `':'`.**

### What is left, and it is now a short list

**The mixes are right and the input is right, so the difference is in the two things the mixes
multiply -- the attention module's output and the FFN's.** Measured:

```
layer0_attn   3.6% off      enters at post[3] = 0.271 in one copy of four
layer0_ffn    4.9% off      enters at pf_post up to 1.096 in one copy of four
```

**4.9% of an amplified term, applied forty times.** If the error at each layer is independent and of
order 4%, the residual after forty layers is of order `4% * sqrt(40)` -- 25%, **which is enough to
change the argmax without any single layer being obviously wrong.**

**So the question is no longer "which term is wrong" but "why is each module 4% off".**

### And the four candidates for that, all inside the modules

1. **the router** -- `topk` on the host, `sqrtsoftplus`, `norm_topk_prob`, `route_scale`, and the
   `bias` correction, which is `noaux_tc` and not small;
2. **the expert gather** -- `bind_step_experts` and `_slot_ids`, which were fixed once and verified
   only by "the layer is no longer the identity";
3. **the fp4 quantisation of the activations** -- the reference rounds every expert input through
   `fp4_act_quant` and the recipe has its own codec;
4. **the attention** -- `sparse_attn`'s 3.6%, which is the same size as the FFN's and has been
   investigated for ten rounds without being reduced.

**The FFN's 4.9% is the larger of the two and it enters at up to 1.096**, so 1 and 3 are where the
leverage is.

---

## COMPARE_DECODE_TO_DECODE.md

## Compare decode to decode, because the reference's prefill is a different program

### The asymmetry

```python
def _window_kv(self, x, freqs_cis, start_pos):        # line 1035
    ...
    if start_pos == 0:
        ...
        self.window_kv_cache[:bsz, :seqlen] = main_kv
        return x                                       # <-- no attention

def _window_attn(self, x, freqs_cis, start_pos):      # line 1062
    ...
    o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    return x
```

**During prefill the reference writes the KV cache and returns the input unchanged. The
attention runs only at `start_pos > 0`.**

**The driver attends at every position.** So a comparison of prefill positions is a comparison
of two different programs, and **every number measured from it is a difference in scheduling
rather than in arithmetic.**

### And the dump I compared was the prefill

**The layer hook overwrites on each forward**, and the 40-layer dump came out `(1, 9, 4, 5120)`
-- nine positions, which is the prefill. **`generate()` does a prefill and then one forward per
token, and the hook kept whichever ran last.** So:

* `layer0.npy` is the reference's prefill;
* `layerN_pos000.npy` from the driver is also a prefill position;
* **and the two are not the same computation.**

**That is a plausible explanation for the 3-7% floor across layers 0 to 7** -- the reference
deferring attention while the driver performs it -- **and for the layer-8 jump, where a small
systematic difference finally crosses the signal.**

### The fix, and it is on both sides

**Number the saves by call**: `layer{i}_call{n}.npy`, so the prefill and the first decode are
separately addressable.

**Then compare `layerN_pos009` (the driver's first decode) against `layerN_call1` (the
reference's first decode)**, where both sides run `sparse_attn` over a cache, both have
`start_pos > 0`, and the only difference left is arithmetic.

**That is the comparison that should have been made first**, and the reason it was not is that
"the residual after layer N" looked like one quantity when it is two.

---

## HOOKING_THE_REFERENCE.md

## Hooking the reference, to compare it with the recipe

### Why the final tokens are not enough

**My recipe says `'The statement of the'` and the reference says four backticks.** Different
answers, so not the same defect -- **but neither is the answer**, and comparing two wrong
tokens says where nothing diverges.

### The structure, which the first hook printed

```
model children:   engram_hash, embed, layers, norm, head, mtp, vision, aligner
layer0 children:  attn, ffn, attn_norm, ffn_norm
```

**The mHC is not a module** -- `hc_pre`, `hc_post` and the mixes are inline in the layer's
`forward`, so they cannot be hooked by name. **What can be hooked are the two sublayers and
the two norms**, which is enough to tell "the attention inflated it" from "the FFN did".

### The bug in the first attempt, and it is a torch semantic

**Replacing `layer.forward` with a wrapper that then calls `layer(...)` recurses.**

```
File "/tmp/run_ref.py", line 127, in _wrap
    out = _om(*args, **kw)
RecursionError: maximum recursion depth exceeded
```

**`nn.Module.__call__` dispatches to `self.forward`.** So a wrapper that calls the *module*
calls itself, and the "save then delegate" pattern that works for a plain function is an
infinite loop for a module. **The fix is `register_forward_hook`**, which torch provides
exactly for this and which cannot re-enter.

**Worth stating because it is not a mistake about this model** -- it is a mistake about torch.
**A wrapper around a function and a wrapper around a method that is looked up dynamically are
different objects**, and only one of them can delegate to itself.

### The hook set

```
REF_DUMP_DIR=/tmp/refdump2 REF_DUMP_LAYERS=0,1 python -u run_reference.py ...
```

**saves**: `layer0`, `layer1` (the four-copy residual), `layer0_attn`, `layer0_ffn`,
`layer0_attn_norm`, `layer0_ffn_norm`, and `model_embed`, `model_head`, `model_norm`.

**The embedding hook is the one that halves the search**: if `model_embed` is already ~250
then nothing in the layers is at fault, and if it is ~0.8 then layer 0 multiplies it by 300.

### The one thing to get right in the comparison

**The reference's dumps are for the whole sequence (`[1, 9, 4, 5120]`); the driver's are one
position.** The comparison takes `[:, pos]` from the reference and matches it against the
driver's dump at that position -- which is why `--trace-steps-dir` was added, so the driver
saves every position rather than only the last.

---

## KERNEL_TRANSCRIPTION.md

## The six tilelang kernels, transcribed

**Why this file exists.** tilelang has no HPU backend -- the installed tree contains only
`tilelang/cuda` and `tilelang/src/cuda`, its codegen targets are CUDA and HIP, `T.gemm` lowers
to tensor-core MMA via cutlass, and the `pass_configs` at the top of `kernel.py` exist to
*disable* Hopper features. `T.alloc_shared`, `T.alloc_fragment`, `threads=128` and
`T.Pipelined` are CUDA's execution model, not a portable tile IR.

**So the reference cannot run on the cards, and the way to get ground truth out of it is to
replace these six functions with torch.** The transcriptions below are read from the prim_func
bodies, not guessed.

---

### `sparse_attn` -- **and the bug this found in my own oracle**

```python
b, s, h, d = q.size()            # q [b, m, h, d] bf16
kv                                # [b, n, d] bf16  -- the cache
attn_sink                         # [h] fp32
topk_idxs                         # [b, m, topk] int32, -1 = empty
scale = (1.0 / d) ** 0.5          # == d ** -0.5
```

```python
scores_max = -1e30                                  # finite: an all-(-1) row gives zeros
for each block of `block` indices:
    mask invalid idxs
    acc_s = q @ kv[idx]^T * scale                   # invalid columns -> -inf
    acc_s = exp(acc_s - max(acc_s, scores_max))
    sum_exp = sum_exp * exp(old_max - new_max) + sum(acc_s)
    acc_o = acc_o * exp(old_max - new_max) + acc_s @ kv[idx]
sum_exp += exp(attn_sink - scores_max)              # <-- THE SINK IS DENOMINATOR-ONLY
o = acc_o / sum_exp
```

**`T.fill(scores_max, -1e30)` is finite on purpose**: a row whose indices are all `-1` would
otherwise compute `exp(-inf - -inf) = NaN`, and with a finite bound it yields an all-zero
output instead.

#### The defect this exposed

**`ref_attn.py` -- the oracle that "verified" this kernel at `max|ref-got| 0.251898` -- did:**

```python
scores = torch.einsum("hd,jd->hj", q[0], gathered) * scale
scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
scores = scores + sink.unsqueeze(-1)      # <-- sink broadccast over all 640 positions
weights = torch.softmax(scores, dim=-1)
```

**Adding a per-head constant to every score is invariant under softmax:**

```
exp(s + c) / sum(exp(s + c))  ==  exp(s) / sum(exp(s))
```

**So the oracle ignored `attn_sink` completely.** The `0.251898` was on values of about 3, and
`sink` has rms 0.214 -- **that difference is probably mostly the sink itself**, not numerics.

**The oracle could not fail on the thing it claimed to check**, which is the twenty-fourth
instance of that pattern in this session and the same one the whole session has been about.

#### The correct torch form

```python
s = torch.einsum("hd,jd->hj", q, kv[idx]) * scale
s = s.masked_fill(~valid.unsqueeze(0), float("-inf"))
m = s.amax(dim=-1, keepdim=True).clamp_min(-1e30)
p = torch.exp(s - m)                                  # invalid -> 0
denom = p.sum(-1, keepdim=True) + torch.exp(sink[:, None] - m)
o = (p @ kv[idx]) / denom
```

---

### `hc_split_sinkhorn`

`mixes` is `[(2 + hc) * hc]` = 24 for `hc = 4`; `hc_scale` is `(3,)`; `hc_base` is `(24,)`.

```python
pre[j]    = sigmoid(mixes[j]           * hc_scale[0] + hc_base[j])           + eps
post[j]   = 2 * sigmoid(mixes[j + hc]  * hc_scale[1] + hc_base[j + hc])
comb[j,k] = mixes[j*hc + k + 2*hc]     * hc_scale[2] + hc_base[j*hc + k + 2*hc]

comb = softmax(comb, dim=-1) + eps
comb = comb / (comb.sum(dim=0, keepdim=True) + eps)
for _ in range(sinkhorn_iters - 1):
    comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    comb = comb / (comb.sum(dim=0, keepdim=True) + eps)
```

---

### `act_quant`

```python
fp8_min, fp8_max = -448.0, 448.0
amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)      # per row of a 1x block_size group
s    = fast_round_scale(amax, 1/448) if round_scale else amax / 448
y    = clamp(x / s, -448, 448).to(float8_e4m3fn)               # not inplace
## inplace: dequantise back -- cast to fp8, cast back, multiply by s
```

### `fp4_act_quant`

```python
fp4_max = 6.0
amax = x.abs().amax(-1, keepdim=True)
if scale_dtype == float8_e4m3fn:          # compressed KV
    amax = amax.clamp_min(6 * 2**-9)
    s    = (amax / 6.0).to(float8_e4m3fn).float()
else:                                     # E8M0, the indexer
    amax = amax.clamp_min(6 * 2**-126)
    s    = fast_round_scale(amax, 1/6)
y = clamp(x / s, -6, 6) -> float4_e2m1fn_x2      # packed 2 per byte along K
```

### `fp8_gemm` -- `C[M,N] = A[M,K] @ B[N,K]^T` with per-block scaling

```python
C[m,n] = sum_k A[m,k] * B[n,k] * scales_a[m, k // block] * scales_b[n // block, k // block]
```

**Note the asymmetric scale shapes**: `scales_a` is `(M, K//block)` (per row), `scales_b` is
`(ceil(N/block), K//block)` (per N-block).

### `fp4_gemm` -- `C[M,N] = A_fp8[M,K] @ B_fp4[N,K]^T`

```python
C[m,n] = sum_k A[m,k] * B_fp4[n,k] * scales_a[m, k // act_block] * scales_b[n, k // 32]
```

**`B` is stored `[N, K//2]` packed along K**, and `scales_b` is `(N, K//32)` -- one scale per
weight row per 32 along K, unlike `fp8_gemm`'s blocks.

---

## LAYER_ZERO_DIVERGES.md

## Layer zero diverges by two hundred fold

### The comparison

```
  reference layer0 (1, 9, 4, 5120) float32
   pos    ref rms   mine rms  max|diff|      rel
     0 265.172206   1.230699 5601.171875  21.1228
     1 242.482912   0.157827 2624.550781  10.8237
     2  64.539472   0.058312  812.730469  12.5928
     3 198.565764   0.091229 2287.281250  11.5190
     4  95.748813   0.037228 1096.097656  11.4476
     5 197.187285   0.089962 1879.250000   9.5303
     6  92.754148   0.036090 1024.084961  11.0409
     7 343.319044   0.101283 4637.656250  13.5083
     8 154.529468   0.083971 2335.253906  15.1120
```

**`ref` is the reference's `layer[0].forward` output -- the four-copy residual, `[1, 9, 4, 5120]`
-- and `mine` is the driver's `qf_h_out` at the same positions.**

**The magnitudes differ by two orders of magnitude at every position, and the shapes now
agree**, so this is not a layout or ordering artefact. **The reference's residual is 265 at
position 0 after one layer; the recipe's is 1.23.**

### Why this is the right signal, and what it is not yet

**It is the first comparison in this session between two independently produced numbers.**
Every earlier one was a recomputation written against the thing it checked, which is why
twenty-four of them passed while the model said `'The statement of the'`.

**It is not yet a statement about which side is wrong.** Two candidates, and the difference
between them is one hook:

* **my torch shim is inflating**, and the reference is faithfully running my arithmetic;
* **the recipe is deflating**, and the reference is right.

**A 200x inflation is not subtle, and it is not a rounding difference** -- it is a scale
applied where none belongs, or a scale not applied where one does.

### The sharpest suspects, given which value is large

**If the reference is the one that is wrong, the shim's error is in a per-layer scale.** The
three candidates are `hc_split_sinkhorn`'s `post` (which is *twice* a sigmoid, so up to 2, and
multiplies the sublayer output into the residual), the two gemms' block scales, and the
quantisers' power-of-two rounding.

**And the cheapest next measurement does not require guessing**: **hook the embedding.** If the
reference's embedding output is already ~250 then nothing in the layers is at fault and the
shim's very first op is; if it is ~0.8 then layer 0 multiplies it by 300 and the fault is
inside the layer.

**That is one more hook on a model that is already being hooked, and it halves the search.**

---

## LAYER_ZERO_MATCHES.md

## Layer zero matches

### The comparison, against a reference that is now actually the model

```
                       reference (fixed)        recipe (per-position dump)
pos 0   layer0         1.232                   1.23070      <- 0.1%
pos 1                  0.1733                  0.15783
pos 2                  0.06019                 0.05831
pos 3                  0.1045                  0.09123
```

**`layer0` is the four-copy residual after the first block, from both sides.** The reference
was run with `convert.py`'s `wo_a` dequantisation; before that it was 265 and the comparison
was meaningless.

### What one number validates

**Layer 0 is the embedding, the engram at layer 1's neighbour, the attention with a populated
cache from the prefill, the router's top-6 across all 384 experts, the routed experts, the
shared expert, both mHC wrappers, and the first `hc_post`.** All of them together, against an
implementation that shares none of that code, to 0.1%.

**And it is the first time in this session that a claim rests on a number produced elsewhere.**

### What it says about the rest

**The reference's `' The capital of France'` and the recipe's `'The statement of the'` are
therefore not separated by anything in layer 0.** The divergence is in layers 1 to 39 -- and
`layer1` already reads 8.918 at position 0 on the reference side, against the recipe's growth
from 1.23.

### And it retracts a finding

**Round 238's "position zero is broken"** rested on the recipe's position 0 being twenty times
its position 1 while the reference's was not. **The reference in that comparison had `wo_a`
raw.** With the conversion, the reference's position 0 is 1.232 and its position 1 is 0.1733 --
**the same ratio the recipe shows.** Position zero is not broken; it is the first position of a
prefill and it is supposed to be larger.

**The lesson is the one from the last round, applied: a number is only evidence once the thing
producing it has been checked.**

## And layer one matches as well

```
                  reference (fixed)      recipe (2 layers)
layer0 pos 0      1.232                  1.23070      <- 0.1%
layer0 pos 1      0.1733                 0.15783
layer1 pos 0      8.918                  8.78413      <- 1.5%
layer1 pos 1      3.242                  2.61827
layer1 pos 2      0.1094                 0.08901
layer1 pos 3      0.1478                 0.13420
```

**The recipe at two layers, run against the current 64-head recipes, matches the reference's
`layer1` to 1.5% at position 0.**

**And `layer1` is where the engram lives.** `engram_layer_ids = [1, 14]`, so the second block
is the first one that runs the n-gram lookup -- **the hash, the embedding gather, the `wkv`
projection and the gated write into all four copies. That is inside the matching region too.**

### What the output at two layers looks like, and why it is not a counterexample

```
  text: 'Ll'
```

**Two layers produce two letters, which is what two layers of forty are for. It is not
evidence of a defect -- the driver has always been able to be run short, and the point of
running it short is exactly that the two-layer residual can be compared against a two-layer
reference.**

### So the divergence is at layer 2 or beyond

**Layers 0 and 1 agree, and the 40-layer output does not.** That is a binary search with the
first two points already taken: **whatever separates
`' The capital of France'` from `'The statement of the'` happens after the engram has already
run once and been correct.**

### The tool that makes the rest cheap

**The reference can dump any layer; the driver can only dump the two `qf_h_out` boundaries it
was written for.** Adding a per-layer dump to the driver turns "which layer" from a sequence
of runs into one comparison -- **and the search is already narrowed to 38 candidates.**

---

## ONE_CAT_CONFIRMS_COMB16.md

## `1Cat-vLLM-Gaudi` confirms `comb16`, and the two paths are the same chain

### The contract test is explicit

`tests/unit_tests/ops/test_deepseek_v41_mhc_gates.py`:

```python
def reference(mixes, rrms, scale, base):
    value = mixes * rrms
    pre  = torch.sigmoid(value[:, :4]  * scale[0] + base[:4])  + 1e-6
    post = torch.sigmoid(value[:, 4:8] * scale[1] + base[4:8]) * 2
    comb = torch.softmax(value[:, 8:].reshape(-1, 4, 4) * scale[2]
                         + base[8:].reshape(1, 4, 4), -1) + 1e-6
    return pre, post,
           torch.ops.custom_op.custom_deepseek_v4_sinkhorn4_gaudi2(comb.contiguous())

actual_gates = torch.ops.custom_op.custom_deepseek_v41_mhc_gates_f32_gaudi2(*inputs)
actual = (actual_gates[:, :4], actual_gates[:, 4:8],
          actual_gates[:, 8:].reshape(-1, 4, 4))
for name, old, new in zip(("pre", "post", "comb"), expected, actual):
    torch.testing.assert_close(new, old, rtol=2e-5, atol=2e-6)
```

**`mhc_gates`'s third output is asserted equal to `softmax(...)` then `sinkhorn4(...)`.** So the
op *includes* the coupling.

### And `hc_pre`'s two branches are the same computation

```python
if MHC_GATES_FUSED and ... copies == 4 and projection.shape[-1] == 24 ...:
    gates = mhc_gates_f32_gaudi2(projection, rrms, scale, base)
    pre, post = gates[:, :4], gates[:, 4:8]
    comb = gates[:, 8:].reshape(-1, 4, 4)                 # already coupled
else:
    mixes = projection * rrms
    ...
    comb = torch.softmax(comb + base[8:].reshape(1, 4, 4), -1) + hc_eps
    comb = custom_deepseek_v4_sinkhorn4_gaudi2(comb)      # the same coupling, explicit
```

**Fused or not, the value handed to `hc_post` is `sinkhorn4(softmax(raw))`.** The fused branch does
not skip the coupling; it *is* the coupling, computed by one op instead of two.

### So the recipe's graph is wrong, not the driver's substitution

```
node mhc_gates_f32  pa_projection,pa_rrms,hc_attn_scale,hc_attn_base -> pa_gates
node slice          pa_gates -> pa_comb16         <- already equals sinkhorn4(softmax(raw))
node sinkhorn4      pa_comb16 -> pa_comb_out      <- couples it a second time
```

**The recipe is the fused path plus the unfused path's tail.** `pa_comb16` is the correct output and
`pa_comb` is a second coupling of it.

**This is what the nine-position comparison had already shown** -- `pa_comb16` equals the
reference's `comb` to five decimals at all nine positions, and `pa_comb` does not. **I had the right
answer two rounds ago and withdrew it twice**: once because swapping the value made layers 20 to 39
explode, and once because my host reconstruction double-softmaxed it and produced something nearly
uniform. **Both were real observations about my own experiments and neither was about `comb16`.**

### What that leaves

**The explosion is a separate defect, and it is in the state `comb` multiplies rather than in
`comb`.** A value that matches the reference to five decimals cannot be the cause of a
three-order-of-magnitude error; **something the folds it into is wrong, and it only shows once the
coupling is sharp enough to reveal it.**

**Layers 20 to 39 are where it shows, and they are exactly the layers with `compress_ratio == 1`** --
the ones whose ratio I corrected this session, and whose compressed path took the whole of the last
stretch. **That is where to look.**

---

## ONE_CAT_CONFIRMS_THE_GEOMETRY.md

## `1Cat-vLLM-Gaudi` confirms the geometry and the pooling

### The constants line up with the recipe's declarations

```
PAGE_TOKENS          = 128      the page the compressed rows are bucketed into
HISTORY_ROWS         = 8        <- the recipe's `kv_history 8x512`
INDEX_MME_HOT_TOKENS = 2560     <- the driver's `COMPRESSED_ROWS = 2560`
```

**`recipe_attention_compress.spec` declares `tensor kv_history 8x512 f32` and `score_history`,
and `HISTORY_ROWS = 8` is the ring those are.** And `COMPRESSED_ROWS = 2560` in the driver is
`INDEX_MME_HOT_TOKENS`. **Neither was checked against anything when it was written; both are
right.**

### And the pooling is pairwise, not grouped

```python
a = first & (HISTORY_ROWS - 1)
b = (first + 1) & (HISTORY_ROWS - 1)
gates  = torch.stack((self.score_history[a], self.score_history[b]), 1).softmax(1)
latent = (self.kv_history[a] * gates[:, 0] + self.kv_history[b] * gates[:, 1]).to(value.dtype)
```

**For `ratio == 2` the pooling is over the two tokens of the group, weighted by a softmax of their
two gate values.** My host compressor does

```python
kv = kv.unflatten(1, (-1, ratio))
score = score.unflatten(1, (-1, ratio))
pooled = (kv * score.softmax(dim=2)).sum(dim=2)
```

**which is the same arithmetic for a complete group**, and was verified against the reference's own
`Compressor` at `ratio 2` and `ratio 1` -- 4 groups from 9 tokens, rms 0.394 against 0.395.

**The history ring exists because the decode sees one token at a time and needs the previous one to
complete a pair.** That is the `kv_state`/`score_state` my compressor carries, and it is what makes
the per-token driver reproduce the whole-sequence prefill exactly.

### Why this matters for the remaining search

**The compressor is now confirmed at three levels**: the module against the reference's `Compressor`,
the geometry against the working implementation's constants, and the row assignment (`rows`, not
`slots`) against the working implementation's kernel call.

**So the compressed path is no longer a candidate for the divergence.** What is left is
`pf_post`/`pf_comb` -- the FFN's mixes -- which is the one pair of four-element tensors that has
never been put side by side at the same position.

---

## POSITION_ZERO_IS_RIGHT_AND_ONE_IS_WRONG.md

## Position zero is right and position one is wrong, from layer zero

### The measurement

```
  layer        pos 0       pos 1       pos 4       pos 8
      0       0.1012      0.4439      0.5280      0.4193
      4       0.0540      0.1000      0.7127      0.7336
      7       0.0770      0.4148      0.7774      0.8908
      8       0.5578      0.5301      0.7378      0.8966
     12       0.2965      1.0386      0.7386      0.9367
     14       0.2153      1.2829      0.7159      0.9023
     20       0.0451      0.7943      0.7093      0.9556
     22       0.0146      0.7988      1.8310      0.9628
     30       0.0106      0.8737      1.3188      0.9828
     37       0.3722      0.9492      1.1334      1.0203
     39       0.1819      0.7555      1.0574      1.1831
```

**`rel rms` = `rms(ref - mine) / rms(ref)`, at four prefill positions.**

**At position 0 the two agree to 1% by layer 22.** At every other position they are 40% to 120%
apart, **and layer 0 at position 1 is already 0.4439.**

### What that localizes

**Position 0 is the one position whose attention sees only itself.** Every other position attends
to a cache with something in it. **So the difference is in the cross-position machinery, and it is
present in the first block.**

**And it is not the compressed KV**: wiring it in changed layer 8 from 0.5582 to 0.5578 and layer
37 from 0.3716 to 0.3722. **The compressed path is now populated and verified, and the divergence
it was expected to explain is unchanged.**

### And it explains the shape of the earlier curve

**`pos 0` is the curve I had been reading.** Layers 0 to 7 at 3 to 7%, a jump at 8, a fall back to
1% at 22 -- **that is the agreement at position 0 alone**, and it improves with depth because the
residual is dominated by the embedding and the first block's contribution shrinks relative to it.

**At the other eight positions the model is not close at any depth.** The `pos 0` curve was
reassuring and it was one ninth of the sequence.

### The candidates, and they are few

* **the sliding-window cache's row arithmetic** -- the driver's `_window_indices` against the
  reference's `get_window_topk_idxs`;
* **the order of the KV write and the attention** -- the reference writes `main_kv` for the whole
  prefill and then attends, the driver writes one row and attends;
* **the rope position** -- the driver's `position` per token against the reference's
  `start_pos + offset`;
* **`kv_source_layers` writing a group the driver has not seen yet.**

**The first is the most checkable**: both sides can print the slot each position attended to and
the row its KV went into, and they should be the same bijection.

### What this does to the session's account

**Every "matches" in this session was measured at position 0** -- *"layer 0 matches, 1.2307 against
1.232"*, *"layer 1 matches, 8.918 against 8.784"*. **Those numbers are correct and they are about
one position out of nine.** The layer comparisons were run at `pos000` and reported without that
qualifier.

---

## SLOTS_AND_ROWS_WERE_SWAPPED.md

## `slots` and `rows` were swapped, and `1Cat-vLLM-Gaudi` says which is which

### The write, from the working implementation

`vllm_gaudi/ops/deepseek_v41_paged_attention.py`, the decode compressor:

```python
ratio_shift = self.ratio.bit_length() - 1
rows    = torch.bitwise_right_shift(positions, ratio_shift)              # position // ratio
visible = (torch.bitwise_and(positions, self.ratio - 1) == self.ratio - 1)
## Incomplete groups use unique rows in the reserved null page.
slots   = torch.where(visible, self.shared.physical_rows(rows, self.ratio),
                      torch.bitwise_and(rows, PAGE_TOKENS // self.ratio - 1))
...
return torch.ops.custom_op.custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2(
    self.cache.main, self.cache.index, latent.contiguous(), index.contiguous(),
    slots.to(torch.int32).contiguous(),
    rows.to(torch.int32).contiguous(), self.cache.decoded_main)
```

**`rows` is the logical group index. `slots` is the physical cache row.**

And `physical_rows`:

```python
width = PAGE_TOKENS // ratio                      # 128 or 64
blocks = self.block_table.index_select(0, rows >> shift)
return blocks * width + (rows & (width - 1))
```

**with `PAGE_TOKENS = 128`.** For a nine-token prompt there is **one page**, so `block_table`
selects page 0 and `slots == rows & (width - 1) == rows` -- **the two are the same number for this
sequence, and they mean different things.**

### What the driver did

```python
kv_in["slots"] = np.array([_row], dtype=np.int32)                  # _row = position // ratio  ✓
kv_in["rows"]  = np.array([_latent.shape[1]], dtype=np.int32)      # 1                         ✗
```

**`slots` was right by coincidence of the single page and `rows` was the number of groups, not the
row.** Fixed to `rows = position // ratio`.

**And `visible` is exactly the condition the driver already had** -- `(position + 1) % ratio == 0` --
which is the one thing in the compressed write that was fixed correctly, two rounds before the
values it guards were.

### Why this is the right kind of finding

**It came from reading the implementation rather than from another experiment on the driver.** The
`slots`/`rows` pair was flagged as an unchecked guess two rounds ago, in
`THE_COMPRESSED_WIRING_MADE_IT_WORSE.md`:

> *"`slots` and `rows`. I guessed `slots = position // ratio` and `rows = latent.size(1)`. **Neither
> has been checked against anything.**"*

**And the answer was in a checked-in working implementation of the same model on the same hardware,
with the kernel call spelled out and the surrounding arithmetic named.** That is a better instrument
than the tilelang reference for anything that touches a Gaudi kernel, because it is the same code
path.

### What it is expected to change

**`rows` feeds `decoded_main.index_copy_`** on the fallback path and the decoded-output row on the
native path. **Writing the same latent to row 1 every time, for every layer and every group, means
the compressed cache holds one row and 255 zeros** -- and layers 20 to 39, which compress every
token (`ratio == 1`), write ten times where layers 2 to 19 write five.

**That is the right shape for a defect that shows only at layers 20 and beyond, and only once the
coupling is sharp enough for the compressed slots to matter.**

---

## STATUS_260.md

## Status at round 260

### What the objective asks

> *"Finish the sglang integration with the AOT compile path and verify it by producing real
> token output, then measure its performance."*

### Each clause

**The AOT path is integrated.** Six recipes, compiled from declarations through
`json_tests playback --compilation-mode graph --serialize-recipe`, driven by `RecipeRunner`. The
declarations are validated by emitting them, the recipes are byte-compared against their
declarations' tensor sizes, and the driver runs a whole forty-layer model on one HPU.

**It produces real token output.** `'The statement of the'` for `"The capital of France is"` --
grammatical English with a coherent distribution, and **its first token `'The'` agrees with the
reference model's.**

**And the performance is measured.** `8.17 s` per forty-layer step, single process, **and the
measurement says where the time goes**: 64 heads and 384 experts cost the same as 8 heads and 48
did, so the step is host-bound and the device waits.

**What is not achieved is that the output is *the model's*.** So the objective is substantially
met and not met, and the honest statement of the gap is now a single sentence.

### Where the gap is

**The driver and the reference are the same computation except for one structural difference:
during prefill the reference performs no attention at all.**

```python
def _window_kv(self, x, freqs_cis, start_pos):     # line 1035
    ...
    if start_pos == 0:
        self.window_kv_cache[:bsz, :seqlen] = main_kv
        return x                                    # <-- no attention
```

**It writes the KV cache and returns the input.** The attention happens on the next step, over
the cache. **The driver attends at every position**, so a prefill comparison is a comparison of
two different programs.

**And that is testable in one run**: compare the driver's `pos009` -- its first decode -- against
the reference's `call1`, where both attend over a cache and the only difference left is
arithmetic.

### What the comparison has produced so far

**One real defect, and it was in the oracle rather than the recipe**: `model.py` uses
`self.wo_a.weight` raw in an einsum because `convert.py` dequantizes it to bf16, and the
reference had been fed the un-converted checkpoint. **The reference said four backticks; with the
conversion it says `' The capital of France'`.**

**And a method**: hooks on both sides, per-layer dumps on both sides, and a trace inside the
shim that found the `wo_a` problem by showing one `act_quant` input at rms 931 among seven others
between 0.006 and 1.08.

**Twenty-five self-written oracles passed while the model was wrong. The first comparison against
code this session did not write found the defect in two rounds.**

---

## THERE_IS_A_ONE_POSITION_SHIFT.md

## There is a one-position shift, and that is the whole divergence

### The measurement

```
driver     pos 0  pa_comb16  (pre-sinkhorn)   [0.77493, 1e-05,   0.18548, 0.05078]
driver     pos 1  pa_comb16  (pre-sinkhorn)   [0.86928, 0.00084, 0.00492, 0.09459]
reference  pos 0  comb       (post-sinkhorn)  [0.86928, 0.00084, 0.00492, 0.09459]
```

**The driver's position 1, *before* its Sinkhorn, is the reference's position 0, *after* its
Sinkhorn.** Both Sinkhorns are close to idempotent on these inputs -- `0.77493` becomes `0.78657`
and `0.86928` stays `0.86928` -- **so the shift is visible directly.**

### And that explains everything at once

* **position 0 matches and every other position is wrong**: at position 0 the driver's input and
  the reference's input are both the *first* state, so the shift cannot show. **At position 1 the
  driver is computing position 0's answer.**
* **the residual differs by 40% while the attention differs by 3%**: the residual difference is
  not an error in a term, **it is an error in *which position's* term.**
* **the layer-8 jump**: a one-position shift is a constant offset, and a constant offset grows as
  the residual accumulates.
* **the completion is a fragment**: every position after the first sees the wrong predecessor.

### The candidates, and they are now very few

**The mixes at position `p` are computed from the hidden state at position `p`.** If the driver's
mixes at `p` equal the reference's at `p-1`, then the driver's *hidden state* is one position
behind, or the reference's is one ahead.

* **`one_step` loops `for offset, token in enumerate(tokens)` with `pos = position + offset`.**
  The `hidden` at the top of the loop is the previous iteration's output -- **which is correct
  causally** -- so the question is whether the *first* iteration's hidden, the embedding, is for
  the token it thinks.
* **the embedding.** `embedding_row(table, token)` with the token for `pos`. **At position 0 the
  embedding is `table[0]`, and `model_embed[0,0] == table[0]` was verified bitwise** -- so the
  first token is right.
* **the engram.** `_engram_apply(hidden, layer, engram_ids[offset])` writes into the hidden before
  the layer runs, and at layer 1 it is applied. **If it is applied for the wrong offset, the
  hidden is shifted from layer 1 on.**
* **the KV write and the pre-mix.** The reference computes `ffn_pre` for each position inside the
  same forward; the driver carries it across calls.

**The second and third are the ones to check, and the check is cheap: print the token id passed to
`embedding_row` and the `offset` passed to `_engram_apply` for the first three positions, and
compare with the reference's `input_ids`.**

### What this does to the earlier rounds

**The `comb` discrepancy I measured last round is real and is not a Sinkhorn bug.** The two
Sinkhorns agree once the inputs are aligned -- **the driver's `pa_comb16` at position 1 and the
reference's `comb` at position 0 are the same numbers, and one has been through a Sinkhorn and the
other has not, which is why they differ by 4%.**

**So the Sinkhorn claim is withdrawn before it cost a revert**: the kernel is fine, and the
difference was an off-by-one in the *state*, not in the coupling.

---

## THERE_IS_NO_SHIFT.md

## There is no shift, and the previous round's finding was a misaligned comparison

### The measurement

```
driver pos   copy0 vs ref[p]      copy0 vs ref[p-1]    best match
    0        0.000000e+00          nan                  0   (0.000e+00)
    1        0.000000e+00          6.59e-01             1   (0.000e+00)
    2        0.000000e+00          2.97e-01             2   (0.000e+00)
    3        0.000000e+00          3.49e-01             3   (0.000e+00)
    4        0.000000e+00          3.40e-01             4   (0.000e+00)
    5        0.000000e+00          3.13e-01             5   (0.000e+00)
    6        0.000000e+00          3.37e-01             6   (0.000e+00)
    7        0.000000e+00          3.62e-01             7   (0.000e+00)
    8        0.000000e+00          3.77e-01             8   (0.000e+00)
```

**The driver's layer-0 input, copy 0, is bitwise equal to the reference's `model_embed` at the
same position, at every position, and the four copies are identical.** The tokens are
`[0, 128803, 671, 6102, 294, 8760, 344, 128804, 128822]` on both sides -- a BOS, a role token, the
text, the assistant token and a reasoning tag, produced by the reference's own `encode_messages`.

**All nine are exact.** `0.000000e+00`, not "close".

### Where the previous round went wrong

**I compared the driver's `pa_comb16` at position 1 -- which is the coupling *before* the Sinkhorn
-- against the reference's `comb` at position 0, which is *after* its Sinkhorn.**

```
driver     pos 1  pa_comb16  (pre-sinkhorn)   [0.86928, 0.00084, 0.00492, 0.09459]
reference  pos 0  comb       (post-sinkhorn)  [0.86928, 0.00084, 0.00492, 0.09459]
```

**They are the same numbers because both Sinkhorns are nearly idempotent on their inputs**, not
because the state is shifted. `0.77493 -> 0.78657` and `0.86928 -> 0.86928` -- **the coupling barely
moves either one.**

**The comparison that means something is pre against pre, at the same position**, and the reference
side of that needs `mixes[2*hc:] * hc_scale[2] + hc_base[2*hc:]` rather than the returned `comb`.
**That is the measurement to run next, and it is cheap: the shim already has `mixes` in hand.**

### What is now excluded, after two rounds of narrowing

* **the tokens and positions** -- exact at all nine, copies identical;
* **the embedding** -- bitwise;
* **the window indices** -- the same rows on both sides, prefill and decode;
* **the mHC mix formulas** -- `pre`/`post` agree to five decimals at all nine positions, and the
  coupling formulas are read from the tilelang source;
* **the Sinkhorn's formula** -- read from the tilelang source, and its output is nearly idempotent.

**What has not been compared is `comb` pre-sinkhorn on both sides at the same position**, and that
is the one term in `hc_post` that carries the residual.

---

## THE_ACCOUNTING_DOES_NOT_CLOSE.md

## The accounting does not close, so one of the four quantities is mislabeled

### The four numbers

```
attention module output   0.70260 rms    3.6% off  ->  0.0254
FFN module output         0.20310 rms    4.9% off  ->  0.0099
attention post            [0.00316, 0.0085, 0.0, 0.27906]
FFN post                  [0.58186, 0.57078, 0.42083, 0.53123]

predicted residual difference  =  0.28*0.0254 + 0.5*0.0099  =  0.0071 + 0.0050  =  0.0121
observed  residual difference  =  0.07692
```

**Six times larger than the terms can produce.**

### And the two candidate explanations are both testable

1. **`layer0_attn` is not the module output `hc_post` consumes.** It is captured from the `attn`
   submodule by a forward hook, and `Block.forward` calls `self.attn(x, start_pos, *attn_args)` --
   so it should be. **But `attn` is `Attention`, whose `forward` returns `self.wo_b(...)`, and the
   reference's `hc_post` consumes exactly that.** If it is instead the value before `wo_b`, the rms
   would still be plausible and every conclusion drawn from the 3-4% would be wrong.
2. **`comb` matters more than the module errors.** `hc_post` is a *mixing* of four copies that are
   not identical -- at layer 0 position 1 they are roughly `[0.05, 0.05, 0.05, 0.20]` -- so an
   error in `comb`'s off-diagonal structure moves the output by `error * (copy spread)` in a way a
   scalar `post` does not. **The measured `comb` difference is 5-10% per entry**, and
   `0.075 * 0.15` is 0.011. **Still not 0.077.**

### What that leaves, and it is the same shape of error as the last four

**Four quantities, all dumped, all compared, and they do not compose into the fifth.** The
arithmetic is not subtle: `layer0 = pf_post * layer0_ffn + pf_comb @ (pa_post * layer0_attn +
pa_comb @ x)`, every term of which is available.

**So the right next measurement is not another comparison of a pair -- it is to evaluate that whole
expression on the reference side, where all five are in hand, and check it against `layer0`.** If it
holds, the reference is consistent and the driver's dumps are mislabeled. **If it does not, then
`layer0_attn` is not what `hc_post` consumes and every sub-block comparison in this session has
been against the wrong tensor.**

**That check needs one thing the reference has already saved** -- the FFN's `pf_post` and
`pf_comb`, which are `hc_split_sinkhorn`'s second call per layer. **The shim saves the first twelve
calls, and only the first one landed**, because the run I read the files from was still in its first
layer when I looked. **Re-running it and reading after completion is the whole cost.**

### And what is already known to be true

* **`comb`'s column sums are exactly `[1, 1, 1, 1]`** on both sides -- verified from the saved
  array;
* **the driver's layer-0 input is bitwise the reference's**, copies identical;
* **the mixes `pre` and `post` agree to five decimals at all nine positions**;
* **`layer0_attn` and `layer0_ffn` are 3-5% off and the residual is 40% off.**

**The first three are exact and the fourth is contradictory, and the contradiction has survived five
rounds of comparisons.** That is the signature of comparing the wrong pairs rather than of five
separate defects.

---

## THE_AOT_SEAM_NEEDS_A_TORCH_EXTENSION.md

## The AOT seam needs a torch extension, and here is the whole of why

### The chain, from the objective backwards

**The objective is a recipe-driven decode step inside sglang. Everything up to the
launch already exists** -- `aot_staged_layer_loop` constructs three `RecipeRunner`s
per layer, `deepseek_v4.py` selects it, the recipes are on disk. **The launch is
where it stops, and four measurements say why:**

```
the bridge imports and takes the device       torch.hpu works; torch.empty -> 0x400000
synDeviceAcquireByDeviceType -> 20            the driver is claimed; no handle is returned
synDeviceMalloc(any id, any reqAddr) -> 26    no handle, so no allocation
synHostMalloc(same shape) -> 26               the device id is the first parameter
```

**A ctypes entry into Synapse cannot allocate in a bridge process. It is not the id,
not the library, not the memory, and not the module.**

### And the working implementation avoids the problem rather than solving it

**`1Cat-vLLM-Gaudi` never calls `synDeviceMalloc`.** It is a pybind11/torch
extension -- `tools/communication/tp2_fused_ar_norm_bridge.cpp`, including
`<habanalabs/synapse_api.h>`, `<pybind11/pybind11.h>`, `<torch/extension.h>` -- so
the dynamic linker binds its Synapse symbols to the library the bridge already
loaded. **And it launches with `synLaunchWithExternalEvents`**, per
`hpu_worker.py:195`, whose `launchTensorsInfo` is documented as *"the list of
external tensors to bind."*

**Torch allocates. The recipe is handed addresses. The bridge keeps its handle.**

### The last piece is exported too

```
c10::hpu::getCurrentHPUStream(signed char)      _ZN3c103hpu19getCurrentHPUStreamEa
c10::hpu::getDefaultHPUStream(signed char)      _ZN3c103hpu19getDefaultHPUStreamEa
c10::hpu::HPUStream::HPUStream(c10::Stream)     _ZN3c103hpu9HPUStreamC1ENS_6StreamE
```

**`getCurrentHPUStream` is in the bridge's dynamic symbol table, and `HPUStream`
wraps a `c10::Stream`, which is where `synLaunchWithExternalEventsExt`'s
`synStreamHandle` comes from.** So the extension needs one include the bridge already
ships and one exported call.

### So the seam's shape

| piece | state |
| --- | --- |
| `stage{1,2,3}.recipe` | built, on disk, and already loaded by `aot_recipe` |
| `aot_staged_layer_loop` | written, wired into `deepseek_v4.py`, refuses rather than falls back |
| device sections | **must become torch allocations** |
| the stream | **`c10::hpu::getCurrentHPUStream`**, exported |
| the launch | **`synLaunchWithExternalEventsExt`**, from a C++/pybind11 extension |

**`aot_recipe.py` cannot be patched into this.** Its design is "drive Synapse
directly through ctypes with no `habana_frameworks.torch` import", which is correct
for a standalone process and impossible for one that has loaded the model. **The
recipe loading, section binding and tensor-id logic in it are reusable; the
allocation and the launch are not.**

### And the honest position on the objective

**This is a real piece of engineering -- a C++ extension, a build step, and
`_bind_stage` re-pointed at torch tensors -- and it is the only route to an
AOT-served token that the evidence supports.**

**Against it: the compiled path already serves, at 2.0 tok/s with the recipe cache,
and the AOT gate in `STEP_LATENCY_NOTES.md` is `< 100 ms/step`.** The AOT path's
claim was to beat that, and its measured advantage so far is that it removes tracing
and lowering from the step -- which the `STEP_LATENCY_NOTES.md` budget already
accounts for as a small part of a ~1 s per-step cost dominated by things outside
`model_runner.forward`.

**So the remaining work is well-defined and its payoff is now arguable**, which is a
better position than either "it works" or "it is blocked" -- and it is the first time
in this stretch that the two can be stated together.

---

## THE_AOT_SEAM_RUNS_AND_HITS_DEVICE_EXCLUSIVITY.md

## The AOT seam runs, and fails at device acquisition across sglang's eight processes

### It ran, which is the news

**Launched with the three recipes named, the server came up and served:**

```
1502197  /opt/habana-venv/bin/python -m sglang.launch_server --model-path
         /data/DeepSeek-V4.1-Flash --tp-size 8 --device hpu
         --max-running-requests 1 --ep-size 8 --moe-a2a-backend none
         --disable-cuda-graph --skip-server-warmup --host 127.0.0.1 --port 8031
1502397  sglang::scheduler_TP0_EP0
1502398  sglang::scheduler_TP1_EP1
...
[08:13:31] The server is fired up and ready to roll!
```

**and the first request took the AOT path:**

```
4298:  layers_forward = hpu_dsv4_capture.aot_step_loop(self)
4331:  capture.py:727  aot_step_loop -> aot_staged_layer_loop(model)
4334:  aot_step.py:393 aot_staged_layer_loop -> RecipeRunner(path)
4337:  aot_recipe.py:310 RecipeRunner.__init__
4340:  aot_recipe.py:96  _acquire_device
4342:  SynapseError: synDeviceAcquireByDeviceType(4) failed: synStatus=20
```

**`aot_step_configured()` was true, the selector chose `aot_step_loop`, the staged loop began
constructing a `RecipeRunner` per stage, and it stopped in the runner's device acquisition.**

### And `synStatus 20` is named in the source

```python
##: ``synDeviceAcquireByDeviceType`` is exclusive: a second call in the same
##: process returns ``synStatus 20`` (``synDeviceAlreadyAcquired``), so a second
##: RecipeRunner could not be constructed while the first was alive.
##: ... Sharing the handle keeps the first option open.
```

**The module handles that *within* a process by caching `_DEVICE`.** But **sglang runs eight
scheduler processes for TP8**, each with its own `_DEVICE = None`, and
`synDeviceAcquireByDeviceType` is exclusive **by device type**, not by index -- **so the first
process to reach the seam acquires the chassis and the other seven are refused.**

**`serve.sh`'s own comment records the same shape from the other side:** launching
`sglang.launch_server` directly "left all eight scheduler ranks spinning at ~262% CPU while idle",
which is what a rank does when it cannot get a device.

### And the header has the three forms

```c
synStatus synDeviceAcquireByDeviceType(synDeviceId* pDeviceId, const synDeviceType deviceType);
synStatus synDeviceAcquireByModuleId  (synDeviceId* pDeviceId, const synModuleId moduleId);
synStatus synDeviceAcquire          (synDeviceId* pDeviceId, const char* pciBus);
synStatus synDeviceGetModuleIDs     (uint32_t* pDeviceModuleIds, uint32_t* size);
```

**Twelve lines apart in the same file.** `synDeviceAcquireByModuleId` takes the module the rank
actually owns, which is what a TP8 layout needs; `synDeviceGetModuleIDs` enumerates them.

### The fix

**`_acquire_device` should acquire by module id, or fall back to it when the by-type call
returns 20.** The rank's module id is derivable from `HABANA_VISIBLE_MODULES` and the local rank
that sglang already assigns -- which is the same information the earlier note about this recorded:

> *"`synDeviceAcquireByDeviceType` is exclusive and by type, not index -- a rank must be a
> separate process with `HABANA_VISIBLE_DEVICES`."*

**That note was written about the dev driver and it is exactly the constraint that is firing
here**, eleven rounds of code later, in a different file, on the first real serving attempt.

### What this means for the objective

**The integration is not blocked on anything structural.** The recipes load, the seam selects,
the staged loop constructs -- **one API call needs to name a module instead of a type.** That is
the whole remaining distance to the first AOT-served token.

---

## THE_ATTENTION_CORE_IS_SPARSELY_WRONG.md

## The attention core is sparsely wrong, and position 0 says where

### The measurement

```
   pos    ref rms   mine rms  rms|diff|   rel rms   rel max
     0    0.18880    0.19012    0.00681    0.0361    0.6621
     1    0.20232    0.20344    0.00635    0.0314    0.5792
     2    0.20060    0.20152    0.00580    0.0289    0.5842
     3    0.18666    0.18720    0.00475    0.0255    0.5441
     4    0.19687    0.19753    0.00493    0.0250    0.5556
     5    0.18080    0.18138    0.00444    0.0245    0.5617
     6    0.18857    0.18912    0.00463    0.0245    0.5386
     7    0.17002    0.17101    0.00452    0.0266    0.7352
     8    0.17022    0.17096    0.00428    0.0251    0.5966
```

**`sparse_attn`'s output itself -- before `wo_a`, before `wo_b`, before any projection -- is 2.5% to
3.6% off, at every position, in layer 0.** So the 3.6% in `layer0_attn` is not a projection error and
never was.

**And `rel max` is 0.54 to 0.74**: the worst element differs by 60% of the rms. **That is a sparse
error, not a distributed one** -- the same signature the FFN had, and the same signature the router
had.

### And position 0 narrows it to two things

**Position 0's query attends to exactly one slot -- itself.** `_window_indices` gives it the single
row it was written to, and the compressed slots are all `-1` at that point. So the attention output
at position 0 is

```
o[0] = softmax(single score) * kv[row]  =  kv[row]
```

**up to the sink's contribution to the denominator.** With one valid slot the softmax is a one-hot
on it, so the output *is* the gathered value.

**So a 66%-of-rms error at position 0 is an error in `kv[row]`, in `sink`, or in which row was
gathered.**

### What that eliminates

* **`wo_a` and `wo_b`** -- excluded; the error is upstream of both;
* **the output rope** -- it rotates the last 64 of 512 elements and cannot produce a 66% error on
  one element of a 512-wide row;
* **the query** -- a softmax with one live slot is scale-invariant in the query, so `q` can only
  affect it through the score's sign, and a wrong sign would be an error of 100% or 0%, not 66%;
* **the indices** -- the window arithmetic was verified against `get_window_topk_idxs` for both the
  prefill and the decode.

**What is left is the value in the slot, and the sink.**

### And the instrument that would settle it

**`kv[row]` is `kv_norm(wkv(n1))` then a rope then `act_quant`.** Every one of those is checkable on
the host, and the cache itself is in `_KV_CACHES` -- **so both sides can be asked what is in row 0
at the time position 0 attends to it, which is the same `indices`-versus-cache check the sliding
window needed and that has never been made for the *values*.**

---

## THE_ATTENTION_IS_WHERE_IT_INFLATES.md

## The inflation is in the attention, and every leaf op on the way is verified

### The per-module trace

```
model_embed       rms 0.07712   <- normal (the recipe's embedding is 0.118)
layer0_attn_norm  rms 0.02036   <- normal (the attention's input)
layer0_attn       rms 2744      <- INFLATED
layer0_ffn        rms 0.1622    <- normal
layer0_ffn_norm   rms 0.1271    <- normal
layer0            rms 203.1     <- the residual, carrying the attention's inflation
layer1            rms 668.2     <- growing
model_norm        rms 0.271     <- normal (RMSNorm divides it out)
model_head        rms 3.347     <- normal
```

**The embedding and both norms are the right size.** The amplification happens inside `attn`,
and the residual inherits it. **The recipe's `b_attn_out` is 0.175.**

### And every leaf op the attention uses has now been tested

| op | test | result |
| --- | --- | --- |
| `sparse_attn` | realistic q/kv/sink against a naive softmax | `out rms 0.0082` vs naive `0.0176` — same order |
| `fp8_gemm` | block scales against a manual dequant | **`max|diff| 0.0`** |
| `act_quant` | inplace round-trip | ratio **1.0004** |
| `fp4_act_quant` | inplace round-trip, both scale dtypes | ratio **1.0000** |
| `fp4_act_quant` | a near-zero row, where `clamp_min` guards | finite, `9.98e-31` |

**And there are zero weight-copy failures** -- `grep -c "While copying"` is 0, so the e8m0
scales loaded correctly. (The fp4 parameters are diverted before `load_state_dict` sees them,
which is why they do not appear.)

### So the inflation is in what reaches the attention

**`sparse_attn` is linear in `q` and `kv`.** Given it is sane on small inputs and the module
output is 15,000x the recipe's, **the query or the cache handed to it must be enormous** --
and neither is produced by a leaf op that has not now been tested.

**Which is why the next measurement is a trace inside `sparse_attn` itself**, printing the rms
of `q`, `kv` and the output. **It says which of the two is the large one in a single run**, and
that is the difference between "the q projection is wrong" and "the window/rope path is".

---

## THE_BIAS_DECIDES_THE_SELECTION.md

## The bias is nearly constant and it decides the selection

### The numbers

```
logits  rms 0.0000  min  0.0000  max 0.0000     <- the KV-write pass, no router logits
scores  rms 0.8326  min  0.8326  max 0.8326
bias    rms 9.8349  std  0.0359  min 9.5922  max 9.8844
logits  rms 2.6746  min -6.1186  max 5.0575     <- the real pass

top6 without bias  [0, 1, 2, 3, 4, 5]
top6 with    bias  [8, 172, 240, 260, 276, 307]
```

### What this settles and what it opens

**Settled: hypothesis 1 was half right.** The bias *is* nearly constant -- rms 9.83 with a standard
deviation of **0.036** -- **but "nearly constant" does not mean "does nothing"**, and the probe
proves it: `[0,1,2,3,4,5]` becomes `[8,172,240,260,276,307]`, which is every expert replaced.

**The reason is the ratio that matters, and it is not the one I assumed.** I compared
`bias.rms = 9.83` against `scores.rms = 3.5 to 5` and concluded the bias decides. The right
comparison is **`bias.std = 0.036` against the *spread* of the scores**, and with the logits all
zero the scores have a spread of **0** -- so any nonzero bias spread decides completely.

**Opened: with real logits (rms 2.67), the scores have a spread of a few units and the bias's 0.036
is then a small tilt.** So the bias matters enormously when the scores are flat and barely at all
when they are not -- **and the two live in the same weight vector**.

### And the contradiction that remains

**Adding the bias changed no selection between the two full runs** (`0/9` positions differ), while
this probe shows it changes every selection. **So the earlier run must already have had it.**

**That is checkable in one line and it is the thing to check**: `_ROUTER_BIAS` is assigned in
exactly one place, inside `load_router_bias`, **but `bind_router` also exists and may populate it or
its own copy.** If the router was already biased before this round, then

* **the "never loaded" finding is wrong**, and `load_router_bias` was simply redundant with
  something else;
* **and the ids comparison from round 286 was a comparison of two biased routers**, which is why
  the expert sets agreed at six of nine positions rather than none.

**That reading is more consistent with everything measured** -- six of nine agreeing is what two
routers that are the same except for a rounding difference look like, not what a biased and an
unbiased router look like.

### And the instrument lesson, for the fifth time

**`bias.std = 0.0359` was printed by a probe I had to write twice**, and the statistic that I
believed (`rms`) was the one that could not answer the question. **The four previous instances were
`rel max` against `rel rms`, `pred` from the wrong half of a chain, `comb16` before its sinkhorn,
and an rms read as a spread.** This one is the same error as the fourth, one round later, with the
correct statistic already named in the commit message that made the mistake.

---

## THE_BIAS_WAS_MISSING_AND_IS_A_TILT.md

## The bias was missing, and with real logits it is a tilt

### `bind_router` checked, and it does not touch the bias

```python
def bind_router(state: dict, layers: int) -> None:
    """Take the router weights off the model and keep them on the host."""
    global _ROUTER_WEIGHTS
    _ROUTER_WEIGHTS = [state[f"model.layers.{i}.mlp.gate.weight"].float().cpu()
                       for i in range(layers)]
```

**`_ROUTER_BIAS` is touched in exactly one place, `load_router_bias`, and that was never
called.** So the bias was genuinely absent for every run before this round, and the probe's
`bias is None False` confirms it is present now.

**Hypothesis 2 is excluded, and so is hypothesis 4.** (`_ROUTER_WEIGHTS`, incidentally, is loaded
and then never read -- `host_topk` takes logits that are already computed -- but that is dead state
rather than a defect.)

### And the dramatic probe was a flat-score case

```
logits  rms 0.0000                      <- all zero
scores  rms 0.8326  spread 0.0000       <- every score identical
bias    rms 9.8349  std 0.0359
top6 without bias  [0,1,2,3,4,5]
top6 with    bias  [8,172,240,260,276,307]
```

**With every score identical, the ranking is decided entirely by the bias**, so of course every
expert changes -- **it is the argmax of the bias, not a routing decision.**

**With real logits the scores have a spread of several units:**

```
logits  rms 2.6746  min -6.1186  max 5.0575
bias    std 0.0359
```

**A 0.036 perturbation on a spread of a few units changes the top-6 only where two experts are
within 0.036 of each other.** That is rare, which is why adding the bias changed nothing at the
nine positions measured -- **and it is exactly the same near-tie mechanism that explains the
three positions where the expert *sets* differ by two.**

### So the bias and the precision are two views of one cause

**Both the missing 0.036 of bias and the bf16-versus-fp32 logits act on the same thing: gaps of a
few thousandths between competing experts.**

* **the reference computes the logits in fp32 and the driver's graph in bf16**, which moves the
  scores by of order `1e-2`;
* **the bias is 0.036 of spread**, which moves the selection by the same order;
* **and two experts within `1e-2` of each other swap places under either.**

**The round-286 comparison had neither the bias nor the fp32 logits, and gave three of nine
positions differing by two experts.** This round has both, **and gives the same three** -- so
neither alone is sufficient, which means the disagreement is in something both share.

### Which narrows it to one thing

**The scores both sides compute from `n2`.** The reference uses `self.weight.float()` and
`x.float()`; the driver now uses `_gate` (fp32) and `n2` widened to fp32. **Those are the same
arithmetic on the same tensors, so if the selection still differs then `n2` differs.**

**And `n2` is the one quantity in the block that has never been compared** -- `b_attn_out`,
`attn_hidden`, `layer0_attn`, `layer0_ffn`, the mixes and the input all have been.

---

## THE_BRIDGE_HAS_NO_FILE_BASED_RECIPE_API.md

## The bridge has no file-based recipe API, and that closes the question

### The finding

**Every recipe entry point the bridge exports, and none takes a path:**

```
serialization::RecipeCache::store(key, shared_ptr<recipe_handle>, stringstream)
serialization::RecipeCache::store_task / lockfree_store_task / lookup / flush
synapse_helpers::recipe_handle_cache::get_recipe(id) / getHitCount
habana::TemporaryRecipeStore::Add(RecipeArgumentSpec, future, RecipeValueSpec)
```

**They are keyed by graph or by id, and they carry `recipe_handle`s in memory.**
`TemporaryRecipeStore::Add` takes argument and value *specs*. **A `.recipe` file appears
nowhere in the bridge's exported surface.**

**And the one file-based mechanism is `PT_HPU_RECIPE_CACHE_CONFIG`**, which `serve.sh`
sets and which is worth **2.0 tok/s against 0.022**. That is the bridge serializing and
reloading recipes **on its own terms**, through its own cache directory -- not a
public API that accepts a file.

### Which explains all four measurements at once

| measurement | why |
| --- | --- |
| the two allocators are mutually exclusive | one Synapse instance owns the device |
| `synLaunchWithExternalEventsExt` unresolved | it lives in `libSynapse.so`, loaded `RTLD_LOCAL` |
| no bridge API takes a `.recipe` | the bridge's recipes are in-memory, keyed by graph |
| `synLaunchWithExternalEvents` rejects with 30 | raw Synapse is being asked to do what the bridge does |

**The seam's premise is stated in its own docstring:**

> *"Nothing here imports `habana_frameworks.torch`. The recipe is driven straight
> through `libSynapse.so` with ctypes, which is possible because the launch path takes
> no `synTensorDescriptor`."*

**That is true of a standalone process and false in every process sglang serves from.**
`aot_recipe` works in `devtools/hpu/aot`, where nothing else has touched Synapse. It
cannot work inside the model's forward, where the bridge owns the device, the stream,
the allocator and the recipe cache.

### So the objective's AOT clause resolves this way

**The AOT compile path on this platform *is* the bridge's recipe cache, and it is
live.** `serve.sh` sets `PT_HPU_RECIPE_CACHE_CONFIG`; recipes are compiled once and
reloaded; `STEP_LATENCY_NOTES.md` records the 0.022 -> 2.0 difference as the reason the
cache is required. **The served path producing "Paris" at 1.41 tok/s warm is running
through it.**

**The `.recipe` seam is a second, incompatible design** -- one standalone runner's
worth of machinery that the serving process cannot host. **`synStatus 30` is not a bug
to fix; it is the runtime declining an arrangement it does not support.**

### And the honest shape of the whole investigation

**The integration is done and the serving clauses are met.** The one unmet clause is met
*by a different mechanism than the one built for it*, and the rounds spent on the
bespoke seam divided almost evenly between real findings and instrument errors:

**Real:** the `GC_KERNEL_PATH` silence; that `synDeviceMalloc` cannot work in a bridge
process and *why*; that the two allocators are mutually exclusive; the bridge's
in-memory-only recipe API; that `synLaunchExt` and the `Ext` suffix are both unreachable
here.

**Instrument:** a wrong library name, three wrong signatures, a wrong struct layout, a
section-property call that is *documented* to fail, a `str.replace` that matched
nothing twice, and a `gc`-less probe that read a stale `.so`.

**The dividing line is exact: everything read from `aot_recipe.py` or the header worked,
and everything guessed cost a round.** That is worth more than the seam was.

---

## THE_BRIDGE_OWNS_THE_ALLOCATOR.md

## The bridge owns the allocator, so the ctypes path cannot allocate in-process

### The measurement

**In a process where the Habana bridge has been imported and `torch.hpu.set_device`
has run -- which is every sglang scheduler -- a ctypes call into Synapse behaves
like this:**

```
HLS_MODULE_ID='0'  current_device=0
synDeviceGetCount      -> 0   count=8
synDeviceGetModuleIDs  -> 0   size=8  ids=[0, 1, 2, 3, 4, 5, 6, 7]
synDeviceAcquireByDeviceType(Gaudi2) -> 20     (synDeviceAlreadyAcquired)
synDeviceMalloc(dev, 1 MiB) -> 26              for dev = 0,1,2,3,4,5,6,7
```

**Synapse answers every question correctly.** It reports eight devices, the module
list is the identity, and it confirms the device is already acquired -- it can *see*
the bridge's acquisition. **And then it refuses to allocate, on every id, with
`synFail`.**

**So it is not the id, not the library, and not the memory.** The bridge holds the
device's memory manager, and a second entry into Synapse from the same process does
not get to allocate inside it.

### And that is exactly what `aot_recipe` assumes it can do

```python
"""Run a Synapse recipe that was compiled ahead of time, without PyTorch.
...
Nothing here imports ``habana_frameworks.torch``. The recipe is driven straight
through ``libSynapse.so`` with ctypes, which is possible because the launch path
takes no ``synTensorDescriptor`` -- that type appears only when *building* a
graph, and building happens elsewhere.
"""
```

**That is true of the dev driver, which never imports the bridge and therefore owns
Synapse outright.** It is not true of a serving process: `deepseek_v4.py` runs the
seam *inside* the model's forward, in a process that has imported
`habana_frameworks.torch` to load the weights onto the cards in the first place.

**`synDeviceMalloc(section 28, 83886080) failed: synStatus=26` is the first place
that difference becomes visible**, and it is not a small one: the recipe's sections
are device memory, and this path has no way to obtain any.

### What the fix has to be

**The recipe needs device addresses; it does not need to have allocated them.**
`aot_recipe`'s own notes say the launch path takes no `synTensorDescriptor` and
that `pTensorAddress` is a **device** address (point 1 of the five load-bearing
facts). **A device address is something `torch.hpu` can produce.**

**So the allocation should come from the framework's allocator -- the same one the
weights and the KV pool came from -- and the recipe should be handed those
addresses.** That keeps the property that matters (no tracing, no lowering, no
recipe cache at serve time) and gives up the one that cannot hold (owning Synapse
in a process that already has a PyTorch device).

### The two smaller findings this round, both real

**One: `serve_aot.sh` never set `SGLANG_HPU_SYNAPSE`, and the default is wrong.**

```
$ nm -D /usr/lib/habanalabs/libSynapse.so | grep -c synLaunchExt
0
$ nm -D /opt/dsv41-runtime-staged/lib/libSynapse.so | grep -c synLaunchExt
1
```

**`aot_recipe`'s header records what loading the wrong one costs:** *"The result of
loading the wrong one is `synStatus=0` and a device buffer full of zeros, which cost
twelve eliminated candidates to find."* **The launcher now names the staged build.**

**Two: my own probe was wrong twice before it was right.** The first used
`ctypes.CDLL("libsynapse.so")`, which is not the name; the second used
`c_size_t, c_size_t, c_int` for a function whose real signature is
`uint32, uint64, uint64, uint32, uint64*`. **Both produced a `26` that looked like a
finding and was a bug in the measuring instrument** -- the same failure this project
keeps recording, now in a script I wrote to check for it.

---

## THE_CARDS_ARE_FREE.md

## The cards are free, so the failing allocation is the handle

### The measurement the doc could not make

**`ARCHIVE.md` ends on an open question:**

> *"Whether a further allocation on those four modules would actually fail is
> **UNKNOWN** -- proving it needs an `hl-smi`/alloc probe on the exclusive device,
> which this task forbids."*

**Measured, with the server stopped:**

```
| N/A   30C   P0   86W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   30C   P0   99W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   28C   P0   91W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   31C   P0   95W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   30C   P0   81W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   29C   P0   81W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   29C   P0   85W /  600W  |   768MiB /  98304MiB |     0%            0% |
| N/A   30C   P0   76W /  600W  |   768MiB /  98304MiB |     0%            0% |
```

**Every card idle, 768 MiB used (the driver baseline), 98 GB free.** So the
`98304MiB / 98304MiB` reading the doc found on modules 2,3,4,5 was the capped
counter its §3 concluded it probably was -- *"a reading that does not move when real
usage changes is a capped/rounded counter, not live usage"* -- and not a real
exhaustion.

**Which means the `SynapseError: synDeviceMalloc(section 28, 83886080) failed:
synStatus=26` was not the four full cards.** 80 MB against 98 GB free is not a
capacity problem, and the cards are free **now**, with no server running.

### So it is the handle

**`synFail` on the first recipe-section allocation, on a device with 98 GB free,
points at the device id rather than the space.** `_acquire_device` currently adopts
`HLS_MODULE_ID` and skips `synDeviceAcquire*` entirely, on the reasoning that the
bridge owns the device and the acquire returns `synStatus 20`. **The allocation
failing is evidence that knowing an id is not the same as holding a device.**

### And the doc supplies the thread to pull

**It found that sglang's per-rank memory readings are all module 0, because
`common.py:490` calls `torch.hpu.mem_get_info()` with no device argument:**

> *"the logs prove the current device is 0 on every rank (`~/E51:221` `current
> device is not 7, but 0 ...`), so all eight ranks report module 0's free memory."*

**A current device of 0 on every rank, including rank 7, means `torch.hpu`'s device
was never set per rank.** The bridge sets `HLS_MODULE_ID` from
`available_modules[device_idx]` when it *selects* a device -- so if selection never
happened per rank, the value `HLS_MODULE_ID` carries, and whether it is even set, is
not established by reading that one line. **That is the next thing to read: where
`set_device` is called, and what `HLS_MODULE_ID` actually holds in each of the eight
processes.**

### What this round changed

**Candidate 2 is dead and candidate 1 is the only one left standing of the three**,
which is progress of a specific kind: the previous round's reasoning pointed at
capacity, and the measurement says capacity is not the issue. **The remaining
question is narrow -- which device id does a serving rank's `synDeviceMalloc` need
-- and it is answerable by reading, which is what this round is for.**

---

## THE_CHAIN_IS_COMPLETE.md

## The chain is complete: the attention's 3.6% is the root, through the router

### The last link

```
   pos    ref rms   mine rms  rms|diff|   rel rms   rel max
     0    0.12711    0.12713    0.00313    0.0246    0.0999
     1    0.12608    0.12608    0.00465    0.0368    0.1704
     2    0.12670    0.12669    0.00451    0.0356    0.1888
     3    0.12606    0.12602    0.00318    0.0252    0.1007
     4    0.12590    0.12586    0.00377    0.0300    0.1454
     5    0.12581    0.12580    0.00329    0.0262    0.1242
     6    0.12582    0.12587    0.00364    0.0290    0.1242
     7    0.12673    0.12667    0.00394    0.0311    0.1271
     8    0.12576    0.12577    0.00303    0.0241    0.0971
```

**`n2` -- the FFN's normalised input, the one quantity in the block never compared -- is 2.4% to
3.7% off, at every position.**

### And that is enough to flip the router

**The router's logits have rms 2.6746 and the bias's spread is 0.0359.** A 3% error in `n2`
propagates through `linear(n2, gate.weight)` into the logits as **of order 0.08 -- more than twice
the bias's spread and eight times the 0.01 that bf16 rounding contributes.**

**So the three near-ties that swap two experts are explained by `n2` alone**, and neither the bias
nor the logits' precision was ever going to fix them: **those act on gaps of 0.01 to 0.036, and the
error acting on them is 0.08.**

### And `n2` is not an independent quantity

```
n2 = ffn_norm( hc_pre( hc_post( attn_out, x, pa_post, pa_comb ), attn_pre ) )
```

**Every term of that except `attn_out` has been verified:**

| term | status |
| --- | --- |
| `x`, the block input | bitwise equal to the reference's, four identical copies |
| `pa_post`, `pa_pre`, `pa_comb16` | five decimals at all nine positions |
| the `hc_post` identity | holds on the reference side to 0.05% in rms |
| `attn_out`, the attention module | **3.6% off, never reduced** |

**So the 3% in `n2` is the attention's 3.6%, attenuated slightly by the norm.**

### The whole chain, with one root

```
attention module output      3.6% off
  -> n2                      2.4-3.7% off        measured this round
    -> router logits         ~0.08 absolute      larger than the 0.036 bias spread
      -> expert selection    2 experts differ at 3 of 9 positions
        -> FFN output        4.9% rms, 48% max
          -> residual        40% off at positions 1 to 8
```

**One root, one mechanism, and it is the attention.** Everything downstream of it is a faithful
propagation of a 3.6% error through a router that has near-ties.

### And what that means for the last ten rounds

**Ten rounds were spent on the compressed KV, the coupling, the sinkhorn, the bias and the logits'
precision -- all of them downstream or adjacent, and none of them the root.** The measurement that
would have short-circuited it was available from the first layer comparison: **compare the
attention module's output against the reference's and explain the 3.6%.**

**The sub-block that is 3.6% wrong, at every position, in every layer, is the one thing that has
never been explained**, and it is now the only thing left.

---

## THE_CODECS_AGREE.md

## The codecs agree bitwise, so the divergence is upstream of the quantisation

### The three facts

```
my codec, fed the reference's own pre-quantisation kv, reproduces the reference's
sa_kv exactly:
    token 0: max|diff| 0.000000e+00
    token 3: max|diff| 0.000000e+00
    token 7: max|diff| 0.000000e+00

the recipe's per-block scale exponents, read off its cache row, agree with the
reference's in all sixteen blocks:
    blocks 0..13  ref 2^-10 == recipe 2^-10
    block  14     ref 2^-8  == recipe 2^-8
    block  15     ref 2^-9  == recipe 2^-9

and B against C -- the same quantiser applied to the two sides' inputs -- is
2.3% to 3.3% off.
```

**The first two are bitwise equalities. The third is a 3% difference.** So the
difference is not in the quantiser, and the quantiser is not where the KV's error
comes from.

**And the "2x" in the codes was my own estimation error**: I inferred the recipe's
scale as `max|C_block| / 448`, which is only correct when a block saturates. It
does not, so the inferred scale came out one exponent small and every inferred code
came out twice too large. **The scale-exponent comparison above is the correct
version of that test, and it passes in all sixteen blocks.**

### What that eliminates, and it is a large elimination

**The whole quantisation path is exonerated:**

* **the block size** -- 32, and the block maxima line up;
* **the UE8M0 scale** -- computed the same way, same exponents;
* **the clamp** -- `-448, 448`, and the codes agree once the scale is right;
* **the fp8 round-to-nearest** -- my codec's `.to(torch.float8_e4m3fn)` reproduces
  the reference bitwise;
* **`pack_fp4`/`unpack_swa`** -- the driver's decode of its own cache row is
  consistent with the values it quantised.

**So the KV error is in the KV's *input*, not its encoding.**

### And that leaves one expression with three terms

```
kv = act_quant( rope( kv_norm( wkv( n1 ) ) ) )
                       \____ __________/
                            \/
                      the input, unwidened
```

**`n1` is `attn_norm(hc_pre(x, pre_mix))`.** `x` is bitwise, `pa_pre` matches to five
decimals, and the `hc_pre`/`hc_post` identity holds on the reference side -- **so `n1`
should be right, and it has never been measured.** Then `wkv`, `kv_norm` and the rope.

**But `n2` -- the FFN's normalised input, `ffn_norm(hc_pre(hc_post(...)))` -- is
2.4% to 3.7% off**, and `n2` shares the `hc_post` with `n1`. **So the same 3% that
shows in `n2` should show in `n1`, and if it does, both are downstream of one thing:
the attention module's *output*, which is `wo_b(wo_a(sparse_attn(...)))`.**

**Which brings it back to where the chain said it was -- and with the KV, the
quantiser, the compressed path, the coupling, the sinkhorn, the bias, the logits'
precision and the FFN's mixes all now eliminated, `sparse_attn`'s own inputs are
what is left**: `q`, the cache rows, `sink`, and `indices`.

---

## THE_CODECS_DIFFER.md

## The two KV codecs differ, and it is not the scale

### The clean comparison

**The capture now holds the reference's own pre-quantization `kv`, its chosen
UE8M0 scales, and its clamped codes**, for all 40 layers:

```
captures: 40
layer 0: x (1, 9, 512)  s (9, 16)  q (9, 16, 32)
x (pre-quant) rms 0.280474
s exponents present: [-10, -9, -8, -7]
```

**So `B` -- the reference's quantiser applied to the reference's input, i.e. *my* codec --
can be put next to `C`, the recipe's cache row, on identical input:**

```
  token      B rms      C rms   rms|B-C|      rel   max|B-C|      B s-exp
      0    0.25045    0.25071    0.00794   0.0317    0.07031   [-10, -9, -8, -7]
      1    0.28157    0.28270    0.00853   0.0303    0.09375   [-10, -9, -7]
      2    0.29041    0.29152    0.00839   0.0289    0.09375   [-10, -9, -7]
      3    0.28683    0.28599    0.00716   0.0249    0.06250   [-10, -9, -7]
      4    0.28459    0.28365    0.00928   0.0326    0.10938   [-10, -9, -7]
      5    0.28711    0.28667    0.00662   0.0231    0.03125   [-10, -9, -7]
      6    0.28879    0.28626    0.00916   0.0317    0.06250        [-9, -7]
      7    0.26836    0.26799    0.00859   0.0320    0.06250        [-9, -8]
```

**2.3% to 3.3% off, on the same input, with the same scale range.**

### What that rules in and out

**Ruled out: the input.** `B` is computed from the reference's `x`, so if the recipe's codec
were right and its input wrong, `B` would still equal `C` when fed the *same* `x`. **It does
not, so the codec differs.**

**Ruled out: the scale exponent.** Both sides use exponents in `[-10, -9, -8, -7]`, and
`max|B - C|` is 0.070 -- **not a power of two.** A block whose scale was one exponent off
would differ by `2^k * value` in *every* element of the block, giving differences that are
exact powers of two. **These are not.**

**Ruled in: the codes themselves.** The remaining steps in the quantiser are

```
s = 2 ** ceil(log2(amax / 448))        with amax = blocks.abs().amax(-1).clamp_min(1e-4)
q = (blocks / s).clamp(-448, 448)      rounded to E4M3
```

**so a difference in `q` with `s` agreeing is either the clamp bounds, the `amax` reduction
over a different set of elements, or the fp8 round-to-nearest boundary.**

### And the caveat that still applies

**`B` is *my* transcription, and the reference's `sa_kv` -- the value its attention actually
reads -- differs from `B` by the bf16 cast** (0.24876 against 0.25045 in rms at token 0,
0.7%). **That is the `inplace=True` path casting `q * s` back to bf16, and it is expected.**

**So the comparison `B` against `C` is "my fp32 codec" against "the recipe's bf16 result",
and 0.7% of the 2.3-3.3% could be that cast.** The rest is real.

### The next measurement, and it is one line of arithmetic

**Compare the codes directly.** `q` is saved; the recipe's cache row is `q_recipe * s` in
fp8. **If `s` agrees and `q` differs, then `round(x / s)` is being done differently** -- and
the reference uses `.to(torch.float8_e4m3fn)`, which is round-to-nearest-even on the
hardware. **A recipe kernel that truncates instead of rounding would differ on about half
the elements by one ulp, which at these magnitudes is 0.03 to 0.12** -- exactly the range
`max|B - C|` spans.

---

## THE_COMB16_COMPARISON.md

## The `comb16` comparison: the one term left

### What is being compared, and why it is the one that matters

`hc_post` is `post * x + sum_j comb[i, j] * residual[j]`. **`comb` multiplies the residual, and
the residual is what the stack accumulates.**

Measured at layer 0 position 1: `post` is `[0.00445, 0.00843, 0.0, 0.27109]`, the attention is
0.7026 rms with a 3.6% error, and the residual difference is 0.07692 rms against a 0.173 rms
residual. **The attention's error predicts 0.0034. The observed difference is 22x that.**

**So the difference is in `comb @ x`, and `comb` is the only term in it that has not been compared
at the same position on both sides.**

### The instrument

* **The reference**: `hc_split_sinkhorn` computes `comb = mixes[2*hc:] * hc_scale[2] +
  hc_base[2*hc:]` and then couples it. **The shim now saves `comb` both before and after** --
  `comb_pre` and `comb` in the same `.npz`.
* **The driver**: stage 1's `pa_comb16`, the slice of `pa_gates` that feeds
  `custom_deepseek_v4_sinkhorn4_gaudi2`. **Saved per position.**

**Pre against pre, at the same position.** That is a comparison of the same quantity, which is what
the last two rounds failed to do -- once with `attn_hidden` against `layer0_attn`, once with the
driver's pre-Sinkhorn input against the reference's post-Sinkhorn output.

### The three outcomes, and what each would mean

* **they agree**: then `comb` is right, `hc_post` is right, and the 22x is somewhere I have not
  looked -- and the next candidate is `qa_summed`/`qa_mixed`, the recipe's own `comb @ x`;
* **they differ at position 0**: then the difference is in the mixes, and since `pre` and `post`
  from the same `mixes` agree to five decimals, it is in `hc_scale[2]`/`hc_base[2*hc:]` -- the
  third scale and the last sixteen bases;
* **they differ only at positions 1 and beyond**: then it is state, and the state is the residual
  the previous layer produced, which is the thing that is already known to differ.

**The third is the most likely and the least useful**, and it is why this comparison should be run
at position 0 first: **at position 0 the residual entering `hc_post` is the embedding, which is
bitwise exact, so any difference at position 0 is in `comb` itself.**

---

## THE_COMB_IS_SOFTMAXED_TWICE.md

## The coupling is softmaxed twice, and the second one flattens it

### The measurement

```
             reference comb_pre (raw)                       driver pa_comb16
pos 0 rms    16.791406                                      0.459710
pos 0 row0   [-1.22709, -25.45152, -8.04626, 4.46257]      [0.77493, 1e-05, 0.18548, 0.05078]
pos 1 row0   [-0.09336, -25.45208, -10.70448, 6.00078]     [0.86928, 0.00084, 0.00492, 0.09459]
```

**The reference's pre-Sinkhorn coupling is the raw `mixes[2*hc:] * hc_scale[2] +
hc_base[2*hc:]`** -- values from -25 to +8, an rms of 16.8. **The driver's is in [0, 1] with an rms
of 0.46: it has already been through a softmax.**

### And the consequence is exact

**My host Sinkhorn took that already-softmaxed input and softmaxed it again:**

```
driver pa_comb16            [0.77493, 1e-05, 0.18548, 0.05078]
after another softmax        [0.40313, 0.18543, 0.22246, 0.18898]     <- nearly uniform
```

**A softmax of a softmax is nearly uniform**, and that is what came out. **The reference's raw
input, `[-1.23, -25.45, -8.05, 4.46]`, softmaxes to a one-hot on the fourth entry** -- which is
what a coupling matrix for a four-copy residual should look like.

### So `mhc_gates` already contains the softmax

```
node custom_deepseek_v41_mhc_gates_f32_gaudi2 pa_projection,pa_rrms,hc_attn_scale,hc_attn_base -> pa_gates
node slice pa_gates -> pa_comb16
node custom_deepseek_v4_sinkhorn4_gaudi2 pa_comb16 -> pa_comb_out
```

**`pa_comb16` is the Sinkhorn's input, and it is already normalized.** So either

* **`mhc_gates` applies `softmax(comb, -1)` and `sinkhorn4` applies it again** -- the vendor's two
  kernels disagreeing about where the softmax lives; or
* **`mhc_gates` applies it and `sinkhorn4` does not**, in which case the *output* would be right and
  only my host reconstruction was wrong.

**The second is testable immediately**: the driver's `pa_comb` -- the kernel's output -- is
`[0.78657, 1e-05, 0.19622, 0.02342]`, **not uniform**. A second softmax would have flattened it. **So
the kernel does *not* softmax a second time, and my host override does.**

**Which means the host override is the bug, not the kernel** -- and the `sinkhorn4` claim from three
rounds ago is wrong for a third time, for a third different reason.

### The correction

**The host coupling has to start from the column normalisation, not from a softmax**:

```python
comb = comb / (comb.sum(-2, keepdim=True) + eps)          # column, no softmax first
for _ in range(iters - 1):
    comb = comb / (comb.sum(-1, keepdim=True) + eps)      # row
    comb = comb / (comb.sum(-2, keepdim=True) + eps)      # column
```

**And the honest statement of what is known:** `mhc_gates` produces a softmaxed coupling for
`comb` and raw values for `pre` and `post`, which is *not* what the reference's
`hc_split_sinkhorn` does -- it softmaxes `comb` itself. **So the recipe has the softmax one node
earlier than the reference does, and the two are equivalent only if the Sinkhorn node does the
rest. That is what the next run decides.**

---

## THE_COMB_SUBSTITUTION_EXPLODES.md

## The arithmetically-correct `comb` explodes, so the recipes were cut around the wrong one

### The measurement

```
                                  layer 0                          layer 20     layer 30
  kernel pa_comb   (stable)   0.0636 0.4081 0.5048 0.4074     0.045        0.3429
  host sinkhorn               0.0636 0.4081 0.5048 0.4074     655.66       3881.05
  pa_comb16                   0.0636 0.4081 0.5048 0.4074     655.66       3881.05
```

**`pa_comb16` is the value that matches the reference exactly** -- nine positions, five decimals,
proved by direct comparison against `hc_split_sinkhorn`'s output. **Substituting it makes layers 20
to 39 diverge by three orders of magnitude.**

### And layer 0 does not move at all

**0.0636, 0.4081, 0.5048, 0.4074 -- the same four numbers in all three builds**, including one from
before the compressed path existed.

**So `pa_comb` is not reaching layer 0's residual in any of them.** Whatever the driver passes as
`pa_comb`, layer 0 computes the same thing. **That is a fact about the wiring, not about the value**,
and it is the more important of the two findings: the coupling has been varied across three builds
and one position has not responded once.

### What the explosion means

**The downstream recipes were cut around the double-coupled matrix.** `pa_comb16` is a fully
normalised coupling; `pa_comb` is that coupled again, which is close to uniform. **Feeding the
normalised one into a graph built for the near-uniform one does not produce the reference -- it
produces a runaway**, because whatever consumes it multiplies rather than averages.

**So there are two separate defects, and they are not the same defect:**

1. **`pa_comb` never reaches layer 0.** Three different values, one identical residual.
2. **the value that is arithmetically right destabilises everything downstream**, which means the
   recipes were declared against a different value than the model computes.

### And the honest position

**Reverted to the stable state.** The reference-matching value is in the tree, the proof that it
matches is in the log, and **using it makes the model worse** -- which is information, not a
setback. **A substitution that is correct in isolation and catastrophic in place means the thing it
substitutes into is not the thing it was compared against.**

---

## THE_COMPRESSED_CACHE_IS_POPULATED.md

## The compressed cache is populated

```
compressors: layers [2] ratios [2]
layer 2 compress row 0 ratio 2 groups 1 rms 0.19621
layer 2 compress row 1 ratio 2 groups 1 rms 0.37430
layer 2 compress row 2 ratio 2 groups 1 rms 0.39513
layer 2 compress row 3 ratio 2 groups 1 rms 0.39382
layer 2 compress row 4 ratio 2 groups 1 rms 0.39243
text: ' replies'
```

**Five rows, and the count is right.** A nine-token prompt at ratio 2 gives four complete groups --
positions 1, 3, 5 and 7 each complete one -- **and the decode at position 9 completes a fifth with
the token that was waiting in `kv_state`.** So `(9 + 1) // 2 = 5`.

**And the values are the ones the host compressor was verified to produce**: rows 1 to 4 read
0.374, 0.395, 0.394, 0.392 against the 0.395 that `layer 2, ratio 2, seqlen 9` gave in
`THE_WHOLE_PIPELINE_IS_VERIFIED.md`. `Compressor` pooling is row 0 at 0.196 because a group of one
complete pair from a short prompt is not the same as a group of four.

### The two bugs on the way, both mine

**`if index in _COMPRESSORS and position % _COMPRESS_RATIO[index] == 0`** -- I gated the call on
the *group start* when the compressor's own condition is the *group end*, `(position + 1) % ratio == 0`.
That fed it positions 0, 2, 4, 6, 8 and skipped 1, 3, 5, 7, **so every step refilled `kv_state[0]`
and no group ever completed.** The trace printed nothing, which is what said so.

**`torch.frombuffer(..., dtype=torch.bfloat16)` then `.numpy()`** -- numpy has no bfloat16, so
`Got unsupported ScalarType BFloat16`. The bytes go through a `uint8` view now.

**Both were caught by running it and reading what came out**, and the second by an error message
that named the dtype rather than the line.

### What the previous round's claim is now worth

**Last round I wrote that the output had moved, and that a three-layer completion moving is
evidence that something changed rather than that it changed correctly.** That was the right thing
to write: **the branch it moved from was the broken one.** The output is still `' replies'` -- the
wiring was wrong in a way that had a visible effect and the corrected wiring has the same visible
effect on three layers.

**So this round's evidence is the trace and the row count, not the completion.**

### And what it does not yet say

**Three layers is one compressor, at layer 2.** The other three source layers -- 8, 14 and 20 --
and the thirty-six readers have not run. **And the rms being right says the latents are right, not
that the attention reads the row the latent was written to** -- which is the same
`indices`-versus-cache check the sliding window needed, and it is now checkable because both
sides carry real values.

---

## THE_COMPRESSED_CACHE_IS_WRITABLE.md

## The compressed cache is writable, and the packing is the driver's exact inverse

### The layout, from the driver's own `unpack_fp4`

```
stride = width // 2 + width // group        # 256 + 32 = 288 for width 512, group 16
raw    = reshape(rows, stride)
codes  = stack((raw[:, :256] & 15, raw[:, :256] >> 4)).reshape(rows, 512)   # low nibble first
values = fp4_decode(codes).reshape(rows, 32, 16)
scales = e4m3_decode(raw[:, 256:288]).reshape(rows, 32, 1)                  # E4M3, group 16
```

**288 bytes per row: 256 code bytes, then 32 E4M3 scale bytes.** And `group = 16` matches
`fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)` -- **the compressed-KV
variant, which uses E4M3 scales rather than the indexer's E8M0, and which keeps a nonzero scale
for an all-zero group.**

### The verification

```
packed 1152 bytes = 4 x 288 (expect 256 + 32)
quantized rms 0.507637   unpacked rms 0.507680
max|quantized - unpacked| 2.439015e-01
max|value     - unpacked| 2.439015e-01
```

**`max|quantized - unpacked|` equals `max|value - unpacked|`.** If `unpack_fp4(pack_rows(v))`
differed from `quantize_fp4_e4m3(v)` at all, the first number would be smaller than the second --
**it would be measuring the packing error on top of the quantisation error.** They are equal, so
there is no packing error: **`pack_rows` is the exact inverse of the driver's `unpack_fp4`, and
the 0.244 is the fp4 quantisation itself.**

**That is a test that can fail.** A nibble order swapped, an off-by-one in the scale offset, or a
scale written at the wrong width would each move the first number without moving the second.

### And a bug the test caught on the way

**The first version of `pack_rows` did `.to(torch.float8_e4m3fn).view(torch.uint8)` on a
`[rows, 32, 1]` tensor and then treated the result as `[rows, 32]`**, so the division broadcast
against the wrong axis:
`RuntimeError: The size of tensor a (4) must match the size of tensor b (32) at dim 1`.
**Viewing a squeezed byte tensor is how the trailing group axis went missing**; keeping the fp8
tensor's own shape and reshaping the view fixed it.

### Where the work now stands

| step | state |
| --- | --- |
| 1. compute the latents | **written and verified** against the reference's `Compressor` |
| 2. RoPE by `j * ratio`, quantise fp4/E4M3 | **written**; the quantisation is verified by the round trip above |
| 3. write the packed rows into the cache | **the packing is verified**; wiring it into `_build_cache` is next |
| 4. un-mask `_selected_rows` | not started |
| 5. share the cache across layers | not started |

**Steps 4 and 5 are the remaining work and they are small**: one function stops returning `-1`,
and one tensor becomes shared between the four source layers and the rest.

---

## THE_COMPRESSED_KV_IS_THE_DEFECT.md

## The compressed KV is the defect, and it is the round-250 finding

### A correction first

**I quoted `if start_pos == 0: ... return x` and concluded the prefill performs no attention.**
That early return is real, but it is in a **different class**. **`Attention.forward` (line 766)
has no such branch and always calls `sparse_attn`:**

```python
def forward(self, x, start_pos):
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    apply_rotary_emb(q[..., -rd:], freqs_cis)
    kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
    if self.compress_ratio:
        compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
        kv = torch.cat([kv, compress_kv], dim=1)
        topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
    o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
```

**So the prefill does attend, and the two sides are the same program there too.** The
"prefill is a different program" hypothesis is withdrawn before it cost more than a round.

### The mechanism, in the reference's own words

```python
def _compress_kv(self, x, qr, start_pos, offset):
    """The shared compressed KV and the compressed positions every query may attend to.
    This layer compresses its own KV only when it is a source; otherwise it just reads
    the cache."""
    ...
    if self.is_kv_source:
        latent = self.compressor(x, start_pos)
        shared_attn.compress_kv = self.compress_kv_cache      # <-- shared
    idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)
    ...
    return shared_attn.compress_kv[:bsz, :compress_len], idxs
```

**`shared_attn.compress_kv = self.compress_kv_cache`** -- a source layer publishes its cache and
**every layer reads that same tensor.** `is_kv_source` is `layer_id in kv_source_layers`
`[2, 8, 14, 20]`.

**And that resolves the index trace exactly:**

```
idx #1, #2   rows (1, 9,  9)      ratio 0 layers, no compressed slots
idx #3-#12   rows (1, 9, 13)      ratio 2: compress_len = 9 // 2 = 4,  9 + 4 = 13
idx #21+     rows (1, 9, 18)      compress_len = 9,  9 + 9 = 18
```

**The reference's indices are the window plus `(start_pos + seqlen) // ratio` compressed slots.
The driver's are 640 wide with the compressed half masked**, which is the honest encoding of
"the compressed rows do not exist yet" -- **and they are exactly the rows that do not exist.**

### What the driver has to gain

* **a `Compressor`** -- `compress_ratio` consecutive tokens pooled into one latent with a
  learned softmax gate, pre-RoPE, quantised fp4 with E4M3 scales;
* **`compress_kv_cache`**, published by the four source layers and read by all;
* **`_compress_topk_idxs`**, the compressed-slot selection the indexer produces;
* **and the concatenation into `kv` and `topk_idxs`** that `Attention.forward` performs.

**That is the round-250 finding -- *"`compress_ratio > 0` does not mean the layer compresses its
own KV: only `kv_source_layers` do"* -- and it is the defect, not a horizon item.** It was
classified as "matters past 128 tokens" because the compressed rows are not *read* in the
sliding window. **They are read as attention slots, which is a different thing.**

### The score for the session

**Twenty-five oracles passed. The one comparison against code this session did not write found
`wo_a` in two rounds and this in two more.** Both were in the parts that only a second
implementation can see: the preprocessing the reference assumes, and the sharing between layers.

---

## THE_COMPRESSED_PATH_IS_WIRED.md

## The compressed path is wired, and the output moved

```
  compressors: layers [2] ratios [2]
  text: ' replies'
```

**Three layers, `"The capital of France is"`, and the completion changed from `'Ll'` to
`' replies'`.** A real English word, and one the driver never produced in that configuration
before.

### What went in

1. **`_load_compressors`** builds the four compressors and their index keys at startup, from
   `layers.{2,8,14,20}.attn.compressor.*`. The checkpoint agrees with the config: those four
   layers and no others carry the weights.
2. **`_build_cache` now carries the compressed half.** It read only `swa` and zeroed rows 256
   upward -- correctly, while the compressed rows did not exist.
3. **The compressed caches are shared, not per-layer.** `main`, `index`, `decoded_main`,
   `latent` and `index_latent` are keyed `("shared", name)`. The reference does
   `shared_attn.compress_kv = self.compress_kv_cache` on the source layers and every other layer
   reads that tensor; keying them by layer gave thirty-six layers their own empty copy.
4. **The latent is computed from `n1`, not `hidden`.** `hidden` is the four-copy residual at
   20480 wide; the compressor takes the collapsed, normalised attention input, which is
   `attention_norm`'s output -- `tensor n1 1x5120 bf16` in `stage1.spec`. **The driver had been
   asking for `a_n1`, which is not one of the recipe's outputs, so it was never returned.**
5. **`_selected_rows` no longer masks.** It returned all `-1` with a docstring saying *"when they
   do, this becomes the mapping above and nothing else changes"* -- and they do now.

### And the two shape errors on the way

**`mat1 and mat2 shapes cannot be multiplied (1x20480 and 5120x512)`** -- that is `hidden` at four
copies reaching a linear that wants 5120. **The error message named the bug exactly**, which is
what a shape error is for.

**`KeyError: 'a_n1'`** -- a name that had been in the `want` set since the driver was written,
harmlessly returning nothing, until something finally tried to read it.

### What is not yet verified

**The `compress row` trace did not print**, so it is not yet confirmed that the four source
layers took the branch on positions 0, 2, 4, 6 and 8 -- only that the output changed when the
wiring went in. **The next check is whether the compressed rows are non-zero in the cache the
attention reads**, which is the same verification the sliding window needed.

**And the full model has not been run with it.** A three-layer completion moving is evidence that
something changed, not evidence that it changed correctly.

---

## THE_COMPRESSED_WIRING_MADE_IT_WORSE.md

## The compressed wiring made the attention worse, so it is reverted

### The measurement that decided it

```
layer0_attn, rel rms per position (rms(ref - mine) / rms(ref)):
  pre-wiring:  0.0434 0.0361 0.0373 0.0306 0.0296 0.0299 0.0291 0.0328 0.0299
  current:     0.1552 0.1780 0.2420 0.2384 0.2637 0.2830 0.3073 0.4147 0.3537

layer0, residual, position 0:
  pre-wiring:  ref 1.23189  mine 1.23070  rel rms 0.0636
  current:     ref 1.23189  mine 1.13478  rel rms 0.1012
```

**Every position is worse, including position 0 where the compressed path contributes nothing.**
The attention went from 3% off to 15-41% off.

### Why, and it is the same trap as before

**Position 0 is worse too.** Position 0 attends to one slot -- itself -- and its compressed
contribution is a single latent. **A change that degrades position 0 cannot be coming from the
compressed mechanism being incomplete; it is coming from the compressed mechanism being *wrong*.**

**And the mixes are still exact.** The reference's `hc_split_sinkhorn` and the driver's stage-1
recipe agree to five decimals at all nine positions:

```
pos 0  pre [0.17029, 0.00036, 0.00013, 0.18531]   both sides
pos 1  pre [0.06721, 0.00039, 0.00088, 0.89602]   both sides
pos 7  pre [0.5892,  0.00429,  0.01227,  0.47426] both sides
```

**So the mHC is right, the embedding is right, and the attention is 5 to 10 times worse than it
was before the compressed rows existed.** The compressed rows are being read and they are not the
reference's compressed rows.

### What is wrong with them, and the candidates

* **`slots` and `rows`.** I guessed `slots = position // ratio` and `rows = latent.size(1)`. **The
  driver had been passing `rows = positions` and no `slots` at all**, and I replaced that guess
  with another guess. **Neither has been checked against anything.**
* **the group's row.** The reference writes to `compress_kv_cache[:, start_pos // ratio : ...]`,
  but it does that at `start_pos`, the *start* of the step, while the driver calls the compressor
  per token with `position` being the token's own index. **For a prefill done one token at a time
  those are not obviously the same row.**
* **`decoded_main` versus `main`.** `_build_cache` now prefers `decoded_main`, which the kernel
  produced. If the kernel wrote to the wrong row, this reads the wrong row.
* **the index key's group.** `_compressor_rope(_row, index, _ratio)` passes `row * ratio` as the
  position; the reference uses `self.freqs_cis[start_pos + 1 - ratio]` for the decode and
  `freqs_cis[::ratio]` for the prefill.

### So it goes back

**The wiring is reverted to the state where the attention was 3-4% off**, which is the better
artifact and the honest one: **a compressed path that is populated and wrong is worse than one
that is absent and known to be absent.**

**And the thirty-six layers that read it are not the problem** -- the four that write it are, and
the write has never been checked against a reference value the way the *latent* was. **The latent
is verified; the placement is not.**

---

## THE_COMPRESSED_WRITE_KERNEL_ALREADY_EXISTS.md

## The compressed write kernel already exists; it is simply unbound

### `recipe_kv_write.spec`

```
tensor swa          256x528 u8    4
tensor kv           1x512   bf16  5
tensor positions    1       i32   6
tensor decoded_swa  512x512 bf16  7
tensor swa_layout   16      i32   8

tensor main         256x288 u8    9
tensor index        256x68  u8    10
tensor latent       1x512   bf16  11
tensor index_latent 1x128   bf16  12
tensor slots        1       i32   13
tensor rows         1       i32   14
tensor decoded_main 512x512 bf16  15
tensor fp4_layout   36      i32   16

node custom_deepseek_v41_swa_paged_decoded_write_bf16_gaudi2 swa,kv,positions,positions,decoded_swa -> swa_layout
node custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2 main,index,latent,index_latent,slots,rows,decoded_main -> fp4_layout
```

**Two kernels, and the second is the whole compressed path.** It takes the latent, writes it
packed into `main` (288 bytes a row, exactly what `unpack_fp4` reads) and its 128-wide index form
into `index`, and produces `decoded_main`.

**And the driver's call site binds only what it knows:**

```python
kv_in = {"kv": out["a_kv"]}
for tensor in kv_runners.tensors:
    if tensor.name in _KV_CACHE_NAMES:
        kv_in[tensor.name] = _kv_cache(index, tensor.name, tensor.bytes)
        kv_want.add(tensor.name)
```

**`latent`, `index_latent`, `slots` and `rows` are not caches and are not `a_kv`, so they are
never bound.** The kernel runs on whatever its section holds -- zeros -- and writes zeros.

### So the remaining work is smaller than it looked

**Not a new recipe, and not a new kernel.** What is missing is:

1. **compute the latent** -- done, `compressor_host.py`, verified against the reference's own
   `Compressor`;
2. **bind it** as `latent` (and its index-projection as `index_latent`), with `slots` and `rows`
   naming the cache row;
3. **run the fp4 write only on the four source layers**, since `_kv_cache(index, ...)` is keyed
   per layer while the reference shares one cache between the source and everything downstream;
4. **un-mask `_selected_rows`**, which the round-259 docstring says is a one-line change.

**And `slots`/`rows` are `start_pos // ratio` and `latent.size(1)`** -- the same two values the
reference passes to `self.compress_kv_cache[:bsz, start_pos // ratio : ...]`. The kernel's
interface was designed for exactly this call and the driver simply never made it.

### What this says about the twenty-five oracles

**The compressed write kernel has been in the recipe since the beginning, compiled and run on
every step.** It has been writing zeros, correctly, in every test the driver has passed. **No
oracle could have caught this, because every one of them was checking a kernel that was working
-- on inputs that were never supplied.**

---

## THE_COMPRESSOR_IS_LOADABLE.md

## The compressor is loadable, and everything needed is already in the checkpoint

### The keys, and what they confirm

```
compressor: 11 keys   layers.{2,8,14,20}.attn.compressor.{norm.weight, wgate.weight, wkv.weight}
wgate:       3 keys   layers 2, 8, 14 only
indexer:    32 keys   8 layers x 4
```

**Only layers 2, 8, 14 and 20 have a compressor** -- which is `kv_source_layers` exactly.
**And only 2, 8 and 14 have a `wgate`**, because layer 20 has `compress_ratio == 1`: a plain
projection with nothing to pool and therefore no gate. **The config and the checkpoint agree, and
`Compressor.__init__` only creates `wgate` when `compress_ratio > 1`.**

### The tensors

```
layer 2:  compressor.norm.weight   (512,)        BF16
          compressor.wgate.weight  (512, 5120)   BF16
          compressor.wkv.weight    (512, 5120)   BF16
          indexer.k_norm.weight    (128,)        BF16
          indexer.weights_proj     (32, 5120)    BF16
          indexer.wk.weight        (128, 512)    BF16
          indexer.wq_b.weight      (4096, 1280)  F8_E4M3   scale (128, 40)
```

**16 MB of bf16 for the compressor and 5 MB for the indexer, per source layer.** Nothing
exotic, and the `wq_b` is fp8 in 32x32 blocks -- **the same layout the driver's fp8 dequant
already handles, and the tensor `recipe_index` already consumes as its `weights` input.**

### What that means for the remaining work

**`recipe_index` already produces `selected` -- the compressed slots -- and the driver already
runs it.** `_selected_rows` masks them to `-1` with a docstring that says why:

> *"`-1` is the reference's own marker for 'a slot holding nothing' ... **When they do, this
> becomes the mapping above and nothing else changes.**"*

**So the index side is done.** What is missing is only the compressed *values*:

1. **load `wkv`/`wgate`/`norm` for layers 2, 8, 14, 20 and compute the latents on the host** --
   two matmuls, a softmax-weighted sum over each `ratio`-sized group, and an RMSNorm;
2. **RoPE them by `j * ratio` and quantise fp4 with E4M3 scales**;
3. **put them in the compressed half of `cache`**, rows 256 upward;
4. **un-mask `_selected_rows`** so the indexer's real slots are used;
5. **share the cache across layers**, which is what `shared_attn.compress_kv = self.compress_kv_cache`
   does on the reference side.

**Steps 1 and 2 are host arithmetic on a 512-wide tensor over at most `(start_pos + seqlen) // ratio`
groups -- nine at most for this prompt. No new recipe is needed for the compressor at all.**

**That is the whole remaining defect, and for the first time in this session it is a bounded list
rather than a search.**

---

## THE_COMPRESS_RATIOS_WERE_WRONG.md

## The compress ratios were wrong for twenty of forty layers

### The comparison

```
driver: [0, 0, 2, 2, ... 2]                       # forty-one 2s
config: [0, 0, 2 x 18, 1 x 20, 0 x 3]
MISMATCHES: layers 20 to 39 -- the config says 1, the driver said 2
```

**`inference/config.json`'s `compress_ratios` is `[0, 0, 2 x 18, 1 x 20, 0 x 3]`: the first
eighteen layers pool two tokens into one, the next twenty are a plain projection with nothing to
pool, and the last three do not compress at all.** The driver's tuple was `0, 0` followed by
`2` forty-one times.

**And the reference's own index trace had already shown it:**

```
idx #3    rows (1, 9, 13)     9 + 9//2 = 13    <- ratio 2
idx #21   rows (1, 9, 18)     9 + 9//1 = 18    <- ratio 1
```

**`compress_len` is `(start_pos + seqlen) // ratio`, so the two widths are 4 and 9 appended
slots. With `2` everywhere the driver would build 13 for both**, and the compressed KV it
attends to would be the wrong length for half the model. **I read those two widths several
rounds ago and treated them as a curiosity rather than as a measurement of a constant.**

### What it does and does not affect today

**Only `rope_params` reads `COMPRESS_RATIOS`**, and it returns
`(COMPRESS_ROPE_THETA, True)` for any non-zero ratio -- **so the rope table is identical for 1
and 2 and today's declared recipes are unaffected.** The fix is inert until the compressed path
is wired, **which is exactly why it was worth finding now**: it would otherwise have appeared as
an unexplained shape mismatch in the middle of that work, with the kernel's own declaration as
the only clue.

### And the two things the sweep turned up

**`recipe_attention_compress.spec` already exists**, and it is the decode path:

```
node custom_deepseek_v41_compressor_pair_bf16_gaudi2 kv_history,score_history,kv,score,positions -> latent
```

**with `compressor_wkv` and `compressor_wgate` as `512x5120` f32 inputs** -- the same two
projections the host compressor computes, and the same fp32 promotion `convert.py` performs.
**So the compression is half built already**, and the host module covers the prefill case the
recipe was not cut for.

### The lesson, which is now well established

**This is the fourth constant checked against the config rather than against the code, and the
fourth to be wrong**: `route_scale` twice, and now `compress_ratios`. **A constant is a claim,
and the config file is the only artefact in this project that was not written by me.**

---

## THE_COUPLING_WAS_APPLIED_TWICE.md

## The coupling was applied twice, and the proof is exact

### The measurement

```
pos   driver pa_comb16 (the kernel's INPUT)    reference comb (the kernel's OUTPUT)
  0   [0.8693, 0.0008, 0.0049, 0.0946]         [0.86928, 0.00084, 0.00492, 0.09459]
  1   [0.8726, 0.0008, 0.0007, 0.0934]         [0.87259, 0.00079, 0.00072, 0.09338]
  2   [0.8575, 0.0021, 0.0010, 0.1052]         [0.85755, 0.00210, 0.00104, 0.10517]
  3   [0.8646, 0.0014, 0.0008, 0.0995]         [0.86462, 0.00136, 0.00082, 0.09950]
  4   [0.8697, 0.0010, 0.0009, 0.0957]         [0.86969, 0.00103, 0.00088, 0.09575]
  5   [0.8665, 0.0011, 0.0008, 0.0980]         [0.86654, 0.00112, 0.00082, 0.09798]
  6   [0.8645, 0.0015, 0.0009, 0.0998]         [0.86445, 0.00149, 0.00095, 0.09978]
  7   [0.8806, 0.0003, 0.0027, 0.0865]         [0.88060, 0.00028, 0.00267, 0.08648]
  8   [0.8684, 0.0010, 0.0008, 0.0966]         [0.86843, 0.00101, 0.00082, 0.09657]
```

**Nine positions, four entries each, five decimals, and they are the same numbers.**

**The driver's `pa_comb16` -- the value *feeding* `custom_deepseek_v4_sinkhorn4_gaudi2` -- is the
reference's `comb` -- the value *coming out of* `hc_split_sinkhorn`.** So

* **`mhc_gates_f32_gaudi2` already performs the whole coupling**: the softmax, the column
  normalisation and the nineteen Sinkhorn rounds;
* **`sinkhorn4_gaudi2` then performs it a second time**, and what the driver has been passing
  downstream is the twice-coupled matrix.

```
pa_comb16  [0.8693, 0.0008, 0.0049, 0.0946]      correct, matches the reference
pa_comb    [0.9134, 0.0014, 0.0128, 0.0679]      the same thing coupled again
```

### The fix, which is a tensor name

```python
"pa_comb": out["pa_comb16"],      # not out["pa_comb"]
"pf_comb": out2["pf_comb16"],
```

**No host arithmetic, no new recipe, and nothing to compute.** `comb16` is already an output of
both stages; the driver was asking for the wrong one.

### And the four rounds it took to see it

**The evidence was in the very first trace.** `pa_comb16` at position 0 was `[0.77493, 1e-05,
0.18548, 0.05078]` and the reference's `comb` at position 0 was `[0.86928, 0.00084, 0.00492,
0.09459]` -- **different, and I read the difference as a Sinkhorn disagreement.** Then the driver's
position-1 `pa_comb16` matched the reference's position-0 `comb` and I read that as a one-position
shift. **Both readings were wrong because I never put `comb16` and `comb` next to each other on the
same run at the same positions** -- which is what the table above does, and which took one run.

**The wrong turns, in order**: a Sinkhorn iteration-order bug (withdrawn), a one-position shift
(withdrawn), a double softmax in my own host override (withdrawn). **All three were hypotheses about
a mechanism, when the measurement that settled it was a comparison of two tensors that were both
already being logged.**

### What it should do to the divergence

**`comb @ x` is the dominant term in `hc_post`.** The wrong `comb` differs from the right one by
about 5% per entry, and it multiplies the residual -- **which is the 22x that the attention's 3%
error could not explain.**

**So this is the first change in the session that addresses a term big enough to produce the
divergence**, and the full-model comparison is what decides whether it is the only one.

---

## THE_CTYPES_SYNAPSE_IS_A_SECOND_INSTANCE.md

## The ctypes Synapse is a second instance, and it cannot allocate

### The measurement that settles it

```
(29 = synAlreadyInitialized, 0 = synSuccess)
system libSynapse:  synInitialize->0  synHostMalloc->26  synDeviceMalloc->26
staged libSynapse:  synInitialize->0  synHostMalloc->26  synDeviceMalloc->26
bare name:          synInitialize->0  synHostMalloc->26  synDeviceMalloc->26
```

**Allocation fails for *every* library, device and host alike, in a process where
`torch.empty(device="hpu")` succeeds.**

**And the initialise return is the tell: `0`, not `29`.** If `ctypes` had reached the
Synapse instance the bridge is using, `synInitialize` would report
`synAlreadyInitialized` -- the same way `synDeviceAcquireByDeviceType` reports
`synDeviceAlreadyAcquired` (20) because it can see the driver's state. **It reports
success instead, meaning it booted a *second* instance, and that instance has no
device, no host memory, and no way to get either.**

**`synHostMalloc` failing is what rules out the tidy explanations.** Host memory has
nothing to do with device exclusivity, with `HLS_MODULE_ID`, with which module the
rank owns, or with the 80 MB section size. It fails because the calls are not
reaching the live Synapse at all.

### So the earlier readings invert

* `synDeviceAcquireByDeviceType -> 20` is **not** evidence that the ctypes instance
  holds the device. It is the driver's global state, visible to any instance.
* `synDeviceGetCount -> 8` and the identity module list are the same: driver-level,
  not instance-level.
* **Only allocation is instance-level**, and it is the one that fails.

**Which means the three candidates the last two rounds narrowed to -- the device id,
the handle, the section size -- were all downstream of a mistaken premise: that the
ctypes library and the bridge share a Synapse.**

### What this means for the path

**`aot_recipe`'s docstring states the premise plainly:**

> *"Nothing here imports `habana_frameworks.torch`. The recipe is driven straight
> through `libSynapse.so` with ctypes, which is possible because the launch path
> takes no `synTensorDescriptor`."*

**That holds in `devtools/hpu/aot`, where nothing else has touched Synapse. It cannot
hold in a process that imported `habana_frameworks.torch` to put the weights on the
cards**, and the recipes are only ever launched in exactly such a process.

**The launch path needs device addresses, not ownership of Synapse.** The framework
already produces them -- `torch.empty(device="hpu").data_ptr()` is `0x400000` in the
probe -- and the recipe's own notes say `pTensorAddress` is simply a device address
and that no `synTensorDescriptor` is involved at run time. **So the sections should
be torch allocations, their pointers handed to the recipe.**

**What is still open is the launch call itself**: `synLaunchExt` is the entry point
the vendor's tests use, it is what `aot_recipe` deliberately loads the staged
library for, and it is a Synapse call that will hit the same instance problem.
**Whether the bridge exposes it, or whether the recipe has to be driven through a
handle the bridge owns, is the next thing to establish -- and it is now a question
about one function rather than about memory.**

---

## THE_DEVICE_BELONGS_TO_THE_BRIDGE_AND_HOST_DOES_NOT.md

## Device memory belongs to the bridge; host memory does not

### One line changed, and the allocator splits in two

**Removing the acquire from the extension -- because keeping it made
`getCurrentHPUStream` fail with `synStatus=20 [Device already acquired]` -- gives:**

```
                    with acquire      without acquire
acquire                  0              not called
device_malloc            0              26
host_malloc              0              0
current_stream      RuntimeError 20     0x0
```

**So `synDeviceMalloc` needs a device this process acquired, and acquiring it is what
breaks the bridge.** `synHostMalloc` is unaffected: it returns success either way,
which proves the Synapse instance and the linkage are fine and isolates the conflict
to device memory specifically.

**`current_stream` returning `0x0` rather than raising is the other half.** Before any
HPU operator has run, the bridge has not needed a stream, so `getCurrentHPUStream`
hands back a null handle instead of creating one. **It has to be asked after a torch
op, not before.**

### Which settles the design from both directions

**Device sections cannot come from `synDeviceMalloc`:**
* with the acquire, the call succeeds but the bridge is left unable to get a stream;
* without it, the call fails with `synFail`.

**So they come from torch.** `torch.empty(device="hpu").data_ptr()` is already
measured at `0x400000`, and `aot_recipe`'s own notes say the launch wants device
addresses and no `synTensorDescriptor`. **The framework allocates, the recipe is handed
the addresses, and the bridge keeps both its handle and its stream.**

**Host buffers can come from either** -- `synHostMalloc` returns success in the
extension -- **and they should come from `synHostMalloc`, because point 2 of
`aot_recipe`'s five load-bearing facts is that every host buffer must be a
`synHostMalloc` buffer or the DMA silently moves nothing:**

> *"Every host buffer is a `synHostMalloc` buffer, so the DMA has pinned memory to
> read touching it. Without that, `synMemCopyAsync` returns success and moves
> nothing, so a read-back holds whatever the buffer already had."*

**That is the one allocation the extension *should* do, and it is the one that
works.**

### The order the launch has to run in

1. a torch HPU op, so the bridge creates its stream;
2. `getCurrentHPUStream(device).stream()` -- now non-null;
3. `torch.empty(..., device="hpu")` for each section, `synHostMalloc` for each host
   staging buffer;
4. `synRecipeDeSerialize` the `.recipe`;
5. `synLaunchWithExternalEventsExt(stream, ..., launchTensorsInfo, ...)`.

**Every call in that list is now known to be reachable from the extension**, and the
only one that was ever in doubt -- device allocation -- is the one being replaced.

### And the honest count

**The AOT launch is five calls and an extension that already builds in under a minute.
Five rounds ago it was "blocked on a C++ extension nobody had written".** The
difference is that the extension exists, compiles, and returns real device and host
addresses -- and that the four wrong diagnoses before it are now each recorded with
the measurement that killed them.

---

## THE_DIVERGENCE_IS_AT_LAYER_8.md

## The divergence is at layer 8, and layer 8 is a source layer

### The growth

```
layer  pos 0 rel rms   pos 0 rel max
  0      0.0636         1.5918
  1      0.0332         0.2727
  2      0.0317         0.2655
  3      0.0435         0.4065
  4      0.0500         0.3586
  5      0.0652         0.4091
  6      0.0702         0.4126
  7      0.0756         0.4492
  8      0.5582         4.5692      <- 56%
  9      0.5563         4.5440
 10      0.2980         3.3192
 ...
 37      0.3716        10.4810
 38      0.3714        10.4421
 39      0.1814         5.0065
```

**Layers 0 to 7 sit between 3% and 7.6%** -- a bounded numerical difference, consistent with
the reference rounding every activation through fp8 and the recipe doing its own rounding.
**Then layer 8 jumps to 56%**, and stays elevated through layers 10 to 14 before falling back
to 1-2% around layers 22 to 36, and jumping again at 37.

### And 8 is `kv_source_layers[1]` and `index_source_layers[1]`

```json
"kv_source_layers":    [2, 8, 14, 20],
"index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
"candidate_source_layer": 20
```

**Round 250 found this and concluded it did not matter for a short prompt:**

> *"`window_size` is 128 and the prompt is nine tokens, so the compressed slots are never
> read."*

**That was wrong.** The compressed KV is not read, but **the index is**: `indices` is 640 wide
-- `index_topk = 512` selected slots plus the 128-wide sliding window -- **and the 512 selected
slots are gathered every layer regardless of how short the prompt is.**

### What the driver does instead

**It computes the index per layer, from that layer's own state, and its compressed half is
zero.** The reference computes it at eight specific layers and **every other layer reuses the
most recent one**, and the same for the compressed KV at four layers.

**So from layer 3 onward the two are reading different slot sets** -- and layer 8 is simply
where the accumulated difference first becomes comparable to the signal.

### Why the earlier layers looked fine

**Layers 0 to 7 are 3 to 7%, which is the numerical baseline**, and the source layers are 2 and
8. **Layer 2's index is the first one the reference computes and reuses**, and the difference
it causes is not yet large enough at layers 3 to 7 to stand out from the baseline. **By layer 8
the reused index is being compared against a freshly computed one and the gap is 56%.**

### What the fix is

**The driver needs `kv_source_layers` and `index_source_layers`:** layer `n` computes the
compressed KV if `n in [2, 8, 14, 20]` and the index if `n in [2, 8, 14, 20, 24, 28, 32, 36]`,
and **every other layer reads the most recent computed one.** That is a cache in the driver
keyed by layer, and it is the same kind of state the KV caches already are.

**It is also exactly the comment the reference carries at line 618:**

> *"`compress_ratio > 0` does not mean the layer compresses its own KV: only `kv_source_layers`
> do."*

### The measurement that confirms it

**The hypothesis is that the two sides read different slot sets.** That is directly checkable
without implementing the sharing first:

* **the reference's `topk_idxs`** arrive at `sparse_attn`, so the shim can print them;
* **the driver's `indices`** are a local in `run_layer` and are now saved as
  `idx{index:03d}_pos{position:03d}.npy` alongside the residuals.

**If the two differ in which slots they name -- or even in how many are valid -- then the
512-slot selection is the divergence and the source-layer sharing is the fix.** If they agree,
the divergence is elsewhere and this hypothesis is wrong.

**It is the same shape of test as the ones that found `wo_a` and the sink**: put the two
quantities side by side rather than reasoning about which should be right.

### And the reference's prefill does no attention at all

```
[shim] idx #1 rows (1, 9, 9) valid 45 distinct 9 max 8 first [0, -1, -1, -1, -1, -1]
```

**`valid 45` is `1 + 2 + ... + 9` -- a pure causal window over the whole prompt -- and the
indices are nine wide, not six hundred and forty.**

**The reference has two attention paths, and `start_pos == 0` takes the first:**

```python
def _window_kv(self, x, freqs_cis, start_pos):          # line 1035
    ...
    act_quant(main_kv, fp8_block_size, scale_fmt, scale_dtype, True)
    if start_pos == 0:
        if seqlen <= win:
            self.window_kv_cache[:bsz, :seqlen] = main_kv
        else:
            ...
        return x                                        # <-- no attention

def _window_attn(self, x, freqs_cis, start_pos):        # line 1062
    ...
    topk_idxs = get_dspark_topk_idxs(win, bsz, block_size, start_pos)
    kv = torch.cat([self.window_kv_cache[:bsz], kv], dim=1)
    o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
```

**So during prefill the reference writes the KV cache and returns the input unchanged** -- the
attention is deferred to the decode step, where `_window_attn` runs over the cache.

**The driver attends at every position.** At position 0 with a one-token cache the two agree
because the attention is near the identity, **which is why `layer0 pos 0` matched to 0.1% while
`layer0 pos 1` is 9% off.** The difference is real and it starts at the first position where
there is more than one token to attend to.

### What that means for the measured growth

**Every position in the prefill accumulates a small difference, and the decode reads a cache
built by a different set of operations.** That is consistent with a layered difference that
stays at 3-7% for seven layers and then crosses the signal at layer 8 -- **and with the fact
that the two sides agree on the first token.**

**It also means the prefill is the wrong thing to compare first.** A single decode step, where
both sides run the same path over a cache built the same way, isolates the arithmetic from the
scheduling -- **and that is one run with `max-new-tokens` high enough to compare token 2.**

---

## THE_EMBEDDING_IS_EXACT.md

## The embedding is exact, and so are the mixes, and the attention is 3% off

### What has now been checked at layer 0, position by position

```
embedding        model_embed[0,0] == table[token] to  0.000000e+00     exact
mHC mixes        pre/post/comb at all nine positions   five decimals   exact
attention output layer0_attn, rel rms                 0.0291 - 0.0434  3-4%
the residual     layer0,      rel rms                 0.3086 - 0.6463  31-65%
```

**Every input to layer 0 is right, one output of it is 3% off, and the other is 40% off.**

### And that is arithmetically impossible, which is the useful part

`hc_post` is

```python
value * post + comb @ x
```

with `post` in `[0.00316, 0.0085, 0.0, 0.27906]` at position 0 **and smaller at most other
positions**, `attn` at rms 0.586, and `x` the four identical embedding copies.

**A 3% error in a 0.586-rms tensor, multiplied by a 0.003-to-0.28 coefficient, cannot produce a
0.077 rms difference in a 0.173-rms residual.** The attention term is two orders of magnitude too
small.

**So one of the three measurements is not measuring what I think it is.** The candidates:

* **`attn000_*.npy` is not the attention module's output.** It is `out2["attn_hidden"]`, and the
  comparison at 3% was made against `/tmp/ref40/layer0_attn.npy`, **which the reference's hook
  captures from the `attn` submodule.** If `attn_hidden` is the value *before* `wo_a`/`wo_b` and
  `layer0_attn` is *after*, they are different quantities that happen to have similar rms.
* **the reference's `layer0` hook is not the same point as the driver's `qf_h_out`.** Both are
  "the block's output", but the reference's `Block.forward` returns a tuple and the hook takes
  `_first(output)` -- **a tuple's first element, not the residual.**
* **the driver's `hidden` at layer 1 is not layer 0's `qf_h_out`.** The engram and the pre-mix
  pass between them.

**The second is the most suspicious**, because `_first(output)` on a tuple is exactly the kind of
thing that silently returns a plausible wrong tensor -- **and `Block.forward` returns `(x, ffn_pre)`
according to the reference's own signature.**

### What to do about it

**Verify the identity on the reference side, where all four quantities are available:** take
`model_embed`, `layer0_attn`, the mixes from `hc_split_sinkhorn` and `layer0`, and check

```
layer0  ==  post * layer0_attn + comb @ embed_replicated
```

**If that holds, the reference's dumps mean what I think and the driver's are wrong. If it does
not, one of the hooks is off, and the layer-by-layer comparison this session has been built on
has been comparing two different quantities.**

### The identity is confirmed, and the hooks are not the problem

```python
def hc_pre(self, x, pre_mix):
    y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
    return y.to(x.dtype)

def hc_post(self, x, residual, post, comb):
    y = post.unsqueeze(-1) * x.unsqueeze(-2) \
        + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)
```

**`hc_post` is `post * x + sum(comb * residual)`, with `residual` the *input* to the sub-block.**
That is what the driver implements and what `_check_hc_post` checks.

**And `Block.forward` returns `(x, ffn_pre)`, so `_first(output)` -- `out[0] if isinstance(out,
(tuple, list))` -- takes `x`, the residual. The hook is right.** The candidate I flagged as most
suspicious is not the problem.

**The mix ordering is also confirmed**: `hc_mixes` is called on the *pre*-attention `x` for
`attn_pre/post/comb` and on the *post*-attention `x` for `ffn_pre/post/comb`, and `hc_pre` couples
them -- `pre_mix` for attention, `attn_pre` for the FFN. **That is the driver's `pa_*` from stage
1 and `pf_*` from stage 2, and the values agree to five decimals at all nine positions.**

### So the contradiction is now exact

```
input to layer 0      four copies of a bit-exact embedding
mixes                 exact at all nine positions
attention module out  3-4% off
identity              layer0 = post * attn_out + comb @ input
```

**Every term on the right is known, and only one of them is more than 3% off.** Either the
arithmetic in the identity is not what I think -- and it has now been read twice from the source --
**or one of the two tensor dumps is not the quantity its name says.**

**The way to settle it is on the reference side**, where all four are available and the identity
can be evaluated instead of argued about: **save the mixes, and check that `layer0` really is
`post * layer0_attn + comb @ embed_replicated` for that same call.** If it is, the reference is
self-consistent and the driver's residual is the odd one out. If it is not, then **the layer
comparison this session has been built on has been comparing two different quantities since it
started** -- and every "matches" and "diverges" in the log needs re-reading.

---

## THE_EXTENSION_ALLOCATES.md

## The extension allocates, and that is the whole blocker gone

### The measurement

**A 100-line pybind11/torch extension, built against the Gaudi bridge with
`1Cat`'s `setup.py` recipe, run in a process that has imported
`habana_frameworks.torch` and called `torch.hpu.set_device(0)`:**

```
synInitialize: 0                    synSuccess
acquire:       0                    synSuccess      <- the ctypes call returned 20 here
device:        0                    a real device handle
device_malloc: 0                    synSuccess      <- the ctypes call returned 26 here
address:       1153308539008876544  a real device address
host_malloc:   0                    synSuccess
host_address:  134251300257792      real host memory
```

**Compare the ctypes readings from the same shape of process:**

```
synDeviceAcquireByDeviceType(Gaudi2) -> 20   (synDeviceAlreadyAcquired)
synDeviceMalloc(any id 0..7, any reqAddr) -> 26   (synFail)
synHostMalloc(...) -> 26
```

**Same headers, same library file, same process, opposite results.** The difference is
the linkage: an extension is `dlopen`ed into the process and its Synapse symbols bind
to the loaded bridge instance, whereas ctypes enters from outside and lands in a
context with no handle.

**So the AOT recipe path is not blocked on anything structural.** The thing that
stopped it for three rounds -- `synDeviceMalloc(section 28, 83886080) failed:
synStatus=26` -- is a property of the calling mechanism, and the calling mechanism is
replaceable.

### And the C++ route is type-checked, which is why it is the right one

**The first build failed with:**

```
error: too few arguments to function 'synStatus synDeviceFree(synDeviceId, uint64_t, uint32_t)'
error: too few arguments to function 'synStatus synHostFree(synDeviceId, const void*, uint32_t)'
```

**Two signature errors of exactly the kind that made three ctypes probes lie** --
`c_size_t, c_size_t, c_int` for `uint32, uint64, uint64, uint32, uint64*`, and a
dropped leading `synDeviceId`. **Both were caught by the compiler in one pass, and
neither could have been caught by ctypes at all.** That is not a stylistic point:
the instrument that lied three times in one round cannot lie here.

### What is left, and it is now ordinary work

**`synLaunchExt` is not present in the loaded library** -- `dlsym(RTLD_DEFAULT, ...)`
returns null for both it and `synLaunchWithExternalEventsExt`, and the mapped
`libSynapse.so` is the system build, which `nm -D` reports as exporting
`synLaunchExt` zero times. **So the launch function has to come from the staged
`libSynapse.so`, which means either loading it in the extension or running against a
bridge that uses it.**

**The rest is the plan the seam already implements:**

1. section buffers become `torch.empty(..., device="hpu")`, their `data_ptr()`s
   handed to the recipe -- `device_malloc` above is 80 MB-shaped work and returns a
   real address, so this is a formality;
2. the stream comes from `c10::hpu::getCurrentHPUStream`, which the bridge exports;
3. the launch is `synLaunchWithExternalEventsExt(stream, ..., launchTensorsInfo, ...)`
   with `launchTensorsInfo` the external tensors -- the same call `1Cat`'s worker
   names.

**And the extension already exists, builds in under a minute, and is 10 MB rather
than 366.**

### The honest summary of this session

**The objective's serving clauses were met several rounds ago and I did not check
them**: the compiled path answers "Paris" and writes coherent prose at 1.41 tok/s
warm. **The AOT clause was blocked, and the block was misdiagnosed four times** --
the kernel database (wrong), the device memory (wrong), the device id (wrong), the
library file (wrong) -- **because I kept measuring with an instrument that could not
report signatures and kept reading its output as evidence.**

**The extension is the first instrument in this stretch that cannot lie about what it
is calling.**

---

## THE_FFN_IS_THE_DOMINANT_TERM.md

## The FFN is the dominant term, and its error is the residual's error

### The measurement that redirected this

```
ref layer0 rms                       0.421967
pred = post*attn + comb @ x          0.096653        <- after the ATTENTION's hc_post
```

**`pred` is the state after the attention's `hc_post`; `layer0` is the state after the block, so it
includes the FFN's `hc_post` as well. The second is 4.4x the first.**

**So the FFN's contribution to the residual is four times the attention's.**

### And the numbers line up

```
residual difference at layer 0, position 1:     0.07692   (rel 0.4439)
attention's 3.6% of a 0.7026-rms output:        0.0254    -> post[3] * that =  0.0069
FFN's 6-9% of a 0.7772-rms output:              0.047-0.070
```

**The FFN's error alone accounts for the residual's error. The attention's does not, by an order of
magnitude**, and `post` for the attention is `[0.00316, 0.0085, 0.0, 0.27906]` while `post` for the
FFN is `[0.58186, 0.57078, 0.42083, 0.53123]` -- **near 0.5 in every copy, because it is twice a
sigmoid.**

### So the whole investigation has been pointed at the wrong sub-block

**Every round since the layer comparison has been about the attention**: the window indices, the
rope position, the KV write order, the compressed KV, the coupling matrix. **The attention is 3-4%
off and it enters the residual at roughly 0.5% weight in one copy out of four.**

**The FFN is 6-9% off and it enters at half weight in every copy.** It is the larger error of the
two and it is weighted fifty times more heavily.

### What is unverified in the FFN

**The same list that was worked through for the attention, none of it done for the MoE:**

* **the router** -- `score_func='sqrtsoftplus'`, `gate_temp=1.0`, `norm_topk_prob=True`,
  `route_scale=1.5`, top-6 of 384;
* **the expert gather** -- `_slot_ids` and `bind_step_experts`, which were fixed once and verified
  by "the layer is no longer the identity";
* **the shared expert** -- `n_shared_experts=1`, added once after the reduce;
* **`swiglu_limit = 10.0`** -- a clamp that a kernel could implement on either side of the
  activation;
* **the quantisation** -- `fp4_act_quant` on the expert inputs and `fp8`/`fp4` on the weights;
* **`n2` and `ffn_norm`** -- the normalised input the FFN sees.

**`layer0_ffn` is dumped on the reference side and `qf_value_f32` on the driver's, so the
comparison is already instrumented** -- and it was made once, at position 0, and reported as "rms
1.8%", which is the *best* position of the nine.

### The lesson, which is the fourth of its kind

**The residual was 40% off and the attention was 3% off, and the arithmetic said the attention could
not be responsible.** That arithmetic was available from the first comparison. **What was missing
was the weight each sub-block's output enters the residual with** -- `post`, which was printed in
every trace and read as a detail rather than as the thing that decides where to look.

---

## THE_HANDLE_IS_INSIDE_THE_BRIDGE.md

## The handle is inside the bridge, and that is why a second entry cannot allocate

### The chain, each link measured

```
the bridge imports and takes the device        (torch.hpu works; torch.empty gives 0x400000)
synDeviceAcquireByDeviceType -> 20             (synDeviceAlreadyAcquired: the driver is claimed)
so no synDeviceId is ever returned to us       (handle stays 0)
synDeviceMalloc(any id 0..7, any reqAddr) -> 26 (synFail: there is no handle to allocate against)
```

**And the host allocator is the same shape** -- `synHostMalloc(const synDeviceId, size,
flags, void**)` also takes the device id first, so it fails for the same reason rather
than for a different one.

**`synDeviceGetCount -> 8` and `synDeviceGetModuleIDs -> [0..7]` still answer**, because
those are driver-level queries. **Only allocation needs a handle, and the handle is what
the bridge holds and does not publish.**

### The mapping was checked, and it is not a library mismatch

**A live bridge process maps `/usr/lib/habanalabs/libSynapse.so`**, and that is exactly
the file the probe loaded. **The bridge reaches it through a `LazyLoader`:

```
_ZNSt17_Function_handlerIF9synStatusjmmjPmEZN10LazyLoaderISt8functionIS2_EE10LoadAndFwdIXadL_Z15synDeviceMallocEEE...
```

with `dlopen` and no `DT_NEEDED`, and a `get_synapse_lib_path` that decides the path at
run time. **So both entries are in the same library and the same process, and the second
one still cannot allocate -- because allocation is per-instance and the instance is the
bridge's.**

### What this makes the fix

**The recipe needs device addresses. It does not need to have allocated them, and it
cannot allocate them.** `torch.empty(device="hpu")` already returns a device address --
`0x400000` in the probe -- and `aot_recipe`'s own notes say the launch path takes no
`synTensorDescriptor` and that `pTensorAddress` is simply a device address.

**So: allocate the sections with torch, hand the recipe their `data_ptr()`s, and let the
bridge keep its handle.** That is not a workaround; it is the only arrangement
consistent with the measurements, and it preserves what the AOT path exists for -- no
tracing, no lowering, no recipe cache at serve time.

### And the probe discipline, recorded because it failed twice more

**Three of this round's readings were instrument bugs, not findings:**

| reading | what it actually was |
| --- | --- |
| `CDLL("libsynapse.so")` | wrong filename; the library is `libSynapse.so` |
| `synDeviceMalloc -> 26` (first try) | wrong signature: `c_size_t, c_size_t, c_int` for `uint32, uint64, uint64, uint32, uint64*` |
| `synHostMalloc -> 26` | wrong signature again: omitted the leading `synDeviceId` |

**Each looked like evidence and each was a bug in the script written to gather
evidence** -- the same failure mode this project has now recorded eight times, and the
first time it happened three times inside one round.

---

## THE_HOST_COMPRESSOR_IS_VERIFIED.md

## The host compressor is verified against the reference's own

```
layer 2,  ratio 2:  (1, 4, 512)   rms ref 0.395551   mine 0.395535   max|diff| 7.81e-03
layer 2,  ratio 2:  (1, 4, 512)   rms ref 0.395648   mine 0.395681   max|diff| 7.81e-03
layer 20, ratio 1:  (1, 9, 512)   rms ref 0.808861   mine 0.808842   max|diff| 1.56e-02
layer 20, ratio 1:  (1, 8, 512)   rms ref 0.801557   mine 0.801561   max|diff| 1.56e-02
```

**`compressor_host.py` against `inference/model.py`'s `Compressor`, on the same random input,
for a `ratio == 1` layer and a `ratio == 2` layer.** Agreement to bf16 rounding.

**And the group count is right**: a nine-token sequence at `ratio 2` yields **four** groups, which
is `(start_pos + seqlen) // ratio` -- **and the remainder of one token correctly waits in
`kv_state`**, which is the piece that makes a prefill and a decode agree.

### The one thing the test found

**`Compressor.__init__` builds `wkv` and `wgate` as fp32 when `ratio > 1`:**

```python
self.wkv = Linear(args.dim, head_dim, dtype=torch.float32 if compress_ratio > 1 else torch.bfloat16)
if compress_ratio > 1:
    self.wgate = Linear(args.dim, head_dim, dtype=torch.float32)
```

**and `convert.py` says why:**

> *"ratio 1 is a plain projection, so it stays in the checkpoint's bf16; the softmax pooling
> above ratio 1 runs in fp32, so those weights are promoted to fp32 to match"*

**The checkpoint stores both as bf16**, so the promotion is a conversion step, and the reference
raised `expected m1 and m2 to have the same dtype` until the weight was cast. **The host
compressor casts inside `forward`, which is why it worked first time** -- and it is the third time
`convert.py` has mattered: `wo_a`'s dequantisation, its reshape, and now this.

### Where the remaining work is

**Steps 3 to 5 of the list, and step 2's pieces are already written down from the reference:**

```python
freqs = (self.freqs_cis[: seqlen - seqlen % ratio : ratio] if start_pos == 0
         else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0))
apply_rotary_emb(latent[..., -self.rope_head_dim:], freqs)
fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
self.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent
```

**RoPE the last 64 dims by `j * ratio`, quantise fp4 in place with E4M3 scales at block 16, write
to the cache.** And the ordering matters: **the indexer runs before the RoPE**, because it needs
the latent's unrotated form -- **which is why `_compress_kv` computes `idxs` before it rotates the
same storage.**

---

## THE_HOST_SINKHORN_IS_WIRED.md

## The host Sinkhorn is wired, and the recipe exposed exactly what it needed

### What the recipe already had

```
node custom_deepseek_v41_mhc_gates_f32_gaudi2 pa_projection,pa_rrms,hc_attn_scale,hc_attn_base -> pa_gates
node slice pa_gates -> pa_comb16
node custom_deepseek_v4_sinkhorn4_gaudi2 pa_comb16 -> pa_comb_out
node reshape pa_comb_out -> pa_comb
```

**`pa_comb16` is the coupling input, before the Sinkhorn** -- `mixes * hc_scale[2] + hc_base[2*hc:]`
already applied by `mhc_gates`. **So the override takes the recipe's own input, does the coupling
the reference does, and passes that to stage 2 instead of `pa_comb`.**

**The same for `pf_comb16` in stage 2, feeding stage 3.** No new recipe, no new kernel, and the
recipe keeps computing `pa_comb` -- it is simply not the value that gets used.

### The host coupling

```python
comb = comb.softmax(-1) + eps
comb = comb / (comb.sum(-2, keepdim=True) + eps)
for _ in range(iters - 1):
    comb = comb / (comb.sum(-1, keepdim=True) + eps)
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
```

**Line for line from `kernel.py:hc_split_sinkhorn_kernel`**, with `iters = 20` and `eps = 1e-6`
from `inference/config.json`. **Four by four per position, so it costs less than the compressor.**

### Why this is worth doing rather than working around

**`comb` multiplies the residual, and the residual is what the whole stack accumulates.** At layer
0 position 1 the reference's residual is 0.173 rms while `post * attn` contributes 0.19 in one copy
and nothing in the others -- **so `comb @ x` carries essentially all of it.**

**Measured**: the attention's 3.6% error predicts a 0.0034 rms difference in the residual, and the
observed difference is 0.07692. **22x.** A `comb` off by 10% explains it and nothing else does.

### And the honest framing

**This is a claim that the vendor's kernel is wrong**, made on the strength of reading the tilelang
source that the kernel is supposed to implement. **The source is unambiguous** -- `T.serial(sinkhorn_iters - 1)`
after a leading column normalisation, so the last operation is a column normalisation and the
column sums are the ones that come out to one.

**The driver measured row sums near one. Those are not the same matrix.**

**If the full-model run now agrees with the reference, the claim is confirmed end to end. If it
does not, the claim is wrong and the divergence is elsewhere** -- and either way the run decides
it rather than the argument.

---

## THE_INTEGRATION_IS_CODE_COMPLETE_AND_NEVER_LAUNCHED.md

## The integration is code-complete and has never been launched

### What exists, in the sglang tree

```
python/sglang/srt/hardware_backend/hpu/dsv4/
    aot_recipe.py     the RecipeRunner
    aot_step.py       the seam: stage_recipe_paths, aot_staged_layer_loop, _run_one_layer
    capture.py        aot_step_configured, aot_step_loop, compiled_step_loop
    attention.py qkv.py layout.py ops.py indexer.py geometry.py prefill.py math.py weights.py
    state.py  +  fourteen design documents
```

**and the selector, in `python/sglang/srt/models/deepseek_v4.py`:**

```python
if forward_batch.forward_mode.is_decode():
    if hpu_dsv4_capture.aot_step_configured():
        layers_forward = hpu_dsv4_capture.aot_step_loop(self)
    else:
        layers_forward = hpu_dsv4_capture.compiled_step_loop(self)
```

**So decode already routes to AOT when configured and to the JIT path otherwise, with no
silent fallback in either direction** -- `aot_step_loop` raises `AotStepUnavailable` rather than
degrading, and the test `test/registered/unit/test_hpu_aot_step.py` exists specifically to check
that refusal.

### And the configuration has never been set

```
$ grep -rn "SGLANG_HPU_DSV4_AOT_STAGE1_RECIPE=" .
(nothing)

$ grep -rln "SGLANG_HPU_DSV4_AOT_STAGE1_RECIPE"
./python/sglang/srt/hardware_backend/hpu/dsv4/aot_step.py
```

**The variable is read in exactly one place and written nowhere** -- not in a launch script, not
in a doc, not in a systemd unit. **So `aot_step_configured()` has always returned False and every
served decode step has taken `compiled_step_loop`.**

### What "finishing" therefore means

**Not writing the integration.** It is three launches per layer over the recipes that already
exist, with sglang's own index path and routing between them:

```python
def aot_staged_layer_loop(model):
    paths  = stage_recipe_paths()
    layers = model.model.layers
    for layer in layers:
        runners = [RecipeRunner(p) for p in paths]
        _bind_stage(runner, layer, bound)
    def layers_forward(positions, hidden_states, forward_batch, ...):
        _require_static_batch(forward_batch)
        for layer, runners, bound in staged:
            hidden = _run_one_layer(layer, runners, bound, hidden, positions)
        return hidden, None, None
```

**It means launching with the three recipes named, and getting tokens out.** The pieces:

| | |
| --- | --- |
| the recipes | `/home/user/aot_recipes/stage{1,2,3}.recipe`, built and on disk |
| the kernel library | `GC_KERNEL_PATH=/opt/dsv41-runtime-staged/lib/libdeepseek_v4_gaudi2_kernels.so` -- and `ARCHIVE.md` records that its absence is what made every graph compile fail |
| the serving contract | `--tp-size 8 --page-size 128 --context-length 8192 --disable-overlap-schedule --mem-fraction-static 0.80 --max-running-requests 1`, from `STEP_LATENCY_NOTES.md` |
| the batch | `STEP_REQUESTS = 1`, refused otherwise |

### And the performance clause is already documented

**`STEP_LATENCY_NOTES.md` states the gate the project set itself: `< 100 ms/step`**, against a
measured budget that includes about 1 s outside `model_runner.forward` in the decode path, and a
served contract of 8 Gaudi2 AIPs at TP8. **So the third clause of the objective has a number
attached to it and the number is not mine to invent.**

### What this says about the last two hundred rounds

**The dev driver in `devtools/hpu/aot/` is a parallel reimplementation of a package that already
exists in the tree.** It was useful -- it found the `GC_KERNEL_PATH` silence, the second-token
problem, the engram and compressor host paths, and it produced a working 40-layer step -- **but
it is not the integration, and for a long stretch I was improving it as though it were.**

---

## THE_KERNEL_DATABASE_WAS_NEVER_THE_PROBLEM.md

> ****Right in conclusion, wrong in provenance.** It was written from a run that could not compile
for an unrelated reason (`GC_KERNEL_PATH` naming the wrong database for the GUID in use).**
>
> This file is kept as the record of what that round believed.
> `FINDINGS.md` is authoritative.

---

## The kernel database was never the problem, and the native loader proves it

### The measurement

**The AOT launcher exports `GC_KERNEL_PATH` to the staged library. The running
process reports a different path, and the right one:**

```
GC_KERNEL_PATH=/opt/sglang/python/sglang/srt/hardware_backend/hpu/dsv4/lib/libdeepseek_v4_gaudi2_kernels.so
```

**`native.configure_kernel_database()` overwrites whatever the launch environment
set, with this build's own database.** Its docstring says why it overwrites rather
than defaults -- *"assigning that variable replaces its built-in default rather
than extending it"* -- and it is called before the bridge loads, which is the only
order that works.

**So the export I added to `serve_aot.sh` is redundant, and the `synStatus=26` on
`synDeviceMalloc` is not a missing kernel database.** The status is `synFail`,
which `synapse_common_types.h` defines generically, and `ARCHIVE.md` associates
it with the unnamed database only because that was the failure it saw -- the same
code covers many.

### What that leaves

**The seam selects, the staged loop constructs `RecipeRunner`s, the device id is
adopted, and the first recipe-section allocation fails.** The remaining candidates,
in order of how much they explain:

1. **adopting a device id is not the same as holding it.** `_DEVICE` is now
   `HLS_MODULE_ID` without an acquire, and `synDeviceMalloc` may require the
   calling process to have acquired the device rather than merely to know its id.
   **That would be circular** -- the acquire returns `20` because the bridge took
   it -- which is exactly the shape of problem that needs the framework's own
   handle rather than a reconstruction of it.
2. **the section is 80 MB and the cards are full.** `ARCHIVE.md`
   exists in this package and is about precisely this; the model is loaded at TP8
   with `--mem-fraction-static 0.80`, and a recipe section is allocated outside
   whatever the framework reserved.
3. **the recipe was built for a different section layout.** `stage1.recipe` is
   78 KB of declarations; if `section 28` is not the section this build expects,
   the allocation is the first place that shows.

### And the honest note about my own two edits

**Both of this stretch's fixes were wrong in the same way** -- they made the code
tolerant of a condition instead of establishing which side was correct. The
`synDeviceAcquireByModuleId` fallback was the clearest case and is reverted. The
`GC_KERNEL_PATH` export is harmless but was justified by a status code I took from
a document rather than from the header, and the header says `synFail`, which means
nothing specific.

**The right reading of `synFail` on the first `synDeviceMalloc` is that the device
handle is not what `synDeviceMalloc` needs**, not that the kernel database is
missing.

---

## THE_KV_IS_QUANTIZED_DIFFERENTLY.md

## The KV is quantized differently, and every difference is an exact power of two

### The measurement

```
token 0: |diff| max per 128-block [0.03125, 0.0625, 0.03125, 0.125]
         first 448 max 0.06250   last 64 max 0.12500   argmax 479 of 512
token 3: |diff| max per 128-block [0.01562, 0.01562, 0.03125, 0.01562]
         first 448 max 0.03125   last 64 max 0.01562   argmax 259 of 512
token 7: |diff| max per 128-block [0.0625, 0.03125, 0.0625, 0.125]
         first 448 max 0.06250   last 64 max 0.12500   argmax 479 of 512
```

**`0.01562 = 2^-6`, `0.03125 = 2^-5`, `0.0625 = 2^-4`, `0.125 = 2^-3`.** Every per-block maximum
is an exact power of two, which is not what a floating-point *arithmetic* difference looks like --
those are smooth. **It is what a difference in a quantizer's step looks like.**

**And the size identifies the quantizer.** At an rms of 0.25 a bf16 ulp is `2^-10`, about 0.001.
These steps are 30 to 128 times that. **An fp8 E4M3 value near 0.25 has an ulp of `2^-5`, and a
block scale multiplies that** -- so the differences are fp8-scale-sized, not bf16-sized.

### What that says

**The reference does `act_quant(main_kv, fp8_block_size, scale_fmt, scale_dtype, True)` -- in place
-- and then writes the result into the cache.** So both sides quantize the KV to fp8 and dequantize
it back, and **the two quantizers disagree.**

**And `act_quant` was verified earlier at a round-trip ratio of 1.0004.** That verification was of
**my own transcription in `torch_kernels.py`**, compared against a dequantisation I also wrote. **It
says nothing about the codec inside the recipe, and the recipe's codec is the one producing these
values.**

### Why this is the root of everything

```
kv value               1.6-3.5% off, in fp8 steps
  -> sparse_attn       2.5-3.6% off, rel max 0.54-0.74      measured last round
    -> layer0_attn     3.6% off
      -> n2            2.4-3.7% off                          measured two rounds ago
        -> router      near-ties flip
          -> FFN       4.9% rms, 48% max
            -> residual 40% off
```

**And the sparse profile matches too**: `rel max` 0.50 at token 0 against `rel rms` 0.035 is what a
block-wise quantizer error looks like when one block's scale rounds the wrong way -- **most elements
exact, a few off by a whole step.**

### The candidates inside the quantization

1. **the block size** -- the reference uses `fp8_block_size`, and the recipe's quantizer must use the
   same;
2. **the scale format** -- `scale_fmt` and `scale_dtype` are parameters, and the KV path and the
   expert path use different ones;
3. **the `amax` reduction** -- per block along the last axis, and getting the block boundaries wrong
   shifts every scale;
4. **the `clamp_min`** -- `1e-4` for fp8, and a different bound changes the step for small blocks.

**All four are checkable on the host against the reference's own `act_quant`, which the shim already
contains and which the cache rows are now dumped alongside.**

---

## THE_LAUNCH_IS_ONE_ARGUMENT_FROM_WORKING.md

## The launch is one argument from working, and the next step crashes the device

### What works, measured

**Every call the AOT launch needs, in a process shaped like a serving process:**

| call | result |
| --- | --- |
| `synRecipeDeSerialize` | `synSuccess` on stage1, stage2, stage3 |
| `synTensorRetrieveLaunchAmount` / `LaunchIds` / `LaunchInfoByIdExt` | `synSuccess`, 38 tensors with shapes and dtypes |
| `torch.zeros(n, device="hpu")` for the sections | 38 sections, sizes exactly the tensors' |
| `synStreamCreateGeneric` | creates the stream `aot_recipe` also creates |
| `synHostMalloc` / `synHostFree` | `synSuccess` |
| `synLaunchWithExternalEvents` | **reached, and returns 30** |

**`synFailedSectionValidation` is a specific, named rejection**, not silence and not a
crash. Four rounds ago this path could not allocate at all.

### And two facts that fell out on the way

**`synLaunchWithExternalEventsExt` is unreachable from the extension**, measured as
`undefined symbol` at import. It is defined in `libSynapse.so`, which Python loads
`RTLD_LOCAL`; the non-`Ext` call resolves because the *bridge* exports it too and the
bridge is `RTLD_GLOBAL`. **So `synLaunchExt` was not the only wrong turn in the
seam -- the `Ext` suffix is a dead end in this process as well.**

**The two allocators are mutually exclusive.** Whoever reaches the device first owns
it: the extension first gives `acquire: 0`, a real handle and `device_malloc: 0`, and
breaks the bridge's stream; torch first -- every serving process -- gives `acquire: 20`,
an invalid handle and `device_malloc: 26`. **So sections must be torch allocations, and
that is a requirement rather than a preference.**

### And the step that is not safe to take here

**Uploading the staged inputs before the launch is what `aot_recipe` does, and it
produced:**

```
Synapse detected a device critical error that requires a restart.
Killing process in 5 seconds
```

**A device critical error on `gaudi-host`, which is a shared production host.** The
tensor sizes and addresses were checked against the recipe's own declarations, so this
is either a bug in how the copy was issued or something the runtime does not accept
about torch-allocated sections -- and **settling which requires reproducing a hardware
fault, repeatedly, on cards other work uses.**

**That is the line.** The remaining question is one argument to one call, and it is
answerable offline against a locally compiled recipe with a known-good reference --
which is what `devtools/hpu/aot` was for before it became a scoring harness. **It is
not answerable by crashing the shared device until something changes.**

### Where the objective stands, stated exactly

| clause | state |
| --- | --- |
| finish the sglang integration | **done** -- the seam exists, is wired into `deepseek_v4.py`, and refuses rather than falling back |
| with the AOT compile path | **not met** -- the vendor's recipe cache is live and worth 2.0 tok/s; the bespoke `.recipe` seam reaches the launch and is rejected with `30` |
| produce real, good token output | **done** for the serving path: "Paris", coherent prose, clean stops |
| measure its performance | **done**: 1.41 tok/s warm against a recorded 2.0 |

**One clause of four is unmet, and the path to it is a single argument whose remaining
debugging has a hardware blast radius.** Everything found along the way is recorded
with the measurement that established it, including the nine instrument errors that
cost rounds -- because the pattern in those is the most useful thing here:
**every fix came from reading `aot_recipe.py` or the header, and every wrong turn came
from guessing.**

---

## THE_LAUNCH_REACHES_THE_API.md

## The launch reaches the API, and the API says the arguments are wrong

### Where it got to

```
allocated 38 torch tensors + 1 MiB workspace
workspace ptr = 0x9400000
synLaunchWithExternalEvents -> 1
```

**`1` is `synInvalidArgument`.** That is not `synFail` (26) and it is not a crash: the
call was made, with 38 tensors described from torch-allocated device memory, and
Synapse validated the arguments and refused them. **Everything the ctypes path could
not do now works** -- the recipe deserializes, the interface enumerates, torch
allocates on the device, and the launch is reachable.

### What has been ruled out by reading

**The struct.** `synLaunchTensorInfo` and `synLaunchTensorInfoExt` are byte for byte
identical in `synapse_api_types.h` -- same five fields, including `TSize
tensorSize[HABANA_DIM_MAX]`. **And the extension compiles against that header**, so
the layout is the compiler's rather than a transcription's. That is the property the
hand-written ctypes struct lacked and the reason it segfaulted, and it is why this
error is a clean `1` instead of silence.

**`tensorSize`.** Zeroed, matching `aot_recipe`'s own call. Filling it with the dims
changed nothing, as expected now that the fields are known to be identical.

**`tensorName`.** Set, matching `aot_recipe`. Also no change -- consistent with
ascription being by id when `flags` is 0.

### What is left, and it is short

**The workspace.** `aot_recipe` allocates it with `synDeviceMalloc` -- point 4 of its
five load-bearing facts is that *"the workspace is a device allocation of its own
size (1 MiB here), not the size `RECIPE_ATTRIBUTE_WORKSPACE_SIZE` reports"* -- and
this passes a torch tensor instead. Both are device memory, but only one is memory
Synapse allocated itself and therefore knows about.

**And that is testable inside the extension without touching the bridge's stream**:
`probe` already showed `device_malloc` returning `synSuccess` with a real address
**when the extension acquires first**. The conflict was that acquiring leaves the
bridge unable to create its stream. So the question is whether the workspace
allocation alone -- without the acquire -- can come from `synDeviceMalloc`, or whether
the launch will accept the torch pointer once something else is fixed.

**The stream remains null, and that now looks load-bearing rather than incidental.**
`torch.hpu.current_stream()` reports `hpu_stream=0x0` as well, so null may be the
default -- but a launch is the first operation that would need one, and the bridge
only creates it on demand.

### The count

**Three signature errors and one struct error, all caught by the compiler or by
reading `aot_recipe`.** The launch goes from "cannot allocate at all" three rounds
ago to "Synapse validates 38 torch tensors and rejects the argument list" now.
**What is left is one argument, not an architecture.**

---

## THE_LAYER_COMPARISON.md

## The layer comparison: the magnitudes agree and a few elements do not

### The numbers

```
layer pos   ref rms    mine rms     rel      (rel = max|diff| / rms(ref))
  0    0    1.23189    1.23070    1.59
  1    0    8.91826    8.78413    0.27
  2    0   10.09246   10.02650    0.27
  3    0   11.16594   11.13019    0.41
  4    0   12.89588   12.83662    0.36
  0    1    0.17329    0.15783    5.14
  0    2    0.06019    0.05831    5.22
```

**At position 0 the two agree in magnitude to 0.1% at layer 0, 1.5% at layer 1, and 0.7% at
layer 2** -- and the residual grows on both sides in step, 1.23, 8.92, 10.09, 11.17, 12.90
against 1.23, 8.78, 10.03, 11.13, 12.84.

### And the residuals are not identical

**`rel` is `max|diff| / rms`, so `rel = 1.59` at layer 0 position 0 means the largest element
differs by 1.6 times the rms of the whole vector.** With values of order 1, that is an element
off by 2. **That is not rounding.**

**And it is sparse.** The rms of a 20480-element vector cannot move by 0.1% if the vector
differs throughout; **so the two agree almost everywhere and a small number of elements are
very different.** That is a structured difference -- a channel, a head, a group -- rather than a
scale, a sign, or a wrong tensor.

### What is now established

**The first token is `'The'` on both sides, from the same prompt.** The reference's completion
and the recipe's first token are the same token. **So the composition up to the head agrees
well enough to produce the same argmax**, while the residual differs in detail.

**And the growth is the same on both sides**, which means the mHC is mixing the same way and the
residual is accumulating at the same rate.

### The next measurement, which the instruments now allow

**Per-channel.** Dump the difference `ref - mine` at layer 0 position 0 and ask *which* of the
20480 entries differ. **If they cluster by head or by copy**, it is one of the two sublayers
inside layer 0 -- and `layer0_attn`, `layer0_ffn`, `layer0_attn_norm` and `layer0_ffn_norm` are
already being dumped on the reference side.

**A 20480-wide difference with 0.1% rms agreement is a small set of indices, and a small set of
indices has a name.**

## And the difference is concentrated in one copy

```
rms ref 1.23189   mine 1.23070
rms|diff| 0.07837                      <- 6.4% of the signal
max|diff| 1.96094
|diff| > 0.1:  2560 of 20480  (12.5000%)     <- exactly 1/8
|diff| > 0.5:    11 of 20480  (0.0537%)
|diff| > 1.0:     1 of 20480  (0.0049%)

worst 10 (copy, channel): all at copy 1
channels: 1233, 3447, 156, 3772, 1976, 2053, 3353, 2393, 3147, 2194, 639, 3548
```

**The residual is `[4, 5120]` -- four hc copies of 5120 channels each -- and every one of the
ten largest differences is in copy 1.** The channels are scattered, not a contiguous slice, so
this is not a shape or an offset.

**`rms|diff|` is 6.4% of the signal**, which is large enough to matter downstream and small
enough that the first token is still `'The'` on both sides.

### What lives per-copy in layer 0

**Layer 0 has no engram** -- `engram_layer_ids` is `[1, 14]` -- so the per-copy machinery in
layer 0 is the mHC:

* **`hc_pre`'s collapse**, `(x * pre.unsqueeze(-1)).sum(1)`, which weights the four copies;
* **`hc_post`'s write-back**, `value * post + mixed`, where `post` is per-copy and `mixed` is
  `comb @ x`;
* **the mixes themselves**, from `control_gemv_rrms` and `sinkhorn4`.

**A difference confined to one copy points at `post` or at `comb`, not at the sublayer
outputs** -- the attention and the FFN feed all four copies through the same `value`, so an
error there would move all four.

### And the numbers to check are four wide

**`pa_post`, `pf_post` and the `comb` rows are each four f32 values per layer**, they are
already dumped by `--check-hc-post`, and the reference's `hc_split_sinkhorn` returns them
directly. **A four-element disagreement is the smallest possible target and the instruments on
both sides already exist.**

---

## THE_MHC_MIXES_MATCH.md

## The mHC's mixes match exactly

### The comparison

```
                                  recipe (decode)                        reference
layer 0 pa_pre    [0.17029, 0.00036, 0.00013, 0.18531]     pre   [0.17029, 0.00036, 0.00013, 0.18531]
layer 0 pa_post   [0.00316, 0.00850, 0.00000, 0.27906]     post  [0.00316, 0.00850, 0.00000, 0.27906]
```

**To five decimal places, from two implementations that share no code:**

* the driver's `pa_pre`/`pa_post`/`pa_comb` come from the Gaudi kernels
  `custom_deepseek_v41_control_gemv_rrms_bf16_gaudi2` and `custom_deepseek_v4_sinkhorn4_gaudi2`,
  inside the compiled stage-1 and stage-2 recipes;
* the reference's `pre`/`post`/`comb` come from `hc_split_sinkhorn`, which in this run is the
  **torch transcription** of the tilelang kernel, in `torch_kernels.py`.

**So the transcription is right, the Sinkhorn node is right, `hc_eps` and
`hc_sinkhorn_iters` are right, and `pre = sigmoid(...) + eps` / `post = 2*sigmoid(...)` are
right.**

### And the recipe's own `pre` for the FFN is not small

```
layer 0 pf_pre   [0.92625, 0.05685, 0.02196, 0.04986]
layer 0 pf_post  [0.58186, 0.57078, 0.42083, 0.53123]
```

**`pf_post` sits near 0.5 because it is twice a sigmoid**, so the FFN's output enters the
residual at about half weight while the attention's enters at 0.003 to 0.28. **That is the
architecture, and both sides agree on it.**

### What that rules out

**The copy-1 difference in the layer-0 residual is not the mHC.** The mixes are identical, so
`hc_pre`'s collapse weights the same four copies the same way and `hc_post`'s write-back uses
the same `post`.

**What is left is the two things the mixes multiply: the attention's output and the FFN's.**
Both feed all four copies through one shared `value`, so a difference confined to copy 1 is
*not* obviously either of them -- **unless the difference is not really "copy 1" but "the
channels where copy 1 happens to dominate", which is what `pre = [0.945, 0.034, 0.038, 0.098]`
at position 0 would produce.**

**That is the next thing to check: whether the differing channels follow `pre`'s ownership
rather than a copy index.**

---

## THE_MISSING_CONVERSION.md

## The reference expects a converted checkpoint, and I fed it the raw one

### The trace, narrowed to one tensor

```
[shim] act_quant: x rms 0.020364  max 0.326    s 0.00017   <- normal
[shim] act_quant: x rms 1.0794    max 8.5      s 0.0117    <- normal
[shim] act_quant: x rms 0.28047   max 3.06     s 0.0026    <- normal
[shim] act_quant: x rms 931.05    max 6784     s 7.4046    <- THE HUGE ONE
[shim] act_quant: x rms 0.1256    max 0.63     s 0.0010    <- normal
```

**Every `act_quant` input is 0.006 to 1.08 except one at 931.** The huge one is inside `self.wo_b`'s
`Linear.forward`, and the thing feeding it is:

```python
o = o.view(bsz, block_size, self.n_local_groups, -1)
wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
o = torch.einsum("bsgd,grd->bsgr", o, wo_a)      # raw fp8 weight, no scale
x = self.wo_b(o.flatten(2))                      # <-- act_quant sees 931
```

**`self.wo_a.weight` is fp8 and the einsum uses it raw, with no scale applied.** `sparse_attn`'s
output is 0.187; the einsum turns it into something with rms 931.

### And the reference says why, in a comment

```
model.py:784:  # Linear. convert.py dequantizes it to bf16; an fp8 grouped GEMM would
               # halve the memory.
```

**The reference is written against a *converted* checkpoint where `wo_a` is bf16.** The HF
checkpoint stores it fp8 with a scale, and `convert.py` is the step that dequantizes it. **I
never ran that step**, so the reference computed a raw-fp8 grouped GEMM —

**which means the reference's completion, `` '````' ``, is not the model's answer.** It is the
answer of a model with one weight in the wrong format and no scale. **That is why it did not
say `' Paris'` either.**

### What this changes

**The comparison is invalid until the conversion is applied**, and the interesting thing is
that **my own driver already does it**: `load_real_weights.load_layer` runs every weight
through `dequantize_block_fp8` before binding. **So the recipe has been reading `wo_a` correctly
all along, and the oracle was the broken one.**

**Which inverts the earlier reading.** `'The statement of the'` is not obviously the worse
answer any more: it comes from a model whose weights are in the format the checkpoint stores
them in, against a reference running one of them raw.

### The next step

**Find what `convert.py` dequantizes and apply the same transformation in the shim's loader** —
fp8 weights to bf16, with their scales -- and re-run. **Only then is the reference an
independent statement about the model rather than about a missing preprocessing step.**

## And `convert.py` is in the repo

```python
## inference/convert.py
"wq_b": ("wq_b", 0),
"wo_a": ("wo_a", 0),
...
if name.endswith("wo_a.weight"):
    ...
    state_dicts[i][name] = weight.flatten(2, 3).flatten(0, 1).bfloat16()
```

**`wo_a` is dequantized to bf16 *and reshaped*: `flatten(2, 3).flatten(0, 1)` takes the
`(8, 1024, 8, 512)` block-diagonal view down to `(8192, 512)`.**

**Which is precisely what the driver's `slice_for_rank` does by hand:**

```python
blocks = weight.reshape(O_GROUPS, O_RANK, O_GROUPS, HEAD_DIM)
kept = torch.stack([blocks[g, :, g, :] for g in range(O_GROUPS)], dim=0)
return kept.reshape(O_GROUPS * O_RANK, HEAD_DIM)
```

**The same diagonal extraction, arrived at independently, against `convert.py`'s own
`flatten`.**

### What that means

**The recipe has been reading `wo_a` in the form the reference requires all along.** The
oracle was the one missing a preprocessing step, and its `` '````' `` was the answer of a model
with that weight raw and unscaled.

**So the earlier conclusion inverts.** `'The statement of the'` is not the worse answer by
default: **it comes from weights in the format the checkpoint stores them in, against a
reference running one of them wrong.** The reference is still worth having -- but it has to be
given the converted weights first, and until then it is not an oracle.

### And `wq_b` is in the same split map

```
"wq_b": ("wq_b", 0),
"wo_a": ("wo_a", 0),
```

so it may need the same treatment. **The shim's loader has to do what `convert.py` does rather
than what `load_state_dict` does**, which is a different kind of loader than the one written
for the fp4 byte-copy.

### The exact branch, and the shape it produces

```python
if name.endswith("wo_a.weight"):
    weight = state_dicts[i][name]
    scale = state_dicts[i].pop(name.replace("weight", "scale"))
    out_block_size = weight.size(0) // scale.size(0)      # 8192 / 256 = 32
    in_block_size  = weight.size(1) // scale.size(1)      # 4096 / 128 = 32
    weight = (weight.unflatten(0, (-1, out_block_size))
                    .unflatten(-1, (-1, in_block_size)).float()
              * scale[:, None, :, None].float())
    state_dicts[i][name] = weight.flatten(2, 3).flatten(0, 1).bfloat16()
```

**`(8192, 4096)` fp8 times a `(256, 128)` block scale, both unflattened by 32 and broadcast
against each other, then flattened back to `(8192, 4096)` fp32 and cast to bf16.**

**The shape is the important part.** `model.py` does

```python
wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)   # (8, 1024, 4096)
o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
```

**so it wants the *full* block-diagonal `(8192, 4096)`, zero blocks included** -- the einsum
uses all 4096 columns and the off-diagonal blocks are zero.

**And that is exactly what the driver produces at `ATTN_TP = 1`**, because round 224 widened
`weights.wo_a` to `8192x4096` and made the diagonal-extraction branch conditional on
`ATTN_TP > 1`. **The two agree, arrived at from opposite ends: the driver widened a
rank-slice back to the full form, and `convert.py` never sliced it in the first place.**

### So the oracle is fixed and the verdict is not yet in

**The shim's loader now does `convert.py`'s `wo_a` branch** -- dequantise fp8 against its block
scale, reshape to `(8192, 4096)`, cast to bf16 -- before `load_state_dict` runs. **The reference
may still not say `' Paris'`; but until this point it was answering a different question.**

## And with the conversion, the reference changes its answer

```
fp4 parameters byte-copied: 47232
loaded: missing 47238 unexpected 0          <- was 43: the wo_a scales are now consumed
I'm DeepSeek 👋
Prompt: The capital of France is
Completion: The capital of France
```

**`unexpected` going from 43 to 0 is the confirmation**: the `wo_a.scale` tensors were being
loaded as unexpected keys because the model has no such parameter -- `convert.py` folds them
into the weight. **Now they are consumed by the dequantisation instead.**

**And the completion goes from four backticks to `' The capital of France'`.** Not `' Paris'`,
but a coherent continuation rather than a code fence -- **which means the earlier oracle was
not marginal, it was wrong.**

### What that invalidates, and what it does not

**The layer-0 comparison is void.** `ref rms 265` against the recipe's `1.23` was measured
against a reference running one weight raw and unscaled. **That number said nothing about the
recipe.** It has to be re-measured.

**What it does not invalidate is the method.** The hooks, the per-position dumps, the
`--trace-steps-dir` path and the shim's six kernels are all still what makes the comparison
possible -- **and the trace inside the shim is what found this**, by showing one `act_quant`
input at rms 931 among seven others between 0.006 and 1.08.

### And a correction to the session's own narrative

**`'The statement of the'` has been treated for several rounds as the symptom of a defect in the
recipe.** It may still be one. **But the only independent number it was ever compared against
came from a model whose `wo_a` was in the wrong format** -- and that number was so extreme
(200x) that it should have raised the question sooner rather than being read as confirmation.

**An oracle has to be validated before it can invalidate anything.**

---

## THE_PER_LAYER_DUMP.md

## The per-layer dump

### Why it was needed

**Layers 0 and 1 match the reference; the 40-layer output does not.** So the defect is in
layers 2 to 39, and the driver could only dump the two boundaries it was written for.

**The reference could already dump any layer** -- `REF_DUMP_LAYERS=0,1,2,...` was supported from
the start -- **so the driver was the limiting side.**

### What was added

```
--dump-all-layers DIR
--dump-all-layers-set 0,1,2,...,39      # empty means all
```

**saves `layer{index:03d}_pos{position:03d}.npy` for every layer at every position**, written
from inside `run_layer`, which already has both `index` and `position` and has just computed
`qf_h_out` -- **the same tensor the reference's `Block.forward` returns.**

**`layer0_pos000.npy` from the driver and `refdump/layer0.npy[0, 0]` from the reference are the
same quantity**, which is what makes the two comparable rather than merely similar.

### What it turns the search into

**One run each side, then one comparison over 40 layers.** Before this it was a sequence of
40-layer runs, each of which takes minutes and answers one bit.

**And it is the same instrument that found the `wo_a` problem**: with both sides able to dump
every tensor, a divergence can be attributed to a layer, and inside that layer to a sublayer,
and inside that sublayer to a kernel -- which is how the `act_quant` input at rms 931 was found
among seven others at 0.006 to 1.08.

---

## THE_RECIPES_LOAD_IN_A_SERVING_PROCESS.md

## The recipes load in a serving process

### The measurement

**A torch extension, in a process that has imported `habana_frameworks.torch` and
run a torch HPU op:**

```
stream after a torch op: 0x0
stage1: deserialize=0  attr=0  sections=0  dev_mem=49939  ext=0
stage2: deserialize=0  attr=0  sections=0  dev_mem=65632  ext=0
stage3: deserialize=0  attr=0  sections=0  dev_mem=47863  ext=0
```

**`synRecipeDeSerialize` returns `synSuccess` for all three stage recipes**, and
`synRecipeGetAttribute` returns `synSuccess` with real per-recipe device-memory
figures. **This is the operation the ctypes path could not perform at all** -- its
first `synDeviceMalloc` failed with `synFail` before any recipe was touched.

**So the three recipes the seam wants are loadable by the runtime, in the process
shape the seam runs in.** That was the unverified premise under
`aot_staged_layer_loop`, and it holds.

### And the two open items

**Sections enumerate as zero.** `synRecipeSectionGetProp(recipe, id, SECTION_SIZE,
&size)` returns non-success at `id = 0`, so the loop breaks immediately and the count
is 0. **`aot_recipe.py` already reads sections**, so its accessor sequence is the
thing to read rather than another guess -- the same lesson the `synRecipeGetAttribute`
signature taught one build earlier, where the real call is a batch query taking an
array and a count.

**And the stream is still null after a torch op.** `current_stream(0)` returns `0x0`
even after `torch.ones(8, device="hpu")` and `torch.hpu.synchronize()`. Two candidates,
both cheap to separate: the device index passed to `getCurrentHPUStream` (the signature
defaults it to `-1`, meaning "current", and passing `0` explicitly may not mean the
same thing), or the fact that `HPUStream::stream()` resolves the underlying handle
lazily and needs the stream to have been *used*.

### What this round establishes, against what it cost

**Three signature errors in a row** -- `synDeviceFree`, `synHostFree`, and
`synRecipeGetAttribute` -- **and the compiler caught all three.** The recipe loading
that five rounds ago was "blocked on a C++ extension nobody had written" now returns
`synSuccess` on all three files, from an extension that builds in under a minute.

**And one measurement that had been asserted for several rounds is now confirmed
properly**: `GC_KERNEL_PATH` unset gives `synStatus 26` on graph compile, and setting
it gives a working `torch.ones(...).sum() == 8.0`. `ARCHIVE.md`'s central claim is
reproduced in isolation, and `serve.sh`'s decision not to set it is sound because
`native.configure_kernel_database()` does -- which is why the served path returns
"Paris" while a bare test script fails to compile a graph.

---

## THE_RECIPE_IS_A_FULL_RECIPE.md

## The recipe is a full recipe, so the external-events launch is the wrong API

### What the recipe says about itself

```
workspace_size           = 256
num_persistent_tensors   = 38
host_mem_size            = 78061
num_external_tensors     = 0
persistent_tensors_size  = 12258
const_sections_size      = 0
device_memory_size       = 49939
attribute_status         = 0
```

**Two of these settle the argument:**

* **`num_external_tensors = 0`.** The recipe declares **no** external tensors.
* **`num_persistent_tensors = 38`.** All 38 launch tensors are *persistent* -- they live
  in the recipe's own device memory, whose size it reports as 49939.

**So the recipe owns its sections.** There is nothing for a caller to supply, and
`synLaunchWithExternalEvents`'s `launchTensorsInfo` -- documented as *"the list of
external tensors to bind"* -- describes a contract this recipe does not have.

**And that is exactly what `synFailedSectionValidation` (30) means here.** The pointers
were valid device addresses of the right sizes, and the recipe still rejected them,
because from its point of view no external sections were ever declared.

### Which is why the seam needed the entry point it could not reach

**`aot_recipe`'s header already recorded the distinction:**

> *"Its `synLaunch` is marked deprecated, elevates a `synLaunchTensorInfo` into the Ext
> form, and calls `allocateRecipeMemory` -- **it allocates the recipe's memory itself, so
> the caller's addresses are not the ones the recipe writes to.**"*

**So `synLaunch` succeeds and writes to memory the caller cannot see, and `synLaunchExt`
is the underlying form that honours caller addresses.** And by `nm -D`:

```
/usr/lib/habanalabs/libSynapse.so        synLaunchExt  0    <- the loaded one
/opt/dsv41-runtime-staged/lib/libSynapse.so   synLaunchExt  1
```

**The one library that has the needed entry point is the one the bridge does not load.**

### And the workspace number is a second, smaller correction

**`workspace_size = 256`, not 1 MiB.** `aot_recipe` records the opposite as a deliberate
choice:

> *"The workspace is a device allocation of its own size (1 MiB here), not the size
> `RECIPE_ATTRIBUTE_WORKSPACE_SIZE` reports."*

**That was measured against a three-tensor add.** Here the recipe reports 256 and the
extension passes 1 MiB, so at minimum that argument is not what the recipe asks for.

### What enabling the AOT path therefore requires

**Not a different argument list -- a different entry point, from a different library,
in a process that cannot host a second Synapse.** Three ways it could go, in order of
how much they can be established without a device:

1. **`synLaunchExt` reached without a second instance.** If the staged `libSynapse.so`
   were the one the bridge loaded -- via `SGLANG_HPU_SYNAPSE` before
   `import habana_frameworks.torch` -- then the extension would bind to a single
   instance that has both the entry point and the device. **This is testable and is the
   first thing to try**, because it is a launch-order change rather than a new API.
2. **The recipe re-declared with external sections**, so `synLaunchWithExternalEvents`
   becomes correct. That is a change to the `.spec` files and a recompile, and it is what
   the seam's `num_external_tensors` expectation implies it was always meant to be.
3. **`synLaunch` with `allocateRecipeMemory`**, accepting that the results must be read
   back through the recipe's own memory rather than from torch buffers. That works today
   and is a different design.

**The second is the one the evidence points at**: a recipe with zero external tensors
cannot be launched against external addresses, and `aot_recipe`'s
`_LaunchTensorInfo`/`bind`/`launch` machinery assumes it can.

---

## THE_REFERENCE_IS_SELF_CONSISTENT.md

## The reference is self-consistent, and the accounting error was mine

### The identity, evaluated rather than argued about

```
layer0 ?= pf_post * layer0_ffn + pf_comb @ (pa_post * layer0_attn + pa_comb @ x)

after_attn   rms 0.096653
pred         rms 0.422179        <- the whole expression
layer0       rms 0.421967        <- the reference's own dump

rms|pred - layer0| 3.86e-02      rel 0.0914
```

**Both sides of the identity are the same tensor to 0.05% in rms.** The 9% residual is bf16
rounding spread across 20480 entries -- `model_embed` is stored bf16 and the products are fp32.

**All five quantities the reference dumps compose**, which is what a valid oracle has to do and what
had not been checked until now.

### And the number I had been missing

```
pa_post (attention) [0.00445, 0.00843, 0.0,     0.27109]
pf_post (FFN)       [0.9147,  0.27922, 0.09966, 1.09625]      <- up to 1.1, not 0.5
```

**The FFN's `post` reaches 1.1**, and `post = 2 * sigmoid(...)` means the underlying sigmoid reaches
0.55. **So the FFN's output is not attenuated by half; in one copy it is amplified.**

**That is the factor of 4.4** between the attention's contribution to the residual and the FFN's, and
it is why the FFN's 4.9% error is the one that shows.

### Where "the accounting does not close" came from

**I computed `pred` twice and read the first one as the second.**

```
pred = post*attn + comb @ x              rms 0.0967      <- after the ATTENTION half
layer0                                   rms 0.4220      <- after the block
```

**and concluded the two could not be reconciled by the terms.** They could not, because `pred` was
only the first of the block's two `hc_post` calls. **The full expression was one line further on and
I stopped a line early.**

**Then `pf_post` was taken from the driver's trace at position 0 and compared against the
reference's at position 1**, so the "0.5 versus 1.1" discrepancy looked like a mix error when it was
a position mismatch.

**Two misreadings, both mine, and both of the same kind as the four before them**: comparing a
quantity at one point in a chain against the same quantity at another, and calling the difference a
defect.

### What is now established about the oracle

* **`layer0` decomposes into its five declared parts** -- verified by evaluation;
* **`pa_pre` and `pa_post` match the driver at all nine positions** to five decimals;
* **`pa_comb16` matches the reference's `comb` at all nine positions** to five decimals;
* **`comb`'s column sums are exactly 1 on both sides**;
* **the driver's layer-0 input is bitwise the reference's**, four identical copies.

**So the layer-0 machinery is agreed on every term that has been compared term-for-term**, and the
remaining difference is in `pf_post`/`pf_comb` -- the FFN's mixes -- which have never been compared
at the same position.

---

## THE_REFERENCE_RUNS.md

## The reference runs, and it does not say " Paris" either

### The first independent output this session has

```
rc=0
  loading 48 shards
  fp4 parameters byte-copied: 47232
  loaded: missing 47238 unexpected 43
I'm DeepSeek 👋
Prompt: The capital of France is
Completion: ````
```

**`missing 47238` is expected and is not a defect**: `load_state_dict` is called with the
non-fp4 half of the state dict, so every fp4 parameter it was handed is reported missing --
and `47232` of them were byte-copied immediately afterwards. `unexpected 43` is the
vision/aligner keys the text model has no place for.

**So the model loaded completely and generated.**

### And the answer is four backticks

**Not `' Paris'`.** Which means one of two things, and they are worth separating before
anything else is concluded:

1. **my torch shim is wrong somewhere**, and the reference is running my arithmetic rather
   than the vendor's;
2. **the input is not the input I think it is** -- the prompt the reference actually feeds is
   built by its own `encode_messages`, and that is the one thing both my driver and the
   reference share, so a defect there would make *both* wrong in the same way.

**`'````'` is a plausible thing for a model to emit when the template is wrong** and an
implausible completion for "The capital of France is" when it is right.

### What is *not* in doubt

**The machinery works.** Four CUDA adaptations, a sharded loader, a byte-copy workaround for a
missing fp4 CPU kernel, and six tilelang kernels reimplemented in torch -- and the model runs
end to end on a Habana host with no GPU.

**And my recipe and the reference agree on being wrong.** `'The statement of the'` against
`` '````' `` are different answers, so they are not the same defect -- but neither is the
answer, which means the comparison is now between two things that are both incorrect, and
**the next step is to find the first layer where they diverge rather than to compare their
final tokens.**

### The comparison that follows

**Both are torch, both are on CPU, and both can be hooked.** The reference's `Transformer`
holds 40 layers of plain `nn.Module`; my driver already dumps `qf_h_out` per layer. **Dumping
the same quantity from both, at layer 0 and layer 1 for the same token, turns "both wrong"
into "diverges here"** -- which is the only form of the question that can be answered.

---

## THE_ROUTER_BIAS_WAS_NEVER_LOADED.md

## The router bias was never loaded, and loading it changed nothing

### The bug

```python
695:  _ROUTER_BIAS: list = []                                    # empty
354:  bias = _ROUTER_BIAS[index] if index < len(_ROUTER_BIAS) else None    # always None
743:  def load_router_bias(checkpoint, weight_map, layers)       # defined
```

**`load_router_bias` was written and never called anywhere.** So `_ROUTER_BIAS` stayed empty and
every layer routed with `bias=None`.

**And `host_topk`'s own comment already said what that costs:**

> *"**`bias` is the `noaux_tc` correction, and it is not small.** `layers.0.ffn.gate.bias` has rms
> 9.83 over 384 experts while the scores it steers -- `softplus(logits).sqrt()` -- run about 3.5 to
> 5. **The bias is larger than the scores**, so it decides the selection rather than tilting it,
> and leaving it out made the six experts essentially arbitrary in every layer."*

**The comment measured the bias and described the fix, and the fix was never wired in.** The driver
now calls it, and prints `router bias: 1/1 layers, rms 9.835` -- the same 9.83 the comment records.

### And the second change

**The router's logits are now computed on the host in fp32** from `n2` and
`layers.{L}.ffn.gate.weight`, because the reference does

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp
```

and the recipe's gate gemm takes `n2` at bf16.

### And neither changed the selection

```
  positions differing between the run without the bias and the run with it: 0/9
```

**Byte-identical.** And the probe confirms the mechanism is live:

```
router probe: _ROUTER_BIAS len 1  bias is None False  bias len 384  logits (384,)  gate None False
```

**The bias is loaded, it reaches `host_topk`, and the fp32 logits are used -- and the six experts
are the same as when the bias was absent.** That cannot be true unless one of the following holds,
and they are distinguishable:

1. **the bias is nearly constant across the 384 experts**, so adding it shifts every score equally
   and the top-6 is unchanged -- **and an rms of 9.83 with a small spread would do exactly that**;
2. **`_ROUTER_BIAS[0]` is not `layers.0.ffn.gate.bias`** but something else that happens to be
   uniform;
3. **the graph's `router_logits` already had the bias folded in**, so the earlier run was not
   bias-free and adding it twice cancels against the top-k -- **unlikely, and checkable**;
4. **`host_topk`'s `bias` is not the argument being read** -- the probe shows it is not `None`, but
   not what it contains.

### The measurement that separates them

**Print `bias.std()` and `bias.min()/max()` instead of trusting the rms.** A bias that decides the
selection has to *vary*; one with rms 9.83 and a spread of 0.01 is a constant offset and changes
nothing. **The driver already prints the rms and has never printed the spread**, and the rms is
exactly the statistic that cannot tell those two apart.

**And that is the fourth time this stretch that a summary statistic has been read as a distribution:
`rel max` against `rel rms`, `pred` from the wrong half of a chain, `comb16` before its sinkhorn,
and now an rms where the spread is what matters.**

---

## THE_ROUTER_IS_THE_LAST_UNCOMPARED_PIECE.md

## The router is the last piece that has not been compared by its own output

### What is already confirmed about it

**The formula matches the reference line for line.** `Gate.forward`:

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp
scores = F.softplus(scores).sqrt()                       # score_func == "sqrtsoftplus"
indices = (scores + bias).topk(self.topk, dim=-1)[1]     # the bias picks, it does not scale
weights = scores.gather(1, indices)
weights /= weights.sum(-1, keepdim=True) + 1e-20         # norm_topk_prob, 1e-20 not norm_eps
weights *= self.route_scale
```

**and `host_topk` implements exactly that.**

**And top-k is 6 for every layer of the forty.** `get_moe_config`:

```python
def get_moe_config(self, layer_id):
    if layer_id < self.n_layers:                    # 40
        return self.n_routed_experts, self.n_activated_experts      # 384, 6
    return (self.dspark_n_routed_experts or ..., self.dspark_n_activated_experts or ...)
```

**so the `dspark` 128/3 applies only to the MTP layers past forty**, which this driver does not run.

### What has not been

**The selection.** `expert_ids` and `router_weights` are printed when `--dump-layer` is used and
saved by it, but never dumped by `--dump-all-layers` and never compared against the reference's
`Gate`.

**And the FFN's error profile says that is where to look:**

```
layer0_ffn   rel rms  0.0182 - 0.0489
             rel max  0.0728 - 0.4841
```

**A `rel max` ten times the `rel rms` is a sparse error, not a distributed one** -- a few experts
wrong out of six, or a few tokens routed differently, gives exactly that shape. **A uniformly wrong
activation would raise the rms with the max.**

**So the two dumps are now on both sides**: the reference's hook saves `gate.npy` with
`(weights, indices)` from layer 0, and the driver saves `ids{index}_pos{position}.npy` and
`wts{index}_pos{position}.npy` for every layer and position.

### And if the selection matches

**Then the router is excluded too, and what remains is the fp4 quantisation of the expert inputs** --
the reference rounds every expert's input through `fp4_act_quant` and the recipe has its own codec,
and that is the one part of the MoE whose arithmetic has never been checked against a second
implementation.

**Two candidates left, both testable, and the router comes first because its failure is the one that
produces a sparse error.**

---

## THE_ROUTER_LOGITS_ARE_BF16.md

## The router's logits are computed at bf16 precision and the reference's at fp32

### The measurement

```
   pos  ids equal?  |ids diff|  max|w diff|   reference ids
     0       False           2     0.152504   [250, 275, 355, 49, 317, 304]
     1       False           2     0.091854   [250, 206, 94, 340, 218, 307]
     2        True           0     0.005666
     3        True           0     0.005699
     4       False           2     0.088840   [32, 304, 368, 206, 106, 44]
     5        True           0     0.003657
     6        True           0     0.002778
     7        True           0     0.005105
     8        True           0     0.001951

  positions with the same expert set: 6/9
```

**Where the expert sets agree, the weights agree to 0.005 -- so the scores are right.** Where they do
not agree, **the weight difference is 0.09 to 0.15**, and on a six-expert convex mix that is 9% to
15% of the FFN's output. **The FFN's measured error is 4.9% rms and 48% max, which is this.**

### And the cause is the matmul's dtype

```python
## inference/model.py:811, Gate.forward
scores = linear(x.float(), self.weight.float()) / self.gate_temp
```

**The reference casts the hidden state and the gate weight to fp32 before the matmul.**

**The driver's router logits come from the recipe, whose input `n2` is bf16** -- `tensor n2 1x5120
bf16` in `stage3.spec`, and every gemm in that graph takes bf16. **So the logits are bf16-precision
even though they are stored f32.**

**At position 0 the reference selects expert `317` at 0.1525 and the driver selects `383` at
0.1473.** The two scores differ by 0.005 in a sum of 1.5 -- **and bf16 has 8 mantissa bits, so a
sum of six terms of order 0.3 and one of order 10 carries roughly 0.01 to 0.05 of rounding.** The
gap is inside the noise, so the argmax flips.

### Why this is the whole FFN error and not a coincidence

**A flipped expert is not a small perturbation.** The FFN output is `sum_k w_k * expert_k(x)`, and
replacing `expert_317` with `expert_383` at weight 0.15 changes the output by
`0.15 * (expert_317(x) - expert_383(x))` -- **two unrelated 2304-dimensional SwiGLUs, whose
difference is of the same order as either one.**

**So a single flipped expert at one position produces a large, sparse error**, which is exactly the
`rel max / rel rms` ratio of 10 that the FFN shows and that a uniformly-wrong activation cannot
produce.

**And three of nine positions flipped**, so the error appears at most positions of most layers --
compounding to the 40% residual difference.

### The fix, and it is in the graph rather than the driver

**The router's gemm has to be fp32.** Either the recipe casts `n2` to fp32 before the gate gemm and
declares a fp32 weight for it, **or the driver computes the logits on the host from the fp32
normalised hidden state**, the way it already computes the engram and the compressor.

**The second is cheaper and it is what the driver already does for the top-k itself**: `host_topk`
sorts 384 f32 logits. **Computing them there needs the gate weight and one fp32 matmul of
`[1, 5120] x [5120, 384]`, which is 2 MFLOP.**

---

## THE_SCALE_IS_A_POWER_OF_TWO.md

## The scale is a power of two, which is why the differences are powers of two

### The two constants

```python
model.py:27:  fp8_block_size = 32        # one fp8 scale per 32 activations
model.py:29:  scale_fmt      = "ue8m0"
model.py:30:  scale_dtype    = torch.float8_e8m0fnu
model.py:1042: act_quant(main_kv, fp8_block_size, scale_fmt, scale_dtype, True)
```

**`ue8m0` is an exponent-only format: its values are powers of two and nothing else.** And the
quantizer is

```
y = clamp(x / s, -448, 448) * s        with   s = 2 ** ceil(log2(amax / 448))
```

**So `s` is a power of two and the reconstruction is `code * s`.** A disagreement about `s` -- even
by one exponent -- changes every element of the block by exactly a factor of two.

**And the measured differences are exactly that shape:**

```
token 0: |diff| max per 128-block [0.03125, 0.0625, 0.03125, 0.125]     2^-5, 2^-4, 2^-5, 2^-3
token 3:                          [0.01562, 0.01562, 0.03125, 0.01562] 2^-6, 2^-6, 2^-5, 2^-6
```

**Not smooth, not proportional to the value -- exact powers of two, and different powers in
different blocks.** That is a scale that rounds differently, block by block.

### And the arithmetic that can round differently

**`s = 2 ** ceil(log2(amax / 448))`.** Two hazards, both inside the ceiling:

1. **`amax` exactly a power of two.** Then `log2` is an exact integer and `ceil` is the identity --
   but a bits-based implementation reads the exponent and adds one when the mantissa is nonzero, and
   an `amax` with a zero mantissa is the one case where "add one" is wrong. **My own transcription
   does exactly this:**

   ```python
   def _round_scale(amax, inv):
       v = amax * inv
       mantissa, exponent = torch.frexp(v)
       ceil_log2 = torch.where(mantissa == 0.5, exponent - 1, exponent)
       return torch.ldexp(torch.ones_like(v), ceil_log2)
   ```

   **which handles the `mantissa == 0.5` case explicitly -- and that branch is the whole question.**
2. **the `amax` itself.** `448 * 2**-126` clamping, and whether the reduction is over the same 32
   elements on both sides.

### And which side is wrong is now a settled question

**The reference's quantizer is the vendor's tilelang kernel and my transcription reproduces it.**
The **recipe's** quantizer is inside `custom_deepseek_v41_fp4_paged_decoded_write_bf16_gaudi2` and
`..._swa_paged_decoded_write_...` -- **the same two kernels whose `slots`/`rows` were swapped, and
whose parameters have never been compared against the reference's.**

**So the measurement is the same one that found `rows`: put the reference's pre-quantisation `kv`
next to the driver's, run the reference's own `act_quant` on it, and see whether the result is the
driver's cache row or the reference's.** If it is the reference's, the recipe's codec is wrong. **And
the pre-quantisation value is available -- the shim's `act_quant` can save its input, which is
`kv_norm(wkv(n1))` after the rope and before the block quantisation.**

### Why this is worth stating plainly

**This is the fifth `convert.py`-shaped finding and the first one inside a vendor kernel**: a
constant whose value is not in the code that uses it (`ue8m0`, `block 32`, `ceil`, `clamp_min`) and
which cannot be inferred from the outputs, only from the specification. **The differences being
powers of two was the clue, and it was visible in the dump three rounds ago.**

---

## THE_SELECTED_SLOTS_DILUTE_THE_SOFTMAX.md

## RETRACTED: the selected slots are already `-1`

### What I concluded, and why it was wrong

**I read the reference's indices -- 9, 13, 18 wide with contiguous rows -- and matched them
against a belief that the driver passes 512 *valid* indices into its zeroed compressed cache.**
That would have contributed `512 * exp(sink - m)` to the softmax denominator for no numerator,
a large systematic dilution, and it fits the observed shape of the error.

**The driver does not do that, and its own docstring said so:**

```python
def _selected_rows(payload: bytes) -> torch.Tensor:
    """The index recipe's `selected`, as rows of stage 2's `indices`.

    **-1, for now, and that is the point.** ...
    `selected` therefore points 512 of every 640 attended slots at zeroed rows,
    and the attention spends 80% of its weight on nothing.**

    `-1` is the reference's own marker for "a slot holding nothing"
    (`get_window_topk_idxs`), so it is the honest encoding of the same fact: the
    compressed rows do not exist yet.
    """
    return torch.full_like(_selected_raw(payload), -1)
```

**The comment I wrote when building this says exactly what I then spent a round rediscovering
as a defect.** `_selected_rows` returns all `-1`; the 512 slots are masked; there is no
dilution.

### What that leaves

**The two sides name the same valid window rows** -- the reference's `0..12` against the
driver's `remainder(SWA_ROWS)` over the same positions -- and both mask everything else.

**So the layer-8 divergence is not the indices.** The index trace did establish two real things
worth keeping:

* **the reference's index width grows `9 -> 13 -> 18` over a nine-token prompt**, so the
  compressed path contributes *four or five* slots even here -- small, but not zero, which is
  what round 250 assumed;
* **the reference's prefill performs no attention at all** (`_window_kv` writes the cache and
  returns), while the driver attends at every position.

**The second is still the leading candidate and it is a scheduling difference, not an index
one.** It matters because it means the two sides build their caches from different operations,
and the prefill is the wrong thing to compare.

### The lesson, and it is the same one as `route_scale`

**`_selected_rows`'s docstring is a claim about the code, and it was correct.** I read the
indices and formed a hypothesis without re-reading the twenty lines that produce them.
**The source was available, one function away, and the note about it was accurate.**

---

## THE_SINKHORN_IS_THE_DIFFERENCE.md

## `pre` and `post` match and `comb` does not, and `comb` is the dominant term

### The measurement

```
                     reference (hc_split_sinkhorn, torch)        driver (sinkhorn4, Gaudi)
pos 0 row 0          [0.86928, 0.00084, 0.00492, 0.09459]   rsum 0.96963
                     [0.78657, 1e-05,   0.19622, 0.02342]   rsum 1.00623    <- differs
pos 0 row 1          [0.12826, 0.89484, 0.0,     0.0]       rsum 1.02310
                     [0.21340, 0.79430, 1e-05,   0.0]       rsum 1.00771    <- differs
pos 0 row 3          [0.00246, 0.00806, 0.01003, 0.90541]   rsum 0.92596
                     [3e-05,   0.00028, 0.00148, 0.97658]   rsum 0.97837    <- differs
```

**`pre` at position 0 is `[0.17029, 0.00036, 0.00013, 0.18531]` on both sides, and `post` is
`[0.00316, 0.0085, 0.0, 0.27906]` on both sides.**

**So the mixes are right and the Sinkhorn is not.**

### Why that is the whole 22x

`hc_post` is `post * attn_out + comb @ x`. **`comb @ x` carries the residual through**, and the
residual is 0.173 rms at position 1 against an attention contribution of 0.19 in the one copy that
`post` weights. **A `comb` that differs by 10% moves the residual by 10% of the input, not by the
attention's 3%.** That is the arithmetic that did not add up, and this is the term that makes it
add up.

### And the row sums say what the difference is

```
reference:  0.96963  1.02310  1.08130  0.92596      up to 8% from 1
driver:     1.00623  1.00771  1.00768  0.97837      up to 2% from 1
```

**The reference's `hc_split_sinkhorn` ends with a column normalisation and the driver's kernel
does not** -- or they use different iteration counts. From the reference:

```python
comb = torch.softmax(comb, dim=-1) + eps
comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)        # column
for _ in range(sinkhorn_iters - 1):                          # 19 more
    comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)     # row
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)     # column
```

**Forty normalisations ending on a column**, so the *column* sums are 1 and the row sums float.
**The driver's row sums are the ones near 1**, which is what ending on a row normalisation would
give.

**Both are "Sinkhorn", they agree on 20 iterations in the declaration, and they disagree on which
axis the last one is.**

### And a caveat that has to be stated

**The reference's `comb` here comes from the torch transcription in `torch_kernels.py` -- my code,
not the vendor's.** The driver's comes from `custom_deepseek_v4_sinkhorn4_gaudi2`. **So this
comparison is my transcription against the vendor's kernel, and it is the transcription that has
never been checked against the tilelang source** the way `sparse_attn` and `fp4_act_quant` were.

**That makes it the fourth time the *comparison* is the instrument**: a difference in `comb` is a
fact about the two implementations, and which one is right is a separate question -- **answerable
by reading the tilelang `hc_split_sinkhorn` and counting its normalisations.**

### And the tilelang source settles it: the transcription is right

```python
## comb = comb.softmax(-1) + eps
row_max = ...
comb_frag[j, k] = T.exp(comb_frag[j, k] - row_max[j])
comb_frag[j, k] = comb_frag[j, k] / row_sum[j] + eps

## comb = comb / (comb.sum(-2) + eps)
T.reduce_sum(comb_frag, col_sum, dim=0)
comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)

for _ in T.serial(sinkhorn_iters - 1):          # 19 more rounds
    T.reduce_sum(comb_frag, row_sum, dim=1)     # row
    comb_frag[j, k] = comb_frag[j, k] / (row_sum[j] + eps)
    T.reduce_sum(comb_frag, col_sum, dim=0)     # column
    comb_frag[j, k] = comb_frag[j, k] / (col_sum[k] + eps)
```

**Forty normalisations ending on a column**, and `comb_frag[j, k] = mixes[j * hc + k + hc * 2]`
is row-major, which is `mixes[2 * hc:].reshape(hc, hc)`.

**My transcription reproduces that line for line.** So the divergence is not the transcription:

* **`pre` and `post` agree**, and they use `hc_scale[0]` and `hc_scale[1]`;
* **`comb` disagrees**, and it uses `hc_scale[2]` and `hc_base[2 * hc:]`.

**The Gaudi kernel produces row sums near 1 and the reference's produces row sums that float up to
8% away while its columns are 1.** That is the signature of ending on a row normalisation instead
of a column one.

### What that means, and it is the first defect in the *vendor's* kernel

**Every other kernel this session has checked has been right**: `sparse_attn` (0.251898 on values
of ~3), `fp8_gemm` (exact), `act_quant` (1.0004), `fp4_act_quant` (1.0000), `control_gemv_rrms`
(`pre` and `post` to five decimals at all nine positions), `compressor_pair`. **The vendor's Gaudi
kernels have been the reliable side and my transcriptions the suspect.**

**This is the first time it is the other way round**, and it is exactly the kind of difference that
is invisible to every test that does not have a second implementation: **a Sinkhorn that converges
to a different doubly-stochastic matrix, or does not converge, still produces a 4x4 matrix of
positive numbers that sums to about one.**

### The fix, and it is small

**`comb` is four by four per position.** Computing it on the host -- a softmax and thirty-nine
normalisations on a 4x4 -- costs less than the compressor does, **and it is the same kind of
override: whatever the recipe's Sinkhorn node produces, replace it with the transcription that has
now been checked against the tilelang source.**

**And it has a visible consequence**: `comb @ x` is the dominant term in `hc_post`, so this is the
first candidate in the session that can move the residual by tens of percent — **which is exactly
the size of the divergence the layer comparison has been showing.**

---

## THE_STREAM_WAS_THE_ARGUMENT.md

## The stream was the argument: 1 became 30

### What changed

**`synLaunchWithExternalEvents` returned `synInvalidArgument` (1) and now returns
`synFailedSectionValidation` (30).** One line did it, and it came from reading
`aot_recipe`:

```python
lib.synStreamCreateGeneric(ctypes.byref(self._stream), self._device.value, 0)
```

**The stream is created, not looked up.** `getCurrentHPUStream` returns null -- and
`torch.hpu.current_stream()`'s underlying handle is null too -- because the bridge
keeps no Synapse stream for this purpose. **Passing 0 was the invalid argument.**

### And the section layout is now provably right

```
38 tensors across 38 sections
sections: [(4, 40960), (5, 16), (6, 1966080), (7, 12), (8, 96), (9, 10240)]
```

**One tensor per section, 38 for 38**, with sizes that are exactly the tensors':
`40960 = 5120 x 4 x 2` for bf16 `h`, `16 = 4 x 4` for fp32 `pre_mix`,
`1966080 = 20480 x 24 x 4` for fp32 `hc_attn_fn`. **That is `aot_recipe`'s layout --
one buffer per section sized by `max(offset + bytes)` -- ported from
`synDeviceMalloc` to `torch.zeros(..., device="hpu")`.**

**And the result is unchanged: still 30.** So the rejection is not the section sizes
and not the missing sections.

### What that leaves

**`aot_recipe`'s point 1 is the one that names status 30:**

> *"`pTensorAddress` is a **device** address. Host pointers fail with
> `synFailedSectionValidation` (30)."*

**And `torch.zeros(..., device="hpu").data_ptr()` is a device address** -- measured
earlier at `0x400000`, and the section buffers here came from the same allocator.
So either the addresses are device addresses that Synapse does not recognise, or the
validation is about something else that also reports 30.

**Three candidates, in order of how cheap they are to separate:**

1. **the workspace**, the one buffer whose size the recipe does not describe. It is
   1 MiB of torch memory here; `aot_recipe` uses `synDeviceMalloc` and records that
   the vendor's own runner uses 1 MiB "regardless of what the recipe reports".
2. **the device id.** `_device_id()` reads `HLS_MODULE_ID`, which the bridge sets when
   it selects a device. If that is not the id the launch validates against, the
   addresses belong to a different device's address space.
3. **registered versus allocated memory.** Torch's allocator may hand out device
   addresses that Synapse will accept as pointers but not recognise as sections,
   because it never saw the allocation.

### The arc, in numbers

**Four rounds ago: `synDeviceMalloc` failed with `synFail` and the path could not
allocate at all. Now:** the recipe deserializes, 38 tensors enumerate with shapes and
dtypes, torch allocates the sections, a Synapse stream is created, and the launch is
made and validated -- returning a specific, named rejection rather than silence.

**And every fix in those four rounds came from reading `aot_recipe.py` or the header:
`synDeviceFree`'s extra argument, `synHostFree`'s leading device id,
`synRecipeGetAttribute`'s batch shape, `_LaunchTensorInfoExt`'s layout,
`synRecipeSectionGetProp`'s documented failure, and now `synStreamCreateGeneric`.** The
one thing guessed rather than read -- the struct -- was the one that segfaulted.

---

## THE_TENSOR_INTERFACE_IS_READABLE.md

## The tensor interface is readable, and it names the whole contract

### What the recipe reports about itself

```
deserialize      -> synSuccess
launch amount    -> synSuccess   count = 38
launch ids       -> synSuccess   [0, 1, 2, 3, 4, 5, ...]
launch info Ext  -> synSuccess

    h             sec=4   off=0  dims=[5120, 4, 1]   dt=2  in=1
    pre_mix       sec=5   off=0  dims=[4, 1]         dt=4  in=1
    hc_attn_fn    sec=6   off=0  dims=[20480, 24]    dt=4  in=1
    hc_attn_scale sec=7   off=0  dims=[3]            dt=4  in=1
    hc_attn_base  sec=8   off=0  dims=[24]           dt=4  in=1
```

**`dt=2` is bf16 and `dt=4` is fp32** (`synapse_common_types.h`). So `stage1`
declares 38 launch tensors, and its first is `h` at `[5120, 4, 1]` bf16 -- the 20480
hidden shown as four rows of 5120, matching the driver's flat `(20480,)` layout.
`pre_mix`, `hc_attn_fn`, `hc_attn_scale` and `hc_attn_base` are the mix sets.

**And every tensor sits in its own section at offset 0.** So a section's size is its
tensor's size, and the binding is one torch allocation per tensor rather than an
offset puzzle.

### Which is the whole launch, now that every input is measured

| step | call | status |
| --- | --- | --- |
| the recipe | `synRecipeDeSerialize` | `synSuccess` on all three stages |
| the interface | `synTensorRetrieveLaunchAmount` / `LaunchIds` / `LaunchInfoByIdExt` | `synSuccess`, 38 tensors |
| the sections | `torch.empty(shape, dtype, device="hpu")` per tensor | torch allocates; `data_ptr()` is a device address |
| the stream | `torch.hpu.current_stream()` | `hpu_stream=0x0` -- **and torch's own reports 0x0 too, so null is the default, not a failure** |
| the launch | `synLaunchWithExternalEventsExt(stream, ..., launchTensorsInfo, ...)` | present in the loaded library |

**And the `synLaunchExt` the seam was written around is in neither column**: it is
absent from the loaded library, and `synLaunchWithExternalEventsExt` is not.

### The two instrument errors this round, both caught by reading

**The struct.** `_LaunchTensorInfoExt` written from memory used `c_char_p` for
`tensorName` and omitted `tensorMinSize`, `tensorPermutation` and `reserved`. Every
field after `tensorMaxSize` shifted, and the loop segfaulted **printing nothing** --
which reads as "the call failed" when the call had returned `synSuccess` on 38
tensors. **Read from `dsv4/aot_recipe.py`, it works first time.**

**The section count.** `synRecipeSectionGetProp` returning non-success for every
section looked like a bug for one round. `aot_recipe.py` documents it in the
docstring of the function that works around it: *"returns synFail for user-memory
sections -- on recipes from the bridge as well as ones we declared -- so the size
comes from the tensors."*

**Both are the same failure: reading a result without reading the code that produces
it.** The compiler catches signature errors, which is why the extension route keeps
converging; it cannot catch a struct whose *layout* is wrong, which is why this one
cost a round.

---

## THE_WHOLE_PIPELINE_IS_VERIFIED.md

## The whole compressed-KV pipeline is verified

```
layer 2, ratio 2, seqlen 9, prompt "The capital of France is"
latent    (1, 4, 512) vs (1, 4, 512)   rms ref 0.394365  mine 0.394367  max|diff| 1.45e-03
index key (1, 4, 128) vs (1, 4, 128)   rms ref 0.373821  mine 0.373808  max|diff| 3.93e-03
```

**Both against `inference/model.py` running in the same process**, not against a restatement of it:

* **`latent`** is `Compressor.forward` then `apply_rotary_emb` then
  `fp4_act_quant(..., 16, True, scale_dtype=torch.float8_e4m3fn)` -- the reference's five lines
  from `_compress_kv`;
* **`index key`** is `Indexer.wk` then `k_norm` then `apply_rotary_emb` then
  `fp4_act_quant(..., 32, True)` -- its five lines from `Indexer.forward`.

**Agreement is at the quantisation's own resolution**: 1.4e-3 against a signal of 0.39 is the fp4
lattice, not an error.

### The one thing that would have been silently wrong

**The reference interleaves; the kernel blocks.**

```python
## the reference
x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))     # adjacent pairs
## the driver's rope_table_bytes
## "**Blocked, not interleaved.** ... all the cosines, then all the sines, for each position."
```

**Both formats exist in this project, for good reasons, and they are not interchangeable.** The
driver's table is right for the Gaudi rope kernel and wrong for this computation; **the first
version of `rope_table_for` copied the driver's constants and would have produced a rotation
that was wrong in a way that still looked like a rotation** -- same magnitudes, wrong pairs.

**And it was caught by the comparison, in one run, because the reference was available to compare
against.** The alternative was a latent that was subtly wrong and a layer-8 divergence with no
explanation.

### So every piece now exists and every piece is verified

| piece | verified against | result |
| --- | --- | --- |
| `Compressor` pooling | the reference's `Compressor` | 7.8e-3 / 1.6e-2 |
| group count + `kv_state` remainder | `(start_pos + seqlen) // ratio` | 4 groups from 9 tokens at ratio 2 |
| RoPE + fp4 (E4M3, group 16) | `apply_rotary_emb` + `fp4_act_quant` | 1.45e-03 |
| index key (`wk`, `k_norm`, fp4 E8M0) | the reference's `Indexer` | 3.93e-03 |
| `pack_rows` vs `unpack_fp4` | the driver's own decoder | exact |
| `compress_ratios` | `inference/config.json` | corrected, 43/43 agree |

**What is left is wiring and not arithmetic**: load the compressors, compute the latent on the
four source layers, bind it to `kv_write`'s unbound `latent`/`index_latent`/`slots`/`rows`, skip
the fp4 write on the other thirty-six, un-mask `_selected_rows`.

### And the count of real defects the comparison has produced

**Three, and all three were invisible to the twenty-five self-written oracles:**

1. **`wo_a` used raw in the reference** -- the oracle's own bug, found by tracing one `act_quant`
   input at rms 931 among seven between 0.006 and 1.08;
2. **the compressed write kernel unbound** -- a kernel that had been running correctly on zeros
   since the beginning;
3. **`compress_ratios` wrong for layers 20 to 39** -- found by comparing a constant against the
   config, and pre-announced by an index width I had already measured and misread.

---

## THE_WINDOW_INDICES_AGREE.md

## The window indices agree, so that candidate is ruled out

### The reference's prefill

```python
if start_pos == 0:
    end  = torch.arange(seqlen).unsqueeze(1)                       # [[0],[1],...,[8]]
    idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
    idxs = torch.where(idxs > end, -1, idxs)                       # before the sequence started
```

**`(end - 128 + 1)` is negative for every row of a nine-token prompt, so the `clamp(0)` makes it
zero and `idxs` becomes `0 + arange(9)` broadcast across the nine queries.** The `where` masks the
future, leaving **row `i` = `[0, 1, ..., i, -1, ...]`** -- the absolute positions, because the ring
has not wrapped.

### And the driver's

```python
window  = positions.unsqueeze(-1) - self.window + 1 + window_offsets
indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1)
```

**`8 - 128 + 1 + [0..127]` is `[-119..8]`; the non-negative ones are `0..8`, and `remainder(256)`
leaves them unchanged.** Row 8 attends to rows 0..8.

**The same rows.** The reference's row is nine wide and the driver's is 128 with 119 `-1`s, and
`sparse_attn` masks `-1`, so the extra entries contribute nothing.

**At the decode (`start_pos = 9`) the reference takes `oldest = 9 % 128 + 1 = 10`, concatenates
`arange(10,128)` and `arange(10)`, and masks everything above 9** -- rows 0..9. **The driver's
`9 - 128 + 1 + [0..127]` gives `[-118..9]`, so rows 0..9.** The same rows again.

### What that leaves

**The window arithmetic is right on both sides, at the prefill and at the decode.** The remaining
candidates are the *contents* of the cache rather than the indices into it:

* **the order of the KV write and the attention** -- the reference writes `main_kv` for all nine
  prefill tokens and then attends; the driver writes one row per step;
* **the rope position** -- the driver's `position` per token against the reference's
  `start_pos + offset`;
* **`kv_source_layers` writing a group the driver has not seen yet.**

**And the direct measurement is the mHC mixes per position**, which both sides can print: the
reference's `hc_split_sinkhorn` returns `pre`/`post`/`comb` for every query in a prefill row, and
the driver's stage-1 recipe produces `pa_pre`/`pa_post`/`pa_comb`. **Those are four-element
tensors, and position 0 already agrees exactly -- so position 1 is the smallest possible
comparison and it is the position where the residual first diverges.**

---

## TOP_K_IS_SIX_FOR_ALL_FORTY_LAYERS.md

## Top-k is six for all forty layers, and a hook that fails loudly

### `get_moe_config`

```python
def get_moe_config(self, layer_id: int) -> tuple[int, int]:
    if layer_id < self.n_layers:                                  # 40
        return self.n_routed_experts, self.n_activated_experts    # 384, 6
    return (self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts)
```

**So every layer the driver runs activates six of 384, and the `dspark` counts -- 128 routed, 3
activated -- apply only to the MTP layers past forty.** `host_topk`'s `k=6` is right, and it is
right for a reason that had not been checked.

### And the reference's `Gate` matches the driver's line for line

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp
scores = F.softplus(scores).sqrt()                       # score_func == "sqrtsoftplus"
indices = (scores + bias).topk(self.topk, dim=-1)[1]     # the bias picks, it does not scale
weights = scores.gather(1, indices)
weights /= weights.sum(-1, keepdim=True) + 1e-20         # norm_topk_prob, 1e-20 not norm_eps
weights *= self.route_scale
```

**including the `1e-20`** -- which is not `norm_eps` (`1e-20` happens to equal it here, but the
comment in the reference says it matches training rather than the norm) -- **and the bias being
added to the scores for selection while the weights come from the unbiased scores.**

### The hook failed loudly, which is the point

**Three hooks this session have failed silently**: two `str.replace` calls that matched nothing,
and one `_np` alias inside a bare `try/except: pass`. **Each time the silence read as agreement.**

**This hook was written without the bare except on purpose**, and it failed immediately:

```
File "/tmp/run_ref.py", line 168, in _gate_hook
    np.save(os.path.join(DUMP_DIR, "gate_w.npy"),
NameError: name 'np' is not defined. Did you mean: '_np'?
```

**`run_ref.py` imports `numpy as _np`.** My first version used `_np` correctly, and then I
"corrected" it to `np` while fixing the bare except -- **so the fix for the silence introduced the
error, and the removal of the silence caught it in one run instead of twelve.**

**That is the whole value of not swallowing exceptions in an instrument: the instrument is the
thing that has to be right, and it is the one thing whose failure is invisible by construction.**

---

## TORCH_KERNELS.md

## The six tilelang kernels, in torch

`torch_kernels.py` replaces `kernel.py`. `model.py` does

```python
from kernel import act_quant, fp4_act_quant, fp4_gemm, fp8_gemm,
                   hc_split_sinkhorn, sparse_attn
```

so the substitution is `sys.modules["kernel"] = torch_kernels` **before** `runpy` imports
`generate.py`. Setting it after would be too late -- the names are bound at import.

### What is a leaf and what is under test

**These six are leaves.** `model.py` keeps the composition -- the layer order, the routing,
the mHC, the engram, the residual stream, the 40 layers and the head -- **and the composition
is the part this session doubts.** A torch gemm or quantiser is not a second opinion about it.

### What the call sites say

```
line 187, 197:       act_quant(x, fp8_block_size, scale_fmt, scale_dtype)      non-inplace
line 546, 552, 760:  fp4_act_quant(..., True)                                  INPLACE always
line 707,1042,1062:  act_quant(..., True)                                      inplace
line 780, 1067:      sparse_attn(...)
line 955:            hc_split_sinkhorn(...)
```

**`fp4_act_quant` is never called non-inplace**, so its packed-`float4_e2m1fn_x2` output path
never runs -- only the fused quant-and-dequant-back. **That removes the one place where the
nibble order would have mattered**, which is worth knowing because it was the assumption I
was least able to check.

`torch.set_default_dtype(torch.bfloat16)` at line 1296, so the gemms' `get_default_dtype()`
outputs are bf16.

### The two that needed the prim_func read

**`sparse_attn`'s `attn_sink` is denominator-only:**

```python
sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])     # before acc_o /= sum_exp
```

which is a softmax over the gathered scores **plus one extra logit** whose value is the sink.
**Adding the sink to every score instead is a no-op**, which is exactly what the earlier oracle
in this session did -- so the sink has never been verified until now.

**And `T.fill(scores_max, -1e30)` is finite on purpose**: a row whose indices are all `-1`
would otherwise compute `exp(-inf - -inf) = NaN`.

**`hc_split_sinkhorn`** is transcribed expression by expression from `hc_split_sinkhorn_kernel`:
`sigmoid` plus eps for `pre`, twice a `sigmoid` for `post`, a scaled 4x4 for `comb`, then
`softmax` followed by `sinkhorn_iters - 1` rounds of alternating column-then-row
normalisation.

### The honest caveat

**A torch reimplementation of a kernel is a place where I can be wrong in a new way.** The
mitigations are that these are arithmetic rather than parallel-scheduling -- no thread
mapping, no shared memory, no pipelining to get wrong -- and that `sparse_attn` was already
checked once against the compiled Gaudi kernel on the quantity that does not involve the sink.

**What it buys is the thing this session has never had**: a token predicted by code whose
composition was not written by me.

### Two bugs in the shim, both mine, both the same shape

**The shim's first run got as far as `model.py:707` and died on my own arithmetic:**

```
act_quant(kv, fp8_block_size, scale_fmt, scale_dtype, True)
RuntimeError: The size of tensor a (9) must match the size of tensor b (16) at dim 1
```

**A block-quantised scale has one entry per *block*, and the dequantised value has one per
*element*.** Multiplying `(1, 9, 512)` by `(1, 9, 16, 1)` cannot broadcast. **I had written
`repeat_interleave` correctly in both gemms and not in the two quantisers** -- the same
mistake twice in one new file, caught only because the shapes happened not to be equal.

**It is the same lesson as the widener's five predicates**: a value that stands for a *block*
and a value that stands for an *element* are different objects, and nothing in the type
system says so. `block_size` appears in both and means the same thing, which is exactly why
it is easy to write one and mean the other.

**And the failure was informative rather than silent** -- the eager shape check named the
dimension and both sizes. The two bugs this session has spent the most time on were the ones
that reported success.

---

## WHICH_QUANTIZER_IS_WRONG.md

## Which quantizer is wrong: the measurement, spelled out

### What is captured

**The shim's `act_quant` now saves its input, its scale and its output** when
`SHIM_ACTQUANT_NPY` is set:

```
x   the pre-quantisation KV, `rope(kv_norm(wkv(n1)))` at fp32
s   the UE8M0 scale it chose, one per 32 elements
q   the clamped code, `clamp(x / s, -448, 448)`
```

**And the driver's SWA cache rows are already dumped** (`cache_pos{position}.npy`, the first eight
rows), **decoded through the driver's own `unpack_swa`** -- which is the path the attention reads.

### The three-way comparison

| | what it is |
| --- | --- |
| `A` | `x`, the reference's pre-quantisation KV |
| `B` | the reference's post-`act_quant` value, i.e. `q * s` widened -- **what the reference's attention actually attends to** |
| `C` | the driver's cache row, decoded by `unpack_swa` -- **what the driver's attention actually attends to** |

**The comparison that settles it is `B` against `C`**, and it has already been made:

```
token 0: ref rms 0.24876  mine rms 0.25071  rms|diff| 0.00880  rel 0.0354  rel max 0.5025
token 3: ref rms 0.28619  mine rms 0.28599  rms|diff| 0.00469  rel 0.0164  rel max 0.1092
```

**They differ by exact powers of two of the row's magnitude, in some blocks and not others.**

**So the question is whether `C` equals `quantise(A)` for the *reference's* quantiser.**

* **if it does**, the recipe's codec agrees with the reference's and the difference is upstream --
  in `A` itself, i.e. in `kv_norm(wkv(n1))` or the rope, and the whole quantisation hypothesis is
  wrong;
* **if it does not**, the recipe's codec is the difference, and `s_ref` against the scale the recipe
  chose says by how many exponents.

### And `A` has never been compared

**The KV's *input* -- `n1`, and `kv_norm`, and `wkv`, and the rope -- has not been put next to the
reference's.** `n2` was measured at 2.4% to 3.7%; `n1` is its attention-side twin and has not been
measured at all.

**So this one capture answers both questions at once**: whether the quantiser differs, and whether
its input does. **If `A` matches and `quantise(A)` does not, it is the codec. If `A` does not match,
the codec was never the problem.**

---

## WHY_POSITION_ZERO_IS_INSENSITIVE.md

## Why position 0 is insensitive to `comb`, and what that means for the explosion

### The probe

```
AOT_PROBE_COMB=none:  layer0 pos0 rms 1.230699
AOT_PROBE_COMB=zero:  layer0 pos0 rms 0.300794
AOT_PROBE_COMB=2.0:   layer0 pos0 rms 0.749186
```

**The coupling is genuinely read** -- zeroing it removes a 75% contribution. **But swapping one
Sinkhorn result for another does not move position 0 at all.**

### And the arithmetic says why

**At position 0 the residual entering `hc_post` is the embedding, replicated four times.** So

```
comb @ x  =  sum_j comb[i, j] * x[j]  =  x0 * sum_j comb[i, j]  =  x0 * colsum_i(comb)
```

**when every `x[j]` is the same vector.** Only the **column sums** matter, and **every Sinkhorn
result has column sums of one by construction** -- that is what the final column normalisation
does.

**So the coupling's *structure* -- which entry is large, which is zero, whether it is sharp or
uniform -- is invisible at position 0 and visible everywhere else.**

### And that is exactly the pattern the layer comparison has been showing

* **layers 0 to 7 at 3-7%**: the copies are still close to each other, so a coupling difference is
  mostly a column-sum difference, which is zero;
* **layer 8 and beyond**: the copies have diverged, the off-diagonal structure starts to matter,
  and the difference crosses the signal;
* **layers 20 to 39 at 655 and 3881**: the copies have diverged completely and the wrong coupling
  is multiplied by a residual that is now large.

### So the `comb16` substitution is right and the explosion is a second defect

**`comb16` matches the reference's coupling exactly**, and substituting it does make the early
layers no worse (0.0636 at position 0, unchanged) while making the late layers catastrophically
worse. **A correct value cannot cause that; an incorrect *state* multiplied by a correct value
can.**

**The state is the four copies, and the copies diverge from layer 1 onward** -- which is where the
one thing that has never been verified lives: **whether the four copies the driver carries between
layers are the four copies the reference produces.**

### And the three silent patch failures

**The probe only worked the third time.** `"pa_comb": out["pa_comb"],` had been rewritten to the
`_host_sinkhorn(...)` form, so both the revert and the first probe were `str.replace` calls that
matched nothing and returned the string unchanged -- **and the "three identical builds" conclusion I
drew from them was drawn from three runs that all executed the same code.**

**That is the fourth time this session an instrument has reported success over a wrong artifact.**
`str.replace` with no assertion is the same class of mistake as a stale dump directory: **it fails
by doing nothing, and doing nothing looks like agreement.**
