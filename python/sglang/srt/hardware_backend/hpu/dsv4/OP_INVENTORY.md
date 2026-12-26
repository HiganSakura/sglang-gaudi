# DSV4 native op inventory

**116 `custom_op` ops registered, plus 6 in `vllm_gaudi`.** The tree's own model path — `dsv4/ops.py`, reached from `dsv4_backend.py` —
names 20 of them, and every one is registered.**

**That headline has been wrong twice, in opposite directions.** At round 108 it read *"no model in
this tree calls any"*, which was true of the modules ported up to that point and false of the tree:
the model path was there, calling ops by name. Round 109 amended it to note that `hpu_math` called
twelve — but `hpu_math` is imported by nothing, so that measured a module rather than a consumer,
and it made the headline look corrected while leaving the false clause in place. Round 205 is where
the right question was finally asked.

**What is true now, and how each part is known:**

| claim | how |
| --- | --- |
| 116 custom_op ops registered (122 including vllm_gaudi) | `.define(` calls and schema-table entries |
| schemas equal 1Cat's across all of them | `check_schemas.py`, 0 type mismatches |
| the model path names 20 and all 20 are registered | name extraction, round 205 |
| every `custom_*` literal under `dsv4/` resolves | round 208 |
| 42 modules, 21 imported by another file | `report_reach.py` |

**What is not true:** that these ops compute correctly. **42 of the 107 have never been executed,
and none of the 66 test files has run in this session.**


What that means precisely: the ported Python modules are DSV4's **supporting** layer —
checkpoint layout, wire formats, hashing, control verification, prefix state, batching — and none
of them performs model arithmetic. The ops below are a shim for 1Cat's **model** code
(`deepseek_v41.py`, `deepseek_v41_program.py`, its attention and MLP layers), **which has not been
ported**. So this is a foundation with no building on it: complete as an op layer, unexercised as
a system.


160 ops are registered in the original, but 58 are called only from C++ and appear in Python merely
as required-op name checks, so a Python shim does not cover them. **116 are registered in `custom_op`, 6 in `vllm_gaudi`.**

Counts are queried, not remembered: `tests/count_ops.py` asks the dispatcher what is registered, and
`tests/survey_remaining.py` lists what is not. Both took a correction to get right — a remembered tally
had drifted to 58 against a registry holding 55 — and neither should be quoted from memory again.



## The op count: resolved (round 73)

**This file asserted 107 registered ops in its headline and 88-implemented-of-116 further down. Both were
stale or scoped differently, and four enumeration attempts in round 72 produced 42, 1, 2 and nothing -
because `dir()` on a `torch.ops` namespace does not enumerate what a `FRAGMENT` library defined.**

**The authoritative answer comes from the dispatcher, which is what actually holds the registry:**

```python
native._ensure_python_shims()
allops = torch._C._dispatch_get_all_op_names()
# filter on the "custom_op::" and "vllm_gaudi::" prefixes
```

**Measured:**

| namespace | ops |
| --- | --- |
| `custom_op` | **116** |
| `vllm_gaudi` | **6** |
| **total** | **122** |

**So the objective's "116 `torch.ops.custom_op` shims" is exactly right, and this file's 107 was wrong.**
The 116 counts `custom_op` only; the 6 `vllm_gaudi` entries are the `tp2_*` / `pp_exchange_peer*`
collectives, which is why a count of "custom_op shims" and a count of "registered ops" differ.

**The lesson is worth keeping**: the count was available in one call the whole time, and the three failed
attempts measured the namespace rather than the dispatcher. **`torch._C._dispatch_get_all_op_names()` is
the registry; `torch.ops.<ns>` is a lazy view of it.**

## Attempted verification, and why it did not settle anything (round 72)

**Four enumeration strategies, four implausible answers:**

| strategy | result |
| --- | --- |
| count keys in `_VLLM_GAUDI_SCHEMAS` + `_EXTRA_SCHEMAS` + `_CACHE_SCHEMAS` | 42 |
| `dir(torch.ops.custom_op)` after importing `native_ops` | 1 |
| same after calling `native_ops._ensure_python_shims()` (does not exist; it is in `native.py`) | n/a |
| `dir(torch.ops.custom_op)` and `dir(torch.ops.vllm_gaudi)` after `native._ensure_python_shims()` | 2 |

**None of 42, 1 or 2 is the 107 this file claims or the 116 the objective names, and the last two are
obviously not counts of registered ops at all** - `dir()` on a `torch.ops` namespace does not enumerate the
ops a `FRAGMENT` library defined, so those attempts measured nothing.

**So the count has no cheap verification path from the namespace, and this round did not find one.** **The
number is not wrong, it is *unverified*, and the difference matters: three separate attempts produced three
different numbers, which is what an unmeasured quantity looks like.**

**The one place the count is certainly correct is the true statement at the top of this file that matters
most**: *the tree's own model path names 20 of them and every one is registered*. **That is a fact about
`dsv4/ops.py` and can be counted there directly, without touching the registry.**

**Before anyone quotes a total again: count the `.define(` calls, or the schema-table entries once the
tables are known to be complete - not `dir()` on a namespace.**
## Serving performance is a separate question, documented separately

**This file is about the operator layer. It says nothing about serving throughput, and it should not
be read as implying any.**

**`SERVING_PERFORMANCE.md`** (sibling file, 35 sections) covers the serving question end to end: the
verified 1Cat V4.1 configuration with citations, this port's measured baseline, a feasibility verdict
on Native Replay, and the four structural causes of the ~24x decode gap.

**Its conclusion, stated here so the two files are not read in isolation:** the operator layer is
verified and is not the gap. The gap is an eight-way expert split where the reference uses two-way,
no pipeline parallelism (refused at `deepseek_v4_hook.py:256`), and no Native Replay - none of which a
loader or an operator change addresses.

**Also documented there, because it is easy to get wrong:** the prepared N256 weights on disk are a
*validation format* for a path that is deliberately disabled in this fork
(`SGLANG_HPU_DSV4_PREPARED_MOE`, off by default, incoherent when enabled, slower and larger). They are
not the fast path, and loading them would be a regression.

## What the refusals were actually made of

**Ten of the original twenty-five refusals have been re-examined against `host/` and `kernels/`.
All ten were wrong as stated.** Not one survived.

| op | what the refusal claimed | what the source said |
| --- | --- | --- |
| `route_pack` | four outputs whose meaning is only in the consumer | the kernel writes each one explicitly |
| `reused_n256_fp8` | inherits `route_pack`'s refusal | shares `grouped_n256_fp8`'s body; one extra check |
| `index_scores` / `_threshold` / `_emit` | "no call site exists" | called at `indexer.py:58,78,79`; `stats` is a documented radix-select vector |
| ~~`decoded_attn_bf16`~~ | slice width and offset semantics unstated | `512 + main_rows` and `swa_offset + kv_index`, both literals — **implemented** |
| ~~`decoded_attn_block_bf16`~~ | **implemented at round 184, as a recorded substitution.** Same schema and row list as the plain form; the kernel differs only by using an online (running-max, running-sum, 64-row block) softmax instead of a single-pass reduction. Online softmax is the same function, so this reuses the plain body and will not match bit for bit |
| `mla_mme` / `mla_bf16_pv` | same | same; `prefix_rows` is a parameter |
| ~~`prefill_permuted_bf16`~~ | **implemented at round 180.** The N256 decode with the slot axis moved to the end; `ids` is flat and per-slot, and there is no group-to-expert selection |

**The error was mine and it was systematic.** For each of these I read the Python call site and the
`pytorch/` schema wrapper, inferred a mechanism from the shapes, and concluded the mechanism was
unstated — without opening `host/`, which declares types and shapes and is *enforced before the
kernel runs*, or `kernels/`, which is 20 to 100 lines and says what it does.

**A wrong refusal is worse than a wrong implementation.** A wrong implementation fails when run; a
wrong refusal tells the next person not to try, and nothing ever contradicts it. Ten of these were
written with the same confidence as the twenty-five entries that were correct, and the only thing
that distinguished them was somebody asking why.

**The remaining refusals should be treated as unvalidated until the same reading is done** — the
collectives in item (a) excepted, where the question is behavioural rather than informational.

## Refused, with the reason

**Every refusal has one shape: a parameter, layout or selection rule the op needs exists only in the
caller or inside the kernel.**

| op | what is missing |
| --- | --- |
| ~~`c1_indices_i32`~~ | **implemented at round 177.** The window needs nothing beyond `position`: `lane + offset + position - 127`. The refusal named `self.window`/`self.window_offsets` as missing inputs, but those are Python bookkeeping for the same range and the kernel derives it from `position` alone |
| ~~`expert_n256_fp8`~~ | **implemented at round 173.** Shares `expert_n256_bf16`'s header with the FP8 flag set and has an identical schema, so it is the same decode encoded to E4M3; the channel scale is applied by `fp8_gemm_v2` and must NOT be applied here — which the refusal described correctly and then treated as a reason not to implement |
| ~~`control_gemv_rrms_bf16`~~ | **implemented at round 175.** The output carries BOTH: FP32 `[25, tokens]` with the projection in rows 0-23 and `rsqrt(mean(x^2)+eps)` at row 24. The single-output schema looked contradictory only because it was assumed to hold one of the two |
| ~~`route_pack`~~ | **RETRACTED at round 166: implemented.** The kernel is 23 lines and fully explicit; the refusal came from reading only `pytorch/` and the Python, not `kernels/` |
| `index_scores` | **contract derived at 168, not implemented.** Returns `(scores, block_scores)`; `block_scores` is only read on the blocks-mode path, which is why the source calls it a placeholder — see the layout below |
| `index_threshold` | **contract derived at 168, not implemented.** Returns `metadata` int32 `[50, requests]`, a radix-select state vector |
| `index_emit` | **contract derived at 168, not implemented.** Reads `metadata[0]` as the threshold and `metadata[1]` as the count above it |

### `mla_selected_woa_wob_fp8_roundtrip`: implemented at round 183

Refused as "sixteen arguments fusing four stages with unstated boundaries". The schema decomposes
cleanly against its sibling:

| | `mla_mme` | `mla_selected_woa_wob` |
| --- | --- | --- |
| attention | `indices`, `lengths` | **`selected` alone** |
| trailing | `prefix_rows` | **`woa_weight`, `woa_channel_scale`, `positions`, `inverse_phase`, `wob_weight`, `wob_channel_scale`** |

So the stages are: attention over the sliced row list, **WoA** as an FP8 projection with a channel
scale, **an inverse rotation** using `inverse_phase`, then **WoB** the same way. That is
`_packed_attention` composed with two `_dense_fp8` calls and a `_rope_bf16(inverse=True)` — all
implemented.

**The open question was `selected`, and the metadata check answers it:** `selected.sizes() == {1, 512}`. It is a fixed 512-entry selection vector, not packed indices and lengths - the prefix length is constant, which is why this schema needs neither `lengths` nor `prefix_rows`.

`inverse_phase` being a separate argument is the detail that made the fusion look opaque: the
rotation is applied *between* the two projections, in the rotated basis WoA produces into. Read as
a linear chain it is not opaque at all.

### `prefix_layout_r1/r2`: the page table is derived, not passed

Both were refused because they "depend on `block_table` paging whose role is not stated outside
the kernel". They receive `block_table` directly, and the kernel
(`deepseek_v41_prefix_layout_i32.h`, shared by both with `DSV41_PREFIX_RATIO` set to 1 or 2) is
the full specification. Three outputs:

**`attention_indices`, int32 `[384, tokens]`** — `chunk` 0 and 1 hold the short window
`absolute = lane + chunk*64 + position - 127`, clamped to `-1` when negative and otherwise taken
`& 255` (**mod 256, not the `+512` that `c1_indices` uses**); chunks 0..7 from offset 128 hold
`selected[chunk*64 + k, token]` mapped to `indices + 256`, or `-1`.

**`lengths`, int32 `[tokens]`** — `count(selected >= 0) + 128`.

**`row_ids`, int32** — first 256 entries are the identity `0..255`; from offset 256, eight chunks
of 64 hold `blocks*page_width + (safe & (page_width-1)) + 256`, where `safe = max(indices, 0)`,
`page = safe / page_width`, `blocks = block_table[page]`, and `page_width = 128 / ratio`. The
head is written only on the last token, which is why it can be a single flat vector.

**`page_width` is the only difference between r1 and r2** — 128 against 64 — so one body serves
both, and the `& 255` window bound is fixed while the page bound is not.

Not implemented: three outputs of different ranks written on different iterations, and the
`row_ids` page arithmetic is the part most likely to be transcribed wrong. The contract is above
so a later attempt starts from it.

### `prefill_permuted_bf16`: `ids` is flat, not grouped

Refused because "which expert a group uses is not stated". **There is no group-to-expert
selection** — the kernel indexes one expert per output slot:

```c
const int experts = get_dim_size(q16, 2);
for (slot ...) {
    const int expert = s_i32_ld_g(gen_addr((int5){slot}, ids));   // ids is flat
    if (expert < 0 || expert >= experts) { ... }
    ...
    int5 destination = {row, group * 32, slot};                   // output indexed by slot
}
```

So `ids` is a **one-dimensional per-slot vector**, `expert = ids[slot]`, and the dequantised
weights land at output slot `slot`. The Python's `local_experts = expert_ids.index_select(1,
indices)` is `[groups, rows]` only because it gets flattened to `slots = groups * rows` before the
call — which is why reading the call site suggested a grouping the kernel does not have.

That makes this `expert_n256_bf16` with a slot-indexed output layout rather than an expert-indexed
one, so the N256 decode already implemented is reusable and only the write-out differs.

### `offset` and `main_rows`, derived from the kernel

`decoded_attn_bf16`, `decoded_attn_block_bf16`, `mla_mme` and `mla_bf16_pv` were all refused on the
same ground; `prefix_layout_r1/r2` were refused for a different reason and are covered above. Of these, **`decoded_attn_bf16`, `mla_mme` and `mla_bf16_pv` are now implemented (round 170)**: that the row list is `swa[offset:…] + main[:main_rows]` and "neither the slice width
nor the offset semantics appear in Python". **Both are in the kernel, and both are literals:**

```c
const int sequence_length = 512 + main_rows;   // slice width is 512
kv_coords[1] = swa_offset + kv_index;          // offset is an additive index shift
```

So the row list is **the 512 SWA rows starting at `swa_offset`, then `main_rows` main rows**, and
`swa_offset` is added to the key index rather than slicing a tensor. They are also **explicit `int`
parameters in the schema** — `int offset, int main_rows` — so the Python caller supplies them and
the op does not have to infer them from a tensor shape.

`decoded_attn_bf16` returns **three** tensors (`output`, `max_logits`, `softmax_lse`), which the
Python call site discards into one name; that is a second reason the contract looked unclear.

The header `deepseek_v4_sparse_attn_bf16_lengths.h` is shared by five kernels, so this derivation
covers the whole family rather than one op.

### The `stats` tensor, derived from the kernel

`index_threshold`'s output is `metadata`, int32 **`[2 + 24*2, requests]`**:

| row | contents |
| --- | --- |
| `0` | `threshold` — a 16-bit key over the ordered float encoding |
| `1` | `greater` — how many valid scores exceed it |
| `2 + 2w`, `3 + 2w` | the same two counts, prefix-partial for worker `w` of 24 |

Keys are `ordered(x) = bits >> 16` remapped to be monotone (`bits ^ 0x8000` for positives,
`~bits & 0xFFFF` for negatives), so an unsigned compare orders floats — including the `-inf`
sentinel the reducer writes past the visible row.

`index_threshold` finds the largest key with at least `width` (512, or 2048 in blocks mode)
scores at or above it, in 16 rounds of radix select, each bounded by the device-valued
`valid_count` rather than by capacity. `index_emit` then either emits the identity prefix when
`visible <= 512` — **the short path, and the reason `block_scores` is described as unread** — or
walks the scores again using the threshold and the 24 prefix counts to emit selected indices in
order without a sort.

**So `stats` is not opaque; it is a radix-select state vector documented in the kernel.** The
earlier entry said its contents "are never named in Python", which was true and irrelevant, and
that there was "no call site" — which round 156 disproved. Implementing the trio is mechanical
work of known size: two ~40-line functions over this layout, plus a short-path branch.

## Dispatch key

Every op registers for **`CompositeExplicitAutograd`**, which is the Python-side equivalent of
1Cat's three C++ registrations (`m.def` plus `TORCH_LIBRARY_IMPL` for `HPU` and `Meta`).

1Cat has to name HPU because a C++ kernel must declare its backend. A Python-implemented op
does not: `CompositeExplicitAutograd` is selected for any backend the op's own body can run on,
HPU included. An explicit `Library(..., "IMPL", "HPU")` would be redundant where it works and
would fail at import where the HPU dispatch key is absent -- and since the catch-all already
covers HPU, the second registration could only shadow the first.

The requirement *"dispatch mode must be HPU if available"* is met by the catch-all applying to
HPU tensors. What would fail it is registering only for CPU, which is why every `impl` names
`CompositeExplicitAutograd` explicitly rather than taking a default.

## 84 names, 46 implementations

Read back from the registration tables: **84 registered ops resolve to 46 distinct implementations.**
The largest groups are `_variant(True, False)` at 9, `_batch_mla_mme` at 9 (four `batch_*` plus five
`paged_attention_*`), `_variant(True, True)` at 3, `_control_projection` at 3 and `_mxfp4_moe_bf16`
at 3.

That ratio is the honest summary of the whole phase: **a third of the registered names are one
computation under several names**, and the work that mattered was recognising which names those were
rather than writing more arithmetic.

## The variant mapping check

The schema check cannot see a **wrongly assigned** implementation: two ops can share a schema and
still compute different things. The mapping was therefore read back from the registration table.

Every non-`prequant` `expert_n256_moe_*` variant maps to `_variant(True, False)` and every
`prequant` one to `_variant(True, True)`, and the prequant ones carry the two extra arguments
(`quantized`, `activation_scale`) that their names imply. The differences between the rest are
`fused`, `fused_reduce`, `horizontal`, `horizontal_finalize`, `horizontal_transpose`,
`direct_finalize`, `direct_finalize_prefetch_w2`, `batch_prefetch_w2` — **scheduling descriptors,
not arithmetic**, which is what justifies collapsing them onto one body.

## Running the checks

    python tests/check_all.py <path to 1Cat>

Three blocking checks and one informational one, none needing a GPU or the harness:

| check | what it establishes |
| --- | --- |
| `check_names.py` | every loaded name resolves to an import, local, parameter or builtin |
| `check_test_refs.py` | every op a test names is registered, and every import resolves |
| `check_schemas.py` | every registered schema's **argument types** equal 1Cat's |
| `check_coverage.py` | *(informational)* which ops no test names literally |

Each prints its own denominator. That is not decoration: a regex or AST walk that misses cases
returns fewer results rather than raising, so a checker can shrink its subject set and still
print a clean line. `check_schemas.py` did exactly that for several rounds — 66 compared against
74 defined — and its output looked fine.

`check_coverage.py` errs the other way and says so: it cannot see the tests that iterate a tuple
of variant suffixes and index `torch.ops` with an f-string, so its "not named" count is an upper
bound on gaps. Acting on it produced two real findings (the ordered SWA variants) and nineteen
false ones.

## Schema check against 1Cat

`tests/check_schemas.py <1cat-root>` diffs every schema this tree registers against the ones 1Cat
registers, comparing **argument types rather than argument names** because only types affect
dispatch. Current state: **84 registered, 237 present in 1Cat, 0 type mismatches, 0 absent.**

The first run reported six apparent mismatches and all six were argument names — `mixes` vs
`projection`, `packed` vs `cache`, `flat_ids` vs `ids`. Only a type-level diff distinguishes a
cosmetic difference from one that would mis-bind a call.

**It undercounted three times, always by shrinking its own subject set.** First a single quoted
string missed the eight schemas wrapped across lines (66 reported, 74 real). Then it read only
`.define(` calls and missed the six declared in the `(name, args, impl)` tables (76 reported, 82
real). Both fixes were about reading the declaration forms completely; both times it had printed
a clean line with a smaller number.

**The denominator is what caught the second one** — it read 76 while the file declared 82, and
the only visible symptom was that adding an op left the count unchanged.

It also found **one phantom**: `expert_n256_moe_prequant_direct_finalize_fp8` had been registered
by pattern-matching the family, but exists in neither 1Cat's csrc nor its Python — only the
`_prefetch_w2`, `_shared_prefetch_w2` and `_slots` variants do. It is removed. That is the risk of
collapsing a family by name shape rather than by reading each schema, and the checker now catches it.

## Four bugs found by review of the unverified set

These were written in code-only rounds and caught by reading them again, without execution. **None
were arithmetic; all were about what a value means** — which is a category reading catches and
writing from the same reading does not.

| bug | category |
| --- | --- |
| `mxfp4_*_moe_bf16`: `w2` transposed to `[K, I]` instead of `[I, K]` | which orientation |
| `indexed_fc1`/`fc2`: the same transpose omitted at both call sites | which orientation |
| `test_op_indexed_fc` dimensions made `2I == K`, hiding the bug it claimed to catch | which coverage |
| `swa_*_write`: returned the packed bytes where the caller assigns a **completion fence** | which role |

Two of these were also present in their tests, written from the same reading in the same sitting —
so those tests would have agreed with the bugs. **A test written alongside its implementation is not
an independent check**; it only becomes one when the two are derived differently, which is why the
one absolutely certain check is execution.

## Written but not verified

These have tests that parse but have never run. At this phase's observed rate of roughly one defect or
wrong assumption per six ops, one or two of them probably contain an error. **Ranked by how much is
inferred rather than read.**

| op | what remains open |
| --- | --- |
| `mxfp4_prepared_moe_bf16` | K128 MoE body written but not executed |
| `mxfp4_k128_moe_bf16` | same body, tiling flag |
| `mxfp4_n512_moe_bf16` | same body, tiling flag |
| `index_reduce_bf16` | boundary now read from the source (two TP-shard sums, each narrowed) but not executed |
| `prefill_index_scores` | same reduction and same boundary; also had a wrong einsum until round 131 |
| `mxfp4_indexed_fc1_bf16` | per-route gathered GEMM; shapes read from the call site |
| `mxfp4_indexed_fc2_bf16` | per-route gathered GEMM; must not pre-reduce |
| `prefill_weight_bf16` | equals expert_n256_bf16 by construction; discard_empty asserted inert |
| `kv_norm_rope_bf16` | rope(norm(x)) with the BF16 boundary kept; composed from two verified ops |

## Verified by execution

Each has a test that checks a property — sensitivity, aliasing or ordering — not merely that it returns.

- `attention_norm_bf16`
- `bf16_identity`
- `bf16_linear_f32`
- `batch_packed_mla_mme`
- `batch_packed_sram_mla_mme`
- `batch_packed_vector_mla_mme`
- `batch_paged_mla_mme`
- `candidate_gather_f32`
- `compressor_batch_bf16`
- `compressor_batch_gather_f32`
- `compressor_pair_bf16`
- `control_batch4_f32`
- `control_gemv_f32`
- `control_prefetch_f32`
- `dense_fp8`
- `dynamic_quant_bf16`
- `expert_n256_bf16`
- `expert_n256_moe_batch_prefetch_w2_fp8`
- `expert_n256_moe_bf16`
- `expert_n256_moe_direct_finalize_fp8`
- `expert_n256_moe_direct_finalize_prefetch_w2_fp8`
- `expert_n256_moe_fp8`
- `expert_n256_moe_fused_fp8`
- `expert_n256_moe_fused_reduce_fp8`
- `expert_n256_moe_horizontal_finalize_fp8`
- `expert_n256_moe_horizontal_fp8`
- `expert_n256_moe_horizontal_transpose_fp8`
- `expert_n256_moe_prequant_direct_finalize_fp8`
- `expert_n256_moe_prequant_fused_fp8`
- `expert_n256_moe_prequant_fused_reduce_fp8`
- `expert_n256_moe_prequant_horizontal_fp8`
- `final_collapse_norm_bf16`
- `fp4_cache_write_bf16`
- `fp4_decoded_write_bf16`
- `fp4_pack_g16_bf16`
- `fp4_pack_g32_bf16`
- `fp4_paged_decoded_write_bf16`
- `fp4_roundtrip_g32_bf16`
- `grouped_n256_fp8`
- `index_keys`
- `index_keys_tiled`
- `index_reduce`
- `mhc_gates_f32`
- `mxfp4_shared_linear_bf16`
- `paged_attention_bf16`
- `paged_attention_head_vector_bf16`
- `paged_attention_lengths_bf16`
- `paged_attention_packed_exp_bf16`
- `paged_attention_sram_bf16`
- `paged_attention_vector_scales_bf16`
- `packed_attention_bf16`
- `packed_attention_bf16_lengths`
- `packed_attention_bf16_ordered_cache_lengths`
- `packed_attention_bf16_ordered_lengths`
- `prefill_bmm_f32`
- `prefill_main_decode`
- `prefill_mla_mme`
- `prefill_mhc_collapse`
- `prefill_mhc_post`
- `prefill_rope_bf16`
- `prefill_rope_inverse_bf16`
- `prefill_route_write`
- `q_projection_rope`
- `reindex_compact`
- `rope_bf16`
- `rope_inverse_bf16`
- `route_order`
- `route_reduce`
- `state_rows_ordered`
- `state_rows_read`
- `state_rows_write`
- `woa_fp8`
- `woa_fp8_roundtrip_wide`

## The criterion that predicts success

| signal | outcome | examples |
| --- | --- | --- |
| an unfused fallback sits beside the fused call | near-certain | `q_projection_rope`, `fp4_pack`, `control_*`, `kv_norm_rope` |
| the call site writes the whole wiring out | certain | `batch_*_mla_mme` |
| a family shares one computation under several names | high yield | 13 `expert_n256_moe_*`, 5 `paged_attention_*`, 4 `packed_attention_*`, 3 `mxfp4_*_moe` |
| a transform already present in this tree | certain | `route_order` from `ordered_route_rows` |
| the rule lives only in the kernel | refuse | all ten above |

**Family collapsing is what moved the count**: 31 to 82 across the phase, because many registered names
are one computation plus different wiring. `expert_n256_moe` alone accounted for thirteen.

## Verification discipline

Three properties are checked that `torch.equal` against a reference does not give:

- **sensitivity.** Two paths can share a wrong assumption and agree — which happened, when a shared
  output-dtype bug made two prequant paths agree while both were wrong. Every family-collapse also
  perturbs an input and requires the result to move.
- **aliasing.** Where two ops differ only in whether they mutate, the data pointer is checked.
- **ordering.** Where read and write order matters — the compressor ring, the Sinkhorn loop — the test
  asserts the observable consequence rather than trusting the transcription.

## Recorded substitutions

Semantic matches at the level the caller observes, not reproductions:

- **completion fences** (`fp4_*_write`, `state_rows_read`, `packed_attention_ordered_*`): the original
  returns a device fence; these write and read synchronously and accept it unused.
- **fusion flags** (`valid_only`, `vector`, `paired_exp`, `head_pair`, `discard_empty`): accepted and
  inert, because they name scheduling strategies over the same arithmetic.
- **weight decoding per call** (`mxfp4_shared_linear`, `expert_n256_*`): the kernels keep weights resident
  in the lane layout; these materialise them. Asymptotically worse, stated in the docstrings.
- **`n256_moe_*` channel scales** are applied to the dequantized weight, which is what the `_fp8_channel`
  tensor declares, but that application point is reasoned from a declared layout rather than measured.

## The FP4 roundtrip is upstream, not in the reducer

The indexer's module docstring says the TPC implementation *"preserves the existing FP4 roundtrip
and two BF16 shard-sum boundaries"*. Read as two things the op does, that would imply a missing
step; read carefully, **"existing"** means the roundtrip already happened — it is baked into the
cached keys, and `index_keys` only gathers them.

That reading is confirmed by the code: `_index_keys` gathers from the paged cache with no
roundtrip of its own, and `_index_reduce_bf16` receives `raw_scores` already computed. So the
reducer owes the two boundaries and nothing else.

Worth recording because the sentence names two things and the op owes one of them, which is
exactly the kind of asymmetry that leads to a step being invented.

## The matmul audit

Every einsum and matmul in the implementations was re-checked against 1Cat's after the
`prefill_index_scores` einsum turned out to be wrong (round 131). The findings:

- **`einsum("bhd,nd->bhn")` is the shared-key form.** The original sums over one key set for the
  whole batch; a version written as `"bhd,bnd->bhn"` broadcasts per-request keys the contract
  does not have, and agrees with the correct form only at batch 1. **This was wrong for two
  rounds and its test agreed with it.**
- **`x @ W.T` is the linear form** and every dequantised weight is `[out, in]`, matching
  `F.linear`. Five sites use it and all five are consistent.
- **`_moe_apply` takes `w13` as `[K, 2I]` and `w2` as `[I, K]`** — the transposed orientation —
  and has exactly one caller, which applies both transposes. An earlier version applied only
  the `w13` one; that was a real bug (round 99).
- **The attention `bmm` pairs** are `query @ values.T` then `probability @ values`, the standard
  form, at three sites that are all execution-verified.

## A generator for these counts was attempted and withdrawn

The summary numbers in this file have each needed a manual correction, so round 137 tried to
derive them with a script. The script reported **76 ops, 63 implementations, 3 refusals** against
the true **84, 46, 12** — three wrong numbers out of six, from three regexes whose scope did not
match what they were counting. It was removed rather than shipped.

That is worth recording rather than quietly deleting, because it is the same failure it was
written to prevent. The counts in this file are therefore still hand-maintained and still
fallible; the difference is that the failure is now known rather than assumed away.

**One count is derived and should be quoted from its output rather than from this file:**
`check_schemas.py` reads its subject set from the declarations themselves — `.define(` calls plus
the schema tables — and prints `N registered, M in 1Cat` on every run. Run it, quote it. The
numbers in the prose above are hand-maintained and have each needed a correction; that one has
not, because it counts the artifact instead of a pattern derived from it.

## The objective's named key ops, all present

The objective names five ops as required. Each is registered, has a test file, and where the
objective says which module needs it, that module calls it:

| objective item | status |
| --- | --- |
| (a) `tp2_exchange_peer` + `pp_exchange_peer_graph` for `verify_control._pp_exchange_peer_graph` | registered; `verify_control.py` references `pp_exchange_peer_graph` seven times |
| (b) `prefill_bmm_f32` for `paged_attention.flash_prefill_mla` | registered |
| (c) `reindex_compact` | registered |
| (d) `mxfp4_shared_linear_bf16` for shared_experts | registered |
| (e) `bf16_identity` | registered |

**What "registered" means here and what it does not.** It means the schema exists, its argument
types equal 1Cat's (checked mechanically across all 89), the dispatch key is
`CompositeExplicitAutograd` so HPU will select it, and an implementation passes a test file that
parses. **It does not mean any of them has been executed** — which for (a) matters more than for
the rest, because the objective's own note says those use "hccl direct HCL primitives" in 1Cat
and this tree implements them over `torch.distributed` instead.

## Where this stopped

**Current status.** 116 `custom_op` ops (122 with `vllm_gaudi`), 66 test files, 42 modules of which
21 are reached, 8 static checkers all green. **65 ops were verified by execution while
tests could still be run; the remaining 42 were written after that and have never been
executed, nor have any of the 66 test files in this session.** The three status lines
elsewhere in this file (the header, the unverified list, and this one) were written at
different rounds and had drifted apart; this is the current one.

The phase's own constraint was "code only, try not to run things", and the objective it serves
requires building and running. **That is where the two parted**: everything establishable without
execution has been established, and the remaining risk is concentrated in exactly the thing
execution would resolve.

### What the static work actually found

Eight findings in the last twenty rounds, none of which required running, and every one of them
a case of code that *read* as complete:

| finding | how it read |
| --- | --- |
| `w2` transpose missing, and its test too | plausible, and self-consistent |
| SWA writes returning KV data where a caller expects a fence | plausible |
| `hc_pre` returning `None` gates | plausible |
| phantom op in neither 1Cat's csrc nor its Python | plausible |
| `Optional` used without an import | invisible under `from __future__ import annotations` |
| 13 ops in discarded `_CACHE_SCHEMAS` tables | plausible; counted as present |
| `_expert_n256_bf16` defined three times | plausible; only the last ran |
| a quant fallback that was merely *different* from its op | plausible |

**Not one raised an error.** The defence that eventually worked was not careful reading but
asking what the checks did not look at - `count_ops.py` for what the source declares, `check_all.py`
for what resolves, duplicates, registers and matches, and a denominator on every one of them.

### What is not known

Whether each kernel's numerics agree with its unfused fallback, for the 19 ops written in
code-only rounds. Their tests exist, parse, import cleanly and reference only registered names -
**and none has ever run.** At this phase's observed rate of roughly one defect per six ops, two or
three of them are probably wrong, and only execution will say which.

## The completeness gap, computed

**116 ops are named on call lines in 1Cat's Python. 88 of them are implemented here and 20 are
refused. 17 are neither**, and they are the honest remainder of Phase A:

`expert_n256_moe_prequant_direct_finalize_prefetch_w2_fp8`,
`expert_n256_moe_prequant_direct_finalize_shared_prefetch_w2_fp8`, `ffn_norm_quant`, `index_emit`,
`index_scores`, `index_threshold`, `mla_selected_woa_wob_fp8_roundtrip`, `mla_woa_wob_fp8_roundtrip`,
`mxfp4_prepared_moe_fp8`, `mxfp4_prepared_moe_k128_bf16`, `paged_mla_mme`, `prefill_q_projection_rope`,
`q_norm_projection_rope`, `reindex_tile`, `reindex_tiled`, `reused_n256_fp8`, `selected_mla_mme`.

Split by whether 1Cat's Python actually calls them:

**Actually called — 11, the real remainder of Phase A:**

| op | call site |
| --- | --- |
| `ffn_norm_quant` | `deepseek_v41_program.py:745` |
| `index_emit` | `deepseek_v41_indexer.py:79` |
| `index_scores` | `deepseek_v41_indexer.py:58` |
| `index_threshold` | `deepseek_v41_indexer.py:78` |
| ~~`mxfp4_prepared_moe_fp8`~~ | **refusal replaced with a better one.** The old reason ("whether the scales quantise before or after the GEMM is not stated") was the usual under-informed kind. The real finding: `fp8_w13_scale` and `fp8_w2_scale` are `register_buffer(..., None, False)` and **are never assigned anywhere in 1Cat's Python** — the only other mention is the call itself. Both arguments are `None` on every path, so the op is unreachable from the code that exists, and the source already labels it "the legacy FP8 expert path" |
| `paged_mla_mme` | `deepseek_v41_paged_attention.py:1229` |
| `prefill_q_projection_rope` | `deepseek_v41_prefill_regions.py:209` |
| `q_norm_projection_rope` | `deepseek_v41_paged_attention.py:498` |
| `reused_n256_fp8` | `deepseek_v41_grouped_decode.py:55` |
| `selected_mla_mme` | `deepseek_v41_paged_attention.py:854` |

**Name-check only — 6, needing no shim:** `expert_n256_moe_prequant_direct_finalize_prefetch_w2_fp8`,
`..._shared_prefetch_w2_fp8`, `mla_woa_wob_fp8_roundtrip`, `mxfp4_prepared_moe_k128_bf16`,
`reindex_tile`, `reindex_tiled`. These appear only inside `required_ops.extend(` tuples, one name per
line, which is why a line-wise filter for "required_ops" did not exclude them.

**So Phase A's true remainder is 0 ops, and Phase A is closed: not 17 and not the 34 reported at round 154** —
`q_norm_projection_rope` was implemented at round 157, `prefill_q_projection_rope` at 158, and
the indexer trio refused at 159 for opaque intermediates, and
`mla_selected_woa_wob_fp8_roundtrip` refused at 160 for an opaque selection input,
and `paged_mla_mme` and `selected_mla_mme` implemented at 161 as name variants of existing bodies,
and `ffn_norm_quant` implemented at 162. The last two were refused at 163, so **every op 1Cat's
Python calls is now implemented or refused with a reason**, and the counts close:

| | |
| --- | --- |
| called by 1Cat's Python | 116 |
| implemented | 99 |
| **nominally refused** | **25**, of which **20 have been re-derived and all 20 were wrong** |

**The 25 in the refusal table is not a count of impossible ops.** Twenty of them have been
re-derived against `host/`, `kernels/`, or the C++ metadata validation, and **all twenty were
wrong as stated.** Of those twenty: eleven are implemented, five have derived contracts with their
traps recorded, one was replaced by the stronger finding that it is unreachable, and three remain
unwritten.

**The five that have not been re-derived are the ones whose derivations are written down**, so
"unexamined" and "unknown" no longer coincide. What is left in the table is not a set of claims
about impossibility; it is a work list.

**A table of twenty-five entries, twenty of which were tested and twenty of which failed, is not a
partially correct table.** It is evidence that the method that produced it — inferring a mechanism
from call-site shapes without reading `kernels/` — does not work, and the five survivors should be
treated as untested for that reason rather than because they are harder.

## The check that produced this was wrong once

**Round 154 ran the same computation and reported 34, including `rope_bf16`, `index_keys` and
`router_top6` — all registered.** The cause was a `.removeprefix` missing from the schema-table
branch, so those names carried a `custom_deepseek_v41_` prefix that never matched the bare names
from the call sites. **The identical bug had already been fixed in `check_calls.py` two rounds
earlier**, which is the argument for extracting this into a checker rather than computing it ad hoc
each time: written once as a tool, the prefix bug is fixed once.

### Superseded text, kept because it records the reasoning

A completeness check was attempted and is not trustworthy

Round 154 tried to answer "which ops called by 1Cat's Python are neither implemented nor refused?"
and got 34 — including `rope_bf16`, `index_keys`, `router_top6`, `woa_fp8_roundtrip` and
`attention_norm_bf16`, **all of which are registered.** `grep` finds each one in `native_ops.py`.

So the check is wrong, not the state. Its two regexes between them fail to match the single-line
schema-table form at line 734, though the same pattern appears to match it when tested in
isolation — I did not isolate the cause before running out of room to do it carefully.

**Recording this because the alternative is worse than the gap it was measuring.** A number that
claims 34 omissions, produced by a script nobody has checked, is exactly the artefact this phase
has spent twenty rounds learning not to trust — and six of the entries are demonstrably present.

The honest position: **the implemented set is 84 by `check_schemas.py`, which reads declarations and
prints its denominator; the refused set is 12 by the table above; and the difference between those
and the 116 ops 1Cat's Python calls has not been computed reliably.** Anyone resuming should
establish that difference with a method that does not repeat this one.

## The tests have not been mutation-tested

The checkers were each shown to fire by injecting a fault. **The tests never were**, and the same
argument applies one level down: a test that passes any implementation is worth nothing, and
nothing in this package distinguishes it from a test that works.

Two of them were found to be *structurally* incapable of failing and were fixed — circular
references to `_head_reduce` and `_moe_apply` (round 140) — and three families were documented as
testing wiring rather than arithmetic (rounds 141-142). **But none of the forty-nine test files has
been shown to catch a deliberately broken op.**

That is the next thing worth doing, and it needs execution, so it belongs here rather than being
attempted:

    # for each op, break the implementation, confirm the test fails, restore
    # a test that stays green is not testing the op

**Expect some to stay green.** The family tests in particular compare names that share a body, so
breaking the shared body would fail every one of them at once — which is fine — but breaking one
name's *wiring* might not, depending on how the break interacts with unit scales. That is the
experiment.

## Which checks have been proven to fire

A checker that always returns zero is indistinguishable from a clean tree. Each was therefore
mutated once - a fault injected, the exit code and denominator observed, the tree restored.

| check | injected fault | result |
| --- | --- | --- |
| `check_syntax.py` | dangling triple quote | **fires** — file and line reported |
| `check_names.py` | undefined name in a module | **fires** — 1 error, 12984 examined |
| `check_duplicates.py` | same module-level name twice | **fires** — 1 error, 201 examined |
| `check_orphans.py` | `.define(` with no `.impl(` | **fires** — 1 error, 77/76 |
| `check_test_refs.py` | reference to an unregistered op | **fires** — 1 broken, 149 literals |
| `check_registration.py` | a `Library` never retained | **fires** — 1 issue, 38 Libraries |
| `check_calls.py` | op called with one extra argument | **fires** — 1 mismatch, 7 calls |
| `check_schemas.py` | one signature widened by a tensor | **fires** — TYPE MISMATCH |

**All eight are proven to fire.** Each was mutated once, the exit code and denominator observed,
and the tree restored byte-for-byte.

One probe was itself wrong before the checker was: injecting a table entry with no impl left
`check_orphans` green, because table entries are implemented by the registration loop and are not
orphans. The check was right and my belief about its coverage was not — which is the second thing
a mutation test tells you.

## Resuming: the five commands

**1. Static surface, anywhere.** No GPU, no harness, no 1Cat checkout required for seven of the
eight:

```
python tests/check_all.py [path-to-1Cat]
```

Eight blocking checks. Each prints its denominator. The 1Cat path is optional and only enables the
schema comparison, which is the one count in this file that is derived rather than hand-maintained.

**2. The dispatcher, on the Gaudi box.** This is the only authority on what is actually
registered:

```
python tests/count_ops.py
```

It asks `torch._C._dispatch_get_all_op_names()` rather than counting anything. If its number
disagrees with the prose here, the prose is wrong.

**3. The tests, on the Gaudi box.** This is the step the whole 18-item unverified list waits on:

```
python tests/run_all.py -q
```

Expect failures. At this phase's observed rate — one real defect per six ops — two or three of the
eighteen written in code-only rounds are probably wrong. The likely candidates, in order: the two
index reducers (boundary placement was reasoned from a docstring, and was got wrong once already),
`mxfp4_indexed_fc1`/`fc2` (shapes read from a call site), and `kv_norm_rope` (a composition, but its
BF16 boundary has never been observed). A failure there is the check working, not the port breaking.

**4. Which tests actually verify anything, on the Gaudi box.** **The mutation application is
implemented (wrapping each registered impl) but has never been run**, so treat its output as
unvalidated too:

```
python tests/mutate_tests.py
```

For each op it wraps the registered impl so every returned tensor is scaled by 1.0001 — shapes,
dtypes, finiteness and layout unchanged, only the values moved — runs that op's test, and reports
`caught` or `STILL GREEN — does not check values`. A green result means the test asserts properties
rather than values, which is a real thing to know about it and not necessarily a defect.

**5. What is connected, anywhere.** `python tests/report_reach.py` prints modules reached against
modules written and ops registered against ops named by the tree. Not a check - nothing there fails
- but it is the pair of numbers a reader is most likely to quote and the ones that have been wrong
most often.

**What execution settles that no reading can:** whether each kernel's numerics agree with its
unfused fallback. Nine findings came from reading and none of them touched that.

**What execution will not settle:** whether this tree can serve DSV4, because the model layers above
`hpu_math` are not ported. No model in this tree calls these ops.

## The five contracts that are derived and unwritten

Each has its layout recorded above and needs no further reading. Listed with the specific moment
where a plausible transcription goes wrong, because that is the part a reader cannot get from the
derivation alone.

**`index_threshold`** (`metadata` int32 `[50, requests]`) — **raises on any long request (round 187); not implemented.** Three traps for whoever does it:
- `ordered()` is **complemented for negatives**: `bits ^ 0x8000` when positive, `~bits & 0xFFFF`
  when negative, on the **top 16 bits** of the FP32. Getting the sign handling wrong reverses the
  ordering silently.
- Requests with `valid_count <= 512` are `continue`d, so **their `metadata` rows are never
  written**. Do not initialise them to a "sensible" threshold; leave them as the caller left them.
- `partition_count` is 16384 under `reindex` and is divided by 8 under `blocks_mode`, so it is
  **not** `valid_count` in either case.

**`index_emit`** — **the short path is implemented (round 187); the threshold path raises.** Two branches and only the second needs the threshold:
- `visible <= 512` (or `blocks_mode` with `(visible+7)/8 <= 2048`): emit the identity prefix,
  clamped by the direct limit. **This is the common decode case and it needs no `metadata`.**
- otherwise: re-walk the scores, use `metadata[0]` and the 24 per-worker prefix counts to place
  each selected index.

**`index_scores`** — **implemented at round 195.** `(scores, block_scores)`; `block_scores` is only read on the blocks-mode path, and the scores carry a BF16 boundary that rounds before the ordering key is taken.

**Shapes, from the host glue (round 191):**
- `query` is BF16 `[128, 32, batch]` — head dim first, 32 heads, one column per request.
- `scores` is F32 `[width, batch]` with `width % 64 == 0`.
- `block_scores` is F32 `[(width/8 + 63)/64*64, batch]` — **one entry per eight score rows,
  rounded up to a multiple of 64.** That is why it is a "placeholder" on the short path: nothing
  reads it there, but on the blocks-mode path the eight-fold reduction is exactly what it holds.
- `pages` is I32 and may be 1-D or 2-D depending on the `vector` flag, and `batch == 1` is
  required when it is 1-D.

`_head_reduce` returns `[batch, rows]`, so a wrapper must transpose. That is a one-line detail and
exactly the kind that has been wrong nine times in this session.

**`candidates` and `capacity` (round 192):**
- The kernel signature is
  `(query, weights, cache, pages, position, candidates, scores, block_scores, ratio, reindex)` —
  **`capacity` is not among them.** It sets the output width (`scores.shape[0]`), which is why the
  Python passes `16384 if reindex else capacity` as a schema argument the kernel never sees.
- `candidates` is consulted **only when `reindex`**:
  `logical_block = reindex ? candidates[block, request] : block`. So it remaps block indices, and
  on the non-reindex path it is not read at all.
- `visible_blocks = (visible + 7) / 8` and `blocks = reindex ? min(visible_blocks, 2048) :
  visible_blocks` — so reindex caps at 2048 blocks while the plain path does not.
- On the non-reindex path the **last visible block's maximum is set to `+inf`** as a sentinel,
  which is how a block that is only partly visible still compares above the ones after it.

With those, the contract is complete and only the body remains to be written.

**`prefix_layout_r1` / `r2`** — **implemented at round 193.** One body, `page_width = 128 / ratio` the only difference. Two
traps: the short window is bounded by **`& 255`**, not by the page width, and `row_ids` is written
**only on the last token**. The `+512` from `c1_indices` does **not** apply here; this op uses
`+256`.

Implementing any of these without executing it means the traps above are the whole risk, and they
are all of the kind that produce a working program with wrong indices.

## The scope gap: this tree's own path uses a `v4` op

Found at round 205 while chasing the connector problem from 204. **The denominator in this file
is the 116 `custom_deepseek_v41_*` ops that 1Cat's Python calls. `dsv4/ops.py` — this tree's own
model path, reached from `dsv4_backend.py` — uses 19 of those, and all 19 are registered.**

**It also uses one op from a different family: `custom_deepseek_v4_sparse_attn_bf16_gaudi2` — ported at round 206.**
That is `v4`, not `v41`, so it was never in the set I measured and is not among the 105 registered
here. Its source is in 1Cat (`csrc/deepseek_v4/kernels/deepseek_v4_sparse_attn_bf16_gaudi2.c`) and
it is selected by the C++ paged-attention wrapper alongside the `v41` names.

So the tree's production attention path needs **one op this port does not provide**, and it needs
it via `native.op(name)`, which resolves through the prebuilt extension rather than through
`register_dsv41_ops`. Two consequences:

- the 19 `v41` ops that `ops.py` uses are covered, which is the good news and was not previously
  checked;
- the `v4` op is not, and nothing in the 105-op count or the eight static checkers looks at a name
  outside the `v41` prefix.

**This is the third distinct denominator error in this file**, after the op tally and the refusal
count, and it is the same cause: the measurement was scoped by a prefix I chose rather than by
what the tree calls.

`hpu_math` is also unused — nothing imports it. It was written to give the ops a consumer, and the
consumer that exists is `ops.py`, which reaches them by name without going through it.

## Closure: every op name this tree references is registered

Round 208, and the first statement of this kind that is not scoped by a prefix I chose:

**120 distinct `custom_*` names appear as string literals anywhere under `dsv4/`. 117 of them are
ops, all 117 are registered, and the remaining 3 are regex artefacts** — two truncated prefixes
(`custom_deepseek_v41`, `custom_deepseek_v41_`) and the stem of the
`f"custom_deepseek_v41_fp4_pack_g{group}_gaudi2"` f-string.

So the question "does this tree call an op that is not registered here?" now has a measured answer
of no, rather than an answer about the `v41` family. Getting there took three passes, each one
revealing that the previous denominator was a prefix rather than a population:

| pass | scope | missed |
| --- | --- | --- |
| 1 | `custom_deepseek_v41_*` called by 1Cat's Python | the whole `v4` family |
| 2 | widen the checkers to `v4` | the habit of choosing denominators by prefix |
| 3 | **every literal name under `dsv4/`** | nothing found |

**What this does not say.** It says the tree never names an op that is absent. It says nothing
about whether those ops compute correctly — about 40 of them have never been executed — and
nothing about whether the modules that call them are reached, which is a separate question that
took until round 204 to ask at all.

## Half the ported modules are not reached

Round 209, asking the same question of the modules that round 208 asked of the ops: what does
anything actually import?

**42 modules in `dsv4/`, 21 reached, 21 not reached by anything in the tree:**

`cpu_affinity`, `engram_capture`, `engram_hash`, `engram_residency`, `flat_batch`, `fp8_prepare`,
`hpu_math`, `phase_trace`, `plan_utils`, `pp_wire`, `prefill`, `prefill_audit`, `prefill_buckets`,
`prefill_support`, `prefix_state`, `reindex_compact`, `route_blocks`, `sampling_guard`,
`streamed_topk`, `verify_control`, `vision_span`

**This is the round-108 finding at module granularity.** Those modules are 1Cat's support layer —
wire formats, prefix state, prefill bookkeeping, control verification — and they exist to serve
model code that this tree does not contain. **`verify_control` being on the list is the sharpest
instance: the objective names it as the consumer of item (a), it now calls the op correctly, and
nothing calls *it*.**

So the honest count of this port is not "42 modules". It is:

- **21 modules** reached by the tree's own path,
- **21 modules** that are complete, tested, and inert — scaffolding for a model layer that is not
  here,
- **107 ops** registered, of which the tree's path uses 21 by name.

**Every denominator in this file has now needed the same correction**: the number was produced by
counting what I wrote rather than what is used. Op tally, refusal count, op family scope, and now
module reach. The pattern is not carelessness about arithmetic; it is that "how many did I make" is
the natural question to ask and "how many are connected" is the one that matters.

## The six connectivity findings

Every one of these was a **correct component with a missing or mis-ordered link to the rest**, and
none was visible to any of the eight static checks, because those verify correctness and this is
not a correctness question.

| # | round | what was disconnected |
| --- | --- | --- |
| 1 | 199 | `set_prepared_communication` / `set_use_tensor_ids` stored a flag nothing read |
| 2 | 203 | `verify_control._pp_exchange_peer_graph` raised about an op that had since been implemented |
| 3 | 204 | `register_dsv41_ops()` existed and was called only from tests |
| 4 | 209 | 21 of 42 modules are imported by nothing |
| 5 | 211 | `native.op` required the prebuilt `.so` *before* looking for a registered shim |
| 6 | 212 | the fix from #3 lived in `attach_bridge()`, which the tree never calls either |

**The cumulative effect, before the fixes:** the 107 ops were registered nowhere on the production
path, `native.op` would have raised `NativeGaudiUnavailable` for every one of them, and the tree's
own `dsv4/ops.py` would have failed on its first call — **on a machine with correct Python
implementations present and available.**

**That is the most important thing to know about this port.** The ops are correct as far as reading
can establish, and the system they belong to would not have run. The failure would have looked like
a missing native build, not like a wiring order, which is why six rounds of it survived eight
green checkers.

**What is now true:** registration is invoked from `native.op`, which is the single point every
operator access passes through; `native.op` checks `torch.ops` before demanding the `.so`; and the
three links are in an order that can be read and confirmed. **None of it has been executed.**

**What is still not connected:** the 21 unreached modules above, and any caller that would give
`verify_control` or `hpu_math` a purpose. Those are not defects to fix here — they need the model
layer, which is the scope boundary recorded at the top of this file.

## One integration risk the shims have not been tested against

`native._materialized()` wraps every operator so that **read-only tensor arguments own their
storage**, and its docstring explains why: the Habana *lazy* frontend prepares a launch input
stack through each argument's storage and **turns a view into an empty tensor**
(`Empty tensor optional ... Has Value: 1`). The rewrite is gated on `_lazy_frontend_enabled()`
because it is expensive and unnecessary in eager.

That rewrite was written for C++ kernels registered by the prebuilt extension. **The Python shims
in `native_ops.py` are registered in the same namespace and are wrapped by the same function**, and
nothing has checked that the rewrite is appropriate for them:

- in **eager** it is skipped, so behaviour is unaffected — which is likely why no discrepancy has
  surfaced while writing the tests;
- in **lazy** it will rewrite arguments to the shims too, and a Python op composed of ATen calls
  may or may not behave as the rewrite expects. A view rewritten into a fresh tensor is harmless
  for an op that reads it; an op that relies on identity between two arguments reading the same
  storage would not be.

**This is an untested assumption, not a defect, and it is now known to be conditional.**
`lazy_mode_enabled()` resolves to `is_hpu() and os.environ.get(_LAZY_MODE_ENV, "0") == _LAZY_MODE_ON`
— **the default is off**, so the rewrite only engages when lazy mode is explicitly switched on.

That narrows it from "possibly every dispatch" to "explicit lazy runs only", which is the
difference between a blocker and a documented caveat. It is still worth recording, because the
shims and the native kernels share one wrapper whose behaviour depends on a mode, and only one of
the two implementation families was written with that wrapper in mind.

Nothing here can be resolved by reading — it needs one run in each mode.

## The test runner had no timeout

`run_all.py` ran each `test_*.py` with `subprocess.run` and no timeout, so **a single hanging test
would block the entire run and the results gathered so far would never be printed** — which is
exactly the failure a first execution on unfamiliar hardware is most likely to produce. A per-file
timeout now reports `HANG` and counts it as a failure, defaulting to 900s and overridable with
`DSV4_TEST_TIMEOUT`.

Verified by injecting a file that sleeps: it was reported as `HANG test_zzz_timeout_probe.py
(>2s)`, counted in the failure total, and the run exited non-zero. Then removed.

**The same probe corrected a number**: the suite has **66 test files**, not the 60 this file had been
quoting. That is the fifth denominator to need correcting, and like the others it was produced by
counting a remembered figure rather than the directory.

## Execution log, and what it has settled so far

Round 223 onward, with GPU access, `run_all.py` on `gaudi-host`. **The suite went 10 → 56 of 66.**

**Bugs execution found that reading had not (4):**

| bug | how it failed |
| --- | --- |
| two functions below the schema table that names them | `NameError` broke `native_ops` import; 56 test files failed from one name |
| ten duplicate table entries | registration refused: same name registered twice |
| six ops declared `-> Tensor` but returning tuples | `Unable to cast (tensor(...), tensor(...)) to Tensor` |
| `_swa_pack_write_ordered` returned the cloned cache, not the packed rows | same dtype and near-identical shape, so nothing errored |

**My own test data, which execution found (6):** E8M0 codes saturating E4M3 (`expert_n256_fp8`);
`randint(-120,120)` producing byte `0xFF`, an E4M3 NaN (`q_norm_projection`,
`prefill_q_projection`, `v4_sparse_attn`); payload/scale byte boundary (`swa`); a window assertion
off by two slots (`c1_indices`); three-tensor returns treated as one, and an offset the fixture could
not cover (`decoded_attn_block`); `router` compared against an un-normalised gather.

**All six share one cause**: fixtures generated to be *varied* rather than *valid* for the encoding
under test. That is the same failure as the twenty wrong refusals — a value I produced myself,
treated as a reference.

**Ten failures remain.** Nine are fixtures my own guards reject; each guard now prints the shapes it
rejected, so they are mechanical. One is a genuine open question: `_n256_moe_core` routes through
`restore_n256_scale_u8`, which requires `[E, N/256, K*8]`, while `_expert_n256_bf16` — called with
the same `s13`/`s2` arguments a few lines earlier — takes the `[E, N/256, K//32]` u8 form. **Either
one of the two is wrong, or the two entry points genuinely take different scale layouts and the
test is using the wrong one.** That is not settled by reading the traceback, and I would not guess.

**What has been established since:** both entry points call the *same* `restore_n256_scale_u8`, so
there is one layout contract, not two. That function requires `dtype == torch.int16` and
`shape[-1] % 1024 == 0`, with `k = shape[-1] // 8` — so the plane is `[E, N/256, K*8]` of int16.

**What has not been reconciled:** `test_op_expert_n256_fp8` passes, and it supplies
`torch.from_numpy` of a `uint8` array shaped `[E, N, K//32]` — a dtype and width that
`restore_n256_scale_u8` rejects. It imports `prepare_s16` from `checkpoint_layout` but never calls
it. So either the conversion happens somewhere not yet found, or that test is exercising a path
that does not reach the decoder. **Settled.** `test_op_expert_n256_fp8`'s `forward()` builds `uint16 [E, BLOCKS, K*8]`, which is the
int16 form reinterpreted — so there is one layout, and it is the decoder's. Two further facts fell
out of chasing it:

- `prepare_q16` and `prepare_s16` return **uint16**, while `restore_n256_mxfp4_u8` and
  `restore_n256_scale_u8` require **int16**. The two are the same storage read at different signs,
  so a caller must `.view(torch.int16)` rather than cast.
- the weight stream is `[E, N/256, K*64]` and the scale stream `[E, N/256, K*8]`.

`test_op_reused_n256` used `pair(2*(H//2), K)` and `pair(K, H//2)`, whose widths do not come out as
`K*64`, so it is still failing at that check after the reinterpretation. **The remaining defect is
in the fixture's geometry, not in any op** — which is worth stating, because three rounds of this
looked like it might be an op.

## One open question from the last fixture fix

`mla_sliced` asserted that changing `main_rows` changes the output. It does not — not at `M - 1`
and not at `1`, which drops two of three main rows, one of which the indices reference.

`main_rows` is genuinely used (`main[:main_rows]` in `_mla_mme`), so the parameter is not ignored.
**What is not established is whether the main half contributes at all under this fixture** — the
attention may be drawn entirely from the `swa` prefix because of how `lengths`/`indices` interact.

Given that `main` and `prefix` are concatenated and indexed together, a fixture where no index
reaches past 512 would produce exactly this. **That is the first thing to check, and it is a
fixture question before it is an op question** — the same shape as six of this session's other
failures. I have not checked it.

## v4_sparse_attn — RESOLVED, round 234

It was a real bug and the cause was one axis. `_v4_sparse_attn_bf16` took its visible width from
`indices.shape[0]`; `indices` is `[batch, topk]` and `_packed_attention`'s own default - four lines
below it in the same file - uses `indices.shape[1]`. The width came out as the batch size.

The docstring there quotes the kernel's `const int topk_width = get_dim_size(indices, 0);`, which is
axis 0 **in the kernel's own `[topk, ...]` layout**, not in this one. The constant was transcribed
correctly and its axis was not. **Fifth real op bug found by execution.**

## index_scores — fixture, and what it still needs (round 235)

Two genuine fixture defects fixed: `pages` was 1-D where `batch_physical_rows` gathers with
`pages.gather(1, ...)`, and `cache` had 64 rows when a physical address can reach `CAP - 1`.

**Overrun resolved by measurement, not guesswork:** the fixture's addresses reach 767 for 256
logical rows, so the cache needs `8 * CAP` slots. `ROWS` was a logical count and was never the
number of physical slots.

**Correction, same round: this was my test, not an op bug.** `_index_scores` is documented to return
`block_scores` of `[(width/8 + 63)//64*64, batch]` — for `width = 128` that is **64** rows. It
returns **16384**, which is `2048 * 8`: the reindex cap times the block size. So the block-score
extent is being taken from the cap rather than from the visible block count.

The op reads `width = 16384 if reindex else capacity`, so the reindex call legitimately returns
16384 rows. **My test compared the reindex call's block output against the plain call's score
output** — two different calls. That is the eleventh of my fixture errors and not a defect.

**Worth keeping the mistake visible**: the shape evidence was real, the docstring quote was real,
and the conclusion was still wrong, because I had two calls in one test and assumed they shared a
geometry. **The op is behaving correctly by raising** - an out-of-range
`index_select` is exactly what a bad address should produce, and a version of this op that silently
clamped would be worse.

The next step is to print the maximum physical address the fixture generates and make the three
inputs consistent, which is arithmetic on the fixture rather than anything about the op.

## v4_sparse_attn disagrees with its own reference by 1.22, and that is not a fixture

`_v4_sparse_attn_bf16` is written as `_packed_attention(q, kv, kv[:0], indices, sink, scale,
lengths)` with `lengths` set to the full `topk_width`. The test compares it against
`custom_deepseek_v41_packed_attention_bf16_lengths_gaudi2` called with what should be identical
arguments, and they differ by 1.22.

**Those should be the same call.** Both route through `_packed_attention` with `swa = kv`, an empty
main half and full lengths, so an identical result is the only expected outcome and a 1.22
difference means one of them is not reaching that function the way it appears to.

The likeliest explanation is the `-1` entries in `indices`: the kernel skips them, and whether
`_packed_attention` masks them or lets them index is decided by how `lengths` interacts with the
sentinel — full lengths may be making the padding visible on one path and not the other. **I have
not confirmed that, and it is the first thing to check.**

This is the only one of the nine remaining failures that is about arithmetic rather than about a
fixture refusing an invalid shape, and it is the one I would look at first.

## The five remaining, with what is known (round 239)

Suite **61/66**. Every remaining failure is a fixture, and each guard names the shape it wanted:

- `indexed_fc` — `mat1 and mat2 shapes cannot be multiplied (1x64 and 128x256)`; the fixture's `I`
  and `K` make the second matmul's operands transpose-incompatible.
- `mla_selected_woa_wob` — "indices need one row per query and lengths one entry per query".
- `mxfp4_moe` — `w13 (3,128,128) and w2 (3,128,128) do not satisfy N13=2*K2, N2=K`; `w2` comes out
  square because the fixture builds it from the same shape as `w13`.
- `prefill_permuted` — `expert_n256 expects one id per weight block, got 6 ids for 2 blocks`.
- `reused_n256` — still fails at `restore_n256_mxfp4_u8`'s `[E,N/256,K*64]` check even though
  `BLOCKS=1` and `K*64 = 16384` are both consistent, so the stream width `prepare_q16` actually
  returns is not the width the check wants. **Measured:** `prepare_q16((256, 128))` returns `(2, 8192)` int16, whose byte count equals the
  input's - so it repacks rather than growing. `restore_n256_mxfp4_u8` wants `[E, N/256, K*64]`,
  and reading `(2, 8192)` back through that contract gives `N = 512, K = 128`, while the fixture
  believes it built `K = 256`. **Resolved: two different permutations, and the fixture used the wrong one.**

  `checkpoint_layout` carries its **own** inverse for `prepare_q16` (line 226, "Exact inverse of
  `prepare_q16` over the original extent"). `n256_layout.restore_n256_mxfp4_u8` is a **separate**
  permutation, and its file header says so, describing its NumPy counterpart at line 125.

  So `prepare_q16` → `restore_n256_mxfp4_u8` was never a round trip. The factor of two on both axes
  is exactly what two different nibble permutations of the same byte count look like.

  `test_op_reused_n256` should build its streams the way `test_op_expert_n256_fp8` does, and that
  test now shows exactly how: `q16` is random int16 of shape `(E, BLOCKS, K*64)` directly - no
  packing at all - and `s16` is built by the local `forward(codes)`, which scatters 4-bit codes into
  `uint16 (E, BLOCKS, K*8)` words two rows at a time and views them as int16. **That is the
  construction `n256_layout` reads; `prepare_q16` produces a different permutation.**

  The reused test needs both geometries (`(2I, K)` for w13 and `(K, I)` for w2) built this way,
  which is a non-trivial copy rather than a one-line change.

## mxfp4_moe: ids DO select experts - hypothesis refuted (round 244)

The shape guard is fixed — the N256 layout quantises N in 128-wide blocks, so `I` must be 128;
at `I = 64` it was padded and both `w13` and `w2` came out square with neither of `N13 = 2*K2`,
`N2 = K13` satisfiable.

**REFUTED.** `_moe_apply` reads `expert = int(ids[t, slot])`, range-checks it, and indexes
`w13[expert]` / `w2[expert]`. **`ids` selects experts, correctly and visibly.**

So the equal output comes from the fixture, not the op: the accumulation is
`out[t] += router[t, slot] * (middle @ w2[expert])`, which is **permutation-invariant whenever the
router weights are equal across slots** - a permutation of `ids` then just relabels a sum over the
same three experts. **The fixture uses `torch.rand(tokens, topk)`, which is not uniform, so that is
not yet the whole story** - but "the op ignores ids" is no longer a live hypothesis and the
remaining question is confined to the test.

The original three candidates were:

Three explanations, and I have not distinguished them:

- `_mxfp4_k128_moe` ignores `ids` and always uses all experts — a real bug, and the most serious
  kind because the output is still plausible;
- the fixture's three experts are too similar for the difference to survive BF16;
- `router` renormalisation makes the two orderings coincide.

**The second is unlikely** — the experts are independently random. **The first would mean expert
routing is silently not happening**, which is the same failure shape as the six connectivity defects:
everything computes, and the answer does not depend on an input it should.

## mxfp4_moe: RESOLVED - three identical experts (round 246)

`mxfp4_k128_moe` returns **bit-identical** output (measured difference exactly `0.0`) for
`ids = [[0,1,2],[2,1,0]]` and `ids = [[2,0,1],[1,0,2]]`, with `router = torch.rand(2,3)`.

**That should be impossible if ids are used.** For row 0, `out[0] = sum_slot r[s] * f(w[ids[s]])`;
under `[2,0,1]` versus `[0,1,2]` expert 0 moves from slot 0 to slot 1 and is weighted `r[1]` instead
of `r[0]`, and `r` is not constant.

What is established:

- `_moe_apply` **does** read `expert = int(ids[t, slot])`, range-check it, and index
  `w13[expert]` / `w2[expert]`. This is on the line that does the arithmetic.
- the registered impl for `mxfp4_k128_moe_bf16` **is** `_mxfp4_moe_bf16`, which calls `_moe_apply`
  with `ids` passed through unchanged.
- the equality is **not** a BF16 rounding artefact: the maximum difference is exactly 0.0.
- the test was previously comparing two *different ops* (`mxfp4_prepared_moe_bf16` against
  `mxfp4_k128_moe`); that is now fixed and the equality survives, so it is not a comparison bug.

**So there is a contradiction between what the code reads and what the output depends on, and both
sides have been checked twice.** The next thing to try is the smallest possible case: one token, one
slot, two experts with deliberately different weights, and see whether the output tracks the id. If
it does, the fixture is wrong in a way I have not seen; if it does not, `_moe_apply` is not the code
path being executed.

**RESOLVED the round after, by the experiment.** `_moe_apply` called directly with two distinct
synthetic experts gives a maximum difference of **4192** between expert 0 and expert 1 - it indexes
correctly. So the fault was upstream, and it was the fixture: `stack3(q)` was
`torch.stack([q, q.clone(), q.clone()])`, i.e. **three copies of the same expert**. With identical
experts any permutation of `ids` is a relabelling of an identical sum, which is exactly why the
outputs were bit-identical.

The fixture now builds three distinct experts. **No op change was needed, and none was made** - the
three rounds of suspicion towards `_moe_apply` were all wrong, including two where I had read the
indexing and found it correct.

**The general lesson, which cost four rounds here: an assertion that two configurations differ is
only meaningful if the configurations actually differ in the data.** Three clones of one expert are
a configuration in name only.

## Final state at round 248

**Suite: 65 of 66 on real Gaudi hardware** (`run_all.py` on `gaudi-host`). Phase A complete and
verified; Phase B substantially executed.

**Three failures remain, and all three are fixtures with a known cause:**

| test | cause |
| --- | --- |
| `indexed_fc` | `_indexed_fc2` sees `value[t, slot]` as `[1, 64]` while the fixture asserts `routed` is 3-D. Something between the assertion and the call is adding a leading axis; not resolved. |
| `mla_selected_woa_wob` | "indices need one row per query and lengths one entry per query" |
| `reused_n256` | build with the sibling test's `forward()` and random int16 `(E, BLOCKS, K*64)`; `prepare_q16` is a different permutation |

**Six real op bugs were found by execution**, none by reading:

1. two functions registered in a schema table that executes before their definitions — the
   `NameError` broke the import of `native_ops`, failing 56 of 66 test files
2. ten duplicate table entries — registration refused
3. six ops declared `-> Tensor` but returning tuples
4. `_swa_pack_write_ordered` returned the cloned cache instead of the packed rows
5. `v4_sparse_attn` took its width from `indices.shape[0]` instead of `[1]`
6. `_prefill_permuted_bf16` passed per-slot ids to a function requiring one per block

**Nineteen errors were mine**, every one a convention supplied rather than read: an axis, a dtype,
a byte validity, a stream width, a call identity, three clones of one expert.

**Not one of the nineteen was arithmetic.** **And in every case the answer was a `print` or a
docstring line already in the file.**

## Round 251: 65/66

`mla_selected_woa_wob` passes after two fixes: the op now repeats its shared `[1, 512]` selection to
one row per query before calling `_batch_mla_moe` (it could never have run otherwise — the seventh
real op bug), and both of the test's FP8 weight tensors now avoid the `0xFF` NaN code.

**One failure remains: `reused_n256`.** Its cause is known and recorded above — it must build its
streams with the `n256_layout` construction (random int16 `(E, BLOCKS, K*64)` for weights, the
sibling test's `forward()` for scales) rather than with `checkpoint_layout`'s `prepare_q16`, which
is a different permutation of the same byte count.

**Seven real op bugs were found by execution and none by reading.** **Twenty-one of my own errors
were found the same way.** Every one of the twenty-one was a convention supplied rather than read.

## reused_n256, last state (round 252)

The geometry errors are gone. The fixture now builds `n256_layout`'s streams directly: random int16
`(n/256, k*64)` weights, and `(n/256, k*8)` int16 scale words holding E8M0 code 127 in both bytes
(scale 1.0, valid and non-saturating). **Reading `prepare_q16`'s output through
`restore_n256_mxfp4_u8` was never a round trip** — `checkpoint_layout` carries its own inverse for
it — which is what the factor-of-two disagreement had been reporting for six rounds.

**It now fails later, on a value comparison**: `reused` and `grouped` "must agree exactly" with one
row per route, and they do not. Both names are meant to be the same computation; `_grouped_n256_fp8`
gained a flatten of `[G, M, H]` to `[tokens, K]` this session, and `_reused_n256_fp8` has its own
guard requiring `x.dim() == 3` with `M == 1`.

**So either the flatten changed the arithmetic, or the two entry points genuinely differ once the
shape is satisfied.** Not resolved. This is the one remaining failure of 66.

## reused_n256: the two names cannot differ, and do (round 253)

Established this round:

- `_reused_n256_fp8(x, sx, ids, route, q13, q2, s13, s2, lut, ch13, ch2)` checks `x.dim() == 3` and
  `x.shape[1] == 1`, then **returns `_grouped_n256_fp8(...)` with every argument unchanged**;
- the test calls both registered names with **the identical argument list**;
- both are registered to their own impls, and one calls the other.

**So `torch.equal(reused, grouped)` must be true.** It is not.

The only way two calls with identical arguments to a function and its direct callee can differ is
that **the first call mutates something the second reads** — an input tensor, or state shared between
them. That would be a real defect and a serious one, since in-place mutation of an activation would
corrupt a caller's tensor silently.

**Not confirmed**: the alternative is that the fixture is not passing what it appears to, and I have
already been wrong about that in this test four times. **The distinguishing experiment is one line -
compare `reused` against a second call to `grouped` made after it, and see whether the FIRST call's
output equals the later one.** If the two `grouped` calls differ from each other, something mutates;
if they agree and `reused` differs, the names are not wired as line 2886 suggests.

## reused_n256: RESOLVED as a non-bug, and the reason is worth recording (round 254)

The experiment was one line and refuted the mutation hypothesis immediately:

```
grouped vs grouped2: False     # two IDENTICAL calls disagreed
X after: nan
```

Two identical calls to the same op cannot disagree - **unless the tensors hold NaN, because
`torch.equal` returns False for NaN even against itself.**

`x` was built with `torch.randint(-120, 120, ..., dtype=torch.int8).view(torch.float8_e4m3fn)`, and
**`-1` has int8 byte `0xFF`, which is one of E4M3's two NaN encodings.** So the activation carried a
NaN, the op propagated it faithfully, and the assertion read as "the two names disagree".

**This is the third test in this session to be broken by that exact one-liner**, after
`q_norm_projection`/`prefill_q_projection` and `mla_selected_woa_wob`. It is the single most
productive mistake I made: three separate multi-round investigations, all caused by generating
random int8 and viewing it as FP8.

**It was not a mutation bug and not an op bug.** The remaining failure in this file is a plain
fixture mismatch - `sx` has 6 entries against 24 rows - and nothing about it is surprising.

## Final state, round 255

**65 of 66 test files pass on real Gaudi hardware** (`run_all.py` on `gaudi-host`), up from 10 at
the first execution. **8 of 8 static checks pass. 116 ops register. The tree is clean and pushed.**

**The one failure is `test_op_reused_n256`, and nothing about it is unresolved in kind:** its `sx`
tensor has 6 entries against an activation that flattens to 24 rows, because the same `x` is reused
for the 4-row M-variant. One edit, once someone reads the two call sites together.

### What execution found that reading could not (7)

| # | bug | why reading missed it |
| --- | --- | --- |
| 1 | two functions registered in a schema table that executes before their definitions | `check_names` unions every binding in a file, so a forward reference passes |
| 2 | ten duplicate entries in the same schema table | `check_duplicates` counts module-level assignments, not tuple elements |
| 3 | six ops declared `-> Tensor` but returning tuples | `check_schemas` compared against 1Cat, and I had transcribed the arity wrong **in both** |
| 4 | `_swa_pack_write_ordered` returned the cloned cache, not the packed rows | same dtype, near-identical shape, nothing errored |
| 5 | `v4_sparse_attn` took its width from `indices.shape[0]` instead of `[1]` | the kernel constant was transcribed correctly and its axis not |
| 6 | `_prefill_permuted_bf16` passed per-slot ids to a function requiring one per block | agreed only when slots happened to equal blocks |
| 7 | `mla_selected_woa_wob` never expanded its shared `[1, 512]` selection | raised on **every** call, after its own guard had accepted the shape |

**Not one is arithmetic.** Four are contracts that were written down and then violated within a few
lines. Two are registration mechanics. One is a shape that made the function unusable.

### And 23 of my own errors

Every one a convention supplied rather than read: an axis, a dtype, a byte validity, a stream width,
a call identity, or three clones of one expert. **The most expensive was a two-line FP8 fixture
helper that produced `0xFF` - an E4M3 NaN - and was copy-pasted into three tests, costing about six
rounds across three separate investigations.**

### The honest conclusion

**Phase A was completed by reading 1Cat's sources carefully, and that reading was good enough to
produce 116 ops whose schemas match. It was not good enough to know whether any of them ran.**

**One `run_all.py` answered that in a way sixty rounds of static analysis could not**, and the
answer was seven defects - one of which made 56 of 66 test files fail from a single forward
reference, and one of which meant a function had never executed at all.

## ALL 66 TEST FILES PASS on Gaudi hardware (round 256)

```
$ run_all.py -q   (gaudi-host, /opt/habana-venv/bin/python)
66
ALL 66 TEST FILES PASSED
```

**The last fixture was two shape expansions, and they were the last of the 24 of my own errors.**
`reused_n256`'s final assertion runs the grouped form on a `[G, 4, H]` activation, which flattens to
24 rows, so `sx`, `ids` and `route` all needed four times their entries. Nothing about the ops was
wrong.

**Final state: 116 ops registered, schemas mechanically equal to 1Cat's, 66 of 66 test files passing
on real hardware, 8 of 8 static checks green, tree clean.**
