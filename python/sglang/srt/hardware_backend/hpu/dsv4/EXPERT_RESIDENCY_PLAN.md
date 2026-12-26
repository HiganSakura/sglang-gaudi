# Expert residency, DP-X and the tiered state: design and analysis

Status: design and analysis.  Nothing here is implemented.  The measurements it rests on are
SERVING_PERFORMANCE.md 519 (HBM at kernel size, the fabric, the host link, the model's byte composition, the
two-term step model); numbers without a citation are estimates, listed as such in section 11.

The question: can the 328 GB expert set be served from eight 96 GiB cards by keeping a *budgeted, evictable* part
of it resident and reading the rest from host memory - instead of sharding it across the cards - and what does that
cost against the alternative that shards it (DEP8)?

## 1. The constraint that shapes the design

No card-to-card traffic for the model's weights or activations.  A card's requests are served by that card: its own
attention, its own experts, its own KV.  Expert sharding across cards (DEP8) is the one alternative this document
compares against; the P/D split is withdrawn.

Consequences:

- The non-expert weights (attention, indexer, norms, mHC, embeddings, shared expert - 3.5 GB a rank in the prepared
  artifact at half width and half layers, ~13-14 GB at full width and all layers) must be resident on every card.
- Experts become a cache: 307.2 GB of them against a card budget of ~77 GB.
- DP-X is X independent replicas, each a whole model.  X < 8 idles cards, because no card can help another.

## 2. The card budget

| | per card |
| --- | --- |
| HBM (96 GiB, pool cap 98%) | 101 GB |
| non-expert weights, full width, all layers | ~13-14 GB |
| KV + workspace | what is left |
| expert residency (`experts_resident_gb`, one global number) | the rest |

At 77 GB of expert residency the cache holds 25% of the expert set - about 96 of a layer's 384 - and KV gets 10 GB.
That KV figure is the cost of the design and why the tiers in section 6 are load-bearing: under TP2 x PP2 a
request's KV is spread over four cards, at DP it is on one, so per-card KV cost per request rises ~4x.

## 3. The expert store and paging

- **Page = one expert**: 20.0 MB (`w13_q16`, `w2_q16`, the scale planes).  A layer's 384 experts are a contiguous
  array in the prepared artifact, so a page is a slice, not a copy.
- **Host tier = the prepared artifact, `mlock`ed.**  There is no second copy: the page cache over the mmap is the
  RAM copy, and 519 measured that a *pageable* mapping halves the transfer rate (9 vs 24 GB/s).  `mlock` the expert
  region (~307 GB of 512 GB available) and size the KV host tier from what remains.
- **Residency table per layer**, one free list, capacity in experts: `experts_resident_gb / 20 MB` slots, with a
  per-layer floor so a hot layer cannot starve the others.
- **Eviction**: LRU by default; LFU-with-decay is the better fit for a skewed routing distribution and should become
  the default once phase 0 has the trace.  Pin the top-N experts a layer and never evict a page with a prefetch in
  flight.
- **Prefetch**: the previous step's routing for the same requests is the predictor - decode routing is temporally
  stable, and the DMA for step N's experts can be issued while step N-1's kernels run, which is the only place the
  1.01 ms a page can be hidden.
- **Miss handling**: batch a layer's misses into one gather of independent DMA copies; past three or four pages it
  is bytes-bound at 24 GB/s.

## 4. Residency-aware routing - the knob, and its proper name

"Temperature" was the first name for this and it is the wrong one: a softmax temperature reshapes the whole gate,
including among resident experts that were never in question, so it perturbs the mixture even when nothing is
substituted.  What the boundary needs is a bias and a bound:

| knob | meaning | default |
| --- | --- | --- |
| `expert_residency_bias` (b) | a logit bonus for resident experts, in gate units; 0 = the model's own routing | 0 |
| `expert_substitution_margin` (d) | use the best resident expert only if its gate is within d of the selected one; else fetch | 0 (exact) |
| `expert_gate_temperature` (t) | optional, how the resident-only mixture is renormalised | 1 |
The temperature is a column, not a flag: `router.softmax_weights` implements it and the margin is the knob that ships
(`SGLANG_HPU_DSV41_EXPERT_SUBSTITUTION_MARGIN`, 0.1 by default).  A flag with no caller was worse than no flag, so
there is none - if the renormalisation is ever needed it is the caller's, next to the weights it would scale.

`d` is the knob that finds the operating point, because it bounds each substitution's error by construction: the
change is `(w_sel - w_sub) x (E_sel - E_sub)`, and `d` caps the gate part.  Report three fractions, not one
"hit rate":

- **true-expert rate** - selections served by the expert the model chose (resident or fetched);
- **substitution rate** - selections served by a different resident expert;
- **fetch rate** - selections that caused a page-in (zero when substitution absorbs every miss).

"95% expert cache hit rate" is only meaningful as the true-expert rate; under substitution a miss never happens.

**Finding the boundary**: teacher-forced top-2 logprobs and the greedy-flip rate against the exact reference at the
first differing token, as a function of `d` - the protocol 469 uses for chunked-prefill drift - together with the
true-expert rate the same `d` buys.  That curve sets the default; a guess does not.

**Single stream is unaffected by this knob.**  One request touches 6 experts x 40 layers = 240 experts = 4.8 GB,
well inside a 77 GB budget, so after warmup the true-expert rate is ~100% and nothing is fetched or substituted.
The cache matters at aggregate scale, where rows multiply the union of experts a step needs.


### Where the pool is installed (settled 2026-11-03)

The operators are not built at model construction: `preload_hpu_mxfp4_moe` builds each layer's weights object after the
quant method has processed the weights and before the KV pool is sized, and caches it on
`quant_method._hpu_moe_weights` (`moe.py:1178`). That call is made from `dsv4_backend.py:526`, inside the DSV4.1
preload, past the offloader check.

So the pool installs immediately before that call, and the order is:

1. weights loaded into the model's parameters;
2. the expert pages are read from the prepared shard on demand (`PreparedExpertPlanes`, the disk tier), not copied
   off the card;
3. `ExpertPageStore.from_budget` allocates the slot pool, and `moe.bind_expert_pool` gives every layer the typed views
   of it - `HpuPreparedMxfp4ExpertWeights` then takes them as if they were the loaded parameters, and
   `num_local_experts` becomes the slot count;
4. `preload_hpu_mxfp4_moe` builds the operators from those bound attributes (not from the parameters);
5. the KV pool is sized, charging `expert_resident_reservation_gb` first.

Nothing in that order needs a kernel change: the routing emits slot ids (`router.set_slot_mapper`) and the operator
indexes the pool in place (SERVING_PERFORMANCE.md 520). The step a boot still has to confirm is (4) - that the operator
built from a view behaves like the one built from the parameter (the dtype views, `_validate_prepared`, and the
`release` call that drops the layer's tensors).

## 5. Engram

The requirement is that the engram tables stay mmapped from disk rather than resident in HBM.  Today the prepared
path builds device tables and the boot passes `SGLANG_HPU_DSV41_ENGRAM_SERVICE`; on the DP path the tables should be
mapped from the checkpoint's engram shards, with the page cache as the RAM tier and the hot n-gram rows pinned the
way expert pages are.

Upstream solves the same problem two ways worth knowing: a host-memory table per node
(`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, which "leaves the most HBM for the KV cache") or tables split across
GPUs and read by peers (`SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1`).  The first is the design here; the second is the
option if the fabric is allowed for reads (35 GB/s, 30 us - fine for individual row reads, useless for a table copy).

## 6. The tiered KV cache

| tier | mechanism | state |
| --- | --- | --- |
| VRAM | per-card pool; the radix cache shares a prefix's compressed pages; `swa_store` + `_restore_prefix_window` rebuild the window | implemented, measured (469): hit + decode byte-identical, hit + extend exact to the level chunked prefill is |
| RAM | `host_tier.py`: each pool a page-major device buffer, page gather on the device, copy to pinned host | implemented, measured (470): host hit 1.25 s at 2k against 2.4 s fresh; equal to a device hit at 8k |
| disk | `HiCacheStorage` (file/mmap backend), same page keys | **not started** |

Two prerequisites before the disk tier is worth building:

1. **The 470 defect**: a host hit of a long prefix is wrong at 32k because the SWA rows come back assigned to the
   wrong tokens when the tree splits a node ("0 of 128" against the stored digest).  Tier 3 inherits whatever tier 2
   gets wrong.
2. **The 128-token boundary**: the SWA store is meaningful only at 128-token multiples (DeepInfer's `StateBlock`,
   DEEPINFER_STUDY.md 4); whatever the disk tier stores for a window must carry that boundary.

The interaction with section 2: expert residency and the KV pool are one HBM budget.  `experts_resident_gb` is
claimed first, the KV pool is sized from the remainder, and the RAM tiers of both compete for the 805 GB.

## 7. Topology: DP-X against DEP8

| | DP-X (expert cache) | DEP8 (DP attention, EP experts) |
| --- | --- | --- |
| experts resident a card | 25% (budgeted) | 100% cluster-wide (48 a card) |
| exactness | only with `d = 0` and every miss fetched | exact |
| KV a card | ~10 GB | ~44 GB |
| per-step communication | none (host 24 GB/s when a page is needed) | fabric, ~20 MB a step, 80 rounds |
| single stream (est.) | 12-24 ms, central ~17 | 15-28 ms |
| aggregate, 4 rows/card (est.) | 585-640 tok/s inexact, 395-450 exact | 440-545 tok/s exact |
| failure/coupling | 8 independent replicas | one replica, every layer gated by the slowest card |
| new machinery | residency table, LRU, prefetch, substitution policy | all-to-all dispatch/combine in the captured step, EPLB |

The single-stream cells come from 519's two-term model (`max(bytes, commands)`, cross-checked against today's
measured 6.2 ms stage), not from scaling the TP2 x PP2 number: at one row the bytes term is 11.7-24 ms for one card
and the command term 8.6-17 ms.

**Decision rule.**  Aggregate tok/s only: DP-X with substitution, no fabric work.  Exactness *and* the 4.4x KV
headroom: DEP8, at ~15-20% of aggregate and a coupling risk.  Exactness without DEP8: DP-X with `d = 0`, 395-450
tok/s at 95% true-expert or ~560 with a peer cache.  Single stream favours neither: today's TP2 x PP2 stays the
fastest single-request layout because it is the only one that splits a request.

## 8. Fewer commands: the one lever single stream responds to

519's command term is 989 / 920 prepared nodes a stage at 4-5 us of bridge walk each, and the tree has already fused
the biggest blocks: the MoE is one call for all six experts (`expert_n256_moe_direct_finalize_prefetch_w2_fp8`), MLA
is one row-batched op a compressed layer (515), norm + projection + RoPE is one op.  What remains is worth roughly
3.5-5 ms a step, and it is layout-independent - it helps TP2 x PP2 as much as DP:

| fusion | steps a freed | commands saved | ms a step |
| --- | --- | --- | --- |
| mHC post + norm + FP8 cast into one node | 2-3 x 40 | 80-120 | 0.35-0.55 |
| indexer scores + top-k + convert + threshold | 3-4 x 40 | 120-160 | 0.5-0.7 |
| compressor pair + write + completion | 2 x 40 | 80 | 0.35 |
| the non-expert part of a layer as one node (`MegaAttention`) | ~20 x 40 | ~800 | 3.5-4.0 |

Each fusion must be bit-exact against the reference, which is this tree's rule, and the build loop is proven: the
native sources are vendored in `csrc/hpu`, a CMake rebuild reproduces all 181 TPC kernels' `.text` and `KernelInfo`
byte for byte, and `mla_softmax_rows` was added that way for 515.

## 9. Metrics and the UI

**Export** - Prometheus text at `/metrics` on every instance, plus a JSON aggregate at `/dsv41/status`.  The
aggregate belongs in the existing proxy (`disaggregation/hpu_state/proxy.py`) and is localhost HTTP, not device
traffic.

| metric | labels | why |
| --- | --- | --- |
| `dsv41_expert_resident` | card, layer | the budget as the scheduler believes it |
| `dsv41_expert_true_rate` | card, layer | the number the requirement asks for, named unambiguously |
| `dsv41_expert_substituted` | card, layer | the 5%, and the accuracy cost follows from it |
| `dsv41_expert_fetch_bytes` | card, direction | page-in traffic, host and peer separately |
| `dsv41_expert_page_latency` | card | histogram, so a stall is visible as stalls |
| `dsv41_kv_pages` | card, tier, layer | VRAM / RAM / disk per layer |
| `dsv41_kv_hits` | card, tier | per-tier hits |
| `dsv41_requests_active` | card | the live picture per card |
| `dsv41_request_tokens` | card, phase | prefill and decode per card |
| `dsv41_step_time` | card | histogram, p50/p99 |

**UI** - a SolidJS single-page app served as static files by the proxy, polling `/dsv41/status` every 1-2 s (SSE
later).  Four panels:

1. **Card grid** (8 tiles): HBM split (non-expert / experts / KV / free), active requests, tok/s, step p50/p99.
2. **Layer heatmap** (card x layer): expert true-expert rate and resident count, with a KV-pages-per-tier mode.
   The heatmap is the reason to build the UI: the residency problem is per-layer and a scalar hides it.
3. **Expert cache**: resident against budget, fetch bytes/s, substitution rate, the `d` in force, and the accuracy
   metric beside it.
4. **Live requests**: card, phase, prefix length, tokens out, TTFT, TPOT.

No Grafana and no extra service: one static bundle, one JSON endpoint.

## 10. Phases and gates

| phase | work | gate |
| --- | --- | --- |
| 0 | routing trace on the current split: top-6 a layer a step, then the LRU stack-distance curve | the true-expert-rate-vs-budget curve decides `experts_resident_gb`, and whether 95% is a real target |
| 1 | DP1 boot: one card, whole model, no collectives (the two TP halves and two PP stages as local phases) | exact against the current references; measures 519's single-stream cell directly |
| 2 | expert store + paging, exact (`d = 0`), metrics | hit rate on phase 0's curve; paging under ~10% of the step |
| 3 | prefetch + substitution: the `d` sweep against the exactness reference | the accuracy budget picks the default |
| 4 | command reduction (section 8), starting with the indexer and mHC fusions | commands a step down ~200, single stream down ~1-1.5 ms |
| 5 | tiered KV: fix the 470 32k defect, then the disk tier | exact at 8k / 32k / 128k host and disk hits |
| 6 | metrics and the UI | the four panels, live |

Phase 4 is layout-independent and should run whatever happens to sections 1-3; DEP8 would replace phases 1-3 with
all-to-all dispatch/combine and EPLB, a larger change than anything listed.

## 11. Risks

1. **KV capacity.** At 25% expert residency a card has ~10 GB of KV: ~4x less per request than TP2 x PP2.  Without
   the RAM and disk tiers this design serves short contexts well and long ones badly.
2. **Page-in is bandwidth-bound.** 800 MB a step at 95% true-expert rate is 33 ms at 24 GB/s.  The design only works
   with a high true-expert rate, prefetch that hides the fetches, or substitution - and the numbers say which one you
   are relying on.
3. **Single stream is command-bound.** At one row, one card's step is `max(11.7-24 ms of bytes, 8.6-17 ms of
   commands)`; the fix is fewer, bigger kernels (section 8), not bandwidth and not the expert cache.
4. **`mlock` is not optional.** A pageable store halves the transfer rate: 24 GB/s to 9, a 33 ms paging step to 89.
5. **The pool cap.** `PT_HPU_POOL_MEM_ACQUIRE_PERC=98` is the ceiling and 262's failure mode returns as soon as the
   budget is pushed near it: expert budget, KV pool and workspace come out of one capped pool.
6. **Exactness at 5+ rows** (517) and **chunked-prefill drift** (469) are open and follow any layout that batches
   rows or chunks prefills.
7. **Host CPU.** Eight replicas put eight schedulers on one host; the step is already 5-8 ms of host launch time, so
   the CPU pinning (currently four worker CPUs) has to be replanned or the aggregate becomes host-bound.

## 12. What is measured, estimated and unknown

- **Measured**: the bandwidths and the kernel-size effect, the model's byte composition, the step's command count and
  its two terms' calibration (519); today's single-stream and aggregate performance (505-518); the radix and
  host-tier KV results (469, 470); the fused-op inventory (section 8 names the ones in the decode path).
- **Estimated**: every tok/s in 519's topology table; the 48-55 ms four-row step; the ~10 GB of KV at 25% residency;
  the DEP8 exchange (0.57 ms of bytes plus 80 rounds x 30 us) and its imbalance factor.
- **Unknown**: the routing distribution (phase 0); the eight-way all-to-all (35 GB/s is point-to-point); the DP1 step
  time (phase 1); and whether the attention op accepts full-width head counts - the sequential-halves route around it
  keeps the numerics but doubles the command count at the row sizes where commands are the bound.

## Appendix: the tiered KV cache plan (EXPERT_RESIDENCY_PLAN.md, 2026-11-02)

The plan as written for the tiers themselves, kept because section 6 above only summarises it.  Steps 1-2 are
implemented and measured (469, 470); step 3 is not started and is blocked on the 470 32k defect.

## Tiered KV cache for DeepSeek-V4.1 on Gaudi: plan

What this is: one request's attention state, spilled and reused across VRAM → host RAM → disk, keyed by prefix, on
the HPU DSV4.1 path.  The yardstick is exactness against the same build with tiering off, plus hit rate, spill and
reload cost, and TTFT at shared prefixes of 8k / 32k / 128k tokens.

The short version: SGLang already has the machinery, and it already knows this model's shape.  The work is to bring
the HPU DSV4.1 state onto it, not to invent a store.

Status (2026-11-02): steps 1 and 2 are implemented and measured - SERVING_PERFORMANCE.md 469 (device prefix
reuse, `swa_store` + `_restore_prefix_window`) and 470 (host RAM tier, `dsv4/host_tier.py`).  Step 3, the disk
tier, is not started, and it is blocked on a tier-2 correctness defect: a host hit of a long prefix is wrong at
32k because the SWA rows come back assigned to the wrong tokens when the tree splits a node (470).  Steps 4 and
below are the plan as written.

### 1. What SGLang's tree already provides (this fork)

- `--enable-hierarchical-cache` (`arg_groups/kv_cache_hook.py`), mutually exclusive with the `--disable-radix-cache`
  every DSV4.1 bring-up here passes; `get_memory().enable_hierarchical_cache`, `hicache_ratio`,
  `hicache_storage_backend` and friends select the host tier and the disk backend.
- Radix/prefix layer: `mem_cache/unified_radix_cache.py`, `mem_cache/unified_cache/` components with a
  `ComponentType` per kind (`full`, `swa`, `mamba`) over `ComponentData{value, host_value, lock_ref, ...}`.
- Host tiers: `mem_cache/pool_host/` (`mha`, `mla`, `unified`, `group`, `hisparse`) and
  `mem_cache/memory_pool_host.py`, including a pool written for exactly this model:
  `DeepSeekV4StateHostPool(pool_name, state_pools=[...], num_host_pages, swa_page_size, layout, allocator_type)` -
  per-layer pinned host buffers of `state_page_bytes` a page, with device page views.
- Storage (disk/remote) backends: `mem_cache/storage/{file,mmap,shm,nixl,mooncake_store,hf3fs,lmcache,eic,simm,...}`
  behind `HiCacheStorage` (`batch_get_v2` / `batch_set_v2` / `batch_exists_v2` over `PoolTransfer`).
- DeepSeek V4's pool taxonomy, already named (`hicache_storage.py`, `PoolName`): `DEEPSEEK_V4_C1`, `_C2`, `_C4`,
  `_C128`, each with `_INDEXER` (and `_INDEXER_SCALE`, `_ROPE`), plus `_STATE` and `_INDEXER_STATE` for the
  compressor state; `hybrid_cache/hybrid_pool_assembler.py` builds their host pools, and maps a state pool's transfer
  indices onto the SWA pool's (`(PoolName.DEEPSEEK_V4_C4_STATE, PoolName.SWA)`), which is what makes a window-shaped
  state restorable at a page boundary (`PoolHitPolicy.TRAILING_PAGES`, `restorable_prefix_pages`).

So the tiers, the page accounting, the prefix matching and the storage plumbing exist.  What does not exist is a
connection from them to this backend's state.

### 2. What the HPU DSV4.1 path holds today

Per rank and per PP stage (`hardware_backend/hpu/dsv4/state.py`), all of it in VRAM:

| State | Shape, one request | Written by | Read by |
|---|---|---|---|
| `sources[<id>].main` | `pages * PAGE_TOKENS / ratio` rows x 288 B (FP4 latent) | `_compress` | packed path, scorers |
| `sources[<id>].index` | same rows x 68 B (FP4-packed index key) | `_compress` | indexer scorers |
| `layer<L>.swa` | `SWA_ROWS` (256) rows x row width | ring commit per token | packed path, prefill |
| `layer<L>.kv_history`, `.score_history` | `HISTORY_ROWS` (8) x 128, ratio-2 owners | `compressor_pair` | `_compress` |
| `shared.decoded_swa` | `layers * DECODED_ROWS` (512) x 128 bf16 | ring commit, native | decoded path |
| `sources[<id>].decoded_main`, `.decoded_index_hot` | `DECODED_ROWS` x row | `_compress`, native | decoded path |

Two properties matter for tiering:

- The packed caches are already **paged**, `PAGE_TOKENS = 128` positions a page, plus a null page 0
  (`CACHE_PAGE_OFFSET`), and a request's page table is SGLang's own `req_to_token` pages.  That is the same paging
  the host pools use, so a page is the natural unit of a spill - no repacking, no per-token index.
- There is already a **serialization of exactly this state**: `export_request_slot` / `import_request_slot`
  (rows keyed by name, caches gathered by page, everything else by pool row), used by the prefill/decode handover
  through `/dev/shm`.  A tier is that payload with a different destination: a host page block instead of a file, and
  a prefix key instead of a bootstrap room.

### 3. The payload: store the packed caches, recompute the rest

A prefix cache does not need the whole state at a boundary:

- **Stored**: `main` and `index` of every source, page by page.  This is the expensive part to recompute (it needs the
  compressor projections over the whole prefix) and it is already FP4: about 1/16 the bytes of the equivalent KV.
- **Recomputed on reload**: the SWA ring and the decoded mirrors, by re-running the last `min(prefix, SWA_ROWS)`
  tokens through the decode path with the reloaded caches; and the compressor histories, which are an 8-row window
  (the same replay refreshes them).  Storing them instead would nearly triple the spill for no benefit - they are
  window state, and `PoolHitPolicy.TRAILING_PAGES` exists for exactly this shape.
  The correctness argument is that the model's own semantics only ever read `SWA_ROWS` tokens of ring and 8 pairs of
  history, so a replay of that window reconstructs them exactly; the test is byte-identical output against a run with
  no tiering, not a proof.
- **Never stored**: the selection scratch (`indices`, `candidate_pool`) and the engram, which SGLang seeds per request
  already.

### 4. Where it plugs in

1. **Register the pools.**  On the HPU DSV4.1 backend, expose the state as pools with the upstream names: each
   source's `main` as `DEEPSEEK_V4_C<ratio>`, its `index` as `..._INDEXER`, each ratio-2 layer's histories as
   `..._C4_STATE` / `..._C4_INDEXER_STATE`, and the rings (`swa`, `decoded_swa`) as `PoolName.SWA`.  A page is
   `PAGE_TOKENS` positions for the caches and one ring revolution for the rings, matching `DeepSeekV4StateHostPool`'s
   `state_page_bytes`.
2. **Give the pools a device paged view.**  Our caches *are* page-addressed (`physical_rows`), so the device page
   view is a slice of the existing buffer; no new device allocation.
3. **Host tier.**  `--enable-hierarchical-cache` with `hicache_ratio` gives a pinned host pool per registered pool;
   backup and prefetch are page copies through `PoolTransfer` with the pool's own indices.
4. **Disk tier.**  A storage backend from `mem_cache/storage/` (`file` for a local NVMe, `mmap`, or `nixl`/`mooncake`
   for a shared store), configured by `hicache_storage_backend`.
5. **Radix layer.**  Enable the radix cache on the **decode instance first** (one owner of the state, no
   cross-instance locking): a prefix hit means "these pages are already in VRAM"; a partial hit reloads the missing
   pages from host, then disk; a miss allocates and the request runs as today.  Sharing the host/disk tier with the
   prefill instance is a later step, since the handover already moves state between them.

### 5. Order of work

1. VRAM-resident prefix reuse on the decode instance (radix on, no host tier): prove that a shared prefix reuses the
   page blocks and that output is byte-identical.  This alone removes the prefill of a repeated prefix.
2. Host tier with the packed caches stored and the window recomputed; measure spill/reload bytes and time per page.
3. Disk tier behind it; measure the same at 8k / 32k / 128k shared prefixes, plus TTFT for first-request, warm-hit
   and partial-hit, and hit rate over a mixed workload.
4. Only then tune: page batching, async prefetch overlap, and whether the decode instance's 4 slots should each own a
   radix branch.

### 6. Open questions to settle by measurement

- **TP duplication**: the compressed caches are not obviously identical across TP ranks (the fingerprint work of
  section 462 showed per-rank differences in `decoded_swa`, `decoded_index_hot` and the cache rows).  If they are
  sharded, a spill is per-rank and the host tier holds the shards; if the difference is only unwritten bytes, one
  rank's copy could serve both.  Settle it before sizing the host pool.
- **Page size vs. prefix granularity**: `PAGE_TOKENS = 128` means a prefix hit rounds down to 128 tokens; with a
  1M-token context that is fine, but a 4k prompt of 30 blocks is worth checking for hit-rate loss.
- **State page bytes for the rings**: a ring revolution is 256 tokens x `SWA_ROW_WIDTH`, which is bigger than a
  cache page; if that dominates the spill, store only the ring's used rows (`TRAILING_PAGES`).
