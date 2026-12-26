# Expert residency, DP-X and the tiered state: design and analysis

> **Provenance**: this document was recovered from the development session log and committed so that the design
> it describes is versioned with the code that cites it. Where the code below disagrees with it, the code is what
> runs and SERVING_PERFORMANCE.md records the divergence.

Status: design and analysis.  Nothing here is implemented; the measurements it rests on are SERVING_PERFORMANCE.md
519, and the numbers quoted without a citation are estimates that 519 lists as such.

The question: can the 328 GB expert set be served from eight 96 GiB cards by keeping a *budgeted, evictable* part
of it resident and reading the rest from host memory - instead of sharding it across cards - and what does that
cost against the alternative that shards it (DEP8)?

## 1. The constraint that shapes the design

No card-to-card traffic for the model's weights or activations.  A card's requests are served by that card: its own
attention, its own experts, its own KV.  Expert sharding across cards (DEP8) is the one alternative this document
compares against, and it is the only reason the P/D split survives at all - the split *is* a card-to-card transfer,
of KV.

Consequences:

- The non-expert weights (attention, indexer, norms, mHC, embeddings, shared expert - 3.5 GB a rank in the prepared
  artifact at half width and half layers, ~13-14 GB at full width and all layers) must be resident on every card.
- Experts become a cache: 307.2 GB of them against a card budget of ~77 GB (521 GiB minus non-expert and KV).
- DP-X is X independent replicas, each a whole model.  X < 8 idles cards, because no card can help another.

## 2. The card budget

| | per card |
| --- | --- |
| HBM (96 GiB, pool cap 98%) | 101 GB |
| non-expert weights, full width, all layers | ~13-14 GB |
| KV + workspace | what is left |
| expert residency (`experts_resident_gb`, one global number) | the rest |

At 77 GB of expert residency the cache holds 25% of the expert set - about 96 of a layer's 384 - and KV gets 10 GB.
That KV figure is the cost of the design and the reason the tiers below are load-bearing: under TP2 x PP2 a
request's KV is spread over four cards, at DP it is on one, so per-card KV cost per request rises ~4x.

## 3. The expert store and paging

- **Page = one expert**: 20.0 MB (`w13_q16`, `w2_q16`, the scale planes).  A layer's 384 experts are a contiguous
  array in the prepared artifact, so a page is a slice, not a copy.
- **Host tier = the prepared artifact, `mlock`ed.**  There is no second copy: the page cache over the mmap is the
  RAM copy, and 519 measured that a *pageable* mapping halves the transfer rate (9 vs 24 GB/s).  `mlock` the expert
  region (~307 GB of 512 GB available) and size the KV host tier from what remains.
- **Residency table per layer**, one free list, capacity in experts: `experts_resident_gb / 20 MB` slots.  A per-layer
  floor prevents a hot layer from starving the others.
- **Eviction**: LRU by default; LFU-with-decay is the better fit for a skewed routing distribution and should become
  the default once phase 0 has the trace.  Pin the top-N experts a layer (never evict), and never evict a page that
  has a resident prefetch in flight.
- **Prefetch**: the previous step's routing for the same requests is the predictor - decode routing is temporally
  stable, and the DMA for step N's experts can be issued while step N-1's kernels run, which is the only place the
  1.01 ms a page can be hidden.
- **Miss handling**: batch a layer's misses into one gather of independent DMA copies; the cost is bytes-bound
  (24 GB/s pinned) once more than three or four pages are needed.

## 4. Residency-aware routing - the knob, and its proper name

"Temperature" was the first name for this and it is the wrong one: a softmax temperature reshapes the whole gate,
including among resident experts that were never in question, so it perturbs the mixture even when nothing is
substituted.  What the boundary needs is a bias and a bound:

| knob | meaning | default |
| --- | --- | --- |
| `expert_residency_bias` (b) | a logit bonus for resident experts, in gate units; 0 = the model's own routing | 0 |
| `expert_substitution_margin` (d) | use the best resident expert only if its gate is within d of the selected one; else fetch | 0 (exact) |
| `expert_gate_temperature` (t) | optional, how the resident-only mixture is renormalised | 1 |

`d` is the knob that finds the operating point, because it bounds each substitution's error by construction: the
change is `(w_sel - w_sub) x (E_sel - E_sub)`, and `d` caps the gate part.  The reported numbers must be the three
fractions, not one "hit rate":

- **true-expert rate** - selections served by the expert the model chose (resident or fetched);
- **substitution rate** - selections served by a different resident expert;
- **fetch rate** - selections that caused a page-in (zero when substitution absorbs every miss).

"95% expert cache hit rate" is only meaningful as the true-expert rate; under substitution a "miss" never happens.

**How to find the boundary**: teacher-forced top-2 logprobs and the greedy-flip rate against the exact reference at
the first differing token, as a function of `d` - the protocol 469 already uses for the chunked-prefill drift - plus
the true-expert rate the same `d` buys.  That curve, not a guess, sets the default.

## 5. Engram

The requirement is that the engram tables stay mmapped from disk rather than resident in HBM.  Today the prepared
path builds device tables and the boot passes `SGLANG_HPU_DSV41_ENGRAM_SERVICE`; on the DP path the tables should be
mapped from the checkpoint's engram shards, with the page cache as the RAM tier and the hot n-gram rows pinned the
same way expert pages are.

Upstream solves the same problem two ways worth knowing: a host-memory table per node
(`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, which "leaves the most HBM for the KV cache") or tables split across
GPUs read directly by peers (`SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1`).  The first is the design here; the second is
the option if the fabric is allowed for reads (35 GB/s, 30 us - fine for individual row reads, useless for a table
copy).

## 6. The tiered KV cache

| tier | mechanism | state |
| --- | --- | --- |
| VRAM | per-card pool; the radix cache shares a prefix's compressed pages, `swa_store` + `_restore_prefix_window` rebuild the window | implemented, measured (469): hit + decode byte-identical, hit + extend exact to the level chunked prefill is |
| RAM | `host_tier.py`: each pool exposed as a page-major device buffer, page gather on the device, copy to pinned host | implemented, measured (470): host hit 1.25 s at 2k vs 2.4 s fresh; equal to a device hit at 8k |
| disk | `HiCacheStorage` (file/mmap backend), same page keys | **not started** |

Two prerequisites before the disk tier is worth building:

1. **The 470 defect**: a host hit of a long prefix is wrong at 32k because the SWA rows come back assigned to the
   wrong tokens when the tree splits a node ("0 of 128" against the stored digest).  Tier 3 inherits whatever tier 2
   gets wrong, so this is a correctness blocker.
2. **The 128-token boundary**: the SWA store is meaningful only at 128-token multiples (DeepInfer's `StateBlock`
   rule, DEEPINFER_STUDY.md 4).  Whatever the disk tier stores for a window must carry that boundary.

The interaction with section 2: the expert residency and the KV pool are one HBM budget.  `experts_resident_gb` is
claimed first, the KV pool is sized from the remainder, and the RAM tiers of both compete for the 805 GB.

## 7. Topology: DP-X against DEP8

| | DP-X (expert cache) | DEP8 (DP attention, EP experts) |
| --- | --- | --- |
| experts resident a card | 25% (budgeted) | 100% cluster-wide (48 a card) |
| exactness | only with `d = 0` and every miss fetched | exact |
| KV a card | ~10 GB | ~44 GB |
| per-step communication | none (host 24 GB/s when a page is needed) | fabric, ~20 MB a step, 80 rounds |
| single stream (est.) | 18-22 ms | 21-27 ms |
| aggregate, 4 rows/card (est.) | 585-640 tok/s inexact, 395-450 exact | 440-545 tok/s exact |
| failure/coupling | 8 independent replicas | one replica, every layer gated by the slowest card |
| new machinery | residency table, LRU, prefetch, substitution policy | all-to-all dispatch/combine inside the captured step, EPLB |

**Decision rule.**  If aggregate tok/s is the only objective: DP-X with substitution, no fabric work.  If exactness is
required *and* the 4.4x KV headroom is required: DEP8, at ~15-20% aggregate and a coupling risk.  If exactness is
required and DEP8 is not acceptable: DP-X with `d = 0` and paging, at 395-450 tok/s (95% hit) or ~560 (98%, peer
cache).  Single stream favours neither: today's TP2 x PP2 remains 1.3-1.9x faster because it is the only layout that
splits a request.

## 8. Metrics and the UI

**Export** - Prometheus text at `/metrics` on every instance, plus a JSON aggregate at `/dsv41/status` for the UI.
The aggregate belongs in the existing proxy (`disaggregation/hpu_state/proxy.py`) and is plain localhost HTTP, not
device traffic, so it does not touch the constraint.

| metric | labels | why |
| --- | --- | --- |
| `dsv41_expert_resident` | card, layer | the budget, as the scheduler believes it |
| `dsv41_expert_true_rate` | card, layer | the number the user asked for, named unambiguously |
| `dsv41_expert_substituted` | card, layer | the 5%, and its accuracy cost follows from it |
| `dsv41_expert_fetch_bytes` | card, direction | page-in traffic, split host/peer |
| `dsv41_expert_page_latency` | card | histogram, so a stall is visible as stalls |
| `dsv41_kv_pages` | card, tier, layer | VRAM / RAM / disk per layer |
| `dsv41_kv_hits` | card, tier | per-tier hit counts |
| `dsv41_requests_active` | card | the live picture per card |
| `dsv41_request_tokens` | card, phase | prefill vs decode per card |
| `dsv41_step_time` | card | histogram; pairs with the above |

**UI** - a SolidJS single-page app served as static files by the proxy, polling `/dsv41/status` every 1-2 s (SSE
later).  Four panels:

1. **Card grid** (8 tiles): HBM split (non-expert / experts / KV / free), active requests, tok/s, step p50/p99.
2. **Layer heatmap** (card x layer): expert true-expert rate and resident count; a second mode for KV pages per tier.
   The heatmap is the reason to build the UI at all - the residency problem is per-layer, and a scalar hides it.
3. **Expert cache**: resident total against budget, fetch bytes/s, substitution rate, the `d` in force, and the
   accuracy metric from section 4 next to it.
4. **Live requests**: card, phase, prefix length, tokens out, TTFT, TPOT.

No Grafana and no extra service: one static bundle, one JSON endpoint.

## 9. Phases and gates

| phase | work | gate |
| --- | --- | --- |
| 0 | routing trace on the current split: top-6 a layer a step, then the LRU stack-distance curve | the true-expert-rate-vs-budget curve decides `experts_resident_gb` and whether 95% is a real target |
| 1 | DP1 boot: one card, whole model, no collectives (the two TP halves and two PP stages as local phases) | exact against the current references; measures the single-row step that 519's estimates rest on |
| 2 | expert store + paging, exact (`d = 0`), metrics | hit rate on phase 0's curve; paging under ~10% of the step |
| 3 | prefetch + substitution: the `d` sweep against the exactness reference | the accuracy budget picks the default |
| 4 | tiered KV: fix the 470 32k defect, then the disk tier | exact at 8k / 32k / 128k host and disk hits |
| 5 | metrics and UI | the four panels, live |

DP-X is phase 2's default target because it needs no fabric and no new kernels; DEP8 would replace phases 1-3 with
all-to-all dispatch/combine and EPLB, which is a larger change than anything in this list.

## 10. Risks

1. **KV capacity.** At ~25% expert residency a card has ~10 GB of KV: ~4x less per request than TP2 x PP2.  Without
   the RAM and disk tiers this design serves short contexts well and long ones badly.
2. **Page-in is bandwidth-bound.** 800 MB a step at 95% true-expert rate is 33 ms at 24 GB/s.  The design only works
   with (a) a high true-expert rate, (b) prefetch that hides the fetches, or (c) substitution - and the numbers say
   which one you are relying on.
3. **Per-call overhead bounds single stream** wherever the model runs (519): one row is 4-5x off the achievable
   bandwidth because of kernel count, so a DP card's single-stream time is ~18-22 ms and can only be improved by
   fewer, bigger kernels.
4. **`mlock` is not optional.** A pageable store halves the transfer rate, which turns a 33 ms paging step into 89 ms.
5. **The pool cap.** `PT_HPU_POOL_MEM_ACQUIRE_PERC=98` is the ceiling and the 262 failure mode returns as soon as
   the budget is pushed near it: the expert budget, the KV pool and the workspace all come out of one capped pool.
6. **Exactness at 5+ rows** (517) and **chunked-prefill drift** (469) are open and follow any layout that batches
   rows or chunks prefills.
7. **Host CPU.** Eight replicas put eight schedulers on one host; the step is already 5-8 ms of host launch time, so
   the CPU pinning (currently four worker CPUs) has to be replanned or the aggregate is host-bound.

## 11. What is measured, estimated and unknown

- **Measured**: the bandwidths and the kernel-size effect (519); the model's byte composition (519); today's
  single-stream and aggregate performance (505-518); the radix and host-tier KV results (469, 470).
- **Estimated**: every tok/s in 519's topology table, the 48-55 ms four-row step, the ~10 GB of KV at 25% residency,
  the DEP8 exchange cost (0.57 ms of bytes plus 80 rounds x 30 us) and the imbalance factor.
- **Unknown**: the routing distribution (phase 0), the eight-way all-to-all (35 GB/s is point-to-point), the DP1
  step time (phase 1), and whether the native attention kernel accepts full-width head counts (the sequential-halves
  route around it keeps the numerics but doubles the launch count).
