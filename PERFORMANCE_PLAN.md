# Making the DeepSeek-V4.1 Gaudi serve fast: what Xolotl teaches, and the plan

Status: plan.  Baselines below are measured on this box (SERVING_PERFORMANCE.md 632-635); deltas attributed to Xolotl are
Xolotl's own measurements, quoted from its docs at the commit cloned on 2026-11-06, not ours.

## 1. The starting point, measured

```
single stream, 21-token prompt, 8 new tokens
ttft 48.7 s   prefill 0.43 tok/s   decode 12.4 s/token   e2e 135.6 s
status: resident 240/800   true_rate 0.324   compute busy 0.99   vram 93.90 / 99.57 GB
page fetches: 3195 over 8 steps + 1 tile   ~400 pages/token   ~7.6 GB of host->device traffic per token
```

`compute busy 0.99` rules out idle waiting: the time is inside the forward, and it is page traffic, not arithmetic.

## 2. What Xolotl does (DeepSeek-V4.1-Flash, 552B, one RTX 4090 + 90 GB RAM)

Its own numbers: **~250 tok/s prefill, 17-30 tok/s decode, 2150 expert slots** (`README.md`, `docs/DEEPSEEK_V41.md`).  Five
findings, each mapped to our code:

| # | Xolotl | ours today |
|---|---|---|
| 1 | A miss is never dropped: VRAM LRU hit, prefetch, DMA-and-compute, or **CPU compute from a pinned RAM arena**, all at once | a miss beyond the per-layer slot cap is **zeroed** (weight 0) |
| 2 | **Exclusive per-layer LRU**: "a miss takes the least-recently-used slot of its layer" - hit rate 70 -> 84 %, decode 18.8 -> 22.3 tok/s | `translate_to_slots` releases every expert the tile did not select, so nothing accumulates (hit rate 0.32) |
| 3 | The predicted misses **DMA under the attention** of the same layer (second stream) | `_drain_stream()` after **every layer's** fetch, serialising copy and compute |
| 4 | VRAM is one budget: the prefill state exists only while a batch runs (+2.4 GiB of slots), compressed KV returns "a few hundred more slots" | 54.4 GB prefill workspace + 41 GB KV reservation, 800 slots |
| 5 | Prefill is **expert-grouped**, 4096-token chunks | the K128 prepared operator **decodes per row** into 54.4 GB, so prefill is 0.5 tok/s |

The single most important lesson: **quality comes from the miss path, not from keeping the cache small.**  Xolotl's cache
holds a set and never drops a selection; ours dropped selections to stay deterministic, which is why the fast cache variant
measured ` the the capital the capital of the capi`.

## 3. The plan, in phases

Each phase has a gate; a phase does not start until the previous gate passes.

### P0 - replace the per-layer stream drain with a device-side fence

**Measured, and the first version failed.**  Deleting `_drain_stream()` from `ExpertPageStore.fetch` gave ttft 48.7 -> 36.9 s and
decode 12.4 -> 9.35 s/token (1.33x) - and broke the answer: `' 1. 2.'` on the first of three greedy runs, then `' Paris.'` twice.
So the drain is load-bearing: the page copies and the operator that reads them are **not** ordered by the stream alone.  The KV
path already documents the same hazard and fences it explicitly -
`l2_transfer_engine.host_to_device_stream.wait_stream(load_fence_stream)`, "reclaimed pages might still be written by the forward
thread" (`cache_controller.py`).

- what to build: the copies record an `torch.hpu.Event` and the forward stream waits on it, so the dependency is device-side and
  the host never stalls (the HPU-legal form of Xolotl's "DMA under the attention"); keep the host drain only when an event cannot
  be placed.
- do not: delete the synchronise and hope.  That was measured and it corrupts the answer.
- gate: `' Paris.'` three times, teacher-forced criterion unchanged, 25/25 model-free tests, decode faster than 12.4 s/token.

### P1 - the fast cache, with the confound removed  **- measured, gate FAILED (638)**

The earlier fast measurement set `RELEASE=0` **and** LFU with decay 0 (a sticky score that pins history), so the quality
regression's cause is not established.  Re-measure with the two changes separated: keep pages (`SGLANG_HPU_DSV41_EXPERT_RELEASE=0`)
with **LRU** and exact routing.

- expected if it holds: 12.4 -> ~7.4 s/token, ~400 -> ~170 fetches/token, true_rate 0.32 -> 0.44, quality intact
- if quality still breaks, the cause is proven to be the per-layer slot cap (mixture mass loss), which makes P2 mandatory
- gate: `' Paris.'` x3 and the teacher-forced criterion, plus the three fractions below
- **result (638)**: 7.77 s/token (1.6x), true_rate 0.485 - and `' a city.'`, `' Paris.\nTheTheTheThe'`.  Failed, and *not* by the
  mechanism the phase predicted: it ran with the unconditional fence in place, so eviction-overwrite is not the cause, and the
  slot cap serves the same selection with the same drop rule when the set is per tile.  The open question is therefore *which
  experts the 20 slots hold relative to the current tile's ranking* - which is P3's measurement, and P3 now gates P2.

### P2 - buy the experts more space

- `DSV41_MOE_TILE_TOKENS=64` (wired): the prefill workspace is rows x ~70 MB, so 64 halves ~54.4 GB to ~27 GB (arithmetic)
- `DSV41_MAX_TOTAL_TOKENS` 8192 -> 4096: frees ~20 GB of the KV reservation - a product decision, context halves
- then raise `DSV41_EXPERT_RESIDENT_GB` until the boot says which allocation failed, and record the ceiling
- target: 1200-2000 slots (30-50 a layer) against 800 today
- gate: boots, serves `' Paris.'`, and `/dsv41/status` reports the larger `slots`

### P3 - make the hit rate steerable  *(promoted: it now gates P2)*

The plan's section 4 asks for **three** fractions, not one rate: true-expert, substitution and fetch.  The windowed rate is
already emitted (`true_rate_window`); add the split to the payload and the page so the number can be acted on.

- gate: the status payload carries the three fractions and a windowed rate, with a model-free test for each
- and the measurement P1 needs: **the position of each dropped selection in the gate ranking** (slot 0-5) and the mixture mass
  it carries, so "more slots" stops being a guess about which experts matter

### P4 - prefill: remove the per-row decode (the big one)

`grouped_prefill.py` exists but is gated on `_EXPERTS_N256`; this checkpoint is K128.  Two routes, both projects: convert the
planes to n256 (the loader already detects and supports both layouts), or make the prepared tile **dedup by distinct expert**
(768 rows vs at most 384 distinct experts).  Nothing else closes the 0.5 tok/s prefill gap.

## 4. Not copying

- **The CPU expert tier.**  It is why a 552B model runs at 17-30 tok/s on one PC: experts are *computed where they live* from a
  pinned RAM arena.  Our expert formats are int16 prepared planes with no CPU kernel in this port - a project, not a patch.
- **Their quantisation** (iq2/iq3 blobs, nvfp4): our checkpoint is fixed at K128 int16 planes.
- **Their slot count** (2150 on 24 GB): they get there by 4-bit KV and CPU compute; our ceiling is bounded by trading context.

## 5. Order and rationale

`P0` is one line with unbounded upside.  `P1` decides the shape of everything after it: if the exclusive LRU keeps quality, we
get 1.7x decode and 2.3x fewer fetches at once and P2 becomes enrichment; if not, the slot cap is proven to be the quality
cliff and P2 is the only way forward.  `P3` is cheap and makes the rest observable.  `P4` is where prefill lives, and it is
the largest piece of work in this document.

## 5b. Project Maya (mw00/project-maya): the same model at 30+ tok/s, and why

A separate engine with a dedicated DeepSeek-V4.1-Flash-1017 engine (`README.md`, `docs/SETTINGS.md`,
`docs/ds4-skip-unpicked.md`, `docs/ds4-draft-timing.md`).  Its decode is built from: a **GPU lane** holding the experts that fit in
*all* free VRAM less a reserve, a **CPU lane** that computes the rest in place from pinned RAM concurrently with the GPU (so a miss
costs CPU compute, not a transfer), **DSpark** lossless speculative drafting with a verify pass, and **2-4 bit** expert blobs
(a few MB an expert against our 19.9 MB).  Prefill additionally skips clients it does not pick: a chunk that streamed 51 GB of
experts now streams 5-7 GB, 2K prefill 53.8 -> 210.0 tok/s, bit-exact.

Our port has no CPU lane (the planes are int16 prepared blobs for the HPU operator) and no speculation, so its decode is
page-in-bound by construction.  The three levers that remain are in section 6, and Maya's numbers set their order: speculation
first, resident-service second, requantisation third, then the KV/free-VRAM question.

## 6. What Strata/Xolotl do that we can still adopt (added after reading both trees)

Their 30 tok/s on a 4090 decomposes into: exact routing ~9.7, route bias x0.5 -> 22-23 (30 on docs/python), DSpark speculation
1.6-1.8x, 2-bit experts (~1.4 MB a blob, ~700 a GB), and a CPU tier that computes misses in place.  Ours is page-fetch bound at
19.9 MB a page, so the per-token term they do not have is our whole decode time.

- **P5 - speculate with the model's own MTP layer.**  The checkpoint carries 2,401 `mtp.*` tensors; DSpark is exact (lossless)
  speculative sampling at 1.6-1.8x in their measurements.  Biggest lever that changes no quality property.
- **P6 - make the residency bias capture-safe.**  *Status: the blocker is solved.*  The compile failure was **placement**, not
  arithmetic: the substitution ran between `localize`'s host synchronise and the MoE operator, and any op in that gap makes the
  recipe span a host sync, which `synGraphCompile` refuses with the generic `synFail` (SERVING_PERFORMANCE.md 655).  Moved before
  `localize`, it compiles and serves.  Measured on a settled pool (SERVING_PERFORMANCE.md 659): **margin 0.2 gives 192 -> 155
  fetches a token (-19 %) and 8.05 -> 7.38 s/token (-8 %), with the teacher-forced gate at rc=0**; 0.3 is past the knee (more
  fetches saved, no decode gain, mass +0.05).  So P6 pays, modestly, and the trade is quantified rather than assumed.  Their default `--route-bias 0.5` keeps 20/21 HumanEval and nearly triples tok/s;
  our `apply_residency` cannot compile inside the captured decode graph (635).  Fixing that is the second lever, and it reduces
  page-ins rather than making them cheaper.
- **P7 - requantise the expert planes** (4-bit, then 2-bit): 4-8x fewer bytes per page-in and 4-8x more slots per GB.  A checkpoint
  project, and the reason their blobs are cheap.
- **P8 - bit-exact fp4 KV** for a few more GB of slots.
- **Boot cost**: the server's own warmup was 248 s of a 342 s boot and bought nothing the first request does not do lazily; with
  `DSV41_SKIP_WARMUP=1` the port is up in 106 s and the first request pays its own 80 s (656).  A cold page cache costs ~4.5 min
  for the 214 GB of dense weights whatever we do.
- **Not available**: the CPU tier - it needs CPU kernels for our int16 prepared planes, which this port does not have.
