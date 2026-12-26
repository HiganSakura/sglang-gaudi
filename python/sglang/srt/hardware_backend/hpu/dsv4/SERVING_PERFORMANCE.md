# DSV4.1 on Gaudi2: serving performance, current state

This file is the current state only: what runs, what it measures, what is known to be true, and what is next. It was
compacted on 2026-11-07 from a 665-section log.

**The full log is in git.** Code comments cite it as "SERVING_PERFORMANCE.md NNN"; read the log as of the compaction with:

    git show fdc29d01c6:python/sglang/srt/hardware_backend/hpu/dsv4/SERVING_PERFORMANCE.md

Older material also lives in `ARCHIVE.md` and `STEP_LATENCY_NOTES.md`.

When you add a measurement here, replace the stale line rather than appending a story. Each number states its
configuration, and what it was compared against.

## 1. Deployments

### One card (DP-X, the current work)

DeepSeek-V4.1-Flash-1017 on one Gaudi2, served from the raw checkpoint. The routed experts are paged between host RAM and
a slot pool on the card.

| What | Where |
| --- | --- |
| Boot | `devtools/hpu/dsv41_serve.sh --profile <name> --boot`, run from `/opt/sglang` on `gaudi-host` |
| Profiles | `devtools/hpu/profiles/`: `dsv41-1017-dp1` (20 GB pool, 25 slots a layer), `dsv41-1017-resident` (38 GB, 47 slots a layer, the one measured below), plus `-bias` and `-dspark` (experiments) |
| Decode bench | `devtools/hpu/warm_decode_bench.py PORT PROMPT MAX_NEW REPEATS`: per-token gaps, plus the pool's fetch/hit/evict deltas read from the status page |
| Page-in probe | `devtools/hpu/page_in_probe.py RAW_DIR`: one layer's page-in, stage by stage |
| Quality gate | `devtools/hpu/quality_gate.py`: teacher-forced logprobs of six prompts against `quality_reference.json`, run on a *settled* pool (see section 4) |

- **Boot:** ~100-115 s to the port (18 s imports, 31 s weights, 44 s small-projection dequant and attention preload).
- **First request:** another 60-115 s of graph compile. The recipe cache (`/tmp/recipes-dsv41`) shortens the next boot of unchanged code.
- **Memlock:** the serving user's memlock is unlimited (`/etc/security/limits.d/90-sglang-memlock.conf`). Boot from a fresh login, not a multiplexed ssh connection, or the old 8 MB limit applies and the expert pin is refused.

### Four cards (DP attention + EP4, the multi-card work)

`dsv41-1017-dep4`: every expert resident across cards 0-3, the step launched from Rust and saved across boots. 48 ms a
token single stream; 87 / 137 / 193 tok/s aggregate at 4 / 8 / 16 streams; gate passes (section 6, "Four cards").

### Eight cards (TP2 x PP2, the earlier work, last measured in late October)

These numbers are the reference for what the hardware does when every expert is resident. They have **not been re-measured
on the current `main`**.

- **Single stream:** 12.5 ms TPOT.
- **One TP2 x PP2 replica on four cards, with the native router and the C1 expert operator for multi-row decode:** 140 tok/s at four streams (log 510).
- **Two replicas on eight cards:** 230.8 tok/s at eight streams, 115.4 each, with no interference (log 502).
- **Long prompts:** 150k tokens in 59 s, 1M tokens in 545 s.
- **Prefill/decode split** (`~/pd_up.sh` on the host: prefill on modules 0-3, decode on 4-7, proxy on 30001): exact against the native references, with four decode slots.

## 2. One card: where it stands (`resident` profile, 47 slots a layer)

| Change | Warm decode, zero page-ins | Page-in |
| --- | --- | --- |
| Start of 2026-11-07: pooled layers ran the MoE operator eagerly and decode ran the plain loop | 5.35 s/token | 31 ms |
| Pooled layers run the nested compiled MoE program (`moe._prepared_mxfp4_tile`) | 1.70 s/token | |
| Pooled decode runs the compiled step program (`capture.compiled_step_loop`) | **0.50 s/token** | |
| Raw pages transformed on the card (`_RawExpertPage.device_rows`) | | 18 ms |
| Each tensor copied once, over 16 threads | | **~12 ms** |
| Expert set locked in RAM (`MappedShards.pin`, read-only mapping) | | ~12 ms (it prevents disk reads under memory pressure; it is not a speed-up) |
| The store's bookkeeping on the host: one read of the routed ids per layer, the plan in Python (`translate_to_slots`) | 0.22 s/token | |
| `hpu_is_available()` answered once: its `find_spec` broke the step program at every layer and dropped frames to eager | **0.18-0.20 s/token** | |

How the numbers are measured:

- **Warm decode:** the same 5-token prompt repeated until the request fetches nothing.
- **Page-in:** (request time - the same request's zero-fetch time) / fetches, on two fixed 12-token requests. These made identical fetches (1514, 966) and identical text across every change above.
- **Cold decode** (those requests): ~1.0-1.3 s/token, at roughly 100-150 page-ins a token.
- **Target:** 30 tok/s, which is 33 ms/token. The warm step is ~6x over it. Page-ins are ~10x over a budget that leaves the step any room.
- **Quality:** the gate passed on both builds; the largest drop was 0.19 nats on one and 1.89 nats (two-plus-two, pool-state dependent) on the other.

## 3. How the one-card path works

- **The pool.** `ExpertPageStore` (`host_tier.py`) holds `slots` experts a layer in four device planes. Its bookkeeping (`resident`, `slot_of`, LRU clocks, pins) is host memory, and eviction ties go to the lowest expert id. The planes are the operator's prepared layout: MXFP4 packed as int16, with BF16 scales.
  - A page is 19.9 MB; all 384 x 40 experts are 306 GB.
  - `bind_expert_pool` points each MoE layer's weight parameters at the pool's views.
  - `translate_to_slots` (`moe.py`) turns expert ids into slot ids, so the operator reads the pool in place.
- **Paging.** In a pooled layer, `translate_to_slots` pages the tile's experts before the operator runs.
  - Admission ranks experts by how often the tile routes to them, up to `slots`. Selections beyond `slots` get weight zero; that is the prefill tile's `mass_dropped`.
  - The policy is LRU.
  - An eviction drains the stream before its slot is overwritten. That is a write-after-read fence; removing it corrupted answers.
- **A page-in** (`_admit_many` -> `_device_rows` -> `_RawExpertPage.device_rows`):
  - Copy each missed expert's raw tensors once, out of the mapped shards, over a 16-thread pool.
  - Make one host-to-card copy per plane.
  - Run the operator's layout transform on the card, chunked by four experts (see section 4).
- **The step.**
  - Decode runs `capture.compiled_step_loop`: `torch.compile(fullgraph=False)` over the layer loop. The routed-expert blocks are graph breaks (`hpu_mxfp4_moe_apply` is dynamo-disabled), so the Python page-in runs inside them.
  - A pooled prefill keeps the plain loop.
  - The MoE operator itself always goes through the nested compiled program.
- **The RAM tier.** It is the checkpoint itself: `MappedShards`, one read-only mapping per shard. All 288.8 GB of expert tensors are `mlock`ed by a thread after install, which takes minutes and does not hold the boot. The locked pages are the page cache's own (RssFile), with no copy.

## 4. Facts to know before changing anything

Hardware and model:

- **The checkpoint:** 40 layers, hidden 5120, routed-expert intermediate 2304, 384 routed experts with top-6 plus one shared expert. Experts are MXFP4 (35.4 M parameters, ~18.8 MB of payload each).
- **The checkpoint's speculative heads:** `num_nextn_predict_layers: 3`, `dspark_block_size: 5`; the draft MoE has 128 experts, top-3.
- **Host:** Xeon 8380 (AVX-512 VNNI, no AMX), 805 GB RAM, 8x HL-225 (Gaudi2, 96 GB HBM).
- **Measured link:** host to card 24 GB/s pinned, 9 GB/s pageable in an isolated copy (~7 GB/s in the page-in probe); card to card 35 GB/s.
- **Copies out of the mapped shards** are bound by page faults: 1.7 GB/s on one thread, ~9-11 GB/s on 16-32.
- **The native MoE operator** for one decode row costs 0.083 ms a layer at a TP2 rank's width (log 510). At full width the expert compute of a token is a few ms, so the single-card warm step is almost entirely overhead.
- **Static coverage** (Maya's DeepSeek routing profile): the top 25 / 48 / 88 / 128 / 192 experts a layer cover 30 / 44 / 61 / 73 / 86 % of routing. The pool's measured hit rate matches the static number, so LRU is not losing much; the pool is small.

Compiler and runtime:

- **Never call the compound MoE operator eagerly.** Its eager dispatch rebuilds and recompiles the graph on every call: 73 ms a decode call. This was the 5.35 s.
- **One permutation over six whole experts fails to compile** (`synStatus 26`). The layout transform must stay chunked by four (`moe._prepare_q16` / `_prepare_s16`).
- **No host round trip inside a captured program.** Paging is legal only in graph breaks or in the plain loop.
- **Nothing in the traced step may call `importlib.util.find_spec`.** Dynamo refuses it, and inlines `lru_cache`-wrapped callers. Platform probes must answer from a global set before tracing (`platforms/hpu.py` `hpu_is_available`). Check with `TORCH_LOGS=graph_breaks`.
- **The HPU-graph step replay needs the lazy frontend.** The serve script pins eager (`PT_HPU_LAZY_MODE=0`), so it must not set `SGLANG_HPU_DSV4_STEP_HPU_GRAPH`.
- **A device-wide `torch.hpu.synchronize()` in a transfer path segfaults the eager compiler.** Drain the stream instead.
- **Synapse can signal out of a running graph** (`synTensorSetExternal` plus `synLaunchWithExternalEvents`: an event when a chosen tensor is produced mid-graph). It has no way for a graph to wait mid-execution on data the host writes. This decides how a CPU lane or a per-layer plan can be built (section 5).

Measurement:

- **A decode or quality measurement depends on the pool's state.** Settle first: pay the compile, then run the same long request twice, then measure. On a cold pool the gate breached by 3 nats on prompts that pass on a settled one. `quality_gate.py` settles by default.
- **Chunked prefill is not bit-exact against one-chunk prefill** on this backend (shifts up to 0.8 nats). Judge any path that changes chunking against chunked prefill.
- **Host timers with syncs distort anything under ~1 ms.** Compare with ablations, and treat ±5 ms as noise for whole steps.
- **`pkill -f` / `pgrep -f` match the ssh command that runs them.** Kill by pid.

Tried and rejected (measured):

- **Dropping every decode miss and paging it before the next step:** 0.38-0.50 s warm, ~15 % faster cold, but dropped mass rose from 0.025 to ~0.1 and the gate failed (two-plus-two -2.48 nats). The patch is not in the tree.
- **A pinned staging buffer for the host-to-card copy:** no faster than pageable at page size.
- **`pread` from the files instead of the mapping:** 1.2-5 GB/s, partly disk-bound.
- **Residency substitution margin 0.2:** -19 % page-ins, -8 % decode, gate passed. It is kept as the `-bias` profile, not the default.

## 5. The native engine (option C, in Rust): status

The plan (user's choice, 2026-11-07): Avalon's design on Gaudi. A per-layer launch chain is driven by a native host thread, and a CPU lane computes the missed experts from RAM instead of paging them. It lives in `rust/sglang-hpu-moe`, an extension crate built and tested on `gaudi-host` (`cargo test --release`).

**P0a, the CPU lane kernel** (`src/mxfp4.rs`):
- **What it is:** an AVX-512 nibble-table decode with f32 FMA, reading the checkpoint's MXFP4 in place through `src/checkpoint.rs`'s read-only shard mappings.
- **Correctness:** against the scalar reference on a real expert (layer 3, expert 7), max |difference| 1.6e-6 at an output scale of 2.3.
- **Measured on the Xeon 8380** (`examples/lane_bench.rs`):

| Case | ms an expert | Weights read |
| --- | --- | --- |
| 1 token, 8 threads | 0.66 | 28.6 GB/s |
| 1 token, 20-76 threads | **0.35-0.37** | **51-54 GB/s** (plateau) |
| 1 token, 40 different experts, 40 threads | 0.40 | 46.5 GB/s |
| 4 tokens, 40 threads | 0.84 | 22 GB/s (compute-bound) |

- **One parallel region per layer.** `layer_forward` runs all of a layer's missed experts in two regions (gate+up rows of every expert, then down rows), instead of three regions an expert in sequence:

| Case | ms an expert | Weights read |
| --- | --- | --- |
| 1 token, 6 experts, 80 threads | 0.13-0.25 | up to 141 GB/s |
| 1 token, 40 experts, 80 threads | 0.21 | 91 GB/s |
| 4 tokens, 6 experts, 80 threads | 0.49 | 38 GB/s (compute-bound; int8 VNNI is the lever for multi-token rows) |

- **Against the budget:** ~100 misses a token is now ~13-20 ms. Runs vary noticeably, since the VM is shared with the idle server's threads.
- **Owned memory did not help.** Copying the experts into owned memory on 2 MB pages (`Checkpoint::copy_experts`) gave no consistent gain over reading the page-cache mapping, so TLB pressure is not the limit.
- **NUMA cannot be controlled from inside this guest** (`examples/topology_probe.rs`):
  - The KVM guest shows one socket, one node, a single fake L3, and NUMA node -1 for every card.
  - Cache-line round trips are bimodal (~260-300 ns and ~450 ns from vCPU 0), but the split changes between runs and is lost in outliers at low round counts. The vCPUs are not stably pinned.
  - First-touch placement made no measurable difference: 16 threads reading memory another set touched ran as fast as reading their own.
  - Aggregate read bandwidth peaks at ~180-190 GB/s with ~80-100 threads.
  - Real NUMA locality needs the hypervisor to pin vCPUs and expose the guest's NUMA topology (libvirt `<numatune>`/`<cpu><numa>`). Until then the lane uses its own threads and owned memory first-touched by them, which is harmless now and correct if NUMA is ever exposed.

**P0b, the latency of one hop of the per-layer launch chain** (`examples/chain_probe.rs`, from Rust):

- **The hop:** a producer graph's output (the ids) is copied to pinned host memory and waited on; the host writes a plan, copies it to the card, and launches the consumer graph.
- **Measured** on a free card, 40 hops, best of 20, tiny `add` graphs:

| | ms a hop |
| --- | --- |
| Launches queued, no host round trip | 0.015 |
| With the round trip | 0.059 |
| The round trip itself | **0.044** |

- **External events work:** `synLaunchWithExternalEvents` fired the event mapped to the producer's external output.
- **Verdict: go.** 40 layers cost ~2.4 ms a token of host coordination, against ~4.7 ms *a layer* in today's Python graph breaks.
- **Build notes:** the bindings are generated by bindgen (`build.rs`). `synTensorDescriptor` is defined only for C++, so tensors use the C API (`synTensorHandleCreate`, `synTensorSetGeometry`, `synTensorSetDeviceDataType`, `synTensorAssignToSection`).

**P0c, a graph that waits for the CPU inside itself (Avalon's polling kernel)** (`examples/poll_probe.rs`, the kernel in
`csrc/hpu/deepseek_v4/probes/host_poll`, its own kernel library on `GC_KERNEL_PATH`):

- **The shape:** one graph: a node publishes the ids (an external output, so its event fires mid-graph); a one-member TPC
  kernel spins on a flag until it reaches a target; a node depends on the poll; an independent 8192^2 GEMM.
- **Host memory cannot be the flag.** A DATA_TENSOR at a host address fails the launch's HBM range check
  (`synFailedSectionValidation`, `_isOutOfRange`). A HOST_TO_DEVICE_TENSOR launches, but it is a copy made at launch:
  the kernel never sees a later host write, and a kernel's store into it never reaches the host page.
- **An HBM flag written by DMA works.** The host writes the flag with `synMemCopyAsync` on a second stream while the
  graph spins. Only `ld_g` with `SW_L0CS` sees it (~0.6 us a load); a plain `ld_g`, or `cache_invalidate` before it,
  reads the data cache forever (~22 ns a load).
- **Measured** on a free card, 50 hops:

| | |
| --- | --- |
| Hop: the ids' event seen on the host -> flag DMA -> the poll sees it -> the next node's event | **14.2 us** median (p10 13.0, p90 19.7) |
| An independent GEMM while the poll spins | finishes on time (its event at 2.59 ms, also under a 117 ms spin) |
| A poll that is never answered | ends at its iteration cap; the device launches normally afterwards |

- **Verdict: go.** A per-layer hop inside one graph costs ~14 us, against 44 us a hop for the launch chain (P0b) and
  milliseconds a layer through Python; 40 layers are ~0.6 ms a token. Not yet measured: the activations' and results'
  copies (8 KiB each way a layer), and whether TPC nodes after a spinning poll wait for it.

**P0d, the same wait inside a `torch.compile` step** (`probes/host_poll/pytorch`: the poll as a torch op, a host thread
on raw Synapse):

- **The shape:** a compiled step (`hpu_backend`) publishes ids with `mailbox.copy_(...)`, runs two 8192^2 GEMMs, and polls
  `flag`. A host thread reads the mailbox and writes the flag with raw `synMemCopyAsync` on a stream of its own; a torch
  copy into `flag` would be ordered after the running step.
- **The publish lands when its node runs**, not at the end of the graph: the host reads the step's ids 0.4-0.9 ms after
  the launch of a ~5.7 ms step.
- **Addresses:** `data_ptr()` is the pool's handle, not a device address; a DMA to it page-faults the card (the driver
  recovers when the process exits). `device.get_fixed_address(storage)` is the real address and pins the allocation
  (`custom_op::dsv41_fixed_address`).
- **The copies must not share PyTorch's hardware queue.** A device has three H2D/D2H queues; a new stream is assigned
  queue 0, which PyTorch's copies use, and on alternate steps the probe's flag write waited behind a PyTorch copy that
  waits for the step: the poll ran to its cap. Pinned with `synStreamSetAffinity` to queue 1 or 2, every step is
  answered: 59 of 59, ids seen -> flag landed 41 us mean (max 60 us) with the host side in Python.
- The poll traced into the compiled step reads the `flag` placeholder directly (graph dump: no staging copy).

## 6. Eight cards as one expert cache (DP attention + expert parallelism): the exchange

On 8 cards, every expert is resident if each card holds 48 of each layer's 384 (~38 GB). Each card runs attention for its own requests, and around every MoE the cards gather each other's rows and reduce-scatter the expert outputs back. The 2-card fabric figure (~30 us a round, log 519 at fdc29d01c6) predicted ~2.4 ms a token for the 80 exchanges. Measured on all 8 cards (`devtools/hpu/bench_dep_exchange.py`, eager HCCL, 40 layers back to back):

| Rows a card | All-gather + reduce-scatter a layer | A token (40 layers) | All-to-all pair, a token |
| --- | --- | --- | --- |
| 1 | 0.094 ms | 3.8 ms | 2.3 ms |
| 4 | 0.059 ms | **2.4 ms** | 3.1 ms |
| 16 | 0.067 ms | 2.7 ms | 2.6 ms |

The exchange is flat in rows and costs ~2.5-4 ms a token. A token's misses cost ~100 ms on the CPU lane, or ~12 ms a page-in, so the exchange does not limit this layout. What decides it is each card's step with every expert resident: no pool, no per-layer host planning. Not yet booted: `devtools/hpu/launch.py` accepts only independent single-card replicas, and the loader and the MoE path were built for one card.

**Stage 1, the lane in the server** (`_native_moe.ExpertLane`, pyo3, built by `devtools/hpu/build_native_moe.sh`):
- **What it does:** a decode MoE with misses reads the layer's activations once, queues the card's MoE for the resident experts, computes the missed experts on 64 host threads meanwhile, then adds them.
- **Correctness:** equal to the canonical decoder (`mxfp4.dequantize_mxfp4`) to 3.8e-6 on real experts (`dsv4/tests/test_native_moe_lane.py`).
- **Cold decode:** the 12-token ocean requests run at **0.29-0.30 s/token**, against 1.0-1.5 s with page-ins. The gate passed, with the worst drop 0.34 nats.
- **Warm decode is 0.28 s**, against 0.19 s. Nothing admits a decode miss into the pool yet, so the same misses go to the lane every step: ~0.1 s a token of lane work for ~100 misses, about 1 ms a miss. That is per-call overhead (two parallel regions, too few tasks for 64 threads, the result copy), not bandwidth.
- **Next:** admission (Avalon's demand counts), and a lighter per-call path.

### Booting the 8-card layout

`devtools/hpu/profiles/dsv41-1017-dep8.env`: `--tp 8 --dp 8 --ep 8 --enable-dp-attention --enable-dp-lm-head --moe-a2a-backend none`, `SGLANG_SHARED_EXPERT_TP1=1`.

- **What it took to boot:**
  - The hook accepts DP attention with `tp == dp == ep` (still one card's attention a process), counts 8 cards rather than 64, and caps requests per card.
  - The loader and the install take the plane width from `create_weights`, which was computed twice more from the global 384 and gave 50 instead of 48.
  - The pool install is the loader: each card preloads its 48-expert window in slot order and pins it, then the MoE routes on the card through the window. There is no pool, no lane and no host plan.
  - The shared expert and the head are replicated.
- **Result:** all 8 cards boot, each with its 48 experts of every layer resident (~59 GB a card).
- **What it took to serve:**
  - **DP padding:** the backend returns a fill length. A batch that really carries padding rows is refused, because they would write KV slot 0. Single streams and evenly spread batches carry none.
  - **Idle ranks:** they enter every exchange with empty host ids. The token-id gather takes its buffer from the DP buffers' device, and sglang's custom ops are registered for `HPU`.
  - **No Triton or pynccl on Gaudi:** the DP gather copies with a sliced `copy_`. The MoE combine uses reduce_scatterv only when pynccl is available, and otherwise uses sglang's all-reduce + dp_scatter over HCCL.
  - **Engram:** the table was row-sharded over TP, so every lookup was a DP collective (an id gather and an all-reduce, per engram layer) that idle ranks never joined. Every later exchange was then off by one, and the busy rank's logits were all NaN; Gaudi's argmax returns `vocab_size` for an all-NaN row. With the table service, each rank now maps the whole table (one shared mapping, no extra memory), and the lookup is local.
- **Result, single stream:**
  - **Decode:** 0.52-0.54 s/token, flat across runs and positions (France 8 x 3, ocean 24 x 2).
  - **First token:** ~90 s on every request.
  - **Gate:** passes. The worst drop is two-plus-two at 1.61 nats; the rest are within 0.11 or better.
  - **Comparison:** 0.19 s on one card with every expert resident. The exchange accounts for 2.4-3.8 ms, so ~0.3 s a token is elsewhere: idle ranks and the busy rank both outside the compiled step, or per-layer syncs. Not yet profiled.

### The 8-card layout: idle ranks in the step program, an FP32 combine, under a minute an iteration

- **Iteration:** `devtools/hpu/dsv41_iterate.sh PROFILE TEST...` boots, waits on the booted pid (a server left on the port cannot answer for it), runs the test, prints the first error, stops. `dsv41-1017-dep8-l3` is the 8-card layout cut to three layers (MoE, engram, the first compressed layer): **52-55 s to ready, 75-82 s an iteration**, against 4-6 minutes on the full model. The raw loader takes the checkpoint's first layers for a cut model.
- **The idle ranks were the step.** The busy card spent its step blocked in the exchange while the 7 idle cards dispatched an eager 40-layer IDLE forward (py-spy). Host-int offsets for the DP copy (no D2H read) did not move it. Now, on Gaudi, decode steps use MAX_LEN padding and an idle rank runs a DECODE of its padding rows (`DpFlags.idle_as_decode`), so it takes the same compiled step and issues the busy rank's collectives in the same order. The padding rows write request row 0 and KV slot 0, the pools' reserved padding targets, and the backend no longer refuses them.
- **The combine sums in FP32.** In BF16 a token's result depended on its row in the gathered buffer, so on which card served it: up to 0.54 nats a token, with different greedy text by card. HCCL's ring sums each chunk in an order set by its offset. With the sum in FP32 (`post_experts_all_reduce` on HPU), the same prompt on all 8 cards gives bit-identical tokens and logprobs.
- **A decode beside another rank's prefill runs the plain loop.** Its gathered buffer is sized by the other card's prompt (SUM_LEN). The step program retraced for it, and then read the stale length (`expand 8 -> 194`) on the next all-decode step. Now the step program serves all-decode steps only.
- **Warm-up is on** (`dsv41-1017-dep8`): the decode program compiles on all 8 cards during boot.
- **Result, full model, single stream:**
  - Decode 0.407-0.409 s/token (from 0.52); first token 2.5-2.65 s (from ~90 s on each card's first request); 400 tokens complete (the ~280-token crash, `Graph duplication failed` on an idle card's eager path, is gone). Ready in 137 s.
  - Gate passes; the worst drop is two-plus-two at 1.46 nats.
  - `devtools/hpu/dp_mixed_check.py`: a request decoded beside two others' prefills keeps its logprobs within 0.05, but its greedy text diverges at token 7, because those steps run the eager loop.
  - The first request after boot still compiled (14.6 s/token over 8 tokens); the next requests, on other cards, did not.
- **Open:** where the rest of the 0.41 s goes, against the single card's 0.19 s; the eager/compiled mismatch on mixed steps; the post-warm-up compile.

### Four cards (DP attention + EP4), and the whole multi-card step launched from Rust (2026-11-11)

`devtools/hpu/profiles/dsv41-1017-dep4.env` (cards 0-3; `-l3` is the 3-layer cut). Card r holds the r-th quarter of
every layer's 384 experts, all resident, from window caches converted ahead of the boot
(`expert_q2 --raw ... --ep 4`, 25 min for 160 card-layers, 171 GB):
- 32 layers are two-bit (48 MXFP4 slots a layer).
- The 8 layers in `host_tier._FOUR_BIT_LAYERS` are four-bit (96 slots).
- The four-bit conversion runs on the host (`expert_q2._expert_q4`), byte-identical to the card's `n256_planes`.
- `host_tier.install_expert_windows` installs the caches with no store or lane.
- `raw_load` allocates each layer at its own width.

Weights are 63 GB a card, leaving 29 GB free. Ready in 125-130 s.

What it took to serve:
- **DP sync on the CPU group.** The DP batch sync on HPU takes the CPU group: the coordinator's device is `cpu`.
- **Collective graph splits off.** With `PT_HPU_ENABLE_ALLREDUCE_GRAPH_SPLIT` / `WAITTENSOR_GRAPH_SPLIT` on, the HPU
  compiler re-partitions the whole graph once per collective. It sat 17+ minutes in the partitioner, and even with
  both off it passed an hour.
- **The step cut at every collective.** `HpuCommunicator` runs its collectives outside the graph while compiling.
  The step is then 53 graphs, partitioned in 35 s.
- **Resumable breaks.** A break inside a context manager or a loop is not resumable, and the rest of the frame then
  ran eagerly. Three no-op scopes around each layer's MoE now stay out of the way: the expert-distribution recorder
  returns `nullcontext`, as does `capture.section`, and the MoE flag scope is entered only when it changes a flag.
- **Vision mask on extend only.** It ran eagerly in decode and compiled a new recipe every step.

Measured, single stream:
- **Python-orchestrated:** 83.6-85.2 ms a token. The gate passes (worst two-plus-two 1.79), perplexity x1.166
  (87.1% top-1), and the texts are deterministic. France loops, since all 32 non-four-bit layers are two-bit.

**The whole step launched from Rust** (`rust/sglang-hpu-moe/src/program.rs`, `step_replay.ProgramReplay`):
- **Recording.** The bridge's launch recorder now also records every HCCL call (the shim's `hccl_impl.cpp` hook) and
  every copy (`syn_training_impl.cpp`), in order with the recipe launches.
- **Building.** A step variant is recorded until two consecutive steps agree on their recipe handles and
  collectives. Every address is then an argument tensor (re-pointed by its path each call), an output (held), a live
  tensor at the same address in both recordings (kept), or an intermediate, which moves into replay-owned buffers.
- **Launching.** The program launches on one stream, the collectives included, with one fence in and one out.
- **Fails closed** on a host copy inside the step. Synapse's `synTensorRetrieveLaunchInfoById` crashes on the
  bridge's recipes, so binding sizes are upper bounds from the launch dims.
- **3-layer cut:** 25 launches, 6 collectives; tokens identical to the Python-orchestrated run.
- **Full model:** 322 launches, 80 collectives, 1080 intermediates in ~50 owned buffers (15 MB). Gate log-probs,
  perplexity and texts are identical to the Python-orchestrated run.
- **Speed:** **78.2-78.3 ms a token**. The replay's host time is 6.6 ms a step; the device is busy **63.7 ms**.

The step is device-bound now, at three times one card's whole step, so that is next.

**Concurrency** (`~/src/ab/streams.py`, N streams of 256 tokens, the window where every stream decodes):

| Streams | Before row buckets (warm) | Row buckets, foreign slots skipped |
|---|---|---|
| 1 | 12.8 tok/s | 13.2 tok/s (75.6 ms) |
| 4 | 47.3 tok/s | 51.8 tok/s (77 ms a stream) |
| 8 | 9.9 tok/s (recompiling every step) | 65.0 tok/s (134 ms) |
| 16 | 13.0 tok/s (recompiling every step) | 79.1 tok/s (230 ms) |
| 24 | crash (Dynamo `IndexError` on the dispatcher) | **94.6 tok/s** (288 ms a stream) |

What made it batch:
- **Row buckets.** A rank's decode rows are rounded up to 1, 2, 4 or 6 (`geometry.decode_rows_bucket`, applied to the
  MAX_LEN padding in `ForwardBatch`). Every new count recompiled 53 graphs, and arriving and finishing requests visit
  all of them.
- **Chunked MoE.** Gathered rows past the 16-row tile run in chunks of it (`bind_table_moe`), as on one card. The
  dispatcher's operator breaks Dynamo.
- **Foreign slots skipped.** An expert held on another card keeps id -1 (`traced_table_moe`). The N256 decoders skip
  it with no stores, and the scale kernels branch it to zero. Zero-filling cost what decoding did, one store per K
  row. Gate and texts are unchanged.
- **A stale recipe cache.** Recipes cache their kernel binaries: after a kernel change the recipe cache
  (`/tmp/recipes-dsv41`) must be cleared, or the old kernels run. The first measurement of the skip showed no change
  for that reason.

**Where 6 rows a card go** (device trace, 273 ms a step under the profiler; engine-summed): C1's expert GEMMs
(`GEMM` 191 ms, `BatchGemm` 87 ms) over all 144 slots a layer, against ~60 ms for every attention and dense
projection. C1 multiplies every slot of every gathered row, three in four of them another card's (zero weight); the
decode of those is skipped now, their GEMMs are not. Next: group a card's held (row, expert) pairs by expert, one
decode and one GEMM over its rows (the grouped operator).

**A decode step computes only the card's own routes** (`moe._compacted_routes`):
- **Selection.** A tile's held routes are sorted heaviest first, up to a capacity of twice the card's expected share
  (`_ROUTE_HEADROOM`; half the routes on 4 cards).
- **The operator.** They go through C1's per-route mode, `..._moe_fused_fp8_gaudi2` with one route a row, each with
  its own activation row. The pt2 contract now admits a single route; finalize and fused-reduce still require six.
- **The sum.** Each route's BF16 output is index-added into its row in FP32.
- **Overflow.** Routes past the capacity are dropped (inexact routing). They are counted per layer
  (`moe.route_drops`) and logged with the replay's timing.
- **Decode only** (`moe.set_decode_step`). A prefill chunk is consecutive tokens that pick the same experts: compacted,
  the gate's prompts dropped hundreds of routes and two-plus-two breached (2.41). With prefill exact, the gate is
  identical to the exact path.

Decode drops ~0.03% of routes (312 over ~1000 single-stream steps of 40 layers). Texts are deterministic; the Roman
text changes slightly from the summation order.

| Streams | Aggregate | A stream |
|---|---|---|
| 1 | 13.5 tok/s | 74.3 ms |
| 8 | 76.0 tok/s | 117 ms |
| 16 | 98.5 tok/s | 186 ms |
| 24 | **109.0 tok/s** | 265 ms |

Replayed device time a step: 60 ms at 1 row a card, 85 at 2, 143 at 4, 190 at 6 (was 248).

**Step programs saved across boots** (`dsv4/program_store.py`). A built program is saved as its recipes
(`synRecipeSerialize`, `program.rs` `save`) plus a manifest of what each address is:
- an argument path;
- an output layout;
- an owned buffer size;
- a live tensor by a name stable across boots: a parameter, a buffer, a module's tensor attribute (the MoE placement
  table is kept on the layer for this), the attention state (its RoPE buckets included), or a route-drop counter.

The next boot of the same code loads it on the variant's first call (`synRecipeDeSerialize`, `load`) and binds the
addresses again, with no trace and no record.
- **Handles.** The stream and communicator come from a probe recorded once per process at the first step, which
  every rank reaches together.
- **Where.** Under `<checkpoint>/rank-cache/step-programs/<code identity>/rank<r>/`. The identity covers the native
  libraries, the bridge, the `SGLANG_HPU*`/`PT_HPU*` environment and the Python that builds the step.
- **Fails closed.** A variant with an unnamed address is not saved, and the log names the tensors; one that does not
  load is recorded as on a first boot, and says so.
- **Measured over two boots of the full model:**
  - The first compiled 204 step graphs and saved the 1/2/4/6-row variants.
  - The second loaded all four (322 launches, 80 collectives each) and compiled none. Gate, perplexity and texts are
    identical to the first, and the measurement took 331 s instead of 1313 s.
  - Warm from the first request: 108.6 / 97.7 / 75.1 tok/s at 24 / 16 / 8 streams.
  - On the 3-layer cut, the first request went from 21 s to 1.0 s.

**Concurrency 1-4** (final code, programs loaded): 13.5 / 27.0 / 40.1 / 53.2 tok/s at 1 / 2 / 3 / 4 streams, each
stream 74-75.5 ms. Up to four streams, each lands on its own card as a 1-row step.

**Where a 1-row step goes** (device trace, 77 ms a step under the profiler):
- **Busy 34.5 ms.** The routed experts are 12.4 ms of it (GEMM 5.1, two-bit decode 4.3, BatchGemm 2.4, silu-quant
  2.0), self-attention 7.6, sparse attention 2.6.
- **Idle 43 ms.** It is spread over thousands of sub-0.3 ms gaps: one 6 ms gap at the step boundary, and 3.1 ms of
  the 40 FP32 combines.
- **Launches.** All 322 are compiled graph partitions (49 distinct recipes), about 8 a layer, plus 80 collectives.

**Measured, not kept: the exchange beside the MoE call.**
- **What changed.** The DP gather and the combine were moved to `_run_moe_ffn_dp_sync` (the combine as an FP32
  reduce-scatter on the existing `_use_reduce_scatter` path), with only the HCCL call outside the graph. They had sat
  5-9 frames down, and every frame on the way split at the collective.
- **Result.** 322 -> 242 launches a step and the gate passes, but speed is within noise: 74.3 -> 73.1 ms single
  stream, 108.6 -> 109.4 tok/s at 24 streams.
- **Lost: cross-card determinism.** HCCL's reduce-scatter sums each rank's chunk in its own order, so the same prompt
  on two cards gave different text (the FP32 all-reduce did not).
- **So launch count is not what the idle is.** A quarter fewer launches removed ~1 ms of ~43.
- **Two traps found along the way.** Eager ops inside a disabled helper get a new recipe handle every step, which
  fails the replay's recording check. Keep every cast and copy in the graph, with only the bare collective outside.
  Prefill (SUM_LEN) needs the general gather.

**The one-card decode tuning on four cards** (`dsv41-1017-dep4.env`):
- **What was missing.** The profile had carried DEP8's minimal settings. A 16-stream profile showed why that
  mattered: each layer's attention launch was 1139 tiny ops (per-row `full`/`arange`/casts, the per-row
  `_forward_request` loop), 53 ms idle inside launches in a 164 ms step.
- **What it took.** Added: the runtime indexer, the decoded KV state, host decode slots, the batched MLA over a step's
  rows (`SGLANG_HPU_DSV41_MLA_ROWS`), keep-warm, slice writes and the eager collective pipeline.
- **Not kept: native mHC and the native router.** Each changes the gate's prefill on four cards (France 4.6,
  two-plus-two 4.0 with both; 2.8 / 6.5 with one). Without both, gate and perplexity are identical to the baseline.
  Found by removing one group at a time.
- **Saved programs.** These settings make the attention state create its per-step completion handshake
  (`_hpu_shared_state.main_completion`) lazily, so a saved program named tensors a new boot did not have yet. A load
  now gives a missing handshake a buffer of its saved size, since the step writes it before reading it, and refuses a
  name whose size differs.
- **Measured.** Second boot: all four variants loaded, no step graph compiled; gate, perplexity and texts identical;
  warm from the first request.

| Streams | Before | Now | A stream now |
|---|---|---|---|
| 1 | 13.5 tok/s | 17.8 tok/s | 56.3 ms |
| 4 | 53.2 tok/s | 72.4 tok/s | 66 ms |
| 8 | 75.9 tok/s | **114.9 tok/s** | 81 ms |
| 16 | 98.6 tok/s | **170.4 tok/s** | 118 ms |

At 24 streams one stream stalled 13 s (a variant compiled mid-run). `devtools/hpu/dsv41_build_programs.sh` builds every
variant ahead of serving (row buckets 1/2/4/6 at search buckets 512-4096).

**The fused mHC gates in decode steps only** (`SGLANG_HPU_DSV4_MHC_GATES_FUSED=decode`):
- **Which one-card setting carries the speed.** Each removed setting, alone on top of the profile, at one stream:
  native router 56.4 ms (no gain, gate breach), all-native mHC 43.9 ms (breach), native Sinkhorn 57.5 ms (no gain,
  gate identical), fused mHC gates 47.3 ms (France 2.75 nats, limit 2.0). The four-card baseline already sits at 1.45
  / 1.79 on France / two-plus-two.
- **What changed.** The fused gates only in decode steps (the flag the route compaction reads); prefill is
  bit-identical, so gate and perplexity are unchanged.
- **Decode checked against prefill** (`devtools/hpu/decode_check.py`): 16 prompts, 96 greedy tokens each; decode's
  logprob of each emitted token against a prefill pass over prompt plus continuation.

| | 4 streams: mean / median gap, top-1 | 16 streams |
|---|---|---|
| portable | 0.396 / 0.023, 84.3% | 0.486 / 0.033, 82.2% |
| fused in decode | 0.392 / 0.013, 85.5% | 0.366 / 0.014, 86.8% |

  No wider gap. Open: even the portable decode disagrees with prefill on ~15% of tokens.
- **Measured** (second boot, every variant loaded): 21.0 / 86.7 / 137.0 / 192.7 / 217.4 tok/s at 1 / 4 / 8 / 16 / 24
  streams; 47.9 / 46.6 / 70 / 108 / 147 ms a stream.

**Why native paths move the gate on four cards: prefill is chaotic, not wrong.** The layer tap (now also on prefill)
on the gate's France prompt, each native setting against the portable path, relative L2 of the five rows:

| | layer 0 out | layer 2 MoE in -> out | layer 3 out | layer 39 out |
|---|---|---|---|---|
| all-native mHC | 2.5e-4 | 1.6e-2 -> 1.4e-1 | 0.11 | 1.09 |
| fused mHC gates | 1.5e-4 | 2.2e-2 -> 1.4e-1 | 0.09 | 0.73 |
| native router | 3.2e-3 | 2.9e-2 -> 1.5e-1 | 0.09 | 0.75 |

Every MoE block multiplies a rounding-sized difference 5-10x (expert choices flip), so by the last layer the builds are
different computations and the next token differs (" a", " _", "The"). The gate's six one-token prompts score any
numeric change largely by chance; decode changes are judged with `decode_check.py` instead.

**Measured, not kept: the all-native mHC path in decode only.** 44.1 ms a token at one stream (47.9 with the fused
gates), but resolving the native Sinkhorn operator also changes the portable dispatcher prefill uses (France 2.43 on a
second boot), repeats stopped after one token and 8+ streams finished nothing. Separating the two needs the dispatch
reworked first.

**Measured, not kept: the decode MoE's FP32 sum handed straight to the FP32 reduce.** A 16-stream profile (device
step 88.8 ms; idle inside launches 4.3 ms, was 52.8 before the tuning) showed a one-op cast launch after every MoE: the
expert sum was FP32, rounded to BF16, then cast back for `post_experts_all_reduce`'s FP32 sum. Returning FP32 cut 322
launches to 282 and gave 195.2 tok/s at 16 streams on the recording boot (was 192.7; decode against prefill 87.7 /
83.4%). Every boot that loaded the saved programs lost requests at 4-24 streams (empty replies, once the scheduler
died on a garbage decode slot): with the reduce working in place on the MoE graph's own output, a loaded program binds
something the recorded one did not. Reverted; a step program's collectives on a graph's output need a load check
first.

**Measured, not kept: route headroom 1.25** (`_ROUTE_HEADROOM`, was 2; 8 / 32 slots a layer at 1 / 16 streams, were
16 / 48). One stream 47.9 -> 42.1 ms a token (device 36 -> 29.5 ms), 4 streams 98.0 tok/s; but 16,750 routes dropped a
boot (were ~400), decode against prefill fell to 78.8% top-1 (was 85.5%), and loaded and recorded steps failed
(`synStatus 30`, empty replies at 16 / 24 streams). What it measured: an empty route slot costs ~20 us a layer (a held
one ~40 us); the decoders skip it, the batched FP8 GEMM over the capacity does not. Empty slots are ~11 ms of a one-row
step and ~19 ms of a 16-stream one, recoverable without dropping a route if the expert operator stops paying for them.

**In progress: a two-bit expert GEMV on the TPC** (`kernels/deepseek_v41_expert_n256_q2_gemv_gaudi2.c`, op
`custom_deepseek_v41_expert_n256_q2_gemv_gaudi2`, not yet in the operator). A route today decodes its expert to FP8
in HBM (~17.7 MB) and reads it back for a one-row batch GEMM; an empty slot still pays the GEMM. The GEMV reads the
planes and sums `x * (+-1 | +-4)` per 32-K group, scaling once by the group's grid and exponent offset; an empty slot
returns. `tests/test_expert_q2_gemv_device.py` on layer 3's experts: relative error 0 against the decoded weights
multiplied in FP32, both stages. Version 1 is slow (48 slots: w13 4.46 ms, w2 2.48 ms; the decoder alone 0.70 /
0.36 ms): every K step waits on a scalar global load of the activation. The ceiling: a TPC issues one vector op a
cycle, and decoding plus a BF16 MAC is ~6 ops per 128 weights, so a live route lands near the matrix engine's ~40 us;
the gain to expect is the empty slots (~20 us each: ~11 ms a one-row step, ~19 ms a 16-stream one).
- **Stopped: the TPC cannot carry a live route.** Loading a group's 32 activations up front cut 1 live slot to 1.70
  ms (w13); 8, 24 and 48 live took exactly twice that, because Synapse splits this index space by slot only, so a
  slot's 18 blocks ran on one core: a block is 94 us (18 ns a K step of 256 columns, the compute estimate). A live
  route is 18 + 20 blocks, ~2.5 ms of one core, ~105 us across all 24 even when perfectly spread, against ~40 us on
  the matrix engine; BF16 MACs would halve it and still lose. Empty slots need removing inside the matrix-engine
  path instead.

**Device engram on four cards: the rows were right, the idle ranks were not.** The producer's rows for six decode
steps, against the checkpoint's table at the host hasher's ids for the same inputs: relative error 0 on every head.
Under DP attention the generic engram lookup is a collective every rank joins (`_dp_sharded_lookup`); the active ranks'
device rows skipped it while an idle rank (its dummy decode rows) still entered it, pairing with the active ranks' MoE
exchanges. Now an idle rank takes its rows from the producers' buffer with no collective, and a step where any rank
prefills takes the generic lookup on every rank (the hasher's history restored from the host first). With overlap
scheduling: one stream 39.3 ms a token (25.4 tok/s; host engram 47.9), 4 streams 103.6 tok/s (86.7), decode against
prefill 95.7-96.8% top-1 (host engram ~85%). **Not deployed:** replays fail `synFailedSectionValidation` (status 30)
under it - a recorded multi-row variant (items 21, 162) and every loaded program's first launch (item 141, layer 14's
engram block, bound as argument `[7, 1]` + 196608 into the shared row buffer). Binding arguments from the view's own
address instead of its storage's did not change it. Ready also takes ~9.5 minutes (the tables mapped), ~2 without.

**The route sum is a copy into the tile's route grid, then a sum: 4 / 8 / 16 / 24 streams 116.4 / 180.8 / 247.3 / 266.9
-> 117.9 / 183.8 / 257.8 / 276.1 tok/s.** `_compacted_routes` summed each route's output into its row with
`index_add_`, lowered to `unsorted_scatter_add_fwd_f32` (71 ms of TPC in the 16-stream profile below, between the
expert products and the next layer). A route has its own place in the tile's `[rows, routed]` grid (`order`), so the
outputs are copied there (`index_copy_`, unique indices) and summed over the six in FP32. Two boots, both clean, greedy
repeats identical, decode against prefill 96.7% (4 streams) and 96.4% (16); one stream 33.6-33.8 tok/s (unchanged).

**One query projection for a step's rows: 8 / 16 / 24 streams 183.8 / 257.8 / 276.1 -> 190.2 / 273.0 / 296.0 tok/s.**
The slotted decode runs attention a row at a time; its q/kv input projection already took all rows in one GEMM (513),
but without the FP8 attention path (`wq_b_scale` unset) each row normalized its query input and projected it through
the BF16 `wq_b` (~80 MB a layer) on its own, so at 4 rows a rank the matrix was read four times a layer. `forward`
now norms and projects every row's query once (`F.linear`, the same one-GEMM form as the q/kv input projection) and
hands each row its slices (`_forward_request(query_norm=...)`). Also: `attention.py` joins the saved programs' code
identity (`program_store._SOURCES`); an attention change otherwise loaded programs recorded from the old graph. Two
boots, both clean, greedy repeats identical; 1 / 4 streams 34.0 / 117.9-119.4 tok/s (unchanged: one row a rank);
decode against prefill 96.7% (4 streams) and 96.4% (16); gate and perplexity ratio unchanged.

**A card's held routes repeat experts within a tile: about half at 16 streams, a third at 4** (a temporary device
counter in `_compacted_routes`, distinct ids among the kept routes, one boot): 16 streams 49-51% of held routes on an
expert another route of the tile already uses (the stream driver cycles 8 prompts, so pairs of streams share a prompt
with a different suffix: an upper end); 4 streams, four different prompts, 34%. A slot's cost is reading its decoded
expert, and a two-row product costs about what a one-row one does, so slots that carry M routes of one expert would let
the capacity count distinct experts instead of routes: at 16 streams ~24 routes a card are ~12 experts (capacity ~24 for
37), ~13 slots x ~15 us x 40 layers, ~8 ms of a 70 ms step; at 4 streams ~3 slots, ~2 ms of 34; and fewer live
decodes on the TPC. The operator's products and its scale / SiLU kernels take one row a slot today.

**Expert products sized to the held routes are not expressible in a replayed step.** An empty route slot costs ~15 us
a layer (4 streams: 13 slots for ~6 routes, ~4 ms of a 34 ms step). Synapse's dynamic recipes run shape inference and
patch the recipe on the host at `synLaunch` (`DynamicRecipe::runSifOnAllNodes`, from the launch's tensor info); a
`DEVICE_SHAPE_TENSOR` is a persistent buffer to the runtime, and nothing reshapes an MME node while it runs. The replay
launches all of a step's recipes ahead of their execution, and a layer's routes exist only on the device mid-step, so
no launch-time shape can carry the held count. Removing empty slots needs a formulation whose cost does not scale with
the capacity (a kernel that reads the held count itself), not a dynamic shape.
- Estimated, not built: a hybrid, the first slots on the MME as now and the overflow slots through the two-bit TPC
  GEMV (`q2_gemv`, which returns on an empty slot; its index space `(blocks, slots)` would need the blocks outermost so
  Synapse spreads a live slot over 18-20 cores instead of one). At 4 streams with a 9-slot main part: ~4 empty MME slots
  fewer (~60 us a layer) against ~5% of layers overflowing at ~200 us of the whole TPC a live route (~14 us a layer
  expected), ~1.8 ms a step - before the overflow chain's own nodes every layer (w13 GEMV, SiLU/quant, w2 GEMV, scale,
  sum, ~5-10 us each) and a live overflow occupying the TPC the MME path's decoder needs. About nothing net.

**A replayed call's host time, split** (the replay's 500-call report now gives join / fence / launch and the host time
between two calls of a variant). Steady steps: one stream (key `(1,)`) 6.8 ms a call - join 0.3-0.5, fence 0.02, the
322 items ~6.0 - and 27.0 ms between calls; four streams (full one-row tile) 17.8 ms a call, of which ~17.2 issuing
the same 322 items: `synLaunch` blocking on a full device queue, so four streams is device-bound. The bridge's join
and fence cost nothing. The one-stream gap (~2.7 ms of a 29.2 ms token) sits in the scheduler loop between calls
(result processing, the next batch, the per-step DP rendezvous), which also blocks on the previous step's results;
splitting it into work and wait needs timers in the loop.

The scheduler loop at one stream (`--enable-metrics` stage counters, rank 0, 300 tokens): `run_batch` ~28.7 ms a step,
`recv_requests` ~7, `get_next_batch_to_run` ~1.8, `process_batch_result` ~0; each scheduler process uses 3-3.7 CPU
cores (its pipeline threads). py-spy with idle frames put 92.7% of the main loop in `recv_requests`'s full-group gloo
`broadcast_pyobj` of control requests. Measured, not kept: `--enable-dp-attention-local-control-broadcast` (control
messages to every DP leader, no all-ranks broadcast) - 1 / 4 / 8 / 16 / 24 streams 34.1 / 119.3 / 190.2 / 273.6 / 296.9
tok/s, unchanged: the broadcast was only where a rank waited for the slowest one; without it the wait moves to the
batch-size all-gather. The loop is paced by the device step and the slowest rank.

Measured, not kept: the scheduler's WAR barrier off on HPU (upstream's CUDA-only condition) - 1 / 4 / 8 / 16 / 24
streams 34.0 / 119.3 / 190.1 / 273.9 / 296.7 tok/s, the same as with it; the 1-stream host gap (29.2 ms a token against
26.5 ms of device time) is elsewhere. The barrier stays. That boot's teardown printed `corrupted double-linked list`
after SIGTERM, beside the `terminate called without an active exception` every boot's exit prints.

Measured, not kept: the ratio-2 compressor's projection in BF16 (the stored weights' dtype, FP32 output) instead of
casting both `[512, 5120]` matrices to FP32 every step: 1 / 4 / 8 / 16 / 24 streams 34.4 / 119.7 / 191.1 / 273.5 /
297.3 tok/s (within noise), and greedy texts degrade ("The capital of France is a. a. ... The capital of France is";
was "a city of art, culture and history") with the gate and agreement still passing. The compressor's output precision
matters beyond its FP4 cache; FP32 kept.

Measured, not kept: the compressor's input projection (FP32 `[wkv; wgate]`, ~20 MB a layer) batched the same way:
8 / 16 / 24 streams 190.5 / 274.2-274.4 / 298.7 tok/s, within noise of the query change alone, and one 16-stream
decode-against-prefill token at |dlogprob| 10.9 (the usual maximum 1.5-2.7; agreement 95.5%).

**Measured, not kept: two standard deviations of route headroom, with every replay fix in.** 1 / 4 / 8 / 16 / 24
streams 35.0 / 122.2 / 194.0 / 267.8 / 291.6 tok/s (3-6% over three sigma), but decode against prefill fell to 94.6% at
4 streams (95.5-96.8% at three sigma over every boot), ~10,400 routes dropped a boot (~2,800 at three sigma), and one
boot's greedy repeats of a prompt differed again: at four slots for one row's six routes, a small numeric difference
(the repeat's prefix-cache prefill) changes which routes drop. Three sigma kept.

**Where a 16-stream step goes (rank 0, device activity only, ~1.3 steps of 76 ms with no idle gap: device-bound).**
Engine-summed over the window: the two-bit expert decoder to FP8 (`custom_deepseek_v41_expert_n256_q2_fp8_gaudi2`)
554 ms over 24 TPC cores (~23 ms of the whole TPC), MME `GEMM` 228 ms (~57 ms a track, mostly the per-slot expert
products: one row against each slot's decoded matrix), the four-bit layers' decoder 103 ms, internal DMA copies 120 ms,
MLA gather 62 ms, the route sum's `unsorted_scatter_add` 71 ms, the rest small. So the step is the expert path: each
slot decodes its expert to FP8 in HBM and the MME reads it back for one row, and ~13 of 37 slots a layer at 16 streams
are empty (the GEMM still runs; the decoder skips them). What is left is inside the operator: decoding each distinct
expert once for all its rows (the grouped operator, two-bit planes), and a product whose batch is the held routes
rather than the capacity - a static Synapse graph has no device-sized batch, so that is a different formulation, not
a flag. The transposed product (`transpose_mme_`) exists only in the horizontal top-6 schema, not the per-route one.
The 1-stream host gap after the pageable copy: 30.0 ms a token against 26.8 ms of device time.

**The DP token counts copy from pageable memory: 1 / 4 / 8 / 16 streams 31.7 / 107.0 / 169.2 / 235.2 -> 33.5 / 116.4 /
180.8 / 247.3 tok/s.** At one stream a step was 31.7 ms against 26.9 ms of replayed device time: the device waited on
the host ~4.8 ms a step under overlap scheduling. py-spy of two schedulers (on-CPU samples only) found them almost
always blocked, and where they ran, in `prepare_mlp_sync_batch`'s `global_num_tokens_gpu.copy_` from pinned memory
(58% of an idle rank's samples, 11% of the active one's). Under the eager pipeline the bridge makes a copy from pinned
memory blocking, waiting out the step in flight (the rule `decode_slots` and the slot staging already follow), so the
host could not prepare a step until the previous one ended. Both copies of the counts (`ForwardBatch.init_new` and the
DP padding) are now from pageable memory with `non_blocking`, which the bridge snapshots and queues. Two boots on the
saved programs, both clean, no graph compiled, greedy repeats identical: 1 / 4 / 8 / 16 / 24 streams 33.4-33.5 /
115.1-116.4 / 180.6-180.8 / 246.8-247.3 / 266.5-266.9 tok/s (ms a token a stream 30.0 / 34.6-35.3 / 45.3-46.1 / 76.0 /
116-117); decode against prefill 96.4% (4 streams) and 96.1% (16); gate and perplexity ratio unchanged.

**Padding rows take no route: one stream 26.2 -> 31.7 tok/s (38.4 -> 31.7 ms a token), 4-24 streams unchanged.**
Under DP attention the gathered MoE tile carries every rank's padding rows: at one stream three idle ranks' dummy rows,
18 of the tile's 24 routes, all to the same experts (identical rows). They took route slots (13 for ~1.5 real routes a
card), pushed real routes out depending on what the dummy rows held, and greedy texts differed between boots of the
same code ("a young man named Jack" against "a young boy named Kai"). Now:
- The host marks which gathered rows are real (`moe.set_step_rows`, from `original_global_num_tokens_cpu`), a bool
  step argument (`ForwardBatch.hpu_route_counts`, re-pointed each replay); a padding row's routes are held nowhere. It
  is all true for a concatenated or balanced gather, so every layout runs one graph.
- With one row a rank (1-3 streams) and half the tile padding, the capacity counts the real rows, rounded up to a power
  of two (variants (1,) and (2,) in the step key, `moe.step_route_key`); otherwise the full tile, so a step where some
  ranks briefly hold fewer rows keeps the full program. Keying those too made each transient state a new program,
  traced on first sight (a stall of every stream, 8-stream medians of ~400 ms) and seldom seen twice to be saved.
- At least one route slot a tile: a 16-row tile of padding only asked the operator for none.
Two boots, both clean, greedy repeats identical in both, the loading boot compiled no graph: 1 / 4 / 8 / 16 / 24 streams
31.7 / 107.0 / 169.2 / 235.2 / 256.8 tok/s (ms a token a stream 31.7 / 37.6 / 48.6 / 80.1 / 119.1); decode against
prefill 96.6% (4 streams) and 95.6% (16); gate and perplexity ratio unchanged; routes dropped ~2,300 a boot.

Measured, not kept: two standard deviations of route headroom (was three). With the mask, one stream 31 tok/s and 4
streams ~110, but greedy repeats differed within a boot and a decode emitted token 129280 (one past the vocabulary);
both only with the 2-sigma capacity. Three single boots (committed / mask at 3 sigma / 2 sigma alone) gave identical
repeats each.

**Replay bindings must fit what they are bound to; the open status 30 is closed.** Its overlap reports
(`describe` now computes each section's extent from the recipe's type and dimensions) showed two cases of one flaw: a
binding was classified by its start address only.
- A layer's `[24, 6]` FP32 tensor (576 bytes) was bound as the attention handshake `main_completion.20:5` (144 bytes)
  because a Python step had just made that handshake where the intermediate sat; an owned buffer then went inside its
  section. A loaded program with the same binding wrote 432 bytes past the handshake: NaN finishes and token-1 streams
  at 24 streams.
- A cast's FP32 `[5120, 4]` result (80 KiB) at the step output's address, the output (BF16, allocated where the
  intermediate was freed) half its size.
A binding is now named, live or an output only when its whole extent fits that storage (`_fits_live`,
`_fits_regions`), else it is an intermediate in an owned buffer. Sizes come from the recipe (`StepProgram.exact_bytes`,
asked only for those candidates: an eager recipe keeps no tensor metadata by name, `synFail`); a launch failure also
reports each binding's role. No status 30 in the eight boots since.

**Route capacity not rounded to 8: 4 / 8 / 16 streams 103.6 / 165.0 / 231.7 -> 107.1-107.7 / 169.7 / 233.6-236.3
tok/s.** The per-route operator takes any route count, so the capacity is the 3-sigma figure itself: 13 / 21 / 37
slots at 4 / 8 / 16 gathered rows (were 16 / 24 / 40). One stream 25.6 -> 26.2 tok/s (38.4 ms), 24 streams 251.0 ->
256.7. Two boots, both clean; decode against prefill 96.2% (4 streams) and 96.5% (16); gate and perplexity ratio
unchanged. Routes dropped over capacity 4,977 (recording boot) and 2,539 (loading), were 1,250 and 417 - likely
mostly one-stream steps, where the three idle ranks' identical padding rows pick the same experts (their routes are
computed and take slots; masking them is open).

**Route capacity from the binomial spread: 16 streams 219.1 -> 231.7 tok/s, 24 streams 241.2 -> 251.0.** A card's
route slots a layer were twice its expected share of a tile's routes (`_ROUTE_HEADROOM`), 48 slots for ~24 routes at
16 streams, each empty one ~20 us a layer. Now the expected share plus three standard deviations of a binomial count,
in multiples of 8 (`_route_capacity`): 16 / 24 / 40 slots at 4 / 8 / 16 gathered rows, were 16 / 24 / 48, so only the
16-row tile changes (80.8 ms a token a stream, was 85.3). Two boots, both clean: 1 / 4 / 8 streams 25.6 / 103.6 /
165.0 tok/s (unchanged); decode against prefill 95.6% (4 streams) and 95.9% (16), against 95.8-96.8% at the old
capacity over three boots; gate and perplexity ratio unchanged. Routes dropped over capacity: 1,250 in the recording
boot (was 644-754), 417 in the loading boot (was 417-418).

**Correction: the deployment below was not stable; replayed steps wrote memory they did not own.** Boots that
recorded step programs mid-run crashed on rank-local host data a few minutes in: the free-page list held two int32
page ids read as one int64 (`OverflowError: 214748364851`, pages 50 and 51), then `corrupted size vs. prev_size`.
Two causes, both fixed (`step_replay.py`, `program.rs`):
- **A program kept addresses of tensors it did not hold.** A binding at the same address in both recordings and alive
  at build time is bound there for good, but nothing kept that tensor alive. The attention's per-step completion
  handshakes (`_hpu_shared_state.main_completion.N`) are replaced by every step run through Python (a prefill, another
  variant's recording); the freed block went back to the allocator while the program still wrote it. A variant now
  holds every such tensor, and every 500 calls checks that each named one is still the model's (fails closed with the
  names; the handshakes are exempt, the step writes them before reading).
- **A program borrowed the bridge's workspace.** Each launch took `hpu_workspace_buffer`, shared with the bridge's own
  launches on the scheduler's stream under overlap scheduling and freed when it grows, neither ordered with the
  program's stream. Each program now owns a workspace of its recorded size; a launch without one is an error.
- The free list's host copy now fails closed on a page id outside the pool and names any step-program binding that
  overlaps the list's memory (`allocator_hpu._read_free_pages`). Not seen since.
- The scheduler's WAR barrier (`schedule_stream` waits for the forward after each batch; upstream on CUDA only) is on
  for HPU. It did not stop the corruption; it is kept because the measurements below were taken with it.

Since those fixes, three boots recorded every variant mid-run and two loaded them: no corruption. One recording boot
of three still failed a launch with `synFailedSectionValidation` (status 30, layer 22's attention, 4-row variant);
every tensor of that launch sat at offset 0 of its section with consistent bases, so the open question is two
sections overlapping. A failed launch now reports each section's extent from the recipe's type and dimensions
(`roiSizeInBytes` reads 0 from `synTensorRetrieveInfosByName`), the overlapping pairs, and each binding's role
(argument, output, named tensor, owned buffer). Also: the earlier section-offset rule stays (an owned buffer starts at
its recipe section's start; an input 80 KiB into its section failed a launch).

Clean pair after the fixes (recording boot, then loading boot): 1 / 4 / 8 / 16 / 24 streams 25.4 / 103.3 / 165.2 /
219.1 / 241.2 tok/s (ms a token a stream 39.5 / 38.9 / 49.8 / 85.3 / 125.6), decode against prefill 96.8% (4
streams) and 96.0% (16), ready in 128-131 s - the numbers below, now without the crashes. A recording boot measures
8 and 24 streams at 44-78 tok/s: those variants are recorded (twice each, through Python) inside the measurement.

**Deployed: device engram with overlap scheduling on four cards, ready in ~2 minutes** (`dsv41-1017-dep4.env`; two
boots loading the saved programs, both clean):

| streams | 1 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|
| aggregate tok/s (was) | 25.4-25.5 (21.0) | 103.5-104.6 (86.7) | 164.5-164.6 (137.0) | 218.6-220.1 (192.7) | 240.7-240.9 (217.4) |
| ms a token a stream | 39.3-39.5 | 38.4-39.1 | 49.6-50.1 | 84.6-86.2 | 126.7 |

Decode against prefill 96.3% (4 streams) and 96.4% (16), was ~85%; gate and perplexity ratio (1.141) unchanged;
greedy texts identical across repeats. What it took:
- **Each engram layer has its own row buffer.** Layers 1 and 14 shared one, so a replay bound layer 14's rows as layer
  1's argument plus an offset. With a buffer a layer, six of seven boots since (recording or loading) launched
  without `synFailedSectionValidation` (status 30); one still failed so, recording the six-row variant (item 21), so
  the cause is not settled. A failed launch now reports every tensor it bound (`program.rs` `describe`).
- **A rank's engram rows are the step's padded rows.** Under DP attention a rank's batch is padded to the ranks' shared
  row count; the producers' buffer returned only the batch's rows (4 against 6 hidden rows) and the gate's shapes
  failed when 24 streams wound down to one.
- **The tables map at 2 MiB pages: load weight 482 -> 87 s, the four 47 GiB maps from ~7.5 minutes to ~1 s.** The
  time was the driver: `hl_mmu_v2_hr_get_pgt_info`, a page-table walk per 4 KiB page that lengthens with the device
  context's mappings (48% of rank 0's samples; a bare process maps the same range in 8-20 s). The driver maps 2 MiB
  pages only when a range's address and length are 2 MiB aligned, and the bridge aligned to 4 KiB: it now maps the
  service's memfd from 2 MiB boundaries at a 2 MiB-aligned address (`MappedCheckpointRange`; 270 s load after this
  alone). The rest was ~15% of layer 14's table on 4 KiB pages - the fill's `MADV_HUGEPAGE` is only a hint - so the
  service now collapses each table onto huge pages and raises unless every byte is (`engram_service.collapse_huge`,
  `--collapse` for a running service; it needs a 2 MiB-aligned mapping, the kernel refuses `MADV_COLLAPSE` with
  EINVAL otherwise). A crashed server's teardown unmaps at the same rate, so card reset after a crash shortens too.
- **The bridge builds from the tree:** `build_tp2_fused_ar_norm_bridge.py` takes the bridge's dependencies from the
  CMake cache's FetchContent overrides (the vendored `3rdparty/gaudi-pytorch-bridge-deps`), and needs
  `LD_LIBRARY_PATH=/opt/1cat-vllm/lib` so its runtime check sees the Synapse the server loads.
- **Open: one boot of seven decoded garbage on two of eight single greedy requests** (both likely on rank 0, their
  repeats right), then a token one past the vocabulary (129280) that crashed the prefill rescoring. It came in the
  recording boot right after the padded-rows change and has not recurred in the four boots since; cause not found.

**Earlier: device engram decodes wrongly on four cards by itself; overlap is not the cause.** With the current profile:
device engram plus overlap scheduling 43.3 ms a token at one stream, decode against prefill 55.9% top-1; device
engram with `--disable-overlap-schedule` 47.5 ms and 61.4%, the greedy texts identical garbage to the overlap run;
host engram (committed) 47.9 ms and ~85%. Prefill is unchanged (perplexity ratio 1.141), so the decode step's engram
rows are what is wrong under DP attention. Overlap scheduling is worth ~4 ms a step (more at 16 streams, where the
host gap is ~19 ms) once they are right. A crashed run here left a card resetting and NIC work queues stuck for
over an hour; boots still succeeded once the reset finished.

**Measured, not kept: device engram with overlap scheduling on four cards.** 74.3 -> 69.4 ms single stream and 53.2 ->
60.1 tok/s at 4 streams, but decoded text was garbage on some requests and differed between repeats, a race between
overlap scheduling and the replayed step; the gate scores prefill and passed. The two fixes that let it start under DP
attention are kept: the TP2 bridge library serves only the producer on a group of other than two ranks, and the
producer takes the attention TP size.

### One card toward Avalon's structure: the card side at 30.7 ms a token

The design is Avalon's on one card, then on N: each card holds a placement table per layer (expert -> its slot here, or
held elsewhere: another card, or the CPU), its MoE runs inside the step program through the table, and the rest is
computed elsewhere. This entry is the card side, measured with the experts the card does not hold *dropped* (a
host-only measurement patch, not committed): the speed of the step, not a usable model.

- **The experts in the step program.** `FusedMoE.hpu_table_moe` (`hpu/moe.bind_table_moe`): a decode-sized tile routes
  through the placement table and the operator's tensor-only program, with no dispatcher; `capture.moe_forward` traces
  such a layer whole. The card's planes are converted in place to 1Cat's N256 layout with FP8 channel scales
  (`moe.n256_planes` / `install_n256_planes`): K128 dequantized its experts' weights on every call (one row a call).
  The FP8 operators need short-decoder scales; the verdict is read from the raw checkpoint's scales
  (`host_tier._short_decoder_scales`; 1Cat's manifest agrees: every 1017 layer qualifies). The converted planes are
  cached per layer and expert set (`<checkpoint>/rank-cache`, `SGLANG_HPU_DSV41_RANK_CACHE`): weight load 160 -> 112 s.
- **No eager frame in the step.** The DP gather/scatter's storage-aliasing asserts could not be traced and sat in a
  context manager, so Dynamo ran the whole enclosing frame eagerly every step; they now hold only outside a compile. The
  e4m3/ue8m0 decoders' NaN scalars were 21 eager fallbacks a 3-layer step ("Scalar NaN is not supported in graph
  mode"); the NaN is now a bit pattern (identical on all 256 codes).
- **The host ahead of the card.** On Gaudi `sample()` copied the token to the host inside the forward, and
  `async_d2h` was synchronous (the HPU event's `record` failed in the lazy era, STEP_LATENCY_NOTES 6.207): every step
  waited for the last. Decode ids now stay on the device, the result copy goes to pinned memory without blocking, and
  `copy_done` is a recorded HPU event (both probed: the copy returns in ~1.6 ms, the event waits). The decode step's
  SWA slots, rewritten from the host every step, are two buffers alternated (`state.flip_step_swa_slots`).
- **The deployment's decode flags.** The single-card profiles ran without what the TP2 deployment tuned
  (`~/boot_serve.sh`): host decode slots, the all-native mHC kernels and Sinkhorn, head and embedding in the step, the
  native router, the runtime indexer, the decoded KV state. They are in `dsv41-1017-resident(-l3)` now; the all-native
  path had a stale import (`moe.ablation_enabled`, removed at 618).
- **Device engram on one card** (`SGLANG_HPU_DSV41_DEVICE_ENGRAM`): the bridge binds to a one-rank group and a card
  runs both TP2 head shares as two producers; the engram history is positional (`_engram_decode_host`), right under
  overlap scheduling. Bit-identical to the host path, but mapping a layer's two 47 GiB halves takes 12-166 s each (the
  driver's `synHostMap`; 2 MB shmem pages did not help), ~6 min a boot, for ~6 ms a token. Not enabled.
- **Measured, full model, one card, misses dropped**, decode only (streamed first to last token,
  `~/src/ab/decode_rate.py`; the earlier per-token figures divided the whole request, prefill included):
  **30.7 ms a token, 32.6 tok/s.** Device ~17 ms busy a step; the host still blocks ~15 ms a step in
  `init_forward_metadata` on a working buffer the step in flight uses.
- **Correctness, every expert computed** (the pool path, no measurement patch): gate passes (worst drop 0.86 nats),
  "The history of the Roman Empire ... from the foundation of the city of Rome to the destruction of that empire, by
  the abbe de Vertot", "The capital of France is Paris."
- **Tried and dropped:** freezing the parameters into the step (91.9 ms, slower), skipping guard evaluation (no gain),
  lazy mode with HPU-graph replay (the native kernels are built for the eager frontend only).
- **Next:** the misses on the Rust CPU lane through a per-layer hop, measured against 30.7 ms; the remaining
  `init_forward_metadata` wait.

### One card, every expert computed: the host answers inside the decode step (8.8 tok/s, gate passes)

The card holds 47 experts a layer (a static window); every layer publishes its MoE rows to a mailbox and rings a
doorbell (`custom_deepseek_v41_host_publish_gaudi2`), the native `MissServer` computes the experts outside the window
with the lane and DMAs the rows and the flag back on its own hardware queue, and `custom_deepseek_v41_host_wait_rows`
adds them to the card's rows once the card's experts ran. Prefill takes the same route in 64-row chunks, eagerly.

- **Correct:** gate passes (worst drop 1.07 nats, capital-of-japan; the others within 0.5 or better than the
  reference), " Paris.", the Roman text coherent. `dsv4/tests/test_host_wait.py`: card + host rows equals card + the
  lane bit for bit.
- **Measured:** **113.1 ms a token (8.8 tok/s)** decode, against 30.7 ms with the misses dropped: ~2 ms a layer of host
  work on the critical path.
- **Why:** an expert is 3 x 2304 x 5120 MXFP4, ~18.6 MB; ~5.3 of a token's 6 experts a layer miss a 47-expert window,
  ~100 MB a layer, ~4 GB a token. At the host's ~180 GB/s peak that is ~22 ms a token of lane reads alone, and the lane
  reaches about half of it. The hop itself is microseconds.
- **Boot traps found on the way:** fixing 121 scattered allocations (`get_fixed_address`) left the pool no room for a
  33 MB workspace, so the exchange's tensors are views of one allocation a dtype; a view reinterpreting another dtype's
  storage fails the custom node's build (`synStatus 26`); the prefill capture traces symbolic rows the host-wait nodes
  cannot take, so one card's prefill stays eager.
- **Next:** fewer misses, the only large lever: the experts the routing actually demands in the window (the server
  sees every layer's ids), and more slots; then the lane's bandwidth.

### One card: what the routing uses, and what inexact routing buys (80 slots a layer, demand-ranked)

The window is each layer's most-demanded experts (the server counts every routed expert; `<rank cache>/demand.json`):
on the recording traffic 47 slots hold 51% of routing against 12.5% for experts 0..46, 80 slots 64%, 128 slots 79%.
`DSV41_EXPERT_RESIDENT_GB=64` holds 80 a layer. Inexact routing is accepted when the gate passes; every mode below is
the same build, `_HOST_MISSES_PER_ROW` (`host_tier.py`) choosing it:

| Misses a row the host computes | Decode | Weight left out | Gate (worst drop) | Text |
| --- | --- | --- | --- | --- |
| 6 (exact) | 95.1 ms | 0 | passes (0.23) | coherent |
| 2, heaviest first | 83.4 ms | 9.2% | passes (1.72) | coherent |
| 1 | 77.0 ms (13.0 tok/s) | 14.1% | passes (0.31) | coherent |
| 0, still asking the host (misses dropped) | 37.4 ms | 21.8% | breach (2.37) | repeats |
| 0, held experts renormalized, no exchange | 31.6 ms | - | breach (5.46) | repeats |
| 0, re-selected among the held experts, no exchange | **31.5 ms (31.8 tok/s)** | - | passes (1.85) | **repeats** |
| 0, re-selected with the router's correction bias | 32.6 ms | - | breach (3.71) | repeats |

- **The lane's per-call cost** was not DRAM: see the next section (0.23 ms an expert now).
- **The exchange's own cost** with nothing to compute is ~6 ms a token (37.4 against 31.5).
- **Re-selection** is one top-k over masked `sqrt(softplus)` scores (the slot-by-slot `router.apply_residency` cost
  12 ms a token). It reaches the speed and passes the gate, but long generations loop: 64% of routing is not enough
  for the model's text. Exact stays the default.
- **The card's ceiling:** its planes are already 4-bit (~19.9 MB an expert against the checkpoint's ~18.8), so 80 a
  layer (64 GB) is about the most one card holds next to the rest of the model: ~64% of routing. More of the routing
  on cards means more cards (each holding other experts, the EP exchange measured at 2.4-3.8 ms a token).

### One card: the lane at the memory's speed (exact 61.2 ms, one host miss a row 47.9 ms)

The host reads ~210 GB/s (`OMP` sum over 8 GB, 40 threads); a cold 18.6 MB expert summed by 64 spinning threads takes
0.16 ms, against the lane's ~1 ms. Two costs were not reads:

- **Waking the pool.** The host server calls the lane once a layer, and rayon's workers sleep in the gap. On this host
  (a VM: one NUMA node, 158 vCPUs) waking 64 of them cost ~0.25 ms a parallel region, two a call; spinning against
  sleeping workers with a 500 us gap is 0.17 against 0.41 ms an expert. The lane now runs on `spin::SpinPool`: fixed
  workers spinning on a generation counter, napping after 200 ms idle.
- **Page faults.** The lane reads the checkpoint through its own mapping, and the first read of an expert faults every
  4 KB page: 0.67 ms an expert unpopulated, 0.24 ms populated. `Lane::open` populates the mappings
  (`MADV_POPULATE_READ`) on a background thread, off the load path.
- **Tasks:** 32 rows a task (an expert is 72 + 160 tasks) measured best of 16/32/64; 64 threads best of 40/64/96.

`examples/lane_serving.rs` (cold experts, 500 us between calls): 1 expert 0.229 ms, 2 0.392 ms, 6 1.237 ms a call
(was ~1.0 / - / 1.76). Full model, 80 slots demand-ranked:

| Misses a row the host computes | Decode | Gate (worst drop) | Server answer / lane a layer |
| --- | --- | --- | --- |
| 6 (exact) | **61.2 ms (16.4 tok/s)**, was 95.1 | passes (1.20) | 0.66 / 0.58 ms |
| 1 (9.2% of weight left out) | **47.9 ms (20.9 tok/s)**, was 77.0 | passes (1.00) | 0.34 / 0.27 ms |

- **Overlapping the host with the card's experts does not pay** (same build, A/B on the full model): publishing before
  the card's experts in code (59.1 / 52.5 ms exact / one miss), forcing it by feeding the card's rows through the
  publish's token (75.5 / 51.5 ms), and adding each layer's host answer one layer late (exact 48.3 ms, but gate breach
  2.21) - the host's ~0.3-0.6 ms a layer stays serial, and the exchange alone is ~6 ms a token. One card's exact floor
  is then ~31.5 + 6 + 40 x lane: ~60 ms now.

- **Idle lane workers block** (`spin::SpinPool` parks on a condvar after 200 ms without a job): napping in 50 us
  sleeps was ~1.3 M wake-ups a second for 63 threads and cost the serving threads ~2 ms a token even with no exchange
  (re-selection 34.3 -> 32.1 ms).
- **Hosting only the worst-held layers does not pay:** the 12 layers whose window holds the least of their routing on
  the host (one miss a row), the rest re-selecting: 44.1 ms, gate passes, but the Roman text still loops (repeated
  4-grams 0.70 against 0.96 with none hosted); the worst 6 exact: 46.3 ms and a gate breach. A hosted layer costs
  ~1 ms of the step against its ~0.38 ms answer.

- **DSpark on one card, ported up to the verify step** (eager frontend, `SGLANG_HPU_DSV41_SPECULATIVE=1`, 48 GB of
  experts, mem fraction 0.88): the boot loads the draft (35 s) and serves into the first request. Fixed on the way:
  the draft's Gaudi attention binds before the target's hidden states are written into its cache
  (`dspark_kv_inject`); verify and draft batches carry the host copy of their pool rows (`req_pool_indices_cpu`); the
  K128 repack's in-place destination had the stream 64x short; a K128 plane takes the K128 operator even on a rank
  whose own planes are N256; the K128 routing order no longer gathers int32 ids (Gaudi's eager graph has no int32
  `gather_elements`; it failed later as `synStatus 26`). **Next wall:** `TARGET_VERIFY` (forward mode 5) is not
  implemented in the Gaudi attention - the one-card step is one token a request, and a verify needs multi-token
  attention, SWA, indexer and compressed-state updates inside it. At the reference's ~1.42x that is ~34 ms a token.
- **DSpark verify on one card.** A verify (one request, 6 tokens) runs the attention's native short path, as a short
  extend over the committed prefix; every cache write there is keyed by position, so the next verify rewrites a
  rejected token's rows before any read. The slotted extend takes its prefix window from `seq_lens_cpu` minus the
  verify's tokens (a verify has no `extend_prefix_lens_cpu`).
  - Eager: correct (gate passes, texts as plain decode's) but 4.4 s a round.
  - Through the decode step program: 0.29 s a round. With the in-step greedy head the verify's logits broke (gate
    breach, looping text) although each layer's output drifted from eager no more than a decode step's does; running
    eager after the compiled verify (keeping eager's outputs) passed, so the state it writes was right. Without the
    head it passes: the step body runs the head on decode steps only.
  - Greedy texts (4 prompts, twice each) match plain decode's in kind and repeat exactly; plain decode measured
    63.5 ms a token on the same boot profile.
  - A round, with device barriers: draft (3 stages, eager) 79-105 ms, verify + accept 173-225 ms, of which the host
    lane ~78 ms (1.9 ms a layer, ~14 distinct misses a layer for 6 rows). Accepted 1.8-3.1 a round by prompt: 75 ms a
    token on one run's rate prompt, 104-166 ms on others.
  - The draft's three stages as one program (`capture.compiled_draft_stages`): draft 22-25 ms a round (was 79-105),
    texts unchanged in kind and deterministic, **64.5 ms a token** at 2.5-3.5 accepted a round - level with plain
    decode (63.5 ms). The verify (173-188 ms: ~100 ms on the card for 6 rows, ~78 ms of host lane) is now the round.
  - One host miss a verify row (`_HOST_MISSES_PER_ROW = 1`): texts sound, verify 145-153 ms, 63.1 ms a token.
  - A round with barriers: draft 23, verify forward 176-185, accept 3.5, commit (the draft's KV inject) 24-26 ms.
  - Profiler trace of one verify (exact): the card is busy 124 ms, 56 of them in the host wait (the lane), then the
    experts 23, sparse attention 23, GEMMs 19; the program's entry costs ~13 ms (Dynamo cache lookup 3, recipe
    launch 10); ~20 ms of host work precedes it.
  - **Ceiling:** the card's own work for a 6-row verify is ~68 ms. With the prelude, the commit and idle time cut and
    no host lane at all (re-selection, which loops), a round is ~100 ms: ~33 ms a token at ~3 accepted; with one host
    miss a row, ~150 ms, ~50 ms a token. DSpark on one card does not reach 30 ms on this card's verify cost.

### One card at 31-33.5 ms a token: two-bit experts, twice the window, misses re-selected (gate passes, perplexity x1.78)

The host lane was the floor of every sound one-card setting (exact ~60 ms, one miss a row ~48), and the card's own
step with nothing hosted was ~31 ms. The only lever left on one card is holding more of the routing: the experts in
**two bits a weight** (`dsv4/expert_q2.py`), so 64 GB holds 160 experts a layer instead of 80 (88% of the recorded
routing instead of 64-70%), and the misses are re-selected on the card (`_HOST_MISSES_PER_ROW = 0`), which the user
accepts as long as the output is meaningful.

- **The quantizer.** Each MXFP4 group of 32 is refit to four levels by least squares over its own values, no
  calibration data: a grid pair ``{1, 4}`` or ``{1.5, 6}`` (E2M1 codes 2/6 and 3/7) times a power-of-two shift of the
  group's E8M0 scale, one bit a group selecting the pair. Relative squared error 0.116-0.121 on real experts - the
  Lloyd-Max four-level floor for a Gaussian is 0.1175 - with ratio-4 grids chosen for ~95% of groups (measured against
  ratio-3, 8/3, 2, 6 and ternary; six families buy 0.3% over the pair). The refit stays inside MXFP4, so every
  existing operator can decode it, which is what checked the planes.
- **The planes and the kernel.** ``prepare_expert_q2`` packs four 2-bit codes a byte in the N256 order (``q`` int8
  ``[N/256, K*64]``, ``planes`` int8 ``[N/256, K*8]`` = the FP8 exponent offset plus the grid bit, the same channel
  scales as MXFP4): half the bytes at the MXFP4 planes' element shapes. ``deepseek_v41_expert_n256_q2_fp8_gaudi2.c``
  is the FP8 decoder's twin (same index space, lookup table, output): each byte expands to four nibbles through the
  MXFP4 table plus the offset. The pt2 operator picks it by the plane dtype (int8), so the fused MoE graphs are
  unchanged. `tests/test_expert_q2.py` (refit stays MXFP4; planes decode to the refit weights exactly) and
  `tests/test_expert_q2_device.py` (the card's q2 decode equals the NumPy model byte for byte; the fused MoE over q2
  planes equals the MXFP4 MoE on the same refit weights, 1 and 6 rows) pass.
- **The window.** `_preload_expert_window` on one card asks the demand ranking for `slots x 2` experts and converts
  them from the checkpoint (`window_q2_planes`, ~3 s an expert, 16 threads), cached per (layer, expert set, format).
  `python -m sglang.srt.hardware_backend.hpu.dsv4.expert_q2 --raw <ckpt> --slots 80` fills the caches offline (40 x
  1.6 GB). **Trap:** the key holds the demand-ranked list, and any run with the host server rewrites `demand.json` at
  exit, so the next boot's windows differ and reconvert (this boot: 17 min in the preload; the 4-bit one 280 s). The
  window must be frozen per configuration, or the cache kept per expert.
- **Measured, one card, 64 GB of experts, same profile** (`dsv41-1017-resident`), the gate against the deployment's
  reference and the perplexity of five ~200-token passages (`devtools/hpu/expert_quality.py`, prose / code /
  arithmetic / facts / dialogue) against the 4-bit exact run recorded on the same card:

  | Experts a layer | Weights | Misses | Decode | Gate (worst drop) | Perplexity ratio (top-1 agreement) | Text |
  | --- | --- | --- | --- | --- | --- | --- |
  | 80 | 4-bit | host, 6 a row (exact) | 52-56 ms | 1.97-2.6 (two-plus-two) | 1.000 (reference) | coherent, short |
  | 160 | 2-bit | re-selected (0 hosted) | **31.0-33.5 ms (30-32 tok/s)** | passes (0.88) | **1.78** (71%): prose 2.2, code 3.0, arithmetic 1.35, facts 1.23, dialogue 1.44 | meaningful; the Roman text repeats a phrase (3-gram repeats 0.54), the France text lists landmarks |
  | 160 | 2-bit | host, heaviest 1 a row; the rest re-selected | 43.0-43.7 ms (23 tok/s) | breach (two-plus-two 4.06; the others better than the reference) | **1.18** (84.5%): prose 1.48, code 1.08, arithmetic 1.09, facts 1.01, dialogue 1.32 | Roman text coherent; the transformer prompt loops its instruction (0.77) |

  So the two-bit weights (with the heaviest miss exact) cost ~x1.18, and re-selecting that last miss as well costs the
  rest (x1.78 / 1.18 = x1.5): on this card the routing left out is the larger quality lever, the weights the smaller.
  The gate is one token a prompt and swings 2-4 nats on two-plus-two across runs that agree within 3% top-1 elsewhere;
  the perplexity set is the measure to steer by.
- **Frozen windows.** The one-card boot now reads the windows the caches were converted for (`windows-q2.json`,
  written by the CLI) instead of ranking `demand.json` live, and fails closed with the CLI command when they are
  missing or sized for another budget: a hosted run moves the ranking at exit, which cost one boot 17 minutes. With
  the caches hit a boot is 120-206 s. Verified on the window set frozen after the hosted runs: 31.8 ms a token, but
  two of the four greedy texts loop outright ("The Roman Empire is the Roman Empire.", "The capital of France is
  Paris." repeated), where the 15:52 set repeated a phrase - **re-selection's text quality depends on the exact
  expert set**, the one-hosted-miss row did not loop on these two. The 31 ms setting is not sound as it stands; the
  43 ms one is the defensible configuration until the miss rule improves.
- **Measurement floor.** The 4-bit exact configuration built twice (the deployed libraries and this rebuild, which
  differ only in the q2 files) gives perplexity ratio 0.997 and 96.2% top-1 agreement, with single-token logprobs
  moving up to ~1 nat: FP8 numerics noise, and the resolution of the gate's 2-nat margin on one token.
- **Housekeeping on the way:** `/data` filled (the 8-card boot writes 8 x 40 window caches of 956 MB; 890 GB of
  window files); the VM disk was grown 3.0 -> 4.5 TB and the old checkpoint, both prepared artifacts and the 4-bit
  window caches deleted at the user's request. The tokenizer path moved to the raw checkpoint in every profile.
- **The miss rule does not move it** (`moe._MISS_RULE`, same window set, 160 held, nothing hosted, 31.7-32.5 ms):

  | Rule for a routed expert the card does not hold | Perplexity ratio (top-1) | prose / code / arithmetic / facts / dialogue | Texts |
  | --- | --- | --- | --- |
  | re-select the next-best held by score, renormalize | 1.78 (71%) | 2.22 / 2.97 / 1.35 / 1.23 / 1.44 | 2 of 4 loop |
  | drop it, scale the held weights to the row's total | 1.71 (73%) | 2.20 / 2.57 / 1.28 / 1.26 / 1.51 | France loops |
  | drop it, weights as routed | 1.86 (70%) | 2.36 / 2.99 / 1.32 / 1.24 / 1.79 | 2 of 4 loop ("FALSE. TRUE." chain) |

  | keep the 5 heaviest routed (Strata's "faster mode", `moe._ROUTED_EXPERTS = 5`), host every remaining miss exactly | 1.13 (86%), 43-45 ms | 1.47 / 1.07 / 1.07 / 1.00 / 1.26 | Roman text loops; the others coherent |

  | DSpark (6 drafts, ~5 accepted a round) on 120 two-bit experts (48 GB, the draft takes ~5 GB), top-5, every miss hosted | 1.11 (86%), **36-37 ms (27-28 tok/s)**, 172-185 ms a round | 1.49 / 1.02 / - / - / - | Roman and France prompts loop |
  | DSpark on 160 two-bit experts (64 GB) | does not fit: 4.2 GiB left before the KV pools at 0.93; at 0.96 with 2048 tokens the SWA pool cap leaves 0.34 GB | | |
  | DSpark on 140 two-bit experts (56 GB, the most that fits beside the draft), top-5, every miss hosted | 1.13 (86%), 44.5-45 ms, 173 ms a round at ~3.9 accepted | 1.54 / 1.04 / - / - / - | Roman loops; "The capital of France is $30,000." loops |

  | DSpark on 120 two-bit experts, measured with barriers (card 1): draft 24-27, verify 119-136, accept 3.5, commit 24-31 ms a round | 1.11 (86%), 38.8-41.1 ms, 4.3-4.7 accepted | | as above |

  | the same, the commit's KV write as one program (`capture.compiled_commit_kv`): the round's commit 20-30 -> 2.3-2.5 ms (draft 25-28, verify 122-133, accept 3.5, ngram 2.1, publish 1.3) | 1.112 (86.3%), **35.3-35.6 ms (28 tok/s)**, texts identical to the eager run | | as above |

  | the same, a `torch.hpu.synchronize()` right after the compiled commit (the round is serial there) | 1.112 (86.3%), **33.8 ms (29.6 tok/s)**, 164 ms a round | | as above; the boot survives (the unbarriered program timed out the device 4 of 4) |

  Two more plain runs of that build: 33.0 / 32.9-33.4 ms a token (30.0-30.4 tok/s), rounds 153-165 ms. The verify's
  host side by wall clock (no barriers): `prepare_for_verify` 4.6-6.6 ms, then 15-19 ms inside the target forward call
  before the device runs (its slot publish and metadata, Dynamo's guards, the recipe launch); the draft's forward call
  is 19.5 ms of the same. That ~40 ms of host time a round is the next target: the verify's slot publish on the host
  path (one pinned H2D, as decode does), then the programs' entry (native launch).

  | **mixed precision** (`host_tier._FOUR_BIT_LAYERS`: the first and last four layers at 4 bits x60, the rest two-bit x120; Maya-S's recipe), DSpark, top-5, every miss hosted | **1.077 (88.4%)**: prose 1.27, code 1.01, arithmetic 1.02, facts 1.00, dialogue 1.14; **61-63 ms** at **2.1-3.4 accepted** a round (round unchanged, 170-175 ms) | | Roman and transformer prompts coherent for the first time; France loops ("?") |

  **The 30 tok/s above was inflated by the degraded weights.** DSpark's acceptance on the same prompt fell from 4.3-4.7
  to 2.1-3.4 a round the moment the first and last layers went back to 4 bits: repetitive text is easy to draft. At a
  ~170 ms round, DSpark breaks even with plain decode (43-45 ms) only above ~4 accepted; with weights good enough to
  write non-looping text it does not pay. The honest one-card frontier is therefore plain decode with the
  mixed-precision window (measured below), and the DSpark round has to come down to ~100 ms before it helps.

  | **plain decode**, mixed precision (first/last four layers 4-bit x80, the rest two-bit x160), top-5, every miss hosted (the default now) | 1.118 (87.3%): prose 1.40; **45.4 ms (22 tok/s)** | | Roman and transformer coherent; France loops |

  Quality follows how much routing the host computes exactly: with every miss at the checkpoint's 4 bits, holding
  *fewer* two-bit experts is more accurate (120 held x1.077, 160 held x1.118; the 4-bit-only exact row is 1.000).
  The run on card 0 ended in the third "Compute or dma timeout" of the day on plain decode (the second rate run, as
  at 19:12), with no DSpark and no compiled commit involved: the common thread of every timeout is the in-graph host
  wait (a wait kernel spinning past the device watchdog when an answer is late or lost); the DSpark barrier only moved
  the timing. **Open, first priority before more speed work.** Narrowed on 2026-11-09 00:40: an unanswered wait
  returns after 2.38 s with NaN rows and the device intact (`~/src/ab/wait_cap_probe.py`), and the server thread never
  died (its `stats()` raises into Python when it has), so a death needs a whole step of unanswered layers: 40 x 2.4 s
  = ~96 s, past the watchdog. The host was alive and not answering - its Synapse copies on their own stream queued
  behind the compute they serve is the suspect. The wait cap is now ~0.2 s a layer (`WAIT_ROWS_CAP 350000`), so a
  quiet host costs a NaN step (~8 s) rather than exceeding any watchdog - **and the device still died** (22:39, card
  1, plain decode, the second rate run, same quality and 41.7 ms before it). So the spinning wait is not the kernel
  that times out; a DMA that never completes (the host server's own copies, or a publish) is the other reading of the
  message. Every death came within a decode shortly after a 1-token request, but three DSpark runs survived the same
  sequence. Pacing the server's doorbell polls (`mailbox.rs IDLE_POLL_PAUSE`, 20 us on an idle poll; they were
  back-to-back DMAs for the whole decode) did not stop it either (2 of 2 deaths at the same point), but made plain
  decode faster - **37.4 ms a token** (from 41.7-45.4), so the pause stays. Excluded so far: the wait's spin, a dead
  server thread, the compiled commit, the first prompt's length, the poll rate. The same measurement sequence survived
  this configuration at 17:10 and has died on every plain-decode boot since 19:00; the window set is what changed in
  between. **The runtime's DFA log (`~/.habana_logs/dfa_log.txt`) names it:** "Engines timeout reached" after
  30,000,000 us on *two* compute streams at once - `compute_completion_queue0` running the step program
  (`graph_0000_fused_0_syn_...`, 713 launches) and `compute_completion_queue1` running a tiny recipe (`349492`: one
  TPC job, 3 tensors) on its **first launch**. A freshly compiled eager op on the eager pipeline's stream and the step
  program on the compute stream stalled each other for 30 s. Keep-warm is not it (one card never enters its PP wait).
  Excluded next (each 2 of 2 deaths): `DSV41_EAGER_PIPELINE=0`; a device synchronize before every eager prefill.
  **Reproducer found (`~/src/ab/hit_probe.sh`, 01:20):** a warm request, then 200-token decodes on *unique* prompts -
  the first completes (12.8 s), **the second kills the device**, no prefix hit involved. Every death today was the
  second long decode of a process. So: per-row state reused by a second long request (a pool row's SWA ring / slot
  bookkeeping after a previous long decode), not the host wait. The same two-decode sequence survived at 17:10 on
  b375ca8612: bisect from there with the probe. The cap stays (it is the right bound regardless).
  **Root cause (01:50, the server's stall watchdog, `mailbox.rs`):** `dsv41 host-wait server: layer 37 stuck in phase
  mailbox read for 1.1 s` - the server's **device-to-host DMA read of the layer's mailbox does not complete while the
  device sits in that layer's wait kernel**: the host's copy and the step program's own DMA jobs share an in-order
  path, so the copy queues behind device work that itself waits for the host's answer. At the old 2.4 s cap the
  deadlock outlasted the 30 s watchdog (the card died); at 0.2 s the layer's rows are NaN, the argmax is
  `vocab_size` and the scheduler fails closed (`IndexError: index 129280`). It strikes a few hundred decode steps in
  (the second long request), on any card. **Fix direction:** the mailbox must not be read with a DMA while the device
  waits - the publish kernel writes it into host-mapped pinned memory (zero-copy over PCIe, ~60 KB a layer at 6
  rows) and the server reads it with plain loads; the answer's host-to-device copies never stalled in the record.
  Tried first: a `cache_flush()` in the publish kernel between the rows and the doorbell - the read still stalled
  (layer 32), so it is the DMA path, not the TPC's write visibility. The doorbell read (10 KB) always completes while
  the mailbox read (14-65 KB) stalls; reading it in 4 KB pieces stalled the same (layer 30). So neither size nor
  visibility: **any device-to-host copy the server issues once the device has entered the layer's wait does not
  complete**, while the doorbell copy issued just before does - the server stream's synchronize waits on a completion
  ordered behind the compute the device is blocked in. **The fix is structural**: no host-issued copy while the device
  waits. The publish kernel writes the mailbox into host-mapped pinned memory (`synHostMap`, TPC stores over PCIe,
  ~60 KB a layer at 6 rows) and the server reads it with plain loads; the doorbell can stay as it is. Until then the
  one-card hosted-miss path fails closed (NaN step -> `IndexError 129280`) a few hundred steps into a second long
  request, and the figures above were taken on the steps before it.
  Last test of the night (03:30): the publish kernel writes the sequence number as trailers (word 0, and after the
  last row; the mailbox gained 64 words of slack in the kernel, both glues, the server and `HostWait`) and the server
  waits on the trailer landing in pinned memory instead of on the stream (`wait_word`, 2 s then an error) - **the copy
  still did not land** (layer 10, on the warm request this time). So the host-issued DMA is blocked while the device
  waits, not only its completion. The trailer protocol stays: it is what a host-mapped mailbox needs on the host side.
  **Correction (03:50):** a host-mapped mailbox is not available on this hardware through Synapse - P0c above measured
  that a kernel's store into a HOST_TO_DEVICE_TENSOR never reaches the host page and a DATA_TENSOR at a host address
  fails the launch's range check. The remaining lever is the queue the server's copies travel on: the DFA listed
  bridge streams on every affinity (0, 1, 2) and the server took "last" = 2, so its PDMA queue is shared with bridge
  streams; a bridge device-to-host copy enqueued after the step on that queue (the result read) blocks ours until the
  step ends, and the step waits for us - intermittent because the bridge rotates its streams. `SERVER_AFFINITY_BIT`
  moves the server's stream; measured next with the probe.
  **Measured (04:10):** the server on affinity 1 stalled on its *host-to-device* answer write at layer 0 (then the
  mailbox read at layer 2); on affinity 0 - the bit the bridge's four default streams (COMPUTE, D2D, H2D, D2H) share,
  `device.cpp create_default_streams` - "the rows copy did not land" at sequence 4, layer 0: immediately. On 2 it was
  intermittent, hundreds of steps in. The mechanism is settled: a bridge device-to-host copy fenced behind the step
  holds a DMA queue; our copies behind it wait for the step, the step waits for us. The one such copy every step is
  the scheduler's overlap result copy (`async_d2h`, "queued on the computing stream"). Fix under test: on HPU the
  result copy waits for the step on the host before it is enqueued (`torch.hpu.current_stream().synchronize()`).
  That alone still stalled (layer 12, the warm request). The other fenced copy is ours: `_mass_dropped_fraction`
  queued two non-blocking device-to-host copies behind the step the host had just launched, at every status publish
  (every 8 steps) - while the device sat in that step waiting for the server. Fixed to drain the stream first, then
  copy (no copy is ever queued behind a running step).
  **Correction (04:40): the 03:30-04:30 failures were a protocol bug of the trailer build, not the deadlock.** The
  isolated device test (`tests/test_host_wait.py`, 20 s - it had rotted on the `MissServer` signature and had never
  run against the trailer build) failed on rows: the server did a *one-shot* copy and then spun on pinned memory, so a
  copy issued before the kernel's stores were visible read the previous step and nothing ever updated the word -
  every wait "did not land", from the first decode step (layers 0-12), where the real deadlock struck hundreds of
  steps in (layers 30-37). Every conclusion drawn from runs between 03:30 and 04:30 (the affinity sweep, overlap,
  the scheduler's copies) is void; the scheduler changes are reverted. The server's reads are now `landed_copy`
  (a host-written sentinel in a pinned fence word, a one-word copy of the sequence word *after* the data on the same
  stream - stream order makes its landing mean the data landed) re-issued until the sequence shows
  (`read_published`); the answer's rows+flag writes are followed by a landed read-back of the flag instead of
  `synchronize` (without it the device's wait timed out: the copies did not execute promptly); per-layer pinned
  answer buffers; the doorbell poll is a landed copy too. No `synStreamSynchronize` anywhere in the server. Test:
  exact, 1.74 ms an answer.
  **The deadlock proper, on the sound server (05:00):** warm and the first 200-token decode complete; the second
  stalls at layer 38 / layer 32, and once first in the *doorbell poll* - the device-to-host DMA does not execute at
  all, so no host-side protocol can help. The DFA dumps of the two card deaths (`~/.habana_logs/dfa_logs.{7,9}.zip`,
  identical) show the hardware state: `pdma_rx_completion_queue1` (device-to-host, affinity 1) one job pending for
  30 s, `pdma_rx_completion_queue2` (ours) two pending, `pdma_tx_completion_queue1` six pending, `pdma_tx_commands1`
  nine pending, `compute1` 25 tiny first-launch eager recipes (4 nodes, 3 tensors, 1 TPC job; recipe seqNumber
  ~340000: something compiles a new recipe every step) queued behind their command uploads; affinity 0 (the bridge's
  four default streams) all clean; `compute0` the step program, one pending. Reading: a device-to-host copy on an
  affinity-1 user stream carries a hardware wait on the step's sync object and sits at the head of the shared PDMA
  engine; every DMA behind it - ours, the eager recipes' command uploads - waits for the step, the step waits for
  us. On HPU the overlap scheduler copies results on the forward stream (no `copy_stream` fence) and the
  `publish_ready` D2H stream is CUDA-only, so the fenced job is not one of the scheduler's known ones. Under test:
  `--disable-overlap-schedule` on the sound server (no scheduler work issued while a step runs).
  **Result (05:40):** the first boot passed the whole sequence - warm, three unique 200-token decodes, two hits:
  6 requests, 1016 tokens, no stall, the second long decode's first ever clean run on the hosted path (12.5 s a
  200-token request, same rate as with overlap; the warm request crawled at 72 s). The second boot failed its very
  first decode step (layer 0, the copy missed the cap) - a race around the first steps remains. The serve script now
  passes `--disable-overlap-schedule` and the host server refuses to start without it. Under test: the bridge's own
  eager pipeline thread off (`PT_HPU_EAGER_PIPELINE_ENABLE=0`; not our `DSV41_EAGER_PIPELINE`), the last issuer of
  device work concurrent with a step - at the first steps it launches the 25 first-compiled tiny recipes the DFA
  shows queued on compute1.
  **06:30, the first-step failures were the protocol again, and the finding is a hardware fact.** The server's own
  error read "layer 0: the mailbox says 0 rows": the header copy had run before the kernel's stores while the copy of
  the sequence word, issued after it on the same stream, ran after them. Reordered to read the sequence word first,
  the oracle then failed with "the rows trailer shows sequence 0, not 1": the kernel stores the trailer *before* the
  sequence word (both scalar stores, a `cache_flush` between) and the DMA saw the later one first. So a TPC kernel's
  stores reach the host's DMA in no particular order - not across store types, not across `cache_flush` - and no
  marker a kernel writes last can vouch for what it wrote before. The ordering the hardware does promise is a
  kernel's completion before a dependent kernel starts. The doorbell is therefore rung by a second kernel
  (`deepseek_v41_host_ring_gaudi2`, input: the publish's token) and the publish no longer touches it; the server
  reads the mailbox after the doorbell with landed copies and checks the sequence word and the trailer as assertions.
  The bridge-pipeline A/B (`PT_HPU_EAGER_PIPELINE_ENABLE=0`) changed nothing and is withdrawn.
  **07:20, even that is not enough.** With the doorbell rung by the dependent kernel, the oracle still read the
  trailer as 0 and - a diagnostic re-read - as the right sequence **20 ms later**; ending the publish kernel with a
  `cache_flush()` after its last scalar stores changed nothing (3 of 3). A TPC kernel's stores reach the host's DMA
  with delays of milliseconds, past the kernel's completion and a dependent kernel's run. Nothing on the device side
  orders them for a host reader, so the host verifies content: the publish kernel writes each row's 64 lane sums
  (int32 wrap) plus the sequence number after the rows (`[164800 + 64r + l]`) and a header checksum (the sum of ids,
  weight bits, the row count and the sequence, `[65]`); the server copies header, rows and sums again until they
  match their checksums for the sequence the doorbell announced - the previous step's data never can. Mailbox
  168896 words. **Oracle: exact, 1.66-1.70 ms an answer, 5 of 5 (a sixth, run concurrently on the same card, hit
  the wait cap with the server alive).**
  **08:10, the reliability blocker is closed (commit 74d3178a25):** two boots of the probe chain - warm, three
  unique 200-token decodes, two prefix hits each - 12 of 12 requests, 2032 tokens, no stall, no card death, the
  request that killed six cards (the second long decode) passing three boots in a row. Open and separate: the first
  request after a boot crawls (16 tokens in 66-72 s, ~4 s a token; later requests 12-13 s a 200-token request), and
  overlap scheduling is off on this path, so the host's between-step work is exposed.
  **Measured on the sound server (08:30, mixed precision 160/80, top-5, every miss hosted, one card, card 1):**

  | | |
  | --- | --- |
  | gate | passes, worst drop 1.68 (sky-colour), no breach |
  | perplexity vs 4-bit exact | **x1.117** (prose 1.32, code 1.04, dialogue 1.22), top-1 88.1% |
  | greedy texts | Roman coherent (rep 0.12), transformer rep 0.22, story 0.00, France "Paris." - no loop; identical on two passes |
  | decode | **40.6 / 41.7 ms a token (24.6 / 24.0 tok/s)**, 200 tokens, no stall |

  The 3-4 ms over the 37.4 ms overlap row is the host's between-step work, now exposed. That work can come back
  under the step only through copies that cannot deadlock it: not on the forward stream behind the running step.
  **09:00, where the exposed time goes** (py-spy on the scheduler, 15 s of a 600-token decode, 242 samples): 62%
  waiting on the result read (device-bound, as expected), **~14% in the compiled program's launch path**
  (`recipe_compiler.__call__` 9.5%, `compile_wrapper` 4.5% - about 5 ms a step), 3% `resident_ids` (the status
  publisher's device read, every step in the scratch profile). Overlap used to hide the launch path.
  **Safe overlap, under test:** `step_swa_slots` was already double-buffered (`flip_step_swa_slots`), so the
  hazard is only *which stream* a copy sits on. (1) The attention backend writes the step's arguments on a stream
  of their own and the forward stream waits for it - a compute-side wait, no DMA job carries a device wait;
  (2) `GenerationBatchResult.copy_to_cpu` on HPU only records `copy_done` (the step's end) and `wait_host_copy`
  waits for it on the host, then copies on a copy stream with nothing pending; (3) the status publisher drains the
  stream before any device read. The serve script's flag and the host server's refusal are gone; the invariant is
  by construction.
  **Result (10:00):** reliable (two boots, 12 of 12 requests, no stall; the first request after a boot no longer
  crawls: 9.7 / 8.7 s for 16 tokens), quality unchanged (ppl x1.117, texts sound), **but 49.1-49.7 ms a token** -
  slower than no overlap. The bridge orders a cross-stream copy of a tensor behind the producing stream's *latest*
  work, so the copy-stream read of step N-1's tokens waits out step N: correct, and the host blocks right after
  each launch. A bridge copy therefore cannot read results under overlap at all. **Native reader, under test:**
  `DeviceReader` (mailbox.rs) reads the token ids from their fixed address through the exchange's own landed-copy
  path - no bridge stream, no device-side wait - after the host-side wait on the step's event; installed by the
  host exchange (`set_hpu_result_reader`) and carries every result tensor (token ids, logprobs, auxiliary outputs;
  host tensors pass through, sub-word tensors are read through their enclosing words).
  **Result (10:50):** reliable (two boots, 12 of 12, one of them with a stray second client hammering the server),
  quality unchanged (ppl x1.125), **46.5-46.7 ms a token**: still slower than no overlap. py-spy: 33% of the
  scheduler's time in the decode path's `next_token_ids.tolist()` - the decode result processor has its own
  `copy_done` wait wrapped in profiling that the first edit missed, so decode still read the device tensor through
  the bridge, ordered behind the next step (~15 ms a token); 17% in `Event.record` after the launch. The decode path
  now waits through `wait_host_copy` like the others.
  **Result (11:30): 47.6 / 47.9 ms a token - unchanged.** Under overlap the step period is ~47 ms against 40.6
  without, whichever way the results are read: the bridge's launch and event work with two steps in flight costs
  more than the host work it hides. Conclusion: on this bridge, overlap scheduling does not pay for the one-card
  hosted path. The serve script passes `--disable-overlap-schedule` again as a *measured* choice; the safe-copy
  machinery stays (deferred host-waited result copies, the native reader, the arguments' own stream, the drained
  publisher) because it is correct on both paths and is what any future overlap needs. Sound one-card decode stays
  at **40.6-41.7 ms a token**; the next lever is the device step itself - the exchange's share of each layer and
  the two-bit expert kernels - not the host.
  **Boot-to-boot nondeterminism (11:50):** across the day's boots of the same frozen windows, perplexity read
  1.117, 1.125, 1.123, 1.119 and the greedy Roman text changed wording ("the fall of the last Caesar" / "the fall of
  the Western Empire"), while two passes within one boot are byte-identical. The gate's `sky-colour` probe moved
  -3.25 / -4.02 with it (a breach at the 2.0 threshold on two boots). Suspect: the host lane's reduction order
  across its threads. The measurement band is therefore about +-0.005 in the perplexity ratio and one marginal gate
  probe; a per-boot gate verdict is not a regression signal on its own.
  **The arguments' own stream (12:10):** with overlap off, the tree that wrote the step's arguments on a stream of
  their own measured 45.8 / 46.0 ms a token and the gate's `sky-colour` at -4.02 on both of its boots; with the
  copies back on the forward stream, 43.8 / 43.9 ms and -3.30 - the `torch.hpu.stream` switches and the
  `wait_stream` cost ~2 ms a token, and the ordering they promise is not to be trusted. Removed; under no-overlap
  the forward stream is idle when the arguments are written, so nothing is queued behind a step. Committed tree
  (overlap off, machinery for a safe overlap kept): gate passes (worst 1.74), ppl x1.112 (top-1 86.9%), texts
  sound, **43.8-43.9 ms a token** on this boot (the day's no-overlap boots span 40.6-43.9; the generated text's
  routing sets each boot's host time).
  **DSpark on the sound build (12:50, 2-bit x120 held, top-5, every miss hosted, overlap off):** gate passes,
  ppl **x1.108** (top-1 88.7%), texts: Roman repeats a sentence (rep 0.56), the rest clean; accept length 1.65-3.6
  on the gate's probes and the perplexity passages, ~3.9 on the story; **40.4-41.7 ms a token** with a round of
  156-165 ms (the chunk gap) - level with plain decode once more. The round's ~85 ms of non-compute (program
  entry x2 ~26 ms, verify prelude ~21 ms, accept 3.5, commit 2.4, n-gram/publish 3.5) is the whole distance to the
  goal: at ~3.9 accepted, a round of <= 120 ms is <= 31 ms a token, and that needs about 45 ms of host overhead
  taken out of the round - a native launch of the draft and verify programs and a slimmer verify prelude. This is
  the one path to 30 tok/s on one card with sound output; the plain step cannot get there (card-only 31-33 ms plus
  the exchange).
  **The round itemised on the sound build (13:10, barrier timings in the worker, wall-clock in verify):**

  | phase | ms | of which host |
  | --- | --- | --- |
  | draft | 23-28 | forward call 17-21 (entry + head + sampler), glue 0.7 |
  | verify | 121-136 | prelude 4-9 (`candidate_request_length_bound` + `prepare_for_verify`), forward-call entry 15-20 before the device runs, device ~68 for 6 rows, ragged-window build + eager scatters/logit ops ~25-30 |
  | accept | 3.3-4.1 | |
  | n-gram + commit hidden | 4.5-5 | |
  | round | 157-165 | decode 39.3-41.7 ms a token at ~3.9 accepted |

  The ~85 ms of non-device time is therefore: compiled-program entry x2 (~30), the verify window build and
  post-scatters outside the program (~27), the prelude (~7), accept + commit (~8). A <= 120 ms round needs the first
  two gone: a native launch of the draft and verify programs (the entry), and the window build and scatters folded
  into the verify program. That is the next engineering item; it is kernel/launch work, not tuning.

### The decode engine in Rust, step 1: the bridge's recipe launched again with one synLaunch (2026-11-09)

The entry cost is the bridge's per-call walk over the program's inputs (`recipe_compiler.__call__` ->
`graph_launch` -> `GraphExecsGroup::launch`: IValue conversion of every input, backend-tensor wrapping, a hash over
every storage offset, base-size fixes; `GraphExec::LaunchRecipe` on the lowering thread), then `synLaunch` with the
same bindings as last time - the step's tensors live at fixed addresses. The engine skips all of it:

- **Bridge:** a launch recorder in `synapse_helpers::graph::launch` (vendored `3rdparty/gaudi-pytorch-bridge`,
  installed; the previous library is kept as `libhabana_pytorch_backend.pre-recorder.so`). Armed by a recipe-name
  pattern through a C ABI (`hpu_launch_recorder_*`), it copies the next matching launch - the recipe handle, the
  workspace size, every tensor's name, id, type and address. One relaxed load a launch while disarmed.
- **Rust:** `replay.rs` / `_native_moe.RecipeReplay` reaches the recorder by `dlsym` on the loaded backend, owns the
  binding list and its own workspace and stream, re-points bindings at fixed buffers (`set_address`), and launches
  with one `synLaunch`.
- **Probe** (`tests/test_recipe_replay.py`, ~1 min): a compiled program over 1400 inputs (the step binds 1463).
  The replay's output equals the bridge's bit for bit for new inputs written in place (3 trials). Per call:
  **bridge 3.39 ms, replay 0.345 ms** (339 us of it is `synLaunch` patching 1402 addresses). On the real step the
  bridge entry is 15-20 ms a call, twice a DSpark round.

**The bridge, Synapse and HCL are vendored** (`3rdparty/`, edited in place; the patch bundle is gone) and the bridge is
built from that tree by `devtools/hpu/build_bridge.sh`, offline against its vendored CMake dependencies. Installed and
checked: both device tests pass (replay bit-exact, 3.64 -> 0.340 ms a call; host wait exact), and a full server
measurement matches the previous build - gate passes, ppl x1.123, texts as before, 41.9 ms a token.

### The decode engine in Rust, step 2: the one-card step launched from Rust - 29.7-30.1 ms a token (2026-11-09)

**Recorded in the server** (calls 200 and 201): the whole decode step is **one recipe launch** of 1463 bindings, and
the Python call (Dynamo guards + the bridge's walk) costs 5.8-7.3 ms of host time.

**`dsv4/step_replay.py`** wraps the graph function inside Dynamo's transformed step code (`__compiled_fn_N` in the
step module's globals), not the step itself: Dynamo still runs its guards, recompiles and the step's Python side
effects (the transformed code stores attributes around the graph call - replacing the whole call would skip them;
the first design did and refused itself, fail-closed). A wrapper records two calls through the launch recorder, maps
every binding to the graph input or output at its address, then launches the recipe from Rust: per call, a graph
input that is a different tensor object than last call is re-pointed (a live tensor's storage does not move; equal
addresses in two recorded calls proved nothing - a fresh tensor landed where the last one was, and the replay read
stale memory: empty texts), outputs land in held tensors and are returned as clones. The launch goes on the
**bridge's own stream** after draining its pipeline (`hpu_join_pipeline`), and uses the **bridge's workspace**,
asked for at each launch (a second workspace of the step's size ran the card out of memory). The wrapper is
`torch.compiler.disable`d: called from Dynamo's code with the frame hook live, Dynamo otherwise compiled its frames
and the process segfaulted in Synapse's eager compiler. One rank only (a multi-card step's collectives are launches
of their own).

**Measured** (one card, mixed precision 160/80, top-5, every miss hosted, overlap off; the same build through the
bridge: 41.9-42.6 ms):

| | |
| --- | --- |
| gate | passes |
| perplexity vs 4-bit exact | x1.123 (top-1 87.7%) - prefill, unchanged path |
| greedy texts | identical, word for word, to the bridge path on this build (Roman, transformer, story, France) |
| **decode** | **30.1 / 29.7 ms a token (33.2 / 33.7 tok/s)** |

The first sound single-card result over 30 tok/s. The host's ~12 ms a token was the bridge's per-call entry.
Reliability: the probe chain twice (one run on a long-lived replay, one on a fresh boot), 12 of 12 requests, no stall.

**Re-checked** on two fresh boots. The step binds 1439 of 1477 graph inputs by address. The replay now refuses a new
tensor at one of the other 38 graph inputs, since nothing could re-point it. None arrived: they are the same objects
every step.
- **Boot 2** measured ppl x1.128 (top-1 87.0%), greedy texts identical between two passes (Roman, transformer, story,
  France), and decode **29.0 / 28.6 ms a token (34.5 / 35.0 tok/s)**.
- **Boot 1 died in the perplexity prefill** with "workspace Allocation of size 325689856 failed" from the bridge's
  own launch thread.

**The workspace placement, found and fixed** in the vendored bridge. Temporary trace lines in `device.cpp` and
`graph.cpp` logged each workspace resize with the pool's bytes in use; they have since been removed.
- **The mechanism.** The bridge's workspace is the memory pool's top chunk. It grows only into a free chunk directly
  beneath it (`extend_high_memory_allocation`).
- **Failing boots.** A load-time recipe grew the workspace to 283 MB. This happened at a point in the load that
  varies (16.8 GB in use on one boot, 71 GB on another). The weights placed afterwards sat right under it.
  - The prefill with input logprobs then needed 325 MB, at 87.8 of 99.6 GB in use, and could not grow. The 325 MB is
    the prefill's need, not the decode step's: the step's workspace stays inside the 283 MB.
- **Passing boots.** The workspace grew 4 -> 33 -> 325 -> 423 -> 449 MB, each step finding the chunk beneath it free.
- **The replay is not the cause.** It holds 0.0 MB between calls (logged at bind) and allocates no workspace of its
  own. Bridge-path boots happened to pass (2 of 2). Replay boots on the old 4 MB start failed 3 of 5.
- **The fix.** The bridge now places the workspace at 512 MB, above the measured 449 MB peak, at device init and
  before anything else. It never grows afterwards (trace: one resize, 0 -> 512 MB). It costs ~0.24 GB of KV (11.12 ->
  10.88 GB available).

**On the fix**: 4 of 4 replay boots passed. Perplexity x1.126-1.130 (top-1 86.5-87.5%), greedy texts deterministic
within a boot, decode **30.9-32.2 ms a token (31.1-32.4 tok/s)**.

**The ~2 ms was boot-to-boot spread, not the workspace.** Later 512 MB boots decoded at 29.1-29.2 ms. In an A/B by
commit, the previous replay code ran at 31.3-31.9 ms in the same session and the new one at 31.1-31.2 ms. One card
decodes at **29-32 ms a token** depending on the boot. The greedy texts also come in two boot-dependent sets, whatever
the code:
- set A: "Caesar's reign in 27 BC", "Kai", "The capital of France is Paris.";
- set B: "is a fascinating one", "Jack", "Paris.\nTheThe Eiffel Tower".

### The decode engine in Rust, step 3: DSpark's verify launched from Rust - 38.4-38.9 ms a token, was 42.4-42.9 (2026-11-09)

**`step_replay.replay_backend`** replaces the patching of Dynamo's `__compiled_fn_N` globals. It is a `torch.compile`
backend: `hpu_backend` compiles each graph, and a `GraphReplay` wraps the result wherever Dynamo places the graph.
Earlier, the draft's graphs sat in frames the global scan never looked at, and were skipped without a word.
- **Several launches.** A graph replays as an ordered sequence of launches. An intermediate buffer passed between two
  launches is refused, since the bridge allocates it per call.
- **Graphs that launch nothing** (views and metadata between graph breaks) stay plain calls, logged once.
- **View outputs** are recognised at the start of their storage, where the bridge binds them.
- **`tests/test_replay_backend.py`** runs on a card: a program with a graph break, a new input tensor each call, an
  in-place state and a strided view output equals plain `hpu_backend`, bit for bit, over 12 calls.

**Per program on one card:**
- **Step (decode and verify) - replayed.** The verify window is its own graph: 1553 bindings, all 1475 inputs bound
  by address.
- **Draft - through the bridge.** Dynamo splits it at graph breaks into ~16 small graphs. Half launch nothing, and one
  changes recipe ids call to call. A replay would save little; the draft needs to become one graph first.
- **Commit - through the bridge.** Its graph is six launches (its ring writes), and the whole commit is ~2.4 ms a round.

**Measured** (DSpark, 120 held two-bit, `~/src/ab/dspark-q2-timing.env`; the verify window through the bridge in the
same session in brackets):

| | |
| --- | --- |
| decode | **38.4-38.9 ms a token (25.7-26.0 tok/s)** (42.4-42.9) |
| round (median chunk gap) | 149-151 ms (163-165) |
| accepted a round | 3.4-3.5 (3.7-4.0) |
| perplexity | x1.109 (x1.100) |
| greedy texts | Roman, story and France identical to the bridge boot; the transformer text diverges mid-sentence |

The step saves ~14 ms a round, the bridge's entry for one call. DSpark is still slower than plain decode (29-32 ms)
at ~3.5 accepted. What remains in the round: the draft (~16 graphs and their Python), the verify prelude (~20 ms) and
the card's own work.

  The draft's 25-28 ms splits as 19.2-19.9 ms in the draft's `model_runner.forward` (its attention metadata, the
  3-stage program's entry, the head and sampler) and ~6 ms of proposer sampling/confidence around it, 0.7 ms of glue
  after. What is left of the round's non-compute is the two programs' entry (~13 ms each: Dynamo guards ~3, recipe
  launch ~10) and the verify's ~20 ms host prelude (`prepare_for_verify`: the ForwardBatch and the slot publish).

  **Open:** two boots today ended in a Synapse device critical error ("Compute or dma timeout") at a decode request
  (plain decode with 6 hosted misses at 19:12 on card 0; DSpark at 20:40 on card 1), both with the in-graph host wait
  active. Then, with the compiled commit: every boot that ran it without the timing patch died in the first rounds
  (4 of 4, whatever the first prompt), and both boots with the patch's `torch.hpu.synchronize()` between phases
  survived - the compiled commit's ring write races something the barrier orders. A barrier right after the compiled
  call is the measured workaround below; the 19:12 plain-decode timeout is still unexplained.

  The commit's cost was the eager loop over the three stages (norm, RoPE twice - one of them dead code for a probe
  print - pack, store: ~60-90 launches); as a program it is 2.4 ms. A prefill's write (the prompt's rows, only the
  ring's tail kept) stays on the eager loop (`_COMMIT_PROGRAM_MAX_ROWS`).

  DSpark's speed here is the acceptance rate, and that moves with the window set (120 held: ~5 a round, 36-37 ms; 140
  held: ~3.9, 45 ms) more than with the hosted misses; the greedy texts of every two-bit set loop on one or two of the
  four prompts. **One card does not reach 30 ms with meaningful output by any of these routes.** The sound one-card
  configuration is two-bit x160, top-5, every miss hosted: 43-45 ms, perplexity x1.13, texts mostly coherent.

  The cost is the ~12% of routing mass that is not computed, not how its slot is filled. Strata (`~/src/Strata`,
  `src/dsv41`) never drops an unheld expert: misses go to its CPU lane or over PCIe; its lossy levers are top-5 (KL 0.03)
  and a verify-window tail skip (rank 7+, KL 0.005); its 2-bit sets are ISTA-DASLab's calibrated quants (2.25 bpw +7.3%,
  2.00 bpw +15.5%); `--dspark-conf` cuts the verified window by the drafts' confidence (ids unchanged). Its full model on
  one R9700 is 12-18 tok/s; the 40 tok/s report is a 4090 48 GB with DSpark on. At 30+ tok/s on one card the
  output is therefore x1.7-1.9 perplexity with short prompts looping, whichever rule; the sound frontier is the hosted
  heaviest miss at 43 ms (x1.18).
- **The host is not the bound.** py-spy of the scheduler during decode (the 43 ms setting): 64% of the host's samples in
  `_mass_dropped_fraction` (a `float()` of two device scalars at every status publish, `DSV41_STATUS_EVERY=1`), 27% in
  the result wait, 5% in the forward. Publishing every 1000 steps instead: 42.3 against 42.2 ms a token - the host
  waits there while the card works, so the sync was masked, not costly. The read is a pinned snapshot now (hygiene).
  The step is device-bound: ~17 ms of card work for the forward, the in-graph waits for the host lane (~0.3 ms a
  layer) and the ~6 ms exchange. Strata/Maya/Avalon run this model's window as one captured CUDA graph with fused
  expert kernels and keep their misses on a CPU lane; what they have that this card does not is per-kernel latency,
  not a routing trick (read again on 2026-11-08: lookahead/PREGATE next-layer guesses are prefetch-only, +0-5%).
  A device critical error (card 0, "Compute or dma timeout") ended the A/B's second rate run.
- **Where it stands (2026-11-09 00:30):** sound one-card decode is **45 ms a token** (mixed precision, every miss
  hosted, x1.12); DSpark does not pay on weights good enough not to loop (acceptance 2-3 a round at a 170 ms round);
  the 30 tok/s rows were speed bought with degenerate text. Before more speed: the host-wait timeouts.
- **Next** (`REFERENCE_ENGINES_STUDY.md`, 2026-11-09): the community runs this model at 60-89 tok/s on one 85-96 GB
  card with ~250 GB of RAM (Maya, half the experts resident, DSpark at ~68% acceptance, a round in ~50 ms). Our round
  is 175-200 ms of which ~85 is program entry, prelude, eager commit and draft glue: the first sound 30 ms on this card
  is that overhead, then grouping the verify's experts by distinct expert, then the step's 17 ms of device time, then a
  calibrated refit for the text.

## 7. Next, in order

1. **The warm step (0.22 s).**
   - The step program now breaks only at the 40 routed-expert blocks (`TORCH_LOGS=graph_breaks`). Each still takes one host read of the ids and a few eager ops.
   - Per-step overhead outside the forward: the status publish when `DSV41_STATUS_EVERY=1`, and the HiCache polling.
   - Beyond that comes a per-layer launch chain with Synapse external events: the Gaudi form of Avalon's hosted MoE block.
2. **Fewer page-ins.**
   - A bigger pool: ~60-70 GB is ~75-88 slots a layer, and it needs the KV and the prefill workspace to shrink.
   - A ranked seed at boot.
   - A protected hot set, with misses going to a small ring.
   - Tail skip: drop only a lowest-rank miss, judged by the gate.
3. **Cheaper page-ins.** 12 ms against ~1 ms at the link: a prepared, pinned copy of the planes, so no transform at page-in, and a faster host-to-card path.
4. **A CPU lane on the Xeon.** It computes missed experts from RAM instead of paging them, as Avalon and Maya do. Our host's 8-channel memory is several times theirs.
5. **DSpark speculation with the checkpoint's own draft head.** Log 650 lists three obstacles; Avalon measures ~1.5x from two drafts.

References for the CPU-lane design: `~/src/Avalon` (`ggml/src/ggml-cuda/moe-cache.cu`: the hosted MoE block, the dispatcher's cost model, LFU admission, tail skip) and `~/src/project-maya` (the CPU and PCIe lanes, recent slots).

### Where one card's decode token goes, measured (2026-11-10)

The Rust replay now times each launch on the device: events either side, read back at the next launch. It logs this
per graph every 500 calls (`replay timing`). One card, plain decode, `dsv41-1017-resident`:

| | per token |
| --- | --- |
| wall (decode rate, 300-420 tokens) | 31.4-31.5 ms |
| **device step**, context < ~500 | **23.0-23.2 ms** (the in-graph host-lane waits included) |
| device step, context ~500-1000 (the next search bucket) | 25.7 ms |
| host lane, overlapped with the card | 0.48 ms an answer x 40 layers = ~19 ms (0.42 of it computing) |
| **host time the device waits through** | **~8.5 ms** |

**Host activity in steady decode**, py-spy on the scheduler at 100 Hz inside one bucket. The figures are shares of
active (non-idle) samples:

| | |
| --- | --- |
| `UnifiedRadixCache.check_hicache_events` / `_sync_hicache_ready_counts` (polled every step) | 25% |
| card status publish (`ExpertPageStore.stats`, every step) | 8% |
| `publish_load_snapshot`, load inquiry | 10% |
| request ingest, batch selection, stage metrics wrappers | ~20% |
| the forward itself (Dynamo guards + the replay launch) | ~7% |

The model path is not where the host time goes; the scheduler's per-step bookkeeping is. With today's kernels and
expert placement, the limit is the device step: ~23 ms short context (~43 tok/s).

**Recompiles stall long decodes.** The decode step's CSA2 search length is bucketed, and each new bucket is a new
Dynamo graph. On one card, compiling one took ~60 s with the request stalled. A 1200-token decode averaged 128.8 ms
a token over two new buckets. The profile skips warmup (`DSV41_SKIP_WARMUP=1`), so no bucket is compiled before use.

**Folding the decode buckets into one graph costs device time** (one card, the replay's device timing):

| decode search length | device step | wall a token | graphs |
| --- | --- | --- | --- |
| bucket 512 (default, context < ~500) | 23.0 ms | 31.5 ms | one per bucket, ~60 s each on first use |
| bucket 1024 (default) | 25.7 ms | | |
| floor 2048 (one decoded-path graph to 2560 tokens) | 27.3-29.0 ms | 37.8-38.2 ms | 1, no stall over 1200 tokens |
| floor 8192 (always the packed path) | 35.0-44.2 ms | 45.6-51.1 ms | 1 |

The buckets stay. Fixing the stalls means compiling them before use, not collapsing them.

**The host gap does not sit in one place.** The scheduler's phase clocks (`SGLANG_HPU_STEP_PROFILE=1`, which syncs, so
the wall inflates to 40.7-43.2 ms) give, per decode step:
- receive 0.15 ms;
- batch selection ~1.0 ms (the hicache event round included);
- dispatch ~8.2 ms (the forward's host prelude: slots, visible length, engram rows, Dynamo guards, the launch);
- drain 27.4 ms;
- result processing 3.6-6.0 ms (device-to-host copy 0.4, per-request loop 1.8, stream 0.25).

The card status publish drained the stream (`ExpertPageStore.stats`) every 8 steps, and every step queried the
device's memory before deciding whether to publish. It now publishes at most once a second, gathering its inputs
only on a step that publishes (`ExpertCacheRuntime.due`/`publish`). The host gap (wall - device) was 9.2 ms against
8.5 before. That is within the boot-to-boot noise: the device step itself varies 23-27 ms across boots, with routing.

**All of the step's 1477 inputs are the same tensor every call** (0.0 MB of per-call inputs at bind). Each token
writes new values into fixed working tensors and launches. The remaining ~8.5 ms is the Python around that write:
- the scheduler's selection and result handling;
- the attention backend's per-step publishes (`decode_slots`, visible length, slots);
- the engram rows;
- Dynamo's guards.

A native decode loop - token wait, engram hash, slot, the small host-to-device packets, launch - is what removes it.

### One card's host gap and the exchange, taken apart (2026-11-10)

The replay's timing line now also reports, per graph:
- the back-to-back step time (calls under 200 ms apart, so idle time between requests is left out);
- the replay's own host time;
- Dynamo's host time before the graph call and after it (`program_entered` / `program_returned` around the step program).

Exact routing, plain decode, one card:

| | per step |
| --- | --- |
| device step | 26.1-26.9 ms |
| back to back | 34.4-35.8 ms |
| Dynamo before the graph (the transformed code gathering ~1477 inputs, ~480 temporaries) | 3.0-3.5 ms |
| the replay (re-point checks, launch, output clones) | 1.0-1.2 ms |
| Dynamo after the graph | 0.2 ms |
| result on the host, from the launch | 26.6 ms: the device step, no notification delay |

**Measured without gain, each reverted** (host gap = back to back - device, ~8.5-9 ms throughout):
- **A `guard_filter_fn` that dropped ~10000 of the step's 16003 guards.** It removed the structural guards and the
  parameter tensor guards. Guards are not the 3 ms.
- **`inline_inbuilt_nn_modules=False` for the step.** Graph inputs fell from 1477 to 446, the wall stayed within
  noise, and a second graph compiled.
- **The host server polling its doorbells only while a forward runs** (armed per forward, 1 ms otherwise). Arming
  changed nothing, so contention from the polling was not the cause.
- **The lane reading 2 MB-page copies of every expert** instead of the checkpoint's 4 KB page-cache mapping. The copy
  is 289 GB, done in the background at boot. It is 0.132 against 0.162 ms an expert in `examples/lane_bench`, but
  in serving the lane is not the critical path: 0.83 misses an answer, 0.26 ms an answer of which 0.20 in the lane.
- **A Dynamo bypass was not built.** After the graph, the transformed code updates the forward context, the
  attention state's cursor (with this step's slot state) and a per-layer `main_completion` dict of graph outputs 4-7.
  Reproducing that by hand would drift from the model code.

**The exchange's cost is fixed, per layer.** With misses re-selected onto the held experts (no exchange), the device
step is 19.8 ms and the wall 24.5 ms (40.8 tok/s), against 26.6 ms and ~35 ms exact. That is ~0.17 ms a layer on the
device for publish, ring and wait, regardless of the lane's speed. The host gap also falls by ~4 ms without the
server.
- **Fewer host misses a row (inexact) fails on quality.** At 2: gate breach (two-plus-two drops 2.49), France text
  " $31,000$.", 32.4 ms back to back. At 1: gate passes, ppl x1.161, but the transformer text comes back empty;
  30.1 ms back to back.
- **Long prompts are their own problem.** Warming the decode buckets with long prompts: the 860-token eager prefill
  took ~55 s, and a ~1600-token one ran past the scheduler's 300 s watchdog.

### A layer the card holds whole publishes nothing (2026-11-10)

**48% of the host server's answers were for layers whose routed experts the card held, every one.** The device
waited a round trip for zeros. This was measured over the full suite by a new server counter (`zero_miss_answers`,
`host_wait_zero_miss_share` in the card status).

**The change:**
- **The publish kernel takes the layer's placement table** and looks each routed id up. With nothing missing it
  writes nothing and returns token 0.
- **The ring then rings 0,** which the server treats as nothing to answer.
- **The wait kernel passes the card's rows through for target 0,** with no spin.
- **The mailbox keeps the last answered publish.** Its checksums are for its own sequence, so no later sequence can
  be read from stale data.

`tests/test_host_wait.py` interleaves tiles with misses and tiles held whole. A held tile equals the card's rows bit for
bit, and tiles with misses equal card + lane, 0 difference.

**Doing it in graph ops cost more than it saved.** Three small ops a layer to compute "missing" made the device step
28.4 ms, against 26.05 ms with every tile published on the same libraries.

**Measured** (one card, exact routing, full suite, the same rebuilt libraries):

| | device step | back to back | decode | host answers |
| --- | --- | --- | --- | --- |
| every tile published | 26.05 ms | 35.00 ms | 35.4-36.0 ms | ~38500 |
| held tiles skipped | 25.75 ms | 34.84 ms | 35.3-35.4 ms | 20772 |

Perplexity x1.115 and the greedy texts are identical. The saving is small: the device's waiting sits on the layers
with misses, now 5.4 misses an answer at 0.92 ms (0.83 in the lane).

**The lane reading 2 MB-page copies, measured again on that miss-heavy suite, is slower:** 0.99 ms an answer (0.91 in
the lane) at 5.45 misses, device 26.1 ms. Only 219 of 289 GB came on huge pages; the lane stays on the checkpoint's
mapping.

**The pt2 ops now build against the vendored bridge** (`csrc/hpu/deepseek_v4/pytorch/setup.py`):
- its dependencies come from `3rdparty/gaudi-pytorch-bridge-deps`;
- `gc_interface.h` comes from `/usr/lib/habanatools/include`.

The deployed native libraries were rebuilt from this tree, and the previous ones were kept in
`/data/dsv41-1017/native/lib-backup-20261110`.

### Correction: the replay's timing events cost ~7 ms a token (2026-11-10)

Since 1d272094e7 the Rust replay recorded two Synapse timing events around every launch. On one card that alone made
the decode 34.5-35.4 ms a token. The same suite and build without them: 27.6-27.7 ms. Every absolute number in the
sections above from 1d272094e7 on carries it:
- the 34.4-35.8 ms "back to back";
- the 25.7-26.9 ms device steps;
- the ~8.5-9 ms "host gap".

The A/B verdicts stand, because both sides paid it. The replay now times one launch in 256 (`replay.rs`,
`TIMED_EVERY`), and the report averages over the timed launches.

**One card, exact routing, plain decode, the measurement suite: 27.4-27.5 ms a token (36.4-36.5 tok/s)**, device
step 24.85 ms (sampled), ppl x1.125.

The greedy texts vary from boot to boot: Roman / transformer / story / France come in a few sets, each stable within a
boot. Expert windows that follow the recorded routing demand would explain it, since held experts are two-bit and
the host's misses exact four-bit. That is not established.

**The guard filter, measured again without the timing-event tax and with the Dynamo metric:**
- It keeps 5812 of the step's 16003 guards. Dropped: the structural guards (no instance method override, no module
  hooks, types, input aliasing) and the tensor guards on parameters. Kept: everything that chooses a graph.
- Dynamo's host time before the graph falls from 3.18-3.28 to 2.35 ms.
- Decode is 26.7-27.2 ms a token (36.7-37.4 tok/s), against 27.4-27.9. Perplexity and texts are identical.
- It is now on for the one-card step (`capture._program_options`, `step_replay.program_guard_filter`).
- **Passing the exchange tensors as two blocks sliced in-graph** (1319 graph inputs instead of 1477) changed neither
  the Dynamo time (3.28 ms) nor the decode. Reverted.

**Measured without gain on top of the guard filter (each reverted or not adopted):**
- **`inline_inbuilt_nn_modules=False` for the step:** 446 graph inputs, two graphs compiled, decode 27.7-27.9 ms.
- **The publish placed before the card's own experts:** 26.8-27.1 ms, device 24.77 ms. The graph compiler schedules
  it the same either way.
- **A 72 GB expert budget** (90 slots, 180 two-bit experts a layer; `--mem-fraction-static` must rise to 0.955, at
  0.93 the KV configurator refuses the boot):
  - misses fell 45% (4.5 an answer, 13869 answers in the suite against 20772) and perplexity improved to x1.104;
  - decode stayed at 27.0-27.2 ms, device 24.50 ms;
  - only 3.44 GB of HBM was left free, and the France text loops harder.
  - The profile keeps 64 GB.

One card's exact plain decode stands at **26.7-27.2 ms a token (36.7-37.4 tok/s)**.

### The four-bit windows were drifting, and with them the output (2026-11-10)

**The gate breached on the current tree:** two-plus-two dropped 4.44 nats. The pre-skip code with the backed-up
libraries gave bit-identical gate and perplexity values with the same `demand.json`, so the cause was not code but the
windows.
- **The four-bit layers' windows moved every boot.** The two-bit windows are frozen (`windows-q2-<slots>.json`), but
  the eight four-bit layers (0-3, 36-39) took the live ranking of `demand.json`.
- **The host server rewrote `demand.json` during every run.** The rank cache shows those layers' windows changing on
  nearly every boot since 11-08: layer 0, 18 windows; layer 39, 22. The greedy texts came in boot-dependent "sets"
  and perplexity wandered x1.115-1.125.
- **Since the held-tile skip the server's counts are also biased.** A layer the card holds whole publishes nothing,
  so the held experts' routings go uncounted.

**The fix:**
- The four-bit windows are frozen too: a `four_bit` section in `windows-q2-<slots>.json`. `expert_q2` records it at
  conversion. The boot reads it and fails closed without it.
- The server no longer records demand.
- The windows recorded now are the snapshot each four-bit layer held on 11-09 at 11:30, recovered from the rank
  cache's converted planes. That is the day the replay's gate passed.

**Measured:** the gate passes (worst drop 1.735), perplexity is x1.117 (top-1 87.6%), the Roman, story and France
texts are sound, and decode is **26.7-26.8 ms a token (37.3-37.5 tok/s)**.

### One card's prefill: the C1 operator for every tile it accepts (2026-11-10)

On one card a prompt took ~0.26 s a token to prefill: 600 tokens in 155-165 s, a ~1600-token one past the scheduler's
300 s watchdog. That is linear, not compilation: the same shape twice cost the same.
- **The host lane is not the cost.** The host server's answers took 3.4 s of a 300-token prefill's 76.6 s.
- **The cost is the card's own tile program.** Timed with a sync around each part, the N256 token-major operator on a
  16-row tile took ~187 ms (`_N256_TILE_TOKENS = 16`). It decodes the weights of every expert the tile touches.
- **32-row tiles halve it** (600 tokens in 79 s, perplexity x1.125). 64-row tiles crash the server in prefill.
- **The C1 operator, which decode uses, takes 1-64 rows** and accumulates the weights it is given. Measured on the
  frozen windows:

| prefill tile operator | 300 tokens | 600 tokens | gate | perplexity |
| --- | --- | --- | --- | --- |
| N256 token-major, 16 rows | 76.4 s | 157.7 s | passes | x1.117 |
| N256 token-major, 32 rows | 40.1 s | 79.2 s | passes | x1.125 |
| **C1, up to 64 rows** | **13.0 s** | **27.7 s** | passes (worst drop 1.40) | **x1.112** |

Every tile of up to 64 rows now takes C1 (`moe._C1_MAX_ROWS`). That still covers the native router's rows, whose
routed scale only C1 accumulates right. Prefill and decode now share one operator.

### The lane's weight reads, out of the scheduler's cache (2026-11-10)

With every layer's exchange skipped (timing only), Dynamo's host time before the graph fell from ~2.4 to 0.85 ms with
nothing else changed. The lane streams ~100 MB of expert weights a token through the shared L3, which evicts the
scheduler's working set between steps; spinning workers were not it (a 2 ms spin window: 28.2-29.2 ms a token,
reverted). The lane's AVX-512 kernel now prefetches its packed weights non-temporally, 1 KB ahead (`mxfp4.rs`,
`NTA_AHEAD`). The protocol oracle is unchanged (0 difference).

Measured interleaved, the same session, three decode rates each:

| lane reads | decode | back to back | Dynamo before the graph |
| --- | --- | --- | --- |
| plain, boot 1 | 26.8-27.3 ms | 26.88 ms | 1.31 ms |
| non-temporal, boot 1 | 26.5 ms | 26.43 ms | 1.10 ms |
| plain, boot 2 | 27.9-28.3 ms | 27.95 ms | 1.89 ms |
| non-temporal, boot 2 | 26.6-26.8 ms | 26.54 ms | 1.06 ms |

One card's exact plain decode: **26.5-26.8 ms a token (37.3-37.7 tok/s)**, steadier from boot to boot.

The Synapse profiler (`hl-prof-config`, `HABANA_PROFILE=1`) does not work on this stack. In the server it logs
"uninitialized profiler", and with it set even a tiny compiled program fails graph compile (synStatus 26). A per-kernel
profile of the card's ~20 ms needs that fixed first.

### Long prompts and long generations on one card (2026-11-10)

- **Prefill chunks of 1024 tokens** (`dsv41_serve.sh --chunked-prefill-size 1024`). At the server's default of 8192, a
  2600-token prompt failed a 2.6 GB activation allocation: `PT_DEVMEM Allocation failed`, the server died. At 1024 it
  prefills (218 s, its decode bucket's compile included). The gate is identical, perplexity x1.112, decode 26.6-26.9
  ms.
- **The decode buckets compiled ahead of traffic** (`devtools/hpu/dsv41_warm_buckets.py`; a profile opts in with
  `DSV41_WARM_DECODE_BUCKETS=1`). It sends a random-id prompt in each bucket past the first: 600, 1100 and 2600 tokens,
  two decoded tokens each. That takes 426 s. After it, a 1200-token decode averages **29.9 ms a token**, against 128.8 ms
  with the buckets compiling mid-request. The longer contexts' larger search buckets account for the rest above 27.

### Where the card's ~20 ms goes, by layer (2026-11-10)

The Synapse profiler does not run on this stack. Instead a diagnostic build put a Dynamo graph break between decoder
layers and timed each graph with HPU events, one call in 50, through the bridge. Six 300-token decodes, one card,
exact routing:
- **Each decoder layer: 0.41-0.65 ms on the device.** Most are 0.41-0.50. The higher ones are layers where the card
  waits for the host's answer.
- **Before the first layer: 0.31 ms. The head and sampling: 0.23 ms.**
- **The total is ~19.5 ms, and no layer stands out.** The C1 expert operator is ~0.13 ms of a layer. The rest - the
  attention with its indexer, the projections, mHC - is ~0.3 ms in every layer. Lowering the card's time means faster
  kernels across all 40 layers, not one fix.
- **Split into 43 graphs launched through the bridge, decode still ran 26.6-27.6 ms**, against 26.5-26.8 as one
  replayed graph.

### The device profile of a one-card decode token, and what it ruled out (2026-11-10)

- **The profiler works.** A bare test that seemed to fail graph compile under profiling lacked
  `GC_KERNEL_PATH`; with it (the serve script sets it), `HABANA_PROFILE=profile_api_light` plus
  `/start_profile {"activities": ["CPU", "HPU"], "num_steps": 20}` writes per-engine kernels with op names
  (`EventName`, e.g. `layers/1/engram/wkv/linear/linear_fwd_bf16`). It slows decode ~2 ms a token while on.
- **Device, a step:** the step graph spans ~20.8 ms, ~19.4 busy. MME 14.2 ms: the bf16 attention projections
  3.7 (~3 a layer at ~37 us, bandwidth-bound), C1's expert GEMMs 2.9, shared experts 1.4, the head's `mm` 0.6,
  engram wkv 0.3. TPC 8.8 ms: two-bit experts 4.0, the host-wait spin 1.4, four-bit experts 0.8, MLA gather 0.7.
- **Host, a step (synchronized timers, `SGLANG_HPU_STEP_PROFILE=1`):** ~5.9 ms serial between graphs, not the
  ~2 ms the replay's own timing implied. Dispatch 4.6 ms (Dynamo 1.2, the replay 0.85 of which output clones
  0.21, attention metadata 0.8, engram lookup 0.85, `init_new`/`load_batch` 0.5), result 1.3 (the token's read
  0.79), next batch 0.7.
- **Measured, not kept:**
  - *FP8 attention projections, quantized at load by 1Cat's per-channel recipe* (weights exact, check 0.0; the
    fixed-shape TP2 operators split by heads/groups): gate breach (France 2.6, two-plus-two 2.4), prose ppl
    x1.37, **29.6-29.9 ms**. The operators also round the activations to FP8 per row.
  - *Overlap scheduling* on the replay path: gate and texts identical, **29.3-30.3 ms**; the host engram lookup
    still needs the token, and under the profiler it read an unresolved future token (index 129280).
  - *Device engram* (`SGLANG_HPU_DSV41_DEVICE_ENGRAM=1`, `..._ENGRAM_REDUCE_IN_STEP=1`, 1Cat's
    `tp2_fused_ar_norm_bridge.so`, which loads against the vendored bridge): bit-identical gate, ppl and texts;
    **25.8-25.9 ms** normal loop, 26.0-26.2 with overlap. The first request maps four 47.2 GiB table halves,
    ~7 minutes, after every boot. Not enabled at 0.8 ms a token.

### Pinned staging made the per-step copies blocking (2026-11-10)

- **The bridge's eager pipeline (`PT_HPU_EAGER_PIPELINE_ENABLE=1`) clears `non_blocking` on a copy from pinned
  memory** (`Pipeline_Or_Direct_Copy`, `habana_eager/ops/copy_from.cpp`: a race with a later in-place CPU write), and
  the blocking copy is ordered behind every queued device op. The decode-slot packet, the SWA slots and the page
  tables were staged in pinned rings *to avoid* stalling the host; they now stage in pageable memory, which the bridge
  snapshots (`std::copy`) and queues. Found under overlap scheduling: py-spy/gdb put the scheduler ~17 ms of a 21 ms
  step in `decode_slots.allocate` -> `Register_Copy_In_Pipeline` -> `JoinPipelineThreads`.
- **One card, exact, normal loop: 25.5-25.8 ms a token (38.8-39.2 tok/s)**, two boots, against 26.5-26.8; gate,
  perplexity (x1.112) and texts identical.
- **Overlap scheduling** with it: 27.0-27.5 ms (was 29.3-30.3); the host engram lookup still reads the token. With
  device engram as well: **23.8 ms a token, but the generated texts double words** ("TheThe capitalThe of"); the
  perplexity (prefill) is unchanged. A decode-state race under overlap; not used.
- **The repeated words under overlap were the device engram producer's ordering.** It launches on the HCCL
  communicator's stream (1Cat's bridge library), which nothing orders against the bridge's: it read the token before
  the last step wrote it, and the step read its rows before they were written. The copy fence (`hpu_fence_copies`,
  c7c6bea94b) did not change it; a device synchronize either side of the producers did. The token is needed there
  anyway, so the wait costs nothing.
- **One card now serves with device engram and overlap scheduling** (`dsv41-1017-resident`; the serve script drops
  `--disable-overlap-schedule` exactly when `SGLANG_HPU_DSV41_DEVICE_ENGRAM=1`): **23.6-24.0 ms a token (41.7-42.3
  tok/s)**, two boots, gate 12/12, perplexity x1.112, texts identical. The engram table maps on the first decode
  (~7 minutes); the serve script's foreground mode sends one short request for it before reporting.
- *Correction:* the producers do not launch on an HCCL stream. 1Cat's source (`tools/communication/
  tp2_fused_ar_norm_bridge.cpp`, `DeviceEngramProducer::launchOnExecute`) launches on the bridge's stream 0 through
  the eager pipeline with per-tensor waits; which dependency the replayed graphs miss is not identified.
- **Soak, deployed profile:** 22 single 300-token decodes at 23.1-24.6 ms a token, 18 decodes three at a time at
  49.7-55.8 ms a token each (~55-60 tok/s together); no errors, no device faults.
- **The profiler and overlap do not mix:** both profiling runs under overlap scheduling failed - an out-of-range
  token id, then a device page fault on a host-mapped write (`PMMU0_PAGE_FAULT_WR_PERM`, the driver hard-reset the
  card). Profile with `--disable-overlap-schedule`.
- **The replay does not launch on the bridge's compute stream** (the recorded stream differs; logged in the replay's
  timing line), so nothing ordered it after the eager work queued there (the future-token gather, casts, the engram
  producers). `hpu_fence_into(stream)` replaces `hpu_fence_copies`: the replay's stream waits on the device for the
  bridge's compute and copy streams. 23.7-24.2 ms a token, gate and texts identical. It is not what repeated words
  under overlap: without the engram synchronizes the texts still repeat with it (24.1-24.3 ms, no faster), so the
  synchronizes stay.
- **Between the graphs, ~3.2 ms a token of device work** (the replay: 21.05 ms on the device a call, launched every
  24.24 ms; the host has slack - with the engram synchronizes removed it spent 2.2 ms in Dynamo at the same rate). The
  engram producers are 0.7-0.9 ms of it (`SGLANG_HPU_DSV41_PP_TIMING=4`, four launches a row). **Measured, no gain:**
  returning the replay's output buffers instead of cloning them (eight clones a step) - 23.9-24.9 ms, and the texts
  shifted (the outputs alias); the clones stay and an output ring would not pay.
- **The missing order was the other direction.** The engram producers (bridge stream 0) read the token the last
  step graph wrote on the replay's own stream; nothing made stream 0 wait for the replay. `hpu_fence_from(stream)`:
  after each replayed launch the bridge's compute stream waits on the device for the replay's stream. With both
  fences the two host synchronizes around the producers go, and the host prepares the next step while the graph
  runs: **one card 21.3-21.7 ms a token (46.2-46.9 tok/s)**, two boots, gate 6/6, perplexity x1.112, no repeated
  words (was 23.6-24.2).
- **Open: greedy decode is not quite deterministic with overlap and device engram together.** Four prompts five
  times each, 200 tokens, one boot each: with overlap one prompt gave 2 distinct outputs (first difference at token
  96; 1 of 20 sequences); with `--disable-overlap-schedule` all 20 identical. Device engram on the normal loop and
  overlap with the host engram lookup each gave identical attempts; gate and perplexity unchanged. Not the exchange's
  sequence (the publish kernel derives it on the device from the layer's flag); the suspect is the producers'
  device-advanced history pair (`device_engram.ensure_history`).
  **Narrowed (2026-11-10):** it needs overlap and device engram together (overlap with the host lookup, 40/40
  identical, and device engram without overlap, 40/40, each one boot); the host lookup waits for each token, so it
  never really overlaps - device engram is what lets the host run ahead. Under overlap the forward runs on the
  scheduler's own stream while the producers launch on stream 0, so both replay fences now cover stream 0 too
  (`hpu_fence_into` waits for it, `hpu_fence_from` makes it wait). Still flaky from boot to boot: one boot 7 of 10
  distinct on one prompt, the next 30 of 30 identical (three prompts, 160 tokens, all coherent text). Not it: the
  engram history reseeds (only at a request's first decode), the producers' stream order (explicit `wait_stream`
  either side made it worse), the step's inputs at launch (a device synchronize before every launch did not help),
  the CPU lane (one task an output element, fixed combine order), the wait kernel's cap (NaN rows, loud), the
  result read (`HPUEvent::record` joins the eager pipeline first). **For repeatable greedy output:**
  `DSV41_EXTRA_ARGS=--disable-overlap-schedule`, 25.4 ms a token.

### Toward the bandwidth floor: what the two big device items allow (2026-11-11)

- **The two-bit expert path is bandwidth-bound by design.** `tests/bench_q2_decode.py` (one layer's six routed
  experts, w13 and w2, at the served shapes): 0.138 ms a call, 4.4 ms a step. A call reads 53 MB of codes and writes
  212 MB of decoded FP8 (~1.9 TB/s); the MME then reads the 212 MB back. ~15 GB a token, ~6.3 ms at 2.45 TB/s,
  against 6.9 ms measured (decode 4.0 + GEMM 2.9). Kernel tuning cannot go below that; a GEMV straight from the codes
  on the TPC costs about as much by op count.
- **FP8 attention projections, one at a time** (per-channel FP8 quantized at load by 1Cat's recipe, exact - check
  0.0; 1Cat's TP2-shaped operators run in head/group halves; overlap deployment, one boot each):
  `wq_b` only - gate passes, ppl x1.101, 21.6-21.7 ms (no gain); `wo_a` only - gate breach (two-plus-two 2.2), x1.109,
  25.2-25.5 ms; `wo_b` only - gate breach (sky-colour 3.0), x1.096, 25.8 ms. The prose ratio (~1.37) is the BF16
  baseline's too. Not kept: the output projections lose quality to the operators' per-row activation rounding and
  run 4 ms slower; the query projection gains nothing.
- **The overlap race corrupts text, so overlap is not the deployment.** A boot of the overlap profile (with
  substitution margin 0.2, which changed nothing: gate and ppl identical, 21.3-21.6 ms) produced "to the the of
  Constantinople", "love for the the.", "Paris.\n.\n capital" - wrong tokens, not another continuation. The
  deployment (`dsv41-1017-resident`) goes back to the host engram lookup without overlap: 25.4-25.5 ms a token,
  deterministic in every test. Device engram and overlap move to `dsv41-1017-resident-overlap` until the race is found.
- **The overlap race is in how the scheduler reads each step's token, not on the device** (2026-11-11). The corrupted
  texts replace one token by the one before it and then continue as the correct text does ("to the the of
  Constantinople" against "to the fall of"): the device generated "fall", the host recorded a stale value. With the
  native result reader (`DeviceReader`, the exchange's DMA read after `copy_done`) not installed, the overlap profile
  gave 80/80 identical sequences, gate and perplexity unchanged, **21.3 ms a token** (one boot) - the bridge's copy
  on a stream of its own no longer serializes the overlap. But removing the `DeviceReader` altogether deadlocked
  both boots ("stuck in phase answer write"): its stream, on the exchange server's PDMA affinity, evidently changes
  where Synapse places the bridge's lazily created result-copy stream, which must not share the server's queue
  (the 2026-11-08 deadlock). Keeping an unused reader alive would work by accident, so the deployment stays without
  overlap until the result copy stream's queue is chosen explicitly (or the native read's staleness is explained:
  `landed_copy` lands the data before its fence, and `HPUEvent::synchronize` waits for `copy_done`, so the event
  should already cover the token's clone).
- **Fixed: overlap is exact, one card serves at 21.3-21.4 ms a token (46.8-46.9 tok/s), two boots, 80/80 identical
  greedy sequences each, gate and texts identical, ppl x1.112** (was 25.4-25.9 without overlap). The native result
  reader is gone: the scheduler's result copies use the bridge's copy on a stream of their own
  (`GenerationBatchResult.wait_host_copy`), which waits for the tensors it reads, not the next step. That stream must
  not share the host-wait server's PDMA queue (the 2026-11-08 deadlock), and a bridge stream takes whichever affinity
  Synapse offers - which was the server's (bit 2) once nothing else sat there, so removing the reader alone deadlocked
  ("stuck in phase answer write"). Synapse also refuses to re-pin a stream afterwards. So the server reserves its bit
  before the copy stream exists: `hpu_reserve_stream_affinity(reserved, replacement)` (vendored bridge, `device.cpp`)
  makes `create_stream` take the replacement whenever it is offered a reserved bit; the bits come from the Rust crate
  (`server_affinity_bits`), since the bridge's runtime Synapse lacks `synDeviceGetAffinityMaskRange`. Device engram and
  overlap are the deployment again (`dsv41-1017-resident`).
- **Soak, deployed profile (2e406d201d):** 20 single 300-token decodes at 21.5-21.7 ms a token; 18 three at a time
  at 45.1-49.4 ms each (~61-67 tok/s together, was 49.7-55.8); no client errors, no exchange stalls, no device faults;
  `/health` 200 in 1.0 s at idle before and after. **Open:** the server logged 57 failed health checks ("couldn't get
  a response from detokenizer for last 20 seconds") while the load ran, all recovering after it - not yet compared
  with the no-overlap path; matters to an external health monitor.
- **The health checks that failed "under load" were the engram mapping.** All 57 fell inside the ~7.5 minutes the
  first request spent mapping the table, right after the server reported ready; the server answered nothing then.
  The producers are now built at load (`device_engram.bind_at_load`, from the HPU branch of the loader after
  `postprocess_weights`; this path never calls the model's `post_load_weights`): the table maps before "ready to
  roll", the first request takes 1.0 s, and the serve script's mapping request is gone. Two health checks still fail
  in the first minute: the first request compiles the step program (`DSV41_SKIP_WARMUP=1`'s trade, ~60-80 s).
  Ready after ~650 s a boot. Determinism 40/40, gate, ppl x1.112, 21.3 ms a token unchanged.
- **A larger resident-expert window does not pay now either.** 90 slots a layer (72 GB; `expert_q2 --slots 90`
  from the rank cache's demand, then `DSV41_MEM_FRACTION=0.955` - at 0.93 the KV cache had no room): deterministic
  40/40, but **21.4 ms a token (no gain)** and the gate breached (capital-of-france 3.3; the France text became "a city
  of a city of..."), ppl x1.109. More experts held at two bits instead of computed at four on the CPU, and a different
  window. The 64 GB / 80-slot deployment stays; the card's in-graph wait for the CPU is not what bounds the step.
- **The BF16 decode MLA (`custom_deepseek_v41_mla_bf16_pv_gaudi2`) is slower.** It gathers each selected row once
  as BF16 and uses it for scores and values, against the FP32 form's extra FP32 copy of every row: gate passes,
  deterministic, texts change (decode numerics), but **21.8-22.0 ms a token** against 21.3-21.4. Not kept.
- **The mHC control projection's summation order is load-bearing.** Four accumulator chains instead of one
  (`deepseek_v41_control_gemv_rrms_bf16_gaudi2.c`): 8.51 -> 6.23 us a call in isolation (`tests/bench_control_gemv.py`,
  a step's 80 calls), outputs within 3.8e-6 of the original - but the full model breached the gate (two-plus-two 3.1,
  sky-colour 2.4) and the France text became "TheTheThe...", at 21.2-21.5 ms (no measurable gain). The control path
  amplifies a rounding change; the kernel keeps the original graph's K order, and so does any rewrite of it
  (pre-permuted weights change the order too). Not kept.
- **More lane threads do not shorten the in-graph wait:** `_LANE_THREADS` 80 (from 64; the read bandwidth's knee)
  gave 21.7 ms a token on three 300-token runs, outputs and gate unchanged - no gain. The lane's per-layer cost is call
  overhead (SERVING_PERFORMANCE.md 226), not bandwidth or parallelism. 64 stays.
- **Correction: `tests/bench_q2_decode.py` does not isolate the decoder.** A build storing a quarter of the decoded
  bytes (0.149 ms a call) and a build with ~10% fewer vector ops (0.138 ms; its per-code-position shuffle tables also
  decoded wrong bytes - the checksum moved) both timed like the deployed kernel (0.138 ms). Each timed call is a whole
  program launch of two decode nodes, so the launch likely dominates; the earlier "bandwidth-bound by design" and
  "instruction-bound" readings from it are not established. A kernel-level verdict needs many decode nodes in one
  program, or the device profile (with overlap off). Both builds reverted.
  **Rechecked with the bench fixed** (all 32 two-bit layers' 64 decode nodes in one program): the deployed decoder is
  0.1296 ms a layer, 4.15 ms a step - so the launch was not dominating after all, and the two probes stand: a quarter
  of the stores and ~10% fewer vector ops both left the time unchanged. Unrolling the inner loop fully (2 -> 8,
  decoded bytes identical) gave 0.1284 ms, 1%. The decoder is not bound by its stores, its vector ops or its load
  latency as far as these probes reach; what bounds it is not known without per-instruction stall counts, which this
  stack's profiler does not give. Not changed.
- **A different resident-expert format does not pay within the HBM budget** (estimate from the rank cache's recorded
  demand, the 32 two-bit layers, 1.59 GB a layer = 80 slots of 19.9 MB): today's two-bit window holds 160 experts a
  layer and covers 89.4% of routed demand, ~20 CPU misses a token. FP8 experts (~35.4 MB each, what the MME reads
  without a decode) fit ~44 a layer: 59.0% covered, ~79 misses a token. Dropping the ~4.15 ms two-bit decode would
  cost ~59 more misses at the lane's 0.13-0.25 ms an expert, ~8-15 ms of CPU work the card waits for in-graph - a net
  loss. MXFP4 (~89 a layer, ~49 misses, still a decode) sits between. Two-bit at 160 a layer stays.
- **The two-bit decoder's time is set by none of its inner parts that can be probed** (`tests/bench_q2_decode.py`,
  0.1296 ms a layer): it is linear in the experts decoded (1/3/6 experts: 0.026/0.067/0.130 ms, ~21 us an expert),
  but unchanged by a quarter of the stores, an eighth of the loads, ~10% fewer vector ops, no table shuffles at all,
  a fully unrolled inner loop (2 -> 8, bytes identical: 0.1284), or work items twice as wide (index space K/256,
  bytes identical: 0.1270). Each probe's checksum moved exactly when its output should have, so the experimental
  library was the one measured. What bounds it needs per-instruction stall counts this stack's profiler does not
  give. Not changed.
