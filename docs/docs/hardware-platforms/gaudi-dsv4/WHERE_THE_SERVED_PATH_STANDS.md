# Where the served path actually stands

**The authority is `python/sglang/srt/hardware_backend/hpu/dsv4/STEP_LATENCY_NOTES.md`; this page is
the short version of it plus the one number that decides what to do next.** The plan that acts on
this is `PLAN_one_hpu_graph_per_step.md`.

**Current state, as of the lazy path working.** Everything below describes the *eager* baseline - the
server this page was written about. **The lazy path now serves, coherently, and the numbers in this page
are the ones it is measured against:**

| question | eager baseline (below) | lazy now | ratio |
| --- | --- | --- | --- |
| the decode step | 492 ms/step (`dispatch` 235 + `drain` 257) | **68.241 ms/step** | **7.2x** |
| end-to-end, 128-token request | 1.93 tok/s, 518 ms/step | **7.688 tok/s, 130.1 ms/step** | **4.0x** |
| gap to the 20 ms/step target | - | 14.65 tok/s | **3.4x** |

Verified on `aa424b8`, same deployment, same prompt, 128 tokens, same flags; canaries `2+2=4` and
`8 // 2 = 4` (`STEP_LATENCY_NOTES.md` 6.115-6.117). The mechanism the plan named - one HPU graph per
decode step, replayed - is the one that produced this. **Read the rest of this page as the baseline, not
as the current position.**

---

**Revision note.** An earlier version of this page was written from §6.11 and concluded that the
served path was at a ceiling of 3.26 tok/s that tuning could not move. **§6.36 overturned the number
it was built on** — the server on the host measures 1.93 tok/s, not 3.26 — and the reading of §6.22
below is corrected too. What survives is the shape of the argument, not the arithmetic.

---

## The measured step, on the server that is up

**§6.36, `SGLANG_HPU_STEP_PROFILE`, TP0 EP0, decode, bs=1, eight cards, revision `914fe4ae32`:**

| phase | us | what it is |
| --- | --- | --- |
| `recv` | 490 | request received |
| `sched` | 1 714 | scheduler |
| **`dispatch_us`** | **235 049** | the model forward, as far as the async dispatch goes |
| **`drain_us`** | **257 391** | the wait for it |
| `result_us` | 1 932 | logits post-processing |
| `glue_us` | 6 | |
| **`wall_us`** | **502 350** | |
| `cpu_us` | **2 033 000** | CPU burned per step |

**Three measured runs: 66.35 / 66.43 / 66.10 s for 128 tokens → 1.929 / 1.927 / 1.937 tok/s →
518 ms/step.**

**Read `dispatch + drain`, not `dispatch`.** This deployment sets `PT_HPU_EAGER_PIPELINE_ENABLE=1`
and `PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=1`, so dispatch returns before the work is finished and
the wait is billed to `drain`. **§6.11 recorded 267 949 us of dispatch and 33 518 us of drain; the
dispatch figures agree and the drain figures differ eightfold.** That is the whole of the
disagreement, it is a property of the pipelining flags rather than of the model, and quoting either
figure alone is how a plan gets built on a measurement artifact.

**Everything outside the forward and the sync is 4 142 us.** So there is no host floor outside the
model to remove — §6.11's conclusion, on new numbers.

## The device is idle, so the ceiling is not here

**§6.24, `hl-smi -Q utilization.aip` sampled through a decode:**

| workload | wall | mean AIP util | peak |
| --- | --- | --- | --- |
| decode, 20 tokens | 321 ms/token | **1.7-4.0 %** per card | 15-20 % |
| prefill, ~2000 rows | 16.2 s | 19.7-22.1 % | 36-43 % |

**The kernels are busy single-digit milliseconds per step**, which puts the device-side floor near
100 tok/s. **And the host burns 2.03 CPU-seconds per 0.50 seconds of wall** (§6.36) — four
CPU-seconds per wall-second is not a thread waiting on a device. The step is host work end to end,
and neither 1.93 nor 3.26 tok/s is a device limit.

## Every incremental route is closed

| route | verdict | source |
| --- | --- | --- |
| The host path outside the model | **already 4 ms.** Nothing to win | §6.36 |
| Break removal (collapse the regions) | **every removal garbles.** The accepted capture drifts 0.005-0.026; anything above ~0.05 garbles `2+2=`. The two worth real time (-25 ms mHC hoist, -37 ms TP all-reduce binding) both garble | §6.24, §6.29 |
| The break ladder | **exhausted.** Four sites; only the DP env read at `environ.py:65` was takeable and §6.30 took it | §6.29 |
| `fullgraph=True` | **does not compile**, blocked at the mHC break — which is load-bearing for *speed* | §6.33-6.34 |
| The native Sinkhorn op | **2x faster in eager, 3.6 tok/s with capture, and 1 ULP from torch.** The model is 1 ULP chaotic, so a hybrid is neither coherent nor fast. All-or-nothing | §6.35 |
| Engram host gather | **built, verified live, measured worth nothing as a throughput change** (311.2 vs 301.0 ms median), reverted — see the correction below | §6.32 |
| Per-op buckets (`_to_copy`, `copy_`) | **1.4 ms and 1.0 ms per step** — an order of magnitude below the step-to-step spread | §6.32 |
| **Device graph replay** (`wrap_in_hpu_graph`) | **bit-exact by construction, already implemented here as `_StepGraphReplay`, and unrun.** See below | §6.22, §6.19 |
| The all-or-nothing port | The reference's **81 tok/s** on the other side, with the MoE `_wrap` `IndexError` still unsolved | §6.35 |

## The one open lead, and the two things that were wrong about it

**The device graph replay is the only remaining route that is bit-exact by construction** — it
re-runs the same captured graph, so it cannot drift, unlike every break removal that has been tried.
It needs the lazy frontend, because `graphs.py:51` raises `HPUGraph class is available in lazy mode
only` otherwise. Measured in both modes — see the plan's §2.

**Correction 1: it is not blocked in this tree.** An earlier version of this page said
`wrap_in_hpu_graph` "cannot be reached from this tree" until a vendor bug is fixed. That is wrong:
`capture.py:610` `_StepGraphReplay` **is** that mechanism — the vendor's `graphs.py:635`
`wrapped_hpugraph_forward` with the cache key removed and the captured argument tree kept as the
input buffer — and it is in the tree, wired to a switch, and now has the argument-tree guard its own
docstring always claimed. What is unknown is whether a **lazy process boots at all**, which is a
different question and the one `devtools/hpu/lazy_probe.sh` exists to answer.

**Correction 2: the engram sync is not in the decode capture, and the host-table fix is not closed
either.**

```
engram.py:903  local = indices.to(table_device) - self.row_start   <- the D2H
```

§6.22's abort (`MODULE:PT_LAZY Error, ValidateSyncInputTensors tensor_data is empty.`, forced at that
sync) is real, and the pending graph it names is real:

```
%id_975873_mlp/hpu__input     = hpu::input{}              ; no value bound
%id_975863_hpu__identity      = identity{id_975873}       ; an in-place destination
```

with a second instance in `self_attn` as an `hccl::allreduce_` destination. §6.22's verdict stands:
*"the frontend promotes an in-place destination to a graph input and then has no value to bind for
it."* Both of its levers are exhausted — `PT_HPU_ENABLE_LAZY_COLLECTIVES` is not it, and an in-place
mutation on a native op's output alone is fine.

**But two readings of that were wrong here.** The D2H at `engram.py:903` does **not** run inside the
decode capture: `deepseek_v4.py:5175` hoists `_precompute_engram_embeddings` out of it, and the
comment at `:5168-5174` says so. Prefill keeps it inline, which is why boot warmup — an extend —
is where §6.22's abort was recorded. And the host-table path
(`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`) never moves a tensor across the boundary at all: the
table is an mmap pinned into the device address space and `engram_gather` reads it through raw
addresses while the ids stay on the device. **§6.32 rejected that as a throughput change in the eager
path, where the D2H was hoisted anyway. That is not the same question as whether a captured graph
can be built**, and the plan's §4 takes it up.

## What would change this assessment

**One measurement nobody has taken:** the **whole engram path's share of a step**. §6.19's
`ENGRAM_SKIP` probe was built for exactly that question and §6.32 records that it is *still unrun* —
only the *transfer* inside it was refuted. If the engram's total share is large, it is a second
arithmetic-free pool and it reopens §6.24's second shape. **That is the cheapest remaining
experiment and the one I would run next.**
