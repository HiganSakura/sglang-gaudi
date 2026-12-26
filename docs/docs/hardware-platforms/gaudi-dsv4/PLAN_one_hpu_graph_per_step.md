# Plan: one HPU graph per decode step

**THE ROUTE WORKS. The lazy path runs, is coherent, and is 7.2x the eager decode step.** Verified on
`aa424b8`, same deployment, same 128-token request, same flags: **68.241 ms/step decode median (133
steps), 14.65 tok/s decode, 7.688 tok/s end-to-end, canaries `2+2=4` and `8 // 2 = 4`**
(`STEP_LATENCY_NOTES.md` 6.115-6.117, where the three earlier ratios this file quoted - 3.6x, 7.6x,
4.5x - are withdrawn and replaced).

| question | eager baseline | lazy now | ratio |
| --- | --- | --- | --- |
| **the decode step** (what the target is about) | 492 ms/step (`dispatch` 235 + `drain` 257, §6.36) | **68.241 ms/step** | **7.2x** |
| end-to-end, same basis (128-token request) | 1.93 tok/s, 518 ms/step | **7.688 tok/s, 130.1 ms/step** | **4.0x** |
| **gap to the 20 ms/step target** | - | 14.65 tok/s | **3.4x** |

**So the 26x gap below is the gap this plan started from, and it is closed to 3.4x on the decode step.**
The mechanism the plan named - one HPU graph per decode step, replayed - is the one that did it, and it is
`_StepGraphReplay` in `capture.py` running for real.

**Before planning further work, read this bound (§6.164).** The decode step is exactly serialised:
`replay() host work + device work + other host work`, measured at 32 + 20 + 16 = 68.2 ms with no overlap. **A
perfect overlap gives `max(32, 20) + 16 = 48 ms = 20.8 tok/s`**, so the 50 tok/s target is not reachable by
removing or overlapping the costs below - it needs a launch path that does not cost ~32 ms per graph, or a
serving path with far less per-step host work. **Either revise the target to ~20 tok/s or treat 50 as a
separate programme.**

The remaining gap is the **36-44 ms of host work inside `SingleHPUGraph::replayGraph`**, measured with the
device deliberately idled so it cannot be a wait (§6.119), and narrowed by §6.158 to **the queued arm -
`ExecuteCachedGraph` enqueued to the execution thread pool and whatever waits for it** - rather than the
per-tensor `SetExecutionInProgress` loops, which were instrumented and shown never to execute. It reads as the price of
`PT_HPU_LAZY_ACC_PAR_MODE=0`, which is required because the accumulation pool is fatal - and the pool is what
would overlap that host work.

**Two claims this plan carried are withdrawn.**

* **"a library this host could not build" - it builds.** §6.125: the blocker was one unconditional `-pie` in
  `cmake/Targets.cmake:92`, applied by `set_up_link_options` to every target including the `SHARED` ones, so
  `habana_pytorch_backend` was linked with *executable* semantics - every symbol must resolve, and a `main`
  is required. Removing that one line links both plugins with zero failures and zero undefined references.
  The built `libhabana_pytorch_plugin.so` is 29,973,080 bytes against the installed 29,661,256.
* **"it does not converge here" - it converged**, after ten rounds, and the reason it took ten is that the
  three genuine defects fixed along the way (`BUILD_TESTS`, not `BUILD_TESTING`; the unbuildable media
  bridge; the GCC-15 flags) were each real and none of them could fix a target linked as an executable.

**The pool is still not usable, and this section records that plainly.** Six patch attempts are at
§6.128-§6.140 and **none produced a measured improvement**: §6.138 claimed one and §6.140 withdrew it after
re-running the same configuration. What the thread did produce is the mechanism - `tensor_data` is attached
at *execution*, not at allocation; the in-place copy declares its destination as its own input, so a fresh
destination cannot bootstrap; and `create_storage=true` (`empty_hpu_lazy`'s fourth parameter, see
`lazy_kernels.h:621-623`) is the flag that would attach it. **The surviving wall is
`ValidateSyncInputTensors`, 6 occurrences with the pool on, whose tensors the log names by scope
(`logits_processor/hpu__`) rather than by identity.**

The route is open, buildable and unblocked. The next step is not another patch but an identification: which
tensor is unbound in the logits scope, and why it never executes.

---

*Original statement, retained below for the history of the gap. It predates the route working.*

**Target: 50 tok/s (20 ms/step), from a measured 1.93 tok/s (518 ms/step).** That baseline is new —
measured against the server that is up right now, on this revision, and written up as §6.36. The
reference Gaudi engine reaches **81 tok/s**, so the target is 62 % of a measured number, not a guess.
The device floor is **≈100 tok/s** (1.7-4 % AIP utilisation during decode, §6.24), so 50 tok/s is
below the floor the hardware sets and above the floor the host sets. **The gap is 26×, not the 15×
an earlier revision of this plan assumed** — see §0.5.

Revision 4. Revision 1 named the right mechanism and the wrong deployment shape; revision 2 fixed
the shape and overclaimed one fact, which the preflight then killed; revision 3 re-based the numbers
on a live measurement, because §6.11's were not this server's. **Revision 4 is the first with a
working method rather than a plan: the probe is written and has been run four times, and each run
found a real blocker and moved the boot further.** Three of those blockers are fixed.

**Lazy only.** The eager frontend is not a fallback and will not be maintained: it is reachable in
lazy mode by accident and it cannot run there (§6.39). Every branch that could serve from it is
either gated off or, in the one place it was reachable, made to run its plain body instead.

**Where this stands:**

| step | state | how it is known |
| --- | --- | --- |
| The live baseline, and the `drain` revision 1 missed | measured | §6.36, three runs, 0.5 % apart |
| The lazy gate on `HPUGraph` | measured | §2 preflight, both modes |
| The native extension loads under the lazy frontend | **fixed**, measured | §6.37; the boot passes `native.load()` |
| The lazy frontend needs a higher `--mem-fraction-static` | **fixed**, measured | §6.38; minimum viable 0.8777 |
| The eager Dynamo backend is reachable under lazy mode | **fixed**, measured | §6.39; it cannot run there |
| `PT_HPU_ENABLE_LAZY_COLLECTIVES=1` is required, not optional | **fixed**, measured | §6.42; it clears the attention all-reduce. **§6.22 was wrong to dismiss it** |
| `mutates_args` on the all-reduce custom op causes the abort | **disproven** | §6.41; bypassing it changed nothing |
| The extend-path engram D2H inside the lazy region | **fixed**, measured | §6.45-6.46; the hoist landed and the abort moved out of the model |
| Mode-aware selection, refusing rather than falling back | in the tree | 12 new CPU tests; 288 pass against 276 at the parent |
| The replay's argument-tree guard | in the tree | `TestTheReplayGuard`, CPU |
| Capture on the vendor's default stream | in the tree | `graphs.py:701` is the pattern being matched |
| **A lazy server surviving one request** | **in progress** | eight boots; the wall is now in scheduler result processing |
| Whether the replay is reached, and what it costs | **unknown** | after the gate above |

**The eight boots, and what each one bought** — this is the method working, and the reason not to
expect the next run to be the last. **Each boot cost about seven minutes and returned exactly one
fact**, which is the exchange rate to budget against:

| boot | got as far as | stopped on |
| --- | --- | --- |
| 1 | `native.load()` | `libhabana_pytorch2_plugin.so` missing (§6.37) |
| 2 | weight loading, KV sizing | no room for the KV cache at 0.80 (§6.38) |
| 3 | server up, first request | `torch.ops.hpu.weight_permutation` (§6.39) |
| 4 | a real forward | `ValidateSyncInputTensors` at the attention all-reduce (§6.40) |
| 5 | same | **unchanged** after bypassing the custom op — the hypothesis dies (§6.41) |
| 6 | past the all-reduce | `PT_HPU_ENABLE_LAZY_COLLECTIVES=1` clears it; next wall is the engram D2H, which §4 predicted (§6.42) |
| 7 | model construction | the engram **host table** cannot run here at all — CUDA-only pinning, and no Triton (§6.43) |
| 8 | **past the model, into result processing** | the extend engram hoist worked; the wall is now `next_token_ids.tolist()` in the scheduler (§6.46) |

**Boot 6 is the turning point and boot 8 is the proof the method works.** Five boots established
that the lazy frontend could not survive a collective; one environment variable removed that. Boot 8
then removed a blocker **by reading the code rather than by trying a flag** — the tail that §4 said
made the hoist impossible turned out to be resolved before the loop — and the failure left the model
entirely, landing in scheduler result processing.

---

## The correction that reframes this plan: the replay has never been tested

**Every failure since boot 8 is in the *plain prefill* path.** Seven hypotheses were tried against an
invariant signature across seven boots (§6.41-6.51), and the reason none of them moved anything is now
clear: **the graph replay is not in the code path that fails.**

The failing frame is `process_batch_result_prefill`, on the first request the server ever handles.
Prefill does not use `_StepGraphReplay` — the selection gives it `compiled_prefill_loop` only when
`prefill_graph_eligible()` is true, which `SGLANG_HPU_DSV4_PREFILL_GRAPH` gates off, and
`_require_isolated_captures` refuses to combine a prefill capture with a decode capture in any case.
So **prefill runs the plain loop in every configuration that has been booted, including the ones that
name the replay**, and `lazy_plain` would fail identically. No request has ever reached a decode step.

**What that changes:**

| | before this correction | now |
| --- | --- | --- |
| What is blocked | "the replay does not work" | **the lazy frontend cannot serve one request at all** |
| The plan's mechanism | tried and failing | **untested** — it has never run |
| Where the next move is | this repository | `habana_frameworks`: a `logits_processor` input the frontend promotes and never binds, whose internal exception this deployment does not log |

**So the route is not disproven; it is unreached.** Everything before it — the extension's `DT_NEEDED`,
the memory fraction, the eager backend under lazy, lazy collectives, the engram hoist — was real work
and each is recorded with its measurement. But this plan must not be read as "the replay was tried and
did not help", because it was never tried.

**The pattern to attack, now that three instances have been seen.** Every remaining failure has been
the same shape: a host read of a device value while a lazily-built region has an unbound input
(`ValidateSyncInputTensors`). It has appeared at the attention collective (§6.42), the engram gather
(§6.46) and `next_token_ids.tolist()` (§6.46). The remedies proven so far are **keep the value on the
host** so no read-back happens, and **move the read outside the region**. That is a better guide than
any individual call site, and the next wall should be approached as an instance of it.

---

## 0. What revision 1 got wrong

Four facts, each verified in the tree or in the installed stack, each of which changes a step.

**1. The replay needs lazy mode, and that is the only exclusivity that is proven.**

- `habana_frameworks/torch/hpu/graphs.py:51` — `HPUGraph.__init__` raises
  `RuntimeError("HPUGraph class is available in lazy mode only.")` unless `is_lazy()`. **Measured,
  both modes:** under `PT_HPU_LAZY_MODE=0` it raises with that exact message; under `1` it gets past
  the gate. So turning the replay on means `PT_HPU_LAZY_MODE=1`.

**The second half of revision 2's §0.1 was wrong, and the preflight is what killed it.** Revision 2
claimed `compiled_step_loop` becomes unreachable in lazy mode because
`habana_frameworks/torch/core/__init__.py:138-142` imports the Dynamo backend only in the non-lazy
branch. **That branch is not the only path that registers it:** `torch._dynamo.lookup_backend`
validates the name against `_BACKENDS` and raises `InvalidBackend` if it is absent
(`torch/_dynamo/backends/registry.py:119-127`), and it returned **`hpu_backend: OK` under
`PT_HPU_LAZY_MODE=1`.** The compile backend arrives transitively — `hpex/kernels/PySDPA.py:27`
imports `habana_frameworks.torch.dynamo.compile_backend`.

**So the honest position is narrower than revision 2's:** the replay is lazy-only, and whether the
compiled step loop still *works* under lazy mode is **untested**. Revision 1's fallback shape is
therefore not ruled out — but it is not established either, and Stage 1's boot is the thing that
answers it. The mode assertion in §3 stays regardless, because a fallback that appears to work
while serving from different machinery is the failure this project has already been burned by.

**2. The engram D2H sync is not in the decode capture. It is in the extend path.**

`deepseek_v4.py:5175` calls `_precompute_engram_embeddings` for decode, and the comment at
`:5168-5174` states why: the gather is host-bound, so a decode step does it outside the capture
against an idle pipeline. The captured body (`:4737`) takes the result as `engram_embs` and the
docstring at `:4749-4754` says the same thing. **Decode never runs `engram.py:902-903` inside a
capture.** Prefill does — `:5168-5174` says prefill keeps it inline deliberately, because the
late-layer tail can re-slice `hash_ids` part-way through the loop.

So §6.22's abort (`ValidateSyncInputTensors tensor_data is empty`, forced at `engram.py:903`) is
the **extend/warmup** path — and boot warmup is an extend. It blocks starting a lazy server, not
capturing a decode step. Revision 1 called it "the blocker" for the decode capture; it is not.

**3. A device-resident table is unavailable, but a host table the device can read is not — and it
is already implemented.**

`engram.py:773-790`: on HPU the tables are host-resident **because Gaudi2 has no FP8 device
support** — "the e8m0 scale dtype is rejected and fp8 gathers fail to compile". So revision 1's
"cache a device copy of the table" is not a change to make; it is a feature the platform does not
have, and §0.3 previously stopped there.

**It should not have stopped there.** `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` (`:765-771`,
`_init_host_table`) mmaps the table and pins it into the device's address space, and the gather then
runs through the native `engram_gather`, which takes the table as raw addresses and **the ids as
they already are on the device**. No tensor crosses the boundary — see §4. §6.32 built and
live-verified this path (`host_lookup=True`) and reverted it as **worth nothing for throughput, in
the eager path where the D2H was hoisted anyway** (311.2 vs 301.0 ms median). **That is a throughput
verdict, and it does not answer the structural question here:** whether a captured graph can be
built at all. §4 takes it up.

**4. Two dead references.** `~/src/dsv41-native` does not exist on this host, so `runtime-nop2` is
gone and revision 1's `SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR=$HOME/Dev/dsv41-native/runtime-nop2`
points at a directory that is not there. And `python -m sglang.srt.hardware_backend.hpu.launch`
does not exist either — the working launcher is `devtools/hpu/launch.py`, which is what
`devtools/hpu/serve.sh` execs.

**5. The baseline was wrong by 1.7×, and `drain` is where it hid.** §6.11's 307 ms/step came from a
tree and a configuration that are not the ones serving. The server that is up now — this revision,
`914fe4ae32`, eight cards, decode — measures **1.93 tok/s, 518 ms/step**, three runs agreeing to
0.5 %, and its `STEP_PROFILE` splits that into `dispatch` 235 ms and **`drain` 257 ms** (§6.36).
`dispatch` is close to §6.11's 268 ms; `drain` is eight times its 33.5 ms. With
`PT_HPU_EAGER_PIPELINE_ENABLE=1` and `PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=1` dispatch returns
before the work is finished and the wait is billed to `drain`, so **the cost is `dispatch + drain` =
492 ms and the split between them is a property of the flags, not of where the time goes.** The
first revision of this plan quoted `dispatch` alone from §6.11 and concluded the gap was 15×; it is
26×.

**One correction that helps.** `_StepGraphReplay` (`capture.py:610`) is a faithful copy of the
vendor's own mechanism. `graphs.py:635 wrapped_hpugraph_forward` captures at `:701-738` and replays
at `:748-768`; its default path (`disable_tensor_cache=False`, no host tensor) does exactly what
`_StepGraphReplay` does — `copy_to(cached.graph_inputs, inputs)` then `graph.replay()`, with
`graph_inputs` being the first call's own argument tree. `copy_to` (`:563`) is one
`dst.copy_(src, non_blocking=True)` per tensor. **The per-step replay cost is therefore one graph
launch plus N small device-to-device copies, where N is the tensor count of the captured argument
tree** — not the ~12 542 eager ops the step costs today.

---

## 1. Why this is still the only route

**Every incremental lever is closed, with measurements** (`dsv4/STEP_LATENCY_NOTES.md`):

| route | verdict |
| --- | --- |
| Host path outside the model | already **4 142 µs** (§6.36, live) |
| Break removal | every removal garbles; budget is ~0.03 first-step drift (§6.24, §6.29) |
| Break ladder | exhausted — 4 sites, only the inert DP env read was takeable (§6.29-6.30) |
| `fullgraph=True` | does not compile; the blocking break is load-bearing for speed (§6.33-6.34) |
| Native Sinkhorn | 1 ULP from torch, model is 1 ULP chaotic — a hybrid cannot be coherent (§6.35) |
| Engram host gather | built, live-verified, measured worth nothing (§6.32) |
| Per-op buckets | 1.4 ms and 1.0 ms — below the step-to-step spread (§6.32) |

**The served step is `dispatch` 235 049 µs plus `drain` 257 391 µs out of 502 350 µs** (§6.36,
live server). Everything that is not forward-plus-sync is **4 142 µs**. So the plan is not "remove
host overhead around the model" — that overhead is already gone. **It is "stop re-launching the
model 12 542 times per token".**

---

## 2. Stage 0 — preflight, no server

**Run. The results are in, and they are why this document is revision 3.** The script:

```python
# /tmp/preflight.py — run under PT_HPU_LAZY_MODE=1 and again under 0
import os, torch, habana_frameworks.torch  # noqa: F401
print("lazy env:", os.environ.get("PT_HPU_LAZY_MODE"))
try:
    import habana_frameworks.torch.hpu as htorch
    htorch.hpu.HPUGraph(); print("HPUGraph: OK")
except Exception as e:
    print("HPUGraph:", type(e).__name__, e)
try:
    torch._dynamo.lookup_backend("hpu_backend"); print("hpu_backend: OK")
except Exception as e:
    print("hpu_backend:", type(e).__name__, e)
from habana_frameworks.torch.core import is_lazy
print("is_lazy():", is_lazy())
```

```bash
PT_HPU_LAZY_MODE=1 /opt/habana-venv/bin/python /tmp/preflight.py
PT_HPU_LAZY_MODE=0 /opt/habana-venv/bin/python /tmp/preflight.py
```

**Measured, on this host, against this venv (`torch 2.11.0a0+git009b5f6`):**

| | `PT_HPU_LAZY_MODE=0` | `PT_HPU_LAZY_MODE=1` |
| --- | --- | --- |
| `HPUGraph()` | `RuntimeError: HPUGraph class is available in lazy mode only.` | past the gate |
| `lookup_backend("hpu_backend")` | `OK` | **`OK`** |
| `is_lazy()` | `False` | `True` |

**Both readings matter and they point opposite ways.** The lazy gate is real and confirmed, so the
replay needs `PT_HPU_LAZY_MODE=1` — that part of §0.1 stands on the vendor's own error message. The
`hpu_backend` reading **falsified** the exclusivity argument, so §0.1 now says only what it can: the
compiled step loop resolves in both modes, and whether it *works* under lazy mode is Stage 1's
question, not an assumption this plan may carry.

**The third line of the original script — a real `hpu` tensor — could not run, and the reason is
worth stating:** a server was already holding all eight cards
(`sglang.launch_server … --tp-size 8`, eight `sglang::scheduler_TP*` processes, ~76 GB resident per
card), so every device operation returned `synStatus=8 [Device not found]`. **Card availability is a
precondition of Stages 1-4, not of Stage 0** — `hl-smi`'s compute-process list is the check, and
`/dev/accel/accel0..7` being open is the symptom.

---

## 3. Stages 1-4 — one scripted run, at the end

**A boot costs ~140 s of start-up plus a weight load before it can answer anything, so the four
stages below are not four hand-run boots.** They are one unattended pass of
`devtools/hpu/lazy_probe.sh`, which reproduces the §6.36 deployment from a recorded environ dump,
changes only the named overrides, keeps every log, and prints the first failure with context when a
run dies. `--list` names the configurations; they are:

| config | what it changes |
| --- | --- |
| `lazy_plain` | `PT_HPU_LAZY_MODE=1`, `SGLANG_HPU_DSV4_LAZY_PLAIN_LOOP=1` — where a lazy process dies, with nothing in the way |
| `lazy_replay` | `PT_HPU_LAZY_MODE=1`, `SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1` — the target |
| `lazy_replay_hosttable` | the target plus `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` |
| `lazy_replay_hosttable_perrank` | the same with the per-rank table layout |

**The four differ by one variable each, which is the point.** Nothing here adopts a configuration as
the serving setup; a probe run's throughput means something only if it came up clean and answered
the canaries.

### The selection, as it now stands

**This was one code change, and it is a refusal rather than a fallback.** The tree pins the old
property in `test_gaudi_v41_capture.py` (`TestDecodeIsCompileOnly`) precisely because a decode path
that quietly stood in for the one being measured has already cost this project several rounds. An
first draft of this plan let the lazy-without-a-replay case fall to the plain loop, which would have
been exactly that regression — the test caught it, and the shape is now:

```python
if hpu_dsv4_capture.aot_step_configured():
    layers_forward = hpu_dsv4_capture.aot_step_loop(self)
elif hpu_dsv4_capture.step_hpu_graph_enabled():
    layers_forward = hpu_dsv4_capture.hpu_graph_step_loop(self)
elif hpu_dsv4_capture.compiled_step_available():
    layers_forward = hpu_dsv4_capture.compiled_step_loop(self)
else:
    layers_forward = hpu_dsv4_capture.lazy_decode_probe(
        self, self._forward_layers_hc_pre_from_prev
    )
```

`compiled_step_available()` is `not lazy_mode_enabled()`, read through `hpu/lazy.py` so the module
stays importable and testable with no Habana stack. `lazy_decode_probe` **raises** unless
`SGLANG_HPU_DSV4_LAZY_PLAIN_LOOP=1` asks for the plain loop, and warns on every boot when it does.
That flag is what `lazy_plain` exists to exercise; it is a probe, not a deployment.

### What each failure means

**The first three rows are what the four boots actually produced, and each is now fixed** — kept here
because the next failure is likely to be of the same kind, one layer further in.

| first failure | meaning | state |
| --- | --- | --- |
| `libhabana_pytorch2_plugin.so: cannot open shared object file` | the extension pins the eager frontend's plugin by `DT_NEEDED` | **fixed**, §6.37 |
| `Loaded weights leave no GPU memory for the KV cache ... raise above 0.878` | the lazy frontend does not fit the eager deployment's memory fraction | **fixed**, §6.38 |
| `'_OpNamespace' 'hpu' object has no attribute 'weight_permutation'` | the eager Dynamo backend was reached under the lazy frontend and cannot run there | **fixed**, §6.39 |
| `ValidateSyncInputTensors tensor_data is empty` | the engram D2H inside a lazily-built region — §0.2's site | §4 |
| `InvalidBackend: hpu_backend` | the compiled path was reached in lazy mode, i.e. the gate did not hold | fix `compiled_step_available`, rerun |
| `hpu::habana_d2d_memcpy_other is already registered!` | both frontend plugin flavours in one process. **This is what §6.22 recorded, and it is a flavour collision rather than a missing runtime** | do not preload the other plugin; §6.37 |
| `CompleteArgumentSpec` | `hpu/lazy.py`'s 16-bit dimension budget — the graph grew past it | a flush is misplaced, or the replay is not bounding it |
| a clean UP on `lazy_plain` | lazy mode runs the plain loop | read `lazy_replay` |
| a clean UP on `lazy_replay` | the target works | §6's measurement |

**A note on what "UP" means here, added after boot 3 reported it wrongly.** Answering `/v1/models` is
not being up: that server took one request and died inside it. `lazy_probe.sh` now requires both
canaries *and* the throughput request to pass before a configuration counts as UP.

---

## 4. If it dies at the engram sync

**Only if a `lazy_*` configuration stops at `ValidateSyncInputTensors`.** The gather is host-bound and
always will be (§0.3), so the fix is not to move the table. It is to stop the sync from landing
inside a lazily-built region.

**The designed answer is already in the tree, and §6.32's verdict on it does not apply here.**
`Engram._owned_rows` already has a branch that never moves a tensor across the boundary:

```python
if self.host_table is None and not _cuda_kernels(indices):
    return self._owned_rows_torch(indices)   # indices.to(cpu) - the sync
```

With `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` the table is an mmap that is pinned into the device's
address space (`_HostTable`: "the memfd and the cudaHostRegister pin"), and the gather runs through
`engram_gather` — a Triton kernel that takes the table as **raw addresses** and the ids **as they
are on the device**. `engram_gather`'s own docstring: *"the table pointers arrive as raw addresses so
one kernel serves a device table, a pinned host table, or ... a plain host mapping."* **No tensor
leaves the device**, which is exactly what a captured region needs.

**§6.32 rejected this and its reason does not transfer.** It measured the host-table work at 311.2 ms
against 301.0 ms and reverted it — **as a throughput change in the eager path, where the D2H was
already hoisted out of the capture and cost nothing.** Here the question is not what the boundary
crossing costs, it is whether the graph can be built at all. The same change can be worthless for
speed and necessary for viability; §6.32 does not say otherwise, and quoting it to close this would
be reading a throughput verdict as a structural one.

**2a. Hoist the extend gather the way decode already hoists it — the fallback if the host table
fails.** Decode calls
`_precompute_engram_embeddings` at `deepseek_v4.py:5175` before entering the captured body; extend
could call it too. **The stated reason not to is real and is written down at `:5168-5174`: the
late-layer tail can re-slice `hash_ids` part-way through the loop, which is a row-count-dependent
decision the hoist does not reproduce.** So 2a is not "call the same function again" — it is
reproducing that decision, or proving the tail cannot re-slice on the extend shapes the boot
warmup and short extends actually produce. **That proof is the work.**

**2b. Force the sync to the top of the step.** If the abort is about a pending graph whose input
was never bound, a `torch.hpu.synchronize()` immediately before the layer loop — outside any
capture — is a one-line way to give the sync nothing pending to validate. Cheap to try, cheap to
revert, and it does not change results.

**Gate:** the server boots in lazy mode and answers `2+2=` and `8 // 2 =` correctly. **Not a
throughput gate** — this stage only has to make the mode usable.

---

## 5. What the replay needed before it could be tried

**Three changes, all in the tree now, none of which needs a device to verify** (`lazy_probe.sh`
would otherwise spend its boots rediscovering them).

### 5a. The guard its own docstring promised — added

`_StepGraphReplay`'s docstring claimed *"a step whose argument structure differs (a different type,
or a different tensor shape) is refused rather than replayed wrong"*. **The code did not do that.**
`__call__` replayed unconditionally, and `copy_to` walks with `zip(..., strict=False)`
(`graphs.py:567,572`) and copies tensors only — so a changed non-tensor argument (most of a
`ForwardBatch`) or a moved shape was replayed against whatever the capture happened to see.

`_arg_signature` now walks the argument tree — tensor dtype and shape, container type and order,
dataclass fields, scalar values — and a mismatch raises instead of replaying. **It raises rather
than falling back** because there is no eager path to fall back to here: the caller has already been
handed this program as its layer loop, and this tree's rule is that a capture failure is fatal.
Pinned by `TestTheReplayGuard`, which runs on CPU.

### 5b. The stream — matched to the vendor

`wrapped_hpugraph_forward` captures inside `with htorch.hpu.stream(default_stream())`
(`graphs.py:701`); `_StepGraphReplay` captured on whatever stream happened to be current. It now
matches. One context manager, and one class of "the replay ran on a different stream than the copies
that feed it" ordering bug removed by construction rather than by luck.

### 5c. The mode gate — added, and it is a refusal

See §3. `compiled_step_available()` and `lazy_decode_probe`, pinned by `TestCompiledStepAvailability`
and `TestDecodeIsCompileOnly`.

### 5d. Turn it on

```bash
BASELINE_ENV=/tmp/baseline.env devtools/hpu/lazy_probe.sh lazy_replay
```

**Not in that block: `PT_HPU_ENABLE_LAZY_COLLECTIVES`, `runtime-nop2`, `MEMFRAC=0.90`.** §6.22 tested
the first and it is not the lever; §0.4 shows the second points at a directory that is gone; and the
third was only ever needed for a device-resident table that §0.3 rules out.

**One thing the probe deliberately does not do: drop the `PT_HPU_EAGER_*` flags.** The recorded
deployment sets `PT_HPU_EAGER_PIPELINE_ENABLE=1`,
`PT_HPU_EAGER_COLLECTIVE_PIPELINE_ENABLE=1` and `PT_HPU_ENABLE_EAGER_CACHE=0` — eager-frontend knobs
being inherited into a lazy process. Keeping them holds the comparison paired, one variable at a
time. **But if every lazy configuration fails identically, that inheritance is the first thing to
drop**, because it is the one difference from a stock lazy deployment that nothing has ever
justified.

### 5e. What to read off the run

- The log line **`step HPU graph captured: N input tensors`**. **N is the number that prices the
  replay** — it is how many `copy_`s every subsequent step pays. Tens, and the mechanism is cheap;
  thousands, and the arithmetic changes and N goes into `STEP_LATENCY_NOTES.md` before anything else.
- `_StepGraphReplay.stats()` → `captures=N replays=M`. **`captures` must be 1 and stay 1.** A second
  capture would mean the geometry moved, which 5a's guard should have caught instead.
- `SGLANG_HPU_DSV4_STEP_PROFILE=1` is already on in the recorded deployment, so the per-phase split
  is directly comparable with §6.36's 502 350 µs rather than with a different measurement.

**Gate:** `captures=1`, coherent canaries, and a step time. **Any drift at all is a red flag rather
than a tolerance** — a captured device graph replays the traced work bit-for-bit, so a drift means
the capture did not trace what ran. §6.24's budget is ~0.03 at the first decoding step and every
change above ~0.05 garbles.

---

## 6. The measurement

**Same protocol as §6.36, so the numbers are comparable — that section is the "before" and it was
taken on this revision:**

```
prompt:      "Write a short paragraph about the ocean."
max_tokens:  128, temperature 0, ignore_eos true
baseline:    66.35 / 66.43 / 66.10 s wall   (§6.36, live server at 914fe4ae32)
             1.929 / 1.927 / 1.937 tok/s  ->  518.4 / 519.0 / 516.4 ms/step
target:      ~20 ms/step, 50 tok/s
```

**Three outcomes, each of which is a finding worth writing down:**

1. **≈10-20 ms/step.** The plan is right. Record it, then attack the residue (§7).
2. **≈50-150 ms/step.** The replay works and the per-step `copy_to` (5e's N) or a residual host
   round-trip dominates. Re-read the census with `SGLANG_HPU_DSV4_OP_CENSUS=1` and
   `..._CENSUS_MODE=decode` — the question becomes which host work survived the capture.
3. **≥500 ms/step.** The graph is replaying but nothing got cheaper. That would mean the step's cost
   is not where the profile says it is, and the profile — not another code change — is the thing to
   re-measure first.

**And the honest prior:** this is a mode switch through an abort that three earlier sessions could
not explain, in a frontend that is not ours (§6.22 called it a blind spot after two levers were
exhausted). **I would not promise 50 tok/s.** What I am confident of is narrower and still worth
the work: **1.93 tok/s is not a device limit** — the device sits at 1.7-4 %, and per step the host
burns 2.03 CPU-seconds against 0.50 seconds of wall (§6.36) — so whatever the real ceiling is, it is
not this one.

---

## 7. If the replay lands, what is left

**Only worth planning after §6 reports.** The candidates, in the order the measurements would rank
them: the `copy_to` tensor count from §5e; the residual per-step host work the census shows outside
the graph; and the extend path, which stays un-captured because `_require_isolated_captures`
(`capture.py:243`) refuses the two programs in one process — a collision over the native KV
norm/RoPE arguments that is still unexplained (§6.21).

**One thing worth checking before any of those, because the run will already show it:** in lazy mode
`moe.py:879` skips the nested `_compiled_mxfp4_moe` and calls `_fused_mxfp4_moe` directly — "the lazy
frontend registers the operator itself, and an enclosing capture compiles the node it emits". That is
a *simpler* MoE path than the eager one the baseline runs, so a lazy replay may differ from the
eager baseline in more than the launch count. If `lazy_replay` comes up coherent and much faster, the
MoE change is a second candidate explanation alongside the graph and should be separated before the
result is attributed to the replay.

---

## 8. Out of scope here

The AOT recipe path (`devtools/hpu/aot/`, `dsv4/aot_step.py`) is a separate track with its own
findings: the direct launch is blocked at `synStatus 30` (two tensors in one section given the same
or overlapping address, `inproc_compile.py:302`), `external: true` is genuinely rejected
(`synNodeCreateWithId → 1`), and `synLaunchExt` exists only in builds that cannot compile on this
driver. **`aot_step_configured()` (`capture.py:693`) still wins the selection when its three stage
recipes are named**, so nothing in this plan disturbs it.

**Housekeeping, not part of the plan:** the files in this directory are `.md` in a Mintlify tree that
requires `.mdx` with `title` frontmatter and a `docs.json` entry (`docs/AGENTS.md`); today they are
hidden from the sidebar and from `mint validate`.

**Pre-existing test breakage, recorded so it is not mistaken for this work's:** four HPU test files
fail to collect because they import `sglang.srt.hardware_backend.hpu.launch`, a module that has never
existed at that path in this repository's history (`test_gaudi_v41_{gate_report,launch,parity,simulate}.py`);
the working launcher is `devtools/hpu/launch.py`. Fifteen further failures
(`test_gaudi_v41_triton_kernels.py` 12, `test_gaudi_v41_native.py` 2, `test_gaudi_v41_ep_layout.py` 1)
are identical in number and file at `914fe4ae32`, so they are not regressions — the same run gives
15 failed / 276 passed at the parent and 15 failed / 285 passed here.
