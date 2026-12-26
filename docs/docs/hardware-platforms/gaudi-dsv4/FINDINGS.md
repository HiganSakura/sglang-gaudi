# Findings

**Every claim here was measured on `gaudi-host` during this work.** Where a claim is an
inference rather than a measurement it says so. Where an earlier document in this tree
contradicts something here, this file is right and See `FINDINGS.md` for what is superseded.

---

## 1. The platform

**Driver `1.24.1-b336d5e`; the seven `habanalabs-*` packages are `1.24.1-482`.** Eight Gaudi2
AIPs, 98304 MiB each, all reporting `Operational` with clean ECC.

**`sudo hl-smi -r -i <pci>` resets an AIP and restores raw DMA.** Before a reset,
`synMemCopyAsync` faulted the device on the second transfer at every chunk size and from both
directions. After one:

```
copy 1 -> 0
copy 2 -> 0        <- the transfer that faulted the device, every time, before
SURVIVED
```

**The eight `Volatile UnCor-Events` counters are unchanged by that reset** (48, 24, 25, 49, 51,
49, 25, 25 before and after), so they are not the cause and not actually volatile.
`ARCHIVE.md`'s recommended action was right and its inference from those counters was not.

**Every AIP reports `Volatile Uncor-Events` between 24 and 51 and still computes correctly**
(`torch.ones(4).sum() == 4.0` on a fresh process).

## 2. The runtime

**Four Synapse installations existed; three are now in
`/opt/trash-faulty-runtimes-20261010` (687 MB).**

| directory | size | built | missing siblings | `synLaunchExt` |
| --- | --- | --- | --- | --- |
| `/usr/lib/habanalabs` | 62 MB | 2026-07-08 | none | **absent** |
| `/opt/dsv41-runtime-staged/lib` | 67 MB | 2026-09-26 | `libSynapseMme.so`, `libTPCFuser.so`, `libComplexGuid.so` | present |
| `/opt/1cat-vllm/lib` | 67 MB | 2026-09-26 | the same three | present |
| `/opt/synapse/synapse_release_build/lib` | 67 MB | 2026-10-07 | everything but `libSynapse.so` | present |

**Only the system runtime is complete and matched to the driver, and `json_tests` links it.**
`/opt/synapse/latest` is a link farm, and its `libSynapseMme.so` is a symlink to the system one —
so it is not a fifth runtime.

**`/opt/habana-runtime-1.24.1-482/lib` is a pinned copy**: 42 libraries, 35 ELF files with
`RPATH=$ORIGIN` set by `patchelf 0.18.0`. `ldd` reports **0 references to
`/usr/lib/habanalabs`** and 7 to the pinned directory. It initialises, acquires, allocates and
deserializes. `SGLANG_HPU_SYNAPSE` overrides it; `aot_recipe` falls back to the system path.

**The 67 MB builds export `synLaunchExt` and return `26` (`synFail`) from `synGraphCompile` on
this driver**, after creating all 38 sections, 38 tensors and 24 nodes. Giving one a complete set
of sibling libraries does not change it, so it is a build/driver mismatch, not a missing file.

## 3. `synDeviceMalloc` and the allocator

**`synDeviceMalloc` works on the system runtime.** In a bare process:

```
synInitialize -> 0    acquire -> 0  dev 0
malloc(1048576) -> 0  0x10016001780c8000
malloc(4096)    -> 0  0x10016001781c8000
malloc(64)      -> 0  0x10016001781c9000
meminfo -> 0   free 101600944064  total 102106132480
```

**The `26` that earlier rounds reported is a property of the process, not the runtime.** The
deciding variable is `LD_PRELOAD` of `libSynapse.so`, which puts one instance on `RTLD_DEFAULT` so
the extension and the ctypes handle bind the same Synapse:

```
without LD_PRELOAD:  raw malloc -> 0, then the process aborts at the extension import
with    LD_PRELOAD:  raw malloc 0, extension imports, raw malloc 0,
                     extension probe reports device_malloc 0, raw malloc 0,
                     torch imports, raw malloc 0
```

**The extension's `probe` does not acquire the device.** It assumes one is acquired and reports
`26` otherwise. Initialising and acquiring through the preloaded handle first is what makes it
answer `0`.

**The extension has no `DT_NEEDED` on Synapse or torch** — only `libstdc++`, `libgcc_s`, `libc`.
Everything else resolves at load time, which is why `LD_PRELOAD` is required and why removing
`HPUStream.h` from `aot_launch.cpp` mattered (see §5).

**`ctypes.CDLL(path, mode=RTLD_GLOBAL)` is enough** — `LD_PRELOAD` is not strictly necessary if
the library is loaded globally first.

## 4. Recipes: what a caller can and cannot do

**`external: true` is rejected.** `synNodeCreateWithId` returns `1` (`synInvalidArgument`) for a
graph whose node inputs or outputs are external tensors. This is `README.md` rule 1 and it is
correct.

**`external` and a section are mutually exclusive:**

```
external + synTensorAssignToSection      -> synTensorAssignToSection(a_qr, 36): 1
external, no section                     -> synNodeCreateWithId(...): 1
```

**There is no third state.** A tensor is either section-owned and not external, or external and
cannot be built into a node.

**`synTensorSetHostPtr` returns `26` (`synFail`) with no section.** It needs a **const** section —
`inproc_compile.py` records this at line 289: *"A const tensor needs a const section.
`synTensorSetHostPtr` returns `synObjectAlreadyInitialized` (5) against an ordinary one."*
Measured here as `26`. **So a section-free graph cannot be built on this runtime**, which means
`declared_add.py`'s documented "host pointers, no section, no workspace" model does not apply here
( See `FINDINGS.md` for what is superseded.

**`synSectionCreate`'s `sectionDescriptor` is `"Deprecated - should not be used"`**, per the
header. `synSectionSetGroup` sets a group id in 0..255, not ownership.
**`synSectionSetPersistent` is the ownership flag** — the header calls it *"whether a memory
section is managed by the application"* — and `inproc_compile.py` already sets it `True`.

**`synSectionSetRMW` was emitted into the declaration and never read.** It is now wired in
`inproc_compile.py`; it does not change any outcome and cannot be combined with `external`.

**`synFailedSectionValidation` (30) means two tensors in the same section were given the same or
an overlapping address.** `inproc_compile.py:302` records this and cites the vendor's
`test_recipe.cpp` (`CHECK_SECTION_OVERLAP_CHECK`), which duplicates
`launchTensors[3].pTensorAddress = launchTensors[2].pTensorAddress` to produce it.

**`synRecipeSectionGetProp` answers for const sections only**, before or after a launch. The user
sections return non-zero for both `SECTION_SIZE` and `SECTION_DATA`.

**The runtime places the large const sections on the device at deserialize.**
`weights.wq_a` at `0x747eaa800010`, `weights.wkv` at `0x747eaa200010`, `weights.wq_b` at
`0x747ea9600010` — from `downloadConstSectionDataToDevice`, before anyone asks. The small const
sections stay in host buffers.

## 5. What the direct launch achieves

**Everything below the launch works, and each piece is measured:**

```
reset restores raw DMA          synMemCopyAsync twice -> 0, 0
compile (system runtime)        0, recipe 331905472
serialize with real weights     synRecipeSerialize -> 0, 31,070,274 bytes
deserialize (bridge-free)       synRecipeDeSerialize -> 0
driver arena                    48 chunks of 4 MiB at 0x10016001780c8000
const transfer                  30,987,904 B in 13 sections, 0 failed chunks
synRecipeSectionHostBuffersClear(13) -> 0
launch                          synLaunchWithExternalEventsExt -> 0   (entry 2, confirmed)
```

**And the caller's arena is live**: `h` is written by hand and reads back `nonzero=64/64` with
`first6=[16128, 16129, 16130, 16131, 16132, 16133]`; the staged const weights read back at
`nonzero=64/64`.

**But no computed output reaches the caller.** `a_qr`, `a_projected`, `a_projected3`, `a_query`
and `a_kv` are zero after a successful launch. **And the recipe's own memory is zero too:**

```
interposed synDeviceMalloc named its two allocations:
  125829120 B at 0x1001600166000000
  176160768 B at 0x100160016d800000
scanning both after a successful launch: 0 non-zero blocks of 1 MiB each
```

**The vendor's own launcher does not execute a serialized recipe either:**
`json_tests recipe --recipe-file` reports `data iteration: 0 (metadata only)` and finishes two
iterations in 0.065 ms.

**Eliminated, all reaching `30` or a silent no-op:** per-tensor addresses; section bases; base
plus offset; recipe addresses for non-external tensors; the mixed split; by-name ascription
(`flags = SYN_FLAGS_TENSOR_NAME`); a NULL workspace; a real workspace; all 37 tensors; the five
external only; the 24 non-const only; a bare `0..n-1` id sequence; one shared section holding all
five outputs at distinct offsets; and no persistence.

## 6. What the bridge does

**The bridge compiles and launches recipes correctly, and its launch call was captured by
interposing `synLaunchWithExternalEventsExt` during a `torch.compile`:**

```
[synLaunchWithExternalEventsExt] n=3 ws=0x0 recipe=0x716b14039f10
    id=0xFFFFFFFFFFFFFFFF (INVALID), id=0, id=1
    addr=0x1001600178188080, 0x10016001780c8080
```

**Three things from it:** it uses the same entry point; it passes a **NULL workspace**; and
**tensors 0 and 2 share one address**, so its recipes pack several tensors into one section. The
first two were reproduced in this tree's recipes and neither changes the outcome. **`n = 3` for a
three-tensor graph is the one property not reproduced** — the bridge's recipes are small per-op
graphs from `torch.compile`, while these are hand-built declarations for a whole layer with 33
sections and 24 nodes.

## 7. Host step costs, measured

**From `ARCHIVE.md`**, measured by adding steps one at a time to the driver's layer loop:

| layer loop | 8 layers | per layer |
| --- | --- | --- |
| index + KV + three stages | 25.5 ms (4 layers) | 6.4 ms |
| + the router on the host | 110.5 ms | 13.8 ms |

**The host router adds 7.4 ms per layer** — ~300 ms at forty layers, against ~250 ms for every
recipe in the step combined. The logits are a `(1, 5120) x (5120, 384)` matvec, 2 MFLOP, with the
activation crossing back as f32, on one CPU thread, per layer, per token. **Those logits belong in
a recipe**; only the top-6 over the result needs host code.

**Not measured *in that driver loop*:** the embedding gather; the head's argmax over 129280 f32;
the cache readbacks the index path needs; and the host steps in the JIT baseline.

> **This section's number does NOT transfer to the served path, and the served path is what
> matters.** `STEP_LATENCY_NOTES.md` §6.11 measures one steady served decode step phase by phase:
>
> | phase | us |
> | --- | --- |
> | `recv` | 454 |
> | `sched` | 1144 |
> | `dispatch_us` (the model forward) | **267 949** |
> | `drain_us` (`torch.hpu.synchronize`) | **33 518** |
> | `result_us` | 4057 |
> | `glue_us` | 8 |
> | `wall_us` | **307 428** |
>
> **Everything outside the forward is 5 961 us — six milliseconds — so the plan's "~1 s outside
> forward" does not exist.** The 7.4 ms router figure came from the standalone driver's layer loop,
> which is a different machine.
>
> **§6.36 then re-measured the same thing on the server that is actually up, and it disagrees.**
> That server is this revision, and it reports **`wall_us` 502 350 with `dispatch` 235 049 and
> `drain` **257 391** — eight times §6.11's drain, because it sets
> `PT_HPU_EAGER_PIPELINE_ENABLE=1` and dispatch returns before the work is done. **Read
> `dispatch + drain`; the split between them is a property of the flags.** Throughput: 1.93 tok/s,
> 518 ms/step, three runs agreeing to 0.5 %. **Where §6.11's tree and this one differ, §6.36 wins —
> and neither of them contains the router figure.** See `STEP_LATENCY_NOTES.md` in the source tree,
> which is the real latency record in this repository.

## 8. Serving

**`devtools/hpu/serve.sh` serves correctly on eight Gaudi2 at TP8**, verified repeatedly:

```
"The capital of France is **Paris**."    finish_reason: stop
```

**Measured 1.93 tok/s warm on the server that is up** — 128 tokens in 66.35 / 66.43 / 66.10 s, three
runs, with its full environment and phase split in `STEP_LATENCY_NOTES.md` §6.36. *(An earlier
version of this section recorded 1.41 tok/s from 24 tokens in 17.06 s; both are warm server
measurements, and §6.36 is the one with the deployment's environ attached, so it is the one to
quote.)* **The vendor recipe cache is active** (`PT_HPU_RECIPE_CACHE_CONFIG`) and grows during
requests (259 → 286 entries), but a populated cache does **not** remove the cold start: the first
request after each process start still costs ~52 s.

**Both `sglang` and `1Cat` use the bridge.** `1Cat`'s tree carries the same incomplete 67 MB
`libSynapse.so` that will not compile here, so its working path is `torch.compile` too. The
direct-launch path is this project's own attempt and no other implementation takes it.

## 9. Corrections to things this tree previously claimed

**Each of these was written by an earlier round of this same work and read only after rounds of
re-derivation.** See `FINDINGS.md` for what is superseded.

* **Six wrong root causes were committed**: the capability split; `allocateRecipeMemory` in
  `synLaunch`; `persistence`; that `external: true` "was never rejected"; that `tensorSize` must
  be zero for the Ext launch; and that the target runtime was the 67 MB staged build.
* **A file was cited that does not exist.** `STEP_LATENCY_NOTES.md` appears in earlier narration
  and is not in the tree. The real document is `ARCHIVE.md`, and the `<100 ms/step` gate
  attributed to the former is not recorded anywhere in this repository.
* **`devtools/hpu/aot/aot_step_driver.py` was deleted.** Its 40% error rate was in the driver, not
  the integration, and chasing it consumed many rounds.
* **`declared_add.py` used `add_f32`, which is not a GUID.** Fixed to `add_fwd_f32`. `README.md`
  line 259 also says "The GUID is `add_f32`" and contradicts line 103 of the same file, which uses
  `add_fwd_f32`. Correcting the GUID does not fix that script; it still returns `26`.
* **Two host-arena paths were dead code.** `--hostmalloc-arena` and `--host-arena` had never
  executed, because `_chunks` took `_host_arena.value` — an `int` from `synHostMalloc` but
  `bytes` from the `synHostMap` path's `create_string_buffer`. Fixed; both now run and both reach
  `launch: 30`, because both still create 38 sections.
