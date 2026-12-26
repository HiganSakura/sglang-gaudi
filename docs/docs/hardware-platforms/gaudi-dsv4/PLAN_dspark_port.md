# Plan: DSpark on Gaudi2 (DeepSeek-V4.1-Flash, TP8, `devtools/hpu/serve.sh`)

> **Target correction, added later. The target statement below is withdrawn; the port plan is not.**
> See `STEP_LATENCY_NOTES.md` 6.288.
>
> **"The step does not need to get faster; it needs to emit five tokens" is wrong, and the reference
> refutes both halves of the arithmetic it rests on.**
>
> 1. **Every absolute throughput number 1Cat publishes is DSpark *off*.** Its evidence file reads
>    `Hardware: 4 x Gaudi2, TP2 x PP2, DSpark off / Mean: 12.293018 ms/token (81.347 tokens/s)`
>    (`evidence/20260921_dsv41-unified-full-accel-e2e/REPORT.md:5-18`); the 73.50 tok/s candidate record
>    is DSpark off too (`docs/benchmarks/deepseek-v41-candidate-20260921.md:11`). So the 50-80 band was
>    never speculation's to claim.
> 2. **Where 1Cat does measure DSpark, it is worth ~1.42x, not 5x** - "latency down 29.7 %" on the C6
>    transaction, 28.5 % on post-TTFT decode, and ~0.8 % *slower* on a full request including prefill
>    (`docs/benchmarks/deepseek-records.md:9-15`). The same page states that **C6 "does not mean six
>    output tokens are accepted every round"**, which is exactly the reading `14.65 x 5` made.
>
> `STEP_LATENCY_NOTES.md:48` and 6.13 both had this right before 6.167 asserted the opposite.
>
> **What survives:** everything below as a *port* plan - the inventory, the phases, the risks. What does
> not is the throughput argument. DSpark here is a multiplier on a step that is still ~5.5x the
> reference's on twice the cards, and the number to beat is 1.42x. Finish the port - it is one function
> from its first token (6.287) and it is the only way to measure the acceptance rate - then re-derive
> the target from `accepted / step-growth` measured, not from a verify width.

**Target: 50-80 tok/s per-stream, decode-only.** The mechanism is measured, not guessed: 1Cat-vLLM
reaches that band with **five speculative tokens per step**
(`vllm_gaudi/entrypoints/deepseek_v41.py:414`, `--speculative-config
{"method":"dspark","num_speculative_tokens":5}`). This tree's single-token decode is **14.65 tok/s at
68.241 ms/step**, and `14.65 x 5 = 73`. **The step does not need to get faster; it needs to emit five
tokens.** (STEP_LATENCY_NOTES.md 6.167.)

**vLLM is not the answer** - the user reports it is quadratically slower as the message history grows, so
the serving path stays in this tree. **That also fixes the benchmark: the number that matters at the end is
multi-turn, not single-turn** (6.167 note).

## What is already here (6.168-6.170)

| | |
| --- | --- |
| the algorithm | `speculative/dspark_components/` (config, draft, draft_sampler, kv_inject, verify, planner, sps, sts, block_accept_estimator, observability), `dspark_disaggregation.py`, `dspark_worker_v2`, `models/deepseek_v4_dspark.py`, `models/dspark.py` |
| 5 of 8 kernel modules | **device-neutral already** - triton gated on `inputs_on_cuda`, `torch` path otherwise |
| the attention width | **already fits** - `geometry.py:31 NATIVE_WORK_TOKENS = 6`, `attention.py:372 positions.numel() <= NATIVE_WORK_TOKENS`; five verify tokens plus the bonus is exactly six |
| HPU side already wired | `overlap_utils.py`'s confidence relay, gated on `algo.is_dspark()` - dead code today |
| the refusal | `deepseek_v4_hook.py` - provenance is **"not ported yet and fail closed"** (`attention.py:9-13`, `dsv4_backend.py:12-14`), i.e. a backlog, **not** a measured impossibility like the EP4 guard (6.162) |

**Missing:** Gaudi coverage in the dspark model/verify path (a `grep` for `hpu` over
`models/deepseek_v4_dspark.py` and every `dspark_components/*.py` returns nothing), the three triton-only
kernels, and the draft/KV plumbing.

## Phases

### Phase 0 - prerequisites, no hardware

1. Pull the host to head; **confirm the guard override (`792aa15e16`) is present**, since the host repo was
   found behind at `bff4d96` (6.172).
2. **Where the draft weights come from - ANSWERED (6.173), and favourably.**
   `/data/DeepSeek-V4.1-Flash/model.safetensors.index.json` has **96,085 tensors, of which 2,401 are
   `mtp.*`** - `mtp.0.hc_attn_base`, `mtp.0.hc_ffn_base`, `mtp.0.hc_attn_fn`, ... - and `mtp` is a top-level
   prefix alongside `embed`, `head`, `layers`, `norm`. **The checkpoint carries the MTP head, so no weight
   conversion is needed** and the risk this plan called its biggest unknown is retired. There is no
   `nextn`/`draft`/`dflash`/`dspark` prefix, so the head is `mtp.0`. (The checkpoint is also multimodal -
   `vision`, `aligner`, `image_*` are present - which is worth remembering when loading selectively.)
3. Confirm the CLI shape this tree expects for dspark: `--speculative-algorithm dspark`,
   `--speculative-num-steps`, `--speculative-num-draft-tokens`, `--speculative-eagle-topk`
   (`SpeculativeAlgorithm.DSPARK` exists at `spec_info.py:41`).

### Phase 1 - make the launcher accept it, and read the first failure

Boot with `SGLANG_HPU_DSV41_SPECULATIVE=1` plus the dspark args, on the working lazy configuration.
**Verify the launcher actually started** - once already this session a boot that was assumed to have run had
never launched (6.172), and a silent absence was read as a failure.

**Deliverable: the first failure text, correctly attributed** - config rejection, missing draft weights,
kernel import, or a device error.

### Phase 2 - the five device-neutral modules

Walk each of `dspark_accept`, `dspark_verify_window`, `dspark_draft_model`, `dspark_attn_metadata`,
`dspark_schedule` on HPU and confirm `inputs_on_cuda` is false and the `torch` path is taken.
**Cheapest thing to be wrong about, so it goes first.**

### Phase 3 - the three triton-only kernels

`fused_kv_write` (`_fused_kv_norm_rope_write_kernel`), `commit_swa` (`_committed_swa_locations`),
`sharded_greedy` (`_sharded_greedy_partial_kernel`). Each needs an HPU implementation **or** a PyTorch
fallback added behind the same `inputs_on_cuda`-style dispatch the other five use. **This is the only
genuinely new code in the port.**

### Phase 4 - the attention path for a five-token verify

**Not a width problem** - `positions.numel() <= NATIVE_WORK_TOKENS` already covers six. The questions are
the verify mask, the draft KV injection, and whether the single-sequence orchestrator needs anything a
5-position decode does not already have. **If Phase 0's finding about the draft is unfavourable, this is
where the cost lands.**

### Phase 5 - the captured step graph

`_StepGraphReplay` captures the one-token decode loop (`capture.py:844`). The verify forward has a different
shape and must be captured too, or run uncaptured at host cost. **Expect the unbound-`hpu::input` class of
failure here (6.144): a new graph shape is exactly what surfaced it before.**

### Phase 6 - TP8 single-stage vs 1Cat's TP2 x PP2

This tree refuses pipeline parallelism. **Decide and record whether the draft and target share a rank on
TP8**, rather than assuming; 1Cat's layout is not available here.

### Phase 7 - measure

Paired, same prompt, same token count, same flags. **Gate every claim on `2+2=` and `8 // 2 =`** (the drift
budget is ~0.03 at the first decoding step; above ~0.05 garbles). Report **per-stream decode-only tok/s**
against the 14.65 baseline, and at the end **re-measure multi-turn**, since that is where vLLM loses and
this tree should win.

## Risks, stated up front

* **The draft weights are the biggest unknown** (Phase 0.2). If the checkpoint has no MTP head and 1Cat's
  `dsv41_prepared` layout is what supplies one, this port needs a weight-conversion step this plan has not
  scoped.
* **`_StepGraphReplay` capture of a new shape** is the most likely place to hit the graph-construction defect
  that blocked the accumulation pool (6.144) - **and that one is still unsolved.**
* **Speculative decoding is not free**: five verify tokens lengthen the step. The arithmetic assumes the
  step stays near 68 ms; if it grows to 100 ms, five tokens still gives ~50 tok/s, but that must be measured
  rather than assumed.
* **The existing baseline is verified and must not regress**: 68.241 ms/step, canaries correct, all changes
  opt-in and off by default.
