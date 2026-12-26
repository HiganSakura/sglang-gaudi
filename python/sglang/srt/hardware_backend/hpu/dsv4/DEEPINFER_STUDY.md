# DeepInfer's decode path, read against the Gaudi TP2 x PP2 serving of DeepSeek-V4.1-Flash

Source: `../DeepInfer` (DeepSeek's released inference engine, ~9.5k lines of Python plus a C++ scheduler),
read on 2026-10-28.  Nothing here was run; every claim is a code reading, with the file named.

## 1. What DeepInfer is

- One engine per data-parallel rank, attention DP, MoE expert-parallel (EP8 on a node, EP64-128 for decode in
  production), no TP and no PP (`doc/inference_deployment_qa.md`: "TP and CP are not used for now").
- NVIDIA SM100 and Ascend 950 only.  The second platform plugs in through `platform.py` (`PlatformGPU` /
  `PlatformNPU`), an import hook that rebinds `torch.cuda` names (`npu_ops/patch_imports.py`), TileLang kernels
  built per backend (`tilelang_ops/{cuda,asc}`), and a graph runner that on NPU "only has instantiated graph".
- Decode is served with MTP (nextn=5 by default) and the whole model forward is one CUDA graph per batch size.

## 2. One decode step, as DeepInfer runs it

`LLMEngine.step` (`engine/llm_engine.py:860`) -> `Worker.execute_model_step` (`worker/worker.py:89`):

1. **schedule(N)** in C++ (`csrc/engine/scheduler.hpp:_schedule_decode`): admit prompted sequences, sort running
   by output length, append one block per sequence if the block boundary was crossed (`_append_slot`), preempt
   if blocks run out, produce `SchedulerOutputs` and a list of `SequenceMetadata` from an object pool.  No
   tensors are built here.
2. **forward(N)** (`ModelRunner.execute_main_model`, "must NOT contain any cuda synchronize"): pick the graph
   for `total_q`, fill that graph's *pinned CPU source tensors* with the step's metadata
   (`_prepare_input_tensors(..., out_dict=graph.input_metadata_source)`), replay.  The host-to-device copies of
   the metadata are **inside the captured graph** (`cuda_graph_runner.py:_run_model`, `recursive_copy_` captured
   with the forward), so one replay is one submission for copies, embedding, all layers, mHC, final norm.
3. **post-process(N-1)**: `sample_end_evt(N-1).synchronize()` - the only device wait in the loop - then the C++
   `scheduler.process_outputs` appends tokens, checks stop conditions and builds `RequestOutput` pointers.
4. **sample(N)** (`execute_sample`, also sync-free): the sampler kernels, the MTP draft, and non-blocking
   device-to-host copies of the few scalars the CPU needs next step; records `sample_end_evt(N)`.
5. The step's post-process is **deferred to step N+1** (`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`, on by default
   for NORMAL and COMPLETION engines), so while the device runs forward(N)+sample(N) the CPU runs
   post-process(N-1) and schedule(N+1).

The sampled ids never go to the host for the next step.  `prepare_token_ids_zos`
(`model_executor/input_metadata/prepare_tensor_input_zos.py:181`) gathers them on the device from the previous
step's `sampled_token_ids_gpu` through a `remap` (current row -> previous row, -1 for a fresh sequence whose ids
come from the CPU), and the same kernel assembles the engram n-gram token windows
(`gather_engram_tokens_zos`).  The CPU's per-step contribution is `prepare_zos_inputs` (`csrc/engine/zos.cpp:142`):
three pinned int32 vectors (remap, seqlens_q, seqlens_k) plus the compact block tables.

Everything else the attention needs for the step is derived **on the device, once per step, for all layers**:
`prepare_v4_decode_metadata` (one TileLang kernel, one CTA per sequence) turns (seqlens, compact block tables,
state slots) into positions, context lengths, the compressed-key index ranges per ratio, the SWA ring slots,
the store slots for the new compressed keys, and the expanded block tables.  `InputMetadataV4.compute_attn_info`
then expands the per-ratio index tensors once and the layers share them through
`flash_mla_sched_meta_dict` / `mlp_relu_schedule_metadata` keyed by attention configuration.

Inside the layers nothing is per-step host work: the mHC post + pre + RMSNorm + FP8 cast is one `mega_mhc`
kernel (`v4_modules/hc.py:_mega_mhc`), the MoE gate + dispatch + experts + combine is `mega_moe`
(`v4_modules/mlp.py:mega_moe_forward`, DeepEP inside the graph), the compressed-KV update is
`compress_and_update_state_decode` + one fused norm/rope/cast/store kernel (`v4_modules/compress.py`), the
indexer top-k is two DeepGEMM calls plus `convert_kv_index` (`v4_modules/index_attn.py:_topk_decode`).

Sampling is one `fused_sample` kernel per step (temperature/top-p/top-k/seed per row from pinned inputs built in
C++, `csrc/engine/prepare_sample.cpp`), with MTP verification fused around it.

A startup `profile_decode_perf` (`worker/model_runner.py:562`) times each captured graph size with events and
caches the curve on disk; the scheduler uses it (`csrc/engine/mtp_varlen.hpp:schedule`) to choose how many draft
tokens to verify per step so that tokens-per-second, not steps-per-second, is maximised.

## 3. Where our Gaudi decode step stands against that (one request, sections 471-472)

| | DeepInfer | sglang-gaudi today |
|---|---|---|
| submissions per step | 1 graph replay + 1 sampler launch group | ~920-989 native commands per stage + ~290 eager torch ops per stage |
| next ids | stay on device, remap kernel | device token send/recv between stages (pull), plus a host copy for the scheduler |
| metadata per step | 3 pinned vectors + compact tables; expansion on device in one kernel | per-row host bookkeeping, page tables from a host copy (472), SWA slots from the mirror |
| host/device overlap | CPU one step ahead, one event wait per step | stage 0 host runs ~6 steps ahead (pull); stage 1 host waits ~8 ms a token for its own step |
| residual mixing (mHC) | one `mega_mhc` kernel per sub-layer | native plans with ~43 host-visible stats/post ops per step |
| sampling | one fused kernel | ~30 eager ops after the native replay |
| per-token critical path | device time of one graph (+ EP comm inside it) | stage 0 device + token hop + stage 1 device + proxy hop: 14.1 ms, of which the last stage's own device work is 5.1-5.7 ms and the rest is the first stage plus the two hops (milestones, 472) |

The structural difference is PP: DeepInfer never pays a cross-device hop per token because one rank holds all
layers; we pay two hops plus whatever idle the two stages leave between them.  Within a stage, the gap to
DeepInfer is the number of submissions and the host-side derivation of per-step metadata.

## 4. Transfers, in the order they pay

1. **Device-resident next ids, no host roundtrip on the token path.**  Already partly there (the device token
   send after `sample`).  What DeepInfer adds: the first stage's step should take its input id from a device
   buffer that the previous step wrote, with a `remap` for the row order, so that no per-request host list is
   involved in the launch.  On our path this removes `FutureMap.stash` + `resolve_forward_inputs` and the
   `_pp_pinned_ids` copy from the per-token work, and lets a 2-row microbatch be launched before both ids are on
   the host.
2. **One device-side metadata kernel per step.**  Replace `_publish_slots` / `decode_slots.allocate` /
   `translate_loc_from_full_to_swa` / the SWA ring slot arithmetic with one TPC kernel that takes (seq_lens,
   compact page tables, state slots) and writes positions, SWA ring slots, page tables and the compressed-key
   store slots for every row.  The host sends the compact tables only when a page is added (as 472 already does
   for the page tables).  This is the "zero-overhead" half that does not need the CUDA graph.
3. **Deferred post-process.**  Our scheduler already overlaps (overlap schedule / future map); the PP loop does
   not: the last stage waits for its own step before sending the output, and the first stage waits for that
   output before bookkeeping.  DeepInfer's shape - process step N-1's result after launching step N, behind one
   event - is what `_pp_take_deferred_result` should become on both stages, with the device token as the only
   per-token dependency between them.
4. **Fused sampling.**  One kernel for greedy/temperature/top-p/top-k from pinned per-row parameters (DeepInfer's
   `fused_sample` is TileLang; on Gaudi it is a TPC kernel or a captured sub-graph).  Removes the ~30 eager ops
   after the replay on the last stage and the `copy_` chains they drag along.
5. **Batch-size graphs with the copies inside.**  DeepInfer captures one graph per batch size with the pinned
   source tensors' host-to-device copies inside the capture.  Our native stage graph already fixes its
   addresses (`work_state`); the equivalent is to make the per-step pinned staging the *source* of those fixed
   addresses and let the replay's first commands be the copies, so a step is one submission after the metadata
   kernel.  This is the step that gets a stage from ~1000 commands to one, and it is the precondition for the
   N=2/N=4 microbatch pipelining to pay.
6. **A measured decode curve at startup.**  Time each captured bucket (rows 1, 2, 4, 8) once at boot and keep it
   on disk; use it to decide the microbatch split (two 1-row microbatches vs one 2-row batch) instead of the
   fixed `pp_loop_size`.

Not transferable as-is: EP64 Wide-EP (we run EP1 inside TP2), DeepEP and DeepGEMM kernels, MTP (no draft head
on the Gaudi path), YoCo bounded replay (prefill-side; relevant to the tiered cache's SWA store at 128-token
boundaries, see `EXPERT_RESIDENCY_PLAN.md`), the C++ scheduler itself (our scheduler is shared with the rest of
sglang; the per-step cost there is not the bound today - stage 1's wait is).

## 5. What the study changes in the decode plan

- Step 2 of the plan (recover the single stream) is not a glue problem on the host - 472 showed the host issue
  shrinking and the wait growing by the same amount.  It is the per-token chain stage0 -> hop -> stage1 -> hop,
  and within each stage the submission count.  The next measurement is the first stage's own device span
  (milestones on both stages, in flight), to split the 8.5 ms between the first stage and the two hops.
- Steps 3-4 (pipelining, batched attention) need transfers 1, 2 and 5 first; without them each extra row costs
  another host launch rather than a wider graph.
- The tiered cache's SWA store matches DeepInfer's `StateBlock`: SWA state by slot, stored only at 128-token
  multiples, 20 layers x 134 tokens x 528 B per sequence (`worker/cache_engine.py:StateBlock`), transferred
  prefill -> decode with the block KV.  Our host tier already keys the SWA store by slot; the 128-boundary
  store rule is the piece to copy for the disk tier.
