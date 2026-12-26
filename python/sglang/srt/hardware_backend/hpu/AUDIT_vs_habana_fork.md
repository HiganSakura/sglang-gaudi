# HPU backend audit: this fork vs. Habana's official SGLang fork

Scope: the in-tree Gaudi/HPU support in this repo, audited against Habana's
official SGLang fork along the axes requested in the review note
(`hpu_attn_backend.py`, `hpu_utils.py`, `hpu_graph_runner.py`,
`hpu_communicator.py`, plus bucketing, `vllm-hpu-extension` reuse,
`ModelRunner`/`ForwardBatch` HPU fields, CPU/HPU placement, HPU fallbacks, and
upstream drift).

The document has two parts. Sections 1-10 are the module-by-module porting
comparison. Section 11 is the quality assessment: whether the code that exists
on either side is any good. The 20-item "SGLang -> Gaudi upstream port"
checklist is the framing for both; item numbers below refer to it.

## Sources audited

| Side | Location | Revision |
| --- | --- | --- |
| This fork (upstream-based port) | `sglang-gaudi` | `488ebcb772` (2026-09-28); section 12 + prioritized actions cover the follow-up commits through `ed18ec37c3` |
| Habana official fork | `../sglang-habana` | `1cd997b3` "sglang-fork content for 1.22.0" |
| Upstream base of the Habana fork | same clone | `886fcbdd` (2025-03-27, sglang upstream `#4764`) |

The Habana fork is a single squashed commit on top of upstream `886fcbdd`, so
its HPU content has no incremental history. This fork sits on upstream `main`
~18 months newer (base `2025-03-27` -> HEAD `2026-09-28`), which is exactly the
drift risk called out in item 10.

Reproduce the file-level comparisons with:

```bash
diff -u ../sglang-habana/python/sglang/srt/layers/attention/hpu_attn_backend.py \
        python/sglang/srt/hardware_backend/hpu/attention/dsv4_backend.py
diff -u ../sglang-habana/python/sglang/srt/hpu_utils.py \
        python/sglang/srt/hardware_backend/hpu/dsv4/state.py
diff -u ../sglang-habana/python/sglang/srt/model_executor/hpu_graph_runner.py \
        python/sglang/srt/hardware_backend/hpu/config.py
diff -u ../sglang-habana/python/sglang/srt/distributed/device_communicators/hpu_communicator.py \
        python/sglang/srt/distributed/device_communicators/hpu_communicator.py
```

## Executive summary

Headline findings, in priority order:

1. **This fork is a model-specific DSv4.1 port, not a generic HPU backend.** It
   shares none of the official paged-attention, bucketing or graph machinery, so
   only the DSv4.1 path can be compared; the generic `torch_native` fallback has
   no official counterpart. (Sections 1-4, 7)
2. **The only subsystem with real parity is the communicator** - HCCL with
   `mark_step` before collectives, semantically identical. (Section 5)
3. **Three smells to resolve before long-context results are trustworthy:** the
   fixed two-page ring with an unvalidated `block_table`
   (`dsv4/state.py:109-113`), the silent per-op torch fallback
   (`dsv4/math.py:21-31`, with 8 of 34 referenced operators validated), and the
   redundant per-layer host syncs (`dsv4_backend.py:226`,
   `dsv4/attention.py:233-236`). The first two are deliberate designs whose
   validation/logging/documentation is the missing piece, not miscomputations;
   the third is a real hot-path cost. See section 11, items 1-3.
4. **The official fork is not a gold standard either:** dense host-built O(n^2)
   prefill bias, per-decode-step CPU one-hot block metadata, string/monkeypatch
   coupling, and zero HPU tests. It is, however, complete (replay + buckets) and
   has been exercised on real hardware. (Section 11)
5. **This fork's engineering is ahead where it counts for a port:** 11
   `register_cpu_ci` test modules, typed native-op wrappers, fail-closed
   construction, and contract validation - none of which the official fork has.
   (Section 11)
6. **Upstream drift is the standing risk:** 2510 files changed under
   `python/sglang/srt` since the Habana base, with one confirmed CUDA-only graph
   default that HPU can still enter. (Section 10)

## 1. Attention backend

Official (`hpu_attn_backend.py`): one generic paged backend for *all* HPU
models. Prefill uses `ops.prompt_attention(impl="fsdpa_impl", ...)` with a
`FusedSDPA` wrapper; decode uses `ops.flat_pa(...)`. Both consume the
`HPUBlockMetadata` tensors on `forward_batch` (`block_list`,
`block_mapping`, `block_groups`, `attn_bias`), reshape for GQA/MQA
(`q.view(1, -1, tp_q_head_num, qk_head_dim)` /
`q.view(-1, 1, tp_q_head_num * qk_head_dim)`), and switch between
`index_select` and contiguous-PA slicing on `use_contiguous_pa`. All kernels
come from `vllm_hpu_extension.ops` (`hpu_attn_backend.py:31-32,110,175`).

This fork: no `prompt_attention`/`flat_pa`. `forward_extend`/`forward_decode`
both delegate to `forward_dsv41_layer`, which drives the native
DeepSeek-V4.1 Gaudi operators (`custom_deepseek_v41_*`, required in
`native.py:33-42`) through `PagedCSA2Attention.forward`
(`attention/dsv4_backend.py:195-254`). The generic pre-projected MLA path is
not implemented and fails closed
(`attention/dsv4_backend.py:244-248`). Generic HPU models use `torch_native`
(`hardware_backend/hpu/utils.py:24-29`, `platforms/hpu.py:59-60`).

Verdict: **intentionally different**, not a port of the official backend. The
official backend is a *generic* paged-attention adapter over
`vllm-hpu-extension`; this fork is a *model-specific* CSA2 path over the native
Gaudi extension. Correct for DSv4.1/C1, but it means none of the official
prefill/decode/GQA semantics are reused, so the audit cannot lean on parity
here. The `torch_native` fallback for non-DSv4 HPU models has no official
counterpart to compare against.

## 2. Paged KV / block metadata

Official (`hpu_utils.py`): `HPUBlockMetadata` owns `use_contiguous_pa`,
`block_list`, `block_mapping`, `block_groups`, `block_usage`
(`hpu_utils.py:28-108`). `init_block_metadata` computes `last_block_usage`
from `slot_mapping`, flattens block tables, pads with `_PAD_BLOCK_ID=0` /
`_PAD_BLOCK_USAGE=1` / `_PAD_BLOCK_GROUP=-1`, applies the decode block bucket,
and one-hot encodes groups in `_set_block_mapping` (`hpu_utils.py:225-241`).
`create_hpu_block_metadata` builds it from the worker batch, including the
decode padding rows (`[_PAD_BLOCK_ID]`) and prefix-page padding
(`hpu_utils.py:292-379`). `max_total_num_tokens` caps the bucket.

This fork: **no `HPUBlockMetadata` and no block metadata tensors at all**
(`rg 'hpu_metadata|block_groups|block_usage|use_contiguous_pa'` is empty in
`python/sglang/srt`). The paged/compressed geometry lives inside the DSv4
state instead: per-source packed caches and page block table in
`dsv4/state.py` (`PAGE_TOKENS=128`, `MAIN_ROW_WIDTH=288`,
`INDEX_ROW_WIDTH=68`), the prefix/main/SWA workspaces in `dsv4/prefill.py`,
and `dsv4/indexer.py` for selection. KV layout is selected by
`dsv4/layout.py` (Gaudi default `v4`, opt-in `v41`), wired in
`mem_cache/kv_cache_configurator.py:1369-1381`.

Verdict: **intentionally different**, and the highest-value place to reconcile
if the two implementations must converge. Official's `slot_mapping`,
decode padding, contiguous-PA and bucket logic have no equivalent here because
this path never builds paged-attention descriptors; the DSv4.1 kernel contract
is a fixed-shape CSA2 workspace instead.

Gap (item 2, resolved): the HPU paged allocator (`allocator_hpu.py:26`) was
only reachable through the hybrid-SWA allocator (`mem_cache/allocator/swa.py:85-86`).
The in-tree allocator factory in
`kv_cache_configurator._build_token_to_kv_pool_allocator` now selects the HPU
class through `_paged_token_to_kv_allocator_cls()` on `_is_hpu` (the two
platform-default `PagedTokenToKVPoolAllocator(...)` constructions), so the
non-hybrid and generic paged paths no longer fall through to the CUDA Triton
alloc kernels. DSv4.1 still takes the hybrid-SWA path.

## 3. Bucketing

Official: full bucket machinery, all env-configurable —
`SGLANG_HPU_PREFILL_BUCKET_{MIN,STEP,MAX}` (1024/1024/6144),
`SGLANG_HPU_PREFILL_PREFIX_BUCKET_*` (128/128/2560),
`SGLANG_HPU_DECODE_BLOCK_BUCKET_*` (128/128/4480),
`SGLANG_HPU_DECODE_BATCH_BUCKET_*` (1/32/128), plus
`SGLANG_HPU_USE_CONTIGUOUS_PA` and `SGLANG_HPU_SKIP_WARMUP`
(`hpu_utils.py:111-152`), the `get_*_bucket` helpers
(`hpu_utils.py:243-291`) and the `(batch, seq_len)` decode bucket product
(`get_decode_all_buckets`).

This fork: **no bucketing**. No `SGLANG_HPU_*_BUCKET_*` variable exists
anywhere in the tree, `find_bucket` is never imported, and there is no padding
of prefill prompt/prefix lengths or decode batch/block counts.

Verdict: **not implemented**. Correctness is unaffected (eager, C1), but HPU
graph performance behaviour will not match the official fork — which is the
note's point 3. This is currently *consistent with* the explicit "no graph
replay" contract (`config.py:9,45,93-98`), so it is only a gap once replay is
enabled.

## 4. HPU graph runner

Official (`hpu_graph_runner.py`): sets `PT_HPU_ENABLE_LAZY_COLLECTIVES=true`
at import (`:44`), wraps the model with `htorch.hpu.wrap_in_hpu_graph`
(`:438`) or `torch.compile(backend="hpu_backend", dynamic=False)` with
regional/leaf compilation (`:449-519`), captures prefill for every
`(prompt_len, prefix_len)` bucket and decode for every
`get_decode_all_buckets(max_block)` pair (`capture`, `:529-557`), builds
`HPUForwardBatch` namedtuple (`:70-110`), dummy prefill/decode batches
(`:294-381`), pads to static shape via `to_hpu_and_pad_1d`, moves block
metadata to HPU at capture time, and replays with `mark_step()` plus slicing
the results back to `forward_batch.batch_size` (`:607-679`).

This fork: **no graph runner**. There is no `hpu_graph_runner.py`, no
`wrap_in_hpu_graph`, no `mark_step` outside the communicator, and no
`HPUForwardBatch`. `HPUSRTPlatform.support_cuda_graph()` returns `False`
(`platforms/hpu.py:68-71`) and the DSv4 backend raises on graph-state
initialization (`attention/dsv4_backend.py:260-268`).

Verdict: **not implemented by design**. This is the single largest difference
and the reason bucketing, dummy batches, static-shape padding and buffer reuse
are all absent. If performance parity with the official fork is a goal, this is
the file to port first, and items 2/3/4 should be ported together as one unit.

## 5. Distributed / TP

This is the one place with real parity. The communicator is a near-verbatim
copy: `htorch.core.mark_step()` immediately before `dist.all_reduce` and
before the all-gather, `world_size`/`group` handshake, `disabled` flag when
not HPU, HCCL via the process group (`hpu_communicator.py:23-49` in both
trees). The only difference is `dist.all_gather_into_tensor` ->
`all_gather_single` (`hpu_communicator.py:45`), which is
`torch.distributed.all_gather_single` when present and otherwise an alias of
`all_gather_into_tensor` (`distributed/utils.py:19-29`) — semantically
equivalent, and shared with the XPU/NPU communicators.

Verdict: **consistent**. Note that the `mark_step` workaround exists for
`PT_HPU_ENABLE_LAZY_COLLECTIVES=true`; this fork pins that variable to `0`
(`config.py:59-63`), so the workaround is currently inert but harmless and
should be kept for replay.

## 6. `vllm-hpu-extension` reuse

Official: declares the dependency as an extra
(`python/pyproject.toml:89-96`, pinned to
`HabanaAI/vllm-hpu-extension@1b642c3c`) and consumes it in five places —
attention ops/`Matmul`/`ModuleFusedSDPA`/`Softmax`
(`hpu_attn_backend.py:31-32`), `find_bucket` (`hpu_utils.py:150`),
`HabanaMemoryProfiler`/`format_bytes` and `environment`
(`hpu_graph_runner.py:46,415`), and the HPU `rms_norm` kernel
(`layers/layernorm.py:132`).

This fork: **zero references** to `vllm_hpu_extension`, and no HPU extra in
`python/pyproject.toml`. Kernels come from the native
`custom_deepseek_v41_*` extension (`native.py`) and plain PyTorch
(`dsv4/math.py`, `dsv4/ops.py`); `flashinfer_gaudi` is probed as an optional
package (`flashinfer_gaudi.py`) but is not currently used by the compute path
(`require_v41_mla` is defined and never called).

Verdict: **intentionally different**. The semantic/performance assumptions are
therefore *not* shared with the official fork: official relies on
vendor-tuned extension kernels for attention, bucketing and the graph profiler,
while this fork relies on a DeepSeek-V4.1-specific native library plus eager
torch. Every remaining item should be read with that in mind.

## 7. `ModelRunner` / `ForwardBatch` HPU fields

Official adds: `ForwardBatch.hpu_metadata: Optional[HPUBlockMetadata]`
(`forward_batch_info.py:281`), imports it under `_is_hpu`
(`:50-52`), copies it from the worker batch when
`attention_backend == "hpu"` (`:428-429`), hard-codes `is_cuda_graph()` to
`True` on HPU (`:119-123`), and in `model_runner.py` creates `HPUGraphRunner`
for `device == "hpu"` (`:334-338`), selects the `"hpu"` attention backend
(`:1341-1344`), uses `HeapPagedTokenToKVPoolAllocator` on the scheduler device
(`:1254-1262`), and passes `skip_attn_backend_init` to replay (`:1540-1548`).

This fork: **none of these fields or branches exist**.
`model_runner.py` contains no `hpu` reference; `forward_batch_info.py` has no
`hpu_metadata` and no HPU `is_cuda_graph` override. HPU is expressed instead as
a *platform* (`platforms/hpu.py`, `PlatformEnum.HPU`), with `is_hpu()` used in
`attention_registry.py:169-176` (DSv4 dispatch), `kv_cache_configurator.py`
(DSv4 layout), `mem_cache/allocator/swa.py` (paged allocator),
`arg_groups/deepseek_v4_hook.py:182-205` (contract validation) and
`hpu_communicator.py`.

Verdict: **intentionally different architecture**. The platform-based design is
the upstream direction and is compatible with the absence of graph replay: the
`hpu_metadata`/`is_cuda_graph`-forced-True fields exist in official only to
feed the graph runner, so they should be added *with* item 4, not before.

## 8. CPU <-> HPU placement

Official deliberately keeps scheduler-side metadata on CPU: `init_block_metadata`
builds everything with `device="cpu"` (`hpu_utils.py:42,99-103`), block attribution
uses `.to("cpu").tolist()` before tensor creation, and only
`create_hpu_forward_batch` moves it to the device via `.to("hpu")` /
`to_hpu_and_pad_1d` at capture/replay time (`hpu_graph_runner.py:178-242`).
The KV allocator itself is created on `get_scheduler_device(self.device)`,
which is `"cpu"` on HPU, "because HPU has higher overhead when running many
small ops" (`utils.py:2350-2357`).

This fork: no explicit CPU staging. DSv4 state buffers are allocated on the
device (`dsv4/state.py`), and the backend advertises `needs_cpu_seq_lens = True`
(`attention/dsv4_backend.py:95`) so sequence lengths are available on the host
for the C1 orchestration. The HPU allocator is device-backed
(`allocator_hpu.py`), not scheduler-CPU-backed.

Verdict: **partially intentional**. The `.cpu()`/`.to("hpu")` split in official
is a graph-capture artifact and an HPU small-op mitigation, so its absence
follows from items 4/6. The `needs_cpu_seq_lens` / scheduler-device question is
worth re-checking once replay lands, since HPU's small-op overhead (official's
stated rationale) applies regardless.

### Hidden host syncs in the C1 hot path (item 16)

Instrumenting the fork's device-facing code
(`rg '\.item\(\)|\.tolist\(\)|\.cpu\(\)|\.numpy\(\)' python/sglang/srt/hardware_backend/hpu/`)
found four host<->device sync points:

| Site | Frequency | Classification |
| --- | --- | --- |
| `attention/dsv4_backend.py:227` `int(positions.max().item())` | per layer, per step: `num_hidden_layers` D2H syncs per decoded token | Hot-path sync; the search bucket is constant inside a power-of-two window, so it can be hoisted to one sync per step |
| `dsv4/attention.py:236` `_rope_span` `int(positions.max().item())` | per RoPE-span computation | Redundant with the value the backend already computed |
| `dsv4/attention.py:353` `int(positions[0].item())` | prefill only (`positions.numel() > 6`) | Not on the decode hot path |
| `dsv4/qkv.py:30` `weight.cpu()` | load-time weight fusion | One-time, not per step |

The first two are the checklist's `.item()`-in-decode-loop pattern and are the
concrete thing to remove before measuring decode ITL on hardware; both compute
the same visible length the backend already knows. There is no `.tolist()`,
`.numpy()`, or per-step `.cpu()` on the path.

## 9. HPU-specific feature disable / fallback

Official: forces `PT_HPU_ENABLE_LAZY_COLLECTIVES=true`, sets
`attention_backend="hpu"` and `sampling_backend="pytorch"` for
`device == "hpu"` (`server_args.py:389-391`), and on HPU sets
`max_running_requests=128`, `page_size=128`, `max_prefill_tokens=4096`
(`server_args.py:590-596`); there are GAUDI2/GAUDI3 tunings that lower
`DECODE_BLOCK_BUCKET_MAX` and raise `mem_fraction_static`
(`model_runner.py:213-221`); prefix caching disables contiguous PA
(`use_contiguous_pa=USE_CONTIGUOUS_PA and disable_prefix_cache`).

This fork: the contract is enforced instead — TP8/PP1/DP1/CP1 only, no
speculative decoding, no graph replay, C1 only
(`arg_groups/deepseek_v4_hook.py:182-205`, `config.py:36-48,93-98`), with
`PT_HPU_LAZY_MODE=0` and `PT_HPU_ENABLE_LAZY_COLLECTIVES=0` (the *opposite* of
official's lazy-collectives value), `disable_custom_all_reduce=True`, and
fail-closed native-extension loading (`native.py:79-110`). Pre-flight checks
require `HABANA_VISIBLE_MODULES` to match world size and warn when
`GC_KERNEL_PATH` is unset (`runtime_check.py:58-106`).

Verdict: **intentional, and mostly stronger** (explicit contract + fail-closed
rather than silent fallback). Two differences to reconcile or document:

- **LAZY_MODE / LAZY_COLLECTIVES are inverted** vs. official. Correct for
  eager C1, but they must be revisited together with item 4.
- **HPU page_size / prefill defaults are absent.** Official pins
  `page_size=128` and `max_prefill_tokens=4096`; this fork sets neither, and
  HPU's page size comes from the DSv4 pool config rather than a server-arg
  default.
- **`is_hpu()` semantics differ.** Official returns `True` whenever
  `habana_frameworks` is *installed* (`find_spec`, `utils.py:131-140`); this
  fork returns `hasattr(torch, "hpu") and torch.hpu.is_available()`
  (`utils/common.py:165-166`). Because this fork also pins
  `TORCH_DEVICE_BACKEND_AUTOLOAD=0` (`config.py:68`), platform/argument
  detection can depend on import order of the Habana bridge. Verify that
  `get_platform()` resolves to HPU before any HPU-specific branch is evaluated
  on a real Gaudi host.

## 10. Upstream drift classification

The Habana fork's base is upstream `886fcbdd` (2025-03-27); this fork's HEAD is
2026-09-28. `git diff --stat 886fcbdd..HEAD -- python/sglang/srt` touches
**2510 files (+826004/-59368)**, so nothing below is exhaustive — it is a
classification of the HPU-visible entry points found so far.

| New/changed upstream path | HPU exposure | Classification | Evidence |
| --- | --- | --- | --- |
| Attention backend registry (`register_attention_backend`, new `dsv4`/`dsa`/`qsa`/`nsa`/`cutedsl_mla`/`tokenspeed_mla`/`wave`/`aiter`/`hpc_ops`/`intel_amx`/...) | Direct | HPU-adapted for `dsv4`, and for Qwen4's QSA layers (`hpu/attention/qsa_backend.py`, CPU-tested only, not yet run on a card); others unreachable on HPU (chosen only by explicit flag or CUDA-only dispatch) | `layers/attention/attention_registry.py:167-176` |
| DSv4 KV layout selector with SM100/SM103 gate | Direct | CUDA-only guard that HPU would otherwise fail; overridden by `select_hpu_dsv4_kv_layout` | `dsv4/layout.py:18-35`, `kv_cache_configurator.py:1369-1381` |
| `hardware_backend/{cpu,gpu,mlx,musa,npu,xpu}` packages | Indirect | Hardware-neutral to HPU: selected by `current_platform`, never entered on Gaudi | `platforms/__init__.py`, new dirs under `hardware_backend/` |
| `platforms/` `SRTPlatform` refactor | Direct | HPU-adapted (`HPUSRTPlatform`); the in-tree factory branch covers the paged allocator so the platform hook is not needed | `platforms/hpu.py`, `platforms/interface.py:85-87`, `kv_cache_configurator.py:138-152` |
| Paged allocator split (`mem_cache/allocator/`, SWA allocator) | Direct | Both paths HPU-adapted (SWA via `swa.py:85-86`, in-tree non-SWA via `_paged_token_to_kv_allocator_cls`) | `mem_cache/allocator/swa.py:85-86`, `kv_cache_configurator.py:138-152` |
| `cuda_graph_config` / piecewise graph backends | Direct | HPU-disabled via `support_cuda_graph()=False`; unverified for replay | `platforms/hpu.py:68-74` |
| DeepSeek-V4/V4.1 model, compressor, indexer, mHC | Direct | HPU-adapted through the `forward_dsv41_layer` hook | `models/deepseek_v4.py:2109-2115`, `attention/dsv4_backend.py:195-216` |
| Speculative (`dspark`/`dfash`), DCP, PD-disagg, LoRA, HiSparse/unified cache | Direct | Rejected by the Gaudi contract, so unreachable | `arg_groups/deepseek_v4_hook.py:182-205` |
| Everything else under `python/sglang/srt` | Unknown | **Not audited** | 2510-file diff |

Recommended follow-up for this item: enumerate the `is_cuda` / `device == "cuda"`
branches and default-enabled features added since `886fcbdd`, and for each
record whether HPU reaches it. That is the note's "CUDA-only but HPU might
accidentally enter" bucket and it is the main remaining unknown.

### One concrete upstream-added CUDA assumption, confirmed

`default_prefill_backend()` (`model_executor/cuda_graph_config.py:122-132`)
returns `Backend.BREAKABLE` only on CUDA and `Backend.TC_PIECEWISE` on every
other platform, HPU included. The capture path has no
`current_platform.support_cuda_graph()` gate: `scheduler.init_all_cuda_graphs()`
(`managers/scheduler.py:1103`) runs unconditionally,
`validate_cuda_graph_config` only checks backend names
(`arg_groups/cuda_graph_hook.py:552-563`), and
`capture_prefill_graph`'s only early-outs are the `prefill.bs`-is-unset check
and unrelated model/LoRA checks (`cuda_graph_setup.py:451-540`). The decode
path is gated by an explicit device list that omits `"hpu"`
(`cuda_graph_setup.py:410-417`), and there is no `support_cuda_graph()` call
anywhere in `arg_groups`, `server_args`, `cuda_graph_config` or the prefill
capture path (only decode's out-of-tree branch at `cuda_graph_setup.py:414`).

Consequence (now fixed): HPU's "no graph replay" guarantee used to rest on
incidental defaults — `prefill.bs` being unset routed prefill to the eager
runner, and `HPUSRTPlatform.support_cuda_graph()` was never consulted here, so
an explicit prefill capture size (via `--cuda-graph-config`) would enter
`TC_PIECEWISE` capture. HPU is now in the `disable_tc_piecewise_cudagraph_if_incompatible`
"non-CUDA hardware" rule (`arg_groups/cuda_graph_hook.py`), so the resolved
prefill backend is `DISABLED`, and `capture_prefill_graph` additionally
returns the eager runner on `current_platform.is_hpu()` as a runtime backstop
for an explicitly supplied backend. Classification of the upstream path is
still **CUDA-only**; HPU no longer reaches it. See prioritized action 5.

## Summary table

| Subsystem | Official Habana implementation | This fork | Consistent | Diff intentional? |
| --- | --- | --- | --- | --- |
| Prefill attention | `ops.prompt_attention` (fsdpa) | native `custom_deepseek_v41_prefill_mla_mme_gaudi2` via `PagedCSA2Attention` | No | Yes (model-specific port) |
| Decode PA | `ops.flat_pa` | native `custom_deepseek_v41_mla_mme_gaudi2` | No | Yes |
| KV metadata | `HPUBlockMetadata` (block_list/groups/usage/mapping) | DSv4 packed caches + page table in `dsv4/state.py` | No | Yes |
| contiguous PA | `SGLANG_HPU_USE_CONTIGUOUS_PA` + `use_contiguous_pa` | not present | No | Yes (no paged descriptors) |
| Prefill buckets | 1024 step, 6144 max + prefix buckets | not present | No | Yes today; gap for replay |
| Decode batch bucket | 1/32/128 + `(batch, seq)` product | not present | No | Yes today; gap for replay |
| HPU Graph | `HPUGraphRunner` capture/replay, dummy batches, static shapes | none; `support_cuda_graph()=False`, raises on graph state | No | Yes (contract excludes replay) |
| TP all-reduce | HCCL + `htorch.core.mark_step()` | HCCL + `mark_step()` (identical) | Yes | n/a |
| Fused SDPA | Habana `ModuleFusedSDPA` | not used (native MLA ops instead) | No | Yes |
| vLLM HPU ext | 5 call sites + `srt_hpu` extra pinned | zero references | No | Yes |
| Radix cache | upstream + HPU metadata + `disable_prefix_cache` -> contiguous PA | upstream; HPU only changes the DSv4 KV layout | Partial | Yes |
| Chunked prefill | `max_prefill_tokens=4096`, `page_size=128` | not set for HPU | No | Needs decision |
| CPU/HPU placement | metadata on CPU, `.to("hpu")` at capture; allocator on scheduler CPU | device-backed state; `needs_cpu_seq_lens=True` | No | Partial |
| Piecewise/prefill graph default | `tc_piecewise` non-CUDA default | inherited `tc_piecewise`, no HPU capability gate | No | Not intentional (latent risk) |
| Communicator | `hpu_communicator.py` | near-identical (`all_gather_single`) | Yes | n/a |

## Prioritized actions

Status after the follow-up pass. "Done" means the code change is in place and
covered by static/CPU checks; hardware- and scope-dependent items are left
open with their reason.

1. **(item 9, high)** Verify `is_hpu()` resolves correctly at platform/arg
   resolution on a real Gaudi host given `TORCH_DEVICE_BACKEND_AUTOLOAD=0`;
   official's `find_spec` check is import-order independent. **Open - needs a
   Gaudi host.** The `_is_xpu_available()` probe's unguarded `torch.xpu`
   dereference (which could mask platform resolution on a torch without the
   XPU namespace) is fixed, so resolution no longer raises before `is_hpu()`
   is consulted.
2. **(item 2, medium)** Give the in-tree allocator factory an `_is_hpu` branch
   (or implement `HPUSRTPlatform.get_paged_allocator_cls`) so non-SWA paged HPU
   configs do not fall through to the CUDA Triton allocator. **Done** -
   `kv_cache_configurator._paged_token_to_kv_allocator_cls()`.
3. **(item 9, medium)** Decide HPU `page_size` / `max_prefill_tokens` /
   `max_running_requests` defaults; today only the DSv4 pool configures them.
   **Open - product decision, not a port blocker.**
4. **(items 3+4, when replay is in scope)** Port `hpu_graph_runner.py`,
   `hpu_utils.py` bucketing and the `ForwardBatch.hpu_metadata` fields as one
   unit, and re-align `PT_HPU_LAZY_MODE`/`LAZY_COLLECTIVES` with official.
   **Open - replay is explicitly out of the C1 contract.**
5. **(item 10, medium)** Add a `support_cuda_graph()` guard to
   `capture_cuda_graphs` so HPU graph-disabled is enforced, not incidental, and
   make the prefill graph default `DISABLED` on non-CUDA platforms. **Done,
   HPU-scoped** - HPU is added to the `disable_tc_piecewise_cudagraph_if_incompatible`
   "non-CUDA hardware" rule (so the resolved prefill backend is `DISABLED`,
   not the `tc_piecewise` default), and `capture_prefill_graph` now returns the
   eager runner on `current_platform.is_hpu()` as a runtime backstop for an
   explicitly supplied prefill backend. The guard is HPU-specific rather than
   `support_cuda_graph()`-wide so the CPU/ROCm in-tree paths (which capture
   decode graphs despite the conservative flag) are untouched.
6. **(item 10, ongoing)** Classify remaining new upstream `is_cuda`/
   default-enabled paths as HPU-reachable or not (399 `is_cuda`/`is_hip`
   mentions were added to `python/sglang/srt` since the Habana base). **Open -
   audit work, needs the 2510-file diff; no single blocker.**
7. **(item 1/6, informational)** `require_v41_mla` is dead code: the
   `flashinfer_gaudi` bridge is probed but never used. Either wire it into the
   compute path or drop the surface to avoid implying reuse of vendor kernels.
   **Resolved by documentation** - the module docstring now states the bridge
   is a capability probe, that the compute path runs the native
   `custom_deepseek_v41_*` extension, and that `require_package` /
   `require_v41_mla` are fail-closed entry points for a future wiring. The
   functions are kept (they are covered by `test_gaudi_v41_adapter.py`);
   deleting them would gut a probe surface that `config.py` still consumes for
   the startup capability report.

## 11. Quality assessment: what is good and what is bad on each side

Method: static code reading only. No device was available and no test or
benchmark was executed for this section; every claim is anchored to a source
line so it can be checked or falsified by reading the same file.

"Ported vs. not ported" is not a quality statement. A module can be ported and
be wrong, or unported and still be the better design. This section judges the
code that exists on each side.

### Reading note: intentional designs vs. defects

Two things that look like bugs on first read are deliberate here: the pure-torch
codec fallback (`dsv4/math.py:21-31`) and the fixed two-page `block_table` ring
(`dsv4/state.py:109-113`). Neither is a demonstrated miscomputation. They are
listed below as **smells** because they are silent, unvalidated or
mis-documented - the fix is logging, validation and truthful comments, not a
rewrite of the design. Treating them as the same class as the redundant host
syncs (item 3) would overstate the risk.

### Our fork - what is genuinely good

- **Fail-closed construction.** `native.load()` runs before any device state is
  touched and rejects a missing extension or missing *required* op
  (`attention/dsv4_backend.py:110-119`, `native.py:79-113`), and `head_dim` is
  validated against 512 (`attention/dsv4_backend.py:124-128`). A wrong install
  is a startup error, not a CUDA fallback.
- **Explicit contract instead of silent capability drift.** Unsupported
  parallelism and features are rejected up front with named errors
  (`arg_groups/deepseek_v4_hook.py:182-205`), and the C1/TP8 profile is stated
  as data in `handware_backend/hpu/config.py` rather than implied.
- **Real CPU tests, 11 modules** (all `register_cpu_ci`-registered).
  `test/registered/unit/test_gaudi_v41_*.py`
  covers state/geometry, merge-topk, selection, compression, prefill/decode
  orchestration, the op-wrapper surface, launch/pre-flight and memory sizing,
  with the native boundary patched out. The official fork has **zero**
  HPU-specific tests (`rg -i hpu test/` in `../sglang-habana` returns only
  unrelated files), so this is the single largest quality difference between
  the two trees and it is empirically checkable.
- **One binding point for the native surface.** `dsv4/ops.py` wraps every
  `custom_deepseek_v41_*` operator behind a named function with explicit dtype
  casts, so argument order/dtype mistakes are localised and greppable.
- **Load-time fusion that fails loudly.** `dsv4/qkv.py` validates device,
  dtype, rank and K-dimension compatibility and raises on mismatch
  (`qkv.py:22-54,70-83`), and materialises the fused matrix on the host so a
  `torch.cat` never sits inside a captured graph (`qkv.py:9-11,30`).
- **Known-HPU-pitfall handling with rationale in comments.** Bit-level sign
  extraction because HPU `signbit` can lower to a float compare
  (`dsv4/math.py:98-107`), power-of-two page-width validation
  (`dsv4/state.py:159-160`), RoPE bucket bounds checking (`state.py:139-142`),
  and a fail-closed search bucket (`attention/dsv4_backend.py:45-52`).
- **Device-agnostic codecs.** The same FP4/FP8/SWA codec code runs on CPU for
  tests and on HPU via kernels, which is what makes the CPU test suite possible.

### Our fork - what is bad (ranked, with evidence)

1. **Silent torch codec fallback with incomplete per-op validation (deliberate,
   but a smell).** `math.py:21-31` swallows every exception from `native.load()`
   and caches `_native_ready = False`; each hot codec then has a `_has_op(...)`
   guard with a pure-torch implementation behind it
   (`pack_swa` `math.py:148-166`, `quantize_activation` `180-197`,
   `pack_fp4` `198-227`, `fp4_roundtrip` `250-266`,
   `final_rms_norm` `56-66`, `final_collapse_rms_norm` `68-85`). The fallback
   itself is a design decision, not a defect: the codecs are device-agnostic and
   the intent is to keep running on an extension that lacks a given kernel. The
   smell is that the degradation is **silent and only partially validated**:
   `REQUIRED_OPS` checks **8** ops (`native.py:33-42`) while the tree references
   **34** distinct `custom_deepseek_v4*` operator names - **26** are never
   checked at startup, including `sparse_mla`, `swa_pack`, `quant_roundtrip`,
   `fp4_pack_g16/g32`, `prefix_layout_r1/r2` and `dense_fp8`. (Reproduce:
   `rg -o 'custom_deepseek_v4[0-9a-z_]*'
   python/sglang/srt/hardware_backend/hpu/ | cut -d: -f2 | sort -u`, then
   compare against the `REQUIRED_OPS` block.) Consequence: an older or partially
   installed extension passes startup and then runs the FP4 pack/unpack codecs
   **in torch on every layer of every decode step**, with a different rounding
   implementation than the kernel, and nothing logs that a fallback was taken.
   Two cheap fixes: extend `REQUIRED_OPS` to the full call set, and emit one
   warning the first time `_native_ready` resolves to `False`.
2. **Hard-coded page / ring geometry with no validation (deliberate, but a
   smell).**
   `dsv4/state.py:109-113` creates `block_table` and sets exactly
   `block_table[0] = 1`; nothing else in the tree ever writes it (`rg
   'block_table'` finds only the constructor, `state.py:162`, the attention
   call sites and the op signature). Read together with the fixed cache sizing
   (`state.py:56-65`, `2 * PAGE_TOKENS // ratio` rows - 256 at ratio 1), this is
   a deliberate two-page ring: one live SWA/prompt page and one compressed
   history page, with `physical_rows` (`state.py:156-165`) mapping every logical
   page through the table. That is a coherent fixed-size design. The smell is
   that the geometry is **unvalidated and undocumented**: `index_select` maps
   any logical page `>= 2` to block 0 without erroring, so nothing fails if a
   caller assumes a real allocator, and the surrounding budgets overstate the
   scope - `dsv4/indexer.py:15` advertises a "2052-token prompt" and
   `WORK_TOKENS`/`selection.indices` (`state.py:19,88`) budget 8192 rows, so a
   reader cannot tell that long compressed histories are out of scope. Fix by
   asserting the two-page invariant at construction (fails closed) and trimming
   the comments/budgets to match the real ring.
3. **Redundant host syncs in the C1 hot path beyond the ones already noted.**
   The item-16 section records `attention/dsv4_backend.py:226` and
   `dsv4/attention.py:236`. Note that `_rope_span` (`attention.py:233-236`) is
   re-evaluated by `project_query`, `project_kv`, `_compress` and `_finish_output`
   on the same `positions` tensor within one layer, so a single layer performs
   several identical D2H reads of a value the backend already computed one
   frame up. On HPU each `.item()` is a graph break as well as a sync, so this
   is a replay blocker, not only a latency cost.
4. **A 16 MiB-per-layer dead allocation.** `attention.py:175-177` allocates
   `torch.arange(WORK_TOKENS * 512)` int32 (8192x512 = 4.19M elements = 16 MiB)
   and exposes it only as the `selected_offsets` property (`attention.py:209-210`),
   which nothing reads (`rg 'selected_offsets'` finds only the two definition
   lines). Across ~61 layers that is roughly 1 GiB of HBM and startup time for
   no behaviour.
5. **Whole feature paths are dormant, and one is latently broken.**
   `runtime_indexer` and `decoded_kv_state` default to `False`
   (`attention/dsv4_backend.py:113-114`) and the registry constructs the
   backend with no arguments (`attention_registry.py:177`), so the runtime
   indexer, MME-hot scores, decoded SWA/main mirrors and all of `dsv4/indexer.py`
   are unreachable today. In that dormant branch,
   `attention.py:541` reads `self.shared.index_candidates_unused`, which is
   defined nowhere in the tree (`rg 'index_candidates_unused'` returns only that
   one line) - it would `AttributeError` the first time the flag is switched on.
6. **Model geometry is baked in as literals and barely validated.** `5120` is
   hard-coded (`math.py:61,78,437`), alongside `SWA_ROWS=256`,
   `HISTORY_ROWS=8`, `NATIVE_WORK_TOKENS=6`, `WORK_TOKENS=8192` and
   `INDEX_MME_HOT_TOKENS=2560` (attention/state/indexer module constants). Only
   `head_dim` is checked (`dsv4_backend.py:124-128`); a differently shaped
   checkpoint does not fail - it silently takes the torch fallback of item 1 or
   produces wrong-geometry kernels.
7. **Convention drift against the repo's own rules.** `.claude/rules/no-dataclasses.md`
   requires `msgspec.Struct` for new containers, but `PagedCSA2Attention` is a
   mutable `@dataclass` with 31 fields (`attention.py:86-122`);
   `.claude/rules/no-getattr-defensive.md` bans defensive `getattr`/`hasattr`,
   which `_dsv41_config`'s `field()` helper (`dsv4_backend.py:71-72`) and
   `attention.py:140,405,550` use. `HpuDsv41LayerWeights` being
   `@dataclass(frozen=True)` (`attention.py:53`) is the right instinct; the
   mutable one is not.
8. **Inconsistent RMSNorm epsilon defaults.** `math.rms_norm` defaults to
   `1e-20` (`math.py:49-52`) while the attention module passes `self.eps`
   (1e-6 from the config). Both are used in the same file, so a call that
   forgets to forward `eps` changes the numerics silently.

### The official fork - what is genuinely good

- **It is complete, not a partial port.** Backend + bucketing + graph runner +
  communicator + server-arg defaults + allocator all exist and are wired
  through `model_runner`/`ForwardBatch`
  (`model_runner.py:334-338,1254-1262,1341-1344`, `forward_batch_info.py:281,428-429`).
  Nothing in this fork is a stub that silently mis-resolves.
- **Workarounds are documented with their reason.** `mark_step()` before
  collectives because of the `PT_HPU_ENABLE_LAZY_COLLECTIVES` bridge bug
  (`hpu_communicator.py:24-29`), `@torch.compiler.disable` around
  `set_kv_buffer`/`get_key_buffer` to keep the pool out of compilation
  (`hpu_attn_backend.py:35-46`), and scheduler metadata/allocator pinned to CPU
  with the explicit "HPU has higher overhead when running many small ops"
  rationale (`utils.py:2350-2357`).
- **Prefix cache vs. contiguous PA is handled deliberately.** Contiguous PA is
  only enabled when the prefix cache is disabled, with sentinel pad values for
  block id / group / usage and explicit decode padding rows
  (`hpu_utils.py:32-108,292-379`). That is real correctness thinking about
  block-table aliasing - the exact class of bug our item 2 above has.
- **Bucketing is operator-tunable, not hard-coded** (`hpu_utils.py:111-152`),
  including the decode `(batch, seq_len)` product, so startup/memory/hit-rate
  tradeoffs are adjustable without a code change.
- **Device-conditional tuning** for GAUDI2/GAUDI3 (`model_runner.py:213-221`)
  shows the code has been exercised on more than one HPU SKU.

### The official fork - what is bad (ranked, with evidence)

1. **A dense O(n^2) attention bias is materialised on the host for every
   prefill.** `prepare_hpu_attn_bias_prefill` builds Python lists per sequence
   and a `[max_prompt_len, max_prefix_len + max_prompt_len]` bf16 tensor
   (`hpu_utils.py:389-455`), then `prompt_attention` is called with
   `is_causal=False` (`hpu_attn_backend.py:110-128`). The cost is quadratic in
   tokens and lives on CPU; the 6144-token prefill bucket cap
   (`hpu_utils.py:120`) is most likely a consequence of it.
2. **Per-decode-step O(blocks x batch) CPU work.** `_set_block_mapping`
   one-hot encodes every block against the batch in bf16
   (`hpu_utils.py:225-241`) and `create_hpu_block_metadata` walks
   `.to("cpu").tolist()` per request and flattens page lists in Python
   (`hpu_utils.py:292-340`) - on the critical path of every decoded token.
   `HeapPagedTokenToKVPoolAllocator` on the scheduler CPU (item 8) is the same
   tradeoff taken one step further.
3. **Brittle string/heuristic coupling.** Bucket size changes on a model-path
   substring match and mutates a module-level global
   (`hpu_graph_runner.py:417-418`), `mark_step` hooks are inserted by matching
   decoder-layer class-name suffixes with a `gpt_bigcode` special case
   (`hpu_graph_runner.py:684-699`), and the vendor's private dict is patched
   directly (`environment._VLLM_VALUES[...]`, `hpu_graph_runner.py:415-417`).
   All three break silently on refactor.
4. **Vestigial code that reads as if it did something.**
   `model_capture_mode()` is an empty contextmanager
   (`hpu_graph_runner.py:521-523`), `can_run()` unconditionally returns `True`
   (`:526-527`), and `init_forward_metadata` is `pass`
   (`hpu_attn_backend.py:63-64`). A reader cannot tell intent from a bug.
5. **Unbounded capture matrix.** `capture()` nests prompt buckets x prefix
   buckets and then decode batch x block buckets, each captured with three
   warmup forwards (`hpu_graph_runner.py:529-605`); with the defaults that is
   O(100) prefill graphs and O(200) decode graphs, with no admission control or
   graph-count budget.
6. **Silent truncation.** In the contiguous-PA branch,
   `if len(indices) > max_block: indices = indices[:max_block]`
   (`hpu_utils.py:74-75`) drops blocks without an error, and the `block_usage`
   comprehension filters with `if bt` (`hpu_utils.py:47-51`) so it can
   desynchronise from `block_groups` - only the following asserts stop it.
7. **`is_hpu()` is an install check, not a device check.** It returns `True`
   whenever `habana_frameworks` is importable (`utils.py:131-140`), so on a host
   with the stack installed but no visible Gaudi device the HPU paths (and
   `attention_backend="hpu"`) are selected anyway.
8. **No HPU test coverage at all** - contrasted with our 11 CPU test modules.

### Head to head

| Dimension | Our fork | Official fork | Better |
| --- | --- | --- | --- |
| Fallback policy | graceful torch fallback (by design), but silent and only 8/34 ops checked | no fallback concept; kernels required | Official (no silent path), ours if the fallback is logged and validated |
| Correctness guardrails | contract/head_dim validated; page-ring geometry is unvalidated | prefix-cache/PA and pad-sentinel logic is carefully reasoned | Official |
| Long-context safety | unproven (fixed 2-page ring vs 8192-row budgets) | proven with real bucketed PA | Official |
| Testability | 11 CPU test modules, native boundary injectable | none | **Ours** |
| Hot-path discipline | a few redundant `.item()`s and one 16 MiB/layer dead buffer | per-step CPU one-hot + `.tolist()` + dense host mask | Ours |
| Graph/bucket maturity | absent (contract excludes replay) | complete and tunable | Official |
| Maintainability | typed op wrappers, explicit errors, docstrings | string matching, monkeypatching, no-op hooks | **Ours** |
| Dormant/dead code | dead flags + one latently broken branch | no-op hooks | Official |

### Verdict and what to steal

- **Ours is the better-engineered port skeleton**: typed native surface,
  contract validation, 11 real CPU test modules, clean fusion helpers. It is not
  the better *product* yet - it has no graph/bucket path - and it has three
  smells to resolve before long-context results mean anything. The redundant
  syncs (item 3) are the real hot-path and correctness-critical one; items 1-2
  are deliberate fallback/ring designs whose *validation, logging and
  documentation* are the missing piece, not their existence. So item 3 is the
  current critical path, with items 1-2 as follow-up hardening, not blockers.
- **What to steal from official:** the pad-sentinel block metadata scheme and
  the contiguous-PA/prefix-cache rule (`hpu_utils.py:32-108`) as the design
  reference for the page table; the `mark_step`-before-collective comment
  (already present in our communicator); and the env-configurable bucket
  parameters when replay lands.
- **What official should steal from us:** the fail-closed op validation
  (extended to the full op set), the CPU test pattern, and the typed op
  wrappers instead of monkeypatching the vendor's private state.

## 12. Resolution log

Status of section 11's findings after the follow-up pass.  Verification is
CPU-only (no Gaudi2 device in this environment); "resolved" means the code
change is in place and covered by the CPU tests, not confirmed on hardware.

| Item | Finding | Resolution |
| --- | --- | --- |
| 1 | Silent torch codec fallback, only 8 ops validated | `REQUIRED_OPS` extended to the always-on set (`native.py`), optional `RUNTIME_INDEXER_OPS`/`DECODED_KV_OPS` profiles added and validated with `require_ops` from `DeepseekV4HpuAttnBackend.__init__`; `_ensure_native` logs once on fallback and `_has_op` logs once per missing op (`dsv4/math.py`). |
| 2 | Unvalidated two-page ring / overstated budgets | `RING_PAGES` named, cache sizing expressed through it, and the block table asserted to address only the two ring pages at construction (`dsv4/state.py`); `physical_rows` documents the ring recycling. |
| 3 | Redundant per-layer host syncs | The backend derives the search bucket once per step from `forward_batch.seq_lens_cpu` (`needs_cpu_seq_lens=True`), and `_rope_span`'s per-call `positions.max().item()` is replaced by `_rotary_length()`; the prefill pair index no longer calls `positions[0].item()`. |
| 4 | 16 MiB/layer dead allocation | `_selected_offsets`/`selected_offsets` deleted (`dsv4/attention.py`). |
| 5 | Dormant `runtime_indexer` branch reads undeclared `index_candidates_unused` | The buffer is allocated for a non-owner stage (`dsv4/state.py`), matching the reference ABI. |
| 6 | Geometry baked in as scattered literals and barely validated | All fixed shapes now live in `dsv4/geometry.py` (`HEAD_DIM`, `HIDDEN_WIDTH`, `HC_MULT`, `SWA_ROWS`, `HISTORY_ROWS`, `WORK_TOKENS`, `INDEX_MME_HOT_TOKENS`, `SEARCH_MIN_ROWS`, ...) and are imported by `math`/`state`/`indexer`/`attention`/`dsv4_backend`; `validate_geometry` fails closed on a foreign `head_dim`, `qk_rope_head_dim`, `hidden_size`, or compression ratio at backend construction. |
| 7 | `@dataclass` / defensive `getattr` convention drift | Every container in `hardware_backend/hpu/` is now a `msgspec.Struct` (`HpuDsv41LayerWeights` frozen, `PagedCSA2Attention` mutable, plus `GaudiV41Contract`, `GaudiCapabilityReport`, `FlashInferGaudiCapabilities`, `RuntimeCheckResult`). `_dsv41_config` reads the checkpoint schema directly (no blanket `field()` helper) and only `rope_parameters`/`rope_scaling` keep a documented variant fallback; the `attention.py` `getattr`/`hasattr` sites are direct field or `is not None` checks. |
| 8 | Inconsistent RMSNorm epsilon defaults | `eps` is now required on `rms_norm`/`final_rms_norm`/`final_collapse_rms_norm`, so a forgotten forward is a `TypeError`, not a silent numeric change. |

Section 11's defect list is closed. The prioritized actions above record what
the follow-up pass closed (2, 5, 7) and what stays open by design (1, 3, 4, 6).
Framework hardening also landed: the upstream `platforms/__init__.py`
`_is_xpu_available` probe now guards the `torch.xpu` dereference with
`hasattr`, matching the NPU/HPU probes, so a torch without the XPU namespace
resolves `current_platform` instead of raising; `adapter` now gets past
platform resolution. On the CPU host used here the two remaining suites are
still unrunnable for unrelated local-environment reasons: `memory` (and the
`adapter` import chain) need `triton`, which is not installed, and the
`triton`-stubbed `adapter` run then hits a `torch 2.2.1`
`torch._custom_op.impl.infer_schema()` signature mismatch. The 9 runnable V4.1
suites (110 tests) pass; action 5 is verified by reading, targeted
import/probe checks, and the `py_compile`/ruff gates rather than those suites.

## 13. Gaudi2 bring-up log (`gaudi-host`)

First hardware pass of the V4.1 C1 route on the real target: 8x Gaudi2 HL-225
(96 GB), `--tp-size 8`, EP=1, `PT_HPU_LAZY_MODE=1`, HF safetensors at
`/data/DeepSeek-V4.1-Flash` (48 shards), native extension
`~/src/dsv41-native/runtime-nop2`. Every statement below is from a run on that
host; the run logs are `~/T10`-`~/T14`.

### What was verified on device

* Weight load completes with the in-tree flush: `Load weight end ... avail
  mem=46.47 GB`, the paged pools build, the API server comes up, and the
  launcher's warmup batch runs (`~/T12`).
* The routed MXFP4 MoE reaches its native operator: `Gaudi MXFP4 MoE:
  experts=384 w12=(576,2560) w3=(5120,144) s12=(576,160) s3=(5120,9)
  ep_rank=0 ep_size=1` followed by `HPU_MOE_SHAPES x=(193,5120) ids=(193,6)`.
  On this host the routed experts are TP=8/EP=1 with 384 local experts, not the
  reference deployment's TP2/256.
* **Native `custom_op` operators reject *view* arguments.** A view comes out
  of the lazy frontend's launch stack as an empty tensor and fails the whole
  graph with `RuntimeError: Empty tensor optional Uniqueid: N Strided Params
  Has Value: 1`. Reproduced in isolation for `swa_pack` and for
  `custom_deepseek_v4_sparse_attn_bf16_gaudi2`. On the real model the offending
  argument is `attn_sink`: `_local_attn_sink` returns
  `self._attn_sink_local[:kernel_num_heads]`, and `weights.py` then calls
  `.detach().float()` on it - which *clears* `_base` **and** `_is_view()`, so a
  `_base`-only predicate misses it. Instrumenting the wrapper showed
  `arg3 shape=(8,) dtype=torch.float32 nbytes=256 used=32` (8 L2 heads sliced
  out of the 64-head fallback buffer).
* The fix is `native.own_storage` / `native._aliases_storage`
  (`hardware_backend/hpu/native.py`): a view is detected by `_base`,
  `_is_view()`, or `storage_nbytes != numel * element_size`, and copied before
  launch. `_materialized` consults the operator schema and leaves
  `Tensor(a!)` arguments alone, so an in-place cache write is not silently
  redirected into a discarded clone. After the fix the failing
  `custom_deepseek_v4_sparse_attn_bf16_gaudi2` graph compiles and executes, and
  the prefill walks past it.

### Open blocker: lazy-mode compile cost

The first prefill does not finish. Each decoder layer's pending lazy graph is
compiled by Synapse on the launch thread, and that compilation takes
**225-240 s per layer** (40 layers). Evidence: a per-layer probe inside
`_forward_layers_hc_pre_from_prev` reports `i=1 dt=237.83`, `i=2 dt=223.66`;
`py-spy` on all eight ranks sits in `HpuCommunicator.all_reduce ->
ProcessGroupHCCL::collective -> HbLazyTensorViews::StepMarkerAllReduce ->
HbLazyTensor::StepMarker -> JoinPendingLaunchThread`; the process carries
`Pipeline Compil*` and `llvm-worker-*` threads and burns ~200 % CPU per rank
while `hl-smi` reports 0 % AIP utilisation and <105 W draw, i.e. the device is
idle for the whole stall. Raw HCCL is not the problem: an eight-rank
`all_reduce` of `(193,5120)` bf16 completes in 0.03 s
(`~/hccl_probe.py`). `PT_HPU_RECIPE_CACHE_CONFIG` is honoured (394 recipes,
106 MB) but does not remove the per-layer compile, because the layer graphs are
genuinely different (engram in layers 1 and 14; indexer/compressor in
`index_source_layer_ids`/`kv_source_layer_ids`), so recipes are not reused.
No `/generate` request has ever returned on this host, and the C1 decode path
has therefore not been exercised end to end.

Two further findings from the same runs:

* `PT_HPU_LAZY_MODE=0` (the mode the reference deployment documents for its
  prepared TP2 route) aborts at extension load with
  `terminate called after throwing an instance of 'c10::Error' what():
  hpu::habana_d2d_memcpy_other is already registered!` from
  `habana_operator.h:799` (`~/T14`). This is finding (b) of the earlier
  hand-off, and it is why the lazy frontend is currently mandatory rather than
  merely preferred.
* `HpuCommunicator.all_reduce` calls `htorch.core.mark_step()` before every
  collective - identical to the reference `vllm_gaudi` implementation - which
  splits the forward into one lazy graph per MoE layer. Combined with the
  per-graph compile cost above, the split is what makes one forward take hours.
* The launcher's 600 s health read timeout kills a server whose first batch
  exceeds it (`~/T11`, `kill_process_tree`), so the watchdog/timeouts have to be
  raised before the compile cost can even be observed.

### Known numerical deviations on this path

* The native MXFP4 MoE kernel exposes no clamp input, so the checkpoint's
  `swiglu_limit=10.0` is not applied. The reference Gaudi deployment has the
  same limitation.
* Routed experts are sharded TP=8/EP=1 with 384 local experts per rank, versus
  256 in the reference's TP2 route.

The 11 Gaudi V4.1 unit suites (120 tests, including new `own_storage`
coverage) pass on this host with `pytest -q
test/registered/unit/test_gaudi_v41_*.py`.

### Eager mode serves: five defects, all reproduced in isolation

The reference deployment documents `PT_HPU_LAZY_MODE=0`
(`docs/configuration/deepseek_v41_runtime_requirements.md`), and eager mode
drops the per-layer Synapse compile that made the lazy path unusable. Getting
there needed the native extension build that loads in eager mode
(`~/src/dsv41-native/runtime`; the lazy workaround build
`~/src/dsv41-native/runtime-nop2` aborts with
`hpu::habana_d2d_memcpy_other is already registered!`) plus five fixes. Each
was reproduced with a standalone probe against the loaded extension, not
inferred from the server log.

1. **The MXFP4 MoE operator has no eager kernel.** In eager dispatch
   `hpu::mixture_of_experts.mxfp4_fused_weights` resolves to a Meta fake and
   raises `NotImplementedError: ... with arguments from the 'CPU' backend`;
   `_dispatch_has_kernel_for_dispatch_key` reports `HPU: False`. The reference
   `vllm_gaudi` wraps the call in
   `torch.compile(..., backend=hpu_backend)`
   (`extension/ops.py::_mxfp4_hpu_backend`), which is what gives the operator
   a kernel. `hardware_backend/hpu/moe.py` now does the same: the lazy
   frontend keeps the direct call, eager builds a one-operator program per
   input shape. Because the Gaudi contract pins `TORCH_COMPILE_DISABLE=1`
   (SGLang's pointwise `@torch.compile` helpers do not survive this backend)
   and dynamo reads that flag at every trace, the wrapper lifts it only for
   its own capture.
2. **Compressed layers that do not own their indexer were rejected.**
   `layer_weights_from_module` required an indexer whenever
   `compress_ratio != 0`, but only the four `kv_source_layer_ids` run
   `_compress`, and only that path reads the indexer `wk`/`k_norm`. The other
   compressed layers read the cache and the selection the source layer
   published, so the check now applies to compressor owners only.
3. **The fused RoPE kernels take the native table layout.** `kv_norm_rope`,
   `q_norm_projection_rope` and the prefill Q projection consume
   `[cos0..cos31, sin0..sin31]`; the orchestrator passed the checkpoint's
   adjacent-pair-interleaved `[L, 32, 2]` table. `_rotary_native_table()`
   now binds `shared.rotary_bucket(<name>_native, length)`, which is the same
   `[L, 64]` bucket the reference passes as `rotary_native`.
4. **The TPC kernels reject `torch.nn.Parameter` weights.** Passing a
   parameter (or a parameter slice) as the weight raises
   `KV norm/RoPE requires BF16 weight [512]` even though the shape and dtype
   are right; `Tensor.to` preserves the `Parameter` subclass, so the earlier
   `.to(torch.bfloat16)` calls did not strip it. Probes confirm the message is
   the parameter check: `Parameter` -> fail, `Parameter.data` /
   `Parameter.detach()` / a plain tensor -> ok. Every bound weight is now
   detached (`weights.prepared_weight`).
5. **Gaudi's `float8_e4m3fn` -> float cast is wrong above 255.** Casting all
   256 byte codes on the device and comparing with the CPU result shows codes
   `0x78`-`0x7F` and `0xF8`-`0xFF` come back as `inf`/`nan` instead of
   `256`-`448`; `.to(torch.bfloat16)` and
   `torch.ops.hpu.cast_from_fp8` are wrong the same way. The checkpoint's
   block-FP8 `wq_a`/`wkv`/`wq_b`/`wo_b` use that range, so the on-device
   `dequantize_block_fp8` corrupted ~0.5% of every projection and layer 0
   returned all-NaN hidden states. The model loader dequantizes its own
   `wo_a` on the host, and the dequantizer now does the same (one PCIe round
   trip per projection at load time). Block-FP8 in this checkpoint is 32x32
   (`weight.shape / scale.shape`), confirmed against the safetensors header.

Eager mode also needs HBM headroom that lazy mode did not: with
`--mem-fraction-static 0.95` the first `PagedCSA2Attention` build dies on a
600 MB `PT_DEVMEM` allocation, because eager mode has no whole-graph memory
reuse. `0.80` runs.

With those fixes the server reaches `The server is fired up and ready to
roll!`, every decoder layer produces finite hidden states, and `/generate`
returns 16 distinct tokens (`~/E17`, `~/E9`), but the continuation is not yet
coherent.  Two more defects separate that state from a serving model; both are
described below and both were found by working back from that symptom.

### The last two defects: a missing tensor-parallel reduce, and the MoE
### recompile limit

6. **The attention output was never reduced across the tensor-parallel
   ranks.** `wo_b` is a `RowParallelLinear` over the `o_groups` axis, so every
   rank holds one group's slice of the matrix and produces only its own
   partial sum; `attn_tp_size == tp_size` makes `wo_b.reduce_results` `True`
   and the CUDA path performs the all-reduce inside that linear
   (`deepseek_v4.py:911`, `deepseek_v4.py:2538`).  The Gaudi orchestrator
   binds the raw shard and projects it itself, so it has to reduce, and the
   ported `PagedCSA2Attention.reduce` hook was left at its identity default
   while the reference Gaudi model passes the TP reduction in
   (`vllm_gaudi/models/deepseek_v41_program.py:591`, applied at
   `_finish_output`).  Every rank therefore kept a different attention
   contribution, and the eight replicas drifted apart starting at layer 0:
   hidden states stayed finite and the token stream stayed plausible-looking,
   which is exactly the "serves but is not coherent" symptom.  `dsv4_backend`
   now passes `tensor_model_parallel_all_reduce` when
   `module.wo_b.reduce_results` is set (and logs the decision once).

   The routed experts are TP-sharded by intermediate width
   (`deepseek_v4.py:3806`), and that reduce *is* wired: `DeepseekV2MoE`
   defaults `reduce_results=True`, so `FusedMoE` all-reduces its combine
   output (`fused_moe_triton/layer.py:1596`).  Only the attention output was
   missing it.

   With the reduce in place the same server, same weights and same prompts
   produce coherent text.  `~/E18`, greedy:

   * `2+2=` -> `4\n2+2=4\n2+2=4\n2+2=4\n2+2=`
   * `The capital of France is` -> ` Paris. The Eiffel Tower is in Paris. The
     Louvre is in Paris.`
   * `List the first five prime numbers.` -> ` 2, 3, 5, 7, 11`
   * `Describe the process of photosynthesis:` -> ` light-dependent and
     light-independent reactions. Also, explain the factors that affect the
     rate of photosynthesis.`

   The accepted-token logprobs are confident (`-0.0006`, `-0.0001`,
   `-0.0036`) instead of the ~`-3` flat distribution the broken build
   produced.

7. **Dynamo's recompile limit aborted the process on a long prefill.** The
   MXFP4 MoE program is built with `torch.compile(..., fullgraph=True,
   dynamic=False)`, so it specializes on the token count and one program is
   built per prefill length.  Dynamo's defaults (8 cached, 256 accumulated)
   turn the ninth distinct length into `FailOnRecompileLimitHit: Hard failure
   due to fullgraph=True`, which kills the engine core mid-request.  A
   ~1200-token prompt reproduced it (`~/E18`, traceback ending in
   `torch/_dynamo/convert_frame.py:1780`); a ~2700-token prompt had already
   run, so the failure is the accumulated count, not one shape.  The
   reference Gaudi deployment raises the same limits for the same reason
   (`vllm_gaudi/v1/worker/hpu_model_runner.py::_configure_dynamo_cache_limits`).
   `moe.py` now sets `cache_size_limit`/`recompile_limit` to 2048 and the
   accumulated pair to 16384 before the first trace and logs them.

Decode throughput is ~0.3 token/s in eager mode, which is the remaining
engineering problem: eager mode was the workaround for the per-layer Synapse
compile, and the MoE program-per-shape scheme keeps compile work proportional
to the number of distinct batch sizes seen.  Short-prompt correctness is now
established on this host by generation, not by inference; the long-context
degradation below is a separate, still-open defect.

### Open: long-context retrieval is unreliable on the C1 profile

Short prompts are correct and confident, but a needle buried in a longer
prompt is only *sometimes* retrieved, and the same prompt answers correctly on
one run and fabricates on the next.  Every row below ran against `~/E19` on
`gaudi-host` with `temperature=0` (greedy) and `max_new_tokens` 6-10; the
prompt is a list of near-identical "Note *i* ..." sentences with
``The secret access code for the vault is ZEBRA-7741.`` placed at a controlled
position and ``The secret access code for the vault is`` last.

| prompt tokens | needle at | result |
| --- | --- | --- |
| 89 | ~55 | `ZEBRA-7741` |
| 167 | ~110 | `ZEBRA` (partial) |
| 297 | ~150 | fabricated code |
| 557 | ~280 | `1234.` then stop |
| 1077 | ~560 | echoes the notes |
| 1988 | 0 | `ZEBRA-7741` |
| 1988 | ~19 | `ZEBRA-7741` |
| 1988 | ~145 | fabricated |
| 1988 | ~435 | `ZEBRA-7741` |
| 1988 | ~980 | fabricated |
| 1988 | ~1966 | fabricated |
| 3948 | ~3930 | fabricated |
| 3108, never served before | 0 | `ZEBRA-7741` |
| 3108, never served before | ~3080 | fabricated |
| 1988, repeat of the row that fabricated above | ~1966 | `ZEBRA-7741` |

The two 3108-token rows are the same fresh prompt with the needle moved, and
the last row is the same prompt that fabricated on its first run: the outcome
depends on the *position* of the needle and on what the cache happened to hold
before, not on the prompt's content.  Two structural limits of the
single-request profile make that memory unreliable, and both are inherited from
the reference Gaudi implementation rather than introduced by this port:

* The C1 compressed caches are a fixed two-page ring, and the block table only
  ever holds the first page.  `dsv4/state.py` allocates
  `RING_PAGES * PAGE_TOKENS // ratio` rows and sets `block_table[0] = 1`; the
  reference allocates exactly `2 * PAGE_TOKENS // ratio` rows
  (`~/src/1Cat-vLLM-Gaudi/vllm_gaudi/ops/deepseek_v41_paged_attention.py:169`)
  and sets the same `table[0] = 1` (`:206`).  Logical page 0 therefore always
  maps to physical page 1, while every later logical page recycles physical
  page 0.  The resident compressed history is the first page plus whichever
  page was written last, and a mid-prompt row read back through
  `physical_rows` returns another position's content.
* The 256-row SWA ring is a per-layer buffer, not part of the paged pool, so a
  radix-cache prefix hit restores the paged KV but not the ring; the decode
  window then mixes freshly written rows with rows left from an earlier
  request.

That predicts the table exactly: a needle inside the first 128 tokens rides
the always-preserved first page and is retrieved at any length (89, 167, 1988
at 0/~19, and the 3108-token head row), while a needle anywhere else is a
lottery (fail at ~145 and succeed at ~435 in the same 1988-token sweep, fail
on a first run and succeed on a repeat).  Closing the structural part needs the
full-context paged compressed cache plus a ring restore on prefix reuse, which
is past this port's single-request scope; the reference's own quality evidence
also only exercises short prompts.  Throughput is ~0.3 token/s (decode) and
~9.4 token/s (prefill) in eager mode.

### Verified deployment contract

`gaudi-host`, one node, eight Gaudi2 AIPs, HF safetensors checkpoint
(`/data/DeepSeek-V4.1-Flash`, 48 shards) loaded directly — there is no
conversion step, but the loader has to handle the checkpoint's own dtypes (see
the block-FP8 and e8m0 fixes above).

* `GC_KERNEL_PATH` points at the built `custom_deepseek_v41_*` kernel database
  and the library is not also dyn-loaded.
* `PT_HPU_LAZY_MODE=0`.  Eager is required: lazy mode pays a 225-240 s Synapse
  compile per layer.
* `--mem-fraction-static 0.80`.  Eager has no whole-graph memory reuse, and
  0.95 dies on a 600 MB `PT_DEVMEM` allocation at the first
  `PagedCSA2Attention` build.
* `--tp-size 8 --ep-size 8 --moe-a2a-backend none --page-size 128
  --context-length 8192 --disable-overlap-schedule`.  `--tp-size 8` is the
  geometry the kernels are built for; `--ep-size 8` shards the routed experts
  to 48 per rank instead of replicating all 384 on every rank, which is the
  memory and device-FLOP contract (`experts=48 ... w3=(5120, 1152) ep_size=8` on
  all eight ranks, and the 288 -> 384 prepared pad is gone).  `--ep-size 8`
  needs `_can_fuse_padded_region` to refuse HPU, since the DP/EP padded-row path
  reaches a Triton kernel with no Gaudi driver; `test_gaudi_v41_padded_rows.py`
  pins that guard.
* One request in flight.  `forward_batch` is not ported and the C1 prefill and
  decode paths assume a single contiguous prompt, so a deployment should keep
  `--max-running-requests 1`; a larger value lets the scheduler hand the port a
  two-request step it would answer wrongly.

Optional, and the only large lever measured so far: **the decode step capture.**
`SGLANG_HPU_DSV4_STEP_GRAPH=1` compiles the whole 40-layer decode loop as one
`hpu_backend` program (`dsv4/capture.py`) and takes ITL from 2.06 s/token to
**315 ms median / 3.1 token/s** on this contract - 6.6x - at the cost of a
measured change in greedy output (21/24 on `dsv4/coherence_sweep.py` against the
eager run of the same revision; see `STEP_LATENCY_NOTES.md` 6.13).  The first
decode pays one cold trace and compile, so a deployment that serves a few
tokens and exits should leave it off; `PT_HPU_RECIPE_CACHE_CONFIG` does not
remove that cost (same section).  Leave it off unless the output change is
acceptable for the workload.

Measured: ~9.4 token/s prefill, ~0.35-0.48 token/s decode eager and ~3.1
token/s with the step capture, 240/240
`test/registered/unit/test_gaudi_v41_*.py` passing, and the coherent greedy
generations in E18/E19/E20 (`~/E20` is the pushed tree).

### Decode cost profile, and the first step out of eager dispatch

Decode runs at ~0.35-0.42 token/s because the step is *host*-bound, not
device-bound.  While a decoded token takes seconds, `hl-smi` reports 0-16% AIP
utilisation, and on this host a 5120x5120 matmul with a one-row operand takes
0.083 ms while one eager dispatch of a trivial op costs ~0.15 ms.  Timers placed
around the model, the decoder layer, the attention orchestrator and the MXFP4
MoE (temporary, removed again) gave, per decoded token before the changes
below:

| section | per token | per layer |
| --- | --- | --- |
| MXFP4 routed experts | 0.98 s | 25 ms |
| attention (CSA2 + RoPE + output) | 0.19 s | 5 ms |
| rest of the layer body | 0.68 s | 17 ms |
| `model_runner.forward` total | 1.85 s | 46 ms |
| sampler | ~0 | |
| scheduler / detokenizer / request glue | ~0.9-1.3 s | |

Two changes came out of that:

* `HpuMxfp4MoeWeights` now builds its per-expert operator-ABI views once.  The
  MoE takes one tensor per expert, and rebuilding 4 x 384 views on every call
  cost ~2.5 ms per layer, i.e. a tenth of a second per token; the reference
  caches its lists the same way
  (`~/src/1Cat-vLLM-Gaudi/vllm_gaudi/extension/ops.py:807`).
* `SGLANG_HPU_DSV4_DECODE_GRAPH=1` captures the decode branch with
  `torch.compile(..., backend=hpu_backend)` once per (layer, search bucket).
  The branch takes two tensors and reads no position back to the host, so a
  single program serves every step inside a bucket.  `~/E24`: 320 binds
  (8 ranks x 40 layers, no recompiles), ~0.4 s to compile one layer, and the
  measured forward drops from 1.85 s to 1.30 s per token; end to end the same
  request went from 0.354 to 0.386 token/s, the rest of the win being hidden by
  the scheduler-side cost above.  The flag stays off by default because the
  first step in each bucket pays that compile, and a deployment should prewarm
  the buckets it serves.

The remaining work is the same lever, applied wider: capture the whole decoder
layer with a tensor-only signature so the 1536 expert tensors become graph
constants instead of per-call arguments, and hoist the per-step metadata
(`forward_batch` modes, `seq_lens`) into host scalars - which is what the
reference does with its bucketed `models/deepseek_v41_program.py`.  The MoE is
then the open question: 25 ms per layer is far above the ~0.03 ms its expert
weights would take to stream, and the 1536-argument call is the obvious suspect
for the difference, but a standalone measurement of that call could not be made
on this host (the device is exclusive, and the probe's own graph failed to
compile).

### The prepared MXFP4 MoE operator: it breaks this model, and only just

The routing path was ported twice. The per-expert operator takes the
checkpoint's own layout, one tensor per expert. The prepared operator
(`custom_deepseek_v41_mxfp4_prepared_moe_bf16_gaudi2`) takes the same experts
repacked into the vendor's 16-bit block stream, which is what the reference
deployment uses for its single-token decode
(`vllm_gaudi/extension/ops.py:2390`).

Serves that used it are incoherent and serves that do not are coherent, and it
took three wrong turns to establish that. The evidence, all at the same server
settings, the same three prompts and the same `--page-size`, `--context-length`
and request cap:

| run | routed experts | `--mem-fraction-static` | KV pool | `2+2=` |
| --- | --- | --- | --- | --- |
| `~/E40` | per-expert | 0.80 | 28.87 GB | `4\n2+2=4\n` |
| `~/E41` | per-expert | 0.55 | 6.40 GB | `4\n2+2=4\n` |
| `~/E36` | prepared, layers 0-19 | 0.55 | 6.40 GB | `2=2=2=2=` |
| `~/E34` | prepared, all layers | 0.55 | 6.40 GB | `2=2=2=2=` |
| `~/E32`, `~/E35` | per-expert | 0.80 | 28.87 GB | `4\n2+2=4\n` |

The first two turns were caused by the layout, not the evidence. The prepared
stream doubles the resident expert bytes, so the runs that used it also lowered
`--mem-fraction-static` to 0.55 to make room; that is what put the KV pool at
6.40 GB in every incoherent run, and it made "prepared" and "small pool"
indistinguishable. `~/E39` (per-expert, 0.55) appeared to exonerate the
operator, and `~/E40` (per-expert, 0.80) appeared to convict it -- but both
verdicts rested on two one-token prompts, `4` and `Hello`, which this model
renders as a degenerate loop under *every* configuration (`\n44\n4\n4\n4`,
` Hello Hello\n`). `~/E41` is the run that settles it: per-expert layout,
`MEMFRAC=0.55`, `available_bytes=6.40 GB`, `max_total_num_tokens=3920256`, and
it serves `4\n2+2=4\n` and ` Paris. The Eiffel Tower is`. The pool is innocent
and the prepared layout is the trigger. Use `~/check.py`, not `~/tt.py`.

What the operator changes per layer is small: the live A/B inside `~/E36` puts
it within one or two bfloat16 ulps of the per-expert operator at one, four and
one hundred and ninety-three tokens (`MOE AB ... max|d|=9.8e-04
max|ref|=1.7e-01`), and an isolated probe finds it bit-identical to the
per-expert result at one token. This model is evidently close enough to that
edge that a rounding per layer, over twenty or forty of them, flips the greedy
decode. Which term does it is **not attributed and no longer worth
attributing**: the prepared graph clamps `gate <= 10` and `up` to `[-10, 10]`,
which the per-expert kernel cannot, it feeds the router as float32 where the
per-expert kernel takes bfloat16, and above its token limit it tiles - but the
table below shows the operator is also 1.7x slower per decoded token and 48x
slower on a 512-token tile while costing twice the expert bytes, so it is
dominated on every axis that matters here and the path stays opt-in. The A/B
scaffolding that was used to localise this (`SGLANG_HPU_DSV4_MOE_DEBUG`,
`..._DEBUG_LAYERS`, `..._DEBUG_USE_GENERIC`, `_compare_with_generic`,
`_describe_operands`) has been deleted from `moe.py`; `~/E36` and `~/E34`
remain the evidence for the numerical claim above.

Its cost is the reason it is not the default, and the cost is not in doubt:

| | per-expert | prepared |
| --- | --- | --- |
| decode, compiled | 0.199 ms | 0.333 ms |
| 512-token tile | 0.799 ms | 38.097 ms |
| expert bytes, 8-way shard | 23.9 GB | 46.4 GB |

`SGLANG_HPU_DSV4_PREPARED_MOE` therefore defaults to `0`; the layouts, the
padding, the Q16/S16 packing and the equivalence probes stay in the tree as the
description of the vendor's stream. For scale on the pool: `~/E38` shows
`--mem-fraction-static 0.32` does not boot at all (`Loaded weights leave no GPU
memory for the KV cache ... Raise --mem-fraction-static above 0.478`), and the
same layout at 0.55 against 0.80 costs ~40% of decode throughput
(`~/E41` 3.11 s/token against `~/E40` 2.16 s/token) -- worth a second look,
since neither run is short of KV pages for an eight-token generation.
