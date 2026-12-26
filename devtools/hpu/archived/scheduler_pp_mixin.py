from __future__ import annotations

import logging
import os
import time

from sglang.srt.utils import is_hpu
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from functools import partial

import torch
#: Wall-clock accounting for the PP hand-off, gated by ``SGLANG_HPU_DSV41_PP_TIMING``.  The hand-off is a protocol round
#: trip, not a compute kernel: it cannot be ablated with a no-op (both stages would block), so it is timed instead
#: (SERVING_PERFORMANCE.md 372).
_PP_TIMING = {"send": 0.0, "recv": 0.0, "calls": 0}


#: Methods of the PP loop whose host wall time is accumulated under SGLANG_HPU_DSV41_PP_TIMING=2.  Host
#: ``perf_counter`` only - no device barrier - so the served step is unchanged and a blocking receive shows up as the
#: wait it is.
_PP_PHASES = (
    "ingest_requests",
    "get_next_batch_to_run",
    "_pp_recv_proxy_tensors",
    "_pp_commit_send_output_work_and_preprocess_output_tensors",
    "_pp_launch_batch",
    "_pp_process_batch_result",
    "_pp_send_proxy_to_next_stage",
    "_pp_send_pyobj_to_next_stage",
    "_pp_commit_comm_work",
    "_pp_commit_proxy_send_work",
    "_pp_take_deferred_result",
    "_pp_drain_device_token",
    "_pp_recv_outputs_for",
    "_pp_wait_forward_dependencies",
    "_pp_send_dict_to_next_stage",
    "_pp_recv_dict_from_prev_stage",
    "_pp_pull_provider",
)


class _HostReadyEvent:
    """An already-complete stand-in for a D2H event, for results that arrived on the host."""

    def synchronize(self) -> None:
        return None

    def query(self) -> bool:
        return True


_HOST_READY = _HostReadyEvent()


def _all_on_host(tensors: Dict[str, torch.Tensor]) -> bool:
    return all(
        not isinstance(value, torch.Tensor) or value.device.type == "cpu"
        for value in tensors.values()
    )


_TOKEN_LOG: list = []
_TOKEN_LOG_PATH = os.environ.get("SGLANG_HPU_DSV41_TOKEN_LOG")


def _token_log(scheduler, point: str, mb, rids, values, *extra) -> None:
    """In-memory record of one hand-off point (no per-token I/O; flushed every 64 records), for the
    alone-versus-concurrent diff of 485."""
    if not _TOKEN_LOG_PATH:
        return
    import time as _t

    _TOKEN_LOG.append((_t.monotonic(), point, mb, rids, values, *extra))
    if len(_TOKEN_LOG) >= 64:
        parallel = get_parallel()
        path = _TOKEN_LOG_PATH.replace("{rank}", f"pp{parallel.pp_rank}tp{parallel.tp_rank}")
        with open(path, "a") as handle:
            for record in _TOKEN_LOG:
                handle.write(repr(record) + "\n")
        _TOKEN_LOG.clear()


def _pp_phase_timing_enabled() -> bool:
    import os as _os

    return _os.environ.get("SGLANG_HPU_DSV41_PP_TIMING", "0") in ("2", "4")


def _install_pp_phase_timers(scheduler) -> None:
    """Wrap each phase method on this scheduler instance and report per-token averages every 32 launches."""
    import time as _t

    totals = {name: 0.0 for name in _PP_PHASES}
    state = {"launches": 0, "t0": _t.perf_counter()}

    import os as _os

    profile_launches = _os.environ.get("SGLANG_HPU_DSV41_PP_TIMING") == "4"
    # Two one-shot profiles: launches 200-231 (single-row decode) and the first 32 launches of 2+ rows.
    profiler = {"prof": None, "done": False, "rows_prof": None, "rows_n": 0, "rows_done": False}

    def report(prof, tag):
        import io
        import pstats

        for order, label, count in (("cumulative", "pp-profile", 60), ("tottime", "pp-profile-self", 40)):
            out = io.StringIO()
            pstats.Stats(prof, stream=out).sort_stats(order).print_stats(count)
            print(f"[{label}] rank_pp={scheduler.pp_group.rank_in_group} {tag}:\n{out.getvalue()}", flush=True)

    def wrap(name, fn):
        def timed(*args, **kwargs):
            start = _t.perf_counter()
            prof = None
            rows_prof = None
            if name == "_pp_launch_batch" and profile_launches:
                import cProfile

                batch = args[1] if len(args) > 1 else kwargs.get("cur_batch")
                rows = batch.batch_size() if batch is not None else 0
                if rows >= 2 and not profiler["rows_done"]:
                    profiler["rows_seen"] = profiler.get("rows_seen", 0) + 1
                    if profiler["rows_seen"] > 500:
                        if profiler["rows_prof"] is None:
                            profiler["rows_prof"] = cProfile.Profile()
                        rows_prof = profiler["rows_prof"]
                        rows_prof.enable()
                elif rows == 1 and not profiler["done"] and state["launches"] >= 200:
                    if profiler["prof"] is None:
                        profiler["prof"] = cProfile.Profile()
                    prof = profiler["prof"]
                    prof.enable()
            try:
                return fn(*args, **kwargs)
            finally:
                if rows_prof is not None:
                    rows_prof.disable()
                    profiler["rows_n"] += 1
                    if profiler["rows_n"] >= 32:
                        report(rows_prof, "32 launches of 2+ rows (after 500)")
                        profiler["rows_done"] = True
                if prof is not None:
                    prof.disable()
                    if state["launches"] >= 231:
                        report(prof, "32 launches")
                        profiler["done"] = True
                totals[name] += _t.perf_counter() - start
                if name == "_pp_launch_batch":
                    state["launches"] += 1
                    if state["launches"] % 32 == 0:
                        wall = _t.perf_counter() - state["t0"]
                        parts = " ".join(
                            f"{key.strip('_')}={1e3 * value / 32:.2f}" for key, value in totals.items() if value
                        )
                        print(
                            f"[pp-phase] rank_pp={scheduler.pp_group.rank_in_group} per-token ms: "
                            f"wall={1e3 * wall / 32:.2f} {parts}",
                            flush=True,
                        )
                        for key in totals:
                            totals[key] = 0.0
                        state["t0"] = _t.perf_counter()

        return timed

    for name in _PP_PHASES:
        fn = getattr(scheduler, name, None)
        if fn is not None:
            setattr(scheduler, name, wrap(name, fn))


def _pp_timing_enabled() -> bool:
    import os as _os

    return _os.environ.get("SGLANG_HPU_DSV41_PP_TIMING", "0").lower() in ("1", "true")



import torch.distributed

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.utils import DisaggregationMode, poll_and_all_reduce_attn_cp_tp_group
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.distributed.parallel_state import P2PWork
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.hardware_backend.hpu import keep_warm as hpu_keep_warm
from sglang.srt.hardware_backend.hpu import decode_pull as hpu_decode_pull
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    allocate_distinct_stream,
    get_logprob_dict_from_result,
    get_logprob_from_pp_outputs,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec
from sglang.srt.sampling.sampling_observer_pp import (
    add_auxiliary_output_to_pp_tensors,
    pop_auxiliary_output_from_pp_tensors,
)
from sglang.srt.utils import DynamicGradMode, point_to_point_pyobj
from sglang.srt.utils.common import is_npu, is_xpu

_is_npu = is_npu()
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


def _pp_can_skip_output_comm(batch: ScheduleBatch) -> bool:
    """Check if output send/recv can be skipped for this batch."""
    return (
        envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.get()
        and batch is not None
        and batch.forward_mode == ForwardMode.EXTEND
        and len(batch.reqs) == 1
        and not batch.contains_last_prefill_chunk
        and not batch.return_logprob
    )


def _pp_exchange_outputs_before_forward(
    cur_batch: Optional[ScheduleBatch],
    spec_relay: bool,
    is_last_rank: bool,
    async_batch_depth: int,
) -> bool:
    """Extend microbatches launch first: they need nothing from the relay, and
    exchanging first caps every stage at (pp_size - 1) / pp_size. A verify round
    must exchange first or the ring deadlocks on its tree rebuild."""
    if async_batch_depth > 0:
        return True
    if not spec_relay or is_last_rank or cur_batch is None:
        return False
    return not (cur_batch.forward_mode.is_extend() or cur_batch.is_extend_in_batch)


@dataclass
class PPBatchMetadata:
    can_run_cuda_graph: bool
    # PP+spec: forward-time snapshot of the microbatch (ScheduleBatch.copy()).
    # The live mb object can be merged/filtered in place before its relayed
    # result arrives, so relayed tensors must be applied against the
    # composition that actually ran the forward.
    fwd_batch: Optional[ScheduleBatch] = None
    verify_out_cache_loc: Optional[torch.Tensor] = None
    # The request-pool rows the forward ran on: the live batch may merge a
    # newly prefilled request before this microbatch's deferred result arrives
    # (``merge_batch`` builds new index tensors, so this one keeps its rows).
    fwd_req_pool_indices: Optional[torch.Tensor] = None


# Requests one PD decode admission agreement covers per queue (``_pp_pd_post_agreement``).
_PP_PD_AGREE_CAP = 64


class SchedulerPPMixin:
    # Gated PP+spec relay flow. Class-level default so schedulers that never
    # ran init_pp_loop_state (plain TP, unit-test doubles) read False;
    # init_pp_loop_state overwrites it per instance.
    _pp_spec_relay: bool = False

    @DynamicGradMode()
    def event_loop_pp(self: Scheduler):
        """
        A scheduler loop for pipeline parallelism.
        Notes:
        1. Each stage runs in the same order and is notified by the previous stage.
        2. We use async send but sync recv to avoid desynchronization while minimizing the communication overhead.
        3. We can use async batch depth to buffer the outputs in the last stage for to allow overlapping the GPU computation and CPU processing and avoid last PP rank staggler.

        Unified Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        recv ith proxy from previous stage
        run ith batch
        recv prev (i+1)% mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch (can be run in parallel with the curr batch GPU computation)
        send ith req to next stage
        send ith proxy to next stage
        send current stage's outputs to next stage(can be stashed and delayed to send later)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.

        ====================================================================
        """
        self.init_pp_loop_state()
        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                self._pp_current_mb = mb_id
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size
                with torch.profiler.record_function("recv_requests"):
                    hpu_decode_pull.trace(f"ingest begin mb={mb_id}")
                    recv_reqs = self.ingest_requests()
                    hpu_decode_pull.trace("ingest end")
                if not self.pp_group.is_last_rank:
                    if hpu_decode_pull.enabled() and self.pp_group.is_first_rank:
                        # A request send completes when the next stage takes it at the top of its iteration, after
                        # its step; under decode pull this stage must not wait for that before scheduling the next
                        # step, so only finished sends are dropped here.  Gloo send works do not all report completion
                        # until waited, so the list grew every iteration, idle or not, and its scan slowed decode from
                        # 13.7 to ~55 ms within minutes of uptime (SERVING_PERFORMANCE.md 426).  The next stage takes
                        # one request message per iteration, so a send a few iterations old has been received: wait
                        # on those, which returns at once.
                        pending = [w for w in self.send_req_work if not w.work.is_completed()]
                        while len(pending) > 4:
                            pending.pop(0).work.wait()
                        self.send_req_work = pending
                    else:
                        self._pp_commit_comm_work(self.send_req_work)
                        self.send_req_work = []
                    with torch.profiler.record_function("send_reqs_to_next_stage"):
                        self.send_req_work = self.send_req_work + list(
                            self._pp_send_pyobj_to_next_stage(
                                recv_reqs,
                                async_send=True,
                            )
                        )
                if self.disaggregation_mode == DisaggregationMode.DECODE:
                    self._pp_pd_decode_admit()
                pull_outputs = None
                pull_launch_deferred = False
                relaunch = False
                if (
                    mb_id in self._pp_pull_pending
                    and self.waiting_queue
                    # A PD decode instance at its running limit cannot take a waiting request in: taking the result
                    # first would only drop the pull's overlap, ~8 ms a four-row step for as long as one waits (509).
                    and (
                        self.disaggregation_mode != DisaggregationMode.DECODE
                        or len(self.running_batch.reqs) < self.max_running_requests
                    )
                ):
                    # New requests may be scheduled now: take the deferred result first, as the loop always did.
                    hpu_decode_pull.trace(f"take deferred first mb={mb_id} waiting={len(self.waiting_queue)}")
                    pull_outputs = self._pp_take_deferred_result(mb_id)
                with torch.profiler.record_function("get_next_batch_to_run"):
                    plan = self._pp_plan_next_batch()
                    self.running_batch = plan.running_batch
                    self.mbs[mb_id] = plan.batch_to_run
                self.running_mbs[mb_id] = self.running_batch
                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                if hpu_decode_pull.tracing():
                    hpu_decode_pull.trace(
                        f"plan mb={mb_id} "
                        f"{(cur_batch.forward_mode.name + ' ' + str([r.rid[-6:] for r in cur_batch.reqs])) if cur_batch else None} "
                        f"running={[r.rid[-6:] for r in self.running_batch.reqs] if self.running_batch else None} "
                        f"waiting={[r.rid[-6:] for r in self.waiting_queue]} pending={sorted(self._pp_pull_pending)} "
                        f"budget={self._hpu_pp_admission_budget()} avail={self.token_to_kv_pool_allocator.available_size()} "
                        f"chunked={self.chunked_req.rid[-6:] if self.chunked_req else None} "
                        f"mbs={[(b.forward_mode.name, [(r.rid[-6:], r.finished()) for r in b.reqs]) if b else None for b in self.mbs]} "
                        f"running_mbs={[[(r.rid[-6:], r.finished()) for r in b.reqs] if b else None for b in self.running_mbs]} "
                        f"last={[(b.forward_mode.name, [r.rid[-6:] for r in b.reqs]) if b else None for b in self.last_mbs]} "
                        f"full={self.running_batch.batch_is_full} req_avail={self.req_to_token_pool.available_size()} "
                        f"alloc={self.get_num_allocatable_reqs(len(self.running_batch.reqs), running_batch=self.running_batch)} "
                        f"delayer={self.min_free_slots_delayer is not None}"
                    )
                pull_launch = mb_id in self._pp_pull_pending and (
                    cur_batch is self._pp_pull_target.get(mb_id)
                    and self._pp_pull_eligible(cur_batch)
                    and [r.rid for r in cur_batch.reqs] == self._pp_pull_rids.get(mb_id)
                )
                if mb_id in self._pp_pull_pending and hpu_decode_pull.tracing():
                    held = self._pp_pull_target.get(mb_id)
                    hpu_decode_pull.trace(
                        f"pull decision mb={mb_id} launch={pull_launch} same_batch={cur_batch is held} "
                        f"cur={[r.rid[-6:] for r in cur_batch.reqs] if cur_batch else None} "
                        f"held={[r.rid[-6:] for r in held.reqs] if held else None} waiting={len(self.waiting_queue)}"
                    )
                if mb_id in self._pp_pull_pending and not pull_launch:
                    pull_outputs = self._pp_take_deferred_result(mb_id)
                self.cur_batch_for_debug = cur_batch
                next_pp_outputs = None
                next_batch_result = None
                d2h_event = None
                exchanged_before_recv = False
                if (
                    self.pp_group.is_last_rank
                    and cur_batch is not None
                    and self._pp2_pipeline_enabled()
                    and not self._pp_other_microbatches_idle(mb_id)
                ):
                    # PP2 pipeline: the other microbatch's result goes out before this stage waits for its
                    # proxy - the first stage sends that proxy only after it took this result.
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                    exchanged_before_recv = True
                if cur_batch:
                    server_is_idle = False
                    hpu_decode_pull.trace(f"recv proxy begin mb={mb_id}")
                    if _pp_timing_enabled():
                        import time as _t

                        _t0 = _t.perf_counter()
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()
                        _PP_TIMING["recv"] += _t.perf_counter() - _t0
                    else:
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()
                exchange_outputs_before_forward = _pp_exchange_outputs_before_forward(
                    cur_batch=cur_batch,
                    spec_relay=self._pp_spec_relay,
                    is_last_rank=self.pp_group.is_last_rank,
                    async_batch_depth=get_parallel().pp_async_batch_depth,
                )
                if exchanged_before_recv:
                    exchange_outputs_before_forward = True
                if exchange_outputs_before_forward and not exchanged_before_recv:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch and pull_launch and mb_id in self._pp_device_token_pending:
                    # The last stage sends step N's token on the device: launch N+1 behind it, then take N's result.
                    self._pp_device_token_pending.discard(mb_id)
                    hpu_decode_pull.install_device(mb_id)
                    try:
                        result, self.launch_event = self._pp_launch_batch(
                            mb_id,
                            cur_batch,
                            pp_proxy_tensors,
                            self.mb_metadata,
                            self.last_rank_comm_queue,
                        )
                    finally:
                        hpu_decode_pull.uninstall_device()
                    # The previous launch's proxy went out inside this launch's replay gate (between steps);
                    # this launch's proxy waits for the next launch's gate.
                    if self._pp2_pipeline_enabled() and not self._pp_other_microbatches_idle(mb_id):
                        self._pp2_defer_proxy(result, mb_id, cur_batch)
                        pull_launch_deferred = True
                    pull_outputs = self._pp_take_deferred_result(mb_id)
                    if any(req.finished() for req in cur_batch.reqs):
                        # Step N finished the request: the launched step's proxy is never sent, so the last stage
                        # never runs it.
                        if pull_launch_deferred:
                            self._pp2_deferred_proxy = None
                            pull_launch_deferred = False
                        launched = cur_batch
                        cur_batch = None
                        self.mbs[mb_id] = None
                        self._pp_drop_finished_from_running(mb_id)
                        self._pp_undo_decode_plan(mb_id, launched)
                        relaunch = bool(launched.reqs)
                elif cur_batch and pull_launch:
                    # The host pull takes the deferred result inside the launch: the last stage must have the
                    # other microbatch's proxy first, posted with no step in flight.
                    self._pp2_flush_deferred_proxy(between_steps=True)
                    hpu_decode_pull.install(partial(self._pp_pull_provider, mb_id))
                    try:
                        result, self.launch_event = self._pp_launch_batch(
                            mb_id,
                            cur_batch,
                            pp_proxy_tensors,
                            self.mb_metadata,
                            self.last_rank_comm_queue,
                        )
                    except hpu_decode_pull.PullAbort:
                        # The pulled token finished the request: nothing of this step ran or was sent.
                        launched = cur_batch
                        cur_batch = None
                        self.mbs[mb_id] = None
                        self._pp_drop_finished_from_running(mb_id)
                        self._pp_undo_decode_plan(mb_id, launched)
                        relaunch = bool(launched.reqs)
                    finally:
                        pulled = hpu_decode_pull.uninstall()
                    if not pulled:
                        raise RuntimeError("decode pull: the launch never pulled its input token")
                    pull_outputs = self._pp_pull_outputs
                    self._pp_pull_outputs = None
                elif cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if relaunch:
                    # Rows survived the dropped step: plan again, now from the state the last stage planned this
                    # microbatch's step from in this round, and launch that step as an ordinary one (492).
                    self.last_batch = self.last_mbs[mb_id]
                    plan = self._pp_plan_next_batch(admit=False)
                    self.running_batch = plan.running_batch
                    self.running_mbs[mb_id] = self.running_batch
                    self.mbs[mb_id] = cur_batch = plan.batch_to_run
                    pull_launch = False
                    if cur_batch:
                        result, self.launch_event = self._pp_launch_batch(
                            mb_id,
                            cur_batch,
                            pp_proxy_tensors,
                            self.mb_metadata,
                            self.last_rank_comm_queue,
                        )
                if pull_outputs is not None:
                    # The deferred result is relayed to the next stage in this iteration's exchange, where the
                    # ordinary loop relays what it received the iteration before.
                    self.pp_outputs = pull_outputs
                proxy_sent_early = pull_launch_deferred
                if cur_batch is None or not pull_launch:
                    # No launch this iteration, or a launch that did not pass the replay gate (a prefill, whose
                    # eager path has no gate): the held proxy goes out now, after the last native step.  A
                    # decode launch's gate already flushed it (no-op here).
                    self._pp2_flush_deferred_proxy(between_steps=True)
                if (
                    cur_batch
                    and not pull_launch
                    and not self.pp_group.is_last_rank
                    and self._pp2_pipeline_enabled()
                    and not self._pp_other_microbatches_idle(mb_id)
                ):
                    # Another microbatch is live: this launch's proxy goes out after the next launch, so the
                    # host issue of that launch overlaps this step on the device.
                    self._pp2_defer_proxy(result, mb_id, cur_batch)
                    proxy_sent_early = True
                defer_recv = (
                    not exchange_outputs_before_forward
                    and (cur_batch is None or self._pp2_pipeline_enabled())
                    and self._pp_pull_eligible(self.mbs[next_mb_id])
                )
                if not exchange_outputs_before_forward:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                            defer_recv=defer_recv,
                        )
                    )
                if defer_recv:
                    self._pp_pull_pending.add(next_mb_id)
                    self._pp_pull_target[next_mb_id] = self.mbs[next_mb_id]
                    self._pp_pull_rids[next_mb_id] = [r.rid for r in self.mbs[next_mb_id].reqs]
                    # The deferred batch is this microbatch's last batch from now, as on the branch that processes
                    # the result here: left at an earlier extend, the next plan merged that prompt into the running
                    # batch a second time (a first decode of several rows, 492).
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]
                    self._pp_pull_metadata[next_mb_id] = self.mb_metadata[next_mb_id]
                elif self.mbs[next_mb_id] is not None:
                    self._pp_drain_device_token(next_mb_id)
                    d2h_event.synchronize()
                    process_target = self.mbs[next_mb_id]
                    next_md = self.mb_metadata[next_mb_id]
                    if next_md is not None and next_md.fwd_batch is not None:
                        # PP+spec: process against the forward-time snapshot;
                        # the live mb may have been recomposed since launch.
                        process_target = next_md.fwd_batch
                    with torch.profiler.record_function("process_batch_result"):
                        self._pp_process_batch_result(
                            process_target,
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]
                if not self.pp_group.is_last_rank:
                    if cur_batch and not proxy_sent_early:
                        # On the first launch after the other microbatch went idle the send goes between steps:
                        # sent right after the launch it landed at the start of the launched native step and the
                        # stages stopped (474's deadlock, 490).  Every other iteration keeps the direct send: the
                        # host has just waited for the previous result, so the send lands after the step's
                        # exchanges - and waiting for the whole step cost 5 ms a token.
                        other_live = not self._pp_other_microbatches_idle(mb_id)
                        transition = (
                            not other_live and self.__dict__.get("_pp2_other_live_last", False)
                        ) or envs.SGLANG_HPU_PP_PROXY_BETWEEN_STEPS.get()
                        self._pp2_other_live_last = other_live
                        if _pp_timing_enabled():
                            import time as _t

                            _t0 = _t.perf_counter()
                            if transition:
                                self._pp2_defer_proxy(result, mb_id, cur_batch)
                                self._pp2_flush_deferred_proxy(between_steps=True)
                            else:
                                self._pp_send_proxy_to_next_stage(result, mb_id)
                            _PP_TIMING["send"] += _t.perf_counter() - _t0
                            _PP_TIMING["calls"] += 1
                            if _PP_TIMING["calls"] % 32 == 0:
                                _n = _PP_TIMING["calls"]
                                print(
                                    f"[pp-timing] calls={_n} send_avg={_PP_TIMING['send'] / _n * 1e3:.3f} ms "
                                    f"recv_avg={_PP_TIMING['recv'] / max(_n, 1) * 1e3:.3f} ms",
                                    flush=True,
                                )
                        elif transition:
                            self._pp2_defer_proxy(result, mb_id, cur_batch)
                            self._pp2_flush_deferred_proxy(between_steps=True)
                        else:
                            self._pp_send_proxy_to_next_stage(result, mb_id)

                self.pp_outputs = next_pp_outputs

            # When the server is idle, self-check and re-init some states
            if server_is_idle:
                self._sched_idled = True
                if self.disaggregation_mode != DisaggregationMode.DECODE or not (
                    self.disagg_decode_prealloc_queue.queue or self.disagg_decode_transfer_queue.queue
                ):
                    self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_prefill(self: Scheduler):
        """
        This is the prefill server event loop for pipeline parallelism.

        Notes:
        1. Following the same rules as the event_loop_pp.
        2. Adds extra steps for KV transfer process: bootstrap + release.

        Prefill Server Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        recv ith bootstrap req from previous stage
        recv ith transferred req from previous stage
        recv ith proxy from previous stage
        run ith batch
        recv prev (i+1) % mb_size th consensus bootstrapped req from previous stage
        local consensus on bootstrapped req
        recv prev (i+1) % mb_size th release req from previous stage
        local consensus on release req
        recv prev (i+1) % mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch (can be run in parallel with the curr batch GPU computation)
        send ith req to next stage
        send ith bootstrap req to next stage
        send ith transferred req to next stage
        send ith proxy to next stage
        send current stage's outputs to next stage (can be stashed and delayed to send later)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.
        ====================================================================

        There are two additional elements compared to the regular schedule:

        Bootstrap Requests + Release Requests:
        - Both can have local failure and need to be consensus on. PP needs to guarantee eventual consistency of local failure and flush malfunc requests out as soft error.

        """
        self.init_pp_loop_state()
        if self._pp2_pipeline_enabled():
            # The pipeline has the last stage send the other microbatch's result after each launch, which only
            # event_loop_pp's receive order matches; here the first stage waits for the batch just launched while
            # the last stage waits for its consensus, and both hang (SERVING_PERFORMANCE.md 509).
            raise RuntimeError("the PD prefill PP loop needs SGLANG_HPU_PP2_PIPELINE=0")

        # PD additional state initialization
        bmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_bootstrapped_rids: Optional[List[str]] = None
        transferred_rids: List[str] = []
        release_rids: Optional[List[str]] = None
        send_bootstrapped_work = []
        send_transfer_work = []
        send_consensus_bootstrapped_work = []
        send_release_work = []

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                self._pp_current_mb = mb_id
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_release_rids = None
                next_consensus_bootstrapped_rids = None
                d2h_event = None
                next_batch_result = None

                recv_reqs = self.ingest_requests()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                bootstrapped_rids = self._pp_pd_get_bootstrapped_ids()
                bmbs[mb_id] = bootstrapped_rids
                self._pp_commit_comm_work(send_bootstrapped_work)

                transferred_rids = self._pp_pd_get_prefill_transferred_ids()
                self._pp_commit_comm_work(send_transfer_work)
                tmbs[mb_id] = transferred_rids

                self.process_prefill_chunk(
                    last_batch=self.last_batch, running_batch=self.running_batch
                )
                self._process_hicache_events()
                prefill_plan = self.get_new_batch_prefill(self.running_batch)
                batch = prefill_plan.batch_to_run
                self.running_batch = prefill_plan.running_batch
                batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()

                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(cur_batch)
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                send_consensus_bootstrapped_work, consensus_bootstrapped_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        bmbs,
                        next_first_rank_mb_id,
                        consensus_bootstrapped_rids,
                        bootstrapped_rids,
                    )
                )
                send_release_work, release_rids = (
                    self._pp_pd_send_consensus_release_ids(
                        tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                    )
                )

                if bmbs[next_mb_id] is not None:
                    next_consensus_bootstrapped_rids = (
                        self._pp_recv_pyobj_from_prev_stage()
                    )
                    next_consensus_bootstrapped_rids = self.process_bootstrapped_queue(
                        next_consensus_bootstrapped_rids
                    )
                self._pp_commit_comm_work(send_consensus_bootstrapped_work)
                if tmbs[next_mb_id] is not None:
                    next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                self._pp_commit_comm_work(send_release_work)
                # post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    d2h_event.synchronize()
                    self._pp_process_batch_result(
                        self.mbs[next_mb_id],
                        next_batch_result,
                    )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if tmbs[next_mb_id] is not None:
                    self.process_disagg_prefill_inflight_queue(next_release_rids)
                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_pyobj_to_next_stage(
                        recv_reqs, async_send=True
                    )
                    send_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                        bootstrapped_rids, async_send=True
                    )
                    send_transfer_work = self._pp_send_pyobj_to_next_stage(
                        transferred_rids, async_send=True
                    )
                    if cur_batch:
                        self._pp_send_proxy_to_next_stage(result, mb_id)

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_bootstrapped_rids = next_consensus_bootstrapped_rids

                self.running_batch.batch_is_full = False

            # When the server is idle, self-check and re-init some states
            if server_is_idle:
                self._sched_idled = True
                if len(self.disagg_prefill_inflight_queue) == 0:
                    self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_decode(self: Scheduler):
        self.init_pp_loop_state()

        # PD additional state initialization
        rmbs = [None] * self.pp_loop_size
        pmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_retract_rids: Optional[List[str]] = None
        consensus_prealloc_rids: Optional[List[str]] = None
        release_rids: Optional[List[str]] = None  # consensus transferred rids
        send_retract_work = []
        send_prealloc_work = []
        send_transfer_work = []
        send_consensus_retract_work = []
        send_consensus_prealloc_work = []
        send_release_work = []

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                self._pp_current_mb = mb_id
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_consensus_retract_rids = None
                next_consensus_prealloc_rids = None
                next_release_rids = None
                d2h_event = None
                next_batch_result = None

                recv_reqs = self.ingest_requests()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                # reaching consensus through PP ranks
                retract_rids = self._pp_pd_get_retract_ids(mb_id)
                rmbs[mb_id] = retract_rids
                self._pp_commit_comm_work(send_retract_work)

                prealloc_rids = self._pp_pd_get_prealloc_ids()
                pmbs[mb_id] = prealloc_rids
                self._pp_commit_comm_work(send_prealloc_work)

                transferred_rids = self._pp_pd_get_decode_transferred_ids()
                tmbs[mb_id] = transferred_rids
                self._pp_commit_comm_work(send_transfer_work)

                # get batch to run and proxy tensors if needed
                plan = self.get_next_disagg_decode_batch_to_run(
                    running_batch=self.running_batch
                )
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = None
                    if not cur_batch.forward_mode.is_prebuilt():
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()

                # early send output if possible
                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()

                if cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )

                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )

                # reach consensus on last rank and send to PP=0
                # otherwise, just pass along previous consensus
                send_consensus_retract_work, consensus_retract_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        rmbs,
                        next_first_rank_mb_id,
                        consensus_retract_rids,
                        retract_rids,
                    )
                )

                send_consensus_prealloc_work, consensus_prealloc_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        pmbs,
                        next_first_rank_mb_id,
                        consensus_prealloc_rids,
                        prealloc_rids,
                    )
                )

                send_release_work, release_rids = (
                    self._pp_pd_send_consensus_release_ids(
                        tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                    )
                )

                if get_disagg().disaggregation_decode_enable_offload_kvcache:
                    self.decode_offload_manager.check_offload_progress()

                if rmbs[next_mb_id] is not None:
                    next_consensus_retract_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_retract_rids = self.process_retract_queue(
                        next_consensus_retract_rids
                    )
                self._pp_commit_comm_work(send_consensus_retract_work)

                if pmbs[next_mb_id] is not None:
                    next_consensus_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_prealloc_rids = self.process_prealloc_queue(
                        next_consensus_prealloc_rids
                    )
                self._pp_commit_comm_work(send_consensus_prealloc_work)

                if tmbs[next_mb_id] is not None:
                    next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_release_rids = self.process_decode_transfer_queue(
                        next_release_rids
                    )
                self._pp_commit_comm_work(send_release_work)

                # post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    if not self.mbs[next_mb_id].forward_mode.is_prebuilt():
                        d2h_event.synchronize()
                        self._pp_process_batch_result(
                            self.mbs[next_mb_id],
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_pyobj_to_next_stage(
                        recv_reqs, async_send=True
                    )
                    send_retract_work = self._pp_send_pyobj_to_next_stage(
                        retract_rids, async_send=True
                    )
                    send_prealloc_work = self._pp_send_pyobj_to_next_stage(
                        prealloc_rids, async_send=True
                    )
                    send_transfer_work = self._pp_send_pyobj_to_next_stage(
                        transferred_rids, async_send=True
                    )
                    if cur_batch and not cur_batch.forward_mode.is_prebuilt():
                        self._pp_send_proxy_to_next_stage(result, mb_id)

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_retract_rids = next_consensus_retract_rids
                consensus_prealloc_rids = next_consensus_prealloc_rids

                self.running_batch.batch_is_full = False

            # When the server is idle, self-check and re-init some states
            queue_size = (
                len(self.waiting_queue)
                + len(self.disagg_decode_transfer_queue.queue)
                + len(self.disagg_decode_prealloc_queue.queue)
            )
            if get_disagg().disaggregation_decode_enable_offload_kvcache:
                queue_size += len(self.decode_offload_manager.ongoing_offload)

            if server_is_idle:
                self._sched_idled = True
                if queue_size == 0:
                    self.on_idle()

    def init_pp_loop_state(self: Scheduler):
        if _pp_phase_timing_enabled():
            _install_pp_phase_timers(self)
        if os.environ.get("SGLANG_HPU_PP_TRACE") == "1":
            import faulthandler
            import signal

            faulthandler.register(signal.SIGUSR2, all_threads=True, chain=True)
        stack_file = os.environ.get("SGLANG_HPU_DSV41_STACK_FILE")
        if stack_file:
            # ``kill -USR2`` writes every thread's stack here: the schedulers' stderr does not reach the boot log.
            import faulthandler
            import signal

            path = stack_file.replace("{rank}", f"pp{get_parallel().pp_rank}tp{get_parallel().tp_rank}")
            self._pp_stack_file = open(path, "a")
            faulthandler.register(signal.SIGUSR2, file=self._pp_stack_file, all_threads=True, chain=True)
        if envs.SGLANG_HPU_SCHED_SWITCH_INTERVAL_US.get() > 0:
            import sys

            # The scheduler thread waits to reacquire the GIL after each native call that releases it (495).
            sys.setswitchinterval(envs.SGLANG_HPU_SCHED_SWITCH_INTERVAL_US.get() / 1e6)
        self.pp_loop_size: int = (
            get_parallel().pp_size + get_parallel().pp_async_batch_depth
        )
        self.mbs = [None] * self.pp_loop_size
        self.last_mbs = [None] * self.pp_loop_size
        # PP2 on Gaudi: the last stage's sent output dicts, by the microbatch object, taken instead of the ring.
        self._pp2_local_outputs: Dict[int, deque] = {}
        # PP2 pipeline: the first stage's launch whose proxy goes out after the next launch.
        self._pp2_deferred_proxy = None
        if is_hpu() and not self.pp_group.is_last_rank:
            from sglang.srt.hardware_backend.hpu import tp2_prepared

            tp2_prepared.register_between_steps(self._pp2_flush_deferred_proxy)
        self.running_mbs = [
            ScheduleBatch(reqs=[], batch_is_full=False)
            for _ in range(self.pp_loop_size)
        ]
        self.mb_metadata: List[Optional[PPBatchMetadata]] = [None] * self.pp_loop_size
        self.pp_outputs: Optional[PPProxyTensors] = None
        self.last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]] = deque()
        self._pp_spec_relay = (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and get_parallel().pp_size > 1
            and not self.spec_algorithm.is_none()
        )

        self.send_req_work = []
        self.send_proxy_work = []
        self.send_output_work = []
        # Decode pull (hardware_backend/hpu/decode_pull.py): the slot whose result is deferred to its next launch.
        self._pp_pull_pending: set = set()
        self._pp_pull_target: Dict[int, ScheduleBatch] = {}
        # The requests each deferred batch held: a pull launch needs the same rows in the same order (492).
        self._pp_pull_rids: Dict[int, List[str]] = {}
        self._pp_pull_metadata: Dict[int, Optional[PPBatchMetadata]] = {}
        self._pp_pull_outputs = None
        # Proxies went out asking the last stage for those microbatches' tokens on the device, not yet received.
        self._pp_device_token_pending: set = set()
        self.send_proxy_requires_forward_fence = False
        self.launch_event = None
        self.pp_proxy_recv_event = None
        self.pp_send_done_event = None
        # With SGLANG_PP_COMM_OVERLAP, PP tensor sends/recvs run on a dedicated
        # stream so async sends do not fence the next forward through the
        # scheduler stream. Otherwise they stay on the current stream.
        self.pp_comm_stream = None
        self.pp_comm_stream_ctx = nullcontext()
        if (
            envs.SGLANG_PP_COMM_OVERLAP.get()
            and torch.cuda.is_available()
            and str(self.device).startswith("cuda")
        ):
            self.pp_comm_stream = allocate_distinct_stream(
                self.device_module,
                (self.schedule_stream, self.forward_stream, self.copy_stream),
            )
            self.pp_comm_stream_ctx = self.device_module.stream(self.pp_comm_stream)
            logger.info(
                "PP tensor communication overlap enabled on a dedicated CUDA stream"
            )

        self._pp_tensor_dict_inbox: Dict[
            str, deque[Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]]
        ] = defaultdict(deque)

    def process_bootstrapped_queue(
        self: Scheduler, bootstrapped_rids: Optional[List[str]]
    ):
        # finished consensus bootstrapped reqs and prepare the waiting queue
        if bootstrapped_rids is not None:
            (
                good_consensus_bootstrapped_rids,
                bad_consensus_bootstrapped_rids,
            ) = bootstrapped_rids
            good_reqs, failed_reqs = (
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped(
                    return_failed_reqs=True,
                    pp_good_rids=good_consensus_bootstrapped_rids,
                    pp_bad_rids=bad_consensus_bootstrapped_rids,
                )
            )
            self.waiting_queue.extend(good_reqs)
            return [[req.rid for req in good_reqs], [req.rid for req in failed_reqs]]
        return None

    def _pp_pd_get_bootstrapped_ids(self: Scheduler):
        # communicate pre-consensus bootstrapp reqs
        if self.pp_group.is_first_rank:
            # First rank, pop the bootstrap reqs from the bootstrap queue
            good_bootstrapped_rids, bad_bootstrapped_rids = self.get_rids(
                self.disagg_prefill_bootstrap_queue.queue,
                True,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            # Other ranks, receive the bootstrap reqs info from the previous rank and ensure the consensus
            prev_bootstrapped_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_bootstrapped_rids, prev_bad_bootstrapped_rids = (
                prev_bootstrapped_rids
            )
            curr_good_bootstrapped_rids, curr_bad_bootstrapped_rids = self.get_rids(
                self.disagg_prefill_bootstrap_queue.queue,
                True,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            good_bootstrapped_rids = list(
                set(prev_good_bootstrapped_rids) & set(curr_good_bootstrapped_rids)
            )
            bad_bootstrapped_rids = list(
                set(prev_bad_bootstrapped_rids) | set(curr_bad_bootstrapped_rids)
            )
        # Route locally-aborted reqs through the bad-union consensus so every PP
        # rank flushes them in the same consensus round, regardless of when the
        # AbortReq reaches each rank and regardless of whether
        # disagg_kv_sender.abort() drives the poll to Failed (it is optional).
        aborted_rids = {
            req.rid
            for req in self.disagg_prefill_bootstrap_queue.queue
            if isinstance(req.finished_reason, FINISH_ABORT)
        }
        good_bootstrapped_rids, bad_bootstrapped_rids = self._route_aborts_to_bad(
            good_bootstrapped_rids, bad_bootstrapped_rids, aborted_rids
        )
        return [good_bootstrapped_rids, bad_bootstrapped_rids]

    def _pp_pd_get_prefill_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # 2 (Release): Receive the transferred rids from the previous rank
            # 1. recv previous stage's transferred reqs info
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # 2. get the current stage's transferred reqs info
            curr_transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
            # 3. new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    def _pp_pd_send_consensus_bootstrapped_ids(
        self: Scheduler,
        bmbs: List[List[str]],
        next_first_rank_mb_id: int,
        consensus_bootstrapped_rids: List[str],
        bootstrapped_rids: List[str],
    ):
        # 3 (Release): send the release rids from last stage to the first stage
        send_consensus_bootstrapped_work = []
        if self.pp_group.is_last_rank:
            if bmbs[next_first_rank_mb_id] is not None:
                consensus_bootstrapped_rids = bootstrapped_rids
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if consensus_bootstrapped_rids is not None:
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        return send_consensus_bootstrapped_work, consensus_bootstrapped_rids

    def _pp_pd_send_consensus_release_ids(
        self: Scheduler,
        tmbs: List[List[str]],
        next_first_rank_mb_id: int,
        release_rids: List[str],
        transferred_rids: List[str],
    ):
        send_release_work = []
        if self.pp_group.is_last_rank:
            if tmbs[next_first_rank_mb_id] is not None:
                release_rids = transferred_rids
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if release_rids is not None:
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        return send_release_work, release_rids

    def _pp_forward_shares_schedule_stream(self: Scheduler) -> bool:
        """Whether scheduling and the forward run on one stream (Gaudi prepared TP2 groups: both on the default)."""
        from sglang.srt.utils import is_hpu

        if not is_hpu():
            return False
        from sglang.srt.hardware_backend.hpu import tp2_prepared

        return tp2_prepared.forward_on_default_stream()

    def _pp_send_is_stream_ordered(self: Scheduler) -> bool:
        """Whether a stage's send of this launch's tensors shares the forward's stream.

        True only on Gaudi with prepared TP2 groups, where the forward runs on
        the default stream (``tp2_prepared.forward_stream``) and, without a PP
        comm stream, so do the sends issued after it: a non-last stage's proxy
        send, and the last stage's output send, whose queued event was only that
        send's ``ready_event``.
        """
        if self.pp_comm_stream is not None:
            return False
        from sglang.srt.hardware_backend.hpu import tp2_prepared

        return tp2_prepared.forward_on_default_stream()

    def _pp_all_gather_group(self: Scheduler):
        """The group a stage-boundary tensor is split across and re-gathered on (None: sent whole).

        sglang sends each TP rank a 1/TP slice and all-gathers it on the receiver. On Gaudi with prepared TP2
        groups that all-gather is an HCCL collective outside the plan, one eager-pipeline join per tensor on the
        critical path, to save half of a ~40 KB transfer; each rank sends its whole tensor instead, as 1Cat's
        native PP copy does (SERVING_PERFORMANCE.md 406). Sender and receiver both ask here, so they agree.
        """
        if self._pp_forward_shares_schedule_stream():
            return None
        return self.attn_tp_group

    def _pp_record_comm_event(self: Scheduler) -> Optional[torch.Event]:
        """Mark the tail of the PP comm stream; None when not overlapping."""
        if self.pp_comm_stream is None:
            return None
        event = self.device_module.Event()
        event.record(self.pp_comm_stream)
        return event

    def _pp_commit_comm_work(
        self: Scheduler,
        work: List[P2PWork],
        fence_next_forward: bool = False,
    ) -> None:
        with self.pp_comm_stream_ctx:
            for p2p_work in work:
                p2p_work.work.wait()
        if fence_next_forward and work:
            # CUDA Graph outputs are views of replay-owned static buffers. Do not
            # replay the next forward until NCCL has stopped reading the previous
            # proxy tensors. Eager prefill remains overlapped.
            self.pp_send_done_event = self._pp_record_comm_event()
        work.clear()

    def _pp_commit_proxy_send_work(self: Scheduler) -> None:
        if self.send_proxy_work:
            hpu_decode_pull.trace("commit proxy send begin")
        self._pp_commit_comm_work(
            self.send_proxy_work,
            fence_next_forward=self.send_proxy_requires_forward_fence,
        )
        self.send_proxy_requires_forward_fence = False

    def _pp_wait_forward_dependencies(self: Scheduler) -> None:
        if not self._pp_forward_shares_schedule_stream():
            self.forward_stream.wait_stream(self.schedule_stream)
        if self.pp_send_done_event is not None:
            self.forward_stream.wait_event(self.pp_send_done_event)
            self.pp_send_done_event = None
        if self.pp_proxy_recv_event is not None:
            self.forward_stream.wait_event(self.pp_proxy_recv_event)
            self.pp_proxy_recv_event = None

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        defer_recv: bool = False,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
    ]:
        # A deferred receive leaves the previous relay send in flight too: it completes only when the next stage
        # takes it, after its own step, and waiting here would hold this stage at the same point the receive did.
        pending = list(self.send_output_work) if defer_recv else []
        if not defer_recv:
            self._pp_commit_comm_work(work=self.send_output_work)
        (
            next_pp_outputs,
            next_batch_result,
            d2h_event,
            send_output_work,
        ) = self._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id,
            next_mb_id,
            self.mbs,
            self.mb_metadata,
            self.last_rank_comm_queue,
            self.pp_outputs,
            defer_recv=defer_recv,
        )
        self.send_output_work = pending + list(send_output_work)
        return next_pp_outputs, next_batch_result, d2h_event

    def _pp2_defer_proxy(self: Scheduler, result, mb_id: int, batch) -> None:
        """Hold this launch's proxy until the next launch; the event marks the step's data as ready."""
        done = self.device_module.Event()
        done.record(self.device_module.current_stream())
        self._pp2_deferred_proxy = (result, mb_id, batch, done)

    def _pp2_flush_deferred_proxy(self: Scheduler, between_steps: bool = False) -> None:
        """Send the held proxy with no native step in flight on this rank: from the replay gate of the next
        launch (``tp2_prepared.register_between_steps``), or after waiting for the last submitted step.  A send
        posted while a step runs can land ahead of the step's exchanges on the shared HCL stream and wait for
        the step - a device deadlock - and a send posted ahead of its data is not reliably ordered behind it
        (SERVING_PERFORMANCE.md 474)."""
        deferred = self.__dict__.get("_pp2_deferred_proxy")
        if deferred is None:
            return
        if between_steps:
            from sglang.srt.hardware_backend.hpu import tp2_prepared

            tp2_prepared.wait_previous_step()
        self._pp2_deferred_proxy = None
        result, mb_id, batch, done = deferred
        hpu_decode_pull.trace(f"deferred proxy wait begin mb={mb_id}")
        done.synchronize()
        hpu_decode_pull.trace("deferred proxy wait end")
        self._pp_send_proxy_to_next_stage(result, mb_id, batch, between_steps=True)
        if hpu_decode_pull.tracing():
            self.device_module.synchronize()
            hpu_decode_pull.trace(f"deferred proxy sent, device idle mb={mb_id}")

    def _pp2_pipeline_enabled(self: Scheduler) -> bool:
        """PP2 on Gaudi, two microbatch slots: results sent by microbatch, proxies posted right after a launch."""
        return (
            self._pp2_local_outputs_enabled()
            and self.pp_loop_size == 2
            and envs.SGLANG_HPU_PP2_PIPELINE.get()
        )

    def _pp2_local_outputs_enabled(self: Scheduler) -> bool:
        """PP2 on Gaudi: the last stage takes its own output dict instead of the ring's echo of it."""
        from sglang.srt.utils import is_hpu

        return is_hpu() and get_parallel().pp_size == 2 and envs.SGLANG_HPU_PP2_LOCAL_OUTPUTS.get()

    def _pp_recv_outputs_for(self: Scheduler, target, metadata):
        """Receive the last stage's outputs for ``target``, one microbatch, and prepare its result."""
        if _pp_can_skip_output_comm(target):
            return self._pp_make_skip_output_result(target, metadata)
        # A flagged device token no launch has taken yet is received first: the last stage's stream waits on that
        # send, so its outputs - this receive - come only after it.  The drain only enqueues; the host does not block.
        self._pp_drain_device_token(self._pp_mb_of(target))
        if self.pp_group.is_last_rank and self._pp2_local_outputs_enabled():
            kept = self._pp2_local_outputs.get(id(target))
            if not kept:
                raise RuntimeError("PP2 local outputs: the last stage kept no output dict for this microbatch")
            tensor_dict, output_recv_event = kept.popleft(), None
            if not kept:
                del self._pp2_local_outputs[id(target)]
            next_pp_outputs = PPProxyTensors(tensor_dict)
        else:
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                tensor_dict, output_recv_event = self._pp_recv_dict_from_prev_stage()
                next_pp_outputs = PPProxyTensors(tensor_dict)
            self._pp_check_message_identity(tensor_dict, "output", self._pp_mb_of(target), target)
        ids = tensor_dict.get("next_token_ids")
        _token_log(
            self,
            "pp0_recv",
            self._pp_mb_of(target),
            [r.rid[-6:] for r in target.reqs],
            [int(v) for v in ids.view(-1).tolist()] if torch.is_tensor(ids) and ids.is_cpu else "device",
        )
        with self.copy_stream_ctx:
            if not self._pp_forward_shares_schedule_stream():
                self.copy_stream.wait_stream(self.schedule_stream)
            if output_recv_event is not None:
                self.copy_stream.wait_event(output_recv_event)
            batch_result = self._pp_prep_batch_result(target, metadata, next_pp_outputs)
            d2h_event = self.device_module.Event()
            if (
                batch_result.logits_output is not None
                and batch_result.logits_output.sampling_mask_output is not None
            ):
                batch_result.copy_done = d2h_event
                batch_result.copy_to_cpu(
                    return_logprob=target.return_logprob,
                    return_hidden_states=False,
                )
            elif _all_on_host(next_pp_outputs.tensors):
                # The last stage already moved its results to the host (``ModelRunner.sample``), so there is no
                # device work to fence - and recording an HPU event joins the eager pipeline (~1 ms here).
                d2h_event = _HOST_READY
            else:
                d2h_event.record(self.device_module.current_stream())
        return next_pp_outputs, batch_result, d2h_event

    # ---- decode pull (dsv4/decode_pull.py) ----

    def _pp_pull_eligible(self: Scheduler, batch) -> bool:
        """Whether ``batch``'s next step may be launched before its last result reaches this stage."""
        return (
            hpu_decode_pull.enabled()
            and self.pp_group.is_first_rank
            and batch is not None
            and batch.forward_mode.is_decode()
            and (
                batch.batch_size() == 1
                # Several rows pull on the device only, their tokens crossing in one fixed-size buffer (492).
                or (
                    hpu_decode_pull.device_enabled()
                    and hpu_decode_pull.plain_greedy(batch)
                    and batch.batch_size() <= hpu_decode_pull.MAX_ROWS
                )
            )
            and batch.spec_algorithm.is_none()
            and not batch.return_logprob
            and not _pp_can_skip_output_comm(batch)
            and not self._pp_spec_relay
        )

    def _pp_take_deferred_result(self: Scheduler, mb_id: int):
        """Receive and process a deferred result the ordinary way; returns its outputs for the relay."""
        _token_log(self, "take_begin", mb_id, [], [])
        target, metadata = self._pp_pull_target.pop(mb_id), self._pp_pull_metadata.pop(mb_id)
        self._pp_pull_rids.pop(mb_id, None)
        self._pp_pull_pending.discard(mb_id)
        self._pp_drain_device_token(mb_id)
        outputs, batch_result, d2h_event = self._pp_recv_outputs_for(target, metadata)
        d2h_event.synchronize()
        if hpu_decode_pull.tracing():
            ids = batch_result.next_token_ids
            hpu_decode_pull.trace(
                f"take deferred mb={mb_id} target={[r.rid[-6:] for r in target.reqs]} mode={target.forward_mode.name} "
                f"ids={tuple(ids.shape) if torch.is_tensor(ids) else ids} keys={sorted(outputs.tensors) if outputs else None}"
            )
        with torch.profiler.record_function("process_batch_result"):
            self._pp_process_batch_result(target, batch_result)
        self.last_mbs[mb_id] = target
        return outputs

    def _pp_undo_decode_plan(self: Scheduler, mb_id: int, launched) -> None:
        """Undo the dropped step's decode plan for the rows that did not finish.

        The last stage learned of the finish before it planned, so it plans this microbatch's next step from the
        state before that plan; this stage must plan from the same state, or the two choose different batches
        (a prefill against a decode) and their free page counts differ (475's divergence).  A decode plan
        (``prepare_for_decode``) advanced each row's lengths by one and took one slot; a slot opens a new page
        only at a page boundary, where it is that page's only slot, so returning it is freeing that page.  The
        slot mirror's entry is dropped: the next plan takes the device path and reseeds it.  One row (the only
        shape before 492) has no survivors and nothing to undo.
        """
        if launched is None or not launched.reqs:
            return
        if self.running_mbs[mb_id] is not launched:
            raise RuntimeError("decode pull: the dropped step's surviving rows are not the microbatch's running batch")
        from sglang.srt.hardware_backend.hpu import decode_slots

        allocators = decode_slots._allocators(launched)
        if allocators is None:
            raise RuntimeError("decode pull: undoing a decode plan needs the HPU paged SWA allocators")
        allocator, full_alloc, swa_alloc = allocators
        pool = launched.req_to_token_pool
        mirror = decode_slots._mirror(pool)
        for row, length in zip(launched.req_pool_indices_cpu.tolist(), launched.seq_lens_cpu.tolist()):
            mirror.pop(row, None)
            new_full = length % full_alloc.page_size == 1
            new_swa = length % swa_alloc.page_size == 1
            if new_full or new_swa:
                slot = pool.req_to_token[row, length - 1 : length].to(torch.int64)
                if new_swa:
                    swa_alloc.free(allocator.full_to_swa_index_mapping[slot].to(torch.int64))
                if new_full:
                    full_alloc.free(slot)
        launched.seq_lens = launched.seq_lens - 1
        launched.seq_lens_cpu = launched.seq_lens_cpu - 1
        launched.orig_seq_lens = launched.orig_seq_lens - 1
        launched.seq_lens_sum = None
        for req in launched.reqs:
            req.decode_batch_idx -= 1
            req.kv.kv_allocated_len -= 1
            req.kv.kv_committed_len -= 1
        logger.info("decode pull: undid the dropped step plan of mb %d for %d surviving rows", mb_id, len(launched.reqs))

    def _pp_drop_finished_from_running(self: Scheduler, mb_id: int) -> None:
        """A finished request leaves this microbatch's running batch at once.

        The last stage drops it when its next decode batch forms (``update_running_batch``'s filter); on the
        first stage the pull path learns of the finish inside the launch and drops the batch without that step,
        so the request stayed in ``running_mbs`` and counted against the microbatch budget - the two stages then
        planned different batches once new requests arrived (SERVING_PERFORMANCE.md 475).
        """
        running = self.running_mbs[mb_id]
        if running is not None and not running.is_empty():
            running.filter_batch()
            if running.is_empty():
                running.batch_is_full = False
        self.running_batch = running

    def _pp_check_message_identity(self: Scheduler, tensor_dict, kind: str, mb_id, target) -> None:
        """A tagged message must belong to the microbatch it is paired with, in sequence (fail closed)."""
        got_mb = tensor_dict.pop("__mb_id__", None)
        got_seq = tensor_dict.pop("__seq__", None)
        if got_mb is None:
            return
        expected = self.__dict__.setdefault("_pp_recv_seq", {})
        want_seq = expected.get((kind, got_mb), 0)
        expected[(kind, got_mb)] = want_seq + 1
        if mb_id is not None and int(got_mb) != int(mb_id):
            raise RuntimeError(
                f"PP {kind} message for microbatch {got_mb} (seq {got_seq}) paired with microbatch {mb_id} "
                f"({[r.rid[-6:] for r in target.reqs] if target is not None else None})"
            )
        if got_seq != want_seq:
            raise RuntimeError(f"PP {kind} message for microbatch {got_mb}: sequence {got_seq}, expected {want_seq}")

    def _pp_mb_of(self: Scheduler, batch) -> Optional[int]:
        """The microbatch slot holding ``batch``, or None."""
        return next((i for i, held in enumerate(self.mbs) if held is batch), None)

    def _pp_drain_device_token(self: Scheduler, mb_id: Optional[int] = None) -> None:
        """Receive a flagged device token no launch took (the device sends pair one to one); all of them when no
        microbatch is named."""
        pending = (
            list(self._pp_device_token_pending)
            if mb_id is None
            else ([mb_id] if mb_id in self._pp_device_token_pending else [])
        )
        for mb in pending:
            self._pp_device_token_pending.discard(mb)
            hpu_decode_pull.trace(f"drain mb={mb}")
            hpu_decode_pull.drain_token(self.device, mb)

    def _pp_pull_provider(self: Scheduler, mb_id: int) -> torch.Tensor:
        """Run inside the launch of the next step: the deferred result's token, after processing that result."""
        target = self._pp_pull_target[mb_id]
        self._pp_pull_outputs = self._pp_take_deferred_result(mb_id)
        if any(req.finished() for req in target.reqs):
            raise hpu_decode_pull.PullAbort()
        return self._pp_pull_outputs["next_token_ids"].to(torch.int64)

    def _pp_send_pyobj_to_next_stage(self: Scheduler, data, async_send: bool = False):
        p2p_work = []
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            p2p_work = point_to_point_pyobj(
                data,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                self.world_group.cpu_group,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                ((get_parallel().pp_rank + 1) % get_parallel().pp_size)
                * get_parallel().tp_size
                + dp_offset,
                async_send=async_send,
            )
        return p2p_work

    def _pp_recv_pyobj_from_prev_stage(self: Scheduler):
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            data = point_to_point_pyobj(
                [],
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                self.world_group.cpu_group,
                ((get_parallel().pp_rank - 1) % get_parallel().pp_size)
                * get_parallel().tp_size
                + dp_offset,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
            )
        else:
            data = None

        data = attn_cp_tp_broadcast_pyobj(data)
        return data

    def _pp_prepare_tensor_dict(
        self: Scheduler, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> Dict[str, torch.Tensor]:
        tensor_dict = {
            "next_token_ids": result.next_token_ids,
        }

        if self._pp_spec_relay and result.accept_lens is not None:
            # PP+spec verify round: earlier stages need the accept results to
            # mirror seq_lens/KV bookkeeping and the bonus token to root the
            # next round's verify chain.
            tensor_dict["spec_accept_lens"] = result.accept_lens
            tensor_dict["spec_new_seq_lens"] = result.new_seq_lens
            tensor_dict["spec_bonus_tokens"] = result.next_draft_input.bonus_tokens
            if (
                result.accept_index is not None
                and get_spec().speculative_eagle_topk > 1
            ):
                # Only a tree needs it: a chain's accepted path is already the
                # front of each block, so compacting it is an identity.
                tensor_dict["spec_accept_index"] = result.accept_index
            if result.next_verify_chain is not None:
                # Tail-drafted tree for the next verify round (root = bonus),
                # with the topology its tokens were arranged by.
                tensor_dict["spec_next_chain"] = result.next_verify_chain
                tensor_dict["spec_next_parents"] = result.next_verify_parent_list
                tensor_dict["spec_next_top_scores"] = (
                    result.next_verify_top_scores_index
                )

        # Draft extend runs only on the last stage, but every rank needs its relayed
        # output to fill PD auxiliary buffers.
        draft_input = result.next_draft_input
        if (
            draft_input is not None
            and not batch.spec_algorithm.is_dspark()
            and draft_input.topk_p is not None
        ):
            tensor_dict["draft_topk_p"] = draft_input.topk_p.contiguous()
            tensor_dict["draft_topk_index"] = draft_input.topk_index.contiguous()
            tensor_dict["draft_hidden_states"] = draft_input.hidden_states.contiguous()
            # Preserve the DSA IndexShare seed when rebuilding spec_info on each rank.
            if draft_input.dsa_topk_indices is not None:
                tensor_dict["draft_dsa_topk_indices"] = (
                    draft_input.dsa_topk_indices.contiguous()
                )

        has_sampling_mask_output = (
            result.logits_output is not None
            and result.logits_output.sampling_mask_output is not None
        )
        if batch.return_logprob or has_sampling_mask_output:
            logits_output_dict = get_logprob_dict_from_result(result)
            if self._pp_forward_shares_schedule_stream():
                # Gaudi prepared TP2 groups: results travel as host tensors, as ``next_token_ids`` already does
                # (``ModelRunner.sample``), so the receiving stage takes the host-ready path.  A device logprob
                # tensor sent the device way left the first stage waiting on its D2H event forever: any request
                # with logprobs hung the server at its first decode step (SERVING_PERFORMANCE.md 419).
                logits_output_dict = {
                    key: value.cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in logits_output_dict.items()
                }
            tensor_dict = {
                **tensor_dict,
                **logits_output_dict,
            }
        auxiliary_output = (
            result.logits_output.auxiliary_device_output
            if result.logits_output is not None
            else None
        )
        add_auxiliary_output_to_pp_tensors(tensor_dict, auxiliary_output)
        return tensor_dict

    def _pp_send_dict_to_next_stage(
        self: Scheduler,
        tensor_dict: Dict[str, torch.Tensor],
        async_send: bool = True,
        msg_type: str = "default",
        ready_event: Optional[torch.Event] = None,
        mb_id: Optional[int] = None,
    ):
        # Warn once if using default untyped messages
        if msg_type == "default":
            logger.warning_once(
                "PP send: using default untyped message. "
                "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
            )
        tensor_dict["__msg_type__"] = msg_type
        if mb_id is not None:
            # The message says which microbatch it belongs to and its sequence number for that microbatch, so the
            # receiver pairs it with the batch it schedules by identity, not by arrival order (484, 485).
            counters = self.__dict__.setdefault("_pp_send_seq", {})
            seq = counters.get((msg_type, mb_id), 0)
            counters[(msg_type, mb_id)] = seq + 1
            tensor_dict["__mb_id__"] = int(mb_id)
            tensor_dict["__seq__"] = seq
        if hpu_decode_pull.tracing():
            hpu_decode_pull.trace(
                f"send dict {msg_type} "
                + " ".join(
                    f"{k}:{v.device.type}{tuple(v.shape)}" if isinstance(v, torch.Tensor) else f"{k}:{type(v).__name__}"
                    for k, v in tensor_dict.items()
                )
            )
        p2p_work = []
        with self.pp_comm_stream_ctx:
            if ready_event is not None:
                self.device_module.current_stream().wait_event(ready_event)
            p2p_work.extend(
                self.pp_group.send_tensor_dict(
                    tensor_dict=tensor_dict,
                    all_gather_group=self._pp_all_gather_group(),
                    async_send=async_send,
                )
            )
        return p2p_work

    def _pp_pinned_ids(self: Scheduler, ids: torch.Tensor) -> torch.Tensor:
        """A pinned host buffer for this launch's ids, one per microbatch slot, reused across steps."""
        pool = self.__dict__.setdefault("_pp_pinned_id_buffers", {})
        key = (tuple(ids.shape), ids.dtype)
        ring = pool.setdefault(key, [])
        if len(ring) < max(self.pp_loop_size, 1) * 2:
            ring.append(torch.empty(ids.shape, dtype=ids.dtype, pin_memory=True))
        buffer = ring.pop(0)
        ring.append(buffer)
        return buffer

    def _pp_other_microbatches_idle(self: Scheduler, mb_id: int) -> bool:
        """Whether no other microbatch holds or runs a request: the device token and the deferred result keep one
        pending slot each, so they serve a lone request only (two alternating microbatches hung the device at the
        first step they both ran, SERVING_PERFORMANCE.md 471)."""
        for other in range(self.pp_loop_size):
            if other == mb_id:
                continue
            if self.mbs[other] is not None and not self.mbs[other].is_empty():
                return False
            running = self.running_mbs[other]
            if running is not None and not running.is_empty():
                return False
        return True

    def _pp_send_proxy_to_next_stage(
        self: Scheduler, result: GenerationBatchResult, mb_id: int = 0, batch=None, between_steps: bool = False
    ) -> None:
        tensors = result.pp_hidden_states_proxy_tensors.tensors
        _token_log(self, "proxy_send", mb_id, [], [])
        if batch is None:
            batch = self.cur_batch_for_debug
        # The proxy and the device token share the PP device group, so both stages must post them in one order:
        # the last stage sends a flagged token before it receives the next proxy.  A launch that did not take the
        # pending token (a prefill or a batch that cannot pull) receives it here, before its proxy goes out; posted
        # the other way round, both stages wait in their sends (SERVING_PERFORMANCE.md 419).
        self._pp_drain_device_token(mb_id)
        if (
            hpu_decode_pull.device_enabled()
            and self._pp_pull_eligible(batch)
            and hpu_decode_pull.plain_greedy(batch)
            and (self._pp2_pipeline_enabled() or self._pp_other_microbatches_idle(mb_id))
        ):
            # Ask the last stage for this step's token on the device: the next launch here is enqueued behind it.
            tensors = {**tensors, hpu_decode_pull.FLAG: torch.full((1,), mb_id, dtype=torch.int32)}
            self._pp_device_token_pending.add(mb_id)
            if between_steps:
                # The receive for that token goes out now, beside the send, with no native step in flight on
                # this rank; posted from the next launch's forward it could land beside the other microbatch's
                # running step (477).  Sent right after a launch (this stage alone), the step just launched is in
                # flight, and the launch that takes the token posts the receive once it completed.
                hpu_decode_pull.post_receive(self.device, mb_id)
        if hpu_decode_pull.tracing():
            hpu_decode_pull.trace(
                f"send proxy mode={batch.forward_mode.name if batch is not None else None} "
                f"flag={hpu_decode_pull.FLAG in tensors} logprob={batch.return_logprob if batch is not None else None}"
            )
        pending = self.__dict__.get("_pp_ms_pending")
        if pending and self.__dict__.get("_pp_ms_queue") is not None:
            # Diagnostic: block on the first native output so the main thread's clock marks the stage's end.
            t_call = time.time()
            first = next(t for t in tensors.values() if torch.is_tensor(t) and t.device.type != "cpu")
            first.reshape(-1)[:1].to("cpu")
            pending[-1].append(("send_proxy_call", t_call))
            pending[-1].append(("native_done", time.time()))
        with torch.profiler.record_function("send_proxy_dict_to_next_stage"):
            self.send_proxy_work = self._pp_send_dict_to_next_stage(
                tensors,
                async_send=True,
                msg_type="proxy",
                mb_id=mb_id,
                ready_event=self.launch_event,
            )
        from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

        device_clock.mark("proxy_out")
        if pending and self.__dict__.get("_pp_ms_queue") is not None:
            record = pending.popleft()
            with self.pp_comm_stream_ctx:
                event = self.device_module.Event()
                event.record(self.device_module.current_stream())
            record.append(("proxy_sent", event))
            self._pp_ms_queue.put(record)
        self.send_proxy_requires_forward_fence = result.can_run_cuda_graph

    def _pp_recv_typed_dict(
        self: Scheduler,
        expected_kind: str = "default",
        all_gather_group: Optional = None,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        """Receive a typed tensor dict, demultiplexing by msg_type.

        If a message of the wrong kind is received, it's stashed in the queue
        and we continue receiving until we get the expected kind. The returned
        event marks receive completion on the PP comm stream (None otherwise).
        """
        if expected_kind in self._pp_tensor_dict_inbox:
            inbox_queue = self._pp_tensor_dict_inbox[expected_kind]
            if inbox_queue:
                return inbox_queue.popleft()

        while True:
            with self.pp_comm_stream_ctx, hpu_keep_warm.waiting():
                tensor_dict = self.pp_group.recv_tensor_dict(
                    all_gather_group=all_gather_group, buffer_for=self._pp_recv_buffer_for()
                )
                recv_event = self._pp_record_comm_event()
            received_kind = tensor_dict.get("__msg_type__", "default")
            if hpu_decode_pull.tracing():
                hpu_decode_pull.trace(f"recv dict {received_kind} (want {expected_kind}) keys={sorted(tensor_dict)}")
            if received_kind == expected_kind:
                if received_kind == "default":
                    logger.warning_once(
                        f"PP recv: got default untyped message. Content keys: {tensor_dict.keys()}"
                        "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
                    )
                return tensor_dict, recv_event
            else:
                logger.debug(
                    f"PP recv: expected {expected_kind}, got {received_kind}, stashing"
                )
                self._pp_tensor_dict_inbox[received_kind].append(
                    (tensor_dict, recv_event)
                )

    def _pp_recv_buffer_for(self: Scheduler):
        """The persistent receive buffers for stage hand-off tensors (``SGLANG_HPU_PP_RECV_RING``): a ring of four
        per (key, shape, dtype), so a received entry keeps the same device address from step to step and the
        prepared plan's input signature repeats (its match cache never engaged on the last stage: every receive
        was a fresh allocation).  Four covers two microbatches with one result each in flight; a dict is consumed
        by the next launch or the next result processing, never held four receives later.  None when off."""
        from sglang.srt.environ import envs
        from sglang.srt.utils import is_hpu

        if not is_hpu() or not envs.SGLANG_HPU_PP_RECV_RING.get():
            return None
        rings = self.__dict__.setdefault("_pp_recv_rings", {})

        def buffer_for(key, size, dtype, device):
            if torch.device(device).type == "cpu":
                return None
            ring = rings.get((key, tuple(size), dtype))
            if ring is None:
                ring = rings[(key, tuple(size), dtype)] = [
                    [torch.empty(size, dtype=dtype, device=device) for _ in range(4)], 0
                ]
            buffers, index = ring
            ring[1] = (index + 1) % 4
            return buffers[index]

        return buffer_for

    def _pp_recv_proxy_tensors(self: Scheduler) -> Optional[PPProxyTensors]:
        pp_proxy_tensors = None
        if not self.pp_group.is_first_rank:
            tensor_dict, self.pp_proxy_recv_event = self._pp_recv_typed_dict(
                expected_kind="proxy",
                all_gather_group=self._pp_all_gather_group(),
            )
            self._pp_check_message_identity(
                tensor_dict, "proxy", self.__dict__.get("_pp_current_mb"), self.cur_batch_for_debug
            )
            if hpu_decode_pull.tracing():
                probe = next((t for t in tensor_dict.values() if torch.is_tensor(t) and not t.is_cpu), None)
                if probe is not None:
                    hpu_decode_pull.trace("proxy data wait begin")
                    probe.reshape(-1)[:1].to("cpu")
                    hpu_decode_pull.trace("proxy data wait end")
            pp_proxy_tensors = PPProxyTensors(tensor_dict)
            if envs.SGLANG_HPU_DSV41_PROXY_DUMP.get():
                self._pp_dump_proxy(tensor_dict)
        _token_log(self, "proxy_recv", None, [], [])
        from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

        device_clock.mark("proxy_in")
        return pp_proxy_tensors

    def _pp_dump_layer_tap(self: Scheduler, batch, sync: bool = True) -> None:
        """Diagnostic (``SGLANG_HPU_DSV41_LAYER_TAP``): after a first-stage decode step, save each stage layer's output
        rows.  Blocks on the device; use with ``SGLANG_HPU_PP_DECODE_PULL=0`` so the launch waits on no other stage."""
        from sglang.srt.hardware_backend.hpu.dsv4 import layer_tap as hpu_layer_tap

        tap = hpu_layer_tap.BUF
        if tap is None:
            raise RuntimeError("SGLANG_HPU_DSV41_LAYER_TAP is set but the model allocated no tap")
        # Dump only once the tap directory holds an ``armed`` file: the warmup and the probe's alone runs then cost
        # no dumps (a tapped warmup took four times the untapped one), and the probe arms the measured pass.
        if not os.path.exists(os.path.join(envs.SGLANG_HPU_DSV41_LAYER_TAP.get(), "armed")):
            return
        window = envs.SGLANG_HPU_DSV41_LAYER_TAP_WINDOW.get()
        if window:
            lo, hi = (int(v) for v in window.split(","))
            if not any(lo <= len(req.origin_input_ids) + len(req.output_ids) <= hi for req in batch.reqs):
                return
        if sync:
            self.device_module.synchronize()
        rows = batch.batch_size()
        count = self.__dict__.get("_pp_tap_dumps", 0)
        self._pp_tap_dumps = count + 1
        torch.save(
            {
                "rids": [req.rid for req in batch.reqs],
                "prompts": [hash(tuple(req.origin_input_ids)) for req in batch.reqs],
                "seq_lens": [len(req.origin_input_ids) + len(req.output_ids) for req in batch.reqs],
                "output_ids": [list(req.output_ids) for req in batch.reqs],
                "layers": tap[:, :, :rows].to("cpu"),
            },
            os.path.join(
                envs.SGLANG_HPU_DSV41_LAYER_TAP.get(),
                f"{'pp1_' if self.pp_group.is_last_rank and not self.pp_group.is_first_rank else ''}"
                f"tp{get_parallel().tp_rank}_{count:06d}.pt",
            ),
        )

    def _pp_dump_proxy(self: Scheduler, tensor_dict) -> None:
        """Diagnostic (``SGLANG_HPU_DSV41_PROXY_DUMP``): save a decode step's received proxy rows, blocking."""
        batch = self.cur_batch_for_debug
        if batch is None or not batch.forward_mode.is_decode():
            return
        rows = batch.batch_size()
        # The receive is asynchronous: wait for its data before reading it.
        if self.__dict__.get("pp_proxy_recv_event") is not None:
            self.pp_proxy_recv_event.synchronize()
        self.device_module.synchronize()
        count = self.__dict__.get("_pp_proxy_dumps", 0)
        self._pp_proxy_dumps = count + 1
        path = os.path.join(
            envs.SGLANG_HPU_DSV41_PROXY_DUMP.get(),
            f"pp{get_parallel().pp_rank}tp{get_parallel().tp_rank}_{count:06d}.pt",
        )
        torch.save(
            {
                "rids": [req.rid for req in batch.reqs],
                "prompts": [hash(tuple(req.origin_input_ids)) for req in batch.reqs],
                "seq_lens": [len(req.origin_input_ids) + len(req.output_ids) for req in batch.reqs],
                "output_ids": [list(req.output_ids) for req in batch.reqs],
                "tensors": {
                    key: value[:rows].to("cpu")
                    for key, value in tensor_dict.items()
                    if torch.is_tensor(value) and value.dim() >= 1 and value.shape[0] >= rows
                },
            },
            path,
        )

    def _pp_recv_dict_from_prev_stage(
        self: Scheduler,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        return self._pp_recv_typed_dict(
            expected_kind="output",
            all_gather_group=self._pp_all_gather_group(),
        )

    def _pp_make_skip_output_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: Optional[PPBatchMetadata],
    ):
        bs = len(batch.reqs)
        placeholder = torch.zeros(bs, dtype=torch.int64, device=self.device)
        # next_pp_outputs = None so non-last ranks skip forwarding
        # (pp_outputs is None gate). Placeholder carried in
        # batch_result.next_token_ids for process_batch_result_prefill.
        batch_result = GenerationBatchResult(
            logits_output=None,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=placeholder,
            can_run_cuda_graph=(
                mb_metadata.can_run_cuda_graph if mb_metadata else False
            ),
            skipped_output_comm=True,
        )
        d2h_event = self.device_module.Event()
        d2h_event.record(self.device_module.current_stream())
        return None, batch_result, d2h_event

    def _pp_prep_batch_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: PPBatchMetadata,
        pp_outputs: PPProxyTensors,
    ):
        from sglang.srt.managers.scheduler import GenerationBatchResult

        logits_output = None
        extend_input_len_per_req = None
        extend_logprob_start_len_per_req = None

        if (
            batch.return_logprob
            or pp_outputs.tensors.get("sampling_mask_token_ids") is not None
        ):
            (
                logits_output,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = get_logprob_from_pp_outputs(pp_outputs)
        if self.pp_group.is_first_rank:
            observer = self.tp_worker.model_runner.sampling_observer
            auxiliary_output = pop_auxiliary_output_from_pp_tensors(
                pp_outputs.tensors,
                observer,
            )
            if auxiliary_output is not None:
                if logits_output is None:
                    logits_output = LogitsProcessorOutput(next_token_logits=None)
                logits_output.auxiliary_device_output = auxiliary_output

        if self._pp_spec_relay and "spec_accept_lens" in pp_outputs.tensors:
            # PP+spec verify round. Relayed tensors align with the composition
            # that ran the forward (mb_metadata.fwd_batch snapshot); the live
            # mb object may have been merged/filtered in place since. Mirror
            # the seq state per-rid onto the live batch, stash the bonus
            # tokens that root the next verify chain, and rebuild a result the
            # spec output processor can consume (CPU tensors).
            fwd_batch = (
                mb_metadata.fwd_batch if mb_metadata.fwd_batch is not None else batch
            )
            new_seq_lens = pp_outputs["spec_new_seq_lens"]
            fwd_rids = [req.rid for req in fwd_batch.reqs]
            live_rids = [req.rid for req in batch.reqs]
            self._pp_spec_compact_accept_kv(
                batch,
                fwd_batch,
                fwd_rids,
                live_rids,
                mb_metadata.verify_out_cache_loc,
                pp_outputs,
            )
            if live_rids == fwd_rids:
                batch.seq_lens = new_seq_lens
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = new_seq_lens.to("cpu")
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                row_by_rid = {rid: i for i, rid in enumerate(fwd_rids)}
                new_cpu = new_seq_lens.tolist()
                cur_cpu = batch.seq_lens.tolist()
                merged = [
                    new_cpu[row_by_rid[rid]] if rid in row_by_rid else cur_cpu[j]
                    for j, rid in enumerate(live_rids)
                ]
                batch.seq_lens = torch.tensor(
                    merged, dtype=batch.seq_lens.dtype, device=batch.seq_lens.device
                )
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = torch.tensor(
                        merged, dtype=batch.seq_lens_cpu.dtype
                    )
                    batch.seq_lens_sum = int(sum(merged))
            self._pp_spec_adopt_relayed_tree(batch, fwd_rids, pp_outputs)
            output_result = GenerationBatchResult(
                logits_output=logits_output,
                pp_hidden_states_proxy_tensors=None,
                next_token_ids=pp_outputs["next_token_ids"].cpu(),
                accept_lens=pp_outputs["spec_accept_lens"].cpu(),
                new_seq_lens=new_seq_lens,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
                extend_input_len_per_req=extend_input_len_per_req,
                extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
            )
            return output_result

        next_token_ids = pp_outputs["next_token_ids"].to(torch.int64)

        # Rebind the last stage's ring proposal as batch.spec_info so the PD result
        # processor sees the same object on every rank.
        next_draft_input = None
        if "draft_topk_p" in pp_outputs.tensors:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            next_draft_input = EagleDraftInput(
                topk_p=pp_outputs["draft_topk_p"],
                topk_index=pp_outputs["draft_topk_index"],
                hidden_states=pp_outputs["draft_hidden_states"],
                bonus_tokens=next_token_ids,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
                dsa_topk_indices=pp_outputs.tensors.get("draft_dsa_topk_indices"),
            )
            batch.spec_info = next_draft_input
        elif batch.spec_algorithm.is_dspark():
            from sglang.srt.speculative.dspark_components.dspark_draft import (
                make_next_draft_input,
            )

            next_draft_input = make_next_draft_input(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
            batch.spec_info = next_draft_input

        if self._pp_spec_relay:
            # Gated single-instance PP+spec: the sampled first token roots
            # round 1's tree. Only the chunk that finishes the prompt samples
            # a real token; a middle chunk's next_token_ids is a placeholder
            # no consumer reads, and storing it would seed the next verify
            # round with a token the model never emitted. The decode rounds
            # relay their own state, so the future_map stash is skipped.
            if batch.contains_last_prefill_chunk:
                from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

                fwd_batch = (
                    mb_metadata.fwd_batch
                    if mb_metadata.fwd_batch is not None
                    else batch
                )
                self._pp_spec_set_relay(
                    batch,
                    PPSpecRelayInput.degenerate(
                        rids=[req.rid for req in fwd_batch.reqs],
                        bonus_tokens=next_token_ids,
                        num_draft_tokens=get_spec().speculative_num_draft_tokens,
                    ),
                )
        else:
            # PP rank 0 also relays into output_tokens_buf so the next iter's
            # resolve_forward_inputs finds these tokens for the decode portion
            # of mixed-chunk batches (which gather via mix_running_indices).
            # The rows are the forward's snapshot: by the time a deferred result
            # arrives, the live batch may have merged a newly prefilled request
            # (a decode step of one finishing request beside the next prompt's
            # prefill), and its rows then outnumber the tokens.
            fwd_rows = (
                mb_metadata.fwd_req_pool_indices
                if mb_metadata.fwd_req_pool_indices is not None
                else batch.req_pool_indices
            )
            if fwd_rows.shape[0] != next_token_ids.shape[0]:
                raise ValueError(
                    f"PP relay: {fwd_rows.shape[0]} forward rows for {next_token_ids.shape[0]} tokens"
                )
            self.future_map.stash(
                fwd_rows,
                RelayPayload(
                    bonus_tokens=next_token_ids,
                    topk_p=(
                        None if next_draft_input is None else next_draft_input.topk_p
                    ),
                    topk_index=(
                        None
                        if next_draft_input is None
                        else next_draft_input.topk_index
                    ),
                    hidden_states=(
                        None
                        if next_draft_input is None
                        else next_draft_input.hidden_states
                    ),
                ),
            )
        batch.input_ids = None
        output_result = GenerationBatchResult(
            logits_output=logits_output,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=pp_outputs["next_token_ids"],
            next_draft_input=next_draft_input,
            extend_input_len_per_req=extend_input_len_per_req,
            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
            can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
        )
        output_result.copy_auxiliary_output_to_cpu()
        return output_result

    def _pp_process_batch_result(
        self: Scheduler, batch: ScheduleBatch, output_result: GenerationBatchResult
    ):
        self.process_batch_result(batch, output_result)

    def _pp_spec_compact_accept_kv(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_batch: ScheduleBatch,
        fwd_rids: List[str],
        live_rids: List[str],
        verify_out_cache_loc: Optional[torch.Tensor],
        pp_outputs,
    ) -> None:
        """Move this stage's accepted-path KV to the front of each request block.

        The verify forward writes one KV slot per tree node, in node order. The
        committed prefix that every later read assumes is the accepted path laid
        out contiguously, so the two have to be reconciled once per round -- and
        each stage has to do it for its own layers, since KV is not relayed.
        The last stage does it inside verify (_finalize_accept_tree_path); this
        is the same step for the stages that only ran the target forward.

        Must run before seq_lens advances: the move writes into the block that
        starts at the pre-advance length.
        """
        accept_index = pp_outputs.tensors.get("spec_accept_index")
        if accept_index is None or fwd_batch.forward_mode.is_idle():
            return
        if verify_out_cache_loc is None:
            return
        from sglang.srt.speculative.spec_utils import (
            move_accept_tokens_to_target_kvcache,
        )

        # The destination base is the length each request had when the forward
        # ran. ScheduleBatch.copy() drops seq_lens but keeps seq_lens_cpu, and
        # that snapshot is already in the forward's row order -- the live batch
        # may have been filtered or merged since, and reindexing it would skip
        # exactly the rounds whose composition changed.
        device = verify_out_cache_loc.device
        if fwd_batch.seq_lens_cpu is not None:
            seq_lens = fwd_batch.seq_lens_cpu.to(device=device, dtype=torch.int64)
        elif live_rids == fwd_rids:
            seq_lens = batch.seq_lens
        else:
            return
        fwd_batch.seq_lens = seq_lens
        fwd_batch.out_cache_loc = verify_out_cache_loc
        move_accept_tokens_to_target_kvcache(
            fwd_batch,
            accept_index.to(device),
            pp_outputs["spec_accept_lens"].to(device) - 1,
            self.token_to_kv_pool_allocator,
        )

    def _pp_spec_adopt_relayed_tree(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_rids: List[str],
        pp_outputs: PPProxyTensors,
    ) -> None:
        """Fold the tree the last stage drafted into the live batch.

        The relayed rows are labelled with the composition that ran the
        forward; the live microbatch may have been recomposed since, so they
        are folded in by rid rather than by position."""
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        num_draft_tokens = get_spec().speculative_num_draft_tokens
        chain = pp_outputs.tensors.get("spec_next_chain")
        if chain is None:
            # The last stage verified but skipped drafting (num_steps == 0
            # keeps draft KV warm without proposing). The bonus token it
            # sampled must still become the next round's root: keeping the
            # old row would re-verify a token that was already accepted.
            relayed = PPSpecRelayInput.degenerate(
                rids=fwd_rids,
                bonus_tokens=pp_outputs["spec_bonus_tokens"],
                num_draft_tokens=num_draft_tokens,
            )
        else:
            relayed = PPSpecRelayInput(
                rids=fwd_rids,
                tokens=chain.to(torch.int64).reshape(len(fwd_rids), num_draft_tokens),
                parents=pp_outputs.tensors.get("spec_next_parents"),
                top_scores=pp_outputs.tensors.get("spec_next_top_scores"),
            )
        self._pp_spec_set_relay(batch, relayed)

    def _pp_spec_set_relay(self: Scheduler, batch: ScheduleBatch, relayed) -> None:
        """Attach rows labelled with the forward-time composition to the live
        batch: fold them into what the requests already carry, or relabel them
        into the live order when the batch carries nothing yet."""
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        if isinstance(batch.spec_info, PPSpecRelayInput):
            batch.spec_info.adopt(relayed)
            return
        live_rids = [req.rid for req in batch.reqs]
        batch.spec_info = (
            relayed if live_rids == relayed.rids else relayed.reindex(live_rids)
        )

    def _pp_spec_chain_topology(
        self: Scheduler, bs: int, device: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build valid fallback topology using the tree kernel's row strides.

        A not-yet-drafted row still uses the configured topk and token count.
        Consecutive selected indices and earlier parents give an acyclic tree;
        topk=1 reduces to a chain. Single-step drafts need no parent entries.
        """
        spec = get_spec()
        num_steps = spec.speculative_num_steps
        parent_width = (
            spec.speculative_eagle_topk * (num_steps - 1) + 1 if num_steps > 1 else 0
        )
        parent_list = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        top_scores_index = torch.arange(
            spec.speculative_num_draft_tokens - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        return parent_list, top_scores_index

    def _pp_spec_rebuild_verify_input(self: Scheduler, batch: ScheduleBatch) -> None:
        """Rebuild batch.spec_info (EagleVerifyInput) from relayed per-request
        state, without a draft model.

        Runs on every stage, including the last one, so all stages verify the
        exact same tree. The tokens and the topology both come from the last
        stage's tail draft; a request that has not been drafted for yet (its
        first decode after prefill) carries a degenerate row -- bonus token
        plus zero drafts over a chain topology -- whose drafts simply get
        rejected, costing acceptance rate, not correctness."""
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        from sglang.srt.speculative.eagle_utils import (
            TreeMaskMode,
            build_tree_kernel_efficient,
            default_tree_mask_mode,
        )
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        spec = get_spec()
        steps = spec.speculative_num_steps
        num_draft_tokens = spec.speculative_num_draft_tokens
        bs = batch.batch_size()
        device = self.device

        if batch.forward_mode.is_idle() or bs == 0:
            batch.spec_info = EagleVerifyInput.create_idle_input(
                topk=spec.speculative_eagle_topk,
                spec_steps=steps,
                num_verify_tokens=num_draft_tokens,
                device=device,
            )
            return

        relay: PPSpecRelayInput = batch.spec_info
        # The rows track the batch through filter / merge, but a recomposition
        # that bypasses those hooks would leave them labelled for a different
        # order, and the rebuild reads them positionally. Relabel rather than
        # hand the verify kernel another request's bonus token.
        live_rids = [req.rid for req in batch.reqs]
        if relay.rids != live_rids:
            relay = relay.reindex(live_rids)
            batch.spec_info = relay
        tree_rows = relay.tokens.to(device=device, dtype=torch.int64)
        bonus_tokens = tree_rows[:, 0].contiguous()
        draft_tokens = tree_rows[:, 1:].contiguous()
        # Topology as drafted on the last stage. It is data-dependent once
        # topk > 1, so it rides the relay rather than being re-derived here;
        # requests that have not been drafted for yet fall back to the chain
        # constants, and their zero drafts get rejected either way.
        parent_list, top_scores_index = relay.topology(
            fallback=lambda: self._pp_spec_chain_topology(bs, device)
        )
        parent_list = parent_list.to(device=device, dtype=torch.long)
        top_scores_index = top_scores_index.to(device=device, dtype=torch.long)

        # Mask selection mirrors the last stage's draft() tail
        # (build_eagle_verify_input) so every stage builds the same mask.
        verify_mask = self.tp_worker.model_runner.attn_backend.verify_mask
        if verify_mask is None:
            tree_mask_buf, mask_mode, fill_mask = None, default_tree_mask_mode(), True
        else:
            mask_mode, fill_mask = verify_mask.mode, verify_mask.is_read
            tree_mask_buf = verify_mask.buffer if verify_mask.fits(bs) else None

        seq_lens_sum = batch.seq_lens_sum
        if seq_lens_sum is None:
            if tree_mask_buf is not None or mask_mode == TreeMaskMode.QLEN_ONLY:
                seq_lens_sum = 0  # preallocated / bs-sized -> kernel ignores it
            else:
                # Conservative upper bound; backend-agnostic (not every
                # attention backend exposes max_context_len).
                seq_lens_sum = bs * self.tp_worker.model_runner.model_config.context_len

        (
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            flat_draft_tokens,
        ) = build_tree_kernel_efficient(
            bonus_tokens,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            seq_lens_sum,
            spec.speculative_eagle_topk,
            steps,
            num_draft_tokens,
            mask_mode,
            tree_mask_buf,
            fill_prefix_mask=fill_mask,
        )
        batch.spec_info = EagleVerifyInput(
            draft_token=flat_draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=steps,
            topk=spec.speculative_eagle_topk,
            draft_token_num=num_draft_tokens,
            capture_hidden_mode=None,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu,
        )

    def _pp_send_output_to_next_stage(
        self: Scheduler,
        next_first_rank_mb_id: int,
        mbs: List[ScheduleBatch],
        last_rank_comm_queue: deque,
        pp_outputs: PPProxyTensors | None,
    ) -> List[P2PWork]:
        send_output_work = []
        if self.pp_group.is_last_rank:
            # send ready PP output to rank 0
            target = mbs[next_first_rank_mb_id]
            entry = None
            if self._pp2_pipeline_enabled():
                # The other microbatch's result: its step ran before the one just launched, so its event is
                # (nearly) done while this launch's step still runs; the first stage receives in this order.
                target = mbs[(next_first_rank_mb_id + 1) % self.pp_loop_size]
                if target is not None:
                    entry = next(
                        (e for e in last_rank_comm_queue if getattr(e[1], "pp2_batch", None) is target), None
                    )
                    if entry is None:
                        target = None
                    else:
                        last_rank_comm_queue.remove(entry)
            if target is not None:
                q_event, pp_outputs_to_send = entry if entry is not None else last_rank_comm_queue.popleft()
                if (
                    not target.forward_mode.is_prebuilt()
                    and not _pp_can_skip_output_comm(target)
                ):
                    self._pp_ms_flush()
                    if q_event is not None and any(
                        torch.is_tensor(t) and t.is_cpu for t in pp_outputs_to_send.tensors.values()
                    ):
                        # Host tensors go over the CPU group: their asynchronous device-to-host copy must land.
                        hpu_decode_pull.trace(f"q_event wait begin {[r.rid[-6:] for r in target.reqs]}")
                        _token_log(self, "q_wait", None, [], [])
                        q_event.synchronize()
                        hpu_decode_pull.trace("q_event wait end")
                        if (
                            envs.SGLANG_HPU_DSV41_LAYER_TAP.get()
                            and envs.SGLANG_HPU_DSV41_LAYER_TAP_LAST.get()
                            and self.pp_group.is_last_rank
                            and target.forward_mode.is_decode()
                        ):
                            self._pp_dump_layer_tap(target, sync=False)
                    target_mb = next((i for i, b in enumerate(mbs) if b is target), None)
                    _token_log(
                        self,
                        "pp1_send",
                        target_mb,
                        [r.rid[-6:] for r in target.reqs],
                        [int(v) for v in pp_outputs_to_send.tensors["next_token_ids"].view(-1).tolist()]
                        if pp_outputs_to_send.tensors["next_token_ids"].is_cpu
                        else "device",
                    )
                    with torch.profiler.record_function("send_res_dict_to_next_stage"):
                        send_output_work = self._pp_send_dict_to_next_stage(
                            pp_outputs_to_send.tensors,
                            async_send=True,
                            msg_type="output",
                            ready_event=q_event,
                            mb_id=target_mb,
                        )
                    hpu_decode_pull.trace(
                        f"send output entry target={[r.rid[-6:] for r in target.reqs]} mode={target.forward_mode.name} "
                        f"ids={tuple(pp_outputs_to_send.tensors['next_token_ids'].shape)}"
                    )
                    if self._pp2_local_outputs_enabled():
                        kept = {
                            key: value.clone() if torch.is_tensor(value) and value.is_cpu else value
                            for key, value in pp_outputs_to_send.tensors.items()
                            if key != "__msg_type__"
                        }
                        self._pp2_local_outputs.setdefault(id(target), deque()).append(kept)
        # send the outputs from the last round to let the next stage worker run post processing
        if not self.pp_group.is_last_rank:
            if pp_outputs and not self._pp2_local_outputs_enabled():
                with torch.profiler.record_function("send_res_dict_to_next_stage"):
                    send_output_work = self._pp_send_dict_to_next_stage(
                        pp_outputs.tensors,
                        async_send=True,
                        msg_type="output",
                    )
        return send_output_work

    def _pp_send_recv_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
        defer_recv: bool = False,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        # On NPU (HCCL), isend/irecv may block until a matching peer op is
        # posted, so the parity-based send-first/recv-first ordering used
        # for NPU is replaced by batch_isend_irecv which submits all
        # send/recv operations atomically.
        if _is_npu and get_parallel().pp_size == 2:
            return self._pp2_only_send_recv_output_tensors_npu(
                next_first_rank_mb_id,
                next_mb_id,
                mbs,
                mb_metadata,
                last_rank_comm_queue,
                pp_outputs,
            )

        # On CUDA, isend is async: it enqueues to the stream and returns,
        # so every rank can send first safely. On some backends isend is
        # effectively blocking and does not return until the peer posts a
        # matching recv; if every PP rank sends first, all ranks block
        # waiting for a receiver and the ring deadlocks. Order send/recv
        # by pp_rank parity (even: send->recv, odd: recv->send) so each
        # adjacent pair has one sender and one receiver posted at the
        # same time.

        # CUDA: send first
        # XPU: even ranks send first, odd ranks recv first.
        # PP+spec also pairs by parity: its relay carries several extra GPU
        # tensors (accept_lens, new_seq_lens, bonus tokens, next chain), and
        # device-side P2P stays ordered on the stream, so enqueueing that many
        # sends before any recv can form the same ring wait on CUDA. Parity
        # makes rank 1 post its recv first, which breaks the cycle for any
        # pp_size > 1.
        needs_pairing = is_xpu() or self._pp_spec_relay
        send_first = (not needs_pairing) or ((get_parallel().pp_rank % 2) == 0)

        def _do_send():
            return self._pp_send_output_to_next_stage(
                next_first_rank_mb_id,
                mbs,
                last_rank_comm_queue,
                pp_outputs,
            )

        def _do_recv():
            nonlocal next_pp_outputs, batch_result, d2h_event
            target = mbs[next_mb_id]
            if target is None or target.forward_mode.is_prebuilt() or defer_recv:
                return
            next_pp_outputs, batch_result, d2h_event = self._pp_recv_outputs_for(
                target, mb_metadata[next_mb_id]
            )

        if send_first:
            send_output_work = _do_send()
            _do_recv()
        else:
            _do_recv()
            send_output_work = _do_send()

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    def _pp2_only_send_recv_output_tensors_npu(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        """NPU-specific output tensor send/recv using batch_isend_irecv.

        Pairs the send of output tensors to the next stage with the recv
        of output tensors from the previous stage in a single
        ``batch_isend_irecv`` call, avoiding the deadlock that can occur
        on HCCL when separate isend/irecv calls block waiting for each
        other.
        """
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        all_gather_group = self._pp_all_gather_group()

        # ---- Prepare send dict ----
        # On NPU, always send something (full output or a lightweight skip
        # marker) so the peer's recv in batch_isend_irecv always has a
        # matching send.  Without this, SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM
        # would cause asymmetric skip decisions between adjacent ranks
        # (send target and recv target are different micro-batches), leading
        # to deadlock or forcing the user to disable the optimisation
        # entirely (≈10 % throughput loss).
        send_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.pp_group.is_last_rank:
            target_send = mbs[next_first_rank_mb_id]
            if target_send is not None:
                q_event, pp_outputs_to_send = last_rank_comm_queue.popleft()
                if not target_send.forward_mode.is_prebuilt():
                    if _pp_can_skip_output_comm(target_send):
                        send_dict = {"__msg_type__": "output", "__skip__": True}
                    else:
                        self.device_module.current_stream().wait_event(q_event)
                        send_dict = dict(pp_outputs_to_send.tensors)
                        send_dict["__msg_type__"] = "output"
        elif pp_outputs:
            if pp_outputs.tensors.get("__skip__"):
                send_dict = {"__msg_type__": "output", "__skip__": True}
            else:
                send_dict = dict(pp_outputs.tensors)
                send_dict["__msg_type__"] = "output"

        # ---- Determine recv conditions ----
        # NOTE: skip_recv is NOT computed here.  The skip decision is made
        # by the sender (last rank) and communicated via the __skip__
        # marker.  The receiver always participates in the
        # batch_isend_irecv and inspects the marker after recv.
        target_recv = mbs[next_mb_id]
        should_recv = (
            target_recv is not None and not target_recv.forward_mode.is_prebuilt()
        )

        def _handle_recv_dict(recv_dict):
            nonlocal next_pp_outputs, batch_result, d2h_event
            if recv_dict.get("__skip__"):
                # _pp_make_skip_output_result returns next_pp_outputs=None
                # (correct for the non-NPU path where the skip propagates
                # via pp_outputs=None).  On NPU we must propagate the skip
                # marker through the ring, so override it here.
                _, batch_result, d2h_event = self._pp_make_skip_output_result(
                    target_recv, mb_metadata[next_mb_id]
                )
                next_pp_outputs = PPProxyTensors(recv_dict)
            else:
                next_pp_outputs = PPProxyTensors(recv_dict)
                with self.copy_stream_ctx:
                    if not self._pp_forward_shares_schedule_stream():
                        self.copy_stream.wait_stream(self.schedule_stream)
                    batch_result = self._pp_prep_batch_result(
                        target_recv, mb_metadata[next_mb_id], next_pp_outputs
                    )
                    d2h_event = self.device_module.Event()
                    d2h_event.record(self.device_module.current_stream())

        # ---- Execute communication ----
        if send_dict is not None and should_recv:
            # Paired send + recv via batch_isend_irecv
            with torch.profiler.record_function("send_recv_res_dict"):
                recv_dict = self.pp_group.send_recv_tensor_dict(
                    send_tensor_dict=send_dict,
                    send_all_gather_group=all_gather_group,
                    recv_all_gather_group=all_gather_group,
                )
            _handle_recv_dict(recv_dict)
        elif send_dict is not None:
            # Send only (recv not needed — target is None or prebuilt)
            send_output_work = self._pp_send_dict_to_next_stage(
                send_dict, async_send=True, msg_type="output"
            )
        elif should_recv:
            # Recv only (no send needed)
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                recv_dict, _ = self._pp_recv_dict_from_prev_stage()
            _handle_recv_dict(recv_dict)

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    def _pp_launch_batch(
        self: Scheduler,
        mb_id: int,
        cur_batch: ScheduleBatch,
        pp_proxy_tensors: PPProxyTensors,
        mb_metadata: List[Optional[PPBatchMetadata]],
        last_rank_comm_queue: deque,
    ):
        if os.environ.get("SGLANG_HPU_PP_TRACE") == "1":
            logger.info(
                "pp-trace launch mb=%d %s rows=%d pull=%s rids=%s",
                mb_id,
                cur_batch.forward_mode.name,
                cur_batch.batch_size(),
                sorted(self._pp_pull_pending),
                [req.rid[-6:] for req in cur_batch.reqs],
            )
        _token_log(
            self,
            "launch",
            mb_id,
            [r.rid[-6:] for r in cur_batch.reqs],
            [
                (len(r.origin_input_ids) + len(r.output_ids), r.output_ids[-1] if r.output_ids else r.origin_input_ids[-1])
                for r in cur_batch.reqs
            ],
            cur_batch.forward_mode.name,
            sorted(self._pp_pull_pending),
        )
        with torch.profiler.record_function("run_batch"):
            with self.forward_stream_ctx:
                self._pp_wait_forward_dependencies()
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_start_time",
                    trace_only=True,
                )
                span_start = self._pp_device_span_start()
                from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

                device_clock.mark(f"launch_start rows={cur_batch.batch_size()}")
                if is_hpu():
                    from sglang.srt.hardware_backend.hpu import tp2_prepared

                    tp2_prepared.wait_previous_step_at_launch()
                result = self.run_batch(cur_batch, pp_proxy_tensors)
                if (
                    envs.SGLANG_HPU_DSV41_LAYER_TAP.get()
                    and self.pp_group.is_first_rank
                    and not envs.SGLANG_HPU_DSV41_LAYER_TAP_LAST.get()
                    and cur_batch.forward_mode.is_decode()
                ):
                    self._pp_dump_layer_tap(cur_batch)
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_end_time",
                    trace_only=True,
                    attrs={"pp_mb_id": mb_id},
                )
                _token_log(self, "launch_end", mb_id, [], [])
                mb_metadata[mb_id] = PPBatchMetadata(
                    can_run_cuda_graph=result.can_run_cuda_graph,
                    fwd_batch=(
                        cur_batch.copy()
                        if not cur_batch.spec_algorithm.is_none()
                        else None
                    ),
                    verify_out_cache_loc=result.spec_verify_out_cache_loc,
                    fwd_req_pool_indices=cur_batch.req_pool_indices,
                )
                if self._pp_send_is_stream_ordered():
                    # The proxy send runs on this same stream, so stream order
                    # already fences it; recording an HPU event would join the
                    # eager pipeline and wait out the replay's submission.
                    event = None
                else:
                    event = self.device_module.Event()
                    event.record(self.device_module.current_stream())
                if self.pp_group.is_last_rank:
                    # (last rank) buffer the outputs for async batch depth
                    ids = result.next_token_ids
                    if torch.is_tensor(ids) and ids.device.type != "cpu":
                        # The sampler left the ids on the device so this launch returns after dispatch; they
                        # reach the host behind an event the output send waits on, and keep the CPU transport.
                        host_ids = self._pp_pinned_ids(ids)
                        host_ids.copy_(ids, non_blocking=True)
                        from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

                        device_clock.mark("ids_host")
                        event = self.device_module.Event()
                        event.record(self.device_module.current_stream())
                        result.next_token_ids = host_ids
                    self._pp_device_span_end(span_start)
                    queued = PPProxyTensors(self._pp_prepare_tensor_dict(result, cur_batch))
                    # The microbatch this entry belongs to (the PP2 pipeline sends by microbatch, not FIFO).
                    queued.pp2_batch = cur_batch
                    last_rank_comm_queue.append(
                        (
                            event,
                            queued,
                        )
                    )
        if not self.pp_group.is_last_rank:
            self._pp_device_span_end(span_start)
        return result, event

    def _pp_device_span_start(self: Scheduler):
        """A timing event on the forward stream before the step is issued (``SGLANG_HPU_DSV41_PP_TIMING=2``)."""
        from sglang.srt.utils import is_hpu

        mode = os.environ.get("SGLANG_HPU_DSV41_PP_TIMING")
        if mode not in ("2", "3") or not is_hpu():
            return None
        if mode == "3":
            if not self.__dict__.get("_pp_ms_hooked"):
                runner = self.tp_worker.model_runner
                model = getattr(runner, "model", None)
                if isinstance(model, torch.nn.Module):
                    model.register_forward_pre_hook(lambda module, args, kwargs: self._pp_ms_mark("fwd_start"), with_kwargs=True)
                    model.register_forward_hook(lambda module, args, kwargs, out: self._pp_ms_mark("fwd_end"), with_kwargs=True)
                sampler = getattr(runner, "sampler", None)
                if self.pp_group.is_last_rank and isinstance(sampler, torch.nn.Module):
                    sampler.register_forward_hook(lambda module, args, out: self._pp_ms_mark("ids"))
                if self.pp_group.is_last_rank:
                    original_send = hpu_decode_pull.send_token

                    def patched_send_token(token_ids):
                        current = self.__dict__.get("_pp_ms_current")
                        if current is not None:
                            current.append(("send_call", time.time()))
                        original_send(token_ids)
                        self._pp_ms_mark("sent_dev")

                    hpu_decode_pull.send_token = patched_send_token
                if not self.pp_group.is_last_rank:
                    original = hpu_decode_pull.receive_token

                    def patched_receive_token(device):
                        out = original(device)
                        self._pp_ms_mark("token_dev")
                        return out

                    hpu_decode_pull.receive_token = patched_receive_token
                    import queue
                    import threading

                    self._pp_ms_queue = queue.Queue()
                    import sys

                    sys.setswitchinterval(0.0002)

                    def consume():
                        held = None
                        while True:
                            record = self._pp_ms_queue.get()
                            if held is not None:
                                self._pp_ms_resolve(held)
                            held = record

                    threading.Thread(target=consume, name="pp-ms", daemon=True).start()
                self._pp_ms_hooked = True
            self._pp_ms_current = [("launch", time.time())]
            self._pp_ms_mark("deps_dev")
            return ("wall", time.time())
        event = self.device_module.Event(enable_timing=True)
        event.record(self.device_module.current_stream())
        return event

    def _pp_device_span_end(self: Scheduler, span_start) -> None:
        """Pair the start event with one after the step; every 32 launches report the mean device span of a
        launch, the device idle between consecutive launches, and the host issue time."""
        if span_start is None:
            return
        if isinstance(span_start, tuple):
            self._pp_ms_mark("end")
            self.__dict__.setdefault("_pp_ms_pending", __import__("collections").deque()).append(self._pp_ms_current)
            self._pp_ms_current = None
            return
        end = self.device_module.Event(enable_timing=True)
        end.record(self.device_module.current_stream())
        state = self.__dict__.setdefault("_pp_device_span_state", {"pairs": [], "wall": []})
        state["pairs"].append((span_start, end))
        if len(state["pairs"]) < 32:
            return
        pairs = state["pairs"]
        pairs[-1][1].synchronize()
        spans = [a.elapsed_time(b) for a, b in pairs]
        idles = [pairs[i - 1][1].elapsed_time(pairs[i][0]) for i in range(1, len(pairs))]
        print(
            f"[pp-device] rank_pp={self.pp_group.rank_in_group} per-launch ms: "
            f"span={sum(spans) / len(spans):.2f} (min {min(spans):.2f} max {max(spans):.2f}) "
            f"idle_before={sum(idles) / len(idles):.2f} (min {min(idles):.2f} max {max(idles):.2f})",
            flush=True,
        )
        state["pairs"] = []

    def _pp_ms_mark(self: Scheduler, name: str) -> None:
        """Record a device milestone on the current stream for the launch in flight (``PP_TIMING=3``)."""
        current = self.__dict__.get("_pp_ms_current")
        if current is None:
            return
        event = self.device_module.Event()
        event.record(self.device_module.current_stream())
        current.append((name, event))

    def _pp_ms_flush(self: Scheduler) -> None:
        """Wait for the oldest launch's milestones in order and log their wall-clock times (ms since the first
        launch); called where the last stage's host waits for its step anyway."""
        pending = self.__dict__.get("_pp_ms_pending")
        if not pending:
            return
        marks = pending.popleft()
        self._pp_ms_resolve(marks)

    def _pp_ms_resolve(self: Scheduler, marks) -> None:
        state = self.__dict__.setdefault("_pp_ms_state", {"epoch": marks[0][1], "lines": []})
        epoch = state["epoch"]
        parts = []
        for name, value in marks:
            if not isinstance(value, float):
                value.synchronize()
                value = time.time()
            parts.append(f"{name}={(value - epoch) * 1e3:.2f}")
        state["lines"].append(" ".join(parts))
        if len(state["lines"]) >= 16:
            print(
                f"[pp-ms] rank_pp={self.pp_group.rank_in_group} tp={get_parallel().tp_rank} epoch={epoch:.6f} "
                + " | ".join(state["lines"]),
                flush=True,
            )
            state["lines"] = []

    def get_rids(
        self: Scheduler, req_queue: List[Req], is_send: bool, *poll_statuses_group
    ):
        """
        Used by PP, get the required rids with the given poll statuses.
        """
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender if is_send else req.kv_receiver for req in req_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        rids: List = []
        for poll_statuses in poll_statuses_group:
            rids.append(
                [
                    req.rid if is_send else req.req.rid
                    for req, poll in zip(req_queue, polls)
                    if poll in poll_statuses
                ]
            )
        return tuple(rids) if len(rids) > 1 else rids[0]

    def _pp_pd_get_retract_ids(self: Scheduler, mb_id: int):
        # communicate pre-consensus retracted reqs
        for req in self.disagg_decode_prealloc_queue.retracted_queue:
            # assign retracted reqs to the current microbatch
            if req.retraction_mb_id is None:
                req.retraction_mb_id = mb_id
        curr_retract_rids = [
            req.rid
            for req in self.disagg_decode_prealloc_queue.retracted_queue
            if req.retraction_mb_id == mb_id
        ]
        if self.pp_group.is_first_rank:
            # First rank, get all retracted req ids for the microbatch
            return curr_retract_rids
        else:
            # Other ranks, receive the retracted reqs info from the previous rank and ensure the consensus
            prev_retract_rids = self._pp_recv_pyobj_from_prev_stage()
            return list(set(prev_retract_rids) & set(curr_retract_rids))

    def _pp_pd_get_prealloc_ids(self: Scheduler):
        # communicate pre-consensus prealloc reqs
        if self.pp_group.is_first_rank:
            # First rank, pop the preallocated reqs from the prealloc queue
            good_prealloc_rids, bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            # Other ranks, receive the preallocated reqs info from the previous rank and ensure the consensus
            prev_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_prealloc_rids, prev_bad_prealloc_rids = prev_prealloc_rids
            curr_good_prealloc_rids, curr_bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            good_prealloc_rids = list(
                set(prev_good_prealloc_rids) & set(curr_good_prealloc_rids)
            )
            bad_prealloc_rids = list(
                set(prev_bad_prealloc_rids) | set(curr_bad_prealloc_rids)
            )
        # Same abort routing as the prefill bootstrap consensus above.
        aborted_rids = {
            decode_req.req.rid
            for decode_req in self.disagg_decode_prealloc_queue.queue
            if isinstance(decode_req.req.finished_reason, FINISH_ABORT)
        }
        good_prealloc_rids, bad_prealloc_rids = self._route_aborts_to_bad(
            good_prealloc_rids, bad_prealloc_rids, aborted_rids
        )
        return [good_prealloc_rids, bad_prealloc_rids]

    def _pp_plan_next_batch(self: Scheduler, admit: bool = True):
        """The next batch for ``event_loop_pp``.  A PD decode instance takes its transferred requests in as prebuilt
        rows and plans decode batches only: it never runs an extend (SERVING_PERFORMANCE.md 509).

        ``admit=False`` (the re-plan after a pull launch that finished a request) keeps the waiting requests out: the
        last stage plans that round from the state before the finish and admits nothing, and a request taken in here
        alone gave the first stage a row the last stage did not have (509).  They are admitted at the next plan.
        """
        if self.disaggregation_mode != DisaggregationMode.DECODE:
            return self.get_next_batch_to_run(running_batch=self.running_batch, last_batch=self.last_batch)
        if envs.SGLANG_HPU_PP_SINGLE_BATCH.get() and self._pp_current_mb != 0:
            # One batch of all running requests: only microbatch 0 takes transferred requests in (493).  Admitted in
            # the other slot, two one-row graphs alternate and the steps run ~1.3 s apart (509).
            if not self.running_batch.is_empty():
                raise RuntimeError(f"single batch: microbatch {self._pp_current_mb} holds running requests")
            from sglang.srt.managers.schedule_batch import NextBatchPlan

            return NextBatchPlan(batch_to_run=None, running_batch=self.running_batch)
        if admit:
            plan = self.get_next_disagg_decode_batch_to_run(running_batch=self.running_batch)
        else:
            waiting, self.waiting_queue = self.waiting_queue, []
            try:
                plan = self.get_next_disagg_decode_batch_to_run(running_batch=self.running_batch)
            finally:
                reached, self.waiting_queue = self.waiting_queue, waiting
            if reached:
                raise RuntimeError("PD decode re-plan: requests reached the waiting queue during the plan")
        batch = plan.batch_to_run
        if batch is not None and not batch.forward_mode.is_decode():
            raise RuntimeError(f"the PD decode instance planned a {batch.forward_mode} batch")
        return plan

    def _pp_pd_decode_admit(self: Scheduler) -> None:
        """PD decode admission for ``event_loop_pp``: handovers move from the prealloc queue to the transfer queue,
        and imported requests to the waiting queue, once every PP rank agrees.

        Both queues hold the same requests in the same order on every rank at a given iteration (they arrive with the
        forwarded ``recv_reqs`` and leave by the agreed lists), so the agreement is one all-reduce over the PP CPU
        group.  It is posted without waiting and applied at the next iteration: waited for in place, it held the
        first stage until the last one reached the same point, and the stages stopped overlapping while any handover
        was pending - four streams from 28 to 39 ms a step for the 22 s of an 8k prefill (SERVING_PERFORMANCE.md 509).
        """
        prealloc, transfer = self.disagg_decode_prealloc_queue, self.disagg_decode_transfer_queue
        if prealloc.retracted_queue:
            raise RuntimeError("the PD decode PP loop does not resume retracted requests")
        posted = self.__dict__.get("_pp_pd_posted")
        if posted is not None:
            self._pp_pd_posted = None
            work, flags, prealloc_rids, transfer_rids = posted
            work.wait()
            flags = flags.tolist()
            if flags[:4] != [len(prealloc_rids), -len(prealloc_rids), len(transfer_rids), -len(transfer_rids)]:
                raise RuntimeError(f"PD decode queues differ across PP ranks: {flags[:4]}")
            cap = _PP_PD_AGREE_CAP
            not_good, is_bad = flags[4 : 4 + cap], flags[4 + cap : 4 + 2 * cap]
            not_done = flags[4 + 2 * cap :]
            if prealloc_rids:
                good = [rid for i, rid in enumerate(prealloc_rids) if not not_good[i] and not is_bad[i]]
                bad = [rid for i, rid in enumerate(prealloc_rids) if is_bad[i]]
                self.process_prealloc_queue([good, bad])
            if transfer_rids:
                self.process_decode_transfer_queue([rid for i, rid in enumerate(transfer_rids) if not not_done[i]])
        if not transfer.queue:
            self.process_decode_transfer_queue(None)
        if prealloc.queue or transfer.queue:
            self._pp_pd_posted = self._pp_pd_post_agreement(prealloc.queue, transfer.queue)

    def _pp_pd_post_agreement(self: Scheduler, prealloc_queue, transfer_queue):
        """Post this rank's view of both queues: a MAX all-reduce makes a request good where every rank has it good
        and bad where any rank has it bad.  Returns the pending work, its buffer and the rids it covers."""
        cap = _PP_PD_AGREE_CAP
        if len(prealloc_queue) > cap or len(transfer_queue) > cap:
            raise RuntimeError(f"PD decode queues over {cap}: {len(prealloc_queue)} prealloc, {len(transfer_queue)} transfer")
        flags = torch.zeros(4 + 3 * cap, dtype=torch.int64)
        prealloc_rids = [decode_req.req.rid for decode_req in prealloc_queue]
        transfer_rids = [decode_req.req.rid for decode_req in transfer_queue]
        flags[:4] = torch.tensor([len(prealloc_rids), -len(prealloc_rids), len(transfer_rids), -len(transfer_rids)])
        if prealloc_rids:
            good, bad = self.get_rids(prealloc_queue, False, [KVPoll.WaitingForInput], [KVPoll.Failed])
            aborted = {
                decode_req.req.rid
                for decode_req in prealloc_queue
                if isinstance(decode_req.req.finished_reason, FINISH_ABORT)
            }
            good, bad = set(good) - aborted, set(bad) | aborted
            for i, rid in enumerate(prealloc_rids):
                flags[4 + i] = int(rid not in good)
                flags[4 + cap + i] = int(rid in bad)
        if transfer_rids:
            done = set(self.get_rids(transfer_queue, False, [KVPoll.Success, KVPoll.Failed]))
            for i, rid in enumerate(transfer_rids):
                flags[4 + 2 * cap + i] = int(rid not in done)
        work = torch.distributed.all_reduce(
            flags, op=torch.distributed.ReduceOp.MAX, group=self.pp_group.cpu_group, async_op=True
        )
        return work, flags, prealloc_rids, transfer_rids

    @staticmethod
    def _route_aborts_to_bad(good_rids, bad_rids, aborted_rids):
        """Move aborted rids out of the good (intersection) set and into the
        bad (union) set, so PP consensus fails them uniformly on every rank.

        This also flushes aborted reqs that never reached good/bad consensus
        (e.g. stuck in Bootstrapping with a sender that has no working abort()).
        """
        if not aborted_rids:
            return good_rids, bad_rids
        good_rids = [rid for rid in good_rids if rid not in aborted_rids]
        bad_rids = list(set(bad_rids) | set(aborted_rids))
        return good_rids, bad_rids

    def _pp_pd_get_decode_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # 2 (Release): Receive the transferred rids from the previous rank
            # 1. recv previous stage's transferred reqs info
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # 2. get the current stage's transferred reqs info
            curr_transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
            # 3. new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    def process_retract_queue(self: Scheduler, retract_rids: Optional[List[str]]):
        if retract_rids is not None:
            # try to resume retracted requests if there are enough space for another `num_reserved_decode_tokens` decode steps
            resumed_reqs = self.disagg_decode_prealloc_queue.resume_retracted_reqs(
                retract_rids
            )
            self.waiting_queue.extend(resumed_reqs)
            return [req.rid for req in resumed_reqs]
        return None

    def process_prealloc_queue(self: Scheduler, prealloc_rids: Optional[List[str]]):
        if len(self.disagg_decode_prealloc_queue.retracted_queue) > 0:
            # if there are still retracted requests, we do not allocate new requests
            return [[], []]

        if prealloc_rids is not None:
            (
                good_consensus_prealloc_rids,
                bad_consensus_prealloc_rids,
            ) = prealloc_rids
            good_reqs, failed_reqs = self.disagg_decode_prealloc_queue.pop_preallocated(
                pp_good_rids=good_consensus_prealloc_rids,
                pp_bad_rids=bad_consensus_prealloc_rids,
            )
            self.disagg_decode_transfer_queue.extend(good_reqs)
            return [
                [req.req.rid for req in good_reqs],
                [req.req.rid for req in failed_reqs],
            ]
        return None

    def process_decode_transfer_queue(
        self: Scheduler, release_rids: Optional[List[str]]
    ):
        # Resolve held deferred releases every call, independent of release_rids,
        # so ack/timeout-driven releases still fire when no rids are being polled.
        self.disagg_decode_transfer_queue.resolve_deferred_releases()
        if release_rids is not None:
            released_reqs = self.disagg_decode_transfer_queue.pop_transferred(
                release_rids
            )
            if self.enable_hisparse:
                for req in released_reqs:
                    self.hisparse_coordinator.admit_request_direct(req)
            self.waiting_queue.extend(released_reqs)
            return [req.rid for req in released_reqs]
        return None
