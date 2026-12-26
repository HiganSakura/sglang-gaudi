"""The first PP stage launches decode step N+1 before token N reaches its host (Gaudi DSV4.1, opt-in).

Between the last stage's token arriving and the first stage's next replay, sglang's PP loop processes the result,
takes new requests, schedules the next step (``get_next_batch_to_run``), builds its ``ForwardBatch``, fills the
runner's persistent buffers and initializes attention metadata - ~2 ms on the critical path, none of which needs
the token (SERVING_PERFORMANCE.md 414-415).  1Cat enqueues the next step before the token exists.

Here the first stage skips the blocking receive of step N's outputs and schedules step N+1 straight away.  Inside
that launch, the model pulls the token at the first point that needs it - just before the engram rows are hashed
- through :func:`pull`, which runs a provider the scheduler installed: it receives step N's outputs, processes
the result (so a request that just finished is known before anything of step N+1 reaches the device or the next
stage) and returns the token.  A finished request raises :class:`PullAbort`, and the scheduler drops the launch.

Single-request decode only: with one request, "the launch is abandoned" and "this request finished" coincide.

Device mode (``SGLANG_HPU_DSV41_DEVICE_ENGRAM`` as well, SERVING_PERFORMANCE.md 417): the token does not go through
the host at all.  Each proxy the first stage sends carries :data:`FLAG` when it wants that step's token on the
device; the last stage then sends its in-graph greedy token over the PP device group right after the step
(:func:`send_token`), and the first stage's next launch receives it into a persistent buffer (:func:`receive_token`)
ahead of the device engram and the replay - so the next step is enqueued before the token exists, as 1Cat's is.
The result is still received and processed on the host, after that launch; a token that finished the request
drops the launched step before its proxy is sent, so the last stage never runs it.  A flagged token that the first
stage does not launch from is received anyway (:func:`drain_token`): the device sends pair one to one.
"""

from __future__ import annotations

from typing import Callable, Optional

import os
import time
import torch

_provider: Optional[Callable[[], torch.Tensor]] = None
_pulled = False
_device_launch: Optional[int] = None
#: Per microbatch: the first stage's receive buffer, the last stage's send buffer and its in-flight send.
_token_buffers: dict = {}
_send_buffers: dict = {}
_sends: dict = {}

#: Proxy-dict key asking the last stage to send that step's token on the device.
FLAG = "hpu_token_on_device"
#: Rows of a device token buffer: every send and receive moves the whole buffer, so the two sides always match
#: whatever the batch's rows; the first stage takes the batch's rows from the front (492).
MAX_ROWS = 16

_TRACE: Optional[bool] = None


def tracing() -> bool:
    """Whether stage hand-offs are traced (``SGLANG_DEBUG_HPU_PP_TRACE``): one line per token, proxy and dict."""
    global _TRACE
    if _TRACE is None:
        from sglang.srt.environ import envs

        _TRACE = envs.SGLANG_DEBUG_HPU_PP_TRACE.get()
    return _TRACE


def trace(event: str) -> None:
    if tracing():
        import time

        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        print(
            f"[pull-trace {time.monotonic():.4f} pp{parallel.pp_rank} tp{parallel.tp_rank}] {event}", flush=True
        )


class PullAbort(Exception):
    """The pulled token finished the request; the launch that pulled it must not run."""


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_PP_DECODE_PULL.get()


def install(provider: Callable[[], torch.Tensor]) -> None:
    global _provider, _pulled
    _provider, _pulled = provider, False


def uninstall() -> bool:
    """Remove the provider; True when the launch pulled it."""
    global _provider
    _provider = None
    return _pulled


def pull() -> Optional[torch.Tensor]:
    """The step's input tokens (host, int64) when a provider is installed, else None."""
    global _provider, _pulled
    provider, _provider = _provider, None
    if provider is None:
        return None
    _pulled = True
    return provider()


def device_enabled() -> bool:
    from sglang.srt.environ import envs

    return enabled() and envs.SGLANG_HPU_DSV41_DEVICE_ENGRAM.get()


def plain_greedy(batch) -> bool:
    """Whether the last stage's step head serves ``batch`` (``dsv4/step_head.serves``): its greedy ids are the token."""
    from sglang.srt.hardware_backend.hpu.dsv4 import step_head as hpu_dsv4_step_head

    info = batch.sampling_info
    return (
        info is not None
        and hpu_dsv4_step_head.samples(info)
        and not batch.return_logprob
        and not info.grammars
        and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None
        and not (info.penalizer_orchestrator and info.penalizer_orchestrator.is_required)
        and info.logit_bias is None
        and not info.has_custom_logit_processor
        and info.sampling_mask_batch_indices is None
    )


def install_device(mb_id: int = 0) -> None:
    """The launch about to run takes microbatch ``mb_id``'s input token from the device (:func:`receive_token`)."""
    global _device_launch
    _device_launch = mb_id


def uninstall_device() -> None:
    global _device_launch
    _device_launch = None


def device_launch() -> bool:
    return _device_launch is not None


def device_launch_mb() -> int:
    return 0 if _device_launch is None else _device_launch


def _pp_peers():
    """The group the device token travels on (its own communicator, ``SGLANG_HPU_PP_TOKEN_GROUP``; else the pipeline
    group's), and the first and last ranks."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    if envs.SGLANG_HPU_PP_TOKEN_GROUP.get():
        from sglang.srt.distributed.parallel_state import get_pp_token_group

        group = get_pp_token_group()
    else:
        group = get_parallel().pp_group
    return group, group.ranks[0], group.ranks[-1]


_posted_receives: dict = {}
_MARK_PATH = os.environ.get("SGLANG_HPU_DSV41_TOKEN_LOG")
_MARK_FD = None


def _mark(event: str, mb_id) -> None:
    """One unbuffered line per device-token event (post, receive, send, drain) in the token log's rank file."""
    global _MARK_FD
    if not _MARK_PATH:
        return
    if _MARK_FD is None:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        _MARK_FD = os.open(
            _MARK_PATH.replace("{rank}", f"pp{parallel.pp_rank}tp{parallel.tp_rank}"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644
        )
    os.write(_MARK_FD, f"{time.time():.6f} dp {event} mb={mb_id}\n".encode())


def post_receive(device, mb_id: int) -> None:
    """First stage: post the receive of microbatch ``mb_id``'s next device token now - beside the flagged proxy
    send, with no native step in flight on this rank.  Posted from the launch's forward instead, it could land
    beside the other microbatch's running native step, which deadlocked the device at three streams (477).  The
    launch (or the drain) then takes the posted receive instead of posting one."""
    import torch.distributed as dist

    if mb_id in _posted_receives:
        raise RuntimeError(f"decode pull: microbatch {mb_id} already has a device token receive posted")
    buffer = _token_buffers.get(mb_id)
    if buffer is None:
        buffer = _token_buffers[mb_id] = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
    group, _, last = _pp_peers()
    trace(f"post receive mb={mb_id}")
    _mark("post_receive", mb_id)
    # The stream is ordered behind the receive only when the launch takes the token (``receive_token``): a wait
    # here would hold everything enqueued after it, the other microbatch's launch included.
    _posted_receives[mb_id] = dist.irecv(buffer, src=last, group=group.device_group)


def receive_token(device, mb_id: Optional[int] = None) -> torch.Tensor:
    """First stage: the last stage's device token for microbatch ``mb_id`` (the launch's microbatch by default) in
    that microbatch's persistent buffer: the receive posted with the proxy (``post_receive``), or one posted now."""
    if mb_id is None:
        mb_id = device_launch_mb()
    work = _posted_receives.pop(mb_id, None)
    if work is None:
        post_receive(device, mb_id)
        work = _posted_receives.pop(mb_id)
        trace(f"receive token mb={mb_id}")
    else:
        trace(f"receive token mb={mb_id} (posted)")
    # As ``recv_tensor_dict`` does: the wait orders the stream after the receive; the host does not block.
    _mark("receive_wait", mb_id)
    work.wait()
    _mark("received", mb_id)
    from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

    device_clock.mark("token_in")
    return _token_buffers[mb_id]


def drain_token(device, mb_id: int = 0) -> None:
    """First stage: receive a flagged token this stage does not launch from (the device sends pair one to one)."""
    _mark("drain", mb_id)
    receive_token(device, mb_id)


_send_timing = {"on": os.environ.get("SGLANG_HPU_DSV41_PP_TIMING") == "4", "n": 0, "copy": 0.0, "flush": 0.0, "isend": 0.0}


def send_token(token_ids: torch.Tensor, mb_id: int = 0) -> None:
    """Last stage: send this step's greedy token for microbatch ``mb_id`` to the first stage over the PP device
    group, after the step."""
    import torch.distributed as dist

    group, first, _ = _pp_peers()
    for work, _ in _sends.get(mb_id, ()):
        work.wait()
    buffer = _send_buffers.get(mb_id)
    if buffer is None:
        buffer = _send_buffers[mb_id] = torch.zeros(MAX_ROWS, dtype=torch.int32, device=token_ids.device)
    # One persistent send buffer per microbatch, as the receive side has, rather than a fresh tensor (a new
    # buffer address for the collective library) every token.
    timing = _send_timing["on"]
    t0 = time.perf_counter() if timing else 0.0
    flat = token_ids.reshape(-1)
    if flat.numel() > MAX_ROWS:
        raise RuntimeError(f"decode pull: {flat.numel()} token rows exceed the device token buffer ({MAX_ROWS})")
    buffer[: flat.numel()].copy_(flat)
    if timing:
        _send_timing["copy"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        torch.hpu.synchronize()
        _send_timing["flush"] += time.perf_counter() - t0
        t0 = time.perf_counter()
    trace(f"send token mb={mb_id}")
    _mark("send", mb_id)
    # Keep the work alive until the next send; the device orders it after the step.
    _sends[mb_id] = [(dist.isend(buffer, dst=first, group=group.device_group), buffer)]
    from sglang.srt.hardware_backend.hpu.dsv4 import device_clock

    device_clock.mark("token_out")
    if timing:
        _send_timing["isend"] += time.perf_counter() - t0
        _send_timing["n"] += 1
        if _send_timing["n"] % 32 == 0:
            print(
                f"[send-timing] per call ms: copy={1e3 * _send_timing['copy'] / 32:.2f} "
                f"sync={1e3 * _send_timing['flush'] / 32:.2f} isend={1e3 * _send_timing['isend'] / 32:.2f}",
                flush=True,
            )
            _send_timing["copy"] = _send_timing["flush"] = _send_timing["isend"] = 0.0
