"""Live progress of a running generation request.

The driver rank of each DP replica pushes one event per stage start and per progress-bar step
over a local ZMQ IPC socket. The HTTP server pulls them into its video job store and turns the
latest checkpoint into a percentage, using the measured timeline of the previous run of the same
kind (steps and quality), so Spectrum's cheap forecast steps do not make the bar jump.
"""

import asyncio
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from typing import Any

import msgspec
import zmq
import zmq.asyncio
from tqdm.auto import tqdm

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class ProgressEvent(msgspec.Struct, frozen=True):
    request_id: str
    stage: str
    # Progress-bar steps done in this stage and its total; 0 / 0 marks the stage start.
    step: int
    total: int
    # JPEG of a live preview of the output; such an event is not a progress checkpoint.
    preview: bytes | None = None


def progress_endpoint(scheduler_port: int) -> str:
    """The local IPC endpoint the HTTP server binds; one per server, keyed by its scheduler port."""
    return f"ipc://{tempfile.gettempdir()}/sglang-mmgen-progress-{scheduler_port}"


# ===== Worker side =====


class ProgressReporter:
    def __init__(self, context: zmq.Context, endpoint: str) -> None:
        self._socket = context.socket(zmq.PUSH)
        self._socket.setsockopt(zmq.LINGER, 0)
        # Arbitrary; a few minutes of steps if the HTTP server stops reading.
        self._socket.setsockopt(zmq.SNDHWM, 1024)
        self._socket.connect(endpoint)
        self._warned_full = False

    def report(self, event: ProgressEvent) -> None:
        try:
            self._socket.send(msgspec.msgpack.encode(event), zmq.NOBLOCK)
        except zmq.Again:
            # Progress is advisory: the render continues; only the bar stalls.
            if not self._warned_full:
                logger.warning(
                    "Progress events are not being read; dropping them until the queue drains"
                )
                self._warned_full = True
            return
        self._warned_full = False


_REPORTER: ProgressReporter | None = None


def install_progress_reporter(context: zmq.Context, endpoint: str) -> None:
    """Called by the replica driver rank; other ranks never report."""
    global _REPORTER
    _REPORTER = ProgressReporter(context, endpoint)


def report_progress(request_id: str | None, stage: str, step: int, total: int) -> None:
    if _REPORTER is None or not request_id:
        return
    _REPORTER.report(ProgressEvent(request_id=request_id, stage=stage, step=step, total=total))


def progress_reporting_rank() -> bool:
    """True on the rank that reports progress (the replica driver) in a served process."""
    return _REPORTER is not None


def report_preview(request_id: str | None, stage: str, step: int, total: int, jpeg: bytes) -> None:
    if _REPORTER is None or not request_id:
        return
    _REPORTER.report(
        ProgressEvent(request_id=request_id, stage=stage, step=step, total=total, preview=jpeg)
    )


class ReportingTqdm(tqdm):
    """tqdm that also reports each finished step; counts its own steps since a disabled tqdm does not."""

    def __init__(self, *args, on_step: Callable[[int, int], None] | None = None, **kwargs):
        self._on_step = on_step
        self._steps_done = 0
        super().__init__(*args, **kwargs)

    def _step_done(self, n: int) -> None:
        if self._on_step is None:
            return
        self._steps_done += n
        self._on_step(self._steps_done, int(self.total or 0))

    def update(self, n: int | float | None = 1) -> bool | None:
        displayed = super().update(n)
        self._step_done(int(n or 0))
        return displayed

    def __iter__(self) -> Iterator[Any]:
        for item in super().__iter__():
            yield item
            # The consumer asking for the next item means this one is done.
            self._step_done(1)


# ===== HTTP server side =====


class _Checkpoint(msgspec.Struct, frozen=True):
    stage: str
    step: int
    # Seconds since the request's first event.
    at: float


class ProgressCalibration:
    """Per kind of request, the seconds-from-start of every checkpoint in its last completed run."""

    def __init__(self, path: str | None) -> None:
        self._path = path
        self._runs: dict[str, dict[str, Any]] = {}
        if path is not None and os.path.exists(path):
            try:
                with open(path) as f:
                    self._runs = json.load(f)
            except (OSError, ValueError):
                logger.warning("Ignoring unreadable progress calibration %s", path, exc_info=True)

    def record(self, kind: str, checkpoints: list[_Checkpoint], total_seconds: float) -> None:
        self._runs[kind] = {
            "total": total_seconds,
            "at": {f"{c.stage}:{c.step}": c.at for c in checkpoints},
        }
        if self._path is None:
            return
        tmp = f"{self._path}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(self._runs, f)
            os.replace(tmp, self._path)
        except OSError:
            logger.warning("Could not save progress calibration %s", self._path, exc_info=True)

    def fraction(self, kind: str, stage: str, step: int, total: int, elapsed_in_checkpoint: float) -> float | None:
        """Expected fraction of the run done; None when this kind or checkpoint was never measured."""
        run = self._runs.get(kind)
        if run is None:
            return None
        at = run["at"]
        start = at.get(f"{stage}:{step}")
        if start is None:
            return None
        run_total = float(run["total"])
        if run_total <= 0:
            return None
        # The next checkpoint of the measured run bounds the in-between interpolation.
        later = [t for t in at.values() if t > start]
        end = min(later) if later else run_total
        return min(start + min(elapsed_in_checkpoint, end - start), run_total) / run_total


class _RunningRequest:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.started: float | None = None
        self.checkpoints: list[_Checkpoint] = []
        self.last_event_at = 0.0
        self.stage = ""
        self.step = 0
        self.total = 0


class ProgressTracker:
    """Receives worker events and keeps the store's in-progress fields current."""

    def __init__(self, calibration: ProgressCalibration, clock: Callable[[], float] = time.monotonic) -> None:
        self._calibration = calibration
        self._clock = clock
        self._running: dict[str, _RunningRequest] = {}
        # Latest live preview (JPEG) of each running request.
        self._previews: dict[str, bytes] = {}

    def register(self, request_id: str, kind: str) -> None:
        self._running[request_id] = _RunningRequest(kind)

    def on_event(self, event: ProgressEvent) -> dict[str, Any] | None:
        """Updates for the job store, or None for an unknown request or a preview."""
        run = self._running.get(event.request_id)
        if run is None:
            return None
        if event.preview is not None:
            self._previews[event.request_id] = event.preview
            return None
        now = self._clock()
        if run.started is None:
            run.started = now
        run.checkpoints.append(_Checkpoint(stage=event.stage, step=event.step, at=now - run.started))
        run.last_event_at = now
        run.stage, run.step, run.total = event.stage, event.step, event.total
        return {"status": "in_progress", **self.fields(event.request_id)}

    def fields(self, request_id: str) -> dict[str, Any]:
        """The live progress fields of a running request; empty before its first event."""
        run = self._running.get(request_id)
        if run is None or run.started is None:
            return {}
        fraction = self._calibration.fraction(
            run.kind, run.stage, run.step, run.total, self._clock() - run.last_event_at
        )
        return {
            # Capped below 100: only completion reports 100.
            "progress": min(99, int(fraction * 100)) if fraction is not None else 0,
            "progress_calibrated": fraction is not None,
            "progress_stage": run.stage,
            "progress_step": run.step,
            "progress_total": run.total,
        }

    def preview(self, request_id: str) -> bytes | None:
        """The latest live preview of a running request, if one was sent."""
        return self._previews.get(request_id)

    def finish(self, request_id: str, *, succeeded: bool) -> None:
        self._previews.pop(request_id, None)
        run = self._running.pop(request_id, None)
        if run is None or run.started is None or not succeeded:
            return
        self._calibration.record(run.kind, run.checkpoints, self._clock() - run.started)

    async def serve(self, endpoint: str, apply: Callable[[str, dict[str, Any]], Any]) -> None:
        context = zmq.asyncio.Context.instance()
        socket = context.socket(zmq.PULL)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(endpoint)
        try:
            while True:
                raw = await socket.recv()
                try:
                    event = msgspec.msgpack.decode(raw, type=ProgressEvent)
                except msgspec.DecodeError:
                    logger.warning("Ignoring a malformed progress event")
                    continue
                updates = self.on_event(event)
                if updates is not None:
                    await apply(event.request_id, updates)
        except asyncio.CancelledError:
            raise
        finally:
            socket.close()
