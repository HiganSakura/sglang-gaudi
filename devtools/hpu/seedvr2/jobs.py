"""Job records, the FIFO queue with cancellation, and live previews of the SeedVR2 upscale server (no torch)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

import msgspec

import plan

log = logging.getLogger("seedvr2.jobs")
QUEUE_CAP = 8
RETENTION_S = 24 * 3600
# A cancelled job ends "failed" with this error, as on the MiniMax-H3 server (multimodal_gen request_cancel.py):
# sub2api tells a cancel from a failure by error.code.
CANCELLED_CODE = "cancelled"
CANCELLED_MESSAGE = "cancelled by request"
ENDED = ("completed", "failed")


class JobCancelled(Exception):
    """Raised at a safe point of a running job whose cancel was requested."""


class ApiError(msgspec.Struct, frozen=True):
    message: str
    code: str | None = None


class Job(msgspec.Struct):
    id: str
    resolution: str
    created_at: int
    width: int
    height: int
    seconds: str
    input_path: str
    output_path: str
    status: str = "queued"
    progress: int = 0
    error: ApiError | None = None
    inference_time_s: float | None = None
    completed_at: int | None = None
    timings: dict = {}

    def public(self) -> dict:
        error = None
        if self.error is not None:
            error = {"message": self.error.message}
            if self.error.code is not None:
                error["code"] = self.error.code
        return {"id": self.id, "object": "video", "status": self.status, "progress": self.progress,
                "resolution": self.resolution, "width": self.width, "height": self.height, "seconds": self.seconds,
                "error": error, "inference_time_s": self.inference_time_s, "created_at": self.created_at}


def _remove(*paths: str) -> None:
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


class JobStore:
    """Records in memory, mirrored to <output_dir>/<id>.json once ended so finished outputs survive a restart.

    queued -> in_progress -> completed | failed. A cancel ends a queued job at once and a running one at its next
    safe point (check_cancelled), both as failed with error code "cancelled".
    """

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.input_dir = os.path.join(output_dir, "inputs")
        os.makedirs(self.input_dir, exist_ok=True)
        self._lock = threading.Condition()
        self._jobs: dict[str, Job] = {}
        self._queue: deque[str] = deque()
        self._reserved = 0  # submissions past the queue-cap check, still downloading
        self._cancel_requested: set[str] = set()  # running jobs to stop at their next safe point
        self._recover()

    def _recover(self) -> None:
        """Reload finished jobs; jobs a previous process left queued or running are failed (their inputs are gone)."""
        for name in os.listdir(self.input_dir):
            os.remove(os.path.join(self.input_dir, name))
        for name in os.listdir(self.output_dir):
            if name.endswith(".part.mp4"):
                os.remove(os.path.join(self.output_dir, name))
            if not name.endswith(".json"):
                continue
            with open(os.path.join(self.output_dir, name), "rb") as f:
                job = msgspec.json.decode(f.read(), type=Job)
            if job.status not in ENDED:
                job.status, job.error, job.completed_at = "failed", ApiError("server restarted"), int(time.time())
                self._save(job)
            self._jobs[job.id] = job

    def _save(self, job: Job) -> None:
        path = os.path.join(self.output_dir, f"{job.id}.json")
        with open(path + ".tmp", "wb") as f:
            f.write(msgspec.json.encode(job))
        os.replace(path + ".tmp", path)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def reserve(self) -> None:
        with self._lock:
            if len(self._queue) + self._reserved >= QUEUE_CAP:
                raise plan.RequestError(f"queue is full ({QUEUE_CAP} jobs waiting)", "queue_full", status=503)
            self._reserved += 1

    def release(self) -> None:
        with self._lock:
            self._reserved -= 1

    def enqueue(self, job: Job) -> None:
        with self._lock:
            self._reserved -= 1
            self._jobs[job.id] = job
            self._queue.append(job.id)
            self._save(job)
            self._lock.notify()

    def next(self) -> Job:
        """Block for the oldest queued job and start it."""
        with self._lock:
            while not self._queue:
                self._lock.wait()
            job = self._jobs[self._queue.popleft()]
            job.status, job.progress = "in_progress", 1
            return job

    def set_progress(self, job: Job, progress: int) -> None:
        with self._lock:
            job.progress = progress

    def cancel(self, job_id: str) -> Job:
        """Queued: ended now. Running: flagged, ended by the worker at its next safe point. Ended: 409."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise plan.RequestError(f"no video {job_id}", "not_found", status=404)
            was_queued = job.status == "queued"
            if was_queued:
                self._queue.remove(job_id)
                self._end(job, error=ApiError(CANCELLED_MESSAGE, CANCELLED_CODE))
            elif job.status == "in_progress":
                self._cancel_requested.add(job_id)
            else:
                raise plan.RequestError(f"video {job_id} is {job.status}, not running", "video_not_running",
                                        status=409)
        if was_queued:
            _remove(job.input_path)
            log.info("cancelled queued %s", job_id)
        return job

    def check_cancelled(self, job: Job) -> None:
        with self._lock:
            if job.id in self._cancel_requested:
                raise JobCancelled(job.id)

    def finish(self, job: Job, *, error: ApiError | None, inference_time_s: float, seconds: str | None = None,
               timings: dict | None = None) -> None:
        """End a running job: completed (error None) or failed. A cancel requested meanwhile wins either way, so a
        cancel answered 200 always ends cancelled."""
        with self._lock:
            if job.id in self._cancel_requested:
                self._cancel_requested.discard(job.id)
                error = ApiError(CANCELLED_MESSAGE, CANCELLED_CODE)
            job.inference_time_s = inference_time_s
            if error is None:
                job.progress, job.seconds, job.timings = 100, seconds or job.seconds, timings or {}
            self._end(job, error=error)

    def _end(self, job: Job, *, error: ApiError | None) -> None:
        job.status, job.error, job.completed_at = ("completed" if error is None else "failed"), error, int(time.time())
        self._save(job)

    def expire(self, now: float) -> None:
        with self._lock:
            old = [j for j in self._jobs.values() if j.completed_at is not None and j.completed_at < now - RETENTION_S]
            for job in old:
                del self._jobs[job.id]
        for job in old:
            _remove(job.output_path, os.path.join(self.output_dir, f"{job.id}.json"))
            log.info("expired %s", job.id)


class PreviewStore:
    """The latest preview image (JPEG bytes) of each running job; dropped when the job ends."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest: dict[str, bytes] = {}

    def put(self, job_id: str, jpeg: bytes) -> None:
        with self._lock:
            self._latest[job_id] = jpeg

    def get(self, job_id: str) -> bytes | None:
        with self._lock:
            return self._latest.get(job_id)

    def drop(self, job_id: str) -> None:
        with self._lock:
            self._latest.pop(job_id, None)
