"""Cancelling a running generation request.

The HTTP server marks a request cancelled with a file under
``<output_path>/.cancel/``; the stage loop asks ``cancel_requested`` once per
step. Only the replica driver reads the marker and broadcasts its answer, so
every rank of the replica stops at the same step and no collective is left
waiting on a rank that already stopped.
"""

import os

from sglang.multimodal_gen.runtime.distributed import (
    get_replica_group,
    model_parallel_is_initialized,
)


class RequestCancelled(Exception):
    """Raised inside a stage loop when the request was cancelled; the job ends failed."""


CANCELLED_MESSAGE = "cancelled by request"


def _marker_path(output_path: str, request_id: str) -> str:
    if not request_id or os.sep in request_id or request_id.startswith("."):
        raise ValueError(f"invalid request id {request_id!r}")
    return os.path.join(output_path, ".cancel", request_id)


def mark_cancelled(output_path: str, request_id: str) -> None:
    path = _marker_path(output_path, request_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w"):
        pass


def clear_cancel_mark(output_path: str, request_id: str) -> None:
    try:
        os.remove(_marker_path(output_path, request_id))
    except FileNotFoundError:
        pass


def is_marked_cancelled(output_path: str, request_id: str) -> bool:
    return os.path.exists(_marker_path(output_path, request_id))


def cancel_requested(*, output_path: str | None, request_id: str | None) -> bool:
    """Collective over the replica group: every rank must call it at the same point."""
    group = get_replica_group() if model_parallel_is_initialized() else None
    is_driver = group is None or group.rank_in_group == 0
    cancelled = False
    if is_driver and output_path is not None and request_id:
        cancelled = is_marked_cancelled(output_path, request_id)
    if group is not None:
        cancelled = bool(group.broadcast_object(cancelled, src=0))
    return cancelled
