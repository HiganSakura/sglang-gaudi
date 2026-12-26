"""Separate control processes from the V4.1 worker CPU pools at startup.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_cpu.py`` (43 lines) and
``parse_cpu_set`` from ``vllm_gaudi/ops/deepseek_v4_config.py:67``, which this tree
did not have at all — there is no affinity handling anywhere in
``hardware_backend/hpu``.  See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Why it matters here specifically: this tree's decode step is **host-bound**.  The
decomposition in ``STEP_LATENCY_NOTES.md`` 6.335 puts ~9.5 ms of a 51.9 ms step in
in-tree host work, and 6.334 another 7.7 ms waiting on the device.  A CPU pool that
lets the API and engine control threads share cores with the worker's own threads
inflates exactly that term.  1Cat pins the control processes away from the workers and
checks for shared cores rather than assuming the layout.

Deliberately identical behaviour to the original, with two adaptations:

* environment variables are this tree's ``SGLANG_HPU_*`` names rather than
  ``VLLM_HPU_*``;
* the original refuses isolation unless ``VLLM_HPU_DSV41_GRAPH_REPLAY`` is set,
  because its replay path is what the affinity is meant to protect.  Our equivalent
  is the captured step graph, so the guard checks ``step_hpu_graph_enabled()`` and
  says why.  Nothing enables isolation by default, so the guard is inert unless an
  operator opts in.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

_ENGINE_CPUS_ENV = "SGLANG_HPU_DSV41_ENGINE_CPUS"
_API_CPUS_ENV = "SGLANG_HPU_DSV41_API_CPUS"
_WORKER_CPUS_ENV = "SGLANG_HPU_DSV4_WORKER_CPUS"
_WORKER_HELPER_CPUS_ENV = "SGLANG_HPU_DSV4_WORKER_HELPER_CPUS"
_ISOLATE_ENV = "SGLANG_HPU_DSV41_ISOLATE_CONTROL"

_ROLES = ("engine", "api")


def parse_cpu_set(value: str) -> set[int]:
    """Parse ``"0-3,8,10-11"`` into ``{0, 1, 2, 3, 8, 10, 11}``."""
    result: set[int] = set()
    for field in value.split(","):
        bounds = field.strip().split("-")
        if len(bounds) == 1 and bounds[0]:
            first = last = int(bounds[0])
        elif len(bounds) == 2 and all(bounds):
            first, last = map(int, bounds)
        else:
            raise ValueError(
                "CPU sets require comma-separated CPU IDs or inclusive ranges"
            )
        if first < 0 or last < first:
            raise ValueError("Invalid CPU range")
        result.update(range(first, last + 1))
    if not result:
        raise ValueError("CPU set cannot be empty")
    return result


def _siblings(cpu: int) -> set[int]:
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    try:
        return parse_cpu_set(path.read_text())
    except FileNotFoundError:
        # A host without sysfs topology per-cpu entries cannot prove sharing; treat
        # the core as its own so the check below degrades to "no siblings known"
        # rather than refusing to start.
        return {cpu}


def control_cpu_set(role: str, allowed: Iterable[int]) -> set[int]:
    """The CPUs this control process should own, validated against the launch.

    Refuses when a control CPU shares a physical core with any worker or worker
    helper CPU — the failure the original guards against, and one that shows up as
    unexplained host time rather than as an error.
    """
    if role not in _ROLES:
        raise ValueError("Unknown V4.1 control process role")

    groups = {
        "engine": parse_cpu_set(os.environ.get(_ENGINE_CPUS_ENV) or ""),
        "api": parse_cpu_set(os.environ.get(_API_CPUS_ENV) or ""),
    }

    workers = parse_cpu_set(os.environ[_WORKER_CPUS_ENV])
    workers.update(
        parse_cpu_set(os.environ[_WORKER_HELPER_CPUS_ENV].replace(";", ","))
    )

    owners: dict[int, str] = {}
    for owner, group in {"workers": workers, **groups}.items():
        for cpu in group:
            for sibling in _siblings(cpu):
                if sibling in owners and owners[sibling] != owner:
                    raise ValueError("V4.1 control and worker CPUs share a core")
                owners[sibling] = owner

    allowed_set = set(allowed)
    if not groups[role] <= allowed_set:
        raise ValueError("V4.1 control CPUs are outside the launch affinity")
    return groups[role]


def bind_control_process(role: str) -> None:
    """Pin every thread of this process to its control CPU set, if configured."""
    if os.environ.get(_ISOLATE_ENV, "0").lower() not in ("1", "true"):
        return
    # Imported here rather than at module scope: ``capture`` pulls in torch and the
    # Habana frontend, and this module has to stay importable on a box without them
    # (the CPU tests import the dsv4 package).
    from sglang.srt.hardware_backend.hpu.dsv4.capture import step_hpu_graph_enabled

    if not step_hpu_graph_enabled():
        # The original requires its graph replay here for the same reason: pinning
        # control threads is only worth doing when the step is replayed rather than
        # issued from Python, because an eager path has host work that benefits from
        # every core it can get.
        raise ValueError(
            "V4.1 control CPU isolation requires the captured step graph "
            "(SGLANG_HPU_DSV4_STEP_HPU_GRAPH=1)"
        )
    selected = control_cpu_set(role, os.sched_getaffinity(0))
    for task in Path(f"/proc/{os.getpid()}/task").iterdir():
        try:
            os.sched_setaffinity(int(task.name), selected)
        except ProcessLookupError:
            continue
    import logging

    logging.getLogger(__name__).info(
        "V4.1 %s control affinity pid=%d CPUs=%s",
        role,
        os.getpid(),
        sorted(selected),
    )


def _worker_cpu_sets(rank: int):
    """``(main CPU, helper CPUs)`` of worker ``rank``, or None when no worker CPUs are configured.

    1Cat's ``bind_worker_cpu`` / ``bind_worker_helpers`` contract (``vllm_gaudi/ops/deepseek_v4_config.py``): one
    distinct main CPU per rank in ``SGLANG_HPU_DSV4_WORKER_CPUS``, and optionally one helper set per rank,
    ``;``-separated, in ``SGLANG_HPU_DSV4_WORKER_HELPER_CPUS``.  Helper sets are disjoint and exclude every main CPU
    and its SMT siblings.
    """
    configured = os.environ.get(_WORKER_CPUS_ENV)
    if not configured:
        return None
    mains = [int(cpu) for cpu in configured.split(",")]
    if rank >= len(mains) or len(set(mains)) != len(mains):
        raise ValueError(f"{_WORKER_CPUS_ENV} requires one distinct CPU per rank")
    helper_config = os.environ.get(_WORKER_HELPER_CPUS_ENV)
    if not helper_config:
        return mains[rank], set()
    helpers = [parse_cpu_set(value) for value in helper_config.split(";")]
    if len(helpers) != len(mains):
        raise ValueError("Helper affinity requires one CPU set per configured worker rank")
    reserved = set()
    for cpu in mains:
        reserved |= _siblings(cpu)
    for index, group in enumerate(helpers):
        if group & reserved:
            raise ValueError("Helper CPUs must exclude every main CPU and SMT sibling")
        if any(group & previous for previous in helpers[:index]):
            raise ValueError("Worker helper CPU sets must be disjoint")
    return mains[rank], helpers[rank]


def bind_worker_process(rank: int) -> None:
    """At process start: confine worker ``rank`` to its main and helper CPUs.

    1Cat binds the main thread to its single CPU here, so every thread created during initialization starts on it.
    The union is used instead so that loading (the threaded N256 expert conversion among it) keeps its threads;
    :func:`bind_worker_threads` separates the main thread once the runtime's threads exist.
    """
    sets = _worker_cpu_sets(rank)
    if sets is None:
        return
    main, helpers = sets
    allowed = os.sched_getaffinity(0)
    if not ({main} | helpers) <= allowed:
        raise ValueError("DeepSeek V4 worker CPUs are outside the process affinity")
    os.sched_setaffinity(0, {main} | helpers)


def bind_worker_threads(rank: int) -> None:
    """After initialization: the main thread alone on its CPU, every other thread on the rank's helpers.

    This host is a KVM guest whose idle vCPUs halt, so each hand-off between the scheduler thread, the eager
    pipeline and the collective threads can wait for a vCPU to be woken: a small H2D costs 90 us back to back and
    ~0.5 ms after 10 ms of idle.  Keeping one rank's threads on a few vCPUs of their own cut warm TPOT by ~1.8 ms
    (SERVING_PERFORMANCE.md 407, 409).  Threads started later inherit the main thread's CPU; call again to sweep them.
    """
    sets = _worker_cpu_sets(rank)
    if sets is None:
        return
    main, helpers = sets
    pid = os.getpid()
    os.sched_setaffinity(pid, {main})
    moved = 0
    if helpers:
        for task in Path(f"/proc/{pid}/task").iterdir():
            tid = int(task.name)
            if tid == pid:
                continue
            try:
                os.sched_setaffinity(tid, helpers)
                moved += 1
            except (ProcessLookupError, OSError):
                continue
    import logging

    logging.getLogger(__name__).info(
        "DeepSeek V4 worker affinity rank=%d main=%d helpers=%s threads=%d", rank, main, sorted(helpers), moved
    )
