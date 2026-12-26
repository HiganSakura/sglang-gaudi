"""Keep a Gaudi worker's runtime threads from going idle between pipeline stages (opt-in).

On this host - a KVM guest whose idle vCPUs halt (HLT, no haltpoll) - the first host-to-device copy after a
stage has waited ~10 ms for the other stage costs 0.3-0.6 ms instead of 0.09 ms: every hand-off between the
scheduler thread, the eager pipeline and the runtime's completion threads wakes a halted vCPU
(SERVING_PERFORMANCE.md 407).  Each stage of a PP2 decode waits like that once per token.

``SGLANG_HPU_KEEP_WARM_US`` starts one daemon thread per scheduler that copies a single host integer to the
device at that period while the scheduler is blocked receiving from another stage (:class:`waiting`), so the
threads involved never stay idle for long.  Outside those waits it does nothing: copying while the scheduler
works competed with it for the interpreter and the eager pipeline.  The copy is 8 bytes into a scratch tensor
nothing reads.

The root-cause fix is the guest's idle policy (``cpuidle-haltpoll``, which needs root); this is the in-process
workaround.  1Cat avoids the waits altogether by enqueueing the next step's device work before the token
reaches the host.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

_started = False
_waiting = threading.Event()


class waiting:
    """Context manager around a blocking receive from another stage: keep the runtime warm meanwhile."""

    def __enter__(self):
        _waiting.set()

    def __exit__(self, *exc):
        _waiting.clear()
        return False


def maybe_start(device: str = "hpu") -> None:
    """Start the keep-warm thread once per process when ``SGLANG_HPU_KEEP_WARM_US`` is set (> 0)."""
    global _started
    from sglang.srt.environ import envs

    period_us = envs.SGLANG_HPU_KEEP_WARM_US.get()
    if _started or period_us <= 0:
        return
    import torch

    _started = True
    source = torch.tensor([0], dtype=torch.int64)
    target = torch.empty(1, dtype=torch.int64, device=device)
    period = period_us / 1e6

    def run():
        while True:
            _waiting.wait()
            time.sleep(period)
            if _waiting.is_set():
                target.copy_(source)

    threading.Thread(target=run, name="hpu-keep-warm", daemon=True).start()
    logger.info("Gaudi keep-warm copy every %d us", period_us)
