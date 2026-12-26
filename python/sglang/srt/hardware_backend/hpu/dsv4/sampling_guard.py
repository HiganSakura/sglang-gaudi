"""TP-vocab greedy sampling and fail-fast worker guards for V4.1.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_sampling.py`` (19 lines)
and ``vllm_gaudi/ops/deepseek_v41_failure.py`` (39 lines).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Both are small and both carry a decision worth preserving.

**Sampling.** With a vocabulary split across TP ranks, each rank has a local argmax
over its own shard.  ``local_greedy_candidate`` emits ``(score, global_id)`` as a pair
*as float*, so one reduction over the shards decides the winner; ``select_greedy_candidate``
resolves it from the gathered pairs.  Two properties matter and are easy to lose:

* the pair travels as float so score and id reduce in one exchange, and the id is only
  converted back to int64 at the end — converting early would make the id participate in
  the score comparison incorrectly;
* **shards are ordered by rank, so on an exact score tie the lowest global token id
  wins**, which is what makes greedy decoding deterministic across TP widths.
  ``argmax`` returning the first maximum is what provides that, so the gather order is
  load-bearing rather than incidental.

**Failure.** A rank may already have written KV or Engram state or submitted a
collective before it fails.  An RPC error reply from a non-output rank does not wake the
engine, so ``fail_worker`` logs and then ``os._exit(1)`` — letting the executor's worker
monitor tear the run down — **deliberately without draining device streams, which may be
broken.** ``guard_async`` extends the same treatment to an async output whose completion
can fail after the request was accepted.

``deepseek_v41_prefix_manager.py`` is **not** ported: it subclasses vLLM's
``FullAttentionManager`` and its block-pool protocol, so it is a vLLM-core integration
rather than a portable helper.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)


class AsyncModelRunnerOutput:
    """Minimal stand-in for ``vllm.v1.outputs.AsyncModelRunnerOutput``.

    Duplicated from ``verify_control`` on purpose: these two modules are kept
    independently importable so neither has to pull the other's dependencies.
    """

    def get_output(self):  # pragma: no cover - interface only
        raise NotImplementedError


def local_greedy_candidate(logits: torch.Tensor, tp_rank: int) -> torch.Tensor:
    """This rank's ``(score, global_id)`` pair, both float, for one reduction."""
    local_ids = logits.argmax(-1, keepdim=True)
    scores = logits.gather(-1, local_ids)
    global_ids = local_ids.to(torch.float32) + tp_rank * logits.shape[-1]
    return torch.cat((scores, global_ids), dim=-1)


def select_greedy_candidate(gathered: torch.Tensor) -> torch.Tensor:
    """Resolve the global greedy id from gathered ``(score, global_id)`` pairs.

    TP shards are ordered by rank, so equal scores retain the lowest global token id.
    Both reductions use the backend's existing argmax primitive.
    """
    candidates = gathered.unflatten(-1, (-1, 2))
    winner = candidates[..., 0].argmax(-1, keepdim=True)
    return candidates[..., 1].gather(-1, winner).to(torch.int64)


def fail_worker(phase: str, error: BaseException):
    """Terminate the worker so the executor invalidates distributed request state.

    A rank may already have changed KV or Engram state or submitted a collective.
    RPC error replies from non-output ranks are not sufficient to wake the engine;
    exiting wakes the executor's worker monitor, which tears down all ranks and
    withdraws readiness.  Do not drain potentially broken device streams.
    """
    logger.critical(
        "V4.1 %s failed; terminating worker to invalidate distributed request state",
        phase,
        exc_info=(type(error), error, error.__traceback__),
    )
    logging.shutdown()
    os._exit(1)


def execute_guarded(function, *args, phase: str, **kwargs):
    """Run ``function``, terminating the worker rather than propagating."""
    try:
        return function(*args, **kwargs)
    except Exception as error:
        fail_worker(phase, error)


def guard_async(output):
    """Wrap an async output so a late completion failure also fails the worker."""
    if not isinstance(output, AsyncModelRunnerOutput):
        return output

    class GuardedOutput(AsyncModelRunnerOutput):
        def get_output(self):
            return execute_guarded(output.get_output, phase="async completion")

    return GuardedOutput()
