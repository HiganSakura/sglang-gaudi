"""The per-rank expert window the Gaudi MXFP4 routed experts are served with.

Expert parallelism gives each rank a contiguous slice of the routing table.
There are two ways to tell the operator which slice it owns, and this tree has
been serving the slower one.

**The mask (today's default).** ``StandardDispatcher`` translates the global
routing into local ids and marks the experts this rank does not own with
``-1``; :meth:`HpuMxfp4MoeWeights.localize` rewrites each ``-1`` to expert 0
with a routing weight of exactly zero, and the operator is called over the
whole local range.  The sum is correct -- a zero-weighted expert contributes
nothing to ``post_experts_all_reduce`` -- but the expert is *computed* first.
At ``top_k=6`` every rank runs six full-width experts per token instead of the
``6 x 48/384 = 0.75`` it owns.  ``dsv4/ARCHIVE.md`` files this as option
C3 and calls it "strictly slower than TP8 ... use only as a stop-gap
correctness test".

**The window (this module).** The vendor operator already takes
``experts_min``/``experts_max``, and the reference drives expert parallelism
with it: global ids, a per-rank window, and ids outside the window contributing
nothing (``1Cat-vLLM-Gaudi/vllm_gaudi/ops/hpu_fused_moe.py:114-116``,
``:415``).  No vendor change is needed here because the lazy serving path uses
the *generic* operator, which has the window; the prepared operator, which does
not, is off under the lazy frontend.

The waste the mask costs scales with the number of query rows, so it is worth
the most exactly where this port is heading: at a six-token speculative verify
a masked rank computes up to 36 expert-token applications against the ~4.5 it
owns.

Everything here is pure and device-neutral so the dispatcher can import it on
any platform.
"""

from __future__ import annotations

from enum import IntEnum

import torch

from sglang.srt.environ import envs


class ExpertWindowMode(IntEnum):
    """How this rank tells the operator which experts it owns."""

    # The dispatcher localizes; the operator is called over the whole local
    # range and off-rank slots are computed with a zero weight.
    OFF = 0
    # Global ids and a per-rank window, but ids are clamped *into* the window
    # with zero weights.  Correct whatever the kernel does with an out-of-window
    # id, which is what makes it the safe arm of the A/B: if CLAMP and WINDOW
    # agree on silicon, the kernel provably skips rather than clamps.
    CLAMP = 1
    # Global ids and a per-rank window, ids passed through untouched.
    WINDOW = 2


# Read once rather than per call: ``EnvField.get()` is a Dynamo graph break on a
# traced body (see ``environ.py``), and both call sites are reached from one.
EXPERT_WINDOW_MODE = ExpertWindowMode(envs.SGLANG_HPU_MOE_EXPERT_WINDOW.get())


def consumes_global_expert_ids() -> bool:
    """Whether the MoE path wants global routing ids rather than local ones.

    The single owner of the predicate.  ``StandardDispatcher`` asks it to decide
    whether to translate, and ``moe.py`` asks it to decide how to route; reading
    one function keeps the two halves from being enabled independently.
    """
    return EXPERT_WINDOW_MODE >= ExpertWindowMode.CLAMP


def expert_window(
    *, ep_rank: int, num_local_experts: int, global_ids: bool
) -> tuple[int, int]:
    """The ``[experts_min, experts_max]`` pair this rank hands the operator.

    ``global_ids=False`` reproduces the call this tree has always made, so the
    default path is unchanged by construction.
    """
    if not global_ids:
        return 0, num_local_experts - 1
    first = ep_rank * num_local_experts
    return first, first + num_local_experts - 1


def to_local_expert_ids(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    experts_min: int,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rewrite routing ids into this rank's local range, zeroing what it misses.

    One arithmetic covers both regimes, which is why there is no mode branch
    here.  With ``experts_min=0`` and the dispatcher's ``-1`` sentinel it
    reproduces the mask exactly (``-1`` lands on expert 0 with weight 0); with a
    real window it localizes global ids and zeroes the off-rank ones.

    Returns fresh tensors: the dispatcher's may be reused by the caller.
    """
    local = topk_ids - experts_min
    owned = (local >= 0) & (local < num_local_experts)
    return (
        local.clamp(0, num_local_experts - 1),
        torch.where(owned, topk_weights, torch.zeros_like(topk_weights)),
    )
