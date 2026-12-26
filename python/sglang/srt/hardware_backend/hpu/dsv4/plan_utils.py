"""Model-type detection, recursive layout signatures and plan invalidation.

Ported from 1Cat-vLLM-Gaudi ``deepseek_v41_config.py`` (``is_v41``),
``deepseek_v41_prefill_regions.py`` (``_signature``, ``clear_prefill_regions``) and
``deepseek_v41_prefill_plan.py`` (``_invalidate``).  See
``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Four small utilities, each carrying one idea worth keeping.

**`is_v41` tolerates two config shapes.** It looks for ``model_config`` and falls back to
``target_model_config`` — because a speculative-decoding config carries the target model
under the second name. Checking only the first would silently misidentify a DSpark run.

**`recursive_signature` descends into lists and tuples.** The single-tensor form is the
same signature used elsewhere (`shape`, `stride`, `storage_offset`, `dtype`, `device`), but
prepared plans are keyed on argument *tuples*, and a flat signature would collide two
calls whose per-element layouts differ. Recursion is what makes the key correct rather
than approximate.

**`invalidate_plans` synchronises the device before invalidating.** That ordering is the
whole content: a plan may still be referenced by an enqueued kernel, so clearing the
collection without a synchronise would free state a queued launch is about to read. It
also only synchronises when there is something to invalidate.

**`clear_prefill_regions` works through the owner's `__dict__`** rather than an attribute,
so it succeeds whether or not the attribute was ever set — invalidation must not depend on
prior state. Its docstring carries the requirement that the caller must have drained users
first, which is the part that cannot be enforced here.
"""

from __future__ import annotations

import torch


def is_v41(config) -> bool:
    """Whether ``config`` describes a DeepSeek-V4.1 model, target or draft."""
    model = getattr(config, "model_config", None) or getattr(
        config, "target_model_config", None
    )
    return getattr(getattr(model, "hf_config", None), "model_type", None) == "deepseek_v41"


def recursive_signature(value):
    """A hashable layout signature, descending into lists and tuples."""
    if isinstance(value, torch.Tensor):
        return (
            tuple(value.shape),
            value.stride(),
            value.storage_offset(),
            value.dtype,
            value.device,
        )
    if isinstance(value, (list, tuple)):
        return tuple(recursive_signature(item) for item in value)
    return value


def invalidate_plans(collection) -> None:
    """Drain the device, then invalidate every plan in ``collection`` in place."""
    if collection:
        torch.hpu.synchronize()
        for plan in collection.values():
            plan.plan.invalidate()
    collection.clear()


def clear_prefill_regions(owner) -> None:
    """Drop an owner's prepared tensor regions.

    The execution owner must drain users before invalidating weights/state.  Going
    through ``__dict__`` means this succeeds whether or not the attribute was set.
    """
    owner.__dict__.pop("_prefill_tensor_regions", None)


# Prepared-plan workspace, reused across layer calls on the compute stream.
_plans: dict = {}
_workspaces: dict = {}


def routed_workspace(value: torch.Tensor, routes: int) -> torch.Tensor:
    """One bounded route workspace, reused across every layer call on the stream.

    All layer calls on the model compute stream reuse this allocation, and **stream
    ordering holds ownership** through the following ordered reduction — so no explicit
    synchronisation is needed between layers, only between reallocations.

    Reallocation is deliberately rare and gated on a **legitimate prompt bucket change**,
    never on route occupancy or token values: `capacity.shape[0] < routes + 1` only fires
    when the bucket grows. Invalidating plans on every route-count change would recompile
    per prompt, which is the cost this function exists to avoid.
    """
    # All layer calls on the model compute stream reuse this allocation.
    # Stream ordering holds ownership through the following ordered reduction.
    key = (value.device, value.dtype, value.shape[-1])
    capacity = _workspaces.get(key)
    if capacity is None or capacity.shape[0] < routes + 1:
        # Old plans retain the old allocation.  Reprepare only at a legitimate prompt
        # bucket change, never for route occupancy or token values.
        invalidate_plans(_plans)
        _workspaces.clear()
        capacity = value.new_empty((routes + 1, value.shape[-1]))
        _workspaces[key] = capacity
    return capacity[: routes + 1]
