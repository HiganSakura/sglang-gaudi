"""Stop torch 2.11's diff-guard rebuild from going quadratic.

Torch 2.11 rebuilds Dynamo's *diff guards* every time a frame gains a cache
entry.  ``CheckFunctionManager.__init__`` calls
``update_diff_guard_managers_for_existing_cache_entries``, which walks the guard
tree of **every existing entry** -- twice, once to collect diff-guard sources
and once to repopulate each entry's diff guard manager -- with no memo:

    acc = OrderedSet()
    while cache_entry is not None:
        acc.update(cache_entry.guard_manager.collect_diff_guard_sources())
        cache_entry = cache_entry.next
    while cache_entry is not None:
        cache_entry.guard_manager.diff_guard_sources = acc
        cache_entry.guard_manager.populate_diff_guard_manager()
        cache_entry = cache_entry.next

``collect_diff_guard_sources`` is a recursive Python walk of the whole guard
tree, and ``populate_diff_guard_manager`` clones that tree.  Both loops are
therefore ``O(entries)`` *per insertion*, so building ``n`` entries costs
``O(n**2)`` tree walks.

That is fine for a model that compiles a handful of frames.  It is not fine
here: the DeepSeek-V4.1 decode loop is 40 layers, each layer's body is traced
into the same code object, and each one specialises on its own weight tensors,
so a single decode binds ~40 entries per resume site against a guard tree the
size of a layer.  Measured with ``SGLANG_HPU_DSV4_STEP_GRAPH=1``: the first
decode sat in this walk for **more than ten minutes on all eight ranks** at
~200% CPU each with ``hl-smi`` reporting 0% AIP -- host work, not a deadlock,
and never a ``step graph failed`` because it had not reached the backend.

It is also why every guard-*shape* knob failed to help.  Capping the cache
limits to 256/512, disabling ``guard_nn_modules_using_dict_tags``, and
disabling ``guard_nn_modules`` were each measured and each still stalled: the
quadratic term is the number of *entries*, so nothing about one guard tree's
shape changes it.

What this patch does
--------------------
It makes that function return an empty source set without walking anything.

Nothing is lost from the *new* entry's diff guard, because
``CheckFunctionManager.finalize`` -- which runs later in the same ``__init__``
-- already calls ``prepare_diff_guard_manager`` on the wrapper being built, and
that recomputes the sources from the new entry's own tree.  What is dropped is
the retroactive re-population of the entries *before* it, and the accumulated
union handed to the new manager.

That union is a fast path, not a correctness requirement: a diff guard manager
is a shortcut that skips full guard evaluation for sources known to differ, and
a manager missing some sources falls back to evaluating those guards normally.
The cost of the omission is guard-evaluation speed, and older entries keeping a
diff root that is not widened when a later entry appears -- not a guard that
stops being checked.

Two consequences to keep in view, which is why this is opt-in with the capture:

* It changes what Dynamo's fast path covers, so a deployment that turns it on
  has to hold greedy output against a reference.  A guard short-circuited less
  often is still correct; a guard *missed* would not be, and only measurement
  settles which happened.
* It reaches into ``torch._dynamo.guards`` internals, whose call convention
  already differs between versions -- torch 2.11 passes the head of a
  ``.next``-linked chain, 2.14 passes a list.  The replacement therefore takes
  no attribute of its argument at all, so a torch that changes the shape again
  cannot make it raise from inside a trace, which is how this was caught.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_APPLIED = False


def apply() -> str:
    """Install the bounded diff-guard rebuild; return a status line.

    Idempotent.  Never raises: a torch whose internals do not match leaves the
    stock implementation in place and reports that, because the alternative --
    failing the boot -- turns a performance patch into an outage.
    """
    global _APPLIED
    if _APPLIED:
        return "already applied"

    from torch._dynamo import guards

    target = "update_diff_guard_managers_for_existing_cache_entries"
    if target not in vars(guards):
        return f"torch._dynamo.guards has no {target}; left stock"

    def bounded_update(existing):
        return set()

    bounded_update.__name__ = target
    setattr(guards, target, bounded_update)
    _APPLIED = True
    return "applied: the existing-entry diff-guard walk is skipped"
