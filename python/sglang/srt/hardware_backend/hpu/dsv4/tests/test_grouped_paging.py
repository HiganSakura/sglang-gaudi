"""A pooled grouped prefill admits each bucket's experts and remaps plane rows to slot ids (SERVING_PERFORMANCE.md 598).

The operator gathers plane rows, and with a pool those rows are slots: handing it a global expert id reads past a 20-slot
plane.  An expert that cannot be admitted must contribute nothing, which is done by negating its entry in ``slots`` - the
mask ``_body`` already applies to the routing weight.
"""

import torch

from sglang.srt.hardware_backend.hpu.dsv4.grouped_prefill import paged_bucket


class _Store:
    """A pool with three slots, holding experts 5 and 9 only."""

    def __init__(self):
        self.experts_per_layer = 384
        self.slots = 3
        self.slot_of = torch.full((2, 384), -1, dtype=torch.long)
        self.slot_of[0, 5] = 0
        self.slot_of[0, 9] = 2
        self.fetched = []

    def fetch(self, layer, experts):
        self.fetched.append((layer, tuple(experts)))
        # `slot_of` is indexed by *expert*; the free ids are the slot ids that no expert holds.
        used = {int(value) for value in self.slot_of[layer] if int(value) >= 0}
        for expert in experts:
            if self.slot_of[layer, expert] >= 0:
                continue
            free = next(slot for slot in range(self.slots) if slot not in used)
            self.slot_of[layer, expert] = free
            used.add(free)


def test_rows_become_slots_and_missing_experts_are_masked():
    store = _Store()
    expert_ids = torch.tensor([[5, 9, 7]], dtype=torch.int32)
    slots = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    remapped, masked = paged_bucket(expert_ids, slots, store, 0)

    assert store.fetched == [(0, (5, 7, 9))] or store.fetched == [(0, (5, 9, 7))], store.fetched
    assert remapped.tolist() == [[0, 2, 1]], remapped.tolist()  # 5 -> 0, 9 -> 2, 7 -> its new slot
    assert masked.tolist() == [[0, 1, 2]], "every expert was admittable, so nothing is masked"


def test_an_expert_that_cannot_be_admitted_contributes_nothing():
    store = _Store()
    store.slot_of[0, 5] = 0
    for expert in range(384):  # fill every slot
        store.slot_of[0, expert] = expert % 3
    store.slot_of[0, 7] = -1  # the one this bucket needs and cannot get
    store.fetch = lambda layer, experts: None  # type: ignore[assignment]
    expert_ids = torch.tensor([[5, 7]], dtype=torch.int32)
    slots = torch.tensor([[0, 1]], dtype=torch.int32)
    remapped, masked = paged_bucket(expert_ids, slots, store, 0)

    # expert 5 holds slot 2; expert 7 has none, so its row is clamped to slot 0 and masked out of the reduction
    assert remapped.tolist() == [[2, 0]], "a negative slot is clamped so the gather stays in range"
    assert masked.tolist() == [[0, -1]], "and its route slot is negated, which zeroes its weight"


if __name__ == "__main__":
    test_rows_become_slots_and_missing_experts_are_masked()
    test_an_expert_that_cannot_be_admitted_contributes_nothing()
    print("test grouped paging: 2 passed")
