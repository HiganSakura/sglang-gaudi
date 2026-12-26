"""Request ownership and explicit phase metadata for flat V4.1 batches.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_batch.py`` (175 lines).
See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

This tree has its own ``ForwardBatch``, so this is not a replacement — it is the
**ownership contract** around it, and that contract is the reason to port it.  Three
rules here are the ones that keep a batched decode honest, and all three are checks
rather than conventions:

* **a slot cannot be reused while its last consumer is outstanding.** ``RequestSlots``
  retires an index only after its completion fence reports done, and ``acquire`` refuses
  rather than replacing a still-consumed bank.  A slot carries a generation, and using a
  stale one raises instead of silently addressing another request's state.
* **padding has no owner.** ``FlatBatch.tensors`` marks padded rows with slot ``-1`` and
  ``Phase.PAD``, and the docstring is explicit that device consumers must mask state
  writes and sampling with ownership **even when the padded row's token id or position
  happens to be a valid integer.**  That is the failure this prevents: a padded row that
  looks real and writes real KV.
* **a query interval must be backed by scheduler pages.** ``create`` refuses a span whose
  ``block_ids`` do not cover ``ceil((start + count) / page_size)`` pages, or whose block
  ids are non-positive.

``FlatBatch.create`` also enforces that ordinary decode is exactly one input token per
request, and that the flat batch fits its scheduler token budget — so the batch is
rejected at construction rather than failing inside a kernel.

**Microbatch history uses absolute request positions.** These contracts deliberately do
not treat speculative positions or a prompt's query rows as additional requests.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

import torch


class Phase(IntEnum):
    PAD = 0
    PREFILL = 1
    DECODE = 2


@dataclass(frozen=True)
class Slot:
    request_id: str
    index: int
    generation: int


class CompletionFence(Protocol):
    """Completion marker used to retire a request slot."""

    def query(self) -> bool: ...

    def synchronize(self) -> None: ...


@dataclass(frozen=True)
class CompletedConsumer:
    """Already-retired consumer after its owning stream was synchronized."""

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


class RequestSlots:
    """Bounded host ownership; no live slot can be overwritten by reuse."""

    def __init__(self, capacity: int):
        if not 1 <= capacity <= 64:
            raise ValueError("V4.1 request capacity must be in 1..64")
        self.capacity = capacity
        self.generations = [0] * capacity
        self.owners: dict[str, Slot] = {}
        self.consumers: dict[int, CompletionFence] = {}
        self.retired: dict[int, CompletionFence] = {}
        self.lock = threading.Lock()

    def _check(self, slot: Slot) -> None:
        if self.owners.get(slot.request_id) != slot:
            raise RuntimeError("Stale V4.1 request slot generation")

    def acquire(self, request_id: str) -> Slot:
        with self.lock:
            if request_id in self.owners:
                return self.owners[request_id]
            # A query is nonblocking.  The scheduler must wait for capacity rather
            # than replacing a still-consumed state bank.
            self.retired = {
                index: event
                for index, event in self.retired.items()
                if not event.query()
            }
            used = {slot.index for slot in self.owners.values()} | self.retired.keys()
            index = next((i for i in range(self.capacity) if i not in used), None)
            if index is None:
                raise RuntimeError("V4.1 request slots still have live consumers")
            self.generations[index] += 1
            slot = Slot(request_id, index, self.generations[index])
            self.owners[request_id] = slot
            return slot

    def submitted(self, slot: Slot, done: CompletionFence) -> None:
        """Record completion of the last consumer, not merely input upload."""
        with self.lock:
            self._check(slot)
            self.consumers[slot.index] = done

    def release(self, slot: Slot) -> None:
        with self.lock:
            self._check(slot)
            self.owners.pop(slot.request_id)
            event = self.consumers.pop(slot.index, None)
            if event is not None and not event.query():
                self.retired[slot.index] = event

    def validate(self, slot: Slot) -> None:
        with self.lock:
            self._check(slot)


@dataclass(frozen=True)
class QuerySpan:
    slot: Slot
    start: int
    tokens: tuple[int, ...]
    phase: Phase
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class FlatBatch:
    spans: tuple[QuerySpan, ...]
    offsets: tuple[int, ...]
    token_count: int
    decode_bucket: int | None

    @classmethod
    def create(
        cls, spans, *, maximum: int, budget: int, capacity: int, page_size: int = 128
    ) -> "FlatBatch":
        spans = tuple(spans)
        if not spans or len(spans) > capacity or not 1 <= capacity <= 64 or maximum > 1048576:
            raise ValueError("Invalid V4.1 batch/request capacity")
        offsets, owners, request_ids = [0], set(), set()
        for span in spans:
            if (
                span.slot.index in owners
                or span.slot.request_id in request_ids
                or not 0 <= span.slot.index < capacity
                or span.slot.generation < 1
            ):
                raise ValueError("Each batch request must own one distinct live slot")
            count = len(span.tokens)
            if (
                count < 1
                or span.start < 0
                or span.start + count > maximum
                or span.phase not in (Phase.PREFILL, Phase.DECODE)
            ):
                raise ValueError("Invalid absolute query interval/phase")
            if span.phase == Phase.DECODE and count != 1:
                raise ValueError("Ordinary decode requires one input per request")
            if any(token < 0 or token >= 2**31 for token in span.tokens):
                raise ValueError("Invalid input token ID")
            pages = (span.start + count + page_size - 1) // page_size
            if len(span.block_ids) < pages or any(block <= 0 for block in span.block_ids):
                raise ValueError("Query interval is not backed by scheduler pages")
            owners.add(span.slot.index)
            request_ids.add(span.slot.request_id)
            offsets.append(offsets[-1] + count)
        if offsets[-1] > budget:
            raise ValueError("Flat query batch exceeds its scheduler token budget")
        bucket = (
            1 << (len(spans) - 1).bit_length()
            if all(span.phase == Phase.DECODE for span in spans)
            else None
        )
        return cls(spans, tuple(offsets), offsets[-1], bucket)

    def tensors(self, token_capacity: int | None = None) -> dict[str, torch.Tensor]:
        """Create host metadata for binding to a persistent transfer slot.

        Padding carries slot -1 and Phase.PAD.  Device consumers must mask state
        writes and sampling with this ownership, **even when its token id or position
        happens to be a valid integer.**
        """
        capacity = self.token_count if token_capacity is None else token_capacity
        if capacity < self.token_count:
            raise ValueError("Transfer slot cannot truncate real batch rows")
        result = {
            "token_ids": torch.zeros(capacity, dtype=torch.int32),
            "positions": torch.full((capacity,), -1, dtype=torch.int32),
            "request_slots": torch.full((capacity,), -1, dtype=torch.int32),
            "generations": torch.zeros(capacity, dtype=torch.int64),
            "phases": torch.zeros(capacity, dtype=torch.int32),
            "query_offsets": torch.tensor(self.offsets, dtype=torch.int32),
            "sequence_lengths": torch.tensor(
                [span.start + len(span.tokens) for span in self.spans],
                dtype=torch.int32,
            ),
        }
        for index, span in enumerate(self.spans):
            target = slice(self.offsets[index], self.offsets[index + 1])
            result["token_ids"][target] = torch.tensor(span.tokens, dtype=torch.int32)
            result["positions"][target] = torch.arange(
                span.start, span.start + len(span.tokens), dtype=torch.int32
            )
            result["request_slots"][target] = span.slot.index
            result["generations"][target] = span.slot.generation
            result["phases"][target] = int(span.phase)
        return result
