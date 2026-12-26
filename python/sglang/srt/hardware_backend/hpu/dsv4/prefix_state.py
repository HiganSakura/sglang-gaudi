"""Auxiliary state at a scheduler-owned, immutable prefix boundary.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_prefix_state.py`` (211 lines).
See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

Compressed KV stays in the scheduler page pool; **these snapshots hold only one
request's SWA and compressor state.**  That distinction is the whole design: the pages are
the scheduler's, and a snapshot is a *lease* on auxiliary rows, never a claim on KV.

The safety properties are all validation-before-mutation, and they are the reason to port
this rather than re-derive it:

* **a snapshot alone does not authorise a cache hit.** The scheduler must still retain the
  pages *and* every rank must report readiness — ``capture`` only produces the buffers.
* **restore validates every binding before the first byte is written**: model identity
  (PP rank, TP rank, generation, precision fingerprint), block hash, absolute position,
  the compressed-KV page ids, and the full tensor layout of every layer.  A checkpoint
  from a different model or a different page set is refused rather than copied.
* **the copy event owns both ends.** ``record_done`` returns an event that must complete
  before the checkpoint may be advertised, and a restore keeps its source alive until the
  destination copy completes — so the cache owner must not evict a leased checkpoint.
* **workers never choose an LRU victim.** ``BatchPrefixStore`` replacement goes through a
  scheduler ticket with a publication generation, because **every TP/PP rank has to
  interpret the same ticket** — a worker picking its own victim would desynchronise ranks.
* **device failure after mutation is fatal to that execution**, not a signal to retry via
  the uncached path.

Only ``swa``, ``kv_history`` and ``score_history`` are permitted auxiliary buffers per
layer; anything else raises, so a new buffer cannot silently escape checkpointing.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

AUXILIARY_BUFFERS = ("swa", "kv_history", "score_history")
_ROWS_PER_SLOT = {"swa": 256}
_DEFAULT_AUX_ROWS = 8


def _identity(bank):
    program = bank.program
    return (
        program.pp_rank,
        program.tp_rank,
        program.generation,
        program.precision_fingerprint,
    )


def _quiescent(bank, slot, done) -> None:
    bank.slots.validate(slot)
    if bank.pending is not None or not done.query():
        raise RuntimeError("Prefix state still has an unfinished producer or consumer")
    previous = bank.slots.consumers.get(slot.index)
    if previous is not None and not previous.query():
        raise RuntimeError("Prefix destination still has an unfinished consumer")


def _pages(bank, slot, num_tokens):
    if not 0 < num_tokens <= 1048576 or num_tokens % 128:
        raise ValueError(
            "Prefix state requires a nonempty complete 128-token page boundary"
        )
    version = bank.page_versions.get(slot.index)
    if version is None or version[0] != slot.generation or len(version[1]) < num_tokens // 128:
        raise RuntimeError(
            "Prefix state is not backed by current scheduler-owned pages"
        )
    return tuple(version[1][: num_tokens // 128])


def _views(bank, slot):
    """The auxiliary rows for one request, or a refusal naming the offender."""
    result = {}
    for layer, state in sorted(bank.layers.items()):
        for name, value in state.named_buffers(recurse=False):
            if name not in AUXILIARY_BUFFERS:
                raise ValueError(f"Unaccounted auxiliary prefix state: {layer}.{name}")
            rows = _ROWS_PER_SLOT.get(name, _DEFAULT_AUX_ROWS)
            if value.shape[0] != bank.capacity * rows:
                raise ValueError(
                    "Prefix state layout does not match request-slot capacity"
                )
            result[(layer, name)] = value[slot.index * rows : (slot.index + 1) * rows]
    return result


@dataclass(frozen=True)
class BatchPrefixSnapshot:
    identity: tuple
    block_hash: bytes
    num_tokens: int
    block_ids: tuple[int, ...]
    tensors: dict
    ready: object
    # The token span this checkpoint's auxiliary rows cover: row i of the SWA value is token `span_start + i`, anchored at
    # the node's end (SERVING_PERFORMANCE.md 470).  A split tail restores only `[split_at, span_stop)` of it, which is
    # offset arithmetic the pool already owns in `swa_host_translation` (540-541, pinned at 582).
    span_start: int = 0
    span_stop: int = 0

    @classmethod
    def capture(
        cls,
        bank,
        slot,
        num_tokens,
        block_hash,
        producer_done,
        *,
        record_done,
        maximum_bytes=2 << 30,
    ) -> "BatchPrefixSnapshot":
        """Copy after the complete stage producer, before the next state write.

        ``record_done`` records an event on the copy stream after all copies.  That
        event must complete before this checkpoint may be advertised.  The cache owner
        must retain the returned buffers until all restores have completed; it must not
        evict a leased checkpoint.
        """
        _quiescent(bank, slot, producer_done)
        if not isinstance(block_hash, bytes) or not block_hash:
            raise ValueError(
                "Prefix state requires the scheduler's immutable block hash"
            )
        pages = _pages(bank, slot, num_tokens)
        views = _views(bank, slot)
        size = sum(value.numel() * value.element_size() for value in views.values())
        if size > maximum_bytes:
            raise ValueError("Auxiliary prefix checkpoint exceeds its memory budget")
        with torch.inference_mode():
            saved = {key: value.clone() for key, value in views.items()}
        # The SWA window is a fixed number of rows anchored at the node's end, so the span follows from the position.
        window = _ROWS_PER_SLOT.get("swa", _DEFAULT_AUX_ROWS)
        return cls(
            _identity(bank), block_hash, num_tokens, pages, saved, record_done(),
            span_start=max(0, num_tokens - window), span_stop=num_tokens,
        )

    @property
    def allocated_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size() for value in self.tensors.values()
        )

    def restore(
        self, bank, slot, num_tokens, block_hash, consumer_done, *, record_done
    ):
        """Restore only into the scheduler-validated request slot.

        Validate every binding before the first mutation.  The returned event owns both
        the source snapshot and destination rows until copies finish; the real first
        model consumer must wait for it before reading state.  Device failure after
        mutation is fatal to that execution, not a signal to retry through the uncached
        path.
        """
        _quiescent(bank, slot, consumer_done)
        if not self.ready.query():
            raise RuntimeError("Prefix checkpoint copies have not completed")
        if (
            _identity(bank) != self.identity
            or block_hash != self.block_hash
            or num_tokens != self.num_tokens
        ):
            raise ValueError(
                "Prefix checkpoint model, hash or absolute position changed"
            )
        if _pages(bank, slot, num_tokens) != self.block_ids:
            raise ValueError(
                "Prefix checkpoint no longer owns the matched compressed KV pages"
            )
        views = _views(bank, slot)
        if views.keys() != self.tensors.keys():
            raise ValueError("Prefix checkpoint does not cover the complete stage")
        for key, target in views.items():
            source = self.tensors[key]
            if (
                target.shape != source.shape
                or target.dtype != source.dtype
                or target.device != source.device
            ):
                raise ValueError("Prefix checkpoint tensor layout changed")
        with torch.inference_mode():
            for key, target in views.items():
                target.copy_(self.tensors[key])
        done = record_done()
        bank.slots.submitted(slot, done)
        return done


    def restore_split(
        self, bank, slot, num_tokens, block_hash, consumer_done, *, split_at, record_done
    ):
        """Restore into a split tail: the SWA rows the tail owns, not the head's.

        The ordinary :meth:`restore` is slot for slot, which is right for a node backed up as it stands and wrong for the
        tail of a split - its SWA value covers ``[span_start, span_stop)`` while the tail owns ``[split_at, span_stop)``, so
        tail row ``j`` is source row ``split_at - span_start + j``.  Copying without that offset writes the head's rows into
        the tail's slots, which is the 32k host hit 470 records (0 of 128 rows matching).  The arithmetic is not repeated
        here: it is ``swa_host_translation``, the same function ``GaudiSlotHostPool.restore_split`` uses (540-541, pinned at
        582).

        ``num_tokens`` is the tail's own position, so it is deliberately not compared with the checkpoint's.
        """
        _quiescent(bank, slot, consumer_done)
        if not self.ready.query():
            raise RuntimeError("Prefix checkpoint copies have not completed")
        if _identity(bank) != self.identity or block_hash != self.block_hash:
            raise ValueError("Prefix checkpoint model or hash changed")
        if _pages(bank, slot, num_tokens) != self.block_ids:
            raise ValueError("Prefix checkpoint no longer owns the matched compressed KV pages")
        views = _views(bank, slot)
        if views.keys() != self.tensors.keys():
            raise ValueError("Prefix checkpoint does not cover the complete stage")
        for key, target in views.items():
            source = self.tensors[key]
            if target.shape != source.shape or target.dtype != source.dtype or target.device != source.device:
                raise ValueError("Prefix checkpoint tensor layout changed")
        from sglang.srt.hardware_backend.hpu.dsv4.host_tier import swa_host_translation

        first, rows, _ = swa_host_translation(
            span_start=self.span_start, span_stop=self.span_stop, split_at=split_at
        )
        window = _ROWS_PER_SLOT.get("swa", _DEFAULT_AUX_ROWS)
        if rows > window:
            raise ValueError(f"the tail needs {rows} SWA rows, the window holds {window}")
        with torch.inference_mode():
            for key, target in views.items():
                source = self.tensors[key]
                if key[1] == "swa":
                    # Only the tail's own rows: the rest of its window covers tokens this node never computed.
                    target[:rows].copy_(source[first:first + rows])
                else:
                    target.copy_(source)
        done = record_done()
        bank.slots.submitted(slot, done)
        return done


@dataclass(frozen=True)
class PrefixStateTicket:
    """Scheduler-owned cache slot and its non-reusable publication generation."""

    index: int
    generation: int


class BatchPrefixStore:
    """Bounded worker checkpoints with scheduler-controlled replacement.

    Workers never choose an independent LRU victim: every TP/PP rank must interpret the
    same ticket.  Publication waits for the copy, and a restore keeps its source alive
    until the destination copy completes.  Scheduler leases must cover the interval
    before a restore reaches this worker.
    """

    def __init__(self, capacity: int, maximum_bytes: int = 2 << 30):
        if not 0 < capacity <= 128 or not 0 < maximum_bytes <= 2 << 30:
            raise ValueError("Prefix store requires a bounded slot and byte budget")
        self.capacity, self.maximum_bytes = capacity, maximum_bytes
        self.entries: dict[int, BatchPrefixSnapshot] = {}
        self.generations = [0] * capacity
        self.copies: dict[int, list] = {}
        self.published: set[int] = set()

    @property
    def allocated_bytes(self) -> int:
        return sum(snapshot.allocated_bytes for snapshot in self.entries.values())

    def _index(self, ticket: PrefixStateTicket) -> None:
        if (
            not isinstance(ticket, PrefixStateTicket)
            or not 0 <= ticket.index < self.capacity
            or ticket.generation <= 0
        ):
            raise ValueError("Invalid prefix cache ticket")

    def _entry(self, ticket: PrefixStateTicket) -> BatchPrefixSnapshot:
        self._index(ticket)
        if (
            self.generations[ticket.index] != ticket.generation
            or ticket.index not in self.entries
        ):
            raise RuntimeError("Stale prefix cache ticket")
        return self.entries[ticket.index]

    def _idle(self, index: int) -> None:
        snapshot = self.entries.get(index)
        if snapshot is not None and not snapshot.ready.query():
            raise RuntimeError("Prefix capture still has an unfinished producer")
        pending = [event for event in self.copies.get(index, ()) if not event.query()]
        self.copies[index] = pending
        if pending:
            raise RuntimeError("Prefix checkpoint still has unfinished restore copies")

    def capture(
        self, ticket, bank, slot, num_tokens, block_hash, producer_done, *, record_done
    ) -> None:
        self._index(ticket)
        if ticket.generation <= self.generations[ticket.index]:
            raise RuntimeError("Prefix capture must advance its publication generation")
        self._idle(ticket.index)
        # Retain the old checkpoint until validation and allocation succeed.  Account
        # for both during replacement, not just the eventual live set.
        remaining = self.maximum_bytes - self.allocated_bytes
        snapshot = BatchPrefixSnapshot.capture(
            bank,
            slot,
            num_tokens,
            block_hash,
            producer_done,
            record_done=record_done,
            maximum_bytes=remaining,
        )
        self.entries[ticket.index] = snapshot
        self.generations[ticket.index] = ticket.generation
        self.published.discard(ticket.index)
        self.copies.pop(ticket.index, None)

    def publish(self, ticket) -> tuple[bytes, int, tuple[int, ...]]:
        snapshot = self._entry(ticket)
        if not snapshot.ready.query():
            raise RuntimeError("Cannot publish an unfinished prefix checkpoint")
        self.published.add(ticket.index)
        return snapshot.block_hash, snapshot.num_tokens, snapshot.block_ids

    def restore(
        self, ticket, bank, slot, num_tokens, block_hash, consumer_done, *, record_done
    ):
        snapshot = self._entry(ticket)
        if ticket.index not in self.published:
            raise RuntimeError("Prefix checkpoint has not been published")
        done = snapshot.restore(
            bank, slot, num_tokens, block_hash, consumer_done, record_done=record_done
        )
        self.copies[ticket.index] = [
            event for event in self.copies.get(ticket.index, ()) if not event.query()
        ] + [done]
        return done

    def discard(self, ticket) -> None:
        self._entry(ticket)
        self._idle(ticket.index)
        del self.entries[ticket.index]
        self.published.discard(ticket.index)
        self.copies.pop(ticket.index, None)

    def close(self) -> None:
        for index in self.entries:
            self._idle(index)
        self.entries.clear()
        self.published.clear()
        self.copies.clear()
