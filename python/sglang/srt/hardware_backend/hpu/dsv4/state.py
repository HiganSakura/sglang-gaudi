"""Shared DeepSeek-V4.1 CSA2 working state for Gaudi.

Holds the per-source compressed caches, the per-index-source selection buffers,
the candidate pool, the page block table, and the RoPE tables that the native
attention operators read.  Addresses are stable for the process lifetime so
compiled recipes can bind them.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
from torch import nn

from sglang.srt.hardware_backend.hpu.dsv4 import capture as hpu_dsv4_capture
from sglang.srt.hardware_backend.hpu.dsv4.geometry import (
    DECODED_ROWS,
    HEAD_DIM,
    HISTORY_ROWS,
    INDEX_HEAD_DIM,
    INDEX_MME_HOT_TOKENS,
    INDEX_ROW_WIDTH,
    MAIN_ROW_WIDTH,
    PAGE_TOKENS,
    SEARCH_MIN_ROWS,
    SWA_ROW_WIDTH,
    SWA_ROWS,
    WORK_TOKENS,
)
from sglang.srt.hardware_backend.hpu.dsv4.math import rotary_table

logger = logging.getLogger(__name__)


class Dsv41SharedState(nn.Module):
    """Per-rank working state shared by every V4.1 attention layer."""

    def __init__(
        self,
        config: dict,
        layer_start: int,
        layer_stop: int,
        device: torch.device,
        max_length: int,
        *,
        runtime_indexer: bool = False,
        decoded_kv_state: bool = False,
    ):
        super().__init__()
        self.length = max_length
        self.layer_start = layer_start
        self.layer_stop = layer_stop
        self.runtime_indexer = runtime_indexer
        self.decoded_kv_state = decoded_kv_state
        self._rotary_buckets: Dict[tuple, torch.Tensor] = {}
        # Concurrent decode (``enable_slots``): per-request state per request-pool row, and the step's row count
        # (0 for an extend, one request).
        self.slotted = False
        self.step_rows = 0
        # This rank's forward counter, for the debug dumps that key their lines by (forward, layer): set by the
        # backend when it publishes a step (``_maybe_dump_state``), read by the layers and the fingerprint.
        self.step_index = 0
        # The step's request-pool rows, on the host: a step names its request through this (``state_of``).
        self.step_slots_host: list = []
        # The generation of the request each pool row last held: a row whose generation changed is a request starting,
        # and its state is cleared before it runs (``sglang.srt.mem_cache.memory_pool``: ``req_generation`` bumps on
        # every allocation of the row).
        self.slot_generation: Dict[int, int] = {}

        # The current request's first row in the step's selection buffers (``indices``, ``candidate_pool``).
        self.selection_base = 0
        # The step row the attention is running (``table``, the orchestrators' state views); None outside one.  A dict
        # entry, not an attribute: the step writes it while traced, and an attribute write there breaks the graph.
        self.cursor: Dict[str, object] = {"row": None, "state": None}
        # Step rows whose working state has not been written back to their requests yet (``flush_rows``), and
        # the pool rows they belong to.
        self._pending_rows = 0
        self._pending_slots: list = []
        # Working rows left live between steps (row -> pool row), and pool rows whose own tensors were written
        # outside a step (a reset, a restore, a handover import) and so must be gathered again.
        self._kept: dict = {}
        self.dirty_slots: set = set()
        # The decoded MLA kernel takes the completion token of the write that produced the compressed cache it reads.
        # Only the layer that owns a cache writes it, so a *reuse* layer has no completion of its own; the owner
        # publishes its completion here each step and the reuse layer picks it up (SERVING_PERFORMANCE.md 318).
        self.main_completion: Dict[str, object] = {
            str(source): None
            for source in config["kv_source_layer_ids"]
            if layer_start <= source < layer_stop
        }
        # One key per owned source from the start, and readers ``.get()`` it: a decode step traced while the dict was
        # empty guarded on its emptiness, and the long-context path, which publishes nothing, flipped it back - the
        # step recompiled whenever a short request followed a long one (SERVING_PERFORMANCE.md 440).
        # Each compressed source decoded once per prefill forward and read by every layer that reuses the source, as
        # 1Cat's ``PrefillMainWorkspace`` and DeepInfer's ``loaded_prefill_kv`` keep it; the backend clears it at the
        # start of each forward (SERVING_PERFORMANCE.md 434).
        self.prefill_main: Dict[str, torch.Tensor] = {}
        # The prompt window layout of the current prefill forward, shared by every layer (``prefill_window_layout``).
        self.prefill_window: Optional[tuple] = None
        # The current reindex layer's index keys, decoded once per forward as (index source, [one tile per 2048
        # source rows]); only one layer's keys are alive at a time (``attention._prefill_keys``).
        self.prefill_keys: Optional[tuple] = None
        # The step's longest visible prefix (host ``seq_lens``), set with the search bucket each forward.  A prefill
        # chunk's queries see at most ``prefill_visible // ratio`` compressed rows, so source tiles past that are all
        # masked; the search bucket is the next power of two and scored up to ~2x the rows (SERVING_PERFORMANCE.md 446).
        self.prefill_visible: Optional[int] = None

        # The compressed caches cover the whole context as 1Cat's paged state does (``PagedState.allocate`` /
        # ``bind``): a null page 0 and one page per 128 positions, mapped one to one for the single request.  They
        # were a two-page ring in which every page after the first shared one physical page, so compressed history
        # beyond the first page and the newest one was overwritten - a code stated mid-prompt was not recalled
        # (SERVING_PERFORMANCE.md 422).
        logical_pages = (max_length + PAGE_TOKENS - 1) // PAGE_TOKENS
        cache_pages = logical_pages + 1
        self.sources = nn.ModuleDict()
        for source in config["kv_source_layer_ids"]:
            if not (layer_start <= source < layer_stop):
                continue
            ratio = config["compress_ratios"][source]
            cache = nn.Module()
            cache.ratio = ratio
            cache.register_buffer(
                "main",
                torch.zeros(
                    cache_pages * PAGE_TOKENS // ratio,
                    MAIN_ROW_WIDTH,
                    dtype=torch.uint8,
                    device=device,
                ),
                False,
            )
            cache.register_buffer(
                "index",
                torch.zeros(
                    cache_pages * PAGE_TOKENS // ratio,
                    INDEX_ROW_WIDTH,
                    dtype=torch.uint8,
                    device=device,
                ),
                False,
            )
            # Registered unconditionally (``None`` when unused) so readers use
            # a ``None`` check instead of ``hasattr``.
            cache.register_buffer(
                "decoded_index_hot",
                (
                    torch.zeros(
                        INDEX_MME_HOT_TOKENS // ratio,
                        INDEX_HEAD_DIM,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    if runtime_indexer and ratio in (1, 2)
                    else None
                ),
                False,
            )
            if decoded_kv_state:
                decoded_rows = (
                    INDEX_MME_HOT_TOKENS // ratio if runtime_indexer else DECODED_ROWS
                )
                cache.register_buffer(
                    "decoded_main",
                    torch.zeros(
                        decoded_rows, HEAD_DIM, dtype=torch.bfloat16, device=device
                    ),
                    False,
                )
            self.sources[str(source)] = cache

        self.topk = nn.ModuleDict()
        for source in config["index_source_layer_ids"]:
            if not (layer_start <= source < layer_stop):
                continue
            selection = nn.Module()
            selection.register_buffer(
                "indices",
                torch.full(
                    (WORK_TOKENS, SEARCH_MIN_ROWS),
                    -1,
                    dtype=torch.int32,
                    device=device,
                ),
                False,
            )
            self.topk[str(source)] = selection

        owns_candidate_source = (
            layer_start <= config["candidate_source_layer_id"] < layer_stop
        )
        self.register_buffer(
            "candidate_pool",
            (
                torch.full(
                    (WORK_TOKENS, config["candidate_topk_blocks"]),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )
                if owns_candidate_source
                else None
            ),
            False,
        )

        block_table = torch.arange(1, logical_pages + 1, dtype=torch.int32, device=device)
        if int(block_table.min()) < 1 or int(block_table.max()) >= cache_pages:
            raise ValueError(f"V4.1 block table must address pages 1..{cache_pages - 1} of the compressed caches")
        self.register_buffer("block_table", block_table, False)

        # Name every device buffer this state holds, with its size, when the step report is on.
        # TP4 cannot start (SERVING_PERFORMANCE.md sec. 58-59) and the failure surfaces at the first
        # synchronise rather than at the allocation, so the buffer responsible could not be
        # identified from the traceback or from the geometry constants.  Printing the sizes costs
        # nothing and makes "-1 GB" a name.
        if hpu_dsv4_capture.report_enabled():
            _total = 0
            for _name, _buf in self.named_buffers():
                if _buf is None or not torch.is_tensor(_buf):
                    continue
                _bytes = _buf.numel() * _buf.element_size()
                _total += _bytes
                if _bytes >= (1 << 20):
                    logger.info(
                        "DSV41_STATE_BUFFER %-40s %8.2f MiB  %s %s",
                        _name,
                        _bytes / 2**20,
                        tuple(_buf.shape),
                        _buf.dtype,
                    )
            logger.info("DSV41_STATE_BUFFER total %.2f MiB", _total / 2**20)

        if runtime_indexer and self.candidate_pool is None:
            # A stage that does not own the candidate source still consumes
            # candidate IDs; the fixed native ABI requires one persistent,
            # correctly shaped input even when nothing publishes into it.
            self.register_buffer(
                "index_candidates_unused",
                torch.full(
                    (1, config["candidate_topk_blocks"]),
                    -1,
                    dtype=torch.int32,
                    device=device,
                ),
                False,
            )

        if decoded_kv_state:
            self.register_buffer(
                "decoded_swa",
                torch.zeros(
                    (layer_stop - layer_start) * DECODED_ROWS,
                    HEAD_DIM,
                    dtype=torch.bfloat16,
                    device=device,
                ),
                False,
            )

        scaling = config["rope_scaling"]
        for name, compressed in (("swa_rotary", False), ("compressed_rotary", True)):
            table = rotary_table(
                config["qk_rope_head_dim"],
                max_length,
                config["compress_rope_theta"] if compressed else config["rope_theta"],
                scaling["original_max_position_embeddings"] if compressed else 0,
                scaling["factor"],
                scaling["beta_fast"],
                scaling["beta_slow"],
            )
            self.register_buffer(name, table.to(device), False)

    def enable_slots(self, rows: int, pages: int, step_rows: int, attentions, swa_slots: int) -> None:
        """Hold every running request's state instead of one request's: concurrent decode.

        The compressed caches become one physical cache addressed by SGLang's own KV pages.  SGLang allocates its pool
        in ``PAGE_TOKENS`` pages, so a request's ``req_to_token[pool_row, ::PAGE_TOKENS] // PAGE_TOKENS`` is its block
        table, and the pages are SGLang's to allocate and free; ``pages`` is the one-request geometry - a null page
        and one page per ``PAGE_TOKENS`` of context - which the pool must fit (``CACHE_PAGE_OFFSET``).
        The small per-request state - the SWA rings, the compressor histories, the decoded mirrors - gets one complete
        dedicated tensor set per request-pool row (``row_state``): a request owns its ring and its mirrors, and its
        step reads and writes them in place, so there is no gather to order before a step and no write-back to order
        after it.  ``step_slots_host`` / ``step_tables`` hold the step's rows' pool rows (on the host, because a
        tensor is chosen by an int) and page tables, written before each forward, so a compiled step reads them as
        state.
        """
        device = self.block_table.device
        for cache in self.sources.values():
            width = PAGE_TOKENS // cache.ratio
            for name, row_width in (("main", MAIN_ROW_WIDTH), ("index", INDEX_ROW_WIDTH)):
                setattr(cache, name, None)
                cache.register_buffer(
                    name, torch.zeros(pages * width, row_width, dtype=torch.uint8, device=device), False
                )
        # One complete dedicated set of the per-request tensors per request-pool row: a request owns its ring, its
        # histories and its mirrors, and the layer reads and writes them in place.  No gather, no write-back, no view
        # into a shared buffer - each of those was measured and each changes the step's arithmetic on this backend
        # (SERVING_PERFORMANCE.md 465), while a dedicated set is the one-request layout repeated per row.
        self.history_owners = sorted(int(source) for source, cache in self.sources.items() if cache.ratio == 2)
        self.row_state: Dict[str, list] = {}
        for name, live in request_state_tensors(self, attentions).items():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in _HANDOVER_SCRATCH or leaf in ("main", "index", "block_table"):
                continue
            if leaf not in ("swa", "kv_history", "score_history", "decoded_main", "decoded_index_hot") and name != "shared.decoded_swa":
                continue
            self.row_state[name] = [torch.zeros_like(live) for _ in range(rows)]
        # The order of a step row's tensors in ``forward_batch.hpu_slot_state`` (``step_state``).
        self.row_names = list(self.row_state)
        self.row_index = {name: index for index, name in enumerate(self.row_names)}
        # One working tensor set per step row: what a step reads and writes.  Fixed addresses, never a request's own,
        # so a captured native graph's inputs are constant and a batch cannot clobber another row's live tensors
        # through the graph's copy-in (SERVING_PERFORMANCE.md 467).  ``load_rows`` gathers the step's requests into
        # them before the step; ``flush_rows`` writes them back before the rows move.
        self.work_state = [
            {name: torch.zeros_like(self.row_state[name][0]) for name in self.row_names} for _ in range(step_rows)
        ]
        # Every token's packed SWA row by its SGLang SWA pool slot, per stage layer: the radix tree keeps a cached
        # prefix's slots for one sliding window, so a request that hits the prefix restores that window into its own
        # ring from here (``dsv4_backend._restore_prefix_window``, SERVING_PERFORMANCE.md 469).  Written beside every
        # ring write; the step's rows' slots arrive through ``step_swa_slots`` (decode) / ``extend_swa_slots``.
        layers = self.layer_stop - self.layer_start
        self.register_buffer(
            "swa_store", torch.zeros((layers, swa_slots, HEAD_DIM), dtype=torch.bfloat16, device=device), False
        )
        self.register_buffer("step_swa_slots", torch.zeros(step_rows, dtype=torch.int64, device=device), False)
        # Its twin: a step's slots are written from the host while the previous step may still be reading the other
        # buffer, so the two alternate (``flip_step_swa_slots``) and the write never waits out a step in flight.
        self.register_buffer("_step_swa_slots_other", torch.zeros(step_rows, dtype=torch.int64, device=device), False)
        # A decode step's SWA rows by stage layer and step row, written into ``swa_store`` by one copy after the step
        # (``commit_step_swa_rows``): a write into the store inside the compiled step makes the step copy the whole
        # store back at its end (SERVING_PERFORMANCE.md 504).
        from sglang.srt.environ import envs

        self.swa_store_after_step = envs.SGLANG_HPU_DSV41_SWA_STORE_AFTER_STEP.get()
        self.register_buffer(
            "step_swa_rows", torch.zeros((layers, step_rows, HEAD_DIM), dtype=torch.bfloat16, device=device), False
        )
        self.register_buffer(
            "swa_store_layer_base",
            torch.arange(layers, dtype=torch.int64, device=device).unsqueeze(1) * swa_slots,
            False,
        )
        self.register_buffer("extend_swa_slots", torch.zeros(WORK_TOKENS, dtype=torch.int64, device=device), False)
        # An extend's prefix window: the SWA slots of the ``window - 1`` tokens before its first token, in position
        # order, slot 0 (the pool's dummy) where the position is before the sequence start.  The chunk attends to
        # those tokens' bf16 rows from the store, as it does to its own (``prefill.prefill_swa_workspace``).
        self.register_buffer("extend_prefix_slots", torch.zeros(SWA_ROWS, dtype=torch.int64, device=device), False)
        # Pool rows that changed hands at this step (``slot_generation``): a prefix hit on one restores its window.
        self.fresh_slots: set = set()
        self.register_buffer("slot_ids", torch.arange(rows, dtype=torch.int64, device=device), False)
        self.register_buffer("step_slots", torch.zeros(step_rows, dtype=torch.int64, device=device), False)
        self.register_buffer(
            "step_tables",
            torch.zeros((step_rows, self.block_table.shape[0]), dtype=torch.int32, device=device),
            False,
        )
        for source in list(self.main_completion):
            for row in range(1, step_rows):
                self.main_completion[f"{source}:{row}"] = None
        self.slot_rows = rows
        self.slotted = True

    def commit_step_swa_rows(self) -> None:
        """Write the decode step's staged SWA rows (``step_swa_rows``) into ``swa_store`` by their SWA slots, one
        indexed copy for every stage layer and step row.  Stream-ordered after the step that staged them and before
        anything that reads the store (a prefix restore, the next step's slot publish)."""
        rows = self.step_rows
        if not self.slotted or rows <= 0:
            raise RuntimeError(f"no slotted decode step to commit SWA rows for (step_rows={rows})")
        flat = (self.swa_store_layer_base + self.step_swa_slots[:rows].unsqueeze(0)).reshape(-1)
        self.swa_store.view(-1, self.swa_store.shape[-1]).index_copy_(
            0, flat, self.step_swa_rows[:, :rows].reshape(-1, self.swa_store.shape[-1])
        )

    def state_of(self, name: str, row: int) -> torch.Tensor:
        """The step row's request's own tensor for ``name``: its dedicated buffer, no copy and no view.

        Inside a step it is read from the step's arguments (``cursor["state"]``, the ``hpu_slot_state`` the backend
        put on the forward batch), so a compiled step takes it as an input and a replay rebinds it; a module
        attribute would be bound once, at trace time, to one row's tensors (SERVING_PERFORMANCE.md 467).
        """
        rows = self.cursor["state"]
        if rows is not None:
            return rows[row][self.row_index[name]]
        return self.row_state[name][self.step_slots_host[row]]

    def flip_step_swa_slots(self) -> None:
        """Point ``step_swa_slots`` at the buffer the step in flight does not read; the coming step writes it."""
        self.step_swa_slots, self._step_swa_slots_other = self._step_swa_slots_other, self.step_swa_slots

    def step_state(self) -> tuple:
        """The step's working tensors, one tuple per step row in ``row_names`` order, for ``forward_batch.hpu_slot_state``."""
        return tuple(
            tuple(self.work_state[row][name] for name in self.row_names) for row in range(len(self.step_slots_host))
        )

    def state_of_slot(self, name: str, slot: int) -> torch.Tensor:
        """Request-pool row ``slot``'s own tensor for ``name``."""
        return self.row_state[name][int(slot)]

    def flush_rows(self, keep=None) -> None:
        """Write the last step's working rows back to their requests' own tensors (before the rows move, before a
        handover export or a reset reads them).  Stream-ordered after the step that wrote them.

        With ``keep`` (the coming step's pool rows by working row), a row whose request stays put is left live in
        its working row and not copied: a lone request decoding step after step moved every per-row tensor out and
        back in each step for nothing (~2.5 ms of a 15 ms step, SERVING_PERFORMANCE.md 471).  Its own tensors are
        then stale until a full flush, which every outside reader calls first.
        """
        count, slots = self._pending_rows, self._pending_slots
        from sglang.srt.hardware_backend.hpu import decode_pull as _dp

        if _dp.tracing():
            _dp.trace(
                f"flush_rows pending={count} slots={list(slots)} keep={keep} kept={self._kept} "
                f"dirty={sorted(self.dirty_slots)} step_slots={self.step_slots_host}"
            )
        self._pending_rows = 0
        self._kept = {}
        for row in range(count):
            slot = slots[row]
            if keep is not None and row < len(keep) and keep[row] == slot and slot not in self.dirty_slots:
                self._kept[row] = slot
                continue
            for name in self.row_names:
                self.row_state[name][slot].copy_(self.work_state[row][name])

    def load_rows(self, count: int) -> None:
        """Gather the step's requests' own tensors into the working rows, after any reset of a request that starts.
        A row kept live by ``flush_rows(keep=...)`` whose pool row was not written since is already there."""
        from sglang.srt.hardware_backend.hpu import decode_pull as _dp

        if _dp.tracing():
            _dp.trace(
                f"load_rows count={count} step_slots={self.step_slots_host} kept={self._kept} "
                f"dirty={sorted(self.dirty_slots)}"
            )
        for row in range(count):
            slot = self.step_slots_host[row]
            if self._kept.get(row) == slot and slot not in self.dirty_slots:
                continue
            for name in self.row_names:
                self.work_state[row][name].copy_(self.row_state[name][slot])
        self._kept = {}
        self.dirty_slots.clear()
        self._pending_rows = count
        self._pending_slots = list(self.step_slots_host[:count])

    def row_ids(self, start: int, stop: int, device) -> torch.Tensor:
        """``arange(start, stop)`` as int32, a slice of one cached device range.

        The prefill selection built a fresh device range per call - the full source per selection layer per chunk, up
        to 1M rows - ~2 s of summed TPC time per stage over a traced 150k prefill (SERVING_PERFORMANCE.md 451).
        """
        ids = getattr(self, "_row_ids", None)
        if ids is None or ids.numel() < stop or ids.device != torch.device(device):
            ids = torch.arange(max(stop, self.length), dtype=torch.int32, device=device)
            self._row_ids = ids
        return ids[start:stop]

    def visible_source_rows(self, ratio: int, source_rows: int) -> int:
        """The source rows a prefill chunk can see, rounded up to whole ``PREFILL_INDEX_ROWS`` tiles."""
        from sglang.srt.hardware_backend.hpu.dsv4.geometry import PREFILL_INDEX_ROWS

        if self.prefill_visible is None:
            raise ValueError("prefill_visible is set with the search bucket; a prefill ran without it")
        visible = self.prefill_visible // ratio
        return min(source_rows, -(-visible // PREFILL_INDEX_ROWS) * PREFILL_INDEX_ROWS)

    def begin_forward(self) -> None:
        """Drop the previous forward's decoded sources."""
        self.prefill_main = {}
        self.prefill_window = None
        self.prefill_keys = None

    def rotary_bucket(self, name: str, length: int) -> torch.Tensor:
        """Return a stable, bucket-sized RoPE buffer for the active prefix."""
        if length < 1 or length > self.length:
            raise ValueError(
                f"invalid RoPE bucket length {length} for maximum {self.length}"
            )
        key = (name, int(length))
        bucket = self._rotary_buckets.get(key)
        if bucket is None:
            if name.endswith("_native"):
                # The TPC RoPE kernel consumes [cos0..cos31, sin0..sin31]; the
                # reference table is adjacent-pair interleaved [cos0, sin0, ...].
                source = getattr(self, name.removesuffix("_native"))[:length]
                bucket = torch.cat((source[..., 0], source[..., 1]), -1).contiguous()
            elif length == self.length:
                # The whole table: the runtime indexer's bucket, and no second 256 MiB copy of it at 1M.
                bucket = getattr(self, name)
            else:
                bucket = getattr(self, name)[:length].clone()
            self._rotary_buckets[key] = bucket
        return bucket

    def table(self) -> torch.Tensor:
        """The current request's page table: its row of ``step_tables`` with slots, else the one-request table.

        Read in place: copying a row into ``block_table`` inside the step made a buffer the native runtime indexer
        reads also one the step writes, and the recipe launch failed on it ("update_patching_table",
        SERVING_PERFORMANCE.md 457).  The row is a Python integer at trace time, so the read is a static slice.
        """
        row = self.cursor["row"]
        if self.slotted and row is not None:
            return self.step_tables[row]
        return self.block_table

    def physical_rows(self, rows: torch.Tensor, ratio: int) -> torch.Tensor:
        """Map compressed rows to physical cache rows through the ring table.

        The table maps each logical page to its own physical page (``__init__``); page 0 is the null page.
        """
        width = PAGE_TOKENS // ratio
        if width & (width - 1):
            raise ValueError("V4.1 paged rows require a power-of-two page width")
        shift = width.bit_length() - 1
        blocks = self.table().index_select(
            0, torch.bitwise_right_shift(rows.flatten(), shift).long()
        ).reshape(rows.shape)
        return blocks * width + torch.bitwise_and(rows, width - 1)


# The mutable state buffers a capture may write, named exactly as 1Cat's
# ``stage_state_tensors`` names them (``deepseek_v41_replay.py:66-98``). Its
# set also carries PP/draft-only entries this tree has no counterpart for;
# only the shared ones are listed.
_MUTABLE_STATE_NAMES = frozenset(
    {
        "swa",
        "main",
        "decoded_swa",
        "decoded_main",
        "decoded_index_hot",
        "index",
        "indices",
        "candidate_pool",
        "kv_history",
        "score_history",
        "block_table",
    }
)


def stage_state_tensors(module) -> tuple[torch.Tensor, ...]:
    """The mutable state buffers of *module*, 1Cat's selection rule.

    1Cat filters ``named_buffers()`` by leaf name and skips ``draft.`` and
    ``.batch_state.`` entries; this does the same.
    """
    return tuple(
        value
        for name, value in module.named_buffers()
        if value is not None
        and not name.startswith("draft.")
        and ".batch_state." not in name
        and name.rsplit(".", 1)[-1] in _MUTABLE_STATE_NAMES
    )


#: Buffers whose empty value is -1 (no selection) rather than zero.
_UNSET_MINUS_ONE = frozenset({"indices", "candidate_pool", "index_candidates_unused"})


def request_state_tensors(shared, attentions) -> dict:
    """Every device tensor holding one request's attention state on this stage, by name: what ``reset_request_state``
    clears.

    The shared stage buffers (``stage_state_tensors``' rule, under their module names) and each layer's SWA ring and
    compressor history, which live on the orchestrators rather than as module buffers (``layer<id>.swa`` ...).  Keyed
    by name, not position: the orchestrators are bound in whatever order the process reached them, so a positional
    handover between two processes put one layer's ring into another's whenever the orders differed - outputs moved
    from the second decode step on (SERVING_PERFORMANCE.md 454).  Deduplicated by storage.
    """
    seen, out = set(), {}
    for name, value in shared.named_buffers():
        if (
            value is None
            or name.startswith("draft.")
            or ".batch_state." in name
            or name.rsplit(".", 1)[-1] not in _MUTABLE_STATE_NAMES
            or value.data_ptr() in seen
        ):
            continue
        seen.add(value.data_ptr())
        out[f"shared.{name}"] = value
    for attention in sorted(attentions, key=lambda attention: attention.layer):
        for leaf in ("swa", "kv_history", "score_history"):
            value = getattr(attention, leaf)
            if value is not None and value.data_ptr() not in seen:
                seen.add(value.data_ptr())
                out[f"layer{attention.layer}.{leaf}"] = value
    return out


#: Per-step scratch a decode step writes before it reads (the selection indices and the candidate pool): a handover
#: does not carry them.
_HANDOVER_SCRATCH = frozenset({"indices", "candidate_pool"})

#: Cache page an SGLang page maps to: SGLang page p is cache page p + 1, because cache page 0 is null.
#:
#: The compressor writes a token's half-built pair to a page-0 row (``attention._compress``: an even position's row
#: ``rows & (PAGE_TOKENS // ratio - 1)``) and the search never selects it, so page 0 must hold nobody's data.  One
#: request gets that for free: its ``block_table`` starts at 1.  With slots the caches are addressed by SGLang's own
#: pages, and SGLang's page 0 is a real page - the first 128 tokens of the pool, which its allocator hands out - so a
#: slot's compressed rows would be overwritten by every step's half-pair writes.  Shifting the step's page table (and
#: the handover, which places pages by SGLang's) by one keeps page 0 null (SERVING_PERFORMANCE.md 461).
CACHE_PAGE_OFFSET = 1


def _handover_rows(shared, name: str, visible: int) -> Optional[int]:
    """The leading rows of a compressed cache a request of ``visible`` positions uses, or None for a whole tensor.

    The caches are paged one to one (``block_table`` maps logical page p to physical page p + 1, page 0 is null),
    so the request's rows are pages 0 .. ceil(visible / PAGE_TOKENS); a decode step never reads past the visible rows.
    """
    parts = name.split(".")
    if len(parts) != 4 or parts[:2] != ["shared", "sources"] or parts[3] not in ("main", "index"):
        return None
    ratio = shared.sources[parts[2]].ratio
    pages = -(-visible // PAGE_TOKENS) + 1
    return pages * (PAGE_TOKENS // ratio)


def export_request_state(shared, attentions, visible: Optional[int] = None) -> dict:
    """The request's state as host tensors, by name.

    With ``visible`` (a prefill/decode handover) only what a decode step reads: the compressed caches' used pages and
    no per-step scratch - a few MiB for a short prompt instead of the whole 1M-context buffers (SERVING_PERFORMANCE.md
    455).  Without it every buffer whole (the in-process roundtrip and the debug dumps).
    """
    out = {}
    for name, value in request_state_tensors(shared, attentions).items():
        if visible is not None:
            if name.rsplit(".", 1)[-1] in _HANDOVER_SCRATCH:
                continue
            rows = _handover_rows(shared, name, visible)
            if rows is not None:
                value = value[: min(rows, value.shape[0])]
        out[name] = value.to("cpu")
    return out


def import_request_state(shared, attentions, saved: dict) -> None:
    """Write an exported state back into this stage's buffers in place, by name (the captured graphs keep addresses).

    A handover export leaves out the per-step scratch and carries the compressed caches' leading rows only; every other
    buffer must be there whole.
    """
    tensors = request_state_tensors(shared, attentions)
    required = {name for name in tensors if name.rsplit(".", 1)[-1] not in _HANDOVER_SCRATCH}
    if not required <= set(saved) or not set(saved) <= set(tensors):
        raise ValueError(
            "state handover layout differs: "
            f"missing {sorted(required - set(saved))[:4]}, unexpected {sorted(set(saved) - set(tensors))[:4]}"
        )
    for name, source in saved.items():
        destination = tensors[name]
        if (
            destination.dtype != source.dtype
            or destination.shape[1:] != source.shape[1:]
            or source.shape[0] > destination.shape[0]
            or (source.shape[0] < destination.shape[0] and _handover_rows(shared, name, 0) is None)
        ):
            raise ValueError(
                f"state handover tensor {name} differs: {tuple(source.shape)} {source.dtype} into "
                f"{tuple(destination.shape)} {destination.dtype}"
            )
        destination[: source.shape[0]].copy_(source)


#: Compressed rows a state fingerprint reads per cache: the leading rows of a request up to ``ratio * this`` tokens.
_FINGERPRINT_ROWS = 512


def state_fingerprint(shared, attentions, visible: int, row: int = 0) -> dict:
    """A digest per ``request_state_tensors`` name of the state one request has written, for a step-by-step diff.

    Read from what the step is about to use: the working row with slots, the one request's own buffers without.  Only
    the rows the request has written are hashed - a ring, a history or a decoded mirror is a fixed buffer and its
    untouched rows hold whatever the last request left there, which differs between two runs and says nothing - and a
    paged cache is gathered through the request's page table, so the same logical rows matter in either layout.  Two
    builds' files (slots on and off) are compared by name and step; the first differing digest is the tensor that
    drifts (``SGLANG_HPU_DSV4_DEBUG_STATE_FINGERPRINT``, SERVING_PERFORMANCE.md 462).
    """
    import hashlib

    def digest(tensor: torch.Tensor) -> str:
        raw = tensor.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha1(raw).hexdigest()[:16]

    def page_rows(live: torch.Tensor, table: list, width: int, rows: int) -> torch.Tensor:
        """The first ``rows`` logical rows of a paged cache, page by page as contiguous host copies.

        No gather on the device: the instrument's ``index_select`` recipes compiled per new shape and segfaulted the
        eager compiler (SERVING_PERFORMANCE.md 467); a contiguous slice to the host is a plain copy.
        """
        parts = []
        for page in table[: -(-rows // width)]:
            parts.append(live[page * width : (page + 1) * width].to("cpu"))
        return torch.cat(parts, 0)[:rows]

    device = shared.block_table.device
    out = {}
    cursor = shared.cursor
    cursor["row"] = row if shared.slotted else None
    try:
        for name, live in request_state_tensors(shared, attentions).items():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in _HANDOVER_SCRATCH:
                continue
            if leaf in ("main", "index"):
                ratio = shared.sources[name.split(".")[2]].ratio
                rows = min(_FINGERPRINT_ROWS, -(-visible // ratio))
                if rows <= 0:
                    continue
                width = PAGE_TOKENS // ratio
                table = shared.table().to("cpu").tolist()
                tensor = page_rows(live, table, width, rows)
            elif leaf == "block_table":
                tensor = shared.table()
            else:
                # The working row is what the step reads: the pool row is stale while the row is kept live (471).
                tensor = shared.work_state[row][name] if shared.slotted else live
                # The rows this request has written: a ring or history by position, a decoded mirror by compressed
                # row, the shared decoded-SWA mirror inside this stage's slice of each layer.
                if name == "shared.decoded_swa":
                    layers = tensor.shape[0] // DECODED_ROWS
                    written = min(visible, SWA_ROWS)
                    tensor = torch.cat(
                        [tensor[l * DECODED_ROWS : l * DECODED_ROWS + written].to("cpu") for l in range(layers)], 0
                    )
                elif leaf in ("swa", "kv_history", "score_history"):
                    tensor = tensor[: max(min(visible, tensor.shape[0]), 0)]
                    if leaf == "swa" and tensor.shape[0] > 128:
                        out[name + "[:128]"] = digest(tensor[:128])
                        out[name + "[128:]"] = digest(tensor[128:])
                elif leaf in ("decoded_main", "decoded_index_hot"):
                    ratio = shared.sources[name.split(".")[2]].ratio
                    tensor = tensor[: max(min(-(-visible // ratio), tensor.shape[0]), 0)]
                if tensor.numel() == 0:
                    continue
            out[name] = digest(tensor)
    finally:
        cursor["row"] = None
    return out


def export_request_slot(shared, attentions, slot: int, pages) -> dict:
    """Request-pool row ``slot``'s state as host tensors, in the layout ``export_request_state`` hands over.

    The compressed caches are gathered from the request's SGLang ``pages`` into logical page order behind a null
    page, so the receiving side places them by its own pages (``import_request_slot``); the block table is the
    logical identity that layout implies.  An SGLang page is ``CACHE_PAGE_OFFSET`` past the cache page it names.
    """
    shared.flush_rows()
    out = {}
    for name, working in request_state_tensors(shared, attentions).items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _HANDOVER_SCRATCH:
            continue
        if leaf == "block_table":
            out[name] = torch.arange(1, working.shape[0] + 1, dtype=working.dtype)
            continue
        if _handover_rows(shared, name, 0) is not None:
            width = PAGE_TOKENS // shared.sources[name.split(".")[2]].ratio
            rows = (
                (
                    torch.as_tensor(list(pages), dtype=torch.int64, device=working.device)
                    + CACHE_PAGE_OFFSET
                )[:, None]
                * width
                + torch.arange(width, device=working.device)
            ).flatten()
            null = torch.zeros((width, *working.shape[1:]), dtype=working.dtype)
            out[name] = torch.cat((null, working.index_select(0, rows).cpu()), 0)
            continue
        out[name] = shared.state_of_slot(name, slot).cpu()
    return out


def import_request_slot(shared, attentions, saved: dict, slot: int, pages) -> None:
    """Write a handover export into request-pool row ``slot``'s banks and the request's SGLang pages.

    The export's compressed caches are in logical page order (page 0 null, page p at p + 1); logical page p goes to
    this side's page ``pages[p]``, for the request's tokens p * PAGE_TOKENS onward - cache page
    ``pages[p] + CACHE_PAGE_OFFSET``, so page 0 stays null.
    """
    shared.flush_rows()
    tensors = request_state_tensors(shared, attentions)
    required = {
        name for name in tensors if name.rsplit(".", 1)[-1] not in _HANDOVER_SCRATCH | {"block_table"}
    }
    if not required <= set(saved) or not set(saved) <= set(tensors):
        raise ValueError(
            "state handover layout differs: "
            f"missing {sorted(required - set(saved))[:4]}, unexpected {sorted(set(saved) - set(tensors))[:4]}"
        )
    for name in sorted(required):
        source, working = saved[name], tensors[name]
        if source.dtype != working.dtype or source.shape[1:] != working.shape[1:]:
            raise ValueError(f"state handover tensor {name} differs: {tuple(source.shape)} {source.dtype}")
        if _handover_rows(shared, name, 0) is not None:
            width = PAGE_TOKENS // shared.sources[name.split(".")[2]].ratio
            used = source.shape[0] // width - 1
            if used > len(pages):
                raise ValueError(f"state handover {name} has {used} pages for a request holding {len(pages)}")
            rows = (
                (torch.as_tensor(list(pages[:used]), dtype=torch.int64) + CACHE_PAGE_OFFSET)[:, None] * width
                + torch.arange(width)
            ).flatten()
            working.index_copy_(0, rows.to(working.device), source[width : (used + 1) * width].to(working.device))
            continue
        if source.shape != working.shape:
            raise ValueError(f"state handover tensor {name} is {tuple(source.shape)}, the state holds {tuple(working.shape)}")
        shared.state_of_slot(name, slot).copy_(source)


def reset_request_slot(shared, attentions, slot: int) -> None:
    """Zero request-pool row ``slot``'s banked state, for a request that starts at position 0.

    The compressed caches are SGLang's pages and are not cleared: decode reads no row past a request's visible prefix.
    """
    shared.dirty_slots.add(slot)
    for name in shared.row_state:
        shared.state_of_slot(name, slot).zero_()
    # Clearing the completion tokens here (the previous request's last writes' tokens) crashes the device at the next
    # decode step, so the stale-token hypothesis needs a different fix: key the completions by the request's
    # generation instead of clearing them (SERVING_PERFORMANCE.md 466).


def reset_request_state(shared, attentions) -> None:
    """Return a stage's single-request state to its initial value, for a request that starts at position 0.

    The C1 state is position-indexed and belongs to one request: the SWA and compressor rings, the compressed caches'
    page ring, the decoded mirrors and the selections.  Nothing cleared it between requests, so a request read rows
    the previous one left - a result that depended on what ran before it (SERVING_PERFORMANCE.md 421).  1Cat clears
    the same buffers when a request acquires its slot (``BatchState.acquire`` -> ``clear_slot``,
    ``_restore_decoded``).  The block table is fixed and stays.
    """
    for name, value in shared.named_buffers():
        leaf = name.rsplit(".", 1)[-1]
        # Only the request state: the stage also holds constant tables, and the block table is fixed.
        if value is None or leaf == "block_table" or leaf not in _MUTABLE_STATE_NAMES | _UNSET_MINUS_ONE:
            continue
        if leaf in _UNSET_MINUS_ONE:
            value.fill_(-1)
        else:
            value.zero_()
    for attention in attentions:
        for value in (attention.swa, attention.kv_history, attention.score_history):
            if value is not None:
                value.zero_()


class StateSnapshot:
    """Clone the mutable state, then put it back - 1Cat's ``_Snapshot``.

    The restore is what 1Cat documents it for: a capture runs the model for
    real, so whatever it writes into persistent state has to be undone. The
    *clone* matters for a second reason on this frontend - it materialises
    each buffer outside the traced region, so an in-place write into a view of
    one (``candidate_pool[target].copy_()``) has a destination that already
    carries data. See STEP_LATENCY_NOTES.md 6.376.
    """

    def __init__(self, tensors):
        self.tensors = tuple(tensors)
        self.saved = tuple(value.clone() for value in self.tensors)
        self.bytes = sum(v.numel() * v.element_size() for v in self.saved)

    def restore(self) -> None:
        for destination, source in zip(self.tensors, self.saved):
            destination.copy_(source)
