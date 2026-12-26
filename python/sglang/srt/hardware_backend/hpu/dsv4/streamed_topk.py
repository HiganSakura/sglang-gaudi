"""Streamed top-k selection and its audit counters.

Ported from 1Cat-vLLM-Gaudi ``vllm_gaudi/ops/deepseek_v41_prefill_index_scores.py``:
``prefill_full_selection_step`` (40 lines), ``_record_query_partition`` and
``prefill_index_stats``.  See ``docs/docs/hardware-platforms/gaudi-dsv4/PORT_1CAT.md``.

The other seven functions in that module look standalone by call graph and are not:
``full_prefill_index_selection`` reaches into their ``PagedCSA2Attention`` for
``_merge_topk``/``_scores``/``_stream_topk``, ``shared_reindex`` calls the coupled
``shared_index_scores``, and both TP partitions call those two.  A call-graph sweep that
only follows edges inside the file will call all of them standalone. **The test has to be
whether the callees are portable, not whether the callee is in the same file.**

**`prefill_full_selection_step` is the exception and the interesting one.** It merges a
source tile into the running top-k *without* replacing streamed selection with a global
top-k, and the docstring says why: **the cutoff ties can differ.** `topk(..., sorted=False)`
is used deliberately — sorting would be a different tie order — and the candidate blocks
are folded with `amax` over groups of eight, with the row immediately at the ratio boundary
masked to `+inf` so it cannot be published as a candidate. The final merge over the block
scores is capped at 2048, which is the published-block capacity the caller allocates.

`_record_query_partition` and `prefill_index_stats` are counters over module state; they are
ported because the TP partition accounting is the only way to see whether the partition
actually balanced, and the counters are cheap.
"""

from __future__ import annotations

import torch

# Per-kind query-partition accounting: calls, total input queries, the local share, and
# the bytes actually exchanged.
_index_tp_audit: dict[str, int] = {
    "full_calls": 0,
    "reindex_calls": 0,
    "input_queries": 0,
    "local_queries": 0,
    "outgoing_choice_bytes": 0,
}

_BEST_WIDTH = 512
_BLOCK_WIDTH = 2048
_CANDIDATE_GROUP = 8


def prefill_index_stats() -> dict:
    """A copy of the partition counters, so a caller cannot mutate them."""
    return dict(_index_tp_audit)


def record_query_partition(kind, tokens, local_tokens, packet) -> None:
    """Count one TP query partition and the size of what it exchanged."""
    _index_tp_audit[kind + "_calls"] += 1
    _index_tp_audit["input_queries"] += tokens
    _index_tp_audit["local_queries"] += local_tokens
    _index_tp_audit["outgoing_choice_bytes"] += packet.numel() * packet.element_size()


def prefill_full_selection_step(
    scores,
    rows,
    positions,
    best_scores,
    best_rows,
    block_scores,
    block_rows,
    ratio,
    publish_candidates,
):
    """Reuse one selection region while preserving the existing top-k order.

    Source tiles remain in increasing logical order.  This does not replace streamed
    selection with a global top-k, **whose cutoff ties can differ.**
    """

    def merge(previous_scores, previous_rows, values, ids, width):
        values, offsets = values.topk(
            min(width, values.shape[-1]), dim=-1, sorted=False
        )
        selected = ids.expand(scores.shape[0], -1).gather(1, offsets)
        if previous_scores is not None:
            values = torch.cat((previous_scores, values), -1)
            selected = torch.cat((previous_rows, selected), -1)
            values, offsets = values.topk(
                min(width, values.shape[-1]), dim=-1, sorted=False
            )
            selected = selected.gather(1, offsets)
        return values, selected

    best_scores, best_rows = merge(
        best_scores, best_rows, scores, rows, _BEST_WIDTH
    )
    if publish_candidates:
        remainder = scores.shape[-1] % _CANDIDATE_GROUP
        if remainder:
            scores = torch.nn.functional.pad(
                scores, (0, _CANDIDATE_GROUP - remainder), value=-torch.inf
            )
        grouped = scores.reshape(scores.shape[0], -1, _CANDIDATE_GROUP).amax(-1)
        ids = rows[::_CANDIDATE_GROUP] // _CANDIDATE_GROUP
        count = ((positions + 1) // ratio).unsqueeze(-1)
        # The row exactly at the ratio boundary cannot be published as a candidate.
        grouped = grouped.masked_fill(
            ids == ((count - 1) // _CANDIDATE_GROUP), torch.inf
        )
        block_scores, block_rows = merge(
            block_scores, block_rows, grouped, ids, _BLOCK_WIDTH
        )
    return best_scores, best_rows, block_scores, block_rows
