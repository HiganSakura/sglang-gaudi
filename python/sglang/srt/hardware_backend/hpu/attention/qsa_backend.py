"""Qwen sparse attention (QSA) on Gaudi for Qwen4's full-attention layers.

``QwenSparseAttnBackend`` plans a forward (the indexer metadata, the logical-to-physical slot map); its attention
kernels are CUDA ones. Here a query row gathers the K/V of its selected tokens (``indexer_budget`` plus the open
compression group, a fixed width) and attends over them with a masked softmax, so the cost of a row does not grow
with the context.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch

from sglang.srt.hardware_backend.hpu.attention.paged_backend import _kv_scales, _write_kv
from sglang.srt.hardware_backend.hpu.regional_compile import compiles
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

# Request-table widths a decode step is planned at, below the full one (the context length). The indexer scores every
# compressed block of the table, so a step costs by its table, not by its longest request: one Qwen4-35B-A3B stream
# took 15.2 ms a step at a 32K table, 16.9 ms at 256K and 22.0 ms at 1M. A step takes the narrowest width that holds
# its longest request; each width is its own decode program (``Qwen4ExpModel._replay_decode``).
DECODE_WIDTHS = (32768, 262144)

# Query rows gathered at a time; bounds the gathered K/V ([rows, selected, KV heads, dim], 0.5 GiB each for Qwen4-35B
# in BF16). Compiled at 128 / 256 / 512 rows a block it ran 13.1 / 13.0 / 13.1 ms for 2048 rows (2051 selected).
_ROW_BLOCK = 256
_MASKED = -1e30

# Prefill attention of a request whose context is at most this long runs dense (FusedSDPA over the request's K/V in
# position order, the selection as an additive mask) instead of gathering each row's selected K/V: 2048 query rows,
# 2048 selected a row, one Gaudi2 (devtools/hpu/README.md, Qwen4 prefill): the gather 13.0 ms compiled (40.7 eager)
# whatever the context; dense with a mask 2.3 / 9.8 ms at 8K / 32K keys, 0.5 ms causal at 2K. A context the
# selection covers whole (``HPUQwenSparseAttnBackend.selects_all``) needs no mask from the indexer at all.
DENSE_MAX_CONTEXT = 16384
# Key lengths of the dense form: the request's context padded to the next of these (masked past its end).
_DENSE_KEY_BUCKETS = (2048, 4096, 8192, 16384)


def sparse_attend(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    *,
    kv_heads: int,
    scaling: float,
    v_scale: float = 1.0,
    row_block: int = _ROW_BLOCK,
) -> torch.Tensor:
    """``q`` [R, H, D] over the cache rows ``token_slots`` [R, W] (-1: no token) -> [R, H * Dv].

    Query head h reads KV head h // (H / KV heads); a row without any token is zero. An FP8 cache is read back in
    ``q``'s dtype: the caller folds the K scale into ``scaling`` and passes the V scale."""
    rows, heads, dim = q.shape
    width = token_slots.shape[1]
    group = heads // kv_heads
    outputs = []
    for first in range(0, rows, row_block):
        slots = token_slots[first : first + row_block]
        count = slots.shape[0]
        valid = slots >= 0
        index = slots.clamp_min(0).reshape(-1).long()
        keys = k_cache.index_select(0, index).to(q.dtype).view(count, width, kv_heads, dim).transpose(1, 2)
        values = v_cache.index_select(0, index).to(q.dtype).view(count, width, kv_heads, -1).transpose(1, 2)
        grouped = q[first : first + row_block].reshape(count, kv_heads, group, dim)
        scores = torch.matmul(grouped, keys.transpose(-1, -2)).float() * scaling
        scores = scores.masked_fill(~valid[:, None, None, :], _MASKED)
        # A fully masked row is a uniform softmax over masked keys: zero it instead.
        probs = torch.softmax(scores, dim=-1) * valid.any(-1)[:, None, None, None]
        attended = torch.matmul(probs.to(values.dtype), values).float() * v_scale
        outputs.append(attended.to(q.dtype).reshape(count, -1))
    if not outputs:
        return q.new_zeros((0, heads * v_cache.shape[-1]))
    return torch.cat(outputs)


def _compiled(fn):
    from sglang.srt.hardware_backend.hpu.regional_compile import compiles
    from sglang.srt.utils import is_hpu

    if is_hpu() and compiles():
        return torch.compile(fn, backend="hpu_backend", dynamic=False)
    return fn


def decode_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    slots: torch.Tensor,
    *,
    heads: int,
    kv_heads: int,
    scaling: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """One decode token a request, tensors only: write its K/V at ``loc``, then attend over the cache rows ``slots``
    [B, W] (-1 for none) of its selected tokens (the indexer's ``decode_step``)."""
    _write_kv(k, v, k_cache, v_cache, loc, kv_heads=kv_heads, k_scale=k_scale, v_scale=v_scale)
    return sparse_attend(
        q.reshape(q.shape[0], heads, -1), k_cache, v_cache, slots,
        kv_heads=kv_heads, scaling=scaling * k_scale, v_scale=v_scale,
    )


def _dense_prefill(q, k_cache, v_cache, key_slots, positions, length, selected, *, scaling: float, v_scale: float):
    """One request's prefill rows over its first ``key_slots.shape[0]`` positions (cache rows ``key_slots``, padded
    past ``length``), dense: q [R, H, D]; positions [R] each row's position; ``selected`` [R, W] the logical positions
    a row attends (-1: none), or None for every position up to the row's own. Returns [R, H * Dv]."""
    from habana_frameworks.torch.hpex.kernels import FusedSDPA

    rows, heads, dim = q.shape
    keys = key_slots.shape[0]
    kv_heads = k_cache.shape[1]
    columns = torch.arange(keys, device=q.device)
    # Past the request's end the table holds whatever it held: read row 0 there (masked).
    key_slots = torch.where(columns < length, key_slots, 0)
    k = k_cache.index_select(0, key_slots).to(q.dtype).view(keys, kv_heads, dim).transpose(0, 1).unsqueeze(0)
    v = v_cache.index_select(0, key_slots).to(q.dtype).view(keys, kv_heads, -1).transpose(0, 1).unsqueeze(0)
    if selected is None:
        allowed = columns.unsqueeze(0) <= positions.unsqueeze(1)
    else:
        allowed = torch.zeros(rows, keys + 1, dtype=torch.bool, device=q.device)
        # -1 entries land in the extra column, dropped.
        index = torch.where(selected >= 0, selected, keys).long()
        allowed = allowed.scatter(1, index, True)[:, :keys]
    allowed = allowed & (columns < length).unsqueeze(0)
    # A row with nothing to attend (a padding row) reads column 0 and is zeroed after.
    empty = ~allowed.any(1)
    allowed[:, 0] |= empty
    mask = torch.where(allowed, 0.0, _MASKED).to(q.dtype).view(1, 1, rows, keys)
    out = FusedSDPA.apply(q.transpose(0, 1).unsqueeze(0), k, v, mask, 0.0, False, scaling, "fast", True)
    out = out[0].transpose(0, 1).float() * v_scale
    out = torch.where(empty.view(rows, 1, 1), 0.0, out)
    return out.to(q.dtype).reshape(rows, -1)


class PrefillSelection(msgspec.Struct, frozen=True):
    """What a prefill's attention selects each request's tokens from (``Qwen4ExpAttentionDecoderLayer.
    _forward_hpu_prefill``): the indexer's queries of the forward's rows, padded to their bucket, and the layer's
    compressed keys (written for this forward's completed groups already)."""

    index_q: torch.Tensor  # [rows, index heads, index dim]
    compressed_keys: torch.Tensor  # [compressed slots, 1, index dim]
    block_topk: int


# Compressed keys of a request's scores, padded to the next power of two from this.
_MIN_SCORE_KEYS = 1024
# Bytes of the [rows, heads, keys] F32 product a selection block may hold.
_SCORE_BYTES = 1 << 29


def _select_prefill(index_q, compressed_keys, table, groups, positions, slot_table, *, keys: int, block_topk: int):
    """Rows of one request: each row's top ``block_topk`` complete groups by indexer score (sum over heads of
    relu(q . k), as ``torch_qsa_mqa_prefill`` up to its positive scale) and the open group's tokens, through the
    decode selection kernels (``hpu.qsa_select``): [R, 4 * block_topk + 3] int32 entries of ``slot_table`` [1, T]
    (the request's cache rows, or the identity for logical positions), -1 for none. ``table`` [width] is the request's
    position -> cache row map, ``groups`` its complete groups, ``positions`` [R] each row's position (a row of
    position p sees the p // 4 + 1 ... groups below p + 1)."""
    columns = torch.arange(keys, device=index_q.device)
    first_slots = table.index_select(0, (columns * 4).clamp_max(table.shape[0] - 1)).long()
    # Past the request's complete groups: the inert compressed slot 0 (never read: a row's length bounds it).
    key_slots = torch.where(columns < groups, first_slots // 4, 0)
    k = compressed_keys.index_select(0, key_slots)[:, 0].float()  # [keys, dim]
    rows, heads, dim = index_q.shape
    scores = torch.relu(torch.matmul(index_q.float().reshape(rows * heads, dim), k.t()))
    scores = scores.view(rows, heads, keys).sum(1)
    lengths = torch.minimum(torch.div(positions + 1, 4, rounding_mode="floor"), groups).to(torch.int32)
    positions = positions.to(torch.int32)
    meta = torch.ops.custom_op.flashinfer_gaudi_qsa_select_threshold(scores, lengths, block_topk)
    return torch.ops.custom_op.flashinfer_gaudi_qsa_select_emit(
        scores, lengths, positions, positions + 1, meta, slot_table, block_topk
    )


_COMPILED: dict = {}


def _compiled_fn(fn):
    """``fn`` compiled with static shapes (``regional_compile.compile_static``), once a process."""
    from sglang.srt.hardware_backend.hpu.regional_compile import compile_static

    compiled = _COMPILED.get(fn.__name__)
    if compiled is None:
        compiled = _COMPILED[fn.__name__] = compile_static(fn)
    return compiled


def _compiled_dense():
    return _compiled_fn(_dense_prefill)


def _compiled_sparse():
    return _compiled_fn(sparse_attend)


def _compiled_select():
    return _compiled_fn(_select_prefill)


def _select_keys(groups: int) -> int:
    """The compressed keys a request of ``groups`` complete groups is scored against: a power of two."""
    return max(_MIN_SCORE_KEYS, 1 << max(groups - 1, 0).bit_length())


def _select_blocks(rows: int, keys: int, heads: int) -> list[int]:
    """The row blocks ``rows`` (padded) query rows are selected in: powers of two whose [block, heads, keys] F32
    scores fit ``_SCORE_BYTES``, the last one what remains."""
    block = max(1, min(rows, _SCORE_BYTES // (keys * heads * 4)))
    block = 1 << (block.bit_length() - 1)
    return [min(block, rows - first) for first in range(0, rows, block)]


_IDENTITY: dict = {}


def _identity_table(device) -> torch.Tensor:
    """[1, DENSE_MAX_CONTEXT] int32 positions: the selection's entries as logical positions, for the dense mask."""
    table = _IDENTITY.get(device)
    if table is None:
        table = _IDENTITY[device] = torch.arange(DENSE_MAX_CONTEXT, dtype=torch.int32, device=device).view(1, -1)
    return table


def _dense_key_rows(length: int) -> int:
    for keys in _DENSE_KEY_BUCKETS:
        if length <= keys:
            return keys
    raise ValueError(f"a dense QSA prefill takes at most {_DENSE_KEY_BUCKETS[-1]} keys, not {length}")


class DecodePlan(msgspec.Struct, frozen=True):
    """A decode step's QSA metadata, in the order :meth:`HPUQwenSparseAttnBackend.plan_decode` returns it: tensors
    of fixed shape for a batch size (the request table at its full width), shared by every attention layer."""

    logical_positions: torch.Tensor  # [B] int32, each request's last position
    sequence_lengths: torch.Tensor  # [B] int32
    ring_slots: torch.Tensor  # [B] pending-ring slot of each request's token
    write_locs: torch.Tensor  # [B] int32 compressed slot of the group a row completes, else the inert slot 0
    group_ring_locs: torch.Tensor  # [B, ratio] pending-ring slots of that group's members, oldest first
    page_table: torch.Tensor  # [B, pages] int32 full-KV page ids of each request
    compressed_lengths: torch.Tensor  # [B] int32 complete groups of each request
    token_slot_table: torch.Tensor  # [B, width] int32 cache row of each request position


class HPUQwenSparseAttnBackend(QwenSparseAttnBackend):
    """QSA with the attention itself in plain tensor ops. Prefill is planned by the base class; a decode step by
    :meth:`plan_decode`, a graph the model's step calls (``Qwen4ExpAttentionDecoderLayer.hpu_decode_step``)."""

    # The step's request table is cut to a width chosen from the host lengths (decode_width).
    needs_cpu_seq_lens = True

    def __init__(self, runner=None) -> None:
        super().__init__(runner)
        self.plan_decode = _compiled(self._plan_decode)
        self.decode_lengths = None
        full = int(self.req_to_token.shape[1])
        self.decode_widths = tuple(sorted({width for width in DECODE_WIDTHS if width < full} | {full}))

    def decode_width(self, longest: int) -> int:
        """The request-table width a decode step whose longest request has ``longest`` tokens is planned at."""
        for width in self.decode_widths:
            if longest <= width:
                return width
        raise ValueError(f"a request of {longest} tokens is past the request table ({self.decode_widths[-1]})")

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_decode() and forward_batch.seq_lens.numel() > 0:
            # Planned inside the step (plan_decode); here only what the host must refuse, and the step's lengths: an
            # MTP draft step's batch (``QwenSparseMultiStepDraftBackend``) carries lengths the draft runner's
            # forward batch does not, so the model reads them here (``decode_lengths``).
            self.forward_metadata = None
            if self._mtp_shared_sparse_indices is not None:
                raise NotImplementedError("HPU QSA decode does not reuse MTP sparse indices")
            if forward_batch.seq_lens_cpu is None:
                raise ValueError("HPU QSA decode bounds its request table by seq_lens_cpu")
            self.decode_width(int(forward_batch.seq_lens_cpu.max()))
            self.decode_lengths = (forward_batch.seq_lens, forward_batch.seq_lens_cpu)
            return
        self.decode_lengths = None
        if compiles() and self._is_speculative_paged_mode(forward_batch.forward_mode):
            # A target verify or draft extend is the model's program over decode rows (plan_decode with
            # rows_per_request); nothing to plan here.
            self.forward_metadata = None
            if forward_batch.seq_lens_cpu is None:
                raise ValueError("HPU QSA speculative rows bound their request table by seq_lens_cpu")
            return
        super().init_forward_metadata(forward_batch)

    def _plan_decode(
        self, seq_lens: torch.Tensor, req_pool_indices: torch.Tensor, width: int, rows_per_request: int = 1,
        shift: int = 0,
    ) -> tuple:
        """:class:`DecodePlan`'s fields for the requests' lengths (this step's token included), the request table cut
        to ``width`` (:meth:`decode_width`); tensors only, one graph a width. A speculative chain plans
        ``rows_per_request`` rows a request (request-major), row j of request b a decode row of length
        ``seq_lens[b] + shift + j``."""
        if rows_per_request > 1 or shift:
            steps = torch.arange(rows_per_request, device=seq_lens.device)
            seq_lens = (seq_lens.long().view(-1, 1) + shift + steps).flatten()
            req_pool_indices = req_pool_indices.view(-1, 1).expand(-1, rows_per_request).flatten()
        pool = self.token_to_kv_pool
        ratio = pool.qsa_compress_ratio
        sequence_lengths = seq_lens.to(torch.int32)
        token_slot_table = self.req_to_token[:, :width].index_select(0, req_pool_indices.long()).to(torch.int32)
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        # A row compresses exactly the group its length completes, from the request's pending ring.
        write_locs, group_positions, group_rows, _ = self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=end_blocks - (lengths % ratio == 0).long(),
            end_blocks=end_blocks,
            capacity=int(lengths.shape[0]),
            compress_ratio=ratio,
        )
        logical_positions = sequence_lengths - 1
        page_table, compressed_lengths = compressed_decode_view(
            compressed_page_size=pool.qsa_compressed_page_size,
            compress_ratio=ratio,
            sequence_lengths=sequence_lengths,
            token_slot_table=token_slot_table,
        )
        ring_slots = build_pending_ring_slots(
            token_to_batch_idx=torch.arange(lengths.shape[0], device=lengths.device),
            req_pool_indices=req_pool_indices,
            sequence_lengths=sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=ratio,
            is_extend=False,
        )
        group_ring_locs = build_group_ring_slots(
            req_pool_indices=req_pool_indices,
            group_end_positions=group_positions.long(),
            sequence_ids=group_rows.long(),
            compress_ratio=ratio,
        )
        return (
            logical_positions, sequence_lengths, ring_slots, write_locs, group_ring_locs, page_table,
            compressed_lengths, token_slot_table,
        )

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices: Optional[torch.Tensor] = None, **kwargs
    ):
        return self._attend(q, k, v, layer, forward_batch, save_kv_cache, topk_indices)

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices: Optional[torch.Tensor] = None, **kwargs
    ):
        raise NotImplementedError("HPU QSA decode is the model's compiled step over DecodePlan (decode_attend)")

    def selects_all(self, forward_batch) -> bool:
        """Every query row of this prefill selects every earlier token of its request (each request at most
        ``block_topk * ratio + ratio - 1`` tokens: the indexer keeps min(block_topk, visible) whole blocks plus the
        open group), so its attention is causal and the indexer's selection is not needed."""
        pool = self.token_to_kv_pool
        whole = pool.qsa_block_topk * pool.qsa_compress_ratio + pool.qsa_compress_ratio - 1
        return forward_batch.seq_lens_cpu is not None and int(forward_batch.seq_lens_cpu.max()) <= whole

    def _attend_prefill(self, q, layer, forward_batch, selection: Optional[PrefillSelection]) -> torch.Tensor:
        """A prefill's attention a request at a time: dense (FusedSDPA, the selection as a mask) up to
        ``DENSE_MAX_CONTEXT``, a gather of each row's selected K/V past it. ``selection`` None: every row selects every
        earlier token (``selects_all``). Query rows padded to a bucket (``prefill_buckets``), keys to
        ``_DENSE_KEY_BUCKETS`` / powers of two, so the graphs come from a fixed set (``prefill_warm``)."""
        from sglang.srt.hardware_backend.hpu.prefill_buckets import bucket_rows, pad_rows

        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        scales = _kv_scales(layer)
        scaling = layer.scaling * scales["k_scale"]
        heads, dim = layer.tp_q_head_num, layer.qk_head_dim
        q = q.reshape(-1, heads, dim)
        tables = self.req_to_token.index_select(0, forward_batch.req_pool_indices.long())
        outputs = []
        first = 0
        lengths = forward_batch.seq_lens_cpu.tolist()
        for request, (rows, length) in enumerate(zip(forward_batch.extend_seq_lens_cpu, lengths)):
            rows, length = int(rows), int(length)
            if rows == 0:
                continue
            padded = bucket_rows(rows)
            q_rows = pad_rows(q[first : first + rows], padded)
            positions = torch.arange(length - rows, length - rows + padded, device=q.device)
            table = tables[request]
            dense = selection is None or length <= DENSE_MAX_CONTEXT
            selected = None
            if selection is not None:
                # Logical positions for the dense mask, cache rows for the gather.
                slot_table = _identity_table(q.device) if dense else table.view(1, -1)
                selected = self._select_rows(selection, first, rows, padded, table, length, positions, slot_table)
            if dense:
                keys = _dense_key_rows(length)
                out = _compiled_dense()(
                    q_rows, k_cache, v_cache, pad_rows(table[:keys], keys).long(), positions,
                    torch.tensor(length, device=q.device), selected, scaling=scaling, v_scale=scales["v_scale"],
                )
            else:
                padded_blocks = -(-padded // _ROW_BLOCK) * _ROW_BLOCK
                q_rows, selected = pad_rows(q_rows, padded_blocks), pad_rows(selected + 1, padded_blocks) - 1
                out = torch.cat([
                    _compiled_sparse()(
                        q_rows[r : r + _ROW_BLOCK], k_cache, v_cache, selected[r : r + _ROW_BLOCK],
                        kv_heads=layer.tp_k_head_num, scaling=scaling, v_scale=scales["v_scale"],
                    )
                    for r in range(0, padded_blocks, _ROW_BLOCK)
                ])
            outputs.append(out[:rows])
            first += rows
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]

    def _select_rows(self, selection, first, rows, padded, table, length, positions, slot_table) -> torch.Tensor:
        """One request's rows' selection (``_select_prefill``) in the row blocks of ``_select_blocks``:
        [padded, 4 * block_topk + 3] int32 entries of ``slot_table``."""
        from sglang.srt.hardware_backend.hpu.prefill_buckets import pad_rows

        groups = length // 4
        keys = _select_keys(groups)
        index_q = pad_rows(selection.index_q[first : first + rows], padded)
        groups_t = torch.tensor(groups, device=index_q.device)
        out, start = [], 0
        for block in _select_blocks(padded, keys, index_q.shape[1]):
            out.append(_compiled_select()(
                index_q[start : start + block], selection.compressed_keys, table, groups_t,
                positions[start : start + block], slot_table, keys=keys, block_topk=selection.block_topk,
            ))
            start += block
        return torch.cat(out) if len(out) > 1 else out[0]

    def _attend(self, q, k, v, layer, forward_batch, save_kv_cache, topk_indices) -> torch.Tensor:
        # Speculative rows (target verify, draft extend) are planned decode-like by the base class: a row per token
        # with its own length and request, which _logical_to_physical maps like any other.
        if layer.is_cross_attention or not save_kv_cache:
            raise NotImplementedError("HPU QSA writes the step's K/V; cross attention is not supported")
        k_cache = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_cache = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        scales = _kv_scales(layer)
        _write_kv(k, v, k_cache, v_cache, forward_batch.out_cache_loc, kv_heads=layer.tp_k_head_num, **scales)
        # The Gaudi Qwen4 prefill (``Qwen4ExpAttentionDecoderLayer._forward_hpu_prefill``) hands over what to select
        # from, or nothing when every row selects every earlier token; the generic indexer's logical top-k (a
        # tensor) takes the gather below.
        if isinstance(topk_indices, PrefillSelection) or (
            topk_indices is None and forward_batch.forward_mode.is_extend() and self.selects_all(forward_batch)
        ):
            output = self._attend_prefill(q, layer, forward_batch, topk_indices)
            return self._pad_extend_output(output, q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).shape[0])
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        rows = topk_indices.shape[0]
        if rows > q.shape[0]:
            raise ValueError(f"QSA top-k rows exceed query rows: topk={rows}, query={q.shape[0]}")
        slots = self._logical_to_physical(topk_indices, self._resolve_metadata(forward_batch))
        output = sparse_attend(
            # DP attention pads q past the indexer's rows; the padding rows come back zero.
            q[:rows], k_cache, v_cache, slots,
            kv_heads=layer.tp_k_head_num, scaling=layer.scaling * scales["k_scale"], v_scale=scales["v_scale"],
        )
        return self._pad_extend_output(output, q.shape[0])
