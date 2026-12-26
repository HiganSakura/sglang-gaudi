"""Qwen sparse attention on Gaudi (``hardware_backend.hpu.attention.qsa_backend``) against the reference backend.

Two requests longer than the indexer budget are prefilled in two chunks and then decoded, so top-k selection, the
compressed-key cache, the pending-group ring and the prefix all take part. Decode on the Gaudi side is the
tensor-only step the model compiles (``QSAIndexer.decode_step``, ``qsa_backend.decode_attend``) over the backend's
``DecodePlan`` (``_plan_decode``), whose request table is cut to a fixed width (``decode_width``: here the narrower of two
that holds the batch's longest request), not to the longest request itself. Each forward is checked three ways: the
Gaudi backend against ``QwenSparseAttnBackend``'s reference path on its own copy of the pools, the indexer's selection
against index scores recomputed from the whole sequence, and the attention against a softmax over the selection.
Set ``SGLANG_TEST_DEVICE=hpu`` to run on a Gaudi card.
"""

from __future__ import annotations

import math
import os
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.hpu.attention import qsa_backend
from sglang.srt.layers.attention.qsa.kernel import (
    expand_packed_qsa_block_indices,
    qsa_fast_topk,
    qsa_sparse_attention_reference,
    torch_expand_qsa_block_indices,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, stage="base-a", runner_config="cpu")

# MRotaryEmbedding reads the exec config bag for its 2-D positions.
from sglang.srt.runtime_context import publish  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

publish(ServerArgs(model_path="dummy"), role="test")

DEVICE = os.environ.get("SGLANG_TEST_DEVICE", "cpu")
if DEVICE == "hpu":
    import habana_frameworks.torch  # noqa: F401

HIDDEN, HEADS, KV_HEADS, DIM = 32, 4, 2, 16
INDEX_HEADS, INDEX_DIM, ROTARY_DIM = 2, 16, 8
# The indexer only accepts 512 or 2048 blocks a row, so selection needs more than 2048 tokens of context.
BUDGET, RATIO, PAGE = 2048, 4, 64
BLOCK_TOPK = BUDGET // RATIO
LENGTHS = (2600, 2300)
CHUNK = (1536, 1280)
DECODE_STEPS = 5
LAYER_ID = 3


def _rope() -> RotaryEmbedding:
    """The attention layer's embedding the indexer reads: plain 1-D RoPE over the test's positions."""
    return RotaryEmbedding(
        head_size=INDEX_DIM, rotary_dim=ROTARY_DIM, max_position_embeddings=4096, base=10000, is_neox_style=True,
        dtype=torch.float32,
    )


class _Pool:
    """The buffers of ``QSATokenToKVPool`` with its addressing: compressed slot = full slot // ratio, and a
    pending ring of ``ratio`` index keys a request."""

    qsa_index_kv_heads = 1
    qsa_index_head_dim = INDEX_DIM
    qsa_compress_ratio = RATIO
    qsa_token_topk = BUDGET
    qsa_block_topk = BLOCK_TOPK
    qsa_compressed_page_size = PAGE // RATIO
    index_state_dtype = torch.float32

    def __init__(self, slots: int, requests: int, device: str):
        self.k = torch.zeros(slots, KV_HEADS, DIM, device=device)
        self.v = torch.zeros(slots, KV_HEADS, DIM, device=device)
        self.key_state = torch.zeros(requests * RATIO, 1, INDEX_DIM, device=device)
        self.qsa_rope_position_buffer = torch.zeros(requests * RATIO, 3, dtype=torch.int64, device=device)
        self.compressed = torch.zeros(slots // RATIO, 1, INDEX_DIM, device=device)

    def get_key_buffer(self, layer_id):
        return self.k

    def get_value_buffer(self, layer_id):
        return self.v

    def set_kv_buffer(self, layer, loc, k, v):
        self.k[loc.long()] = k.view(-1, KV_HEADS, DIM)
        self.v[loc.long()] = v.view(-1, KV_HEADS, DIM)

    def get_qsa_key_state_buffer(self, layer_id):
        return self.key_state

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.key_state[loc.long()] = token_k.to(self.key_state.dtype)

    def set_qsa_rope_position_buffer(self, loc, positions):
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        self.qsa_rope_position_buffer[loc.long()] = positions.transpose(0, 1)

    def get_qsa_compressed_k_buffer(self, layer_id):
        return self.compressed

    def set_qsa_compressed_k_buffer(self, layer_id, loc, compressed_k):
        self.compressed[loc.long()] = compressed_k.to(self.compressed.dtype)


def _layer() -> SimpleNamespace:
    return SimpleNamespace(
        layer_id=LAYER_ID, tp_q_head_num=HEADS, tp_k_head_num=KV_HEADS, head_dim=DIM, qk_head_dim=DIM, v_head_dim=DIM,
        scaling=DIM**-0.5, is_cross_attention=False, k_scale_float=None, v_scale_float=None,
    )


def _indexer(rotary=None) -> QSAIndexer:
    config = SimpleNamespace(
        hidden_size=HIDDEN, indexer_n_heads=INDEX_HEADS, indexer_kv_heads=1, indexer_head_dim=INDEX_DIM,
        indexer_budget=BUDGET, indexer_compress_ratio=RATIO, rms_norm_eps=1e-6,
    )
    indexer = QSAIndexer(config=config, layer_id=LAYER_ID, rotary_emb=_rope() if rotary is None else rotary)
    torch.manual_seed(1)
    for parameter in indexer.parameters():
        parameter.requires_grad_(False)
        parameter.data = torch.randn(parameter.shape) * (0.3 if parameter.ndim > 1 else 0.1)
    return indexer.to(DEVICE)


def _topk_loop(logits, row_starts, row_ends, topk):
    """The per-row top-k the batched one replaced."""
    output = torch.full((logits.shape[0], topk), -1, dtype=torch.int32)
    for row in range(logits.shape[0]):
        start, length = int(row_starts[row]), int(row_ends[row] - row_starts[row])
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(logits[row, start : start + length], width).indices.to(torch.int32)
    return output


class TestSparseAttend(unittest.TestCase):
    def test_matches_the_reference_over_ragged_selections(self):
        torch.manual_seed(0)
        rows, width, slots = 37, 23, 300
        q = torch.randn(rows, HEADS, DIM, device=DEVICE)
        k_cache = torch.randn(slots, KV_HEADS, DIM, device=DEVICE)
        v_cache = torch.randn(slots, KV_HEADS, DIM, device=DEVICE)
        token_slots = torch.randint(0, slots, (rows, width), device=DEVICE)
        # Valid entries first, as the indexer packs them; row 5 selects nothing.
        counts = torch.randint(1, width + 1, (rows,), device=DEVICE)
        counts[5] = 0
        token_slots = torch.where(torch.arange(width, device=DEVICE) < counts[:, None], token_slots, -1)
        expected = qsa_sparse_attention_reference(q, k_cache, v_cache, token_slots, DIM**-0.5).reshape(rows, -1)
        # A row block of 8 splits the rows into five blocks with a short last one.
        out = qsa_backend.sparse_attend(q, k_cache, v_cache, token_slots, kv_heads=KV_HEADS, scaling=DIM**-0.5, row_block=8)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
        self.assertEqual(float(out[5].abs().max()), 0.0)

    def test_fp8_cache_reads_back_through_the_layer_scales(self):
        torch.manual_seed(0)
        rows, width, slots, k_scale, v_scale = 6, 9, 64, 0.25, 0.5
        q = torch.randn(rows, HEADS, DIM, device=DEVICE)
        k_cache = (torch.randn(slots, KV_HEADS, DIM, device=DEVICE) / k_scale).to(torch.float8_e4m3fn)
        v_cache = (torch.randn(slots, KV_HEADS, DIM, device=DEVICE) / v_scale).to(torch.float8_e4m3fn)
        token_slots = torch.randint(0, slots, (rows, width), device=DEVICE)
        expected = qsa_sparse_attention_reference(
            q, k_cache.float() * k_scale, v_cache.float() * v_scale, token_slots, DIM**-0.5
        ).reshape(rows, -1)
        out = qsa_backend.sparse_attend(
            q, k_cache, v_cache, token_slots, kv_heads=KV_HEADS, scaling=DIM**-0.5 * k_scale, v_scale=v_scale
        )
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


class TestRopeFromCache(unittest.TestCase):
    def test_matches_apply_rope_and_leaves_nothing_on_the_embedding(self):
        """The compiled decode step rotates from the cache; ``apply_rope`` stores cos/sin on the embedding first.
        1-D positions, and the [3, n] ones the pending ring gives a checkpoint with M-RoPE sections."""
        torch.manual_seed(0)
        sections = [2, 1, 1]
        embeddings = (
            (_rope(), False),
            (MRotaryEmbedding(INDEX_DIM, ROTARY_DIM, 4096, 10000, True, torch.float32, mrope_section=sections), True),
            (
                MRotaryEmbedding(
                    INDEX_DIM, ROTARY_DIM, 4096, 10000, True, torch.float32, mrope_section=sections,
                    mrope_interleaved=True,
                ),
                True,
            ),
        )
        for rotary, has_axes in embeddings:
            indexer = _indexer(rotary)
            tensor = torch.randn(9, INDEX_HEADS, INDEX_DIM)
            cases = [torch.randint(0, 4096, (9,))]
            if has_axes:
                cases.append(torch.randint(0, 4096, (3, 9)))
            for positions in cases:
                with self.subTest(rotary=type(rotary).__name__, positions=positions.ndim):
                    stored = getattr(rotary, "position_cos", None)
                    actual = indexer.apply_rope_from_cache(positions, tensor)
                    self.assertIs(getattr(rotary, "position_cos", None), stored)
                    torch.testing.assert_close(actual, indexer.apply_rope(positions, tensor), rtol=0, atol=0)
                    self.assertIsNot(rotary.position_cos, stored)


class TestBatchedTopk(unittest.TestCase):
    def test_matches_the_per_row_topk(self):
        torch.manual_seed(0)
        rows, keys, topk = 40, 90, 16
        logits = torch.rand(rows, keys)
        starts = torch.randint(0, 40, (rows,), dtype=torch.int32)
        # Rows shorter than, equal to and longer than top-k, and an empty one.
        lengths = torch.randint(0, 50, (rows,), dtype=torch.int32)
        lengths[:3] = torch.tensor([0, topk, topk - 1])
        ends = starts + lengths
        torch.testing.assert_close(
            qsa_fast_topk(logits.to(DEVICE), starts.to(DEVICE), ends.to(DEVICE), topk).cpu(),
            _topk_loop(logits, starts, ends, topk),
        )


class TestPackedExpansion(unittest.TestCase):
    def test_matches_the_sorting_expansion_on_packed_blocks(self):
        """Rows with no block, a few, a full top-k, and every fill of the open group, the query at and before the
        row's end: the sort-free expansion is the sorting one wherever the blocks are packed first."""
        torch.manual_seed(0)
        ratio, block_topk = 4, 8
        token_topk = ratio * block_topk
        blocks, positions, lengths = [], [], []
        for count in (0, 1, 5, block_topk):
            for tail in range(ratio):
                for short in (0, 1):
                    # ``count`` selected of ``count + 2`` complete groups, then ``tail`` tokens of the open group.
                    length = (count + 2) * ratio + tail
                    chosen = torch.randperm(count + 2)[:count]
                    blocks.append(torch.cat([chosen, torch.full((block_topk - count,), -1)]))
                    lengths.append(length)
                    positions.append(max(length - 1 - short, 0))
        blocks = torch.stack(blocks).to(torch.int32).to(DEVICE)
        positions = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
        lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
        expected = torch_expand_qsa_block_indices(blocks, positions, lengths, ratio, token_topk)
        actual = expand_packed_qsa_block_indices(blocks, positions, lengths, ratio, token_topk)
        self.assertGreater(int((expected[:, token_topk - 1] >= 0).sum()), 0)
        torch.testing.assert_close(actual.cpu(), expected.cpu())


class _Side:
    """One backend with its own pools; both sides see the same request layout."""

    def __init__(self, backend_cls, req_to_token: torch.Tensor, slots: int):
        self.pool = _Pool(slots, req_to_token.shape[0], DEVICE)
        runner = SimpleNamespace(
            device=torch.device(DEVICE),
            token_to_kv_pool=self.pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token.to(DEVICE)),
            model_config=SimpleNamespace(
                context_len=req_to_token.shape[1],
                hf_text_config=SimpleNamespace(
                    indexer_n_heads=INDEX_HEADS, indexer_kv_heads=1, indexer_head_dim=INDEX_DIM,
                    indexer_budget=BUDGET, indexer_compress_ratio=RATIO,
                ),
            ),
        )
        self.backend = backend_cls(runner)

    def forward(self, indexer, layer, batch, hidden, q, k, v):
        self.backend.init_forward_metadata(batch)
        if batch.forward_mode.is_decode() and isinstance(self.backend, qsa_backend.HPUQwenSparseAttnBackend):
            return self._decode_step(indexer, layer, batch, hidden, q, k, v)
        topk = QSAIndexer.forward_hpu(
            indexer, hidden, batch.positions, batch, self.backend.get_indexer_metadata(LAYER_ID, batch)
        )
        attend = self.backend.forward_decode if batch.forward_mode.is_decode() else self.backend.forward_extend
        return topk, attend(q, k, v, layer, batch, topk_indices=topk)

    def _decode_step(self, indexer, layer, batch, hidden, q, k, v):
        """The tensor-only decode step the model compiles on a card: the plan's tensors and the pool's buffers."""
        width = self.backend.decode_width(int(batch.seq_lens_cpu.max()))
        plan = qsa_backend.DecodePlan(*self.backend._plan_decode(batch.seq_lens, batch.req_pool_indices, width))
        assert plan.token_slot_table.shape[1] == width, plan.token_slot_table.shape
        topk = indexer.decode_step(
            hidden, batch.positions,
            logical_positions=plan.logical_positions, sequence_lengths=plan.sequence_lengths,
            ring_slots=plan.ring_slots, write_locs=plan.write_locs, group_ring_locs=plan.group_ring_locs,
            page_table=plan.page_table, compressed_lengths=plan.compressed_lengths,
            key_state=self.pool.key_state, rope_ring=self.pool.qsa_rope_position_buffer,
            compressed_keys=self.pool.compressed, compressed_page_size=self.pool.qsa_compressed_page_size,
        )
        out = qsa_backend.decode_attend(
            q, k, v, self.pool.k, self.pool.v, batch.out_cache_loc, topk, plan.sequence_lengths, plan.token_slot_table,
            heads=HEADS, kv_heads=KV_HEADS, scaling=layer.scaling, k_scale=1.0, v_scale=1.0,
        )
        return topk, out


class TestHPUQwenSparseAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        total = [length + DECODE_STEPS for length in LENGTHS]
        pages = [-(-length // PAGE) for length in total]
        # Page 0 is the allocator's reserved padding page; each request owns shuffled whole pages.
        order = (torch.randperm(sum(pages)) + 1).tolist()
        # Twice the width the requests need: the decode plan takes the narrower of the two widths below.
        self.req_to_token = torch.zeros(len(LENGTHS) + 1, 2 * max(pages) * PAGE, dtype=torch.int32)
        for request, count in enumerate(pages):
            owned = torch.tensor([order.pop() for _ in range(count)])
            self.req_to_token[request + 1, : count * PAGE] = (owned[:, None] * PAGE + torch.arange(PAGE)).reshape(-1).int()
        slots = (sum(pages) + 1) * PAGE
        self.indexer = _indexer()
        self.layer = _layer()
        self.hpu = _Side(qsa_backend.HPUQwenSparseAttnBackend, self.req_to_token, slots)
        self.hpu.backend.decode_widths = (max(pages) * PAGE, 2 * max(pages) * PAGE)
        self.reference = _Side(QwenSparseAttnBackend, self.req_to_token, slots)
        self.hidden = [torch.randn(n, HIDDEN) for n in total]
        self.q = [torch.randn(n, HEADS, DIM) for n in total]
        self.k = [torch.randn(n, KV_HEADS, DIM) for n in total]
        self.v = [torch.randn(n, KV_HEADS, DIM) for n in total]
        self.blocks = [self._compressed_keys(request) for request in range(len(LENGTHS))]

    def _compressed_keys(self, request: int):
        """Index queries of every token and the compressed key of every whole group, from the full sequence."""
        hidden = self.hidden[request].to(DEVICE)
        positions = torch.arange(hidden.shape[0], device=DEVICE)
        query, token_k, _ = self.indexer.project_qk(hidden, positions)
        groups = token_k[: hidden.shape[0] // RATIO * RATIO].reshape(-1, RATIO, 1, INDEX_DIM).float().mean(1)
        return query, self.indexer.normalize_compressed_keys(groups, positions[: groups.shape[0] * RATIO : RATIO])

    def _assert_selection(self, selected: set[int], request: int, position: int, length: int) -> None:
        """The open group's tokens up to the query, plus whole groups that are a top-k of the visible ones by
        index score (two heads of relu leave many groups at exactly 0, so which of several top-k is not fixed)."""
        query, compressed = self.blocks[request]
        visible = min((position + 1) // RATIO, length // RATIO)
        tail = {token for token in range((position + 1) // RATIO * RATIO, position + 1) if token < length}
        self.assertLessEqual(tail, selected)
        grouped = selected - tail
        chosen = sorted({token // RATIO for token in grouped})
        self.assertEqual(grouped, {block * RATIO + offset for block in chosen for offset in range(RATIO)})
        self.assertEqual(len(chosen), min(BLOCK_TOPK, visible))
        self.assertTrue(all(block < visible for block in chosen))
        if len(chosen) < visible:
            scores = torch.relu(torch.einsum("hd,nd->nh", query[position], compressed[:visible, 0])).sum(-1)
            dropped = torch.ones(visible, dtype=torch.bool)
            dropped[chosen] = False
            self.assertGreaterEqual(float(scores[chosen].min()), float(scores[dropped].max()))
            # The selection is a choice: some dropped group scores strictly less than a kept one.
            self.assertGreater(float(scores[chosen].max()), float(scores[dropped].min()))

    def _expected_attention(self, request: int, position: int, tokens: set[int]) -> torch.Tensor:
        index = torch.tensor(sorted(tokens))
        keys = self.k[request][index].repeat_interleave(HEADS // KV_HEADS, 1)
        values = self.v[request][index].repeat_interleave(HEADS // KV_HEADS, 1)
        scores = torch.einsum("hd,khd->hk", self.q[request][position], keys) * DIM**-0.5
        return torch.einsum("hk,khd->hd", scores.softmax(-1), values).reshape(-1)

    def _batch(self, mode: ForwardMode, spans: list[tuple[int, int]]) -> tuple[SimpleNamespace, list[tuple[int, int]]]:
        """A forward over tokens [first, last) of each request, and (request, position) of every token row."""
        rows = [(request, position) for request, (first, last) in enumerate(spans) for position in range(first, last)]
        seq_lens = torch.tensor([last for _, last in spans], dtype=torch.int32)
        extend = torch.tensor([last - first for first, last in spans], dtype=torch.int32)
        loc = torch.cat([self.req_to_token[request + 1, first:last] for request, (first, last) in enumerate(spans)])
        batch = SimpleNamespace(
            forward_mode=mode, batch_size=len(spans), spec_info=None, _original_forward_mode=None,
            seq_lens=seq_lens.to(DEVICE), seq_lens_cpu=seq_lens,
            req_pool_indices=torch.arange(1, len(spans) + 1, device=DEVICE),
            positions=torch.tensor([position for _, position in rows], device=DEVICE), mrope_positions=None,
            extend_seq_lens=extend.to(DEVICE), extend_seq_lens_cpu=extend.tolist(),
            input_ids=torch.zeros(len(rows), dtype=torch.long, device=DEVICE), out_cache_loc=loc.to(DEVICE),
        )
        return batch, rows

    def _step(self, mode: ForwardMode, spans: list[tuple[int, int]]) -> int:
        batch, rows = self._batch(mode, spans)

        def packed(per_request):
            return torch.cat([per_request[r][first:last] for r, (first, last) in enumerate(spans)]).to(DEVICE)

        inputs = (packed(self.hidden), packed(self.q).reshape(len(rows), -1), packed(self.k), packed(self.v))
        topk, out = self.hpu.forward(self.indexer, self.layer, batch, *inputs)
        reference_topk, reference_out = self.reference.forward(self.indexer, self.layer, batch, *inputs)
        self.assertEqual(tuple(topk.shape), (len(rows), BUDGET + RATIO - 1))
        torch.testing.assert_close(topk, reference_topk)
        torch.testing.assert_close(out, reference_out.reshape(len(rows), -1), rtol=1e-4, atol=1e-5)

        topk, out = topk.cpu(), out.cpu()
        valid = topk >= 0
        sparse_rows = int((valid.sum(1) < torch.tensor([position + 1 for _, position in rows])).sum())
        # The oracle is a loop: a spread of rows, and each request's first and last row of the forward.
        edges = {i for i, (request, position) in enumerate(rows) if position in (spans[request][0], spans[request][1] - 1)}
        for row in sorted(edges | set(range(0, len(rows), 53))):
            request, position = rows[row]
            selected = set(topk[row][valid[row]].tolist())
            with self.subTest(request=request, position=position):
                self._assert_selection(selected, request, position, spans[request][1])
                torch.testing.assert_close(
                    out[row], self._expected_attention(request, position, selected), rtol=1e-4, atol=1e-5
                )
        return sparse_rows

    def test_chunked_prefill_then_decode_selects_and_attends_like_the_reference(self):
        first = self._step(ForwardMode.EXTEND, [(0, CHUNK[0]), (0, CHUNK[1])])
        # Nothing to drop while a request has at most indexer_budget tokens.
        self.assertEqual(first, 0)
        second = self._step(ForwardMode.EXTEND, [(CHUNK[0], LENGTHS[0]), (CHUNK[1], LENGTHS[1])])
        self.assertGreater(second, 700)
        for step in range(DECODE_STEPS):
            spans = [(length + step, length + step + 1) for length in LENGTHS]
            self.assertEqual(self._step(ForwardMode.DECODE, spans), len(LENGTHS))

    def test_speculative_modes_are_refused(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, out_cache_loc=torch.zeros(1, dtype=torch.int32))
        with self.assertRaisesRegex(NotImplementedError, "TARGET_VERIFY"):
            self.hpu.backend.forward_extend(
                torch.zeros(1, HEADS * DIM), torch.zeros(1, KV_HEADS * DIM), torch.zeros(1, KV_HEADS * DIM),
                self.layer, batch, topk_indices=torch.zeros(1, BUDGET + RATIO - 1, dtype=torch.int32),
            )


if __name__ == "__main__":
    unittest.main()
