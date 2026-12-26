"""Paged CSA2 attention orchestration for DeepSeek-V4.1 on Gaudi.

Port of the reference ``PagedCSA2Attention`` (vLLM-Gaudi
``ops/deepseek_v41_paged_attention.py``) onto the SGLang Gaudi helper layers:
:mod:`~sglang.srt.hardware_backend.hpu.dsv4.ops` (fused native operators),
``math`` (codecs/RoPE/norm), ``qkv`` (input fusion), ``indexer`` (native
selection) and ``prefill`` (workspaces).

The class binds one layer's prepared weight tensors and the shared CSA2 state,
then drives the fused operators for the single-request (C1) tensor-parallel
profile this platform supports.  States are addressed explicitly so a compiled
recipe can bind stable buffers.  Request batches and the optional HPU fast-path
variants of the reference are not ported yet and fail closed.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, NamedTuple, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.hpu.dsv4 import capture as hpu_dsv4_capture
from sglang.srt.hardware_backend.hpu.dsv4 import layer_tap as hpu_layer_tap
from sglang.srt.hardware_backend.hpu.dsv4 import ops, prefill
from sglang.srt.hardware_backend.hpu.dsv4 import prefill as prefill_regions

from sglang.srt.hardware_backend.hpu.dsv4.geometry import (
    DECODED_ROWS,
    HEAD_DIM,
    HISTORY_ROWS,
    INDEX_BLOCK_TOPK,
    INDEX_HEAD_DIM,
    INDEX_MME_HOT_TOKENS,
    INDEX_ROW_WIDTH,
    NATIVE_WORK_TOKENS,
    PAGE_TOKENS,
    PREFILL_ATTN_TOKENS,
    PREFILL_INDEX_ROWS,
    SEARCH_MIN_ROWS,
    SWA_ROW_WIDTH,
    SWA_ROWS,
    WORK_TOKENS,
)
from sglang.srt.hardware_backend.hpu.dsv4.math import (
    NATIVE_KV_CODEC_TOKENS,
    _pack_swa_torch,
    apply_rope,
    fp4_roundtrip,
    pack_fp4,
    pack_swa,
    quantize_activation,
    rms_norm,
    unpack_fp4,
    unpack_swa,
)
from sglang.srt.hardware_backend.hpu.dsv4.qkv import (
    project_compressor_input,
    project_qkv_input,
)

logger = logging.getLogger(__name__)


# The reindex score table's FP32 element budget per query sub-chunk (512 MiB).
REINDEX_SCORE_ELEMENTS = 1 << 27
# Queries per candidate-reindex batch: ``index_reduce`` serves up to 64.
REINDEX_QUERY_BATCH = 64



class DeferredMla(NamedTuple):
    """A decode row's MLA inputs, held so the step runs every row's MLA in one op (``forward``, 515)."""

    query: torch.Tensor
    swa: torch.Tensor
    main: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    swa_completion: torch.Tensor
    main_completion: torch.Tensor

class HpuDsv41LayerWeights(msgspec.Struct, frozen=True):
    """Prepared tensors one V4.1 attention layer needs on Gaudi.

    ``*_scale`` is the FP8 channel scale of the corresponding projection and is
    ``None`` when the layer runs BF16.  ``fused_*`` hold the load-time fused
    matrices from :mod:`qkv` when the model prepared them.
    """

    wq_a: torch.Tensor
    wkv: torch.Tensor
    q_norm: torch.Tensor
    wq_b: torch.Tensor
    kv_norm: torch.Tensor
    wo_a: torch.Tensor
    wo_b: torch.Tensor
    attn_sink: torch.Tensor
    wq_b_scale: Optional[torch.Tensor] = None
    wo_a_scale: Optional[torch.Tensor] = None
    wo_b_scale: Optional[torch.Tensor] = None
    fused_qkv: Optional[torch.Tensor] = None
    fused_qkv_quantized: bool = False
    compressor_wkv: Optional[torch.Tensor] = None
    compressor_wgate: Optional[torch.Tensor] = None
    compressor_norm: Optional[torch.Tensor] = None
    fused_compressor: Optional[torch.Tensor] = None
    indexer_wk: Optional[torch.Tensor] = None
    indexer_k_norm: Optional[torch.Tensor] = None
    indexer_wq_b: Optional[torch.Tensor] = None
    indexer_weights_proj: Optional[torch.Tensor] = None
    wo_a_gemm_layout: bool = False


def index_copy_rows(destination: torch.Tensor, index: torch.Tensor, rows: torch.Tensor) -> None:
    """``destination.index_copy_(0, index, rows)`` through byte views of both.

    The same bytes land in the same rows; the uint8 lowering is the one Gaudi's step graph compiles.  Its bf16
    ``index_copy`` decomposition fails there (``Cannot add new input to node ... index_copy_fwd_bf16``, then a
    patching-table assert, SERVING_PERFORMANCE.md 457).
    """
    destination.view(torch.uint8).index_copy_(0, index, rows.to(destination.dtype).contiguous().view(torch.uint8))


class PagedCSA2Attention(msgspec.Struct):
    """One DeepSeek-V4.1 attention layer over the shared paged CSA2 state."""

    weights: HpuDsv41LayerWeights
    layer: int
    ratio: int
    heads: int
    groups: int
    index_heads: int
    window: int
    eps: float
    shared: object
    candidate_source: int
    kv_source: Optional[int] = None
    index_source: Optional[int] = None
    index_shards: int = 2
    native_rope: bool = True
    fused_norm: bool = True
    mla_mme: bool = True
    prefill_output_projection: bool = True
    prefill_q_projection: bool = True
    linear: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None
    reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    gather: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None
    device: Optional[torch.device] = None
    search_length: int = SEARCH_MIN_ROWS
    _swa: Optional[torch.Tensor] = None
    _kv_history: Optional[torch.Tensor] = None
    _score_history: Optional[torch.Tensor] = None
    _windows: Optional[torch.Tensor] = None
    _compressed: Optional[torch.Tensor] = None
    _swa_offsets: Optional[torch.Tensor] = None
    _scale: Optional[torch.Tensor] = None
    # Derived once from ``shared`` in ``__post_init__``.
    length: int = 0
    decoded_kv_state: bool = False
    runtime_indexer: bool = False
    owns_kv: bool = False
    owns_index: bool = False
    decoded_swa_offset: int = 0
    cache: Optional[object] = None
    selection: Optional[object] = None
    rotary_name: str = ""
    rotary: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        if self.ratio not in (0, 1, 2):
            raise ValueError(f"V4.1 attention ratio must be 0/1/2, got {self.ratio}")
        if self.index_shards < 1 or self.index_heads % self.index_shards:
            raise ValueError("index_heads must split evenly across index_shards")
        self.device = self.device or self.weights.wq_a.device
        self.length = self.shared.length
        if self.ratio and self.kv_source is None:
            self.kv_source = max(
                int(source)
                for source in self.shared.sources
                if int(source) <= self.layer
            )
        if self.ratio and self.index_source is None:
            self.index_source = max(
                int(source) for source in self.shared.topk if int(source) <= self.layer
            )
        self.decoded_kv_state = bool(self.shared.decoded_kv_state)
        self.runtime_indexer = bool(self.shared.runtime_indexer)
        self.owns_kv = self.ratio != 0 and self.kv_source == self.layer
        self.owns_index = self.ratio != 0 and self.index_source == self.layer
        self.decoded_swa_offset = (
            (self.layer - self.shared.layer_start) * DECODED_ROWS
            if self.decoded_kv_state
            else 0
        )
        self.cache = (
            self.shared.sources[str(self.kv_source)]
            if self.kv_source is not None
            else None
        )
        self.selection = (
            self.shared.topk[str(self.index_source)]
            if self.index_source is not None
            else None
        )
        if self.linear is None:
            self.linear = F.linear
        if self.reduce is None:
            self.reduce = lambda value: value
        if self.gather is None:
            self.gather = lambda value, dim: value
        self.rotary_name = "compressed_rotary" if self.ratio else "swa_rotary"
        self.rotary = self.shared.rotary_bucket(self.rotary_name, self.search_length)
        self.bind_rotary()
        self._swa = torch.zeros(
            SWA_ROWS, SWA_ROW_WIDTH, dtype=torch.uint8, device=self.device
        )
        if self.owns_kv and self.ratio == 2:
            self._kv_history = torch.zeros(
                HISTORY_ROWS, HEAD_DIM, dtype=torch.float32, device=self.device
            )
            self._score_history = torch.zeros_like(self._kv_history)
        self._windows = torch.arange(self.window, dtype=torch.int32, device=self.device)
        self._compressed = torch.arange(
            SEARCH_MIN_ROWS, dtype=torch.int32, device=self.device
        )
        self._swa_offsets = torch.arange(
            SWA_ROWS, dtype=torch.int32, device=self.device
        )
        self._scale = torch.tensor(
            [HEAD_DIM**-0.5], dtype=torch.float32, device=self.device
        )

    # ------------------------------------------------------------------
    # Small aliases for the reference's buffer names.
    # ------------------------------------------------------------------

    def _row(self) -> Optional[int]:
        """The step row this layer is running with slots (``Dsv41SharedState.cursor``); None for the one request."""
        return self.shared.cursor["row"] if self.shared.slotted else None

    def _row_name(self, leaf: str) -> str:
        """This layer's state name, as ``request_state_tensors`` and the per-row tensors name it."""
        return f"layer{self.layer}.{leaf}"

    @property
    def swa(self) -> torch.Tensor:
        row = self._row()
        if row is None:
            return self._swa
        return self.shared.state_of(self._row_name("swa"), row)

    @property
    def kv_history(self) -> torch.Tensor:
        row = self._row()
        if row is None or self._kv_history is None:
            return self._kv_history
        return self.shared.state_of(self._row_name("kv_history"), row)

    @property
    def score_history(self) -> torch.Tensor:
        row = self._row()
        if row is None or self._score_history is None:
            return self._score_history
        return self.shared.state_of(self._row_name("score_history"), row)

    def _decoded_swa(self) -> torch.Tensor:
        """The decoded SWA mirror: the step row's working mirror with slots."""
        row = self._row()
        return self.shared.decoded_swa if row is None else self.shared.state_of("shared.decoded_swa", row)

    def _mirror(self, name: str) -> Optional[torch.Tensor]:
        """A decoded mirror of this layer's source (``decoded_main`` / ``decoded_index_hot``), the step row's with slots."""
        working = getattr(self.cache, name, None)
        row = self._row()
        if working is None or row is None:
            return working
        return self.shared.state_of(f"shared.sources.{self.kv_source}.{name}", row)

    @property
    def window_offsets(self) -> torch.Tensor:
        return self._windows

    @property
    def compressed_offsets(self) -> torch.Tensor:
        return self._compressed

    @property
    def swa_offsets(self) -> torch.Tensor:
        return self._swa_offsets

    @property
    def scale(self) -> torch.Tensor:
        return self._scale

    # ------------------------------------------------------------------
    # RoPE / projections
    # ------------------------------------------------------------------

    def bind_rotary(self) -> None:
        """Build the RoPE buckets the step reads, before any trace does.

        The step reads the buckets as ordinary device tensors, the way 1Cat's ``set_search_length`` registers its
        buckets.  The native-layout one matters most: ``_rope`` hands it to the kernel, because a table laid out
        inside the step is rebuilt whole in every recipe that rotates, and with the runtime indexer that is the
        whole context - 640 MiB of workspace per decode attention recipe at 1M (SERVING_PERFORMANCE.md 432).
        """
        length = self._rotary_length()
        self._rotary_table(length)
        self._rotary_native_table(length)

    def _rotary_table(self, length: int) -> torch.Tensor:
        """Return the RoPE bucket covering ``length`` positions.

        ``shared.rotary_bucket`` rejects a length beyond the configured
        context, so an out-of-range position surfaces here instead of silently
        rotating with the wrong phase.
        """
        return self.shared.rotary_bucket(self.rotary_name, max(int(length), 1))

    def _rotary_native_table(self, length: int) -> torch.Tensor:
        """Return the RoPE bucket in the TPC kernel's layout.

        The checkpoint table interleaves each pair's cosine and sine
        (``[cos0, sin0, ...]``); the fused ``qnpr``/``kv_norm_rope``/prefill
        RoPE kernels read the pair planes back to back
        (``[cos0..cos31, sin0..sin31]``).  ``shared.rotary_bucket`` builds that
        layout for the ``*_native`` name.
        """
        return self.shared.rotary_bucket(
            self.rotary_name + "_native", max(int(length), 1)
        )

    def _rotary_length(self) -> int:
        """Return the bound RoPE bucket length for the active step.

        ``search_length`` is the backend's search bucket for the step's visible
        prefix, so the bucket already covers every rotated position and no
        position has to be read back from the device.  The runtime indexer
        reads a sparse row of one persistent table, so it keeps the full
        configured context.
        """
        return self.length if self.runtime_indexer else self.search_length

    def _rope(
        self,
        value: torch.Tensor,
        positions: torch.Tensor,
        inverse: bool = False,
        length: Optional[int] = None,
    ) -> torch.Tensor:
        if length is None:
            length = self._rotary_length()
        return apply_rope(
            value,
            positions,
            self._rotary_table(length),
            inverse,
            native_table=self._rotary_native_table(length),
        )

    def _project_qkv_input(self, value: torch.Tensor):
        if self.weights.fused_qkv is None:
            return F.linear(value, self.weights.wq_a), F.linear(value, self.weights.wkv)
        return project_qkv_input(
            value,
            self.weights.fused_qkv,
            self.weights.wq_a.shape[0],
            quantized=self.weights.fused_qkv_quantized,
        )

    def _project_compressor_input(self, value: torch.Tensor):
        compressor = self.weights
        if compressor.fused_compressor is not None:
            return project_compressor_input(
                value,
                compressor.fused_compressor,
                compressor.compressor_wkv.shape[0],
            )
        weight = compressor.compressor_wkv.float()
        gate = compressor.compressor_wgate.float()
        return F.linear(value.float(), weight), F.linear(value.float(), gate)

    def project_query(
        self, value: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        weight = self.weights.wq_b
        if (
            self.prefill_q_projection
            and self.weights.wq_b_scale is not None
            and value.shape[0] > NATIVE_WORK_TOKENS
        ):
            # The BF16 row goes in as it is: 1Cat round-trips it through the activation codec only for weights that
            # carry a block ``scale``, and the per-channel FP8 projections carry a channel scale instead.
            projected = prefill.prefill_q_projection(
                value,
                weight,
                self.weights.wq_b_scale,
                positions,
                self._rotary_native_table(self._rotary_length()),
            )
            return projected.reshape(-1, self.heads, HEAD_DIM)
        if self.weights.wq_b_scale is not None:
            projected = ops.dense_fp8(value, weight, self.weights.wq_b_scale)
        else:
            projected = F.linear(value, weight)
        return self._rope(projected.reshape(-1, self.heads, HEAD_DIM), positions)

    def project_query_input(
        self, value: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        table = self._rotary_native_table(self._rotary_length())
        return ops.q_norm_projection_rope(
            value,
            self.weights.q_norm,
            self.weights.wq_b,
            self.weights.wq_b_scale,
            positions,
            table,
            self.eps,
        ).reshape(-1, self.heads, HEAD_DIM)

    def project_kv(
        self, value: torch.Tensor, positions: torch.Tensor, *, decode: bool = False
    ) -> torch.Tensor:
        table = self._rotary_native_table(self._rotary_length())
        if decode and self.fused_norm and value.shape[0] == 1:
            return ops.kv_norm_rope(
                value, self.weights.kv_norm, positions, table, self.eps
            )
        norm = ops.attention_norm if self.fused_norm and value.shape[0] == 1 else None
        normed = (
            norm(value, self.weights.kv_norm, self.eps)
            if norm is not None
            else rms_norm(value, self.weights.kv_norm, self.eps)
        )
        return self._rope(normed, positions)

    # ------------------------------------------------------------------
    # Compression (writes the packed main/index caches)
    # ------------------------------------------------------------------

    def _compress(
        self, value: torch.Tensor, positions: torch.Tensor, decoded: bool = False
    ):
        if self.ratio == 2:
            kv, score = self._project_compressor_input(value)
            first = torch.bitwise_and(positions, -2)
            if positions.numel() == 1:
                latent = ops.compressor_pair(
                    self.kv_history,
                    self.score_history,
                    kv,
                    score,
                    positions.to(torch.int32),
                )
            elif positions.numel() <= NATIVE_WORK_TOKENS:
                ring = torch.bitwise_and(positions, HISTORY_ROWS - 1).long()
                self.kv_history.index_copy_(0, ring, kv)
                self.score_history.index_copy_(0, ring, score)
                a = torch.bitwise_and(first, HISTORY_ROWS - 1).long()
                b = torch.bitwise_and(first + 1, HISTORY_ROWS - 1).long()
                gates = torch.stack(
                    (self.score_history[a], self.score_history[b]), 1
                ).softmax(1)
                latent = (
                    self.kv_history[a] * gates[:, 0] + self.kv_history[b] * gates[:, 1]
                ).to(value.dtype)
            else:
                # The tile start stays on the device: a contiguous C1 prompt
                # makes ``first - positions[0]`` the local pair index, so this
                # path never reads a position back to the host.
                base, tokens = positions[0], positions.numel()
                local_a, local_b = first - base, first + 1 - base
                valid_a = (local_a >= 0) & (local_a < tokens)
                valid_b = (local_b >= 0) & (local_b < tokens)
                current_a = kv.index_select(0, local_a.clamp(0, tokens - 1).long())
                current_b = kv.index_select(0, local_b.clamp(0, tokens - 1).long())
                score_a = score.index_select(0, local_a.clamp(0, tokens - 1).long())
                score_b = score.index_select(0, local_b.clamp(0, tokens - 1).long())
                ring_a = torch.bitwise_and(first, HISTORY_ROWS - 1).long()
                ring_b = torch.bitwise_and(first + 1, HISTORY_ROWS - 1).long()
                pair_a = torch.where(
                    valid_a.unsqueeze(-1), current_a, self.kv_history[ring_a]
                )
                pair_b = torch.where(
                    valid_b.unsqueeze(-1), current_b, self.kv_history[ring_b]
                )
                pair_score_a = torch.where(
                    valid_a.unsqueeze(-1), score_a, self.score_history[ring_a]
                )
                pair_score_b = torch.where(
                    valid_b.unsqueeze(-1), score_b, self.score_history[ring_b]
                )
                gates = torch.stack((pair_score_a, pair_score_b), 1).softmax(1)
                latent = (pair_a * gates[:, 0] + pair_b * gates[:, 1]).to(value.dtype)
                if hpu_dsv4_capture.prefill_padded():
                    ring = torch.bitwise_and(positions, HISTORY_ROWS - 1).long()
                    hpu_dsv4_capture.commit_ring(self.kv_history, ring, kv)
                    hpu_dsv4_capture.commit_ring(self.score_history, ring, score)
                else:
                    tail = min(tokens, HISTORY_ROWS)
                    tail_positions = torch.bitwise_and(
                        positions[-tail:], HISTORY_ROWS - 1
                    ).long()
                    self.kv_history.index_copy_(0, tail_positions, kv[-tail:])
                    self.score_history.index_copy_(0, tail_positions, score[-tail:])
        else:
            first = positions
            latent = F.linear(value, self.weights.compressor_wkv)
        latent = rms_norm(latent, self.weights.compressor_norm, self.eps)
        ratio_shift = self.ratio.bit_length() - 1
        rows = torch.bitwise_right_shift(positions, ratio_shift)
        visible = torch.bitwise_and(positions, self.ratio - 1) == self.ratio - 1
        slots = torch.where(
            visible,
            self.shared.physical_rows(rows, self.ratio),
            torch.bitwise_and(rows, PAGE_TOKENS // self.ratio - 1),
        )
        index = rms_norm(
            F.linear(latent, self.weights.indexer_wk),
            self.weights.indexer_k_norm,
            self.eps,
        )
        index, latent = self._rope(index, first), self._rope(latent, first)
        if (
            self.runtime_indexer
            and self.ratio in (1, 2)
            and self.search_length <= INDEX_MME_HOT_TOKENS
            and self._mirror("decoded_index_hot") is not None
        ):
            self._mirror("decoded_index_hot").index_copy_(
                0, rows.long(), fp4_roundtrip(index, 32)
            )
        if decoded and value.shape[0] == 1:
            return ops.fp4_paged_decoded_write(
                self.cache.main,
                self.cache.index,
                latent,
                index,
                slots,
                rows,
                self._mirror("decoded_main"),
            )
        packed_index, packed_main = pack_fp4(index, 32), pack_fp4(latent, 16)
        self.cache.index.index_copy_(0, slots.long(), packed_index)
        self.cache.main.index_copy_(0, slots.long(), packed_main)
        if decoded:
            self._mirror("decoded_main").index_copy_(0, rows.long(), unpack_fp4(packed_main))
        return None

    # ------------------------------------------------------------------
    # Index selection
    # ------------------------------------------------------------------

    def _prepare_index_queries(self, value, qr, positions):
        q = F.linear(qr, self.weights.indexer_wq_b).reshape(
            -1, self.index_heads, INDEX_HEAD_DIM
        )
        q = self._rope(q, positions)
        codec_tokens = max(1, NATIVE_KV_CODEC_TOKENS // self.index_heads)
        pieces = [
            fp4_roundtrip(q[start : start + codec_tokens], 32)
            for start in range(0, q.shape[0], codec_tokens)
        ]
        q = pieces[0] if len(pieces) == 1 else torch.cat(pieces, 0)
        weights = F.linear(value, self.weights.indexer_weights_proj) * (
            INDEX_HEAD_DIM**-0.5 * self.index_heads**-0.5
        )
        return self.gather(q, 1), self.gather(weights, 1)

    def _scores(self, positions, logical_rows, q, weights, key_tile=None):
        from sglang.srt.environ import envs

        if (
            logical_rows.ndim == 1
            and q.shape[0] > NATIVE_WORK_TOKENS
            and q.ndim == 3
            and q.shape[1:] == (32, INDEX_HEAD_DIM)
            and envs.SGLANG_HPU_DSV41_PREFILL_INDEX_NATIVE.get()
        ):
            # One shared source tile at prefill width: 1Cat's native key decode and score kernels
            # (``full_prefill_sram_scores``) instead of a gather, FP4 unpack, MME and head reduction per tile.
            # Selection was ~4.5 s of a 1024-token prompt (SERVING_PERFORMANCE.md 428).  The kernel masks rows a
            # query cannot see; tail padding rows carry -1.
            columns = logical_rows.numel()
            rows = logical_rows.to(torch.int32)
            if columns % 128:
                rows = F.pad(rows, (0, (-columns) % 128), value=-1)
            keys = (
                key_tile
                if key_tile is not None
                else ops.index_keys(self.cache.index, self.shared.table(), rows.reshape(1, -1), self.ratio)[0]
            )
            # The fused ``prefill_index_scores`` builds its GEMM and reshapes inside one OpBackend, and every eager
            # launch of it leaks its Synapse section handles (~6 a launch; the process fails near 170k launches,
            # SERVING_PERFORMANCE.md 436).  The same BF16 GEMM as an eager matmul and the kernel's reduce-only half
            # compute the same scores without the leak.
            product = torch.matmul(q.reshape(-1, INDEX_HEAD_DIM), keys.t()).reshape(q.shape[0], q.shape[1], -1)
            scores = ops.prefill_index_reduce(
                product, weights, positions.to(torch.int32), rows, self.ratio
            )
            return scores[:, :columns].float()
        physical = self.shared.physical_rows(logical_rows.clamp_min(0), self.ratio)
        packed = self.cache.index.index_select(0, physical.flatten().long()).reshape(
            *physical.shape, INDEX_ROW_WIDTH
        )
        keys = unpack_fp4(packed, INDEX_HEAD_DIM, 32)
        if keys.ndim == 2:
            scores = torch.matmul(q.contiguous(), keys.transpose(0, 1).contiguous())
        else:
            scores = torch.bmm(q.contiguous(), keys.transpose(1, 2).contiguous())
        scores = scores.relu() * weights.unsqueeze(-1)
        scores = (
            scores.reshape(
                q.shape[0], self.index_shards, self.index_heads // self.index_shards, -1
            )
            .sum(2)
            .sum(1)
        )
        count = ((positions + 1) // self.ratio).unsqueeze(-1)
        valid = (logical_rows >= 0) & (logical_rows < count)
        return scores.float().masked_fill(~valid, -torch.inf)

    @staticmethod
    def _merge_topk(best_scores, best_rows, scores, rows, width):
        take = min(width, scores.shape[-1])
        values, offsets = scores.topk(take, dim=-1, sorted=False)
        selected = (
            rows.expand_as(scores).gather(1, offsets)
            if rows.ndim == 1
            else rows.gather(1, offsets)
        )
        if best_scores is not None:
            values = torch.cat((best_scores, values), -1)
            selected = torch.cat((best_rows, selected), -1)
            take = min(width, values.shape[-1])
            values, offsets = values.topk(take, dim=-1, sorted=False)
            selected = selected.gather(1, offsets)
        return values, selected

    def _stream_topk(
        self, positions, rows, q, weights, width=SEARCH_MIN_ROWS, collect_blocks=False
    ):
        columns = rows.shape[-1]
        best_scores = best_rows = None
        block_scores = block_ids = None
        for start in range(0, columns, PREFILL_INDEX_ROWS):
            current_rows = (
                rows[start : start + PREFILL_INDEX_ROWS]
                if rows.ndim == 1
                else rows[:, start : start + PREFILL_INDEX_ROWS]
            )
            scores = self._scores(positions, current_rows, q, weights)
            best_scores, best_rows = self._merge_topk(
                best_scores, best_rows, scores, current_rows, width
            )
            if collect_blocks:
                if scores.shape[-1] % 8:
                    pad = 8 - scores.shape[-1] % 8
                    scores = F.pad(scores, (0, pad), value=-torch.inf)
                grouped = scores.reshape(scores.shape[0], -1, 8).amax(-1)
                ids = self.shared.row_ids(start // 8, start // 8 + grouped.shape[-1], positions.device)
                count = ((positions + 1) // self.ratio).unsqueeze(-1)
                grouped = grouped.masked_fill(ids == ((count - 1) // 8), torch.inf)
                block_scores, block_ids = self._merge_topk(
                    block_scores, block_ids, grouped, ids, INDEX_BLOCK_TOPK
                )
        return best_rows, block_scores, block_ids

    def _prefill_keys(self, positions, q) -> list:
        """This layer's source tiles as (logical rows, decoded keys or None), the keys decoded once per forward.

        The keys depend only on the index cache, so every query sub-chunk of every chunk reads the same tiles; decoding
        them per sub-chunk was one ``index_keys`` launch per tile per sub-chunk.  ``index_keys`` takes up to 128 x 2048
        rows a call.  Without the native scoring path the tiles carry no keys and ``_scores`` decodes as before.
        """
        from sglang.srt.environ import envs

        # Only the tiles the chunk can see (``Dsv41SharedState.visible_source_rows``).
        source_rows = self.shared.visible_source_rows(self.ratio, self.search_length // self.ratio)
        cached = self.shared.prefill_keys
        if cached is not None and cached[0] == self.index_source:
            return cached[1]
        device = positions.device
        rows = [
            self.shared.row_ids(start, min(start + PREFILL_INDEX_ROWS, source_rows), device)
            for start in range(0, source_rows, PREFILL_INDEX_ROWS)
        ]
        native = (
            q.shape[0] > NATIVE_WORK_TOKENS
            and q.ndim == 3
            and q.shape[1:] == (32, INDEX_HEAD_DIM)
            and envs.SGLANG_HPU_DSV41_PREFILL_INDEX_NATIVE.get()
        )
        keys = [None] * len(rows)
        if native:
            padded = [
                F.pad(tile, (0, PREFILL_INDEX_ROWS - tile.numel()), value=-1) if tile.numel() < PREFILL_INDEX_ROWS else tile
                for tile in rows
            ]
            decoded = []
            for start in range(0, len(padded), 128):
                block = torch.stack(padded[start : start + 128])
                decoded.extend(ops.index_keys(self.cache.index, self.shared.table(), block, self.ratio).unbind(0))
            # A short last tile pads only to the next multiple of 128 in ``_scores``; keep that many key rows.
            keys = [
                key[: tile.numel() + (-tile.numel()) % 128] for key, tile in zip(decoded, rows)
            ]
        tiles = list(zip(rows, keys))
        self.shared.prefill_keys = (self.index_source, tiles)
        return tiles

    def _candidate_reindex(self, positions, rows, q, weights):
        """Reindex a prefill chunk by scoring only each query's candidate rows (candidate blocks x 8).

        Past the candidate count the shared table (``_shared_reindex``) scores every source row for every query, and
        the source grows with the context: a 600k-token prompt ran at ~300 tokens/s against ~500 at 150k
        (SERVING_PERFORMANCE.md 437).  Each query's own candidates are decoded with ``index_keys`` (one query's
        2048 rows per batch row), multiplied by a BF16 ``bmm`` and reduced with ``index_reduce``, so the cost per
        query is fixed.  The candidate order and the tile-by-tile top-k merge are the shared path's.
        """
        count = ((positions + 1) // self.ratio).unsqueeze(-1)
        columns = rows.shape[-1]
        if columns % PREFILL_INDEX_ROWS:
            rows = F.pad(rows, (0, (-columns) % PREFILL_INDEX_ROWS), value=-1)
        tiles = rows.shape[-1] // PREFILL_INDEX_ROWS
        # Masked once for the chunk, and the rows laid out tile-major once, so each tile below is a contiguous view.
        # The loop was ~14 eager launches a tile (a copy, the mask, and a top-k merge of six), ~112 per 64-query
        # batch, and the reindex was ~110 s of a 150k-token prefill (SERVING_PERFORMANCE.md 444); now each tile is
        # the three scoring launches and each batch takes one top-k over all its candidates.  The selected set is
        # the same top-k; only an exact tie at its boundary could resolve differently.
        invalid = (rows < 0) | (rows >= count)
        # The visible source keys, decoded once per forward (``_prefill_keys``); each query's candidates are gathered
        # from them.  ``index_keys`` decoded every candidate of every query from the packed cache: 0.84 ms per 64 x 2048
        # block rows against 0.09 ms for the gather of the same, bit-identical keys (SERVING_PERFORMANCE.md 447).  An
        # invalid candidate gathers a clamped row; its score is masked below.
        tiles_keys = [keys for _, keys in self._prefill_keys(positions, q)]
        if any(keys is None for keys in tiles_keys):
            raise ValueError("candidate reindex needs the decoded source keys (SGLANG_HPU_DSV41_PREFILL_INDEX_NATIVE)")
        table = torch.cat(tiles_keys, 0)
        by_tile = (
            rows.reshape(rows.shape[0], tiles, PREFILL_INDEX_ROWS)
            .transpose(0, 1)
            .clamp(0, table.shape[0] - 1)
            .long()
            .contiguous()
        )
        selected = []
        for first in range(0, positions.numel(), REINDEX_QUERY_BATCH):
            last = min(first + REINDEX_QUERY_BATCH, positions.numel())
            batch_q, batch_weights = q[first:last].contiguous(), weights[first:last].contiguous()
            scores = torch.cat(
                [
                    ops.index_reduce(
                        torch.bmm(
                            batch_q,
                            table.index_select(0, by_tile[tile, first:last].flatten())
                            .reshape(last - first, PREFILL_INDEX_ROWS, INDEX_HEAD_DIM)
                            .transpose(1, 2),
                        ),
                        batch_weights,
                    )
                    for tile in range(tiles)
                ],
                -1,
            ).masked_fill(invalid[first:last], -torch.inf)
            _, offsets = scores.topk(min(SEARCH_MIN_ROWS, scores.shape[-1]), dim=-1, sorted=False)
            selected.append(rows[first:last].gather(1, offsets))
        return torch.cat(selected, 0)

    def _shared_reindex(self, positions, rows, q, weights):
        """Reindex a prefill chunk from one shared score table (1Cat's ``shared_reindex``).

        A reindex layer scores each query's candidate rows (candidate blocks x 8, up to 16384 per query) with a
        per-query key gather and FP4 unpack; at a 1024-2048-row search that was ~4.5 s of a 1024-token prompt
        (SERVING_PERFORMANCE.md 428).  Here every query is scored once against all source rows, with the shared
        source tile path, and each query's candidate rows read their scores from that table.  The candidate order
        and the tile-by-tile top-k merge are the streamed path's, so ties resolve as before.
        """
        tiles = self._prefill_keys(positions, q)
        common = torch.cat(
            [
                self._scores(positions, rows, q, weights, key_tile=keys)
                for rows, keys in tiles
            ],
            -1,
        )
        # The table covers the visible tiles; a candidate past them is invisible and masked like any other.
        source_rows = common.shape[-1]
        best_scores = best_rows = None
        for start in range(0, rows.shape[-1], PREFILL_INDEX_ROWS):
            current = rows[:, start : start + PREFILL_INDEX_ROWS]
            scores = common.gather(1, current.clamp(0, source_rows - 1).long())
            scores = scores.masked_fill((current < 0) | (current >= source_rows), -torch.inf)
            best_scores, best_rows = self._merge_topk(best_scores, best_rows, scores, current, SEARCH_MIN_ROWS)
        return best_rows

    def _select(
        self, value, qr, positions, *, buffer_start=0, prepared=None, prefill=False, completion=None
    ):
        count, tokens = (positions + 1) // self.ratio, positions.numel()
        base = self.shared.selection_base + buffer_start
        target = slice(base, base + tokens)
        if not self.owns_index:
            return self.selection.indices[target]
        if (
            self.runtime_indexer
            and tokens == 1
            and not prefill
            and self.search_length // self.ratio > SEARCH_MIN_ROWS
        ):
            from sglang.srt.hardware_backend.hpu.dsv4.indexer import (
                runtime_index_select,
            )

            q, weights = (
                self._prepare_index_queries(value, qr, positions)
                if prepared is None
                else prepared
            )
            pool = (
                self.shared.index_candidates_unused
                if self.shared.candidate_pool is None
                else self.shared.candidate_pool[target].contiguous()
            )
            decoded_hot = (
                self._mirror("decoded_index_hot")
                if (
                    self.ratio in (1, 2)
                    and self.search_length == INDEX_MME_HOT_TOKENS
                    and self._mirror("decoded_index_hot") is not None
                )
                else None
            )
            indices, blocks = runtime_index_select(
                q.contiguous(),
                weights.contiguous(),
                self.cache.index,
                self.shared.table(),
                positions.to(torch.int32).contiguous(),
                pool,
                completion=completion,
                ratio=self.ratio,
                capacity=self.length // self.ratio,
                reindex=self.layer > self.candidate_source,
                publish_candidates=self.layer == self.candidate_source,
                decoded_hot=decoded_hot,
                ordered_candidates=True,
            )
            if blocks is not None:
                self.shared.candidate_pool[target].copy_(blocks)
            self.selection.indices[target].copy_(indices)
            return self.selection.indices[target]
        if self.search_length // self.ratio <= SEARCH_MIN_ROWS:
            indices = self.compressed_offsets.unsqueeze(0).expand(tokens, -1)
            indices = torch.where(indices < count.unsqueeze(-1), indices, -1)
            if self.layer == self.candidate_source:
                # Downstream Reindex layers consume the candidate source's
                # published blocks, so keep the pool current even when this
                # layer's own selection stays on the static window.
                blocks = torch.arange(
                    self.shared.candidate_pool.shape[-1],
                    device=positions.device,
                    dtype=torch.int32,
                ).expand(tokens, -1)
                self.shared.candidate_pool[target].copy_(
                    torch.where(blocks * 8 < count.unsqueeze(-1), blocks, -1)
                )
        else:
            if self.layer > self.candidate_source:
                blocks = self.shared.candidate_pool[target]
                rows = blocks.unsqueeze(-1) * 8 + torch.arange(
                    8, device=positions.device, dtype=torch.int32
                )
                rows = torch.where(blocks.unsqueeze(-1) >= 0, rows, -1).flatten(1)
            else:
                rows = self.shared.row_ids(0, self.search_length // self.ratio, positions.device)
                if prefill:
                    # Whole tiles past the chunk's visible prefix are masked for every query: a skipped tile could
                    # only have filled top-k slots of a query with fewer visible rows than the width, and those
                    # become -1 below either way.  The slice keeps every tile's shape (SERVING_PERFORMANCE.md 446).
                    rows = rows[: self.shared.visible_source_rows(self.ratio, rows.numel())]
            q, weights = (
                self._prepare_index_queries(value, qr, positions)
                if prepared is None
                else prepared
            )
            from sglang.srt.environ import envs

            if (
                rows.ndim == 2
                and positions.numel() > NATIVE_WORK_TOKENS
                and envs.SGLANG_HPU_DSV41_PREFILL_SHARED_REINDEX.get()
            ):
                indices = (
                    self._candidate_reindex(positions, rows, q, weights)
                    if self.search_length // self.ratio > rows.shape[-1]
                    else self._shared_reindex(positions, rows, q, weights)
                )
                candidate_scores = candidate_blocks = None
            else:
                indices, candidate_scores, candidate_blocks = self._stream_topk(
                    positions,
                    rows,
                    q,
                    weights,
                    collect_blocks=self.layer == self.candidate_source,
                )
            if self.layer == self.candidate_source:
                valid = candidate_scores > -torch.inf
                candidate_blocks = torch.where(valid, candidate_blocks, -1).to(
                    torch.int32
                )
                candidate_blocks = F.pad(
                    candidate_blocks,
                    (
                        0,
                        self.shared.candidate_pool.shape[-1]
                        - candidate_blocks.shape[-1],
                    ),
                    value=-1,
                )
                self.shared.candidate_pool[target].copy_(candidate_blocks)
            indices = torch.where(
                (indices >= 0) & (indices < count.unsqueeze(-1)), indices, self.length
            )
            indices = indices.sort(-1).values
            indices = torch.where(indices < self.length, indices, -1).int()
        self.selection.indices[target].copy_(indices)
        return self.selection.indices[target]

    def _selection_share(self, rows: int) -> Tuple[int, int]:
        """This TP rank's rows of a prefill chunk's selection, or all of them.

        Every rank holds all index heads (``index_shards`` reproduces the TP2 sum order locally), so both computed the
        same selection for every row; the reindex alone was ~50 s of a 150k-token prefill (SERVING_PERFORMANCE.md
        445).  Each rank now selects its share of the rows and one all-gather of the int32 indices fills the rest.
        The candidate source splits too, and its published candidate pool is gathered with its indices: it is the
        ratio-1 full scan, the largest selection past 512k (a 1M-token prefill took 897 s, SERVING_PERFORMANCE.md 446).
        """
        from sglang.srt.distributed.parallel_state import get_tp_group

        world = get_tp_group().world_size
        if world == 1 or rows < world * PREFILL_ATTN_TOKENS:
            return 0, rows
        share = -(-rows // world)
        rank = get_tp_group().rank_in_group
        return min(rows, rank * share), min(rows, (rank + 1) * share)

    def _gather_selection(self, rows: int, first: int, last: int) -> None:
        from sglang.srt.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        share = -(-rows // group.world_size)
        base = self.shared.selection_base
        buffers = [self.selection.indices]
        if self.layer == self.candidate_source:
            buffers.append(self.shared.candidate_pool)
        for buffer in buffers:
            local = buffer[base + first : base + last]
            if last - first < share:
                local = F.pad(local, (0, 0, 0, share - (last - first)), value=-1)
            buffer[base : base + rows].copy_(group.all_gather(local.contiguous(), dim=0)[:rows])

    def _prefill_selections(self, value, qr, positions, prepared):
        if not self.ratio:
            return None
        if not self.owns_index:
            return self._select(value, qr, positions, prepared=prepared, prefill=True)
        rows = positions.numel()
        first, last = self._selection_share(rows)
        if self.layer <= self.candidate_source:
            if (first, last) == (0, rows):
                return self._select(value, qr, positions, prepared=prepared, prefill=True)
            self._select(
                value[first:last],
                qr[first:last],
                positions[first:last],
                buffer_start=first,
                prepared=None if prepared is None else (prepared[0][first:last], prepared[1][first:last]),
                prefill=True,
            )
            self._gather_selection(rows, first, last)
            return self.selection.indices[self.shared.selection_base : self.shared.selection_base + rows]
        # Each query's reindex is independent of the others; the sub-chunk only bounds the shared score table
        # (``_shared_reindex``: rows x source rows in FP32) to REINDEX_SCORE_ELEMENTS.  A fixed 128 rows meant 16 passes
        # over every source tile for a 2048-row chunk, the largest eager launch count of the prefill
        # (SERVING_PERFORMANCE.md 435).
        # Past the candidate count each query scores only its candidates (``_candidate_reindex``).
        scored = max(min(self.search_length // self.ratio, INDEX_BLOCK_TOPK * 8), 1)
        step = max(PREFILL_ATTN_TOKENS, REINDEX_SCORE_ELEMENTS // scored // PREFILL_ATTN_TOKENS * PREFILL_ATTN_TOKENS)
        for start in range(first, last, step):
            stop = min(start + step, last)
            current = (
                (prepared[0][start:stop], prepared[1][start:stop])
                if prepared is not None
                else None
            )
            self._select(
                value[start:stop],
                qr[start:stop],
                positions[start:stop],
                buffer_start=start,
                prepared=current,
                prefill=True,
            )
        if (first, last) != (0, rows):
            self._gather_selection(rows, first, last)
        return self.selection.indices[self.shared.selection_base : self.shared.selection_base + rows]

    # ------------------------------------------------------------------
    # Output projection and attention
    # ------------------------------------------------------------------

    def project_output(self, value: torch.Tensor) -> torch.Tensor:
        if self.weights.wo_a_scale is not None:
            # 1Cat's selection: the wide kernel serves 16-row lanes, so it takes 16 rows or more.
            operation = (
                ops.woa_fp8_roundtrip_wide
                if value.shape[0] >= 16
                else ops.woa_fp8_roundtrip
            )
            return operation(value, self.weights.wo_a, self.weights.wo_a_scale)
        weight = self.weights.wo_a
        grouped = (
            weight
            if self.weights.wo_a_gemm_layout
            else weight.reshape(self.groups, 1024, -1)
        )
        return self._grouped_projection(value, grouped)

    def _grouped_projection(
        self, value: torch.Tensor, grouped: torch.Tensor
    ) -> torch.Tensor:
        """Project ``[T, groups, D]`` through ``[groups, 1024, D]`` to ``[T, groups*1024]``.

        Written as one ``matmul`` per group instead of the ``einsum`` this used
        to be.  ``torch.einsum`` is a *decomposition* - under ``dynamic=True``
        AOTAutograd expands ``"tgd,grd->tgr"`` into an ``unsqueeze``/``permute``
        chain whose trailing ``aten.view`` nodes carry *graph SymInts* as their
        target shape (``view(..., [1, arg2_1, arg0_1])``), where the static
        ``dynamic=False`` trace gets literal ``[1, 193, 4096]``.  Gaudi's recipe
        builder folds that ``permute``+``view`` pair into one ``Reshape`` and
        resolves the symbolic target to the wrong element count, which is the
        prefill capture's first-run
        ``Reshape doesnt support change in number of elements:
        [193, 1, 1, 4096] Size of output: [193, 1, 1024]`` failure.

        A per-group ``matmul`` has no ``permute`` at all and the only reshape
        left is the constant weight's ``reshape(groups, 1024, -1)``, whose
        target is ``-1`` rather than a SymInt.  The group-major layout matches
        ``einsum(...).flatten(1)``, and the arithmetic is the same reduction -
        but it is a *different kernel*, so it agrees with the einsum only to
        within a bf16 ulp or two rather than bit for bit: ``mm`` and a
        batch-1 ``bmm`` block the 1024-wide reduction differently, and the
        device build differs by up to one bf16 ulp on a 193-row prefill
        (``test/registered/unit/test_gaudi_v41_prefill_graph.py``).  The plan's
        gate is "<= ~2 bf16 ulp", which this meets; decode (``T == 1``) and
        prefill agree with each other exactly, because they run the same one.
        """
        if self.groups == 1:
            return value[:, 0] @ grouped[0].transpose(0, 1)
        projected = [
            value[:, group] @ grouped[group].transpose(0, 1)
            for group in range(self.groups)
        ]
        return torch.cat(projected, dim=1)

    def project_output_consumer(self, value: torch.Tensor) -> torch.Tensor:
        if self.weights.wo_b_scale is not None:
            return ops.dense_fp8(value, self.weights.wo_b, self.weights.wo_b_scale)
        return F.linear(value, self.weights.wo_b)

    def _finish_output(self, output, positions, prefill=False):
        output = self._rope(output, positions, inverse=True)
        output = output.reshape(-1, self.groups, self.heads // self.groups * HEAD_DIM)
        if (
            prefill
            and self.prefill_output_projection
            and NATIVE_WORK_TOKENS < output.shape[0] <= WORK_TOKENS
            and self.weights.wo_a_scale is not None
            and self.weights.wo_b_scale is not None
        ):
            # ``prefill`` is this method's flag here, so the module is reached under its other name.
            partial = prefill_regions.prefill_output_projection(
                output,
                self.weights.wo_a,
                self.weights.wo_a_scale,
                self.weights.wo_b,
                self.weights.wo_b_scale,
            )
            return self.reduce(partial)
        return self.reduce(self.project_output_consumer(self.project_output(output)))

    def _output(self, query, cache, indices, positions, *, decode=False, finish=True):
        # The sink is built at n_local_heads, but the DSpark draft pads its query
        # to _PAD_NUM_HEADS and the native kernel asserts the two agree.  The
        # padding is done per call rather than in the weight because this
        # orchestrator serves both the target's unpadded calls and the draft's
        # padded ones (STEP_LATENCY_NOTES.md 6.268-6.271).
        sink = self.weights.attn_sink
        if sink.shape[0] < query.shape[1]:
            sink = torch.nn.functional.pad(
                sink, (0, query.shape[1] - sink.shape[0])
            )
        output = ops.sparse_mla(
            query, cache, indices, sink, self.scale
        )
        return self._finish_output(output, positions) if finish else output

    def _prefill_sparse(self, query, cache, indices):
        from sglang.srt.environ import envs

        if envs.SGLANG_HPU_DSV41_PREFILL_MLA_BMM.get():
            return prefill.sparse_prefill_mla(
                query, cache, indices, self.weights.attn_sink.float(), self.scale
            )
        return ops.sparse_mla(query, cache, indices, self.weights.attn_sink, self.scale)

    def _prefill_attention(self, value, qr, query, kv, positions):
        decoded = (
            self.decoded_kv_state
            and self.ratio in (1, 2)
            and self.search_length // self.ratio <= self._mirror("decoded_main").shape[0]
        )
        if self.ratio and self.owns_kv:
            self._compress(value, positions, decoded=decoded)
        prepared = (
            self._prepare_index_queries(value, qr, positions)
            if self.ratio and self.owns_index
            else None
        )
        selected = self._prefill_selections(value, qr, positions, prepared)
        if self.shared.prefill_window is None:
            self.shared.prefill_window = prefill.prefill_window_layout(
                positions, self.window_offsets, self.swa.shape[0]
            )
        prefix_rows = None
        if self.shared.slotted:
            # The prefix window in the precision the chunk's own tokens have: bf16 rows from the store by the prefix
            # tokens' SWA slots, not the ring's fp8 codec - a prefix hit or a chunk continuation attended to packed
            # rows where a single chunk attends to bf16 ones, and decoded differently (SERVING_PERFORMANCE.md 485).
            prefix_rows = self.shared.swa_store[self.layer - self.shared.layer_start].index_select(
                0, self.shared.extend_prefix_slots[: self.window - 1]
            )
        cache, indices = prefill.prefill_swa_workspace(
            kv,
            positions,
            self.swa,
            self.window_offsets,
            self._decoded_swa() if decoded else None,
            self.decoded_swa_offset if decoded else 0,
            self.shared.prefill_window,
            prefix_rows,
        )
        if self.shared.slotted:
            # Pad rows of a padded chunk carry slot 0, the pool's own dummy slot.
            self._store_swa_rows(kv, self.shared.extend_swa_slots[: kv.shape[0]])
        if self.ratio:
            # The source's owner writes it in ``_compress`` above, before any layer that reuses it runs, so the first
            # layer to reach a source in a forward decodes it and the rest of that forward reads the same rows.
            main = self.shared.prefill_main.get(str(self.kv_source))
            if main is None:
                logical = self.shared.row_ids(0, self.search_length // self.ratio, value.device)
                main = prefill.prefill_main_decoded(
                    self.cache.main, self.shared.table(), logical, self.ratio
                )
                self.shared.prefill_main[str(self.kv_source)] = main
            from sglang.srt.environ import envs

            if envs.SGLANG_HPU_DSV41_PREFILL_MLA_BMM.get():
                output = prefill.sparse_prefill_mla_split(
                    query, cache, indices, main, selected, self.weights.attn_sink.float(), self.scale
                )
                return self._finish_output(output, positions, prefill=True)
            cache, indices = prefill.prefill_main_workspace(main, cache, indices, selected)
        output = self._prefill_sparse(query, cache, indices)
        return self._finish_output(output, positions, prefill=True)

    def _store_swa_rows(self, kv: torch.Tensor, slots: torch.Tensor) -> None:
        """Keep these tokens' bf16 SWA rows by their SGLang SWA slots (``Dsv41SharedState.swa_store``).

        What a prefix hit restores into a new request's ring; the ring itself is one request's and position-indexed,
        so it carries nothing across requests (SERVING_PERFORMANCE.md 469).
        """
        store = self.shared.swa_store[self.layer - self.shared.layer_start]
        store.index_copy_(0, slots, kv.to(store.dtype))

    def _completion_key(self, row: int) -> str:
        return str(self.kv_source) if row == 0 else f"{self.kv_source}:{row}"

    def forward(self, value: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run one C1 prefill or decode step over ``value`` (the hidden row).

        With slots a step's requests run in turn, each over its own working row of the state (``Dsv41SharedState
        .load_rows``): a decode step's rows are one request each (``step_rows``); an extend is one request.
        """
        if not self.shared.slotted:
            return self._log_layer_output(self._forward_request(value, positions), value, positions)
        rows = self.shared.step_rows
        cursor = self.shared.cursor
        if rows == 0:
            cursor["row"] = 0
            output = self._forward_request(value, positions)
        else:
            if value.shape[0] != rows:
                raise ValueError(f"slotted decode step has {value.shape[0]} rows for {rows} requests")
            outputs = []
            # One q/kv projection for all rows.  Projected one row at a time inside the step graph, two rows' GEMMs
            # on the shared weight are sliced together by the graph compiler and round differently from the same
            # row alone; the batched GEMM gives each row its one-row result (SERVING_PERFORMANCE.md 513).
            query_inputs, kv_inputs = self._project_qkv_input(value)
            # The native q and kv projections take every row in one call too (1-64 and up to 512 rows); the per-row
            # path would call them once a row, and the compiler schedules those per-row nodes one after another.
            needs_index_query = self.ratio and self.owns_index and self.search_length // self.ratio > SEARCH_MIN_ROWS
            fused_query_rows = self.fused_norm and self.weights.wq_b_scale is not None and not needs_index_query
            # One query projection for all rows: a row at a time read ``wq_b`` (~80 MB) once a row a layer.
            query_norms = None
            if fused_query_rows:
                queries = self.project_query_input(query_inputs, positions)
            else:
                query_norms = rms_norm(query_inputs, self.weights.q_norm, self.eps)
                queries = self.project_query(query_norms, positions)
            kvs = (
                ops.kv_norm_rope(kv_inputs, self.weights.kv_norm, positions, self._rotary_native_table(self._rotary_length()), self.eps)
                if self.fused_norm
                else None
            )
            from sglang.srt.environ import envs

            defer_mla = bool(self.ratio) and envs.SGLANG_HPU_DSV41_MLA_ROWS.get()
            for row in range(rows):
                cursor["row"] = row
                outputs.append(
                    self._forward_request(
                        value[row : row + 1],
                        positions[row : row + 1],
                        row,
                        finish=False,
                        qkv_input=(query_inputs[row : row + 1], kv_inputs[row : row + 1]),
                        projected=(
                            queries[row : row + 1] if queries is not None else None,
                            kvs[row : row + 1] if kvs is not None else None,
                        ),
                        defer_mla=defer_mla,
                        query_norm=query_norms[row : row + 1] if query_norms is not None else None,
                    )
                )
            cursor["row"] = None
            if defer_mla:
                outputs = self._mla_rows(outputs, positions)
                if hpu_layer_tap.BUF is not None:
                    # The per-row path taps its MLA output in ``_forward_request``; the deferred rows tap theirs here.
                    for row in range(rows):
                        hpu_layer_tap.write_row(self.layer, 8, row, outputs[row : row + 1])
            else:
                outputs = torch.cat(outputs, 0)
            # One output projection and one reduce for the batch: an exchange per row per layer grew the step's
            # collective count past what the prepared plan can place (SERVING_PERFORMANCE.md 469).
            output = self._finish_output(outputs, positions)
        cursor["row"] = None
        return self._log_layer_output(output, value, positions)

    def _mla_rows(self, outputs, positions: torch.Tensor) -> torch.Tensor:
        """The step's deferred MLAs.  When every row took the decoded path, one native op runs them all, reading each
        row's own caches in place (``ops.mla_rows``, 515); a step whose rows disagree (a row past the decoded mirror's
        reach takes the packed path) runs its deferred rows one by one, as the per-row op did."""
        deferred = [entry for entry in outputs if isinstance(entry, DeferredMla)]
        if len(deferred) == len(outputs) and len(outputs) > 1:
            main_rows = {entry.main.shape[0] for entry in deferred}
            if len(main_rows) != 1:
                raise RuntimeError(f"SGLANG_HPU_DSV41_MLA_ROWS: decoded mirrors of different sizes {main_rows}")
            return ops.mla_rows(
                [entry.query for entry in deferred],
                [entry.swa for entry in deferred],
                [entry.main for entry in deferred],
                [entry.indices for entry in deferred],
                [entry.lengths for entry in deferred],
                [entry.swa_completion for entry in deferred],
                [entry.main_completion for entry in deferred],
                self.weights.attn_sink,
                self.scale,
                self.decoded_swa_offset,
                main_rows.pop(),
                SWA_ROWS,
            )
        return torch.cat(
            [
                ops.mla(
                    entry.query, entry.swa, entry.main, entry.indices, self.weights.attn_sink, self.scale,
                    entry.lengths, entry.swa_completion, entry.main_completion, self.decoded_swa_offset,
                    entry.main.shape[0], SWA_ROWS,
                )
                if isinstance(entry, DeferredMla)
                else entry
                for entry in outputs
            ],
            0,
        )

    def _log_layer_output(
        self, output: torch.Tensor, value: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """``SGLANG_HPU_DSV4_DEBUG_LAYER_OUT``: append this layer's decode output statistics, one JSON line.

        Keyed by ``(forward, layer)`` so two builds' files compare row for row.  A difference that starts at one
        layer is a read of the wrong bytes; one that is already present in the first layer is upstream of it, and a
        uniform small difference everywhere is rounding (SERVING_PERFORMANCE.md 463).
        """
        from sglang.srt.environ import envs

        path = envs.SGLANG_HPU_DSV4_DEBUG_LAYER_OUT.get()
        if not path:
            return output
        import json

        if value.shape[0] != 1:
            # An extend: the rows at positions 128 and 169 (a fresh 170-token prompt against its 128-token prefix hit).
            start = int(positions[0])
            with open(path, "a") as handle:
                for position in (128, 169):
                    index = position - start
                    if 0 <= index < output.shape[0]:
                        stats = output[index].detach().float()
                        handle.write(json.dumps({
                            "step": int(self.shared.step_index), "mode": "extend", "position": position,
                            "layer": int(self.layer), "sum": round(float(stats.sum().item()), 6),
                            "absmax": round(float(stats.abs().max().item()), 6),
                            "head": [round(float(v), 6) for v in stats.flatten()[:4].tolist()],
                        }) + "\n")
            return output
        stats = output.detach().float()
        record = {
            "step": int(self.shared.step_index),
            # The token position, so a request's forwards are identifiable by position and not by a per-process
            # counter: a warmup that batches several requests (slots on) dumps fewer forwards than one that does not.
            "position": int(positions[0]),
            "layer": int(self.layer),
            "sum": round(float(stats.sum().item()), 6),
            "absmax": round(float(stats.abs().max().item()), 6),
            "head": [round(float(v), 6) for v in stats.flatten()[:4].tolist()],
        }
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        return output

    def _forward_request(
        self,
        value: torch.Tensor,
        positions: torch.Tensor,
        row: int = 0,
        finish: bool = True,
        qkv_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        projected: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
        defer_mla: bool = False,
        query_norm: Optional[torch.Tensor] = None,
    ):
        """One request's step; ``row`` is its row of the step's selection buffers.

        With ``finish=False`` a decode row returns its raw attention output (``[1, heads, HEAD_DIM]``) and the caller
        finishes the batch's rows together (``forward``).
        """
        prefill_step = value.shape[0] > NATIVE_WORK_TOKENS
        # ``qkv_input``: this row's slice of the step's batched projection (``forward``, 513).
        query_input, kv_input = qkv_input if qkv_input is not None else self._project_qkv_input(value)
        needs_index_query = (
            self.ratio
            and self.owns_index
            and self.search_length // self.ratio > SEARCH_MIN_ROWS
        )
        fused_query_norm = (
            not prefill_step
            and value.shape[0] == 1
            and self.fused_norm
            and self.weights.wq_b_scale is not None
            and not needs_index_query
        )
        if fused_query_norm:
            qr = None
            # ``projected[0]``: this row's slice of the step's batched native projection (``forward``).
            query = (
                projected[0]
                if projected is not None and projected[0] is not None
                else self.project_query_input(query_input, positions)
            )
        else:
            # ``query_norm`` / ``projected[0]``: this row's slices of the step's batched norm and query projection.
            qr = query_norm if query_norm is not None else rms_norm(query_input, self.weights.q_norm, self.eps)
            query = (
                projected[0]
                if projected is not None and projected[0] is not None
                else self.project_query(qr, positions)
            )
        kv = (
            projected[1]
            if projected is not None and projected[1] is not None
            else self.project_kv(kv_input, positions, decode=not prefill_step)
        )
        if prefill_step:
            _r = self._prefill_attention(value, qr, query, kv, positions)
            return _r
        decoded = (
            self.decoded_kv_state
            and self.ratio in (1, 2)
            and self.search_length // self.ratio <= self._mirror("decoded_main").shape[0]
        )
        completion = None
        if decoded and value.shape[0] == 1:
            # Timing ablations of a decode row's pieces (SERVING_PERFORMANCE.md 515): same shapes, wrong answers.
            completion = ops.swa_paged_decoded_write(
                self.swa,
                kv,
                positions,
                self._decoded_swa(),
                self.decoded_swa_offset,
            )
        elif self.shared.slotted and value.shape[0] == 1 and self.ratio and self.decoded_kv_state:
            # The native ring write, as on the decoded path: an ``aten`` in-place write into the ring failed the recipe
            # launch once the ring was a slot's ("update_patching_table", SERVING_PERFORMANCE.md 457).  It writes the
            # decoded mirror row too, which this path does not read (``_sticky_decode_bucket``).
            #
            # Only for a ratio layer: its attention is ``ops.mla``, which takes this write's completion and is ordered
            # by it.  A ratio-0 layer attends through ``ops.sparse_mla``, which has no completion to take, so a native
            # write there would race the read of the row it wrote - and a ratio-0 layer reads the ring it just wrote
            # for the current token's own key.  Those two layers keep the ``aten`` write below, which the stream
            # orders (SERVING_PERFORMANCE.md 463).
            ops.swa_paged_decoded_write(self.swa, kv, positions, self._decoded_swa(), self.decoded_swa_offset)
        else:
            packed_swa = pack_swa(kv)
            ring = positions.remainder(SWA_ROWS).long()
            self.swa.index_copy_(0, ring, packed_swa)
            if decoded:
                self._decoded_swa().index_copy_(
                    0, ring + self.decoded_swa_offset, unpack_swa(packed_swa)
                )
        if self.shared.slotted and self.shared.swa_store_after_step and self.shared.step_rows > 0:
            # Staged for the store; ``commit_step_swa_rows`` writes it after the step (SERVING_PERFORMANCE.md 504).
            self.shared.step_swa_rows[self.layer - self.shared.layer_start, row : row + 1].copy_(
                kv.to(self.shared.step_swa_rows.dtype)
            )
        elif self.shared.slotted:
            # A decode rows slot, or a short prompts (up to NATIVE_WORK_TOKENS tokens take this branch).
            self._store_swa_rows(
                kv,
                self.shared.step_swa_slots[row : row + 1]
                if value.shape[0] == 1
                else self.shared.extend_swa_slots[: value.shape[0]],
            )
        window = (
            positions.unsqueeze(-1) - self.window + 1 + self.window_offsets.unsqueeze(0)
        )
        indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1).int()
        cache = None
        main_done = None
        if self.ratio:
            if self.owns_kv:
                main_done = self._compress(value, positions, decoded)
                if main_done is not None:
                    # Publish it for the layers that reuse this cache; they cannot write it themselves.
                    self.shared.main_completion[self._completion_key(row)] = main_done
            elif decoded:
                main_done = self.shared.main_completion.get(self._completion_key(row))
            # The step's own index row is written in place by the compressor (``fp4_paged_decoded_write``),
            # invisibly to torch; the scores must be ordered after that write (518).
            selected = self._select(value, qr, positions, buffer_start=row, completion=main_done)
            if hpu_layer_tap.BUF is not None and decoded and value.shape[0] == 1:
                hpu_layer_tap.write_row(self.layer, 6, row, query)
                hpu_layer_tap.write_row(self.layer, 7, row, selected)
            if decoded and value.shape[0] == 1:
                _, attention_indices, lengths = ops.prefix_layout(
                    selected, positions, self.shared.table(), self.ratio
                )
                if defer_mla:
                    # The step runs every row's MLA in one op (``forward``); nothing of this row is lost.
                    return DeferredMla(
                        query, self._decoded_swa(), self._mirror("decoded_main"), attention_indices, lengths,
                        completion, main_done,
                    )
                output = ops.mla(
                    query,
                    self._decoded_swa(),
                    self._mirror("decoded_main"),
                    attention_indices,
                    self.weights.attn_sink,
                    self.scale,
                    lengths,
                    completion,
                    main_done,
                    self.decoded_swa_offset,
                    self._mirror("decoded_main").shape[0],
                    SWA_ROWS,
                )
                if hpu_layer_tap.BUF is not None:
                    hpu_layer_tap.write_row(self.layer, 8, row, output)
                return self._finish_output(output, positions) if finish else output
            physical = self.shared.physical_rows(selected.clamp_min(0), self.ratio)
            packed = self.cache.main.index_select(0, physical.flatten().long())
            cache = torch.cat((unpack_swa(self.swa), unpack_fp4(packed)), 0)
            offset = torch.arange(
                selected.numel(), device=value.device, dtype=torch.int32
            ).reshape(selected.shape)
            indices = torch.cat(
                (indices, torch.where(selected >= 0, offset + SWA_ROWS, -1)), -1
            )
        if cache is None:
            cache = unpack_swa(self.swa)
        return self._output(query, cache, indices, positions, decode=True, finish=finish)

    def forward_preprojected(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        qr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one step over an already-projected query and KV.

        The DeepSeek-V4.1 Gaudi backend refuses the generic pre-projected MLA
        forward pass (dsv4_backend.py:650-668) because ``forward`` derives Q and
        KV from the layer's own hidden row.  The DSpark draft is not that shape
        of computation - its KV comes from the *target's* hidden states - so it
        projects Q and KV itself and needs an entry that takes them
        (STEP_LATENCY_NOTES.md 6.240-6.244).
        """
        assert self.ratio == 0, (
            "forward_preprojected is only valid for a ratio-0 layer: inside "
            "`if self.ratio:` the body passes `value` to _compress and _select, "
            "which read the hidden row, and a caller holding pre-projected "
            "query/KV may not have kept that coherent."
        )
        prefill_step = value.shape[0] > NATIVE_WORK_TOKENS
        if prefill_step:
            return self._prefill_attention(value, qr, query, kv, positions)
        # _pack_swa_torch, not pack_swa: the latter prefers the native
        # custom_deepseek_v41_swa_pack_bf16_gaudi2 op on HPU, whose result does not
        # materialise - the defect 6.222 fixed in the draft's store, recurring here
        # because this entry point is new (STEP_LATENCY_NOTES.md 6.222, 6.235).
        packed_swa = _pack_swa_torch(kv)
        ring = positions.remainder(SWA_ROWS).long()
        self.swa.index_copy_(0, ring, packed_swa)
        window = (
            positions.unsqueeze(-1) - self.window + 1 + self.window_offsets.unsqueeze(0)
        )
        indices = torch.where(window >= 0, window.remainder(SWA_ROWS), -1).int()
        # The raw attention output, not self._output: that applies _finish_output,
        # whose output projection collapses to the model-facing 2-D hidden, while
        # the draft applies its own projection and therefore needs the per-head
        # 3-D result.  This is what _prefill_sparse returns for the same reason
        # (STEP_LATENCY_NOTES.md 6.271-6.272).
        sink = self.weights.attn_sink
        if sink.shape[0] < query.shape[1]:
            sink = torch.nn.functional.pad(
                sink, (0, query.shape[1] - sink.shape[0])
            )
        unpacked = unpack_swa(self.swa)
        out = ops.sparse_mla(query, unpacked, indices, sink, self.scale)
        return out

    def forward_batch(self, *args, **kwargs):
        raise NotImplementedError(
            "DeepSeek-V4.1 Gaudi supports the single-request (C1) profile only; "
            "batched CSA2 forward is not ported."
        )
