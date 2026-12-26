"""Paged GQA attention on Gaudi for models whose full-attention layers use the token-level ``MHATokenToKVPool``.

One plan a forward, shared by every attention layer: the KV rows of each request (``req_to_token``) padded to a bucket,
each query's absolute position (-1 for padding) and, for extend, where each token sits in the ``[B, Lq]`` padding. A
layer gathers its keys and values a block at a time and folds the blocks with an online softmax, so a 256K context
never materialises a full score matrix; all requests of the batch run as one batched matmul.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import numpy as np
import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.utils import is_hpu

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Keys a block of the online softmax; bounds the gathered K/V and the score tensor. Arbitrary, not tuned.
_KV_BLOCK = 4096
_MIN_BUCKET = 256
_MASKED = -1e30


def _bucket(length: int) -> int:
    """KV length padded to a power of two (at least 256) up to one KV block, then to four steps an octave in whole
    blocks: a 128K context is 20 shapes (each a compiled graph per batch size), each at most 25% padding."""
    if length <= _KV_BLOCK:
        return max(_MIN_BUCKET, 1 << max(0, length - 1).bit_length())
    step = max(_KV_BLOCK, 1 << (length.bit_length() - 3))
    return -(-length // step) * step


def bucket_lengths(limit: int) -> list[int]:
    """Every KV length bucket a context of up to ``limit`` tokens produces (what ahead-of-time compiles cover)."""
    return sorted({_bucket(n) for n in range(1, limit + 1)})


def _head_major(q: torch.Tensor, kv_heads: int) -> torch.Tensor:
    """``q`` [B, Lq, H, D] -> [B, KV heads, group * Lq, D]: a KV head's grouped queries are the rows of one matmul."""
    batch, q_len, heads, dim = q.shape
    group = heads // kv_heads
    return q.view(batch, q_len, kv_heads, group, dim).permute(0, 2, 3, 1, 4).reshape(batch, kv_heads, group * q_len, dim)


def _empty_state(qh: torch.Tensor, q_len: int, dim_v: int):
    """The online softmax's (running max, running sum, accumulator) before any key, [B, KVH, g, Lq, 1 or Dv]."""
    batch, kv_heads, rows, _ = qh.shape
    shape = (batch, kv_heads, rows // q_len, q_len)
    return (
        qh.new_full(shape + (1,), _MASKED, dtype=torch.float32),
        qh.new_zeros(shape + (1,), dtype=torch.float32),
        qh.new_zeros(shape + (dim_v,), dtype=torch.float32),
    )


def _attend_block_eager(
    qh: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    index: torch.Tensor,
    start,
    kv_len: torch.Tensor,
    q_pos: torch.Tensor,
    running_max: torch.Tensor,
    running_sum: torch.Tensor,
    acc: torch.Tensor,
    *,
    scaling: float,
):
    """Fold one KV block into the online softmax. ``index`` [B, block] holds the cache rows of absolute key positions
    ``start``.. (an int inside one graph; a 0-d tensor from the extend loop, so its blocks share one graph);
    ``q_pos`` [B, Lq], ``kv_len`` [B]. An FP8
    cache is read back in ``qh``'s dtype, its K scale folded into ``scaling``."""
    batch, kv_heads, rows_q, dim = qh.shape
    q_len = q_pos.shape[1]
    block = index.shape[1]
    rows = index.reshape(-1)
    keys = k_cache.index_select(0, rows).to(qh.dtype).view(batch, block, kv_heads, dim).transpose(1, 2)
    values = v_cache.index_select(0, rows).to(qh.dtype).view(batch, block, kv_heads, -1).transpose(1, 2)
    scores = torch.matmul(qh, keys.transpose(-1, -2)).float() * scaling
    scores = scores.view(batch, kv_heads, rows_q // q_len, q_len, block)
    key_pos = start + torch.arange(block, device=qh.device)
    valid = (key_pos <= q_pos[:, None, None, :, None]) & (key_pos < kv_len[:, None, None, None, None])
    scores = scores.masked_fill(~valid, _MASKED)
    new_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
    rescale = torch.exp(running_max - new_max)
    probs = torch.exp(scores - new_max)
    running_sum = running_sum * rescale + probs.sum(-1, keepdim=True)
    part = torch.matmul(probs.view(batch, kv_heads, rows_q, block).to(values.dtype), values)
    return new_max, running_sum, acc * rescale + part.view(acc.shape).float()


def _finish(acc: torch.Tensor, running_sum: torch.Tensor, *, v_scale: float, dtype: torch.dtype) -> torch.Tensor:
    """[B, KVH, g, Lq, Dv] accumulator -> [B, Lq, H * Dv]."""
    batch, _, _, q_len, _ = acc.shape
    out = (acc * (v_scale / running_sum)).to(dtype)
    return out.permute(0, 3, 1, 2, 4).reshape(batch, q_len, -1)


def _paged_attend_eager(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_index: torch.Tensor,
    kv_len: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    kv_heads: int,
    dim_v: int,
    scaling: float,
    v_scale: float,
) -> torch.Tensor:
    """``q`` [B, Lq, H, D] -> [B, Lq, H * Dv] over each request's KV rows, causal by absolute position, with every
    block in one graph (decode: its scores are [B, KVH, g, block]).

    Head-major matmuls: the token-major einsum this replaced cost 3x the gather (1.84 ms against 0.61 ms at 64
    requests x 2048 keys, measured)."""
    qh = _head_major(q, kv_heads)
    state = _empty_state(qh, q.shape[1], dim_v)
    for start in range(0, kv_index.shape[1], _KV_BLOCK):
        state = _attend_block_eager(
            qh, k_cache, v_cache, kv_index[:, start : start + _KV_BLOCK], start, kv_len, q_pos, *state,
            scaling=scaling,
        )
    return _finish(state[2], state[1], v_scale=v_scale, dtype=q.dtype)


# Gaudi2's E4M3 range: the bridge encodes float8_e4m3fn values from 256 up as 0x78, which it then reads back as inf.
_FP8_KV_MAX = 240.0


def _write_kv(k, v, k_cache, v_cache, loc, *, kv_heads: int, k_scale: float, v_scale: float) -> None:
    """This step's K/V into the cache rows ``loc``, divided by the layer's scales when the cache is FP8 (and kept
    within Gaudi2's E4M3 range, +-240)."""
    index = loc.long()
    k = k.reshape(index.shape[0], kv_heads, -1)
    v = v.reshape(index.shape[0], kv_heads, -1)
    if k_cache.dtype != k.dtype:
        k = (k.float() / k_scale).clamp(-_FP8_KV_MAX, _FP8_KV_MAX)
        v = (v.float() / v_scale).clamp(-_FP8_KV_MAX, _FP8_KV_MAX)
    k_cache.index_copy_(0, index, k.to(k_cache.dtype))
    v_cache.index_copy_(0, index, v.to(v_cache.dtype))


def _decode_attend_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    kv_index: torch.Tensor,
    kv_len: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    kv_heads: int,
    dim_v: int,
    scaling: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """One decode token a request: write its K/V at ``loc``, then attend; one graph, so the write replays with it."""
    _write_kv(k, v, k_cache, v_cache, loc, kv_heads=kv_heads, k_scale=k_scale, v_scale=v_scale)
    return _paged_attend_eager(
        q, k_cache, v_cache, kv_index, kv_len, q_pos,
        kv_heads=kv_heads, dim_v=dim_v, scaling=scaling * k_scale, v_scale=v_scale,
    )


def _sdpa_stats(q, k, v, mask, scale: float):
    """Gaudi's fused attention, [B, heads, Lq, D] over [B, heads, Lk, D] where boolean ``mask`` is True: returns
    (output, row max, inverse row sum against that max) so passes can be merged. With ``is_causal`` the row
    statistics disagreed with the output on some rows (measured); with an explicit mask they agree."""
    out, row_max, inv_sum, _ = torch.ops.hpu.sdpa_recomp_fwd(
        q, k, v, mask, 0.0, scale, False, True, "None", None, "left"
    )
    return out, row_max, inv_sum


def _extend_attend_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    q_gather: torch.Tensor,
    q_scatter: torch.Tensor,
    chunk_mask: torch.Tensor,
    prefix_index: torch.Tensor,
    prefix_mask: torch.Tensor,
    prefix_valid: torch.Tensor,
    *,
    batch: int,
    q_len: int,
    kv_heads: int,
    scaling: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """A prefill chunk's attention as one graph. The chunk's K/V are written at ``loc``; its queries, padded to
    [B, Lq], attend causally to the chunk's own keys (``chunk_mask`` [B, 1, Lq, Lq]) and to each request's cached
    prefix (``prefix_index`` [B, P] rows, ``prefix_mask`` [B, 1, 1, P]; P = 0 when no request has one), the grouped
    query heads folded into the query length so the cache is not repeated per head. The two fused-attention passes
    merge by their row statistics; ``prefix_valid`` [B, 1, 1, 1] drops the prefix pass of requests without one."""
    _write_kv(k, v, k_cache, v_cache, loc, kv_heads=kv_heads, k_scale=k_scale, v_scale=v_scale)
    heads, dim = q.shape[1], q.shape[2]
    group = heads // kv_heads

    def padded(t):  # [T, ...] -> [B, heads, Lq, D]
        t = torch.cat([t, t.new_zeros((1,) + t.shape[1:])]).index_select(0, q_gather)
        return t.view(batch, q_len, -1, t.shape[-1]).transpose(1, 2)

    qh = padded(q)
    keys = padded(k.reshape(-1, kv_heads, dim)).repeat_interleave(group, 1)
    values = padded(v.reshape(q.shape[0], kv_heads, -1))
    out, row_max, inv_sum = _sdpa_stats(qh, keys, values.repeat_interleave(group, 1), chunk_mask, scaling)
    if prefix_index.shape[1]:
        rows = prefix_index.reshape(-1)
        length = prefix_index.shape[1]
        prefix_k = k_cache.index_select(0, rows).to(q.dtype).view(batch, length, kv_heads, dim).transpose(1, 2)
        prefix_v = v_cache.index_select(0, rows).to(q.dtype).view(batch, length, kv_heads, -1).transpose(1, 2)
        folded = qh.reshape(batch, kv_heads, group * q_len, dim)
        prefix_out, prefix_max, prefix_inv = _sdpa_stats(folded, prefix_k, prefix_v, prefix_mask, scaling * k_scale)
        stat = (batch, heads, q_len, 1)
        row_max, inv_sum = row_max.float().reshape(stat), inv_sum.float().reshape(stat)
        prefix_max = torch.where(prefix_valid, prefix_max.float().reshape(stat), row_max)
        top = torch.maximum(row_max, prefix_max)
        own = torch.exp(row_max - top) / inv_sum
        cached = torch.where(prefix_valid, torch.exp(prefix_max - top) / prefix_inv.float().reshape(stat), 0.0)
        prefix_out = prefix_out.reshape(batch, heads, q_len, -1).float() * v_scale
        out = (out.float() * own + prefix_out * cached) / (own + cached)
    out = out.to(q.dtype).transpose(1, 2).reshape(batch * q_len, -1)
    return out.index_select(0, q_scatter)


def _compiled(fn):
    from sglang.srt.hardware_backend.hpu.regional_compile import compiles

    if is_hpu() and compiles():
        return torch.compile(fn, backend="hpu_backend", dynamic=False)
    return fn


_decode_attend = _compiled(_decode_attend_eager)
# Fused attention never materializes a prefill chunk's scores ([B, KVH, g * Lq, block] FP32, 1.6 GB at 4096 x 4096):
# 92 ms against 265 ms a layer for a 4096-token chunk at 123K keys (measured).
_extend_attend = _compiled(_extend_attend_eager)


def _kv_scales(layer: RadixAttention) -> dict:
    # No checkpoint scales (None) means 1.0, as for the other FP8 KV backends.
    return {
        "k_scale": 1.0 if layer.k_scale_float is None else layer.k_scale_float,
        "v_scale": 1.0 if layer.v_scale_float is None else layer.v_scale_float,
    }


class _Plan(msgspec.Struct):
    batch: int
    q_len: int
    kv_index: torch.Tensor  # [B, Lk] int64 rows of the KV buffers
    kv_len: torch.Tensor  # [B] int64
    q_pos: torch.Tensor  # [B, Lq] int64 absolute position of each query, -1 for padding
    q_gather: Optional[torch.Tensor] = None  # extend: [B * Lq] token row of each padded query (T for padding)
    q_scatter: Optional[torch.Tensor] = None  # extend: [T] padded slot of each token
    chunk_mask: Optional[torch.Tensor] = None  # extend: [B, 1, Lq, Lq] causal among the chunk's own tokens
    prefix_index: Optional[torch.Tensor] = None  # extend: [B, P] cache rows of each request's cached prefix
    prefix_mask: Optional[torch.Tensor] = None  # extend: [B, 1, 1, P] the request's prefix positions
    prefix_valid: Optional[torch.Tensor] = None  # extend: [B, 1, 1, 1] the request has a cached prefix


class HPUPagedAttnBackend(AttentionBackend):
    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        self.device = model_runner.device
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.plan: Optional[_Plan] = None
        # Batches whose step plans its own attention inputs (the AOT programs): no plan built for them.
        self.planned_elsewhere: Callable[[ForwardBatch], bool] = lambda forward_batch: False

    def support_triton(self):
        return False

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.batch_size == 0 or self.planned_elsewhere(forward_batch):
            self.plan = None
            return
        kv_lens = np.asarray(forward_batch.seq_lens_cpu, dtype=np.int64)
        if forward_batch.forward_mode.is_decode_or_idle():
            q_lens, prefix = np.ones_like(kv_lens), kv_lens - 1
        elif forward_batch.forward_mode.is_target_verify():
            # seq_lens is the committed length; the chain's tokens follow it, their KV slots already in req_to_token.
            prefix = kv_lens
            q_lens = np.full_like(kv_lens, forward_batch.spec_info.draft_token_num)
            kv_lens = prefix + q_lens
        else:
            q_lens = np.asarray(forward_batch.extend_seq_lens_cpu, dtype=np.int64)
            # Draft extend may carry only the extend lengths: its tokens end at seq_lens.
            prefix = (
                kv_lens - q_lens
                if forward_batch.extend_prefix_lens_cpu is None
                else np.asarray(forward_batch.extend_prefix_lens_cpu, dtype=np.int64)
            )
        batch = kv_lens.shape[0]
        q_len = int(q_lens.max())
        position = np.arange(q_len)[None, :]
        q_pos = np.where(position < q_lens[:, None], prefix[:, None] + position, -1)

        kv_len = _bucket(int(kv_lens.max()))
        req_to_token = self.req_to_token_pool.req_to_token
        kv_index = req_to_token[forward_batch.req_pool_indices, : min(kv_len, req_to_token.shape[1])].long()
        if kv_index.shape[1] < kv_len:
            kv_index = torch.nn.functional.pad(kv_index, (0, kv_len - kv_index.shape[1]))

        plan = _Plan(
            batch=batch,
            q_len=q_len,
            kv_index=kv_index,
            kv_len=torch.from_numpy(kv_lens).to(self.device, non_blocking=True),
            q_pos=torch.from_numpy(q_pos).to(self.device, non_blocking=True),
        )
        if q_len > 1:
            total = int(q_lens.sum())
            starts = np.concatenate([[0], np.cumsum(q_lens)[:-1]])
            gather = np.where(position < q_lens[:, None], starts[:, None] + position, total).reshape(-1)
            scatter = np.repeat(np.arange(batch), q_lens) * q_len + np.arange(total) - np.repeat(starts, q_lens)
            plan.q_gather = torch.from_numpy(gather).to(self.device, non_blocking=True)
            plan.q_scatter = torch.from_numpy(scatter).to(self.device, non_blocking=True)
            self._plan_extend_masks(
                plan, q_lens=q_lens, prefix=prefix, req_pool_indices=forward_batch.req_pool_indices
            )
        self.plan = plan

    def _plan_extend_masks(self, plan: _Plan, *, q_lens: np.ndarray, prefix: np.ndarray, req_pool_indices) -> None:
        # Fully masked rows (padding queries, requests without a prefix) keep key 0, so no softmax row is empty;
        # their outputs are dropped by q_scatter and prefix_valid.
        dev = self.device
        position = torch.arange(plan.q_len, device=dev)
        lens = torch.from_numpy(q_lens).to(dev, non_blocking=True)
        causal = (position[None, :] <= position[:, None])[None] & (position < lens[:, None])[:, None, :]
        plan.chunk_mask = (causal | (position == 0))[:, None]
        longest = int(prefix.max())
        length = _bucket(longest) if longest else 0
        req_to_token = self.req_to_token_pool.req_to_token
        index = req_to_token[req_pool_indices, : min(length, req_to_token.shape[1])].long()
        if index.shape[1] < length:
            index = torch.nn.functional.pad(index, (0, length - index.shape[1]))
        plan.prefix_index = index
        prefix_dev = torch.from_numpy(prefix).to(dev, non_blocking=True)
        key = torch.arange(length, device=dev)
        plan.prefix_mask = ((key < prefix_dev[:, None]) | (key == 0))[:, None, None]
        plan.prefix_valid = (prefix_dev > 0)[:, None, None, None]

    def pad_decode(self, batch: int) -> None:
        """Grow this step's decode plan to ``batch`` rows: a padded row attends to KV row 0 alone (KV slot 0 is the
        allocator's reserved write target for padding), at position 0."""
        plan = self.plan
        extra = batch - plan.batch
        if extra == 0:
            return
        self.plan = msgspec.structs.replace(
            plan,
            batch=batch,
            kv_index=torch.nn.functional.pad(plan.kv_index, (0, 0, 0, extra)),
            kv_len=torch.nn.functional.pad(plan.kv_len, (0, extra), value=1),
            q_pos=torch.nn.functional.pad(plan.q_pos, (0, 0, 0, extra)),
        )

    def forward_extend(self, q, k, v, layer: RadixAttention, forward_batch: ForwardBatch, save_kv_cache=True, **kwargs):
        plan = self.plan
        q = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        if plan.q_gather is None:
            # Every request extends by one token: the decode-shaped graph.
            return self.forward_decode(q, k, v, layer, forward_batch, save_kv_cache)
        if layer.is_cross_attention or not save_kv_cache:
            raise NotImplementedError("HPU paged extend writes the chunk's K/V; cross attention is not supported")
        scales = _kv_scales(layer)
        return _extend_attend(
            q,
            k,
            v,
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            forward_batch.out_cache_loc,
            plan.q_gather,
            plan.q_scatter,
            plan.chunk_mask,
            plan.prefix_index,
            plan.prefix_mask,
            plan.prefix_valid,
            batch=plan.batch,
            q_len=plan.q_len,
            kv_heads=layer.tp_k_head_num,
            scaling=layer.scaling,
            **scales,
        )

    def forward_decode(self, q, k, v, layer: RadixAttention, forward_batch: ForwardBatch, save_kv_cache=True, **kwargs):
        if layer.is_cross_attention or not save_kv_cache:
            raise NotImplementedError("HPU paged decode writes this step's K/V; cross attention is not supported")
        plan = self.plan
        out = _decode_attend(
            q.reshape(plan.batch, 1, layer.tp_q_head_num, layer.qk_head_dim),
            k,
            v,
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            forward_batch.out_cache_loc,
            plan.kv_index,
            plan.kv_len,
            plan.q_pos,
            kv_heads=layer.tp_k_head_num,
            dim_v=layer.v_head_dim,
            scaling=layer.scaling,
            **_kv_scales(layer),
        )
        return out.view(plan.batch, -1)


class HPUMultiStepDraftBackend:
    """A chain draft's (topk 1) per-step decode backends. The Qwen3.8 MTP draft's decode steps run as AOT programs
    (``aot_model.AotDraft.decode``), which plan their own attention inputs: the backends build no decode plan."""

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(f"Gaudi speculative decoding drafts chains (--speculative-eagle-topk 1), got topk {topk}")
        self.attn_backends = [HPUPagedAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)]
        for backend in self.attn_backends:
            backend.planned_elsewhere = lambda forward_batch: forward_batch.forward_mode.is_decode()
        self.token_to_kv_pool = model_runner.token_to_kv_pool

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        for backend in self.attn_backends:
            backend.init_forward_metadata(forward_batch)
