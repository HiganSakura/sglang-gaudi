"""The last PP stage's greedy head inside the compiled decode step (1Cat's ``sample_greedy``).

Without it the last stage leaves the step program with the pre-head residual and runs the head eagerly: the
final mHC combine, the RMSNorm (~7 eager ops), the vocab-shard projection, an HCCL all-gather of the full logits
and the sampler's argmax, each an eager-pipeline op after the replay (SERVING_PERFORMANCE.md 406).  1Cat's
``DeepseekV41Stage.sample_greedy`` projects the local vocabulary shard, takes that shard's best (score, id) and
exchanges one candidate per row, so a full-vocabulary logits tensor never exists.

Here the candidate travels through the TP2 bridge's all-reduce, which the prepared plan lowers to a peer
exchange.  Each rank writes its candidate into its own columns of a zero buffer, so the sum is the concatenation
and is exact: the BF16 score is added to zero, and the token id is carried as three bytes, each an integer that
BF16 represents exactly.  Equal scores keep the lower rank, i.e. the lower token id, as an argmax over the
gathered logits does.
"""

from __future__ import annotations

from typing import Optional

import torch

# The candidate buffer's width: the hidden width every reduce of the step already uses, so the prepared plan's
# exchange sees no new shape.  A rank's candidate takes four columns (score, three id bytes).
_WIDTH = 4096
_SLOT = 4

# Sampling in the step: each rank sends its shard's best ``SAMPLE_TOP_K`` logits (four columns each, as the greedy
# candidate), its shard's log-normaliser and, from rank 0, the step's uniform draw (four byte columns each, a float32
# carried exactly) in its half of the buffer.  The union of the two shards' best ``SAMPLE_TOP_K`` holds the global
# best ``SAMPLE_TOP_K``, so a top-k of at most that many is sampled exactly (SERVING_PERFORMANCE.md 506).
SAMPLE_TOP_K = (_WIDTH // 2 - 2 * _SLOT) // _SLOT
# Per step row: sampled flag, temperature, top-k, top-p, min-p, uniform draw.
_PARAMS = 6


def head_in_step_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_HEAD_IN_STEP.get()


def sample_in_step_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_SAMPLE_IN_STEP.get()


def _float_bytes(value: torch.Tensor) -> torch.Tensor:
    """A float32 tensor's four bytes, low first, as integers each BF16 holds exactly."""
    bits = value.float().contiguous().view(torch.int32)
    return torch.stack([torch.bitwise_and(torch.bitwise_right_shift(bits, 8 * i), 255) for i in range(4)], -1)


def _bytes_float(columns: torch.Tensor) -> torch.Tensor:
    """The float32 that :func:`_float_bytes` wrote into four columns."""
    b = columns.float().round().to(torch.int32)
    top = torch.bitwise_xor(b[..., 3], 128) - 128
    return (b[..., 0] + b[..., 1] * 256 + b[..., 2] * 65536 + top * 16777216).view(torch.float32)


class StepGreedyHead:
    """The last stage's head, called by the step body after the layer loop.

    A plain object rather than a module, so the LM head it reads is not registered (and loaded) a second time.
    """

    def __init__(self, lm_head, vocab_size: int, tp_rank: int, tp_size: int) -> None:
        if tp_size not in (1, 2) or vocab_size >= 1 << 24:
            raise ValueError(f"StepGreedyHead supports TP1/TP2 and vocabularies under 2^24 ({tp_size=}, {vocab_size=})")
        self.lm_head = lm_head
        self.tp_rank, self.tp_size = tp_rank, tp_size
        # The step rows' sampling parameters, written before each decode step (``stage``) at a fixed address the
        # compiled step reads as state.
        self.sampling = None
        if sample_in_step_enabled():
            if tp_size != 2:
                raise ValueError(f"sampling in the step exchanges candidates between two TP ranks, not {tp_size}")
            from sglang.srt.hardware_backend.hpu.dsv4.geometry import NATIVE_WORK_TOKENS

            self.sampling = torch.zeros(
                (NATIVE_WORK_TOKENS, _PARAMS), dtype=torch.float32, device=lm_head.weight.device
            )
        shard = lm_head.weight.shape[0]
        # Shards are rank-ordered and the vocabulary padding sits at the global end (the logits processor keeps
        # the first ``vocab_size`` gathered columns), so a rank's valid columns are a prefix of its shard.
        self.base = tp_rank * shard
        self.valid = max(0, min(shard, vocab_size - self.base))
        self.tp_rank = tp_rank
        self.tp_size = tp_size

    def __call__(self, model, hidden_states: torch.Tensor, last_pre: Optional[torch.Tensor]):
        """Return ``(normed hidden, greedy token ids)``; the normed hidden is what the eager head would project."""
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        from sglang.srt.models.deepseek_v4 import _get_hc_combine

        if model.hc_pre_from_prev_sublayer:
            hidden = _get_hc_combine()(hidden_states.flatten(1).float(), last_pre, model.hc_mult, hidden_states.dtype)
        else:
            hidden = model.hc_head(hidden_states, model.hc_head_fn, model.hc_head_scale, model.hc_head_base)
        normed = model.norm(hidden)
        # The same projection as ``LogitsProcessor._compute_lm_head`` on this backend: BF16 logits.
        logits = torch.matmul(normed, self.lm_head.weight.T)[:, : self.valid]
        score, local = logits.max(dim=-1)
        ids = local + self.base
        if self.tp_size == 1:
            return normed, ids
        rows = normed.shape[0]
        candidates = normed.new_zeros(rows, _WIDTH)
        column = _SLOT * self.tp_rank
        candidates[:, column] = score
        candidates[:, column + 1] = (ids % 256).to(candidates.dtype)
        candidates[:, column + 2] = ((ids // 256) % 256).to(candidates.dtype)
        candidates[:, column + 3] = (ids // 65536).to(candidates.dtype)
        candidates = tensor_model_parallel_all_reduce(candidates)

        def token(c: int) -> torch.Tensor:
            return (
                candidates[:, c + 1].long()
                + candidates[:, c + 2].long() * 256
                + candidates[:, c + 3].long() * 65536
            )

        greedy = torch.where(candidates[:, _SLOT] > candidates[:, 0], token(_SLOT), token(0))
        if self.sampling is None:
            return normed, greedy
        params = self.sampling[:rows]
        return normed, torch.where(params[:, 0] > 0, self._sample(normed, logits, params), greedy)

    def stage(self, sampling_info, rows: int) -> None:
        """Write the decode step's per-row sampling parameters and a fresh uniform draw, before the step."""
        if self.sampling is None:
            return
        params = self.sampling[:rows]
        params[:, 0].copy_((sampling_info.top_ks > 1).float())
        params[:, 1].copy_(sampling_info.temperatures.view(-1))
        params[:, 2].copy_(sampling_info.top_ks.float())
        params[:, 3].copy_(sampling_info.top_ps)
        params[:, 4].copy_(sampling_info.min_ps)
        params[:, 5].uniform_()

    def _sample(self, normed: torch.Tensor, logits: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        """The stock sampler's draw (temperature, top-k, top-p, min-p over the full softmax) from the candidates.

        Both ranks see the same candidates, normalisers and rank 0's uniform after the exchange, so both take the
        same token.
        """
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        rows, count, half = normed.shape[0], SAMPLE_TOP_K, _WIDTH // 2
        temperature = params[:, 1:2].clamp_min(1e-6)
        log_norm = torch.logsumexp(logits.float() / temperature, dim=-1)
        top, local = logits.topk(count, dim=-1)
        ids = local + self.base
        block = torch.stack((top.float(), ids % 256, (ids // 256) % 256, ids // 65536), -1).reshape(rows, -1)
        exchange = normed.new_zeros(rows, _WIDTH)
        start = half * self.tp_rank
        tail = start + count * _SLOT
        exchange[:, start:tail] = block.to(exchange.dtype)
        exchange[:, tail : tail + _SLOT] = _float_bytes(log_norm).to(exchange.dtype)
        if self.tp_rank == 0:
            exchange[:, tail + _SLOT : tail + 2 * _SLOT] = _float_bytes(params[:, 5]).to(exchange.dtype)
        exchange = tensor_model_parallel_all_reduce(exchange)
        width = count * _SLOT
        candidates = torch.cat((exchange[:, :width], exchange[:, half : half + width]), -1).reshape(rows, 2 * count, _SLOT)
        score = candidates[..., 0].float()
        token_ids = candidates[..., 1].long() + candidates[..., 2].long() * 256 + candidates[..., 3].long() * 65536
        log_z = torch.logaddexp(
            _bytes_float(exchange[:, width : width + _SLOT]), _bytes_float(exchange[:, half + width : half + width + _SLOT])
        )
        uniform = _bytes_float(exchange[:, width + _SLOT : width + 2 * _SLOT])
        probs = torch.exp(score / temperature - log_z.unsqueeze(-1))
        probs_sort, order = probs.sort(dim=-1, descending=True)
        ids_sort = token_ids.gather(1, order)
        cumulative = probs_sort.cumsum(-1)
        rank = torch.arange(2 * count, device=probs.device)
        keep = (
            (rank < params[:, 2:3])
            & ((cumulative - probs_sort) <= params[:, 3:4])
            & (probs_sort >= probs_sort[:, :1] * params[:, 4:5])
        )
        masked = probs_sort * keep
        total = masked.sum(-1, keepdim=True)
        index = (masked.cumsum(-1) <= uniform.unsqueeze(-1) * total).sum(-1).clamp_max(2 * count - 1)
        return ids_sort.gather(1, index.unsqueeze(-1)).squeeze(-1)


_RECORD = {"dir": None, "read": False, "pending": [], "files": 0}


def record_dir():
    """``SGLANG_HPU_DSV41_LOGIT_RECORD``, read once."""
    if not _RECORD["read"]:
        from sglang.srt.environ import envs

        _RECORD["dir"] = envs.SGLANG_HPU_DSV41_LOGIT_RECORD.get() or None
        _RECORD["read"] = True
    return _RECORD["dir"]


def record_step(head, forward_batch, normed: torch.Tensor, greedy: torch.Tensor, proxy=None, proxy_pre=None) -> None:
    """Append one decode step's record on the last stage: the local shard's top-2 logits recomputed eagerly from
    the step's normed hidden (the same projection as the step head's), outside every captured graph, and the
    greedy ids; host copies after the step; 16 steps a file."""
    import os

    from sglang.srt.runtime_context import get_parallel

    logits = torch.matmul(normed, head.lm_head.weight.T)[:, : head.valid]
    top, local = logits.topk(2, dim=-1)
    top, ids = top.float(), local + head.base
    _RECORD["pending"].append(
        {
            "rids": list(forward_batch.rids or []),
            "seq_lens": forward_batch.seq_lens_cpu.tolist() if forward_batch.seq_lens_cpu is not None else None,
            "top": top.cpu(),
            "ids": ids.cpu(),
            "greedy": greedy.reshape(-1).cpu(),
            # Fingerprints: the proxy hidden state this stage received (the first stage's output) and this stage's
            # normed output, per row - a row that departs in the logits departed either before or inside this stage.
            # Raw values, compared exactly on the host (a device-side sum is a reduction whose order differs
            # between a one-row and a four-row tensor and "differs" for bit-exact rows).
            "proxy_fp": (proxy[:, :4096].cpu() if proxy is not None else None),
            "proxy_pre": (proxy_pre.cpu() if proxy_pre is not None else None),
            "normed_fp": normed[:, :4096].cpu(),
        }
    )
    if len(_RECORD["pending"]) >= 16:
        path = os.path.join(record_dir(), f"tp{get_parallel().tp_rank}_{_RECORD['files']:06d}.pt")
        torch.save(_RECORD["pending"], path)
        _RECORD["pending"] = []
        _RECORD["files"] += 1


def samples(info) -> bool:
    """Whether the step head's token is this batch's draw: all greedy, or with sampling in the step every sampled row
    within ``SAMPLE_TOP_K`` and no per-request seed (a seeded draw is the stock sampler's)."""
    return info.is_all_greedy or (
        sample_in_step_enabled() and 0 < info.max_sampled_top_k <= SAMPLE_TOP_K and info.sampling_seed is None
    )


def serves(forward_batch, logits_processor, capture_aux_hidden_states: bool) -> bool:
    """Whether the step's greedy ids are this batch's sampled tokens, so the logits and the sampler can be skipped.

    Everything the sampler or the logits post-processing would apply must be absent: only plain greedy decode
    with no logprobs, penalties, bias, grammar, custom processor or sampling mask.
    """
    info = forward_batch.sampling_info
    return (
        forward_batch.forward_mode.is_decode()
        and not forward_batch.return_logprob
        and not capture_aux_hidden_states
        and not (forward_batch.capture_hidden_mode and forward_batch.capture_hidden_mode.need_capture())
        and logits_processor.logit_scale is None
        and not logits_processor.final_logit_softcapping
        and info is not None
        and samples(info)
        and not info.grammars
        and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None
        and not (info.penalizer_orchestrator and info.penalizer_orchestrator.is_required)
        and info.logit_bias is None
        and not info.has_custom_logit_processor
        and info.sampling_mask_batch_indices is None
    )
