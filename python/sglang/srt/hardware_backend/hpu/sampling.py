"""Gaudi sampling: one compiled graph a batch shape and a uniform drawn on the host.

The stock torch sampler after a decode step is ~16 eager ops plus a device ``torch.multinomial``, whose generator
bookkeeping alone holds the host ~1.5 ms (devtools/hpu/sampler_probe.py). A Gaudi decode step is host-bound (the
overlap scheduler prepares the next step while the replay runs), so that host time is the step's: Qwen4-35B-A3B decoded
21.2 ms a token with the checkpoint's sampling defaults (top_k 20, top_p 0.95) against 15.1 ms greedy, and 15.1 ms
with the sampler ablated to an argmax.

Here the draw is the stock one - temperature, top-k, top-p over the full softmax, min-p, then one categorical draw
from the kept weights - computed as in the DSV4 in-step sampler (``dsv4/step_head.StepGreedyHead._sample``): the
log-normaliser over the vocabulary, the best ``candidates`` scaled logits (every row's top-k is at most that many;
the whole vocabulary, sorted, when a row has none), and an inverse-CDF draw with a uniform made on the host (no device
generator). A batch with no top-k, top-p or min-p draws from the softmax as it stands, unsorted.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.hpu.regional_compile import compile_static


def _draw(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    uniform: torch.Tensor,
    candidates: int,
) -> torch.Tensor:
    scaled = logits.float() / temperatures.view(-1, 1)
    log_z = torch.logsumexp(scaled, dim=-1, keepdim=True)
    if candidates < scaled.shape[-1]:
        top, ids = scaled.topk(candidates, dim=-1, sorted=True)
    else:
        top, ids = scaled.sort(dim=-1, descending=True)
    probs = torch.exp(top - log_z)
    rank = torch.arange(candidates, device=logits.device).view(1, -1)
    cumulative = probs.cumsum(-1)
    # The stock masks (``top_k_top_p_min_p_sampling_from_probs_torch``) as the kept set; each is a prefix of the
    # ranking, so the kept weights are one too.
    keep = (
        (rank < top_ks.view(-1, 1))
        & ((cumulative - probs) <= top_ps.view(-1, 1))
        & (probs >= probs[:, :1] * min_ps.view(-1, 1))
    )
    masked = probs * keep
    total = masked.sum(-1, keepdim=True)
    index = (masked.cumsum(-1) <= uniform.view(-1, 1) * total).sum(-1).clamp_max(candidates - 1)
    return ids.gather(1, index.view(-1, 1)).view(-1).to(torch.int32)


def _draw_plain(logits: torch.Tensor, temperatures: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Temperature only: the inverse-CDF draw over the softmax in vocabulary order."""
    probs = torch.softmax(logits.float() / temperatures.view(-1, 1), dim=-1)
    cumulative = probs.cumsum(-1)
    index = (cumulative <= uniform.view(-1, 1) * cumulative[:, -1:]).sum(-1).clamp_max(probs.shape[-1] - 1)
    return index.to(torch.int32)


_compiled = {}


def sample(logits: torch.Tensor, sampling_info, candidates: Optional[int]) -> torch.Tensor:
    """Token ids [B] int32 for ``logits`` [B, vocab] (penalties, biases and grammar masks already applied) under the
    batch's temperature, top-k, top-p and min-p. ``candidates``: every row's top-k is at most this many
    (``layers.sampler._top_k_candidates``); None: some row has no top-k (the whole vocabulary is ranked)."""
    if not _compiled:
        _compiled["draw"] = compile_static(_draw)
        _compiled["plain"] = compile_static(_draw_plain)
    uniform = torch.rand(logits.shape[0]).to(logits.device, non_blocking=True)
    if not (
        sampling_info.need_top_k_sampling or sampling_info.need_top_p_sampling or sampling_info.need_min_p_sampling
    ):
        return _compiled["plain"](logits, sampling_info.temperatures, uniform)
    return _compiled["draw"](
        logits,
        sampling_info.temperatures,
        sampling_info.top_ks,
        sampling_info.top_ps,
        sampling_info.min_ps,
        uniform,
        logits.shape[-1] if candidates is None else candidates,
    )
