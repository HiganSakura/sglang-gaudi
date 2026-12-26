"""Chain speculative decoding (topk 1) helpers in plain torch for Gaudi, where the CUDA/Triton tree kernels don't run.

With one draft a step the verify tree is the path bonus -> d1 -> ... -> dk, so each helper reduces to arithmetic over
[bs, k + 1]. Every helper raises for a wider tree rather than computing a chain answer for it.
"""

import torch


def _require_chain(topk: int) -> None:
    if topk != 1:
        raise NotImplementedError(f"Gaudi speculative decoding runs chains (--speculative-eagle-topk 1), got topk {topk}")


def assign_draft_cache_locs(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    topk: int,
    num_steps: int,
) -> None:
    """`assign_draft_cache_locs_contiguous`: draft step i of request b writes KV slot req_to_token[b, seq_len + i]."""
    _require_chain(topk)
    steps = torch.arange(num_steps, device=seq_lens.device)
    columns = seq_lens.long()[:, None] + steps
    out_cache_loc.copy_(req_to_token[req_pool_indices.long()[:, None], columns].flatten())


def build_chain_tree(
    seq_lens: torch.Tensor,
    topk: int,
    num_verify_tokens: int,
    tree_mask: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
) -> None:
    """`build_tree_kernel_efficient` for a chain, QLEN_ONLY mask: token j of a request sits at seq_len + j, sees the
    tokens before it, and its successor is j + 1."""
    _require_chain(topk)
    bs, n = seq_lens.numel(), num_verify_tokens
    steps = torch.arange(n, device=seq_lens.device)
    positions.copy_((seq_lens.long()[:, None] + steps).flatten())
    retrieve_index.copy_(torch.arange(bs * n, device=seq_lens.device).view(bs, n))
    successor = torch.where(steps + 1 < n, steps + 1, torch.full_like(steps, -1))
    retrieve_next_token.copy_(successor.expand(bs, n))
    retrieve_next_sibling.fill_(-1)
    causal = torch.ones((n, n), dtype=torch.bool, device=seq_lens.device).tril()
    tree_mask.view(bs, n, n).copy_(causal.expand(bs, n, n))


def verify_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> None:
    """`verify_tree_greedy` for a chain. candidates [bs, k + 1] (bonus, d1..dk), target_predict [bs, k + 1] the
    target's argmax after each of them. Draft j + 1 is correct while every draft up to it equals the argmax before
    it; position j <= num_correct is accepted and predicts[b * (k + 1) + j] takes the target's token there."""
    bs, n = candidates.shape
    match = (candidates[:, 1:] == target_predict[:, :-1]).to(torch.int32)
    num_correct = torch.cumprod(match, dim=1).sum(dim=1)  # [bs]
    steps = torch.arange(n, device=candidates.device)
    accepted = steps[None, :] <= num_correct[:, None]
    flat = torch.arange(bs * n, device=candidates.device).view(bs, n)
    accept_index.copy_(torch.where(accepted, flat, torch.full_like(flat, -1)).to(accept_index.dtype))
    predicts.copy_(torch.where(accepted, target_predict, torch.zeros_like(target_predict)).flatten().to(predicts.dtype))
    accept_token_num.copy_(num_correct.to(accept_token_num.dtype))


def fill_bonus_tokens(
    accept_tokens: torch.Tensor, accept_lens: torch.Tensor, bonus_tokens: torch.Tensor, accept_stride: int
) -> None:
    """`fill_bonus_tokens`: each request's last accepted token, accept_tokens[b, accept_lens[b] - 1]."""
    rows = accept_tokens.view(-1, accept_stride)
    last = (accept_lens.long() - 1).clamp_min(0)[:, None]
    bonus_tokens.copy_(rows.gather(1, last).squeeze(1).to(bonus_tokens.dtype))


def _verify_chain_sampled(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    uniform: torch.Tensor,
    ranked: int,
) -> tuple:
    """Exact speculative sampling of a chain whose drafts are deterministic (each draft is its model's top-1, so its
    proposal q is one-hot): draft j + 1 is accepted with probability p_j(d_{j+1}), the target's kept distribution at
    row j (``hpu.sampling._draw``'s temperature, top-k, top-p and min-p); at the first rejection the row's token is
    drawn from p_j with d_{j+1} removed, and after k acceptances from p_k. That is
    ``tree_speculative_sampling_target_only`` for a chain, and each committed token is distributed as p.

    logits [B * n, vocab] (rows request-major), candidates [B, n] (bonus, d1..dk), per-request sampling parameters
    [B], uniform [B * n, 2] (accept coin, residual draw) from the host. Returns (num_correct [B], tokens [B, n]):
    row j's committed token for j <= num_correct."""
    # Token ids in int32 throughout: a Gaudi graph computes int64 in its low 32 bits and an int64 gather fails to
    # compile.
    bs, n = candidates.shape
    rows = bs * n
    candidates = candidates.to(torch.int32)
    expand = lambda x: x.view(bs, 1).expand(bs, n).reshape(rows, 1)
    scaled = logits.float() / expand(temperatures)
    log_z = torch.logsumexp(scaled, dim=-1, keepdim=True)
    if ranked < scaled.shape[-1]:
        top, ids = scaled.topk(ranked, dim=-1, sorted=True)
    else:
        top, ids = scaled.sort(dim=-1, descending=True)
    ids = ids.to(torch.int32)
    probs = torch.exp(top - log_z)
    rank = torch.arange(ranked, device=logits.device).view(1, -1)
    cumulative = probs.cumsum(-1)
    keep = (rank < expand(top_ks)) & ((cumulative - probs) <= expand(top_ps)) & (probs >= probs[:, :1] * expand(min_ps))
    weights = probs * keep
    total = weights.sum(-1)
    # Row j excludes the draft after it; the last row excludes nothing.
    excluded = torch.cat([candidates[:, 1:], torch.full_like(candidates[:, :1], -1)], dim=1).reshape(rows, 1)
    hit = ids == excluded
    excluded_weight = (weights * hit).sum(-1)
    accept = (uniform[:, 0] * total < excluded_weight).view(bs, n)[:, : n - 1]
    residual = weights * ~hit
    index = (residual.cumsum(-1) <= uniform[:, 1:2] * (total - excluded_weight).view(rows, 1)).sum(-1)
    # The drawn id as a one-hot pick (no gather): ranked ids are distinct.
    pick = rank == index.clamp_max(ranked - 1).view(rows, 1)
    drawn = (ids * pick).sum(-1).view(bs, n)
    num_correct = torch.cumprod(accept.float(), dim=1).sum(dim=1).to(torch.int32)
    steps = torch.arange(n, device=logits.device).view(1, n)
    drafts = torch.cat([candidates[:, 1:], candidates[:, :1]], dim=1)
    tokens = torch.where(steps < num_correct.view(bs, 1), drafts, drawn.to(torch.int32))
    return num_correct, tokens


_compiled = {}


def verify_chain_sampled(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    logits: torch.Tensor,
    sampling_info,
    ranked: int,
) -> None:
    """The sampled counterpart of :func:`verify_chain_greedy` (same outputs) as one compiled graph with host-drawn
    uniforms; ``ranked``: how many top logits a row ranks (``layers.sampler._top_k_candidates``, the vocabulary when
    some row has no top-k). Penalties, biases and grammar masks are already in ``logits``."""
    from sglang.srt.hardware_backend.hpu.regional_compile import compile_static

    if not _compiled:
        _compiled["verify"] = compile_static(_verify_chain_sampled)
    bs, n = candidates.shape
    uniform = torch.rand(bs * n, 2).to(logits.device, non_blocking=True)
    num_correct, tokens = _compiled["verify"](
        logits, candidates, sampling_info.temperatures.view(-1), sampling_info.top_ks, sampling_info.top_ps,
        sampling_info.min_ps, uniform, ranked,
    )
    steps = torch.arange(n, device=candidates.device)
    accepted = steps[None, :] <= num_correct[:, None]
    flat = torch.arange(bs * n, device=candidates.device).view(bs, n)
    accept_index.copy_(torch.where(accepted, flat, torch.full_like(flat, -1)).to(accept_index.dtype))
    predicts.copy_(torch.where(accepted, tokens, torch.zeros_like(tokens)).flatten().to(predicts.dtype))
    accept_token_num.copy_(num_correct.to(accept_token_num.dtype))
