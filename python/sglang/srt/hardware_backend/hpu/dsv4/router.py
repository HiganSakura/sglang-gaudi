"""DeepSeek-V4.1 MoE routing through 1Cat's two native operators (Gaudi).

1Cat's decode routes with ``custom_deepseek_v41_bf16_linear_f32_gaudi2`` (BF16 gate, FP32 logits) and
``custom_deepseek_v41_router_logits_top6_gaudi2``: softplus, square root, the text/vision-biased top-6 selection,
the gather of the unbiased scores, the renormalization and the 1.5 routed scale in one TPC consumer
(``VLLM_HPU_DSV41_BF16_ROUTER_GATE`` + ``VLLM_HPU_DSV41_ROUTER_TOP6``, both in its default fast paths).  sglang's
generic path (``vision_topk``) runs a BF16 gate GEMM, the score math, a bitonic top-k, a gather and the
normalization as separate nodes - ~0.95 ms of a stage's decode step on the device (SERVING_PERFORMANCE.md 408).

The routing weights come back already scaled by ``routed_scaling_factor``, so the caller skips its own
``final_hidden_states *= routed_scaling_factor``; the C1 expert operator then accumulates the scaled weights in
FP32, as 1Cat's does.  Steps of up to ``SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS`` rows route here (one by default), and
the expert tile of those rows takes the C1 operator (``moe._select_prepared_op_name``): fed the scaled weights, the
N256 prefill tile operator returned wrong first tokens (empty completions) although the selections and weights
matched the generic routing exactly.  Hash-routed layers keep their table routing.
"""

from __future__ import annotations

import os

import torch
_OPS = None


def enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_NATIVE_ROUTER.get()


def warm():
    """Resolve both operators once, outside any capture: walking ``torch.ops`` is a graph break the first time."""
    global _OPS
    if _OPS is None:
        namespace = torch.ops.custom_op
        _OPS = (
            namespace.custom_deepseek_v41_bf16_linear_f32_gaudi2,
            namespace.custom_deepseek_v41_router_logits_top6_gaudi2,
        )
    return _OPS


def max_rows() -> int:
    """The most rows a step may have and still route here (and run the C1 expert operator)."""
    from sglang.srt.environ import envs

    return envs.SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS.get()


def serves(moe, hidden_states: torch.Tensor) -> bool:
    """Whether this layer's routing has exactly the shape the native operators implement."""
    if not enabled() or getattr(moe, "is_hash", False):
        return False
    gate = moe.gate
    config = moe.topk.topk_config
    return (
        hidden_states.device.type == "hpu"
        and 1 <= hidden_states.shape[0] <= max_rows()
        and hidden_states.dtype == torch.bfloat16
        and gate.weight.dtype == torch.bfloat16
        and gate.weight.shape[0] == 384
        and gate.e_score_correction_bias is not None
        and gate.e_score_correction_bias_vl is not None
        and config.top_k == 6
        and config.num_fused_shared_experts == 0
        and config.renormalize
        and moe.routed_scaling_factor == 1.5
    )


def route(moe, hidden_states: torch.Tensor, input_ids: torch.Tensor):
    """The layer's ``StandardTopKOutput``; its weights include the routed scale."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    gate_linear, logits_top6 = _OPS or warm()
    gate = moe.gate
    # The operators refuse tensors that require grad, which the gate's parameters do; ``detach`` is an alias.
    logits = gate_linear(hidden_states.contiguous(), gate.weight.detach())
    if input_ids is None:
        image_mask = torch.zeros(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
    else:
        image_mask = (input_ids == moe.config.image_token_id).contiguous()
    ids, weights = logits_top6(
        logits, gate.e_score_correction_bias.detach(), gate.e_score_correction_bias_vl.detach(), image_mask
    )
    return StandardTopKOutput(weights, ids, logits)


#: The penalty that removes a blocked expert from the substitution's choice.  Finite on purpose: inductor-HPU cannot lower a
#: `masked_fill` of `-inf` under a bool mask, and the value only has to be far beyond any gate score.
_BLOCKED = 1.0e4


def apply_residency(
    ids: torch.Tensor,
    weights: torch.Tensor,
    logits: torch.Tensor,
    resident: torch.Tensor,
    *,
    margin: float = 0.0,
    bias: float = 0.0,
    slot_limit: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DP-X: replace a selected expert that is not on this card with the best resident one, on the device.

    The native router above chooses from the model's own gate and knows nothing about what the card holds.  On the
    DP-X layout a card holds only part of the expert set (``SGLANG_HPU_DSV41_EXPERT_RESIDENT_GB``), so a selected
    expert may have to come from host memory - 20.0 MB and 1.01 ms pinned - or be replaced by a resident one.  The
    replacement is bounded by one scalar, ``margin``: a resident expert is acceptable only if its gate is within
    ``margin`` of the selected expert's, so ``margin = 0`` is *exact* routing and every remaining non-resident
    selection is fetched.  ``bias`` is added to a resident expert's gate when the *substitute* is ranked and when the
    margin is tested, so a near-tie goes to the card's hot set; it does not re-select, because the selection is the
    native operator's and re-deriving the model's gated weights here would move the arithmetic (EXPERT_RESIDENCY_PLAN.md 4).

    All three tensors are device tensors: ``ids``/``weights`` are the ``logits_top6`` output ``[tokens, 6]``,
    ``logits`` the gate's FP32 scores ``[tokens, 384]`` and ``resident`` this layer's residency bitmap ``[384]``.
    The loop is over the six slots, never over the experts, so the body is a handful of device kernels.

    Returns ``(ids, weights, fetched)``: the (possibly substituted) selection in the same shape, its weights - the
    selected expert's own weight, so the replacement is applied at the weight the model assigned that slot - and a
    bool ``[tokens]`` mask marking the rows whose selection still has to be paged in.
    """
    if ids.dim() != 2 or ids.shape != weights.shape:
        raise ValueError(f"expected ids and weights of one shape, got {tuple(ids.shape)} and {tuple(weights.shape)}")
    if logits.dim() != 2 or logits.shape[0] != ids.shape[0]:
        raise ValueError(f"logits {tuple(logits.shape)} does not match ids {tuple(ids.shape)}")
    if resident.dim() != 1 or resident.shape[0] != logits.shape[1]:
        raise ValueError(f"resident {tuple(resident.shape)} does not cover the {logits.shape[1]} experts")
    if margin < 0:
        raise ValueError("margin is a tolerance and cannot be negative")

    slots = ids.shape[1]
    chosen = ids.clone().to(torch.long)  # a copy: the substitution writes into it, and ids is the caller's
    # The adjusted gate: the bias is what the card's residency buys, and the margin is measured against it.
    adjusted = logits.to(torch.float32) + (bias if bias else 0.0) * resident.to(torch.float32).unsqueeze(0)
    scores = adjusted.gather(1, chosen)
    # A float mask, because the HPU has no bool ``scatter`` (the eager compiler refuses the node).
    used = torch.zeros_like(adjusted).scatter_(1, chosen, 1.0)

    # A blocked candidate is pushed below every real gate by a large *finite* value and every residency test is a gather on a
    # float mask.  That is a readability/lowering choice, **not** the fix for the compile failure: 651-652 tried `max(dim=1)`
    # instead of `argmax` and float masks instead of a bool `masked_fill(-inf)` and the failure did not move.  What fixed it was
    # placement - the substitution has to run before `localize`, not between its host synchronise and the operator
    # (SERVING_PERFORMANCE.md 655).  `_BLOCKED` is far beyond any gate score and the acceptance test still rejects a row with
    # nothing left to substitute, so the arithmetic is the `-inf` version's.
    resident_f = resident.to(adjusted.dtype)
    blocked = 1.0 - resident_f.unsqueeze(0)
    # ``slot_limit`` is the diagnostic that ruled out recipe *size*: with one slot substituted the same `synGraphCompile`
    # failure appeared, which sent 655 to look at placement instead.  It stays because bisecting by size is cheap with it; the
    # deployment never sets it, and zero means "all six".
    last_slot = slots if slot_limit <= 0 else min(slots, slot_limit)
    for slot in range(last_slot):
        # Only a selected expert that is not on the card can be replaced, and only by an unused resident one whose
        # adjusted gate is within the margin of the selected expert's.
        replaceable = resident_f.gather(0, chosen[:, slot]) < 0.5
        candidate = adjusted - (blocked + used).clamp(max=1.0) * _BLOCKED
        # `max(dim=1)` rather than `argmax(dim=1)`: the same lowering constraint, with the same values and indices.
        best_score, best = candidate.max(dim=1)
        accepted = replaceable & (best_score >= scores[:, slot] - margin) & (best_score > -0.5 * _BLOCKED)
        new_ids = torch.where(accepted, best, chosen[:, slot])
        used = used.scatter_(1, new_ids.unsqueeze(1), 1.0)
        chosen[:, slot] = new_ids
        scores[:, slot] = torch.where(accepted, best_score, scores[:, slot])

    fetched = (resident_f.gather(0, chosen.reshape(-1)).reshape(chosen.shape) < 0.5).any(dim=1)
    return chosen, weights, fetched

