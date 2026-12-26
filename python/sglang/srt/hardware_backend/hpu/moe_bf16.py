"""Routed experts on Gaudi in tensor ops: BF16 weights, or FP8 E4M3 weights with per-channel scales (``w8a8_fp8``).

Every shape is a function of the token count alone and nothing is read back to the host, so a forward never waits
for the card. Two forms, picked by token count:

* a few tokens (decode): gather each token's ``top_k`` experts' weights and run them as one batched matmul; the
  card reads only the routed experts (``top_k / num_experts`` of the layer).
* many tokens (prefill): run every token through every expert as one matmul and keep the routed products. The
  weights are read once a block of tokens; the other ``1 - top_k / num_experts`` of the arithmetic is discarded.

The BF16 forms are device-agnostic: test/registered/unit/test_hpu_moe_bf16.py pins them to ``moe_forward_native`` on
CPU. The FP8 forms are the same two with FP8 GEMMs (``torch.ops.hpu.fp8_gemm_v2``): each activation row quantized with
its own scale (as ``linear_fp8_online``), the weight scales applied to the products. At Qwen4-35B-A3B's shape, one
layer on one card (devtools/hpu/moe_fp8_probe.py, compiled): 1 / 8 / 16 tokens 0.067 / 0.195 / 0.336 ms against
BF16's 0.066 / 0.288 / 0.526; 256 / 2048 tokens (all experts) 1.71 / 15.6 ms against 1.76 / 13.7.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization.w8a8_fp8 import W8A8FP8MoEMethod

# Gathered weights are tokens * top_k * (w13 + w2) rows: 50 MB a token for Qwen4-35B-A3B (top-8 of 256, 2048 x 512).
# Arbitrary crossover; not measured on a card.
GATHER_MAX_TOKENS = 16
# The all-experts intermediate is [tokens, num_experts, hidden] float32 at its widest: 0.5 GB for 256 tokens of
# Qwen4-35B-A3B. Arbitrary.
DENSE_BLOCK_TOKENS = 256


def bind(layer: torch.nn.Module) -> None:
    """Route ``layer`` (a ``FusedMoE`` of BF16 experts, or FP8 ones from :class:`HPUChannelFp8MoEMethod`) through
    :func:`routed_experts` as ``FusedMoE.hpu_table_moe``: tensor code a compiled part traces whole, without the
    dispatcher's tuple Dynamo cannot convert."""
    config = layer.moe_runner_config
    if (
        config.activation != "silu"
        or config.gemm1_alpha is not None
        or config.apply_router_weight_on_input
        or layer.moe_ep_size > 1
        or layer.moe_tp_size > 1
    ):
        raise NotImplementedError(
            "Gaudi BF16 experts are bias-free SwiGLU with routing weights on the output, on one card: "
            f"{config.activation=} {config.gemm1_alpha=} {config.apply_router_weight_on_input=} "
            f"{layer.moe_ep_size=} {layer.moe_tp_size=}"
        )

    def apply(hidden_states: torch.Tensor, topk_output) -> Optional[torch.Tensor]:
        if hidden_states.device.type != "hpu":
            # Host tensors on a Gaudi host (the CPU reference run of a card's model): the dispatcher's own path.
            return None
        topk_weights, topk_ids, _ = topk_output
        if hasattr(layer, "w13_weight_scale_k"):
            from sglang.srt.hardware_backend.hpu.moe_fp8_inplace import inplace_experts_fp8

            return inplace_experts_fp8(
                hidden_states, layer.w13_weight, layer.w2_weight, topk_ids, topk_weights,
                s13=layer.w13_weight_scale, s13k=layer.w13_weight_scale_k,
                s2=layer.w2_weight_scale, s2b=layer.w2_weight_scale_b,
            )
        return routed_experts(
            hidden_states=hidden_states,
            w13=layer.w13_weight,
            w2=layer.w2_weight,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_scale=getattr(layer, "w13_weight_scale", None),
            w2_scale=getattr(layer, "w2_weight_scale", None),
        )

    layer.hpu_table_moe = apply


def routed_experts(
    *,
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SwiGLU experts summed by routing weight.

    hidden_states [T, H]; w13 [E, 2 * I, H], gate rows first; w2 [E, H, I]; topk_ids / topk_weights [T, top_k].
    FP8 weights come with their per-channel scales, w13_scale [E, 2 * I] and w2_scale [E, H] FP32.
    """
    tokens = hidden_states.shape[0]
    if tokens == 0:
        return hidden_states
    topk_ids = topk_ids.long()
    if w13.dtype == torch.float8_e4m3fn:
        gathered = partial(_gathered_experts_fp8, s13=w13_scale, s2=w2_scale)
        dense = partial(_all_experts_fp8_block, s13=w13_scale, s2=w2_scale)
    else:
        gathered, dense = _gathered_experts, _all_experts
    if tokens <= GATHER_MAX_TOKENS:
        return gathered(hidden_states, w13, w2, topk_ids, topk_weights)
    blocks = [
        dense(
            hidden_states[start : start + DENSE_BLOCK_TOKENS],
            w13,
            w2,
            topk_ids[start : start + DENSE_BLOCK_TOKENS],
            topk_weights[start : start + DENSE_BLOCK_TOKENS],
        )
        for start in range(0, tokens, DENSE_BLOCK_TOKENS)
    ]
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)


def _gathered_experts(x, w13, w2, topk_ids, topk_weights):
    tokens, top_k = topk_ids.shape
    routes = topk_ids.reshape(-1)
    # [T * top_k, H, 1]: each token once per routed expert.
    x = x.unsqueeze(1).expand(tokens, top_k, x.shape[-1]).reshape(tokens * top_k, -1, 1)
    gate, up = torch.bmm(w13.index_select(0, routes), x).squeeze(-1).chunk(2, dim=-1)
    activated = (F.silu(gate) * up).unsqueeze(-1)
    out = torch.bmm(w2.index_select(0, routes), activated).reshape(tokens, top_k, -1)
    return _weighted_sum(out, topk_weights.unsqueeze(-1), dim=1, dtype=x.dtype)


def _all_experts(x, w13, w2, topk_ids, topk_weights):
    tokens = x.shape[0]
    experts, gate_up_rows, hidden = w13.shape
    gate, up = (
        F.linear(x, w13.reshape(experts * gate_up_rows, hidden))
        .reshape(tokens, experts, gate_up_rows)
        .chunk(2, dim=-1)
    )
    # [E, I, T] for the batched down projection: one matmul an expert over all tokens.
    activated = (F.silu(gate) * up).transpose(0, 1).transpose(1, 2).contiguous()
    out = torch.bmm(w2, activated)  # [E, H, T]
    route_weights = topk_weights.new_zeros(tokens, experts).scatter(1, topk_ids, topk_weights)
    routed = torch.zeros(tokens, experts, dtype=torch.bool, device=x.device).scatter(
        1, topk_ids, torch.ones_like(topk_ids, dtype=torch.bool)
    )
    # where, not a multiply by zero: an unrouted expert's product may be inf or nan.
    out = torch.where(routed.t().unsqueeze(1), out, torch.zeros_like(out))
    return _weighted_sum(out, route_weights.t().unsqueeze(1), dim=0, dtype=x.dtype).t().contiguous()


def _weighted_sum(out, weights, *, dim: int, dtype: torch.dtype):
    return (out.to(weights.dtype) * weights).sum(dim=dim).to(dtype)


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.hardware_backend.hpu.linear_fp8_online import _quantize_rows as quantize

    return quantize(x)


def _gathered_experts_fp8(x, w13, w2, topk_ids, topk_weights, *, s13, s2):
    """:func:`_gathered_experts` with FP8 weights: one FP8 batched GEMM a projection over the routed experts."""
    tokens, top_k = topk_ids.shape
    routes = topk_ids.reshape(-1)
    xq, xs = _quantize_rows(x)
    xq = xq.unsqueeze(1).expand(tokens, top_k, x.shape[-1]).reshape(tokens * top_k, 1, -1)
    xs = xs.unsqueeze(1).expand(tokens, top_k, 1).reshape(tokens * top_k, 1, 1)
    h = torch.ops.hpu.fp8_gemm_v2(xq, False, w13.index_select(0, routes), True, None, torch.bfloat16)
    gate, up = (h.float() * xs * s13.index_select(0, routes).unsqueeze(1)).chunk(2, dim=-1)
    activated = (F.silu(gate) * up).reshape(tokens * top_k, -1).to(x.dtype)
    aq, a_scale = _quantize_rows(activated)
    out = torch.ops.hpu.fp8_gemm_v2(aq.unsqueeze(1), False, w2.index_select(0, routes), True, None, torch.bfloat16)
    out = out.float() * a_scale.unsqueeze(1) * s2.index_select(0, routes).unsqueeze(1)
    return _weighted_sum(out.reshape(tokens, top_k, -1), topk_weights.unsqueeze(-1), dim=1, dtype=x.dtype)


def _all_experts_fp8(x, w13, w2, topk_ids, topk_weights, *, s13, s2):
    """:func:`_all_experts` with FP8 weights: the gate/up projection as one FP8 GEMM over every expert's rows, the
    down projection as one FP8 batched GEMM an expert."""
    tokens = x.shape[0]
    experts, gate_up_rows, hidden = w13.shape
    xq, xs = _quantize_rows(x)
    h = torch.ops.hpu.fp8_gemm_v2(
        xq, False, w13.reshape(experts * gate_up_rows, hidden), True, None, torch.bfloat16,
        A_scale_inv=xs, B_scale_inv=s13.reshape(1, -1),
    )
    gate, up = h.reshape(tokens, experts, gate_up_rows).chunk(2, dim=-1)
    activated = (F.silu(gate) * up).transpose(0, 1).contiguous()  # [E, T, I]
    aq, a_scale = _quantize_rows(activated)
    out = torch.ops.hpu.fp8_gemm_v2(aq, False, w2, True, None, torch.bfloat16)  # [E, T, H]
    out = out.float() * a_scale * s2.unsqueeze(1)
    route_weights = topk_weights.new_zeros(tokens, experts).scatter(1, topk_ids, topk_weights)
    routed = torch.zeros(tokens, experts, dtype=torch.bool, device=x.device).scatter(
        1, topk_ids, torch.ones_like(topk_ids, dtype=torch.bool)
    )
    # where, not a multiply by zero: an unrouted expert's product may be inf or nan.
    out = torch.where(routed.t().unsqueeze(-1), out, torch.zeros_like(out))
    return _weighted_sum(out, route_weights.t().unsqueeze(-1), dim=0, dtype=x.dtype)


_compiled_all_experts_fp8 = None


def _all_experts_fp8_block(x, w13, w2, topk_ids, topk_weights, *, s13, s2):
    """:func:`_all_experts_fp8` on a block of up to ``DENSE_BLOCK_TOKENS`` tokens as one compiled graph of that many
    rows (a short block padded with zero rows of zero routing weight). Prefill runs the layers eagerly, and the FP8
    form's quantize-and-scale steps are ~15 more eager ops a block than BF16's: a 250K-token prefill took 342 s
    against BF16's 284 s."""
    global _compiled_all_experts_fp8
    if _compiled_all_experts_fp8 is None:
        from sglang.srt.hardware_backend.hpu.regional_compile import compile_static

        _compiled_all_experts_fp8 = compile_static(_all_experts_fp8)
    tokens = x.shape[0]
    pad = DENSE_BLOCK_TOKENS - tokens
    if pad > 0:
        x = F.pad(x, (0, 0, 0, pad))
        topk_ids = F.pad(topk_ids, (0, 0, 0, pad))
        topk_weights = F.pad(topk_weights, (0, 0, 0, pad))
    out = _compiled_all_experts_fp8(x, w13, w2, topk_ids, topk_weights, s13=s13, s2=s2)
    return out[:tokens] if pad > 0 else out


class HPUChannelFp8MoEMethod(W8A8FP8MoEMethod):
    """An FP8 checkpoint's experts (``w8a8_fp8``: E4M3 weights, scales [E, rows, 1]) rearranged at load into
    moe_fp8_inplace's layout (decode reads each routed expert in place by id), run by what :func:`bind` installs; the
    Triton runner the base creates is never called on Gaudi."""

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        layer.w13_weight_scale.data.fill_(float("nan"))
        layer.w2_weight_scale.data.fill_(float("nan"))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.hardware_backend.hpu.linear_fp8_online import check_fp8_checkpoint

        what = f"experts of layer {getattr(layer, 'layer_id', '?')}"
        check_fp8_checkpoint(layer.w13_weight.data, layer.w13_weight_scale.data, what)
        check_fp8_checkpoint(layer.w2_weight.data, layer.w2_weight_scale.data, what)
        layer.w13_weight_scale = torch.nn.Parameter(layer.w13_weight_scale.data.float().squeeze(-1), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(layer.w2_weight_scale.data.float().squeeze(-1), requires_grad=False)
        from sglang.srt.hardware_backend.hpu.moe_fp8_inplace import to_inplace_layout

        w13e, s13k, w2b, s2b = to_inplace_layout(
            layer.w13_weight.data, layer.w13_weight_scale.data, layer.w2_weight.data, layer.w2_weight_scale.data
        )
        layer.w13_weight = torch.nn.Parameter(w13e, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2b, requires_grad=False)
        layer.w13_weight_scale_k = torch.nn.Parameter(s13k, requires_grad=False)
        layer.w2_weight_scale_b = torch.nn.Parameter(s2b, requires_grad=False)

    def apply(self, layer: torch.nn.Module, dispatch_output):
        raise NotImplementedError("Gaudi FP8 experts run through hardware_backend/hpu/moe_bf16.bind, which this layer lacks")
