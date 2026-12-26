"""Gaudi MoE router for decode-sized batches: the top-k of the router logits and the softmax over the kept ones in
one TPC kernel (csrc/hpu/flashinfer_gaudi ``moe_route_topk``), in place of torch.topk's bitonic sort and a k-wide
softmax (``fused_topk_torch_native``, ~20 us of serial nodes a layer at one token on Gaudi2). Ties go to the lower
expert id; ids are int32 (the in-place expert kernels' route type).

:class:`RouteTopK` wraps a layer's :class:`~sglang.srt.layers.moe.topk.TopK` after the weights are loaded; batches
over :data:`MAX_TOKENS` rows (prefill) and calls with an EPLB dispatch or a padded-token count go to the wrapped one.
"""

from __future__ import annotations

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.topk import build_precomputed_topk_output

MAX_TOKENS = 64


class RouteTopK(torch.nn.Module):
    def __init__(self, topk: torch.nn.Module, layer_id: int):
        super().__init__()
        from sglang.srt.hardware_backend.hpu import gdn_native

        gdn_native.load()
        if not hasattr(torch.ops.custom_op, "flashinfer_gaudi_moe_route_topk"):
            raise RuntimeError("the native library does not register custom_op::flashinfer_gaudi_moe_route_topk")
        config = topk.topk_config
        if (
            not config.renormalize
            or config.scoring_func != "softmax"
            or config.correction_bias is not None
            or config.custom_routing_function is not None
            or config.use_grouped_topk
            or config.num_fused_shared_experts
            or config.routed_scaling_factor not in (None, 1.0)
            or config.top_k > 64
            or getattr(topk, "enable_waterfill", False)
            or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
            or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        ):
            raise NotImplementedError(f"the Gaudi route top-k kernel takes a renormalized softmax top-k, got {config}")
        self.topk = topk
        self.layer_id = layer_id

    def forward(self, hidden_states, router_logits, *, num_token_non_padded=None, expert_location_dispatch_info=None,
                **kwargs):
        if (
            router_logits.shape[0] > MAX_TOKENS
            or num_token_non_padded is not None
            or expert_location_dispatch_info is not None
            or kwargs
        ):
            return self.topk(hidden_states, router_logits, num_token_non_padded=num_token_non_padded,
                             expert_location_dispatch_info=expert_location_dispatch_info, **kwargs)
        config = self.topk.topk_config
        weights, ids = torch.ops.custom_op.flashinfer_gaudi_moe_route_topk(router_logits, config.top_k)
        return build_precomputed_topk_output(weights, ids, config, self.layer_id)

    def empty_topk_output(self, device):
        return self.topk.empty_topk_output(device)


def route_topk(logits: torch.Tensor, top_k: int) -> tuple:
    """(weights [T, k] FP32, ids [T, k] int32) of BF16 router logits [T, E]."""
    return torch.ops.custom_op.flashinfer_gaudi_moe_route_topk(logits, top_k)
