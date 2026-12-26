// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// MoE router top-k kernel (kernels/moe_route_topk_bf16_gaudi2.c), shared by the glue and the PyTorch op.
inline constexpr const char* kMoeRouteTopkGuid = "flashinfer_gaudi_moe_route_topk_bf16_gaudi2";
struct MoeRouteTopkParams {
    int32_t top_k;
};
static_assert(sizeof(MoeRouteTopkParams) == 4, "MoE route top-k scalar ABI");
