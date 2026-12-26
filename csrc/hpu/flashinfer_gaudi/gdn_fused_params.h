// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Qwen GDN decode front/back kernels (kernels/gdn_conv_gate_bf16_gaudi2.c, kernels/gdn_gated_norm_bf16_gaudi2.c),
// shared by the glue and the PyTorch ops.
inline constexpr const char* kGdnConvGateGuid = "flashinfer_gaudi_gdn_conv_gate_bf16_gaudi2";
inline constexpr const char* kGdnGatedNormGuid = "flashinfer_gaudi_gdn_gated_norm_bf16_gaudi2";
struct GdnGatedNormParams {
    float epsilon;
    int32_t z_offset;
    int32_t silu_gate;
};
static_assert(sizeof(GdnGatedNormParams) == 12, "GDN gated norm scalar ABI");
