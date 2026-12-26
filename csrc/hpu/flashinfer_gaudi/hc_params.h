// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Scalar ABI of the hyper-connection kernels (kernels/hc_*_bf16_gaudi2.c), shared by the glue and the PyTorch ops.
// hc_mix is built for Qwen4's 4 streams (HC_STREAMS in the kernel).
inline constexpr const char* kHcCombineNormGuid = "flashinfer_gaudi_hc_combine_norm_bf16_gaudi2";
inline constexpr const char* kHcNormGuid = "flashinfer_gaudi_hc_norm_bf16_gaudi2";
inline constexpr const char* kHcMixGuid = "flashinfer_gaudi_hc_mix_bf16_gaudi2";
inline constexpr int64_t kHcStreams = 4;
struct HcNormParams {
    float epsilon;
    float inverse_hidden;
    float inverse_streams;
    int32_t hidden;
};
struct HcMixParams {
    float inverse_streams;
};
static_assert(sizeof(HcNormParams) == 16 && sizeof(HcMixParams) == 4, "hyper-connection scalar ABI");
