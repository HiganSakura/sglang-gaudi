// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

// Inputs x [rows, H*128] BF16, gate SiLU(z) [rows, H*128] BF16, weight [128] BF16; outputs FP8 [rows, H*128] and
// scales [rows, 1] F32. Scalars: GatedRmsNormQuantParams (epsilon, 1 / 128).
struct GatedRmsNormQuantParams {
    float epsilon;
    float inverse_head;
};

class GatedRmsNormQuantBf16Gaudi2 {
public:
    static constexpr const char* name = "flashinfer_gaudi_gated_rmsnorm_quant_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* params,
        tpc_lib_api::HabanaKernelInstantiation* instance);
};
