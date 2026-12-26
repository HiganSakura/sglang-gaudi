// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

// Inputs x [B, W] BF16, conv pool [slots, 3, W] BF16 (taps-major history, updated in place), weight [4, W] BF16,
// slot indices [B] I32; output SiLU(conv) [B, W] BF16. W a multiple of 128.
class GdnConvSiluBf16Gaudi2 {
public:
    static constexpr const char* name = "flashinfer_gaudi_gdn_conv_silu_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* params,
        tpc_lib_api::HabanaKernelInstantiation* instance);
};
