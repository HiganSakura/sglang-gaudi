// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

// kernels/hc_combine_norm_bf16_gaudi2.c (combine + norm, or the norm alone) and
// kernels/hc_mix_bf16_gaudi2.c.
struct HcNormGaudi2 {
    explicit HcNormGaudi2(bool combine) : combine_(combine) {}
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);

private:
    bool combine_;
};

struct HcMixGaudi2 {
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);
};
