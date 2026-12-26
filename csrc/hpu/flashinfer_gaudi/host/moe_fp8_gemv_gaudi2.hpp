// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

// kernels/moe_fp8_gemv_gaudi2.h: routed-expert FP8 GEMV reading each expert's weights in place by id.
struct MoeFp8GemvGaudi2 {
    // Weights [E, K, N] (down projection) or [K, E, N] (gate/up projection).
    static constexpr const char* expert_major = "flashinfer_gaudi_moe_fp8_gemv_emajor_gaudi2";
    static constexpr const char* hidden_major = "flashinfer_gaudi_moe_fp8_gemv_kmajor_gaudi2";
    explicit MoeFp8GemvGaudi2(bool hiddenMajor) : hiddenMajor_(hiddenMajor) {}
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);

private:
    bool hiddenMajor_;
};

// kernels/moe_fp8_act_gaudi2.c: between the two GEMVs, split sum + SiLU * up + E4M3 quantization (router weight
// folded into the scale).
struct MoeFp8ActGaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_moe_fp8_act_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* inDefs,
        tpc_lib_api::HabanaKernelInstantiation* outDefs);
};
