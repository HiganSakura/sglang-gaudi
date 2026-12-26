// SPDX-License-Identifier: Apache-2.0
/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

#include <dlfcn.h>

#include <cstring>

#include "add_rmsnorm_quant_bf16_gaudi2.hpp"
#include "dflash2_score_select_i64_bf16_f32_gaudi2.hpp"
#include "dflash2_select_path_i64_f32_gaudi2.hpp"
#include "gdn_mtp_packed_f32_gaudi2.hpp"
#include "gdn_mtp_prepared_f32_gaudi2.hpp"
#include "gdn_packed_decode_f32_gaudi2.hpp"
#include "gated_rmsnorm_quant_bf16_gaudi2.hpp"
#include "gdn_conv_silu_bf16_gaudi2.hpp"
#include "gdn_state_update_bf16_gaudi2.hpp"
#include "moe_fp8_gemv_gaudi2.hpp"
#include "hc_gaudi2.hpp"
#include "gdn_fused_gaudi2.hpp"
#include "../gdn_fused_params.h"
#include "moe_route_topk_gaudi2.hpp"
#include "qsa_select_gaudi2.hpp"
#include "../qsa_select_params.h"
#include "../moe_route_params.h"
#include "../hc_params.h"
#include "silu_and_mul_bf16_gaudi2.hpp"
#include "silu_mul_quant_bf16_gaudi2.hpp"
#include "block_fp8_dequant_gaudi2.hpp"

namespace {
constexpr uint32_t kCustomKernels = 25;

// GC_KERNEL_PATH names one library when the recipe cache is on, and naming a custom one replaces Synapse's stock
// database, so this library answers its own GUIDs and forwards everything else to the stock TPC library. Opened by
// soname: the copy next to the libSynapse the process loaded (LD_LIBRARY_PATH), the vendored package in deployment.
void* stock_library() {
    static void* handle = dlopen("libtpc_kernels.so", RTLD_NOW | RTLD_LOCAL);
    return handle;
}
template <typename Function>
Function stock_symbol(const char* name) {
    void* handle = stock_library();
    return handle ? reinterpret_cast<Function>(dlsym(handle, name)) : nullptr;
}
bool custom_guid(const char* name) {
    constexpr char prefix[] = "flashinfer_gaudi_";
    return std::strncmp(name, prefix, sizeof(prefix) - 1) == 0;
}
}  // namespace

namespace tpc_lib_api {
// Opaque here: stock kernels receive it unchanged, custom kernels keep their declared layout.
struct _TensorManipulationSuggestion;
}

extern "C" {

uint64_t GetLibVersion() {
    auto stock = stock_symbol<tpc_lib_api::pfnGetLibVersion>("GetLibVersion");
    return stock ? stock() : 0;
}

tpc_lib_api::GlueCodeReturn GetSuggestedManipulation(
    const tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::_TensorManipulationSuggestion* suggestion) {
    if (!params || !suggestion || custom_guid(params->guid.name)) return tpc_lib_api::GLUE_FAILED;
    auto stock = stock_symbol<decltype(&GetSuggestedManipulation)>("GetSuggestedManipulation");
    return stock ? stock(params, suggestion) : tpc_lib_api::GLUE_FAILED;
}

tpc_lib_api::GlueCodeReturn GetSupportedDataLayouts(
    const tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::NodeDataLayouts* layouts,
    uint32_t* count) {
    if (!params || !count) return tpc_lib_api::GLUE_FAILED;
    if (custom_guid(params->guid.name)) {
        // One don't-care layout: zero layouts fails the compilation.
        *count = 1;
        if (layouts) {
            for (uint32_t i = 0; i < layouts->inputTensorNr; ++i)
                std::memset(layouts->inputs[i].layout, 'x', sizeof(layouts->inputs[i].layout));
            for (uint32_t i = 0; i < layouts->outputTensorNr; ++i)
                std::memset(layouts->outputs[i].layout, 'x', sizeof(layouts->outputs[i].layout));
            for (uint32_t i = 0; i < layouts->shapeTensorNr; ++i)
                std::memset(layouts->shapeTensors[i].layout, 'x', sizeof(layouts->shapeTensors[i].layout));
        }
        return tpc_lib_api::GLUE_SUCCESS;
    }
    auto stock = stock_symbol<tpc_lib_api::pfnGetSupportedDataLayout>("GetSupportedDataLayouts");
    return stock ? stock(params, layouts, count) : tpc_lib_api::GLUE_FAILED;
}

tpc_lib_api::GlueCodeReturn GetKernelGuids(
    tpc_lib_api::DeviceId deviceId,
    uint32_t* kernelCount,
    tpc_lib_api::GuidInfo* guids)
{
    if (kernelCount == nullptr) return tpc_lib_api::GLUE_FAILED;
    auto stock = stock_symbol<decltype(&GetKernelGuids)>("GetKernelGuids");
    if (!stock) return tpc_lib_api::GLUE_FAILED;
    if (deviceId != tpc_lib_api::DEVICE_ID_GAUDI2) return stock(deviceId, kernelCount, guids);
    uint32_t stock_count = 0;
    const auto status = stock(deviceId, &stock_count, nullptr);
    if (status != tpc_lib_api::GLUE_SUCCESS) return status;
    const uint32_t capacity = *kernelCount;
    *kernelCount = kCustomKernels + stock_count;
    if (guids == nullptr || capacity == 0) return tpc_lib_api::GLUE_SUCCESS;
    if (capacity < *kernelCount) return tpc_lib_api::GLUE_FAILED;
    if (guids != nullptr) {
        std::memset(guids, 0, kCustomKernels * sizeof(tpc_lib_api::GuidInfo));
        GdnPackedDecodeF32Gaudi2 decodeKernel;
        GdnMtpPackedF32Gaudi2 mtpKernel;
        GdnMtpPreparedF32Gaudi2 preparedMtpKernel;
        DFlash2SelectPathI64F32Gaudi2 selectKernel;
        DFlash2ScoreSelectI64Bf16F32Gaudi2 scoreSelectKernel;
        decodeKernel.GetKernelName(guids[0].name);
        mtpKernel.GetKernelName(guids[1].name);
        selectKernel.GetKernelName(guids[2].name);
        scoreSelectKernel.GetKernelName(guids[3].name);
        preparedMtpKernel.GetKernelName(guids[4].name);
        std::strcpy(guids[5].name, SiluAndMulBf16Gaudi2::name);
        std::strcpy(guids[6].name, SiluMulQuantBf16Gaudi2::name);
        std::strcpy(guids[7].name, BlockFp8DequantGaudi2::name);
        std::strcpy(guids[8].name, AddRmsNormQuantBf16Gaudi2::name);
        std::strcpy(guids[9].name, GdnStateUpdateBf16Gaudi2::name);
        std::strcpy(guids[10].name, GatedRmsNormQuantBf16Gaudi2::name);
        std::strcpy(guids[11].name, GdnConvSiluBf16Gaudi2::name);
        std::strcpy(guids[12].name, MoeFp8GemvGaudi2::expert_major);
        std::strcpy(guids[13].name, MoeFp8GemvGaudi2::hidden_major);
        std::strcpy(guids[14].name, MoeFp8ActGaudi2::name);
        std::strcpy(guids[15].name, kHcCombineNormGuid);
        std::strcpy(guids[16].name, kHcNormGuid);
        std::strcpy(guids[17].name, kHcMixGuid);
        std::strcpy(guids[18].name, kGdnConvGateGuid);
        std::strcpy(guids[19].name, kGdnGatedNormGuid);
        std::strcpy(guids[20].name, kMoeRouteTopkGuid);
        std::strcpy(guids[21].name, kQsaSelectThresholdGuid);
        std::strcpy(guids[22].name, kQsaSelectEmitGuid);
        std::strcpy(guids[23].name, kQsaSelectMaskGuid);
        std::strcpy(guids[24].name, kQsaSelectEmitSparseGuid);
    }
    return stock(deviceId, &stock_count, guids + kCustomKernels);
}

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(
    tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::HabanaKernelInstantiation* instance)
{
    if (!params || !instance) return tpc_lib_api::GLUE_FAILED;
    char kernelName[tpc_lib_api::MAX_NODE_NAME];
    GdnPackedDecodeF32Gaudi2 kernel;
    kernel.GetKernelName(kernelName);
    if (std::strcmp(params->guid.name, kernelName) == 0) {
        return kernel.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, GdnStateUpdateBf16Gaudi2::name) == 0) {
        return GdnStateUpdateBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, SiluAndMulBf16Gaudi2::name) == 0) {
        return SiluAndMulBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, SiluMulQuantBf16Gaudi2::name) == 0) {
        return SiluMulQuantBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, GatedRmsNormQuantBf16Gaudi2::name) == 0) {
        return GatedRmsNormQuantBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, MoeFp8GemvGaudi2::expert_major) == 0) {
        return MoeFp8GemvGaudi2{false}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, MoeFp8GemvGaudi2::hidden_major) == 0) {
        return MoeFp8GemvGaudi2{true}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, MoeFp8ActGaudi2::name) == 0) {
        return MoeFp8ActGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kHcCombineNormGuid) == 0) {
        return HcNormGaudi2{true}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kHcNormGuid) == 0) {
        return HcNormGaudi2{false}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kHcMixGuid) == 0) {
        return HcMixGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kGdnConvGateGuid) == 0) {
        return GdnConvGateGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kGdnGatedNormGuid) == 0) {
        return GdnGatedNormGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kMoeRouteTopkGuid) == 0) {
        return MoeRouteTopkGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kQsaSelectThresholdGuid) == 0) {
        return QsaSelectGaudi2{false}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kQsaSelectEmitGuid) == 0) {
        return QsaSelectGaudi2{true}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kQsaSelectMaskGuid) == 0) {
        return QsaSelectGaudi2{false, true}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, kQsaSelectEmitSparseGuid) == 0) {
        return QsaSelectEmitSparseGaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, GdnConvSiluBf16Gaudi2::name) == 0) {
        return GdnConvSiluBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, BlockFp8DequantGaudi2::name) == 0) {
        return BlockFp8DequantGaudi2{}.GetGcDefinitions(params, instance);
    }
    GdnMtpPackedF32Gaudi2 mtpKernel;
    mtpKernel.GetKernelName(kernelName);
    if (std::strcmp(params->guid.name, kernelName) == 0) {
        return mtpKernel.GetGcDefinitions(params, instance);
    }
    DFlash2SelectPathI64F32Gaudi2 selectKernel;
    selectKernel.GetKernelName(kernelName);
    if (std::strcmp(params->guid.name, kernelName) == 0) {
        return selectKernel.GetGcDefinitions(params, instance);
    }
    GdnMtpPreparedF32Gaudi2 preparedMtpKernel;
    preparedMtpKernel.GetKernelName(kernelName);
    if (std::strcmp(params->guid.name, kernelName) == 0) {
        return preparedMtpKernel.GetGcDefinitions(params, instance);
    }
    DFlash2ScoreSelectI64Bf16F32Gaudi2 scoreSelectKernel;
    scoreSelectKernel.GetKernelName(kernelName);
    if (std::strcmp(params->guid.name, kernelName) == 0) {
        return scoreSelectKernel.GetGcDefinitions(params, instance);
    }
    if (std::strcmp(params->guid.name, AddRmsNormQuantBf16Gaudi2::name) == 0) {
        return AddRmsNormQuantBf16Gaudi2{}.GetGcDefinitions(params, instance);
    }
    auto stock = stock_symbol<decltype(&InstantiateTpcKernel)>("InstantiateTpcKernel");
    return stock ? stock(params, instance) : tpc_lib_api::GLUE_NODE_NOT_FOUND;
}

tpc_lib_api::GlueCodeReturn GetShapeInference(
    tpc_lib_api::DeviceId deviceId,
    tpc_lib_api::ShapeInferenceParams* params,
    tpc_lib_api::ShapeInferenceOutput* output)
{
    if (!params || !output) return tpc_lib_api::GLUE_FAILED;
    const auto* guid = params->pGuid ? params->pGuid : &params->guid;
    if (custom_guid(guid->name)) return tpc_lib_api::GLUE_SUCCESS;
    auto stock = stock_symbol<decltype(&GetShapeInference)>("GetShapeInference");
    return stock ? stock(deviceId, params, output) : tpc_lib_api::GLUE_SUCCESS;
}

}  // extern "C"
