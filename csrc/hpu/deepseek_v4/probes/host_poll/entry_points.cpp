// SPDX-License-Identifier: Apache-2.0
// The host-poll probe's kernel library: one custom GUID; every other GUID is the stock library's.
#include <cstring>
#include <dlfcn.h>

#include "tpc_kernel_lib_interface.h"

extern unsigned char _binary___deepseek_v41_host_poll_i32_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_host_poll_i32_gaudi2_o_end;

namespace {
constexpr char kName[] = "custom_deepseek_v41_host_poll_i32_gaudi2";
constexpr uint64_t kElements = 64;

void* stock_library() {
    static void* handle = dlopen("/usr/lib/habanalabs/libtpc_kernels.so", RTLD_NOW | RTLD_LOCAL);
    return handle;
}
template<typename Function> Function stock_symbol(const char* name) {
    void* handle = stock_library();
    return handle ? reinterpret_cast<Function>(dlsym(handle, name)) : nullptr;
}
bool ours(const char* name) { return std::strcmp(name, kName) == 0; }

bool fits(tpc_lib_api::Tensor& tensor) {
    const bool ok = tensor.geometry.dataType == tpc_lib_api::DATA_I32 && tensor.geometry.dims == 1 &&
        tensor.geometry.maxSizes[0] == kElements;
    tensor.geometry.dataType = tpc_lib_api::DATA_I32;
    tensor.geometry.dims = 1;
    tensor.geometry.maxSizes[0] = kElements;
    return ok;
}

void whole(tpc_lib_api::TensorAccessPattern& pattern) {
    pattern.mapping[0].indexSpaceDim = 0;
    pattern.mapping[0].a = 0;
    pattern.mapping[0].start_b = 0;
    pattern.mapping[0].end_b = kElements - 1;
}

tpc_lib_api::GlueCodeReturn instantiate(tpc_lib_api::HabanaKernelParams* in,
                                        tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!fits(in->inputTensors[0]) || !fits(in->inputTensors[1])) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!fits(in->outputTensors[0])) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    whole(out->inputTensorAccessPattern[0]);
    whole(out->inputTensorAccessPattern[1]);
    whole(out->outputTensorAccessPattern[0]);
    out->kernel.paramsNr = 0;
    const unsigned char* start = &_binary___deepseek_v41_host_poll_i32_gaudi2_o_start;
    const unsigned char* end = &_binary___deepseek_v41_host_poll_i32_gaudi2_o_end;
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = end - start;
    if (capacity < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, start, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
}  // namespace

namespace tpc_lib_api {
struct _TensorManipulationSuggestion;
}

extern "C" {
uint64_t GetLibVersion() {
    auto stock = stock_symbol<tpc_lib_api::pfnGetLibVersion>("GetLibVersion");
    return stock ? stock() : 0;
}

tpc_lib_api::GlueCodeReturn GetSuggestedManipulation(const tpc_lib_api::HabanaKernelParams* params,
                                                     tpc_lib_api::_TensorManipulationSuggestion* suggestion) {
    if (!params || !suggestion || ours(params->guid.name)) return tpc_lib_api::GLUE_FAILED;
    auto stock = stock_symbol<decltype(&GetSuggestedManipulation)>("GetSuggestedManipulation");
    return stock ? stock(params, suggestion) : tpc_lib_api::GLUE_FAILED;
}

tpc_lib_api::GlueCodeReturn GetSupportedDataLayouts(const tpc_lib_api::HabanaKernelParams* params,
                                                    tpc_lib_api::NodeDataLayouts* layouts, uint32_t* count) {
    if (!params || !count) return tpc_lib_api::GLUE_FAILED;
    if (ours(params->guid.name)) {
        *count = 1;
        if (layouts) {
            for (uint32_t i = 0; i < layouts->inputTensorNr; ++i)
                std::memset(layouts->inputs[i].layout, 'x', sizeof(layouts->inputs[i].layout));
            for (uint32_t i = 0; i < layouts->outputTensorNr; ++i)
                std::memset(layouts->outputs[i].layout, 'x', sizeof(layouts->outputs[i].layout));
        }
        return tpc_lib_api::GLUE_SUCCESS;
    }
    auto stock = stock_symbol<tpc_lib_api::pfnGetSupportedDataLayout>("GetSupportedDataLayouts");
    return stock ? stock(params, layouts, count) : tpc_lib_api::GLUE_FAILED;
}

tpc_lib_api::GlueCodeReturn GetKernelGuids(tpc_lib_api::DeviceId deviceId, uint32_t* kernelCount,
                                           tpc_lib_api::GuidInfo* guids) {
    if (!kernelCount) return tpc_lib_api::GLUE_FAILED;
    auto stock = stock_symbol<decltype(&GetKernelGuids)>("GetKernelGuids");
    if (!stock) return tpc_lib_api::GLUE_FAILED;
    if (deviceId != tpc_lib_api::DEVICE_ID_GAUDI2) return stock(deviceId, kernelCount, guids);
    uint32_t stock_count = 0;
    auto status = stock(deviceId, &stock_count, nullptr);
    if (status != tpc_lib_api::GLUE_SUCCESS) return status;
    const uint32_t capacity = *kernelCount;
    *kernelCount = stock_count + 1;
    if (!guids || capacity == 0) return tpc_lib_api::GLUE_SUCCESS;
    if (capacity < *kernelCount) return tpc_lib_api::GLUE_FAILED;
    std::memset(guids, 0, sizeof(*guids));
    std::strcpy(guids[0].name, kName);
    return stock(deviceId, &stock_count, guids + 1);
}

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                 tpc_lib_api::HabanaKernelInstantiation* instance) {
    if (!params || !instance) return tpc_lib_api::GLUE_FAILED;
    if (ours(params->guid.name)) return instantiate(params, instance);
    auto stock = stock_symbol<decltype(&InstantiateTpcKernel)>("InstantiateTpcKernel");
    return stock ? stock(params, instance) : tpc_lib_api::GLUE_NODE_NOT_FOUND;
}

tpc_lib_api::GlueCodeReturn GetShapeInference(tpc_lib_api::DeviceId deviceId,
                                              const tpc_lib_api::ShapeInferenceParams* params,
                                              tpc_lib_api::ShapeInferenceOutput* output) {
    if (!params || !output) return tpc_lib_api::GLUE_FAILED;
    const auto* guid = params->pGuid ? params->pGuid : &params->guid;
    if (ours(guid->name)) return tpc_lib_api::GLUE_SUCCESS;
    auto stock = stock_symbol<decltype(&GetShapeInference)>("GetShapeInference");
    return stock ? stock(deviceId, params, output) : tpc_lib_api::GLUE_SUCCESS;
}
}
