// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_host_ring_gaudi2.hpp"

#include <cstring>

extern unsigned char _binary___deepseek_v41_host_ring_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_host_ring_gaudi2_o_end;

namespace {
constexpr uint64_t kWords = 64;

bool Words(tpc_lib_api::Tensor& tensor) {
    const bool ok = tensor.geometry.dataType == tpc_lib_api::DATA_I32 && tensor.geometry.dims == 1 &&
        tensor.geometry.maxSizes[0] == kWords;
    tensor.geometry.dataType = tpc_lib_api::DATA_I32;
    return ok;
}

void Whole(tpc_lib_api::TensorAccessPattern& pattern) {
    pattern.mapping[0].indexSpaceDim = 0;
    pattern.mapping[0].a = 0;
    pattern.mapping[0].start_b = 0;
    pattern.mapping[0].end_b = static_cast<float>(kWords - 1);
}
}  // namespace

tpc_lib_api::GlueCodeReturn DeepseekV41HostRingGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]) {
    std::strcpy(kernelName, name);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn DeepseekV41HostRingGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (in->inputTensorNr != 2) { in->inputTensorNr = 2; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (!Words(in->inputTensors[0]) || !Words(in->inputTensors[1])) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Words(in->outputTensors[0])) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    Whole(out->inputTensorAccessPattern[0]);
    Whole(out->inputTensorAccessPattern[1]);
    Whole(out->outputTensorAccessPattern[0]);
    out->kernel.paramsNr = 0;
    const unsigned char* start = &_binary___deepseek_v41_host_ring_gaudi2_o_start;
    const unsigned char* end = &_binary___deepseek_v41_host_ring_gaudi2_o_end;
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = end - start;
    if (capacity < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, start, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
