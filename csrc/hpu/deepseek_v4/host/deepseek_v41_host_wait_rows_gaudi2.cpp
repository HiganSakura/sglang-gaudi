// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_host_wait_rows_gaudi2.hpp"

#include <cstring>
#include <initializer_list>

extern unsigned char _binary___deepseek_v41_host_wait_rows_bf16_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_host_wait_rows_bf16_gaudi2_o_end;

namespace {
constexpr uint64_t kHidden = 5120;
constexpr uint64_t kVectorWidth = 128;
constexpr uint64_t kWords = 64;
constexpr uint64_t kMaxRows = 64;

void MapDimension(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, unsigned indexDim, int a,
                  int startB, int endB) {
    pattern.mapping[tensorDim].indexSpaceDim = indexDim;
    pattern.mapping[tensorDim].a = a;
    pattern.mapping[tensorDim].start_b = startB;
    pattern.mapping[tensorDim].end_b = endB;
}

bool Fits(tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, uint64_t dim0, uint64_t dim1, unsigned dims) {
    const bool ok = tensor.geometry.dataType == type && tensor.geometry.dims == dims &&
        tensor.geometry.maxSizes[0] == dim0 && (dims == 1 || tensor.geometry.maxSizes[1] == dim1);
    tensor.geometry.dataType = type;
    return ok;
}
}  // namespace

tpc_lib_api::GlueCodeReturn DeepseekV41HostWaitRowsGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]) {
    std::strcpy(kernelName, name);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn DeepseekV41HostWaitRowsGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const uint64_t rows = in->inputTensors[2].geometry.dims == 2 ? in->inputTensors[2].geometry.maxSizes[1] : 0;
    if (!Fits(in->inputTensors[0], DATA_I32, kWords, 0, 1) || !Fits(in->inputTensors[1], DATA_I32, kWords, 0, 1) ||
        rows == 0 || rows > kMaxRows || !Fits(in->inputTensors[2], DATA_BF16, kHidden, rows, 2) ||
        !Fits(in->inputTensors[3], DATA_BF16, kHidden, rows, 2)) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (!Fits(in->outputTensors[0], DATA_BF16, kHidden, rows, 2)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = kHidden / kVectorWidth;
    out->indexSpaceGeometry[1] = rows;
    for (unsigned input = 0; input < 2; ++input) {
        MapDimension(out->inputTensorAccessPattern[input], 0, 0, 0, 0, kWords - 1);
    }
    for (auto* pattern : {&out->inputTensorAccessPattern[2], &out->inputTensorAccessPattern[3],
                          &out->outputTensorAccessPattern[0]}) {
        MapDimension(*pattern, 0, 0, kVectorWidth, 0, kVectorWidth - 1);
        MapDimension(*pattern, 1, 1, 1, 0, 0);
    }
    out->kernel.paramsNr = 0;
    const unsigned char* start = &_binary___deepseek_v41_host_wait_rows_bf16_gaudi2_o_start;
    const unsigned char* end = &_binary___deepseek_v41_host_wait_rows_bf16_gaudi2_o_end;
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = end - start;
    if (capacity < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, start, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
