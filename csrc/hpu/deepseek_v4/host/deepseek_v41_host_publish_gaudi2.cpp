// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_host_publish_gaudi2.hpp"

#include <cstring>

extern unsigned char _binary___deepseek_v41_host_publish_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_host_publish_gaudi2_o_end;

namespace {
// The mailbox layout of kernels/deepseek_v41_host_publish_gaudi2.c and rust/sglang-hpu-moe/src/mailbox.rs.
constexpr uint64_t kHidden = 5120;
constexpr uint64_t kMailboxWords = 896 + 64 * kHidden / 2 + 64 + 64 * 64;   // rows, slack, the rows' lane sums
constexpr uint64_t kWords = 64;
constexpr uint64_t kTopk = 6;
constexpr uint64_t kMaxRows = 64;

bool Fits(tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, uint64_t dim0, uint64_t dim1, unsigned dims) {
    const bool ok = tensor.geometry.dataType == type && tensor.geometry.dims == dims &&
        tensor.geometry.maxSizes[0] == dim0 && (dims == 1 || tensor.geometry.maxSizes[1] == dim1);
    tensor.geometry.dataType = type;
    return ok;
}

// The one member reads and writes every element.
void Whole(tpc_lib_api::TensorAccessPattern& pattern, uint64_t dim0, uint64_t dim1) {
    const uint64_t sizes[2] = {dim0, dim1};
    for (unsigned dim = 0; dim < 2; ++dim) {
        pattern.mapping[dim].indexSpaceDim = 0;
        pattern.mapping[dim].a = 0;
        pattern.mapping[dim].start_b = 0;
        pattern.mapping[dim].end_b = static_cast<float>(sizes[dim] - 1);
    }
}
}  // namespace

tpc_lib_api::GlueCodeReturn DeepseekV41HostPublishGaudi2::GetKernelName(char kernelName[tpc_lib_api::MAX_NODE_NAME]) {
    std::strcpy(kernelName, name);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn DeepseekV41HostPublishGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (in->inputTensorNr != 6) { in->inputTensorNr = 6; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const uint64_t rows = in->inputTensors[4].geometry.dims == 2 ? in->inputTensors[4].geometry.maxSizes[1] : 0;
    if (!Fits(in->inputTensors[0], DATA_I32, kMailboxWords, 0, 1) || !Fits(in->inputTensors[1], DATA_I32, kWords, 0, 1) ||
        rows == 0 || rows > kMaxRows ||
        !Fits(in->inputTensors[2], DATA_I32, kTopk, rows, 2) || !Fits(in->inputTensors[3], DATA_F32, kTopk, rows, 2) ||
        !Fits(in->inputTensors[4], DATA_BF16, kHidden, rows, 2) ||
        !Fits(in->inputTensors[5], DATA_I32, in->inputTensors[5].geometry.maxSizes[0], 0, 1)) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (!Fits(in->outputTensors[0], DATA_I32, kWords, 0, 1)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = 1;
    Whole(out->inputTensorAccessPattern[0], kMailboxWords, 1);
    Whole(out->inputTensorAccessPattern[1], kWords, 1);
    Whole(out->inputTensorAccessPattern[2], kTopk, rows);
    Whole(out->inputTensorAccessPattern[3], kTopk, rows);
    Whole(out->inputTensorAccessPattern[4], kHidden, rows);
    Whole(out->inputTensorAccessPattern[5], in->inputTensors[5].geometry.maxSizes[0], 1);
    Whole(out->outputTensorAccessPattern[0], kWords, 1);
    out->kernel.paramsNr = 0;
    const unsigned char* start = &_binary___deepseek_v41_host_publish_gaudi2_o_start;
    const unsigned char* end = &_binary___deepseek_v41_host_publish_gaudi2_o_end;
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = end - start;
    if (capacity < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, start, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
