// SPDX-License-Identifier: Apache-2.0
#include "deepseek_v41_mla_rows_gaudi2.hpp"
#include <cstring>
extern unsigned char _binary___deepseek_v41_mla_softmax_rows_gaudi2_o_start;
extern unsigned char _binary___deepseek_v41_mla_softmax_rows_gaudi2_o_end;

tpc_lib_api::GlueCodeReturn DeepseekV41MlaRowsGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto matches = [](const Tensor& t, unsigned type, unsigned dims, uint64_t width) {
        return t.geometry.dataType == type && t.geometry.dims == dims && t.geometry.maxSizes[0] == width;
    };
    // logits [W, heads, B] f32, mask [W, B] f32, sink [heads] f32, scale [1] f32 -> probabilities [W, heads, B] f32.
    const auto& g = in->inputTensors[0].geometry;
    const auto width = g.maxSizes[0], heads = g.maxSizes[1], batch = g.maxSizes[2];
    if (!matches(in->inputTensors[0], DATA_F32, 3, width) || !width || width > 640 || width % 64 ||
        !heads || heads > 64 || !batch || batch > 64 ||
        !matches(in->inputTensors[1], DATA_F32, 2, width) || in->inputTensors[1].geometry.maxSizes[1] != batch ||
        !matches(in->inputTensors[2], DATA_F32, 1, heads) ||
        !matches(in->inputTensors[3], DATA_F32, 1, 1)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!matches(in->outputTensors[0], DATA_F32, 3, width) || in->outputTensors[0].geometry.maxSizes[1] != heads ||
        in->outputTensors[0].geometry.maxSizes[2] != batch) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    for (unsigned i = 0; i < 4; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    out->indexSpaceRank = 2;
    out->indexSpaceGeometry[0] = heads;
    out->indexSpaceGeometry[1] = batch;
    out->inputTensorAccessPattern[0].allRequired = false;
    out->inputTensorAccessPattern[0].mapping[0] = {0, 0, 0, float(width - 1)};
    out->inputTensorAccessPattern[0].mapping[1] = {0, 1, 0, 0};
    out->inputTensorAccessPattern[0].mapping[2] = {1, 1, 0, 0};
    out->inputTensorAccessPattern[1].allRequired = false;
    out->inputTensorAccessPattern[1].mapping[0] = {0, 0, 0, float(width - 1)};
    out->inputTensorAccessPattern[1].mapping[1] = {1, 1, 0, 0};
    out->outputTensorAccessPattern[0] = out->inputTensorAccessPattern[0];
    auto* first = &_binary___deepseek_v41_mla_softmax_rows_gaudi2_o_start;
    auto* last = &_binary___deepseek_v41_mla_softmax_rows_gaudi2_o_end;
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = last - first;
    if (capacity < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, first, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
