// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <initializer_list>

#include "../hc_params.h"
#include "hc_gaudi2.hpp"

extern unsigned char _binary_hc_combine_norm_bf16_gaudi2_o_start;
extern unsigned char _binary_hc_combine_norm_bf16_gaudi2_o_end;
extern unsigned char _binary_hc_norm_bf16_gaudi2_o_start;
extern unsigned char _binary_hc_norm_bf16_gaudi2_o_end;
extern unsigned char _binary_hc_mix_bf16_gaudi2_o_start;
extern unsigned char _binary_hc_mix_bf16_gaudi2_o_end;

namespace {

using tpc_lib_api::GlueCodeReturn;

void Map(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, unsigned indexDim, int a, int startB, int endB)
{
    pattern.mapping[tensorDim].indexSpaceDim = indexDim;
    pattern.mapping[tensorDim].a = a;
    pattern.mapping[tensorDim].start_b = startB;
    pattern.mapping[tensorDim].end_b = endB;
}

// The whole of a tensor dimension for every point.
void All(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, uint64_t size)
{
    Map(pattern, tensorDim, 0, 0, 0, static_cast<int>(size - 1));
}

bool Is(const tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, unsigned dims)
{
    return tensor.geometry.dataType == type && tensor.geometry.dims == dims;
}

bool Bf16(const tpc_lib_api::Tensor& tensor, unsigned dims)
{
    return Is(tensor, tpc_lib_api::DATA_BF16, dims);
}

// Sets an output's sizes; false (and the sizes corrected) when they were different.
bool Shape(tpc_lib_api::Tensor& tensor, std::initializer_list<uint64_t> sizes)
{
    bool same = true;
    unsigned dim = 0;
    for (const uint64_t size : sizes) {
        same = same && tensor.geometry.maxSizes[dim] == size;
        tensor.geometry.maxSizes[dim++] = size;
    }
    return same;
}

void Clear(tpc_lib_api::HabanaKernelInstantiation* outDefs, unsigned inputs, unsigned outputs)
{
    for (unsigned i = 0; i < inputs; ++i) {
        std::memset(&outDefs->inputTensorAccessPattern[i], 0, sizeof(outDefs->inputTensorAccessPattern[i]));
    }
    for (unsigned i = 0; i < outputs; ++i) {
        std::memset(&outDefs->outputTensorAccessPattern[i], 0, sizeof(outDefs->outputTensorAccessPattern[i]));
    }
}

GlueCodeReturn CopyElf(tpc_lib_api::HabanaKernelInstantiation* outDefs, unsigned char* start, unsigned char* end)
{
    const unsigned isaSize = end - start;
    const unsigned providedSize = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = isaSize;
    if (providedSize < isaSize) {
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    if (!outDefs->kernel.kernelElf) {
        return tpc_lib_api::GLUE_FAILED;
    }
    std::memcpy(outDefs->kernel.kernelElf, start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}

}  // namespace

// Index space [S, tokens]: a point owns one stream's H columns of a token.
GlueCodeReturn HcNormGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    const unsigned inputs = combine_ ? 4 : 2;
    const unsigned outputs = combine_ ? 2 : 1;
    if (inDefs->inputTensorNr != inputs) return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != outputs) return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(HcNormParams)) {
        return tpc_lib_api::GLUE_FAILED;
    }
    HcNormParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const auto& x = inDefs->inputTensors[0];
    const auto& weight = inDefs->inputTensors[inputs - 1];
    const uint64_t width = x.geometry.maxSizes[0];
    const uint64_t tokens = x.geometry.maxSizes[1];
    const uint64_t hidden = static_cast<uint64_t>(scalar.hidden);
    if (!Bf16(x, 2) || !Bf16(weight, 1)) return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    if (hidden == 0 || hidden % 128 != 0 || hidden > 4096 || width % hidden != 0 || tokens == 0 ||
        weight.geometry.maxSizes[0] != width) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const uint64_t streams = width / hidden;
    if (combine_) {
        const auto& out = inDefs->inputTensors[1];
        const auto& projected = inDefs->inputTensors[2];
        if (!Bf16(out, 2) || !Bf16(projected, 2)) return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
        if (out.geometry.maxSizes[0] != hidden || out.geometry.maxSizes[1] != tokens ||
            projected.geometry.maxSizes[0] <= streams || projected.geometry.maxSizes[1] != tokens) {
            return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    bool same = true;
    for (unsigned i = 0; i < outputs; ++i) {
        if (!Bf16(inDefs->outputTensors[i], 2)) return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
        same = Shape(inDefs->outputTensors[i], {width, tokens}) && same;
    }
    if (!same) return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 2;
    outDefs->indexSpaceGeometry[0] = streams;
    outDefs->indexSpaceGeometry[1] = tokens;
    Clear(outDefs, inputs, outputs);
    const int h = static_cast<int>(hidden);
    auto token = [](tpc_lib_api::TensorAccessPattern& pattern, unsigned dim) { Map(pattern, dim, 1, 1, 0, 0); };
    for (unsigned i = 0; i < outputs; ++i) {
        Map(outDefs->outputTensorAccessPattern[i], 0, 0, h, 0, h - 1);
        token(outDefs->outputTensorAccessPattern[i], 1);
    }
    Map(outDefs->inputTensorAccessPattern[0], 0, 0, h, 0, h - 1);
    token(outDefs->inputTensorAccessPattern[0], 1);
    if (combine_) {
        All(outDefs->inputTensorAccessPattern[1], 0, hidden);
        token(outDefs->inputTensorAccessPattern[1], 1);
        All(outDefs->inputTensorAccessPattern[2], 0, inDefs->inputTensors[2].geometry.maxSizes[0]);
        token(outDefs->inputTensorAccessPattern[2], 1);
    }
    Map(outDefs->inputTensorAccessPattern[inputs - 1], 0, 0, h, 0, h - 1);
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    return combine_ ? CopyElf(outDefs, &_binary_hc_combine_norm_bf16_gaudi2_o_start,
                              &_binary_hc_combine_norm_bf16_gaudi2_o_end)
                    : CopyElf(outDefs, &_binary_hc_norm_bf16_gaudi2_o_start, &_binary_hc_norm_bf16_gaudi2_o_end);
}

// Index space [H / 256, tokens]: a point owns 256 hidden columns of a token.
GlueCodeReturn HcMixGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    if (inDefs->inputTensorNr != 2) return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 1) return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(HcMixParams)) {
        return tpc_lib_api::GLUE_FAILED;
    }
    HcMixParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const auto& up = inDefs->inputTensors[0];
    const auto& normed = inDefs->inputTensors[1];
    if (!Bf16(up, 2) || !Bf16(normed, 2)) return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t width = normed.geometry.maxSizes[0];
    const uint64_t tokens = normed.geometry.maxSizes[1];
    const uint64_t hidden = width / kHcStreams;
    if (width % kHcStreams != 0 || hidden == 0 || hidden % 256 != 0 || tokens == 0 ||
        up.geometry.maxSizes[0] != width || up.geometry.maxSizes[1] != tokens) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    auto& mixed = inDefs->outputTensors[0];
    if (!Bf16(mixed, 2)) return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    if (!Shape(mixed, {hidden, tokens})) return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 2;
    outDefs->indexSpaceGeometry[0] = hidden / 256;
    outDefs->indexSpaceGeometry[1] = tokens;
    Clear(outDefs, 2, 1);
    auto token = [](tpc_lib_api::TensorAccessPattern& pattern, unsigned dim) { Map(pattern, dim, 1, 1, 0, 0); };
    for (unsigned i = 0; i < 2; ++i) {
        All(outDefs->inputTensorAccessPattern[i], 0, width);
        token(outDefs->inputTensorAccessPattern[i], 1);
    }
    Map(outDefs->outputTensorAccessPattern[0], 0, 0, 256, 0, 255);
    token(outDefs->outputTensorAccessPattern[0], 1);
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    return CopyElf(outDefs, &_binary_hc_mix_bf16_gaudi2_o_start, &_binary_hc_mix_bf16_gaudi2_o_end);
}
