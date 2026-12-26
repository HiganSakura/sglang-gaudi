// SPDX-License-Identifier: Apache-2.0
// Glue of the Qwen GDN decode front (conv step + gating) and back (gated output norm) kernels.
#include <cstring>
#include <limits>

#include "../gdn_fused_params.h"
#include "gdn_fused_gaudi2.hpp"

extern unsigned char _binary_gdn_conv_gate_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_conv_gate_bf16_gaudi2_o_end;
extern unsigned char _binary_gdn_gated_norm_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_gated_norm_bf16_gaudi2_o_end;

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
    if (providedSize < isaSize) return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!outDefs->kernel.kernelElf) return tpc_lib_api::GLUE_FAILED;
    std::memcpy(outDefs->kernel.kernelElf, start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}

}  // namespace

// Inputs qkvz [B, >= W], pool [layers, slots, 3, W], weight [4, W], indices [B] I32, ba [B, 2 HV], neg_exp_a [HV] F32,
// dt_bias [HV] F32; outputs y [B, W], decay [B, HV] F32, beta [B, HV]. Index space [W / 128 + 1, B].
GlueCodeReturn GdnConvGateGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    using namespace tpc_lib_api;
    if (inDefs->inputTensorNr != 7) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 3) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    const auto* in = inDefs->inputTensors;
    const auto* out = inDefs->outputTensors;
    if (!Is(in[0], DATA_BF16, 2) || !Is(in[1], DATA_BF16, 4) || !Is(in[2], DATA_BF16, 2) || !Is(in[3], DATA_I32, 1) ||
        !Is(in[4], DATA_BF16, 2) || !Is(in[5], DATA_F32, 1) || !Is(in[6], DATA_F32, 1) || !Is(out[0], DATA_BF16, 2) ||
        !Is(out[1], DATA_F32, 2) || !Is(out[2], DATA_BF16, 2))
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t width = in[1].geometry.maxSizes[0];
    const uint64_t slots = in[1].geometry.maxSizes[2];
    const uint64_t layers = in[1].geometry.maxSizes[3];
    const uint64_t rows = in[0].geometry.maxSizes[1];
    const uint64_t heads = in[4].geometry.maxSizes[0] / 2;
    if (!rows || rows > std::numeric_limits<int32_t>::max() || !width || width % 128 || in[0].geometry.maxSizes[0] < width ||
        in[1].geometry.maxSizes[1] != 3 || !slots || !layers || in[2].geometry.maxSizes[0] != width ||
        in[2].geometry.maxSizes[1] != 4 || in[3].geometry.maxSizes[0] != rows || !heads || heads > 64 ||
        in[4].geometry.maxSizes[0] != 2 * heads || in[4].geometry.maxSizes[1] != rows ||
        in[5].geometry.maxSizes[0] != heads || in[6].geometry.maxSizes[0] != heads)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (out[0].geometry.maxSizes[0] != width || out[0].geometry.maxSizes[1] != rows ||
        out[1].geometry.maxSizes[0] != heads || out[1].geometry.maxSizes[1] != rows ||
        out[2].geometry.maxSizes[0] != heads || out[2].geometry.maxSizes[1] != rows)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 2;
    outDefs->indexSpaceGeometry[0] = width / 128 + 1;
    outDefs->indexSpaceGeometry[1] = rows;
    Clear(outDefs, 7, 3);
    auto row = [](TensorAccessPattern& pattern, unsigned dim) { Map(pattern, dim, 1, 1, 0, 0); };
    // Tile-mapped columns cannot express the gating tile; every point may read its row's columns.
    All(outDefs->inputTensorAccessPattern[0], 0, in[0].geometry.maxSizes[0]);
    row(outDefs->inputTensorAccessPattern[0], 1);
    // The pool row is chosen by an index read on the device: every slot may be touched.
    All(outDefs->inputTensorAccessPattern[1], 0, width);
    All(outDefs->inputTensorAccessPattern[1], 1, 3);
    All(outDefs->inputTensorAccessPattern[1], 2, slots);
    All(outDefs->inputTensorAccessPattern[1], 3, layers);
    All(outDefs->inputTensorAccessPattern[2], 0, width);
    All(outDefs->inputTensorAccessPattern[2], 1, 4);
    row(outDefs->inputTensorAccessPattern[3], 0);
    All(outDefs->inputTensorAccessPattern[4], 0, 2 * heads);
    row(outDefs->inputTensorAccessPattern[4], 1);
    All(outDefs->inputTensorAccessPattern[5], 0, heads);
    All(outDefs->inputTensorAccessPattern[6], 0, heads);
    All(outDefs->outputTensorAccessPattern[0], 0, width);
    row(outDefs->outputTensorAccessPattern[0], 1);
    for (unsigned i = 1; i < 3; ++i) {
        All(outDefs->outputTensorAccessPattern[i], 0, heads);
        row(outDefs->outputTensorAccessPattern[i], 1);
    }
    outDefs->kernel.paramsNr = 0;
    return CopyElf(outDefs, &_binary_gdn_conv_gate_bf16_gaudi2_o_start, &_binary_gdn_conv_gate_bf16_gaudi2_o_end);
}

// Inputs x [B, V], qkvz [B, >= z_offset + V], weight [128]; output y [B, V]. Index space [V / 128, B].
GlueCodeReturn GdnGatedNormGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    using namespace tpc_lib_api;
    if (inDefs->inputTensorNr != 3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(GdnGatedNormParams))
        return GLUE_FAILED;
    GdnGatedNormParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const auto* in = inDefs->inputTensors;
    const auto* out = inDefs->outputTensors;
    if (!Is(in[0], DATA_BF16, 2) || !Is(in[1], DATA_BF16, 2) || !Is(in[2], DATA_BF16, 1) || !Is(out[0], DATA_BF16, 2))
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t width = in[0].geometry.maxSizes[0];
    const uint64_t rows = in[0].geometry.maxSizes[1];
    if (!rows || !width || width % 128 || scalar.z_offset < 0 || scalar.z_offset % 128 ||
        in[1].geometry.maxSizes[0] < static_cast<uint64_t>(scalar.z_offset) + width || in[1].geometry.maxSizes[1] != rows ||
        in[2].geometry.maxSizes[0] != 128)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (out[0].geometry.maxSizes[0] != width || out[0].geometry.maxSizes[1] != rows) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 2;
    outDefs->indexSpaceGeometry[0] = width / 128;
    outDefs->indexSpaceGeometry[1] = rows;
    Clear(outDefs, 3, 1);
    Map(outDefs->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(outDefs->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(outDefs->inputTensorAccessPattern[1], 0, 0, 128, scalar.z_offset, scalar.z_offset + 127);
    Map(outDefs->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    All(outDefs->inputTensorAccessPattern[2], 0, 128);
    Map(outDefs->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(outDefs->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    return CopyElf(outDefs, &_binary_gdn_gated_norm_bf16_gaudi2_o_start, &_binary_gdn_gated_norm_bf16_gaudi2_o_end);
}
