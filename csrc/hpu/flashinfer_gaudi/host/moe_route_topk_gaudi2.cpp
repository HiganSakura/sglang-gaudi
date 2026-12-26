// SPDX-License-Identifier: Apache-2.0
// Glue of the MoE router top-k kernel: logits [T, E] BF16 -> weights [T, K] F32, ids [T, K] I32; index space [T].
#include <cstring>

#include "../moe_route_params.h"
#include "moe_route_topk_gaudi2.hpp"

extern unsigned char _binary_moe_route_topk_bf16_gaudi2_o_start;
extern unsigned char _binary_moe_route_topk_bf16_gaudi2_o_end;

tpc_lib_api::GlueCodeReturn MoeRouteTopkGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    using namespace tpc_lib_api;
    if (inDefs->inputTensorNr != 1) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(MoeRouteTopkParams))
        return GLUE_FAILED;
    MoeRouteTopkParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const auto& logits = inDefs->inputTensors[0].geometry;
    const auto& weights = inDefs->outputTensors[0].geometry;
    const auto& ids = inDefs->outputTensors[1].geometry;
    if (logits.dataType != DATA_BF16 || logits.dims != 2 || weights.dataType != DATA_F32 || weights.dims != 2 ||
        ids.dataType != DATA_I32 || ids.dims != 2)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t experts = logits.maxSizes[0];
    const uint64_t tokens = logits.maxSizes[1];
    const uint64_t k = static_cast<uint64_t>(scalar.top_k);
    if (!tokens || !experts || experts % 128 || experts > 512 || scalar.top_k <= 0 || k > 64 || k > experts)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (weights.maxSizes[0] != k || weights.maxSizes[1] != tokens || ids.maxSizes[0] != k || ids.maxSizes[1] != tokens)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 1;
    outDefs->indexSpaceGeometry[0] = tokens;
    std::memset(&outDefs->inputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    for (unsigned i = 0; i < 2; ++i) std::memset(&outDefs->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
    auto map = [](TensorAccessPattern& pattern, unsigned dim, unsigned indexDim, int a, int startB, int endB) {
        pattern.mapping[dim].indexSpaceDim = indexDim;
        pattern.mapping[dim].a = a;
        pattern.mapping[dim].start_b = startB;
        pattern.mapping[dim].end_b = endB;
    };
    map(outDefs->inputTensorAccessPattern[0], 0, 0, 0, 0, static_cast<int>(experts - 1));
    map(outDefs->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    for (unsigned i = 0; i < 2; ++i) {
        map(outDefs->outputTensorAccessPattern[i], 0, 0, 0, 0, static_cast<int>(k - 1));
        map(outDefs->outputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    const unsigned size = &_binary_moe_route_topk_bf16_gaudi2_o_end - &_binary_moe_route_topk_bf16_gaudi2_o_start;
    const unsigned capacity = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!outDefs->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(outDefs->kernel.kernelElf, &_binary_moe_route_topk_bf16_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
