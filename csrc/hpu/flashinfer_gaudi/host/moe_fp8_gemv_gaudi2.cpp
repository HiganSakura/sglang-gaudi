// SPDX-License-Identifier: Apache-2.0

#include <cstring>

#include "moe_fp8_gemv_gaudi2.hpp"

extern unsigned char _binary_moe_fp8_gemv_emajor_gaudi2_o_start;
extern unsigned char _binary_moe_fp8_gemv_emajor_gaudi2_o_end;
extern unsigned char _binary_moe_fp8_gemv_kmajor_gaudi2_o_start;
extern unsigned char _binary_moe_fp8_gemv_kmajor_gaudi2_o_end;
extern unsigned char _binary_moe_fp8_act_gaudi2_o_start;
extern unsigned char _binary_moe_fp8_act_gaudi2_o_end;

namespace {

void Map(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, unsigned indexDim, int a, int startB, int endB)
{
    pattern.mapping[tensorDim].indexSpaceDim = indexDim;
    pattern.mapping[tensorDim].a = a;
    pattern.mapping[tensorDim].start_b = startB;
    pattern.mapping[tensorDim].end_b = endB;
}

// The whole of a tensor dimension for every point (data-dependent reads).
void All(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, unsigned indexDim, uint64_t size)
{
    Map(pattern, tensorDim, indexDim, 0, 0, static_cast<int>(size - 1));
}

bool Is(const tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, unsigned dims)
{
    return tensor.geometry.dataType == type && tensor.geometry.dims == dims;
}

}  // namespace

tpc_lib_api::GlueCodeReturn MoeFp8GemvGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs,
    tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    if (inDefs->inputTensorNr != 5) {
        inDefs->inputTensorNr = 5;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (inDefs->outputTensorNr != 1) {
        inDefs->outputTensorNr = 1;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    // Synapse order (fastest first): x {K, rows}; x_scale {rows}; weight {N, K, E} or {N, E, K}; w_scale {N, E};
    // ids {routes}; output {N, routes, splits}.
    const auto& x = inDefs->inputTensors[0];
    const auto& xScale = inDefs->inputTensors[1];
    const auto& weight = inDefs->inputTensors[2];
    const auto& wScale = inDefs->inputTensors[3];
    const auto& ids = inDefs->inputTensors[4];
    auto& output = inDefs->outputTensors[0];
    if (!Is(x, tpc_lib_api::DATA_F8_143, 2) || !Is(xScale, tpc_lib_api::DATA_F32, 1) || !Is(weight, tpc_lib_api::DATA_F8_143, 3) || !Is(wScale, tpc_lib_api::DATA_F32, 2) ||
        !Is(ids, tpc_lib_api::DATA_I32, 1) || !Is(output, tpc_lib_api::DATA_F32, 3)) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k = x.geometry.maxSizes[0];
    const uint64_t rows = x.geometry.maxSizes[1];
    // N = the output's (w_scale's) width; expert-major weights may hold it in blocks of their width.
    const uint64_t n = wScale.geometry.maxSizes[0];
    const uint64_t weightN = weight.geometry.maxSizes[0];
    const uint64_t experts = wScale.geometry.maxSizes[1];
    const uint64_t weightExperts = weight.geometry.maxSizes[hiddenMajor_ ? 1 : 2];
    const uint64_t weightK = weight.geometry.maxSizes[hiddenMajor_ ? 2 : 1];
    const uint64_t routes = ids.geometry.maxSizes[0];
    const uint64_t splits = output.geometry.maxSizes[2];
    const bool valid = k > 0 && rows > 0 && routes > 0 && splits > 0 && experts > 0 && n % 1024 == 0 &&
                       weightN % 1024 == 0 && n % weightN == 0 && (!hiddenMajor_ || weightN == n) &&
                       weightExperts == experts * (n / weightN) &&
                       weightK == k && k % 4 == 0 && splits <= k / 4 &&
                       routes % rows == 0 && xScale.geometry.maxSizes[0] == rows;
    if (!valid) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (output.geometry.maxSizes[0] != n || output.geometry.maxSizes[1] != routes) {
        output.geometry.maxSizes[0] = n;
        output.geometry.maxSizes[1] = routes;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }

    // (1024-wide block of N, K split, route).
    outDefs->indexSpaceRank = 3;
    outDefs->indexSpaceGeometry[0] = n / 1024;
    outDefs->indexSpaceGeometry[1] = splits;
    outDefs->indexSpaceGeometry[2] = routes;
    All(outDefs->inputTensorAccessPattern[0], 0, 1, k);
    All(outDefs->inputTensorAccessPattern[0], 1, 2, rows);
    All(outDefs->inputTensorAccessPattern[1], 0, 2, rows);
    All(outDefs->inputTensorAccessPattern[2], 0, 0, weightN);
    All(outDefs->inputTensorAccessPattern[2], 1, 1, weight.geometry.maxSizes[1]);
    All(outDefs->inputTensorAccessPattern[2], 2, 2, weight.geometry.maxSizes[2]);
    Map(outDefs->inputTensorAccessPattern[3], 0, 0, 1024, 0, 1023);
    All(outDefs->inputTensorAccessPattern[3], 1, 2, experts);
    Map(outDefs->inputTensorAccessPattern[4], 0, 2, 1, 0, 0);
    Map(outDefs->outputTensorAccessPattern[0], 0, 0, 1024, 0, 1023);
    Map(outDefs->outputTensorAccessPattern[0], 1, 2, 1, 0, 0);
    Map(outDefs->outputTensorAccessPattern[0], 2, 1, 1, 0, 0);

    outDefs->kernel.paramsNr = 0;
    unsigned char* start = hiddenMajor_ ? &_binary_moe_fp8_gemv_kmajor_gaudi2_o_start
                                        : &_binary_moe_fp8_gemv_emajor_gaudi2_o_start;
    unsigned char* stop = hiddenMajor_ ? &_binary_moe_fp8_gemv_kmajor_gaudi2_o_end
                                       : &_binary_moe_fp8_gemv_emajor_gaudi2_o_end;
    const unsigned isaSize = stop - start;
    const unsigned providedSize = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = isaSize;
    if (providedSize < isaSize) {
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    std::memcpy(outDefs->kernel.kernelElf, start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn MoeFp8ActGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs,
    tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    if (inDefs->inputTensorNr != 2) {
        inDefs->inputTensorNr = 2;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (inDefs->outputTensorNr != 2) {
        inDefs->outputTensorNr = 2;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    // Synapse order: h {2I, routes, splits}; route_weight {routes}; activation {I, routes}; scale {routes}.
    const auto& h = inDefs->inputTensors[0];
    const auto& routeWeight = inDefs->inputTensors[1];
    auto& activation = inDefs->outputTensors[0];
    auto& scale = inDefs->outputTensors[1];
    if (!Is(h, tpc_lib_api::DATA_F32, 3) || !Is(routeWeight, tpc_lib_api::DATA_F32, 1) ||
        !Is(activation, tpc_lib_api::DATA_F8_143, 2) || !Is(scale, tpc_lib_api::DATA_F32, 1)) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t n = h.geometry.maxSizes[0];
    const uint64_t routes = h.geometry.maxSizes[1];
    const uint64_t splits = h.geometry.maxSizes[2];
    if (n % 256 != 0 || n > 2048 || routes == 0 || splits == 0 || routeWeight.geometry.maxSizes[0] != routes) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (activation.geometry.maxSizes[0] != n / 2 || activation.geometry.maxSizes[1] != routes ||
        scale.geometry.maxSizes[0] != routes) {
        activation.geometry.maxSizes[0] = n / 2;
        activation.geometry.maxSizes[1] = routes;
        scale.geometry.maxSizes[0] = routes;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    outDefs->indexSpaceRank = 1;
    outDefs->indexSpaceGeometry[0] = routes;
    All(outDefs->inputTensorAccessPattern[0], 0, 0, n);
    Map(outDefs->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    All(outDefs->inputTensorAccessPattern[0], 2, 0, splits);
    Map(outDefs->inputTensorAccessPattern[1], 0, 0, 1, 0, 0);
    All(outDefs->outputTensorAccessPattern[0], 0, 0, n / 2);
    Map(outDefs->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(outDefs->outputTensorAccessPattern[1], 0, 0, 1, 0, 0);
    outDefs->kernel.paramsNr = 0;
    unsigned char* start = &_binary_moe_fp8_act_gaudi2_o_start;
    const unsigned isaSize = &_binary_moe_fp8_act_gaudi2_o_end - start;
    const unsigned providedSize = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = isaSize;
    if (providedSize < isaSize) {
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    std::memcpy(outDefs->kernel.kernelElf, start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}
