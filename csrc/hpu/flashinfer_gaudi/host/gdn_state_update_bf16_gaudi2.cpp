// SPDX-License-Identifier: Apache-2.0
/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

#include <cstring>
#include <initializer_list>

#include "gdn_state_update_bf16_gaudi2.hpp"

extern unsigned char _binary_gdn_state_update_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_state_update_bf16_gaudi2_o_end;

namespace {

void MapDimension(
    tpc_lib_api::TensorAccessPattern& pattern,
    unsigned tensorDim,
    unsigned indexDim,
    int a,
    int startB,
    int endB)
{
    pattern.mapping[tensorDim].indexSpaceDim = indexDim;
    pattern.mapping[tensorDim].a = a;
    pattern.mapping[tensorDim].start_b = startB;
    pattern.mapping[tensorDim].end_b = endB;
}

bool Is(const tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, unsigned dims)
{
    return tensor.geometry.dataType == type && tensor.geometry.dims == dims;
}

// [B, HV, 128] in Synapse order {128, HV, B}.
bool IsRows(const tpc_lib_api::Tensor& tensor, tpc_lib_api::TensorDataType type, uint64_t heads, uint64_t batch)
{
    return Is(tensor, type, 3) && tensor.geometry.maxSizes[0] == 128 && tensor.geometry.maxSizes[1] == heads &&
           tensor.geometry.maxSizes[2] == batch;
}

}  // namespace

tpc_lib_api::GlueCodeReturn GdnStateUpdateBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs,
    tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    constexpr unsigned kInputCount = 6;
    if (inDefs->inputTensorNr != kInputCount) {
        inDefs->inputTensorNr = kInputCount;
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }
    if (inDefs->outputTensorNr != 1) {
        inDefs->outputTensorNr = 1;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }

    // state [layers, slots, HV, V, K] or [slots, HV, V, K]; key [B, HV, K]; delta, out_in, output [B, HV, V].
    const auto& state = inDefs->inputTensors[0];
    const auto& key = inDefs->inputTensors[1];
    const auto& delta = inDefs->inputTensors[2];
    const auto& decay = inDefs->inputTensors[3];
    const auto& indices = inDefs->inputTensors[4];
    const auto& outIn = inDefs->inputTensors[5];
    auto& output = inDefs->outputTensors[0];

    const bool stacked = Is(state, tpc_lib_api::DATA_BF16, 5);
    if (!(stacked || Is(state, tpc_lib_api::DATA_BF16, 4))) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t heads = state.geometry.maxSizes[2];
    const uint64_t slots = state.geometry.maxSizes[3];
    const uint64_t layers = stacked ? state.geometry.maxSizes[4] : 1;
    const uint64_t batch = key.geometry.maxSizes[2];
    if (state.geometry.maxSizes[0] != 128 || state.geometry.maxSizes[1] != 128 || heads == 0 || slots == 0 ||
        batch == 0) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const bool inputsValid =
        IsRows(key, tpc_lib_api::DATA_BF16, heads, batch) && IsRows(delta, tpc_lib_api::DATA_F32, heads, batch) &&
        IsRows(outIn, tpc_lib_api::DATA_F32, heads, batch) && Is(decay, tpc_lib_api::DATA_F32, 2) &&
        decay.geometry.maxSizes[0] == heads && decay.geometry.maxSizes[1] == batch &&
        Is(indices, tpc_lib_api::DATA_I32, 1) && indices.geometry.maxSizes[0] == batch;
    if (!inputsValid) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (!IsRows(output, tpc_lib_api::DATA_F32, heads, batch)) {
        output.geometry.dataType = tpc_lib_api::DATA_F32;
        output.geometry.dims = 3;
        output.geometry.maxSizes[0] = 128;
        output.geometry.maxSizes[1] = heads;
        output.geometry.maxSizes[2] = batch;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }

    // (unused, 64-row block, value head, request).
    outDefs->indexSpaceRank = 4;
    outDefs->indexSpaceGeometry[0] = 1;
    outDefs->indexSpaceGeometry[1] = 2;
    outDefs->indexSpaceGeometry[2] = heads;
    outDefs->indexSpaceGeometry[3] = batch;

    MapDimension(outDefs->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    MapDimension(outDefs->inputTensorAccessPattern[0], 1, 1, 64, 0, 63);
    MapDimension(outDefs->inputTensorAccessPattern[0], 2, 2, 1, 0, 0);
    MapDimension(outDefs->inputTensorAccessPattern[0], 3, 3, 0, 0, static_cast<int>(slots - 1));
    if (stacked) {
        MapDimension(outDefs->inputTensorAccessPattern[0], 4, 3, 0, 0, static_cast<int>(layers - 1));
    }
    MapDimension(outDefs->inputTensorAccessPattern[1], 0, 0, 128, 0, 127);
    MapDimension(outDefs->inputTensorAccessPattern[1], 1, 2, 1, 0, 0);
    MapDimension(outDefs->inputTensorAccessPattern[1], 2, 3, 1, 0, 0);
    for (auto* pattern : {&outDefs->inputTensorAccessPattern[2], &outDefs->inputTensorAccessPattern[5],
                          &outDefs->outputTensorAccessPattern[0]}) {
        MapDimension(*pattern, 0, 1, 64, 0, 63);
        MapDimension(*pattern, 1, 2, 1, 0, 0);
        MapDimension(*pattern, 2, 3, 1, 0, 0);
    }
    MapDimension(outDefs->inputTensorAccessPattern[3], 0, 2, 1, 0, 0);
    MapDimension(outDefs->inputTensorAccessPattern[3], 1, 3, 1, 0, 0);
    MapDimension(outDefs->inputTensorAccessPattern[4], 0, 3, 1, 0, 0);

    outDefs->kernel.paramsNr = 0;
    const unsigned isaSize = &_binary_gdn_state_update_bf16_gaudi2_o_end - &_binary_gdn_state_update_bf16_gaudi2_o_start;
    const unsigned providedSize = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = isaSize;
    if (providedSize < isaSize) {
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    std::memcpy(outDefs->kernel.kernelElf, &_binary_gdn_state_update_bf16_gaudi2_o_start, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}
