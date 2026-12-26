// SPDX-License-Identifier: Apache-2.0
/**********************************************************************
Copyright (c) 2026 Habana Labs. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the conditions in the project
license are met.
********************************************************************/

#include <cstring>

#include "gdn_packed_decode_f32_gaudi2.hpp"

extern unsigned char _binary_gdn_packed_decode_f32_gaudi2_o_start;
extern unsigned char _binary_gdn_packed_decode_f32_gaudi2_o_end;
extern unsigned char _binary_gdn_packed_decode_bf16state_gaudi2_o_start;
extern unsigned char _binary_gdn_packed_decode_bf16state_gaudi2_o_end;
extern unsigned char _binary_gdn_packed_decode_out_bf16state_gaudi2_o_start;
extern unsigned char _binary_gdn_packed_decode_out_bf16state_gaudi2_o_end;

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

bool HasTypeAndRank(
    const tpc_lib_api::Tensor& tensor,
    tpc_lib_api::TensorDataType type,
    unsigned dims)
{
    return tensor.geometry.dataType == type && tensor.geometry.dims == dims;
}

}  // namespace

tpc_lib_api::GlueCodeReturn GdnPackedDecodeF32Gaudi2::GetKernelName(
    char kernelName[tpc_lib_api::MAX_NODE_NAME])
{
    std::strcpy(kernelName, "flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2");
    return tpc_lib_api::GLUE_SUCCESS;
}

namespace {
// The store variant writes the updated rows to a second output pool, at its own indices: the same row shape as the
// pool it reads (`rowDims` innermost dims), any number of rows.
bool SameRows(const tpc_lib_api::TensorGeometry& a, const tpc_lib_api::TensorGeometry& b, unsigned rowDims) {
    if (a.dataType != b.dataType || a.dims != b.dims) return false;
    for (unsigned d = 0; d < rowDims; ++d) {
        if (a.maxSizes[d] != b.maxSizes[d]) return false;
    }
    return true;
}
}  // namespace

tpc_lib_api::GlueCodeReturn GdnPackedDecodeF32Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs,
    tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    constexpr unsigned kInputCount = 5;
    // Two outputs: the store variant, with store indices as a sixth input.
    if (inDefs->outputTensorNr != 1 && inDefs->outputTensorNr != 2) {
        inDefs->outputTensorNr = 1;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    }
    const bool stateOut = inDefs->outputTensorNr == 2;
    if (inDefs->inputTensorNr != kInputCount + (stateOut ? 1u : 0u)) {
        inDefs->inputTensorNr = kInputCount + (stateOut ? 1u : 0u);
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_COUNT;
    }

    const auto& state = inDefs->inputTensors[0];
    const auto& packed = inDefs->inputTensors[1];
    const auto& decay = inDefs->inputTensors[2];
    const auto& beta = inDefs->inputTensors[3];
    const auto& indices = inDefs->inputTensors[4];
    auto& output = inDefs->outputTensors[0];

    // FP32 or BF16 state (one binary each), one layer's [slots, HV, V, K] or the stacked [layers, slots, ...].
    const bool bf16State = state.geometry.dataType == tpc_lib_api::DATA_BF16;
    const auto stateType = bf16State ? tpc_lib_api::DATA_BF16 : tpc_lib_api::DATA_F32;
    const bool stackedState = HasTypeAndRank(state, stateType, 5);
    const bool inputsValid =
        (HasTypeAndRank(state, stateType, 4) || stackedState) &&
        HasTypeAndRank(packed, tpc_lib_api::DATA_BF16, 2) &&
        HasTypeAndRank(decay, tpc_lib_api::DATA_F32, 2) &&
        HasTypeAndRank(beta, tpc_lib_api::DATA_BF16, 2) &&
        HasTypeAndRank(indices, tpc_lib_api::DATA_I32, 1);
    if (!inputsValid) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t keyDim = state.geometry.maxSizes[0];
    const uint64_t valueDim = state.geometry.maxSizes[1];
    const uint64_t valueHeads = state.geometry.maxSizes[2];
    const uint64_t stateSlots = state.geometry.maxSizes[3];
    const uint64_t stateLayers = stackedState ? state.geometry.maxSizes[4] : 1;
    const uint64_t batchSize = packed.geometry.maxSizes[1];
    const uint64_t packedWidth = packed.geometry.maxSizes[0];
    if (keyDim != 128 || valueDim != 128 || valueHeads == 0 || stateSlots == 0 || batchSize == 0 ||
        packedWidth <= valueHeads * valueDim) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    const uint64_t keyHeads = (packedWidth - valueHeads * valueDim) / (2 * keyDim);
    const bool shapesMatch =
        keyHeads > 0 && valueHeads % keyHeads == 0 &&
        packedWidth == 2 * keyHeads * keyDim + valueHeads * valueDim &&
        decay.geometry.maxSizes[0] == valueHeads && decay.geometry.maxSizes[1] == batchSize &&
        beta.geometry.maxSizes[0] == valueHeads && beta.geometry.maxSizes[1] == batchSize &&
        indices.geometry.maxSizes[0] == batchSize;
    if (!shapesMatch) {
        return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    const bool outputMatches =
        HasTypeAndRank(output, tpc_lib_api::DATA_BF16, 3) &&
        output.geometry.maxSizes[0] == valueDim && output.geometry.maxSizes[1] == valueHeads &&
        output.geometry.maxSizes[2] == batchSize;
    if (!outputMatches) {
        output.geometry.dataType = tpc_lib_api::DATA_BF16;
        output.geometry.dims = 3;
        output.geometry.maxSizes[0] = valueDim;
        output.geometry.maxSizes[1] = valueHeads;
        output.geometry.maxSizes[2] = batchSize;
        return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    // Only the BF16-state binary has the variant storing through the second output.
    if (stateOut) {
        const auto& store = inDefs->inputTensors[5];
        if (!HasTypeAndRank(store, tpc_lib_api::DATA_I32, 1) || store.geometry.maxSizes[0] != batchSize) {
            return tpc_lib_api::GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        // Only the BF16-state binary has the store variant.
        if (!bf16State || !SameRows(inDefs->outputTensors[1].geometry, state.geometry, 3)) {
            return tpc_lib_api::GLUE_INCOMPATIBLE_OUTPUT_SIZE;
        }
    }

    outDefs->indexSpaceRank = 4;
    outDefs->indexSpaceGeometry[0] = 1;
    outDefs->indexSpaceGeometry[1] = 4;
    outDefs->indexSpaceGeometry[2] = valueHeads;
    outDefs->indexSpaceGeometry[3] = batchSize;

    MapDimension(outDefs->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    MapDimension(outDefs->inputTensorAccessPattern[0], 1, 1, 32, 0, 31);
    MapDimension(outDefs->inputTensorAccessPattern[0], 2, 2, 1, 0, 0);
    MapDimension(outDefs->inputTensorAccessPattern[0], 3, 3, 0, 0, static_cast<int>(stateSlots - 1));
    if (stackedState) {
        MapDimension(outDefs->inputTensorAccessPattern[0], 4, 3, 0, 0, static_cast<int>(stateLayers - 1));
    }

    MapDimension(outDefs->inputTensorAccessPattern[1], 0, 2, 0, 0, static_cast<int>(packedWidth - 1));
    MapDimension(outDefs->inputTensorAccessPattern[1], 1, 3, 1, 0, 0);
    for (unsigned input = 2; input <= 3; ++input) {
        MapDimension(outDefs->inputTensorAccessPattern[input], 0, 2, 1, 0, 0);
        MapDimension(outDefs->inputTensorAccessPattern[input], 1, 3, 1, 0, 0);
    }
    MapDimension(outDefs->inputTensorAccessPattern[4], 0, 3, 1, 0, 0);

    MapDimension(outDefs->outputTensorAccessPattern[0], 0, 1, 32, 0, 31);
    MapDimension(outDefs->outputTensorAccessPattern[0], 1, 2, 1, 0, 0);
    MapDimension(outDefs->outputTensorAccessPattern[0], 2, 3, 1, 0, 0);
    if (stateOut) {
        const auto& store = inDefs->outputTensors[1].geometry;
        const int storeSlots = static_cast<int>(store.maxSizes[3]);
        MapDimension(outDefs->inputTensorAccessPattern[5], 0, 3, 1, 0, 0);
        MapDimension(outDefs->outputTensorAccessPattern[1], 0, 0, 128, 0, 127);
        MapDimension(outDefs->outputTensorAccessPattern[1], 1, 1, 32, 0, 31);
        MapDimension(outDefs->outputTensorAccessPattern[1], 2, 2, 1, 0, 0);
        MapDimension(outDefs->outputTensorAccessPattern[1], 3, 3, 0, 0, storeSlots - 1);
        if (store.dims == 5) {
            MapDimension(outDefs->outputTensorAccessPattern[1], 4, 3, 0, 0, static_cast<int>(store.maxSizes[4]) - 1);
        }
    }

    outDefs->kernel.paramsNr = 0;
    const unsigned char* elfStart =
        stateOut ? &_binary_gdn_packed_decode_out_bf16state_gaudi2_o_start
        : bf16State ? &_binary_gdn_packed_decode_bf16state_gaudi2_o_start : &_binary_gdn_packed_decode_f32_gaudi2_o_start;
    const unsigned char* elfEnd =
        stateOut ? &_binary_gdn_packed_decode_out_bf16state_gaudi2_o_end
        : bf16State ? &_binary_gdn_packed_decode_bf16state_gaudi2_o_end : &_binary_gdn_packed_decode_f32_gaudi2_o_end;
    const unsigned isaSize = elfEnd - elfStart;
    const unsigned providedSize = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = isaSize;
    if (providedSize < isaSize) {
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    std::memcpy(outDefs->kernel.kernelElf, elfStart, isaSize);
    return tpc_lib_api::GLUE_SUCCESS;
}
