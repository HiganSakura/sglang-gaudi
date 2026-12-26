// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <limits>
#include "gdn_conv_silu_bf16_gaudi2.hpp"

extern unsigned char _binary_gdn_conv_silu_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_conv_silu_bf16_gaudi2_o_end;
extern unsigned char _binary_gdn_conv_silu_out_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_conv_silu_out_bf16_gaudi2_o_end;

namespace {
void MapDimension(tpc_lib_api::TensorAccessPattern& pattern, unsigned tensorDim, unsigned indexDim, int a, int startB,
                  int endB) {
    pattern.mapping[tensorDim].indexSpaceDim = indexDim;
    pattern.mapping[tensorDim].a = a;
    pattern.mapping[tensorDim].start_b = startB;
    pattern.mapping[tensorDim].end_b = endB;
}
}  // namespace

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

tpc_lib_api::GlueCodeReturn GdnConvSiluBf16Gaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::HabanaKernelInstantiation* instance) {
    using namespace tpc_lib_api;
    if (!params || !instance) return GLUE_FAILED;
    // Two outputs: the store variant, with store indices as a fifth input.
    if (params->outputTensorNr != 1 && params->outputTensorNr != 2) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    const bool poolOut = params->outputTensorNr == 2;
    if (params->inputTensorNr != (poolOut ? 5u : 4u)) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (!params->inputTensors || !params->outputTensors || !instance->inputTensorAccessPattern ||
        !instance->outputTensorAccessPattern) return GLUE_FAILED;
    const auto& x = params->inputTensors[0].geometry;
    const auto& pool = params->inputTensors[1].geometry;
    const auto& weight = params->inputTensors[2].geometry;
    const auto& indices = params->inputTensors[3].geometry;
    const auto& y = params->outputTensors[0].geometry;
    if (x.dataType != DATA_BF16 || pool.dataType != DATA_BF16 || weight.dataType != DATA_BF16 ||
        indices.dataType != DATA_I32 || y.dataType != DATA_BF16)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    const auto width = x.maxSizes[0];
    const auto rows = x.maxSizes[1];
    const auto slots = pool.maxSizes[2];
    if (x.dims != 2 || pool.dims != 3 || weight.dims != 2 || indices.dims != 1 || y.dims != 2 || !rows ||
        rows > std::numeric_limits<int32_t>::max() || !width || width % 128 || pool.maxSizes[0] != width ||
        pool.maxSizes[1] != 3 || !slots || weight.maxSizes[0] != width || weight.maxSizes[1] != 4 ||
        indices.maxSizes[0] != rows || y.maxSizes[0] != width || y.maxSizes[1] != rows)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (poolOut) {
        const auto& store = params->inputTensors[4].geometry;
        if (store.dataType != DATA_I32 || store.dims != 1 || store.maxSizes[0] != rows) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (!SameRows(params->outputTensors[1].geometry, pool, 2)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    }
    const int tiles = static_cast<int>(width / 128);
    instance->indexSpaceRank = 2;
    instance->indexSpaceGeometry[0] = tiles;
    instance->indexSpaceGeometry[1] = rows;
    for (unsigned index = 0; index < params->inputTensorNr; ++index) {
        std::memset(&instance->inputTensorAccessPattern[index], 0, sizeof(TensorAccessPattern));
    }
    std::memset(&instance->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    MapDimension(instance->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    MapDimension(instance->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    // The pool row is chosen by an index read on the device: every slot may be touched.
    MapDimension(instance->inputTensorAccessPattern[1], 0, 0, 128, 0, 127);
    MapDimension(instance->inputTensorAccessPattern[1], 1, 0, 0, 0, 2);
    MapDimension(instance->inputTensorAccessPattern[1], 2, 1, 0, 0, static_cast<int>(slots - 1));
    MapDimension(instance->inputTensorAccessPattern[2], 0, 0, 128, 0, 127);
    MapDimension(instance->inputTensorAccessPattern[2], 1, 0, 0, 0, 3);
    MapDimension(instance->inputTensorAccessPattern[3], 0, 1, 1, 0, 0);
    MapDimension(instance->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    MapDimension(instance->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    if (poolOut) {
        MapDimension(instance->inputTensorAccessPattern[4], 0, 1, 1, 0, 0);
        const int storeSlots = static_cast<int>(params->outputTensors[1].geometry.maxSizes[2]);
        std::memset(&instance->outputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern));
        MapDimension(instance->outputTensorAccessPattern[1], 0, 0, 128, 0, 127);
        MapDimension(instance->outputTensorAccessPattern[1], 1, 0, 0, 0, 2);
        MapDimension(instance->outputTensorAccessPattern[1], 2, 1, 0, 0, storeSlots - 1);
    }
    instance->kernel.paramsNr = 0;
    const unsigned char* elf = poolOut ? &_binary_gdn_conv_silu_out_bf16_gaudi2_o_start : &_binary_gdn_conv_silu_bf16_gaudi2_o_start;
    const unsigned size = (poolOut ? &_binary_gdn_conv_silu_out_bf16_gaudi2_o_end : &_binary_gdn_conv_silu_bf16_gaudi2_o_end) - elf;
    const unsigned capacity = instance->kernel.elfSize;
    instance->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!instance->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(instance->kernel.kernelElf, elf, size);
    return GLUE_SUCCESS;
}
