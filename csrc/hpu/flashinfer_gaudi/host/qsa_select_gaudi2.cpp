// SPDX-License-Identifier: Apache-2.0
// Glue of the QSA decode block selection kernels (../qsa_select_params.h):
//   threshold: scores [B, W] F32, lengths [B] I32 -> meta [B, 8 (ceil(W / 64) + 1)] I32; index space [B]
//   mask: scores, lengths, known [B, *] I32 (its [0] the threshold) -> meta as threshold's; index space [B]
//   emit: scores, lengths, positions [B] I32, seq_lengths [B] I32, meta, token_slots [B or 1, T] I32
//         -> out [B, 4K + 3] I32; index space [24, B]
// Every tensor is read by address (allRequired).
#include <cstring>

#include "../qsa_select_params.h"
#include "qsa_select_gaudi2.hpp"

extern unsigned char _binary_qsa_select_threshold_gaudi2_o_start;
extern unsigned char _binary_qsa_select_threshold_gaudi2_o_end;
extern unsigned char _binary_qsa_select_emit_gaudi2_o_start;
extern unsigned char _binary_qsa_select_emit_gaudi2_o_end;
extern unsigned char _binary_qsa_select_mask_gaudi2_o_start;
extern unsigned char _binary_qsa_select_mask_gaudi2_o_end;
extern unsigned char _binary_qsa_select_emit_sparse_gaudi2_o_start;
extern unsigned char _binary_qsa_select_emit_sparse_gaudi2_o_end;

tpc_lib_api::GlueCodeReturn QsaSelectGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    using namespace tpc_lib_api;
    if (inDefs->inputTensorNr != (emit_ ? 6u : mask_ ? 3u : 2u)) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(QsaSelectParams))
        return GLUE_FAILED;
    QsaSelectParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const auto& scores = inDefs->inputTensors[0].geometry;
    if (scores.dataType != DATA_F32 || scores.dims != 2) return GLUE_INCOMPATIBLE_DATA_TYPE;
    const uint64_t rows = scores.maxSizes[1];
    const uint64_t meta_width = uint64_t(qsa_select_meta_width(int64_t(scores.maxSizes[0])));
    if (!rows || !scores.maxSizes[0] || scalar.block_topk <= 0 || scalar.block_topk % 64)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (unsigned i = 1; i < inDefs->inputTensorNr; ++i) {
        const auto& t = inDefs->inputTensors[i].geometry;
        if (t.dataType != DATA_I32) return GLUE_INCOMPATIBLE_DATA_TYPE;
        if (mask_) {
            if (i == 1 && (t.dims != 1 || t.maxSizes[0] != rows)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
            if (i == 2 && (t.dims != 2 || t.maxSizes[1] != rows || t.maxSizes[0] < 1)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
            continue;
        }
        if (i < 4 && (t.dims != 1 || t.maxSizes[0] != rows)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 4 && (t.dims != 2 || t.maxSizes[0] != meta_width || t.maxSizes[1] != rows))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 5 && (t.dims != 2 || t.maxSizes[0] < uint64_t(scalar.block_topk) * kQsaSelectRatio ||
                       (t.maxSizes[1] != rows && t.maxSizes[1] != 1)))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const auto& out = inDefs->outputTensors[0].geometry;
    const uint64_t width = emit_ ? uint64_t(scalar.block_topk) * kQsaSelectRatio + kQsaSelectRatio - 1
                                 : meta_width;
    if (out.dataType != DATA_I32 || out.dims != 2) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (out.maxSizes[0] != width || out.maxSizes[1] != rows) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    if (emit_) {
        outDefs->indexSpaceRank = 2;
        outDefs->indexSpaceGeometry[0] = kQsaSelectWorkers;
        outDefs->indexSpaceGeometry[1] = rows;
    } else {
        outDefs->indexSpaceRank = 1;
        outDefs->indexSpaceGeometry[0] = rows;
    }
    for (unsigned i = 0; i < inDefs->inputTensorNr; ++i) {
        std::memset(&outDefs->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        outDefs->inputTensorAccessPattern[i].allRequired = true;
    }
    std::memset(&outDefs->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    outDefs->outputTensorAccessPattern[0].allRequired = true;
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    unsigned char* start = emit_ ? &_binary_qsa_select_emit_gaudi2_o_start
                           : mask_ ? &_binary_qsa_select_mask_gaudi2_o_start
                                   : &_binary_qsa_select_threshold_gaudi2_o_start;
    unsigned char* stop = emit_ ? &_binary_qsa_select_emit_gaudi2_o_end
                          : mask_ ? &_binary_qsa_select_mask_gaudi2_o_end
                                  : &_binary_qsa_select_threshold_gaudi2_o_end;
    const unsigned size = stop - start;
    const unsigned capacity = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!outDefs->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(outDefs->kernel.kernelElf, start, size);
    return GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn QsaSelectEmitSparseGaudi2::GetGcDefinitions(
    tpc_lib_api::HabanaKernelParams* inDefs, tpc_lib_api::HabanaKernelInstantiation* outDefs)
{
    using namespace tpc_lib_api;
    // lengths, positions, seq_lengths, known, above, at, summary, superblocks, token_slots
    if (inDefs->inputTensorNr != 9) return GLUE_INCOMPATIBLE_INPUT_COUNT;
    if (inDefs->outputTensorNr != 1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
    if (!inDefs->nodeParams.nodeParams || inDefs->nodeParams.nodeParamsSize != sizeof(QsaSelectParams))
        return GLUE_FAILED;
    QsaSelectParams scalar{};
    std::memcpy(&scalar, inDefs->nodeParams.nodeParams, sizeof(scalar));
    const uint64_t rows = inDefs->inputTensors[0].geometry.maxSizes[0];
    const auto& above = inDefs->inputTensors[4].geometry;
    if (!rows || scalar.block_topk <= 0 || scalar.block_topk % 64) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (unsigned i = 0; i < 9; ++i) {
        const auto& t = inDefs->inputTensors[i].geometry;
        if (t.dataType != DATA_I32) return GLUE_INCOMPATIBLE_DATA_TYPE;
        if (i < 3 && (t.dims != 1 || t.maxSizes[0] != rows)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 3 && (t.dims != 2 || t.maxSizes[0] < 2 || t.maxSizes[1] != rows)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if ((i == 4 || i == 5) && (t.dims != 2 || t.maxSizes[0] != above.maxSizes[0] || t.maxSizes[1] != rows))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 6 && (t.dims != 2 || t.maxSizes[0] * 16 != above.maxSizes[0] || t.maxSizes[1] != rows))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 7 && (t.dims != 2 || t.maxSizes[0] != above.maxSizes[0] || t.maxSizes[1] != rows))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        if (i == 8 && (t.dims != 2 || t.maxSizes[0] < uint64_t(scalar.block_topk) * kQsaSelectRatio ||
                       (t.maxSizes[1] != rows && t.maxSizes[1] != 1)))
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const auto& out = inDefs->outputTensors[0].geometry;
    const uint64_t width = uint64_t(scalar.block_topk) * kQsaSelectRatio + kQsaSelectRatio - 1;
    if (out.dataType != DATA_I32 || out.dims != 2) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (out.maxSizes[0] != width || out.maxSizes[1] != rows) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    outDefs->indexSpaceRank = 1;
    outDefs->indexSpaceGeometry[0] = rows;
    for (unsigned i = 0; i < 9; ++i) {
        std::memset(&outDefs->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        outDefs->inputTensorAccessPattern[i].allRequired = true;
    }
    std::memset(&outDefs->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
    outDefs->outputTensorAccessPattern[0].allRequired = true;
    outDefs->kernel.paramsNr = sizeof(scalar) / sizeof(uint32_t);
    std::memcpy(outDefs->kernel.scalarParams, &scalar, sizeof(scalar));
    unsigned char* start = &_binary_qsa_select_emit_sparse_gaudi2_o_start;
    const unsigned size = &_binary_qsa_select_emit_sparse_gaudi2_o_end - start;
    const unsigned capacity = outDefs->kernel.elfSize;
    outDefs->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    if (!outDefs->kernel.kernelElf) return GLUE_FAILED;
    std::memcpy(outDefs->kernel.kernelElf, start, size);
    return GLUE_SUCCESS;
}
