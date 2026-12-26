// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// QSA decode block selection (kernels/qsa_select_threshold_gaudi2.c, kernels/qsa_select_emit_gaudi2.c), shared by the
// glue and the PyTorch ops. A row keeps the block_topk best of its first `lengths[r]` compressed-block scores; the
// threshold kernel finds the score at that rank and each emit worker's place in the output, the emit kernel writes the
// kept blocks' token positions (compress ratio 4) and the open group's tokens, -1 elsewhere.
inline constexpr const char* kQsaSelectThresholdGuid = "flashinfer_gaudi_qsa_select_threshold_gaudi2";
inline constexpr const char* kQsaSelectEmitGuid = "flashinfer_gaudi_qsa_select_emit_gaudi2";
inline constexpr const char* kQsaSelectMaskGuid = "flashinfer_gaudi_qsa_select_mask_gaudi2";
inline constexpr const char* kQsaSelectEmitSparseGuid = "flashinfer_gaudi_qsa_select_emit_sparse_gaudi2";
inline constexpr int kQsaSelectWorkers = 24;  // emit workers a row
// meta columns of a [B, W] score table: a header (threshold, greater count) and 8 a 64-block chunk (bit masks, counts)
inline constexpr int64_t qsa_select_meta_width(int64_t width) { return 8 * ((width + 63) / 64 + 1); }
inline constexpr int kQsaSelectRatio = 4;
struct QsaSelectParams {
    int32_t block_topk;
};
static_assert(sizeof(QsaSelectParams) == 4, "QSA select scalar ABI");
