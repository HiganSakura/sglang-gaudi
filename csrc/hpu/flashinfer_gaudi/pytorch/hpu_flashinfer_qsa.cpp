// SPDX-License-Identifier: Apache-2.0
// QSA decode block selection (kernels/qsa_select_*_gaudi2.c, ../qsa_select_params.h):
//   qsa_select_threshold(scores [B, W] F32, lengths [B] I32, block_topk) -> meta [B, 8 (ceil(W / 64) + 1)] I32
//   qsa_select_emit(scores, lengths, positions [B] I32, seq_lengths [B] I32, meta, token_slots [B or 1, T] I32,
//                   block_topk) -> [B, 4K + 3] I32 cache rows
#include <ATen/ATen.h>
#include <ATen/core/stack.h>
#include <torch/library.h>
#include "hpu_custom_op_pt2.h"
#include "../qsa_select_params.h"

namespace {
constexpr auto kThresholdSchema = "custom_op::flashinfer_gaudi_qsa_select_threshold";
constexpr auto kEmitSchema = "custom_op::flashinfer_gaudi_qsa_select_emit";

std::shared_ptr<void> params(const at::Stack& stack, size_t index, size_t& size) {
    size = sizeof(QsaSelectParams);
    return std::make_shared<QsaSelectParams>(QsaSelectParams{static_cast<int32_t>(stack.at(index).toInt())});
}

const bool registered = [] {
    habana::custom_op::registerUserCustomOp(
        kThresholdSchema, kQsaSelectThresholdGuid,
        [](const at::Stack& stack) {
            return habana::PartialOutputMetaDataVector{
                {at::kInt, {stack.at(0).toTensor().size(0), qsa_select_meta_width(stack.at(0).toTensor().size(1))}}};
        },
        [](const at::Stack& stack, size_t& size) { return params(stack, 2, size); });
    habana::custom_op::registerUserCustomOp(
        kEmitSchema, kQsaSelectEmitGuid,
        [](const at::Stack& stack) {
            const int64_t k = stack.at(6).toInt();
            return habana::PartialOutputMetaDataVector{
                {at::kInt, {stack.at(0).toTensor().size(0), k * kQsaSelectRatio + kQsaSelectRatio - 1}}};
        },
        [](const at::Stack& stack, size_t& size) { return params(stack, 6, size); });
    return true;
}();

void check(const at::Tensor& scores, const at::Tensor& vector, const char* name) {
    TORCH_CHECK(vector.scalar_type() == at::kInt && vector.dim() == 1 && vector.size(0) == scores.size(0) &&
                vector.is_contiguous(), "QSA select: ", name, " must be a contiguous [B] int32 tensor");
}

at::Tensor threshold(const at::Tensor& scores, const at::Tensor& lengths, int64_t block_topk) {
    TORCH_CHECK(scores.scalar_type() == at::kFloat && scores.dim() == 2 && scores.is_contiguous() &&
                scores.size(0) > 0 && scores.size(1) > 0 && block_topk > 0 && block_topk % 64 == 0,
                "QSA select: scores must be a contiguous [B, W] float32 tensor, block_topk a multiple of 64");
    check(scores, lengths, "lengths");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kThresholdSchema);
    return descriptor.execute({scores, lengths, block_topk}).at(0);
}

at::Tensor emit(const at::Tensor& scores, const at::Tensor& lengths, const at::Tensor& positions,
                const at::Tensor& seq_lengths, const at::Tensor& meta, const at::Tensor& token_slots,
                int64_t block_topk) {
    check(scores, lengths, "lengths");
    check(scores, positions, "positions");
    check(scores, seq_lengths, "seq_lengths");
    TORCH_CHECK(meta.scalar_type() == at::kInt && meta.dim() == 2 && meta.size(0) == scores.size(0) &&
                meta.size(1) == qsa_select_meta_width(scores.size(1)), "QSA select: meta must come from qsa_select_threshold");
    TORCH_CHECK(token_slots.scalar_type() == at::kInt && token_slots.dim() == 2 &&
                (token_slots.size(0) == scores.size(0) || token_slots.size(0) == 1) &&
                token_slots.size(1) >= block_topk * kQsaSelectRatio && token_slots.is_contiguous(),
                "QSA select: token_slots must be a contiguous [B, T] (or one shared [1, T]) int32 tensor");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kEmitSchema);
    return descriptor.execute({scores, lengths, positions, seq_lengths, meta, token_slots, block_topk}).at(0);
}

at::Tensor threshold_meta(const at::Tensor& scores, const at::Tensor&, int64_t) {
    return at::empty({scores.size(0), qsa_select_meta_width(scores.size(1))}, scores.options().dtype(at::kInt));
}

at::Tensor emit_meta(const at::Tensor& scores, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                     const at::Tensor&, const at::Tensor&, int64_t block_topk) {
    return at::empty({scores.size(0), block_topk * kQsaSelectRatio + kQsaSelectRatio - 1},
                     scores.options().dtype(at::kInt));
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("flashinfer_gaudi_qsa_select_threshold(Tensor scores, Tensor lengths, int block_topk) -> Tensor");
    m.def("flashinfer_gaudi_qsa_select_emit(Tensor scores, Tensor lengths, Tensor positions, Tensor seq_lengths, "
          "Tensor meta, Tensor token_slots, int block_topk) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("flashinfer_gaudi_qsa_select_threshold", threshold);
    m.impl("flashinfer_gaudi_qsa_select_emit", emit);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) {
    m.impl("flashinfer_gaudi_qsa_select_threshold", threshold_meta);
    m.impl("flashinfer_gaudi_qsa_select_emit", emit_meta);
}
