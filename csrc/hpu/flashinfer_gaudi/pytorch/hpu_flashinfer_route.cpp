// SPDX-License-Identifier: Apache-2.0
// MoE router top-k (kernels/moe_route_topk_bf16_gaudi2.c):
//   moe_route_topk(logits [T, E] BF16, top_k) -> (weights [T, K] F32, ids [T, K] I32)
//       the top K logits of each token (ties to the lower id) and a softmax over them; E % 128 == 0, E <= 512, K <= 64
#include <ATen/ATen.h>
#include <ATen/core/stack.h>
#include <torch/library.h>
#include "hpu_custom_op_pt2.h"
#include "../moe_route_params.h"

namespace {
constexpr auto kRouteSchema = "custom_op::flashinfer_gaudi_moe_route_topk";

const bool registered = [] {
    habana::custom_op::registerUserCustomOp(
        kRouteSchema, kMoeRouteTopkGuid,
        [](const at::Stack& stack) {
            const int64_t tokens = stack.at(0).toTensor().size(0);
            const int64_t k = stack.at(1).toInt();
            return habana::PartialOutputMetaDataVector{{at::kFloat, {tokens, k}}, {at::kInt, {tokens, k}}};
        },
        [](const at::Stack& stack, size_t& size) -> std::shared_ptr<void> {
            size = sizeof(MoeRouteTopkParams);
            return std::make_shared<MoeRouteTopkParams>(MoeRouteTopkParams{static_cast<int32_t>(stack.at(1).toInt())});
        });
    return true;
}();

std::tuple<at::Tensor, at::Tensor> route_topk(const at::Tensor& logits, int64_t top_k) {
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 && logits.dim() == 2 && logits.is_contiguous(),
                "MoE route top-k: logits must be a contiguous 2-D BF16 tensor");
    TORCH_CHECK(logits.size(0) > 0 && logits.size(1) % 128 == 0 && logits.size(1) <= 512 && top_k > 0 && top_k <= 64 &&
                top_k <= logits.size(1), "MoE route top-k: shape mismatch");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kRouteSchema);
    const auto outputs = descriptor.execute({logits, top_k});
    return {outputs.at(0), outputs.at(1)};
}

std::tuple<at::Tensor, at::Tensor> route_topk_meta(const at::Tensor& logits, int64_t top_k) {
    return {at::empty({logits.size(0), top_k}, logits.options().dtype(at::kFloat)),
            at::empty({logits.size(0), top_k}, logits.options().dtype(at::kInt))};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("flashinfer_gaudi_moe_route_topk(Tensor logits, int top_k) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("flashinfer_gaudi_moe_route_topk", route_topk);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) {
    m.impl("flashinfer_gaudi_moe_route_topk", route_topk_meta);
}
