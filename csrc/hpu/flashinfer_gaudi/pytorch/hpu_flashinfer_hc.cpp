// SPDX-License-Identifier: Apache-2.0
// Gated-residual hyper-connection kernels (kernels/hc_combine_norm_bf16_gaudi2.c, kernels/hc_mix_bf16_gaudi2.c):
//   hc_combine_norm(residual [T, S*H], out [T, H], projected [T, L+S], weight [S*H], hidden, epsilon)
//       -> (hyper [T, S*H], normed [T, S*H])          the previous block's combine + the mix's per-stream norm
//   hc_norm(hyper [T, S*H], weight [S*H], hidden, epsilon) -> normed [T, S*H]
//   hc_mix(up [T, S*H], normed [T, S*H]) -> mixed [T, H]   mean of sigmoid(up) * normed over the S = 4 streams
// All BF16 and contiguous.
#include <ATen/ATen.h>
#include <ATen/core/stack.h>
#include <torch/library.h>
#include "hpu_custom_op_pt2.h"
#include "../hc_params.h"

namespace {
constexpr auto kCombineNormSchema = "custom_op::flashinfer_gaudi_hc_combine_norm";
constexpr auto kNormSchema = "custom_op::flashinfer_gaudi_hc_norm";
constexpr auto kMixSchema = "custom_op::flashinfer_gaudi_hc_mix";

void check_bf16(const at::Tensor& tensor, int64_t dims, const char* name) {
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16 && tensor.dim() == dims && tensor.is_contiguous(),
                "hyper-connection kernel: ", name, " must be a contiguous ", dims, "-D BF16 tensor");
}

void check_norm(const at::Tensor& x, const at::Tensor& weight, int64_t hidden) {
    check_bf16(x, 2, "the streams");
    check_bf16(weight, 1, "the norm weight");
    TORCH_CHECK(hidden > 0 && hidden % 128 == 0 && hidden <= 4096 && x.size(1) % hidden == 0 &&
                weight.size(0) == x.size(1) && x.size(0) > 0, "hyper-connection norm: shape mismatch");
}

std::shared_ptr<void> norm_params(int64_t width, int64_t hidden, double epsilon, size_t& size) {
    size = sizeof(HcNormParams);
    return std::make_shared<HcNormParams>(HcNormParams{static_cast<float>(epsilon), 1.0f / static_cast<float>(hidden),
                                                       static_cast<float>(hidden) / static_cast<float>(width),
                                                       static_cast<int32_t>(hidden)});
}

const bool registered = [] {
    habana::custom_op::registerUserCustomOp(
        kCombineNormSchema, kHcCombineNormGuid,
        [](const at::Stack& stack) {
            const auto& x = stack.at(0).toTensor();
            return habana::PartialOutputMetaDataVector{{at::kBFloat16, x.sizes().vec()},
                                                       {at::kBFloat16, x.sizes().vec()}};
        },
        [](const at::Stack& stack, size_t& size) {
            return norm_params(stack.at(0).toTensor().size(1), stack.at(4).toInt(), stack.at(5).toDouble(), size);
        });
    habana::custom_op::registerUserCustomOp(
        kNormSchema, kHcNormGuid,
        [](const at::Stack& stack) {
            return habana::PartialOutputMetaDataVector{{at::kBFloat16, stack.at(0).toTensor().sizes().vec()}};
        },
        [](const at::Stack& stack, size_t& size) {
            return norm_params(stack.at(0).toTensor().size(1), stack.at(2).toInt(), stack.at(3).toDouble(), size);
        });
    habana::custom_op::registerUserCustomOp(
        kMixSchema, kHcMixGuid,
        [](const at::Stack& stack) {
            const auto& normed = stack.at(1).toTensor();
            return habana::PartialOutputMetaDataVector{{at::kBFloat16, {normed.size(0), normed.size(1) / kHcStreams}}};
        },
        [](const at::Stack&, size_t& size) -> std::shared_ptr<void> {
            size = sizeof(HcMixParams);
            return std::make_shared<HcMixParams>(HcMixParams{1.0f / static_cast<float>(kHcStreams)});
        });
    return true;
}();

std::tuple<at::Tensor, at::Tensor> combine_norm(const at::Tensor& residual, const at::Tensor& out,
                                                const at::Tensor& projected, const at::Tensor& weight,
                                                int64_t hidden, double epsilon) {
    check_norm(residual, weight, hidden);
    check_bf16(out, 2, "the block output");
    check_bf16(projected, 2, "the down/inject projection");
    TORCH_CHECK(out.size(0) == residual.size(0) && out.size(1) == hidden && projected.size(0) == residual.size(0) &&
                projected.size(1) > residual.size(1) / hidden, "hyper-connection combine: shape mismatch");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kCombineNormSchema);
    const auto outputs = descriptor.execute({residual, out, projected, weight, hidden, epsilon});
    return {outputs.at(0), outputs.at(1)};
}

std::tuple<at::Tensor, at::Tensor> combine_norm_meta(const at::Tensor& residual, const at::Tensor&,
                                                     const at::Tensor&, const at::Tensor&, int64_t, double) {
    return {at::empty_like(residual), at::empty_like(residual)};
}

at::Tensor norm(const at::Tensor& hyper, const at::Tensor& weight, int64_t hidden, double epsilon) {
    check_norm(hyper, weight, hidden);
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kNormSchema);
    return descriptor.execute({hyper, weight, hidden, epsilon}).at(0);
}

at::Tensor norm_meta(const at::Tensor& hyper, const at::Tensor&, int64_t, double) {
    return at::empty_like(hyper);
}

at::Tensor mix(const at::Tensor& up, const at::Tensor& normed) {
    check_bf16(up, 2, "the up projection");
    check_bf16(normed, 2, "the normed streams");
    TORCH_CHECK(normed.size(1) % (kHcStreams * 256) == 0 && up.sizes() == normed.sizes() && normed.size(0) > 0,
                "hyper-connection mix: shape mismatch");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kMixSchema);
    return descriptor.execute({up, normed}).at(0);
}

at::Tensor mix_meta(const at::Tensor&, const at::Tensor& normed) {
    return at::empty({normed.size(0), normed.size(1) / kHcStreams}, normed.options());
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("flashinfer_gaudi_hc_combine_norm(Tensor residual, Tensor out, Tensor projected, Tensor weight, int hidden, "
          "float epsilon) -> (Tensor, Tensor)");
    m.def("flashinfer_gaudi_hc_norm(Tensor hyper, Tensor weight, int hidden, float epsilon) -> Tensor");
    m.def("flashinfer_gaudi_hc_mix(Tensor up, Tensor normed) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("flashinfer_gaudi_hc_combine_norm", combine_norm);
    m.impl("flashinfer_gaudi_hc_norm", norm);
    m.impl("flashinfer_gaudi_hc_mix", mix);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) {
    m.impl("flashinfer_gaudi_hc_combine_norm", combine_norm_meta);
    m.impl("flashinfer_gaudi_hc_norm", norm_meta);
    m.impl("flashinfer_gaudi_hc_mix", mix_meta);
}
