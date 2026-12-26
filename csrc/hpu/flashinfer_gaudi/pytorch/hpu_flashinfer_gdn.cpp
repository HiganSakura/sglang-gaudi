// SPDX-License-Identifier: Apache-2.0
// Qwen GDN decode front and back kernels (kernels/gdn_conv_gate_bf16_gaudi2.c, kernels/gdn_gated_norm_bf16_gaudi2.c):
//   gdn_conv_gate(qkvz [B, >= W], conv_pool [layers, slots, 3, W], conv_weight [4, W], indices [B] I32, ba [B, 2 HV],
//                 neg_exp_a [HV] F32, dt_bias [HV] F32) -> (mixed_qkv [B, W], decay [B, HV] F32, beta [B, HV])
//       the conv step + SiLU of the first W columns, the shifted window written IN PLACE to row indices (layer * slots + slot) of conv_pool, and
//       decay = exp(neg_exp_a * softplus(a + dt_bias)), beta = sigmoid(b)
//   gdn_gated_norm(x [B, V], qkvz [B, >= z_offset + V], weight [128], epsilon, z_offset, silu_gate) -> y [B, V]
//       per-head RMS norm * weight * gate(z), gate sigmoid (or SiLU)
// BF16 unless noted, contiguous. Like gdn_decode_packed_in_place, the schema declares no mutation of conv_pool: in a
// compiled graph the pool is passed through instead of copied whole, so nothing in the same graph may read the rows
// the kernel writes.
#include <ATen/ATen.h>
#include <ATen/core/stack.h>
#include <torch/library.h>
#include "hpu_custom_op_pt2.h"
#include "../gdn_fused_params.h"

namespace {
constexpr auto kConvGateSchema = "custom_op::flashinfer_gaudi_gdn_conv_gate";
constexpr auto kGatedNormSchema = "custom_op::flashinfer_gaudi_gdn_gated_norm";

void check(const at::Tensor& tensor, at::ScalarType type, int64_t dims, const char* name) {
    TORCH_CHECK(tensor.scalar_type() == type && tensor.dim() == dims && tensor.is_contiguous(), "GDN kernel: ", name,
                " must be a contiguous ", dims, "-D ", type, " tensor");
}

const bool registered = [] {
    habana::custom_op::registerUserCustomOp(
        kConvGateSchema, kGdnConvGateGuid,
        [](const at::Stack& stack) {
            const auto& qkvz = stack.at(0).toTensor();
            const auto& pool = stack.at(1).toTensor();
            const auto& ba = stack.at(4).toTensor();
            const int64_t rows = qkvz.size(0);
            const int64_t heads = ba.size(1) / 2;
            return habana::PartialOutputMetaDataVector{{at::kBFloat16, {rows, pool.size(3)}},
                                                       {at::kFloat, {rows, heads}},
                                                       {at::kBFloat16, {rows, heads}}};
        },
        nullptr);
    habana::custom_op::registerUserCustomOp(
        kGatedNormSchema, kGdnGatedNormGuid,
        [](const at::Stack& stack) {
            return habana::PartialOutputMetaDataVector{{at::kBFloat16, stack.at(0).toTensor().sizes().vec()}};
        },
        [](const at::Stack& stack, size_t& size) -> std::shared_ptr<void> {
            size = sizeof(GdnGatedNormParams);
            return std::make_shared<GdnGatedNormParams>(GdnGatedNormParams{
                static_cast<float>(stack.at(3).toDouble()), static_cast<int32_t>(stack.at(4).toInt()),
                static_cast<int32_t>(stack.at(5).toBool())});
        });
    return true;
}();

std::tuple<at::Tensor, at::Tensor, at::Tensor> conv_gate(const at::Tensor& qkvz, const at::Tensor& pool,
                                                         const at::Tensor& weight, const at::Tensor& indices,
                                                         const at::Tensor& ba, const at::Tensor& neg_exp_a,
                                                         const at::Tensor& dt_bias) {
    check(qkvz, at::kBFloat16, 2, "qkvz");
    check(pool, at::kBFloat16, 4, "the conv pool");
    check(weight, at::kBFloat16, 2, "the conv weight");
    check(indices, at::kInt, 1, "the indices");
    check(ba, at::kBFloat16, 2, "ba");
    check(neg_exp_a, at::kFloat, 1, "neg_exp_a");
    check(dt_bias, at::kFloat, 1, "dt_bias");
    const int64_t width = pool.size(3);
    const int64_t heads = ba.size(1) / 2;
    TORCH_CHECK(width % 128 == 0 && qkvz.size(1) >= width && pool.size(2) == 3 && weight.size(0) == 4 &&
                weight.size(1) == width && indices.size(0) == qkvz.size(0) && ba.size(0) == qkvz.size(0) &&
                ba.size(1) == 2 * heads && heads <= 64 && neg_exp_a.size(0) == heads && dt_bias.size(0) == heads,
                "GDN conv gate: shape mismatch");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kConvGateSchema);
    const auto outputs = descriptor.execute({qkvz, pool, weight, indices, ba, neg_exp_a, dt_bias});
    return {outputs.at(0), outputs.at(1), outputs.at(2)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> conv_gate_meta(const at::Tensor& qkvz, const at::Tensor& pool,
                                                              const at::Tensor&, const at::Tensor&,
                                                              const at::Tensor& ba, const at::Tensor&,
                                                              const at::Tensor&) {
    const int64_t rows = qkvz.size(0);
    const int64_t heads = ba.size(1) / 2;
    return {at::empty({rows, pool.size(3)}, qkvz.options()), at::empty({rows, heads}, qkvz.options().dtype(at::kFloat)),
            at::empty({rows, heads}, qkvz.options())};
}

at::Tensor gated_norm(const at::Tensor& x, const at::Tensor& qkvz, const at::Tensor& weight, double epsilon,
                      int64_t z_offset, bool silu_gate) {
    check(x, at::kBFloat16, 2, "x");
    check(qkvz, at::kBFloat16, 2, "qkvz");
    check(weight, at::kBFloat16, 1, "the norm weight");
    TORCH_CHECK(x.size(1) % 128 == 0 && z_offset >= 0 && z_offset % 128 == 0 && qkvz.size(0) == x.size(0) &&
                qkvz.size(1) >= z_offset + x.size(1) && weight.size(0) == 128, "GDN gated norm: shape mismatch");
    TORCH_CHECK(registered);
    auto descriptor = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(kGatedNormSchema);
    return descriptor.execute({x, qkvz, weight, epsilon, z_offset, silu_gate}).at(0);
}

at::Tensor gated_norm_meta(const at::Tensor& x, const at::Tensor&, const at::Tensor&, double, int64_t, bool) {
    return at::empty_like(x);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("flashinfer_gaudi_gdn_conv_gate(Tensor qkvz, Tensor conv_pool, Tensor conv_weight, Tensor indices, "
          "Tensor ba, Tensor neg_exp_a, Tensor dt_bias) -> (Tensor, Tensor, Tensor)");
    m.def("flashinfer_gaudi_gdn_gated_norm(Tensor x, Tensor qkvz, Tensor weight, float epsilon, int z_offset, "
          "bool silu_gate) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("flashinfer_gaudi_gdn_conv_gate", conv_gate);
    m.impl("flashinfer_gaudi_gdn_gated_norm", gated_norm);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) {
    m.impl("flashinfer_gaudi_gdn_conv_gate", conv_gate_meta);
    m.impl("flashinfer_gaudi_gdn_gated_norm", gated_norm_meta);
}
