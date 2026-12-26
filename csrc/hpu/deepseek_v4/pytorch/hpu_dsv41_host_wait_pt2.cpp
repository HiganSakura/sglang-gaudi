// SPDX-License-Identifier: Apache-2.0
// The decode step's exchange with the host: publish a layer's MoE rows to its mailbox
// (custom_deepseek_v41_host_publish_gaudi2), ring its doorbell once the publish completed
// (custom_deepseek_v41_host_ring_gaudi2), wait for the host's rows and add them to the card's
// (custom_deepseek_v41_host_wait_rows_bf16_gaudi2), and the device address the host's own DMAs use.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "backend/habana_device/HPUDevice.h"
#include "hpu_ops/op_backend.h"
namespace {
constexpr auto publish_schema = "custom_op::custom_deepseek_v41_host_publish_gaudi2";
constexpr auto ring_schema = "custom_op::custom_deepseek_v41_host_ring_gaudi2";
constexpr auto wait_schema = "custom_op::custom_deepseek_v41_host_wait_rows_bf16_gaudi2";
constexpr int64_t kHidden = 5120;
constexpr int64_t kMailboxWords = 896 + 64 * kHidden / 2 + 64 + 64 * 64;   // rows, slack, the rows' lane sums

void check_words(const at::Tensor& t, int64_t words, const char* what) {
    TORCH_CHECK(t.scalar_type() == at::kInt && t.dim() == 1 && t.size(0) == words && t.is_contiguous(), what,
                " is a contiguous int32[", words, "]");
}

void check_rows(const at::Tensor& t, at::ScalarType type, int64_t width, int64_t rows, const char* what) {
    TORCH_CHECK(t.scalar_type() == type && t.dim() == 2 && t.size(0) == rows && t.size(1) == width && t.is_contiguous(),
                what, " is contiguous [", rows, ", ", width, "]");
}

habana::PartialOutputMetaDataVector publish_metadata(const at::Stack& s) {
    check_words(s.at(0).toTensor(), kMailboxWords, "the mailbox");
    check_words(s.at(1).toTensor(), 64, "the flag");
    const auto x = s.at(4).toTensor();
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 64, "publish takes 1-64 rows");
    check_rows(s.at(2).toTensor(), at::kInt, 6, x.size(0), "the ids");
    check_rows(s.at(3).toTensor(), at::kFloat, 6, x.size(0), "the weights");
    check_rows(x, at::kBFloat16, kHidden, x.size(0), "x");
    const auto table = s.at(5).toTensor();
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 1 && table.is_contiguous(),
                "the placement table is a contiguous int32[experts]");
    return {{at::kInt, {64}}};
}

habana::PartialOutputMetaDataVector ring_metadata(const at::Stack& s) {
    check_words(s.at(0).toTensor(), 64, "the token");
    check_words(s.at(1).toTensor(), 64, "the doorbell");
    return {{at::kInt, {64}}};
}

habana::PartialOutputMetaDataVector wait_metadata(const at::Stack& s) {
    check_words(s.at(0).toTensor(), 64, "the flag");
    check_words(s.at(1).toTensor(), 64, "the target");
    const auto rows = s.at(2).toTensor();
    TORCH_CHECK(rows.dim() == 2 && rows.size(0) >= 1 && rows.size(0) <= 64, "the wait takes 1-64 rows");
    check_rows(rows, at::kBFloat16, kHidden, rows.size(0), "the host's rows");
    check_rows(s.at(3).toTensor(), at::kBFloat16, kHidden, rows.size(0), "the card's rows");
    return {{at::kBFloat16, rows.sizes().vec()}};
}

const bool registered = [] {
    auto no_params = [](const at::Stack&, size_t& bytes) -> std::shared_ptr<void> { bytes = 0; return nullptr; };
    habana::custom_op::registerUserCustomOp(publish_schema, publish_schema + 11, publish_metadata, no_params);
    habana::custom_op::registerUserCustomOp(ring_schema, ring_schema + 11, ring_metadata, no_params);
    habana::custom_op::registerUserCustomOp(wait_schema, wait_schema + 11, wait_metadata, no_params);
    return true;
}();

template<bool Fake> at::Tensor publish(const at::Tensor& mailbox, const at::Tensor& flag, const at::Tensor& ids,
                                       const at::Tensor& weights, const at::Tensor& x, const at::Tensor& table) {
    const auto meta = publish_metadata({mailbox, flag, ids, weights, x, table});
    if (Fake) return at::empty(meta[0].shape, flag.options());
    TORCH_CHECK(registered && x.device().type() == at::kHPU);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(publish_schema);
    return op.execute({mailbox, flag, ids, weights, x, table}).at(0);
}

template<bool Fake> at::Tensor ring(const at::Tensor& token, const at::Tensor& doorbell) {
    const auto meta = ring_metadata({token, doorbell});
    if (Fake) return at::empty(meta[0].shape, token.options());
    TORCH_CHECK(registered && token.device().type() == at::kHPU);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(ring_schema);
    return op.execute({token, doorbell}).at(0);
}

template<bool Fake> at::Tensor wait_rows(const at::Tensor& flag, const at::Tensor& target, const at::Tensor& rows,
                                         const at::Tensor& card) {
    const auto meta = wait_metadata({flag, target, rows, card});
    if (Fake) return at::empty(meta[0].shape, card.options());
    TORCH_CHECK(registered && card.device().type() == at::kHPU);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(wait_schema);
    return op.execute({flag, target, rows, card}).at(0);
}

// data_ptr() is the pool's handle, not an address (a DMA to it page-faults the card); fixing the allocation returns
// its address and keeps the pool from moving it while the host holds that address.
int64_t fixed_address(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device().type() == at::kHPU && tensor.is_contiguous(), "fixed_address needs a contiguous HPU tensor");
    auto& device = habana::HPUDeviceContext::get_device();
    const auto base = device.get_fixed_address(tensor.storage().data_ptr().get());
    return static_cast<int64_t>(base + tensor.storage_offset() * tensor.element_size());
}
}
TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("custom_deepseek_v41_host_publish_gaudi2(Tensor mailbox, Tensor flag, Tensor ids, Tensor weights, "
          "Tensor x, Tensor table) -> Tensor");
    m.def("custom_deepseek_v41_host_ring_gaudi2(Tensor token, Tensor doorbell) -> Tensor");
    m.def("custom_deepseek_v41_host_wait_rows_bf16_gaudi2(Tensor flag, Tensor target, Tensor rows, Tensor card)"
          " -> Tensor");
    m.def("dsv41_fixed_address(Tensor tensor) -> int");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("custom_deepseek_v41_host_publish_gaudi2", publish<false>);
    m.impl("custom_deepseek_v41_host_ring_gaudi2", ring<false>);
    m.impl("custom_deepseek_v41_host_wait_rows_bf16_gaudi2", wait_rows<false>);
    m.impl("dsv41_fixed_address", fixed_address);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) {
    m.impl("custom_deepseek_v41_host_publish_gaudi2", publish<true>);
    m.impl("custom_deepseek_v41_host_ring_gaudi2", ring<true>);
    m.impl("custom_deepseek_v41_host_wait_rows_bf16_gaudi2", wait_rows<true>);
}
