// SPDX-License-Identifier: Apache-2.0
// The host-poll probe kernel as a torch op, so a torch.compile step can wait for the host inside itself.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "backend/habana_device/HPUDevice.h"
#include "hpu_ops/op_backend.h"
namespace {
constexpr auto schema = "custom_op::custom_deepseek_v41_host_poll_i32_gaudi2";
habana::PartialOutputMetaDataVector metadata(const at::Stack& s) {
    for (unsigned i = 0; i < 2; ++i) {
        const auto t = s.at(i).toTensor();
        TORCH_CHECK(t.scalar_type() == at::kInt && t.dim() == 1 && t.size(0) == 64 && t.is_contiguous(),
                    "host poll operands are contiguous int32[64]");
    }
    return {{at::kInt, {64}}};
}
const bool registered = [] {
    habana::custom_op::registerUserCustomOp(schema, schema + 11, metadata,
        [](const at::Stack&, size_t& bytes) -> std::shared_ptr<void> { bytes = 0; return nullptr; });
    return true;
}();
template<bool Fake> at::Tensor poll(const at::Tensor& flag, const at::Tensor& params) {
    const auto meta = metadata({flag, params});
    if (Fake) return at::empty(meta[0].shape, flag.options());
    TORCH_CHECK(registered && flag.device().type() == at::kHPU);
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(schema);
    return op.execute({flag, params}).at(0);
}
// The device address a DMA from another stream can use. data_ptr() is the pool's handle, not an address; fixing the
// allocation also keeps the pool from moving it while the host holds the address.
int64_t fixed_address(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device().type() == at::kHPU && tensor.is_contiguous(), "fixed_address needs a contiguous HPU tensor");
    auto& device = habana::HPUDeviceContext::get_device();
    const auto base = device.get_fixed_address(tensor.storage().data_ptr().get());
    return static_cast<int64_t>(base + tensor.storage_offset() * tensor.element_size());
}
}
TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("custom_deepseek_v41_host_poll_i32_gaudi2(Tensor flag, Tensor params) -> Tensor");
    m.def("dsv41_fixed_address(Tensor tensor) -> int");
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("custom_deepseek_v41_host_poll_i32_gaudi2", poll<false>);
    m.impl("dsv41_fixed_address", fixed_address);
}
TORCH_LIBRARY_IMPL(custom_op, Meta, m) { m.impl("custom_deepseek_v41_host_poll_i32_gaudi2", poll<true>); }
