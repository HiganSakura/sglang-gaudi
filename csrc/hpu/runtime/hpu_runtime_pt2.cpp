// SPDX-License-Identifier: Apache-2.0
// Runtime queries the Rust step replay needs (hardware_backend/hpu/dsv4/step_replay.py), independent of any model's
// kernels.
#include <ATen/ATen.h>
#include <torch/library.h>

#include "backend/habana_device/HPUDevice.h"

namespace {
// The device address a recorded launch binds. data_ptr() is the pool's handle, not an address; fixing the allocation
// also keeps the pool from moving it while the replay holds the address.
int64_t fixed_address(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device().type() == at::kHPU, "fixed_address needs an HPU tensor");
    auto& device = habana::HPUDeviceContext::get_device();
    const auto base = device.get_fixed_address(tensor.storage().data_ptr().get());
    return static_cast<int64_t>(base + tensor.storage_offset() * tensor.element_size());
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(custom_op, m) { m.def("hpu_fixed_address(Tensor tensor) -> int"); }
TORCH_LIBRARY_IMPL(custom_op, HPU, m) { m.impl("hpu_fixed_address", fixed_address); }
