// Synapse node creation for a Triton Gaudi2 kernel.
//
// The Triton driver builds a LaunchParamsV1 and hands it here. This creates one
// Synapse node carrying the fixed GUID triton_gaudi2_v1 with that struct as
// nodeParams, compiles the graph, and launches it. Synapse then calls
// InstantiateTpcKernel in libtriton_gaudi_perf.so -- which the driver has
// already put on GC_KERNEL_PATH -- and that library loads the ELF from
// TRITON_GAUDI_ARTIFACT_DIR and sets the access patterns.
//
// Exposed as a C ABI so the Python shim can call it with ctypes.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <habanalabs/synapse_api.h>
#include <habanalabs/synapse_common_types.hpp>
#include <habanalabs/tpc_kernel_lib_interface.h>

namespace {

// tpc_lib_api::TensorDataType -> synDataType. The two enums are not the same
// numbering, so this is an explicit table rather than a cast.
bool toSynDataType(std::uint32_t tpc_dtype, synDataType* out) {
  // tpc_lib_api::TensorDataType is a bitmask, not a sequence: DATA_F32 is
  // 1 << 12 and DATA_BF16 is 1 << 8. Synapse's own enum is unrelated, so this
  // is an explicit translation rather than a cast.
  switch (tpc_dtype) {
    case tpc_lib_api::DATA_F32: *out = syn_type_float; return true;
    case tpc_lib_api::DATA_BF16: *out = syn_type_bf16; return true;
    case tpc_lib_api::DATA_I8: *out = syn_type_int8; return true;
    case tpc_lib_api::DATA_U8: *out = syn_type_uint8; return true;
    case tpc_lib_api::DATA_I16: *out = syn_type_int16; return true;
    case tpc_lib_api::DATA_U16: *out = syn_type_uint16; return true;
    default: return false;
  }
}

}  // namespace

extern "C" int triton_gaudi_launch_node(
    void* stream_handle,
    const void* kernel_params,
    unsigned params_size,
    const char* guid,
    void** tensor_addresses,
    const std::uint64_t* tensor_counts,
    const std::uint32_t* tensor_dtypes,
    unsigned tensor_count,
    const char* node_name) {
  if (stream_handle == nullptr || kernel_params == nullptr || guid == nullptr ||
      tensor_count == 0) {
    return 1;
  }
  const auto stream = static_cast<synStreamHandle>(stream_handle);

  synGraphHandle graph = nullptr;
  if (synGraphCreate(&graph, synDeviceGaudi2) != synSuccess) {
    return 2;
  }
  synSectionHandle section = nullptr;
  if (synSectionCreate(&section, 0, graph) != synSuccess) {
    synGraphDestroy(graph);
    return 3;
  }

  std::vector<synTensor> tensors(tensor_count, nullptr);
  std::vector<std::string> names;
  names.reserve(tensor_count);
  for (unsigned index = 0; index < tensor_count; ++index) {
    synDataType data_type = syn_type_na;
    if (!toSynDataType(tensor_dtypes[index], &data_type)) {
      synGraphDestroy(graph);
      return 4;
    }
    names.push_back("arg" + std::to_string(index));
    unsigned sizes[SYN_MAX_TENSOR_DIM] = {};
    sizes[0] = static_cast<unsigned>(tensor_counts[index] == 0
                                         ? 1
                                         : tensor_counts[index]);
    synTensorDescriptor descriptor(
        data_type, 1, sizes, tensor_addresses[index], false,
        names.back().c_str());
    if (synTensorCreate(&tensors[index], &descriptor, section, 0) !=
        synSuccess) {
      synGraphDestroy(graph);
      return 5;
    }
  }

  // The last argument is the output in every kernel this backend emits, which
  // is what GaudiProgram.manifest() records as output_arg.
  std::vector<synTensor> inputs(tensors.begin(), tensors.end() - 1);
  std::vector<synTensor> outputs{tensors.back()};

  if (synNodeCreate(graph, inputs.data(), outputs.data(),
                    static_cast<unsigned>(inputs.size()),
                    static_cast<unsigned>(outputs.size()), kernel_params,
                    params_size, guid, node_name, nullptr,
                    nullptr) != synSuccess) {
    synGraphDestroy(graph);
    return 6;
  }

  synRecipeHandle recipe = nullptr;
  if (synGraphCompile(&recipe, graph, node_name, nullptr) != synSuccess) {
    synGraphDestroy(graph);
    return 7;
  }

  std::vector<synLaunchTensorInfo> launch_info(tensor_count);
  for (unsigned index = 0; index < tensor_count; ++index) {
    synLaunchTensorInfo entry = {};
    entry.tensorName = names[index].c_str();
    entry.pTensorAddress =
        reinterpret_cast<std::uint64_t>(tensor_addresses[index]);
    entry.tensorType = DATA_TENSOR;
    entry.tensorSize[0] = tensor_counts[index];
    entry.tensorId = 0;
    launch_info[index] = entry;
  }

  // synLaunch's signature is (stream, info, count, workspace, recipe, flags).
  const synStatus status = synLaunch(
      stream, launch_info.data(), tensor_count, 0, recipe, 0);
  synGraphDestroy(graph);
  if (status != synSuccess) {
    return 8;
  }
  return 0;
}
