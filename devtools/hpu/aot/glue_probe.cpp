// Ask a kernel's glue directly whether a node is valid, and if not, why.
//
// Declaring a node used to be guess-and-check: synGraphCompile answers with a
// generic synStatus 26 whether the GUID failed to resolve, a dtype is wrong, an
// extent is wrong, or the params are the wrong size. The glue already
// distinguishes all of those -- GLUE_INCOMPATIBLE_DATA_TYPE,
// GLUE_INCOMPATIBLE_INPUT_SIZE, GLUE_FAILED and so on -- but nothing on the
// compile path surfaces it.
//
// This calls the kernel library's InstantiateTpcKernel, which dispatches on
// guid.name to the same GetGcDefinitions the compiler calls, and prints the
// GlueCodeReturn. The CLI matches declare_node.cpp so a failing declaration can
// be pasted here unchanged.
//
//   g++ -O1 -o glue_probe glue_probe.cpp -I/usr/include/habanalabs -ldl
//   ./glue_probe custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 \
//       "512x1;512;1;64x512" "512x1" \
//       --in-dtypes bf16,bf16,i32,f32 --out-dtype bf16 \
//       --params-f32 1e-20,0.001953125

#include <tpc_kernel_lib_interface.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Shape {
  std::vector<uint64_t> dims;
};

std::vector<std::string> split(const std::string &text, char sep) {
  std::vector<std::string> parts;
  std::string current;
  for (char c : text) {
    if (c == sep) {
      parts.push_back(current);
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  parts.push_back(current);
  return parts;
}

Shape parse_shape(const std::string &text) {
  Shape shape;
  for (const std::string &dim : split(text, 'x')) {
    if (!dim.empty()) {
      shape.dims.push_back(std::strtoull(dim.c_str(), nullptr, 10));
    }
  }
  if (shape.dims.empty()) {
    shape.dims.push_back(1);
  }
  return shape;
}

// TensorDataType, as the glue names it.
tpc_lib_api::TensorDataType parse_dtype(const std::string &value) {
  if (value == "bf16") return tpc_lib_api::DATA_BF16;
  if (value == "f16") return tpc_lib_api::DATA_F16;
  if (value == "i32") return tpc_lib_api::DATA_I32;
  if (value == "i16") return tpc_lib_api::DATA_I16;
  if (value == "u32") return tpc_lib_api::DATA_U32;
  if (value == "i8") return tpc_lib_api::DATA_I8;
  if (value == "fp8") return tpc_lib_api::DATA_F8_143;
  // There is no DATA_BOOL in TensorDataType; torch bool is one byte.
  if (value == "bool") return tpc_lib_api::DATA_U8;
  if (value == "u8") return tpc_lib_api::DATA_U8;
  return tpc_lib_api::DATA_F32;
}

void fill_geometry(tpc_lib_api::TensorGeometry &geometry,
                   const std::string &shape, tpc_lib_api::TensorDataType type) {
  std::memset(&geometry, 0, sizeof(geometry));
  geometry.dataType = type;
  for (const std::string &dim : split(shape, 'x')) {
    if (!dim.empty() && geometry.dims < tpc_lib_api::MAX_TENSOR_DIM) {
      geometry.maxSizes[geometry.dims++] =
          std::strtoull(dim.c_str(), nullptr, 10);
    }
  }
  if (geometry.dims == 0) {
    geometry.dims = 1;
    geometry.maxSizes[0] = 1;
  }
}

const char *describe(tpc_lib_api::GlueCodeReturn code) {
  using namespace tpc_lib_api;
  switch (code) {
  case GLUE_SUCCESS:
    return "GLUE_SUCCESS -- the node is valid for this kernel";
  case GLUE_NODE_NOT_FOUND:
    return "GLUE_NODE_NOT_FOUND -- no kernel with this GUID in the library";
  case GLUE_INSUFFICIENT_ISA_BUFFER:
    return "GLUE_INSUFFICIENT_ISA_BUFFER";
  case GLUE_INCOMPATIBLE_INPUT_COUNT:
    return "GLUE_INCOMPATIBLE_INPUT_COUNT -- wrong number of inputs";
  case GLUE_INCOMPATIBLE_INPUT_SIZE:
    return "GLUE_INCOMPATIBLE_INPUT_SIZE -- an input's rank or extent is wrong";
  case GLUE_INCOMPATIBLE_OUTPUT_COUNT:
    return "GLUE_INCOMPATIBLE_OUTPUT_COUNT -- wrong number of outputs";
  case GLUE_INCOMPATIBLE_OUTPUT_SIZE:
    return "GLUE_INCOMPATIBLE_OUTPUT_SIZE -- an output's rank or extent is wrong";
  case GLUE_INCOMPATIBLE_DATA_TYPE:
    return "GLUE_INCOMPATIBLE_DATA_TYPE -- a tensor's dtype is wrong";
  case GLUE_FAILED:
    return "GLUE_FAILED -- the params pointer or nodeParamsSize is wrong, or a "
           "checked scalar value is";
  default:
    return "(see GlueCodeReturn)";
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <guid> <in_shapes> <out_shape> [--in-dtypes "
                 "d,d,...] [--out-dtype d] [--params-f32 v,v,...] [--lib PATH]\n",
                 argv[0]);
    return 2;
  }

  const std::string guid = argv[1];
  const std::vector<std::string> in_shapes = split(argv[2], ';');
  // Outputs are semicolon-separated too; most kernels have one, and
  // sparse_attn has three.
  std::vector<Shape> outputs;
  for (const std::string &spec : split(argv[3], ';')) {
    outputs.push_back(parse_shape(spec));
  }


  std::vector<tpc_lib_api::TensorDataType> in_dtypes(in_shapes.size(),
                                                     tpc_lib_api::DATA_F32);
  std::vector<tpc_lib_api::TensorDataType> out_dtypes;
  tpc_lib_api::TensorDataType out_dtype = tpc_lib_api::DATA_F32;
  std::vector<float> params_f32;
  std::vector<int32_t> params_i32;
  std::string library = "/usr/lib/habanalabs/libtpc_kernels.so";

  for (int i = 4; i < argc; ++i) {
    if (std::strcmp(argv[i], "--in-dtypes") == 0 && i + 1 < argc) {
      const auto values = split(argv[++i], ',');
      for (size_t k = 0; k < values.size() && k < in_dtypes.size(); ++k) {
        in_dtypes[k] = parse_dtype(values[k]);
      }
    } else if (std::strcmp(argv[i], "--out-dtype") == 0 && i + 1 < argc) {
      out_dtypes.clear();
      for (const std::string &value : split(argv[++i], ',')) {
        out_dtypes.push_back(parse_dtype(value));
      }
      if (!out_dtypes.empty()) {
        out_dtype = out_dtypes[0];
      }
    } else if (std::strcmp(argv[i], "--params-i32") == 0 && i + 1 < argc) {
      for (const std::string &value : split(argv[++i], ',')) {
        params_i32.push_back(static_cast<int32_t>(std::strtol(value.c_str(), nullptr, 10)));
      }
    } else if (std::strcmp(argv[i], "--params-f32") == 0 && i + 1 < argc) {
      for (const std::string &value : split(argv[++i], ',')) {
        params_f32.push_back(std::strtof(value.c_str(), nullptr));
      }
    } else if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
      library = argv[++i];
    }
  }

  void *lib = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    std::fprintf(stderr, "dlopen(%s): %s\n", library.c_str(), dlerror());
    return 1;
  }
  auto instantiate = reinterpret_cast<tpc_lib_api::pfnInstantiateTpcKernel>(
      dlsym(lib, KERNEL_INSTANTIATION_ENTRY_POINT_NAME));
  if (!instantiate) {
    std::fprintf(stderr, "no %s: %s\n", KERNEL_INSTANTIATION_ENTRY_POINT_NAME,
                 dlerror());
    return 1;
  }

  std::vector<tpc_lib_api::Tensor> inputs(in_shapes.size());
  for (size_t i = 0; i < in_shapes.size(); ++i) {
    fill_geometry(inputs[i].geometry, in_shapes[i], in_dtypes[i]);
  }
  std::vector<tpc_lib_api::Tensor> output_tensors(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto type =
        out_dtypes.empty()
            ? out_dtype
            : out_dtypes[i < out_dtypes.size() ? i : out_dtypes.size() - 1];
    std::string shape;
    for (size_t d = 0; d < outputs[i].dims.size(); ++d) {
      if (d) shape += "x";
      shape += std::to_string(outputs[i].dims[d]);
    }
    fill_geometry(output_tensors[i].geometry, shape, type);
  }

  tpc_lib_api::HabanaKernelParams params;
  std::memset(&params, 0, sizeof(params));
  params.apiVersion = 1;
  params.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
  std::strncpy(params.guid.name, guid.c_str(), sizeof(params.guid.name) - 1);
  const void *param_data = nullptr;
  uint32_t param_bytes = 0;
  if (!params_i32.empty()) {
    param_data = params_i32.data();
    param_bytes = static_cast<uint32_t>(params_i32.size() * sizeof(int32_t));
  } else if (!params_f32.empty()) {
    param_data = params_f32.data();
    param_bytes = static_cast<uint32_t>(params_f32.size() * sizeof(float));
  }
  params.nodeParams.nodeParams = const_cast<void *>(param_data);
  params.nodeParams.nodeParamsSize = param_bytes;
  params.inputTensors = inputs.data();
  params.inputTensorNr = static_cast<uint32_t>(inputs.size());
  params.outputTensors = output_tensors.data();
  params.outputTensorNr = static_cast<uint32_t>(output_tensors.size());
  params.maxAvailableTpc = 24;
  params.validInputTensors = 0xffff;
  params.validOutputTensors = 0xffff;

  std::vector<tpc_lib_api::TensorAccessPattern> in_access(inputs.size());
  std::vector<tpc_lib_api::TensorAccessPattern> out_access(outputs.size());
  std::vector<unsigned char> elf(1u << 20);

  tpc_lib_api::HabanaKernelInstantiation instance;
  std::memset(&instance, 0, sizeof(instance));
  instance.inputTensorAccessPattern = in_access.data();
  instance.outputTensorAccessPattern = out_access.data();
  instance.kernel.kernelElf = elf.data();
  instance.kernel.elfSize = static_cast<uint32_t>(elf.size());

  const tpc_lib_api::GlueCodeReturn code = instantiate(&params, &instance);

  std::printf("guid    %s\n", guid.c_str());
  std::printf("library %s\n", library.c_str());
  std::printf("params  %u bytes\n", param_bytes);
  std::printf("result  %d: %s\n", static_cast<int>(code), describe(code));
  if (code == tpc_lib_api::GLUE_SUCCESS) {
    std::printf("        elf %u bytes, %u scalar param(s), index space rank %u\n",
                instance.kernel.elfSize, instance.kernel.paramsNr,
                instance.indexSpaceRank);
  }
  return code == tpc_lib_api::GLUE_SUCCESS ? 0 : 1;
}
