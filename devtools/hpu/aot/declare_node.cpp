// Declare one node with any GUID and any tensor shapes, compile it, report.
//
// Written to answer a single question without a full model declaration: does
// the graph compiler resolve a given GUID -- in particular one of the
// `custom_deepseek_v41_*` kernels -- and can a graph containing it be compiled
// ahead of time.
//
//   g++ -O1 -o declare_node declare_node.cpp -I/usr/include/habanalabs \
//       -L/usr/lib/habanalabs -lSynapse
//   GC_KERNEL_PATH=<kernel lib> ./declare_node add_f32 "16" "16" --dtype f32
//   GC_KERNEL_PATH=<kernel lib> ./declare_node custom_deepseek_v41_kv_norm_rope_bf16_gaudi2 \
//       "4x512;512;1;1x64" "4x512" --dtype bf16 --params-f32 1e-20
//
// Shapes are comma-separated, inputs separated by ';', each written as
// `d0xd1x...` (a bare number is one dimension). Scalars in the op's signature
// go in --params-f32.
//
// The graph construction is the sequence recovered earlier: section, tensor
// handles assigned to it, geometry, device layout with zero strides, node, and
// synGraphCompile with a build log. A compile that succeeds is the only clean
// signal that a GUID resolved -- `synNodeCreate` accepts a GUID it cannot
// resolve, and then compilation fails with a generic synStatus 26 (synFail)
// that this cannot distinguish from a shape mismatch.

#include <synapse_api.h>
#include <synapse_common_types.hpp>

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

synDataType parse_dtype(const std::string &value) {
  if (value == "bf16") return syn_type_bf16;
  if (value == "f16") return syn_type_fp16;
  if (value == "i32") return syn_type_int32;
  if (value == "i8") return syn_type_fixed;
  if (value == "u8") return syn_type_uint8;
  return syn_type_single;
}

uint64_t element_bytes(synDataType type) {
  switch (type) {
  case syn_type_bf16:
  case syn_type_fp16:
  case syn_type_uint16:
  case syn_type_int16:
    return 2;
  case syn_type_fixed:
  case syn_type_uint8:
  case syn_type_fp8_143:
  case syn_type_fp8_152:
    return 1;
  default:
    return 4;
  }
}

int failures = 0;
void check(const char *what, synStatus status) {
  if (status != synSuccess) {
    std::fprintf(stderr, "FAIL %-34s synStatus=%d\n", what,
                 static_cast<int>(status));
    ++failures;
  } else {
    std::printf("ok   %-34s\n", what);
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <guid> <in_shapes> <out_shape> [--dtype f32|bf16] "
                 "[--params-f32 v,v,...] [--out-bytes N]\n",
                 argv[0]);
    return 2;
  }

  const std::string guid = argv[1];
  std::vector<Shape> inputs;
  for (const std::string &spec : split(argv[2], ';')) {
    inputs.push_back(parse_shape(spec));
  }
  // Outputs are semicolon-separated too; most kernels have one, and
  // sparse_attn has three.
  std::vector<Shape> outputs;
  for (const std::string &spec : split(argv[3], ';')) {
    outputs.push_back(parse_shape(spec));
  }

  synDataType dtype = syn_type_single;
  std::vector<synDataType> in_dtypes;
  synDataType out_dtype = syn_type_single;
  std::vector<synDataType> out_dtypes;
  std::vector<float> params_f32;
  std::vector<int32_t> params_i32;
  long forced_bytes = -1;
  for (int i = 4; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      dtype = value == "bf16" ? syn_type_bf16 : syn_type_single;
    } else if (std::strcmp(argv[i], "--in-dtypes") == 0 && i + 1 < argc) {
      for (const std::string &value : split(argv[++i], ',')) {
        in_dtypes.push_back(parse_dtype(value));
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
    } else if (std::strcmp(argv[i], "--out-bytes") == 0 && i + 1 < argc) {
      forced_bytes = std::strtol(argv[++i], nullptr, 10);
    }
  }

  std::printf("guid   %s\n", guid.c_str());
  std::printf("inputs %zu, outputs %zu\n", inputs.size(), outputs.size());

  check("synInitialize", synInitialize());
  synDeviceId device = 0;
  check("synDeviceAcquireByDeviceType",
        synDeviceAcquireByDeviceType(&device, synDeviceGaudi2));

  synGraphHandle graph = nullptr;
  check("synGraphCreate", synGraphCreate(&graph, synDeviceGaudi2));
  synSectionHandle section = nullptr;
  check("synSectionCreate", synSectionCreate(&section, 0, graph));
  check("synSectionSetPersistent", synSectionSetPersistent(section, true));

  std::vector<synTensor> input_tensors;
  uint64_t offset = 0;

  auto make_tensor = [&](const Shape &shape, const char *name,
                         uint64_t bytes, synDataType tensor_dtype) -> synTensor {
    synTensor tensor = nullptr;
    check("synTensorHandleCreate", synTensorHandleCreate(&tensor, graph, DATA_TENSOR, name));
    check("synTensorAssignToSection",
          synTensorAssignToSection(tensor, section, offset));
    offset += bytes;

    synTensorGeometry geometry;
    std::memset(&geometry, 0, sizeof(geometry));
    geometry.dims = static_cast<uint32_t>(shape.dims.size());
    for (size_t i = 0; i < shape.dims.size() && i < HABANA_DIM_MAX; ++i) {
      geometry.sizes[i] = shape.dims[i];
    }
    check("synTensorSetGeometry",
          synTensorSetGeometry(tensor, &geometry, synGeometryMaxSizes));

    synTensorDeviceFullLayout layout;
    std::memset(&layout, 0, sizeof(layout));
    layout.deviceDataType = tensor_dtype;
    check("synTensorSetDeviceFullLayout",
          synTensorSetDeviceFullLayout(tensor, &layout));
    return tensor;
  };

  for (size_t i = 0; i < inputs.size(); ++i) {
    const synDataType tensor_dtype = in_dtypes.empty()
                                         ? dtype
                                         : in_dtypes[i < in_dtypes.size() ? i
                                                                          : in_dtypes.size() - 1];
    uint64_t bytes = element_bytes(tensor_dtype);
    for (uint64_t dim : inputs[i].dims) {
      bytes *= dim;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "in%zu", i);
    input_tensors.push_back(make_tensor(inputs[i], name, bytes, tensor_dtype));
  }

  std::vector<synTensor> output_tensors;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const synDataType type =
        out_dtypes.empty()
            ? (in_dtypes.empty() ? dtype : out_dtype)
            : out_dtypes[i < out_dtypes.size() ? i : out_dtypes.size() - 1];
    uint64_t bytes = element_bytes(type);
    for (uint64_t dim : outputs[i].dims) {
      bytes *= dim;
    }
    if (forced_bytes > 0 && outputs.size() == 1) {
      bytes = static_cast<uint64_t>(forced_bytes);
    }
    char name[32];
    std::snprintf(name, sizeof(name), "out%zu", i);
    output_tensors.push_back(make_tensor(outputs[i], name, bytes, type));
  }

  std::printf("graph declared, %zu input(s), %zu output(s), %llu bytes\n",
              input_tensors.size(), output_tensors.size(),
              (unsigned long long)offset);

  check("synNodeCreate",
        synNodeCreate(graph, input_tensors.data(), output_tensors.data(),
                      static_cast<uint32_t>(input_tensors.size()),
                      static_cast<uint32_t>(output_tensors.size()),
                      !params_i32.empty()
                          ? static_cast<const void *>(params_i32.data())
                          : static_cast<const void *>(params_f32.empty()
                                                          ? nullptr
                                                          : params_f32.data()),
                      static_cast<unsigned>(
                          !params_i32.empty()
                              ? params_i32.size() * sizeof(int32_t)
                              : params_f32.size() * sizeof(float)),
                      guid.c_str(), "node", nullptr, nullptr));

  synRecipeHandle recipe = nullptr;
  check("synGraphCompile",
        synGraphCompile(&recipe, graph, guid.c_str(), "/tmp/declare_node.log"));

  if (failures) {
    std::printf("\nCOMPILE FAILED: the GUID did not resolve, or the shapes are "
                "wrong for it. Neither is distinguishable from here.\n");
    return 1;
  }
  std::printf("\nCOMPILED: the GUID resolved and the graph is valid.\n");
  return 0;
}
