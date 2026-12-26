// Declare a Synapse graph, compile it, serialize it, and run it -- or run a
// serialized recipe with no graph and no compile. Numerically checked.
//
// This is the strict-AOT loop: the graph is declared and compiled ahead of
// time, the artifact is a `.recipe` file, and serving is deserialize, bind,
// launch. No PyTorch, no lazy frontend, no eager op dispatch, no runtime graph
// discovery.
//
// The sequence is the vendor's own, from
// synapse/tests/runtime_tests/recipes/test_recipe_interface.cpp for the graph
// half, and for the launch half from an LD_PRELOAD trace of the vendor's
// `json_tests recipe` running a recipe this program had produced:
//
//   synLaunchTensorInfo info[n];
//   synTensorRetrieveLaunchAmount(recipe, &n);
//   synTensorRetrieveLaunchIds(recipe, ids, n);
//   synDeviceMalloc(<tensors>)            -> device addresses
//   synDeviceMalloc(1 MiB)                -> workspace
//   synHostMap(device, bytes, host_ptr)   -> *before* any DMA
//   synMemCopyAsync(stream, host, n, dev, HOST_TO_DRAM)
//   info[i] = { name, dev_address, DATA_TENSOR, ids[i] }
//   synLaunch(stream, info, n, workspace, recipe, 0 /* flags */)
//   synMemCopyAsync(stream, dev, n, host, DRAM_TO_HOST)
//
// Five things there are load-bearing and undocumented:
//
//  1. **Device addresses in `info[i].pTensorAddress`**, with the data copied in
//     by `synMemCopyAsync` -- not host pointers.
//  2. **`synHostMap` before any DMA.** It registers a host buffer with the
//     device; without it `synMemCopyAsync` returns success and moves nothing,
//     so the read-back comes home unchanged.
//  3. **`info[i].tensorId` from `synTensorRetrieveLaunchIds`, with `flags = 0`.**
//     The flags argument does have a `SYN_FLAGS_TENSOR_NAME` value, and
//     reaching for it is a wrong turn: the vendor passes 0 and identifies
//     tensors by id.
//  4. **A 1 MiB workspace**, not the size `RECIPE_ATTRIBUTE_WORKSPACE_SIZE`
//     reports (256 bytes for this graph).
//  5. **`GC_KERNEL_PATH`**, or every compile fails as "recipe_manager.cpp:304
//     ... Can not compile graph" with no other message. `/etc/profile.d` sets
//     it for login shells only, so ssh and systemd do not have it.
//
//   g++ -O1 -o declared_add declared_add.cpp -I/usr/include/habanalabs \
//       -L/usr/lib/habanalabs -lSynapse
//   GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so ./declared_add
//   GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so ./declared_add \
//       --recipe add_f32.recipe          # AOT: no graph, no compile

#include <synapse_api.h>
#include <synapse_common_types.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(const char *what, synStatus status) {
  if (status != synSuccess) {
    std::fprintf(stderr, "FAIL %-30s synStatus=%d\n", what,
                 static_cast<int>(status));
    ++failures;
  } else {
    std::printf("ok   %-30s\n", what);
  }
}

const char *kNames[3] = {"a", "b", "c"};

} // namespace

int main(int argc, char **argv) {
  unsigned elements = 16;
  std::string serialize_to;
  std::string recipe_in;
  std::string build_log = "/tmp/gc_build.log";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--serialize") == 0 && i + 1 < argc) {
      serialize_to = argv[++i];
    } else if (std::strcmp(argv[i], "--recipe") == 0 && i + 1 < argc) {
      recipe_in = argv[++i];
    } else if (std::strcmp(argv[i], "--build-log") == 0 && i + 1 < argc) {
      build_log = argv[++i];
    }
  }

  std::vector<float> a(elements), b(elements), c(elements, 0.0f);
  for (unsigned i = 0; i < elements; ++i) {
    a[i] = static_cast<float>(i + 1);
    b[i] = static_cast<float>(10 * (i + 1));
  }
  const uint64_t bytes_each = elements * sizeof(float);
  const uint32_t tensors_bytes = static_cast<uint32_t>(bytes_each) * 3;

  check("synInitialize", synInitialize());
  synDeviceId device = 0;
  check("synDeviceAcquireByDeviceType",
        synDeviceAcquireByDeviceType(&device, synDeviceGaudi2));
  std::printf("     device %u\n", device);

  synRecipeHandle recipe = nullptr;

  if (!recipe_in.empty()) {
    // ---- AOT: load the artifact. No graph, no compile. ----
    check("synRecipeDeSerialize", synRecipeDeSerialize(&recipe, recipe_in.c_str()));
    std::printf("     loaded %s\n", recipe_in.c_str());
  } else {
    // ---- Build and compile the graph. ----
    synGraphHandle graph = nullptr;
    check("synGraphCreate", synGraphCreate(&graph, synDeviceGaudi2));

    synSectionHandle section = nullptr;
    check("synSectionCreate", synSectionCreate(&section, 0, graph));
    check("synSectionSetPersistent", synSectionSetPersistent(section, true));

    synTensor tensors[3] = {nullptr, nullptr, nullptr};
    for (int i = 0; i < 3; ++i) {
      char label[80];
      std::snprintf(label, sizeof(label), "synTensorHandleCreate(%s)", kNames[i]);
      check(label, synTensorHandleCreate(&tensors[i], graph, DATA_TENSOR, kNames[i]));

      std::snprintf(label, sizeof(label), "synTensorAssignToSection(%s)", kNames[i]);
      check(label, synTensorAssignToSection(tensors[i], section,
                                            i * bytes_each));

      // No host pointer here: one on a node's input makes synNodeCreate reject
      // the graph with synInvalidArgument. Memory is bound at launch.
      synTensorGeometry geometry;
      std::memset(&geometry, 0, sizeof(geometry));
      geometry.dims = 1;
      geometry.sizes[0] = elements;
      std::snprintf(label, sizeof(label), "synTensorSetGeometry(%s)", kNames[i]);
      check(label,
            synTensorSetGeometry(tensors[i], &geometry, synGeometryMaxSizes));

      // Strides all zero, as the vendor helper sets them.
      synTensorDeviceFullLayout layout;
      std::memset(&layout, 0, sizeof(layout));
      layout.deviceDataType = syn_type_single;
      std::snprintf(label, sizeof(label), "synTensorSetDeviceFullLayout(%s)",
                    kNames[i]);
      check(label, synTensorSetDeviceFullLayout(tensors[i], &layout));
    }

    synTensor node_inputs[2] = {tensors[0], tensors[1]};
    synTensor node_outputs[1] = {tensors[2]};
    check("synNodeCreate(add_f32)",
          synNodeCreate(graph, node_inputs, node_outputs, 2, 1, nullptr, 0,
                        "add_f32", "add", nullptr, nullptr));

    // The fourth argument is the compiler's build log; NULL discards the only
    // diagnostic there is.
    check("synGraphCompile",
          synGraphCompile(&recipe, graph, "add_f32", build_log.c_str()));
    if (failures) {
      std::printf("\nthe compiler failed; %s is the only log it writes\n",
                  build_log.c_str());
      return 1;
    }
    if (!serialize_to.empty()) {
      check("synRecipeSerialize", synRecipeSerialize(recipe, serialize_to.c_str()));
      std::printf("     recipe written to %s\n", serialize_to.c_str());
    }
  }

  // ---- Bind and run, identically for both paths. ----
  uint32_t launch_count = 0;
  check("synTensorRetrieveLaunchAmount",
        synTensorRetrieveLaunchAmount(recipe, &launch_count));
  std::vector<uint64_t> launch_ids(launch_count, 0);
  check("synTensorRetrieveLaunchIds",
        synTensorRetrieveLaunchIds(recipe, launch_ids.data(), launch_count));
  if (launch_count < 3) {
    std::printf("expected 3 launch tensors, recipe reports %u\n", launch_count);
    return 1;
  }

  uint64_t tensors_dev = 0;
  check("synDeviceMalloc(tensors)",
        synDeviceMalloc(device, tensors_bytes, 0, 0, &tensors_dev));

  const uint64_t workspace_bytes = 1024 * 1024;
  uint64_t workspace_dev = 0;
  check("synDeviceMalloc(workspace)",
        synDeviceMalloc(device, workspace_bytes, 0, 0, &workspace_dev));

  std::vector<float> readback(elements * 3, -1.0f);

  // Map before any DMA: without this synMemCopyAsync reports success and moves
  // nothing.
  check("synHostMap(a)", synHostMap(device, bytes_each, a.data()));
  check("synHostMap(b)", synHostMap(device, bytes_each, b.data()));
  check("synHostMap(readback)",
        synHostMap(device, tensors_bytes, readback.data()));

  synStreamHandle stream = nullptr;
  check("synStreamCreateGeneric", synStreamCreateGeneric(&stream, device, 0));

  check("synMemCopyAsync(a)",
        synMemCopyAsync(stream, reinterpret_cast<uint64_t>(a.data()), bytes_each,
                        tensors_dev + 0 * bytes_each, HOST_TO_DRAM));
  check("synMemCopyAsync(b)",
        synMemCopyAsync(stream, reinterpret_cast<uint64_t>(b.data()), bytes_each,
                        tensors_dev + 1 * bytes_each, HOST_TO_DRAM));
  check("synStreamSynchronize(upload)", synStreamSynchronize(stream));

  synLaunchTensorInfo info[3];
  std::memset(info, 0, sizeof(info));
  for (uint32_t i = 0; i < 3; ++i) {
    info[i].tensorName = kNames[i];
    info[i].pTensorAddress = tensors_dev + i * bytes_each;
    info[i].tensorType = DATA_TENSOR;
    info[i].tensorId = launch_ids[i];
  }

  check("synLaunch", synLaunch(stream, info, 3, workspace_dev, recipe, 0));
  check("synStreamSynchronize", synStreamSynchronize(stream));

  check("synMemCopyAsync(readback)",
        synMemCopyAsync(stream, tensors_dev, tensors_bytes,
                        reinterpret_cast<uint64_t>(readback.data()), DRAM_TO_HOST));
  check("synStreamSynchronize(download)", synStreamSynchronize(stream));

  for (int segment = 0; segment < 3; ++segment) {
    std::printf("     device segment %d: ", segment);
    for (unsigned i = 0; i < (elements < 4 ? elements : 4); ++i) {
      std::printf("%g ", readback[segment * elements + i]);
    }
    std::printf("\n");
  }

  std::memcpy(c.data(), readback.data() + 2 * elements, bytes_each);
  int wrong = 0;
  for (unsigned i = 0; i < elements; ++i) {
    if (std::fabs(c[i] - (a[i] + b[i])) > 1e-4f) {
      ++wrong;
    }
  }
  if (wrong) {
    std::printf("MISMATCH on %d of %u elements\n", wrong, elements);
    return 1;
  }
  std::printf("OK: all %u elements match a + b -- %s\n", elements,
              recipe_in.empty() ? "declared, compiled, launched"
                                : "loaded from a recipe, launched, no compile");
  return 0;
}
