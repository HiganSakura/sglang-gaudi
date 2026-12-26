// SPDX-License-Identifier: Apache-2.0
//
// **The AOT recipe launcher, as a torch extension.**
//
// The seam in ``dsv4/aot_step.py`` drives Synapse through ctypes, and that cannot
// work in a serving process: the Habana bridge takes the device at import, so
// ``synDeviceAcquireByDeviceType`` returns ``synDeviceAlreadyAcquired`` (20) and
// no handle is ever returned, after which every ``synDeviceMalloc`` returns
// ``synFail`` (26) on every device id.
//
// This file takes the other route, the one ``1Cat-vLLM-Gaudi`` uses: a
// pybind11/torch extension compiled and linked against the Gaudi bridge. The
// dynamic linker binds these calls to the ``libSynapse.so`` the bridge has
// already loaded, so they run against the bridge's own initialized instance and
// its own device handle.
//
// ``probe`` is here first, because the whole design rests on one claim that can
// be settled in a few lines: that a linked extension can allocate where a ctypes
// call cannot. Everything else -- recipe load, section binding, external-tensor
// launch -- only matters if that holds.
//
// Two APIs matter for the launch itself, and both are recorded in
// ``reference/THE_AOT_SEAM_NEEDS_A_TORCH_EXTENSION.md``:
//
//   * ``synLaunchWithExternalEventsExt(streamHandle, ..., launchTensorsInfo, ...)``
//     whose ``launchTensorsInfo`` is "the list of external tensors to bind" -- so
//     the solver's memory is supplied by torch, not allocated here;
//   * ``c10::hpu::getCurrentHPUStream``, which the bridge exports, and whose
//     ``HPUStream`` wraps the ``c10::Stream`` the ``synStreamHandle`` comes from.

#include <dlfcn.h>
#include <habanalabs/synapse_api.h>

// **No ``HPUStream.h``, and that is deliberate.** That header pulls in
// ``c10::hpu::HPUStream::stream()`` and ``getCurrentHPUStream``, both of which live
// in ``libhabana_pytorch_plugin.so``. Undefined symbols are resolved when this module
// **loads**, so depending on them forces the plugin to load first -- and loading the
// plugin initialises the device, which is what makes ``synDeviceMalloc`` return 26 and
// the driver arena impossible.
//
// The launch does not need the bridge's stream: ``upload`` and ``launch`` fall back to
// ``_stream_for``, which makes its own with ``synStreamCreateGeneric``. The stream is
// now a plain ``synStreamHandle`` the caller may pass, and nothing here dereferences a
// torch type.

#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <string>
#include <vector>

namespace {

//: The Gaudi2 device type, as ``synapse_common_types.h`` defines it.
constexpr int kSynDeviceGaudi2 = 4;

//: Host to device, as ``aot_recipe`` names it (``_HOST_TO_DRAM = 0``).
constexpr int kHostToDram = 0;

//: Bytes per element, from ``synapse_common_types.h``'s ``synDataType``.
uint64_t _element_bytes(int dtype) {
  switch (dtype) {
    case 1: return 1;    // syn_type_int8
    case 2: return 2;    // syn_type_bf16
    case 4: return 4;    // syn_type_float
    case 6: return 2;    // syn_type_fp16
    case 8: return 2;    // syn_type_int16
    case 16: return 4;   // syn_type_int32
    case 32: return 1;   // syn_type_uint8
    default: return 0;
  }
}

//: ``synLaunchTensorInfo::tensorSize`` is a fixed array, as the header defines it.
constexpr size_t kHabanaDimMax = 25;

//: The module this process is pinned to, from the environment the bridge writes.
//:
//: ``torch.hpu`` records the module it selected in ``HLS_MODULE_ID`` when it picks
//: a device, and ``hpu/__init__.py`` is the line that does it. With
//: ``HABANA_VISIBLE_MODULES`` the identity list, ordinal *i* is module *i*, so the
//: value is the device id Synapse wants.
int _device_id() {
  const char* value = std::getenv("HLS_MODULE_ID");
  if (value == nullptr) {
    return 0;
  }
  try {
    return std::stoi(value);
  } catch (...) {
    return 0;
  }
}

}  // namespace

//: Whether a linked extension can allocate on the device the bridge already holds.
//:
//: Returns the two status codes and the address, so a caller can tell "the
//: acquire was refused because the framework owns it" from "the allocation
//: failed anyway" without guessing which call produced which number.
py::dict probe() {
  py::dict out;

  const synStatus init = synInitialize();
  out["synInitialize"] = static_cast<int>(init);

  // **And it must not acquire.** A linked extension *can* -- unlike ctypes, where
  // the call returns 20 -- and doing so takes the device away from the bridge:
  // the next `getCurrentHPUStream` then fails with `synStatus=20 [Device already
  // acquired]`, because the bridge's own acquisition is what sets up the stream
  // and the kernel database it needs.
  //
  // The device id is not needed from an acquire. A serving process is pinned to
  // one module, and the bridge's own device is the one its handle names -- the
  // same id `HLS_MODULE_ID` carries.
  const synDeviceId device = static_cast<synDeviceId>(_device_id());
  out["device"] = static_cast<int>(device);

  // 1 MiB, the size ``aot_recipe`` uses for the recipe workspace.
  uint64_t address = 0;
  const synStatus malloc_status =
      synDeviceMalloc(device, 1u << 20, 0, 0, &address);
  out["device_malloc"] = static_cast<int>(malloc_status);
  out["address"] = static_cast<uint64_t>(address);

  if (malloc_status == synSuccess) {
    // synDeviceFree takes a flags argument -- which is how this file found out
    // that the compiler checks these and ctypes does not.
    synDeviceFree(device, address, 0);
  }

  // And the host side, which the recipe's staged buffers need. It takes the
  // device id first, which is easy to drop and produces a bare 26.
  void* host = nullptr;
  const synStatus host_status = synHostMalloc(device, 1u << 20, 0, &host);
  out["host_malloc"] = static_cast<int>(host_status);
  out["host_address"] = reinterpret_cast<uint64_t>(host);
  if (host_status == synSuccess) {
    synHostFree(device, host, 0);
  }

  // Whether the entry point the launch needs is reachable from here at all.
  out["synLaunchExt_present"] = (dlsym(RTLD_DEFAULT, "synLaunchExt") != nullptr);
  out["synLaunchWithExternalEventsExt_present"] =
      (dlsym(RTLD_DEFAULT, "synLaunchWithExternalEventsExt") != nullptr);

  return out;
}

//: The ``synStreamHandle`` for the current device.
//:
//: **This is the piece ctypes could never get.** The stream belongs to the bridge's
//: Synapse instance, and the handle is only meaningful to calls that share that
//: instance -- which, as ``probe`` shows, a linked extension does and a ctypes
//: module does not.
//: Which launch entry point the last `launch` call actually used: 2 = Ext, 1 = synLaunch, 0 = none.
static int g_last_launch_entry = 0;

int last_launch_entry() { return g_last_launch_entry; }

uint64_t current_stream(int64_t device) {
  //: **Always 0, and that is the honest answer on this build.**
  //:
  //: This used to call ``c10::hpu::getCurrentHPUStream`` and return
  //: ``HPUStream::stream()``. Both live in ``libhabana_pytorch_plugin.so``, so both
  //: were load-time dependencies -- and loading the plugin initialises the device,
  //: which makes ``synDeviceMalloc`` return 26 and the driver arena impossible.
  //:
  //: **The value it returned was null anyway.** ``getCurrentHPUStream`` reports a null
  //: stream on this build, and every caller of ``upload`` and ``launch`` passes 0 and
  //: gets ``_stream_for``'s own ``synStreamCreateGeneric`` handle. So returning 0
  //: loses nothing and removes the last torch symbol from this module.
  (void)device;
  return 0;
}

//: Load a serialized recipe and report what the runtime makes of it.
//:
//: **This is the check that the `.recipe` files are loadable at all from a serving
//: process.** Its sections are device memory, and the sections are what the launch
//: binds external tensors to -- so a recipe that deserializes and reports plausible
//: section sizes is a recipe whose interface can be built.
//:
//: ``SECTION_SIZE`` is the only property this needs; ``synSectionProp`` is
//: ``{SECTION_SIZE, SECTION_DATA, IS_CONST}``.
py::dict recipe_info(const std::string& path) {
  py::dict out;
  out["path"] = path;

  synRecipeHandle recipe = nullptr;
  const synStatus loaded = synRecipeDeSerialize(&recipe, path.c_str());
  out["deserialize"] = static_cast<int>(loaded);
  if (loaded != synSuccess || recipe == nullptr) {
    out["sections"] = py::list();
    return out;
  }

  // The counts and sizes the declaration carries, so a caller can tell "the recipe
  // loaded" from "the recipe loaded and says it needs N sections of M bytes".
  //
  // **`synRecipeGetAttribute` is a batch query** -- it takes an array of attributes
  // and a count, not one attribute at a time:
  //
  //   synStatus synRecipeGetAttribute(uint64_t* retVal,
  //                                   const synRecipeAttribute* recipeAttr,
  //                                   const unsigned querySize,
  //                                   const synRecipeHandle recipeHandle);
  //
  // which is the shape `aot_recipe.py` already uses for its seven constants. This
  // was written as a single-attribute call first and the compiler caught it, the
  // same way it caught the two free calls.
  const synRecipeAttribute attributes[] = {
      RECIPE_ATTRIBUTE_WORKSPACE_SIZE,
      RECIPE_ATTRIBUTE_NUM_PERSISTENT_TENSORS,
      RECIPE_ATTRIBUTE_HOST_MEM_SIZE,
      RECIPE_ATTRIBUTE_NUM_EXTERNAL_TENSORS,
      RECIPE_ATTRIBUTE_PERSISTENT_TENSORS_SIZE,
      RECIPE_ATTRIBUTE_CONST_SECTIONS_SIZE,
      RECIPE_ATTRIBUTE_DEVICE_MEMORY_SIZE,
  };
  constexpr unsigned kAttributeCount =
      sizeof(attributes) / sizeof(attributes[0]);
  const char* const names[] = {
      "workspace_size",     "num_persistent_tensors", "host_mem_size",
      "num_external_tensors", "persistent_tensors_size",
      "const_sections_size", "device_memory_size",
  };
  uint64_t values[kAttributeCount] = {0};
  const synStatus attribute_status =
      synRecipeGetAttribute(values, attributes, kAttributeCount, recipe);
  out["attribute_status"] = static_cast<int>(attribute_status);
  for (unsigned i = 0; i < kAttributeCount; ++i) {
    out[names[i]] = py::cast(values[i]);
  }

  // And every section's size, which is what the launch's buffers have to match.
  py::list sections;
  for (synSectionId id = 0; id < 256; ++id) {
    uint64_t size = 0;
    if (synRecipeSectionGetProp(recipe, id, SECTION_SIZE, &size) != synSuccess) {
      break;
    }
    sections.append(py::make_tuple(id, size));
  }
  out["sections"] = sections;
  out["section_count"] = sections.size();
  return out;
}

//: Allocate device memory through Synapse rather than through torch.
//:
//: **This exists to answer one question, and it is not a fallback.** The launch
//: returns `synFailedSectionValidation` (30) against torch-allocated sections whose
//: sizes are provably right, and `aot_recipe`'s point 1 says status 30 means a
//: non-device pointer. A torch `data_ptr()` *is* a device address, so the remaining
//: possibility is that Synapse only recognises sections it allocated itself.
//:
//: Acquiring here is what `aot_recipe` does, and it does not necessarily conflict
//: with the bridge: the earlier `synStatus 20` came from `getCurrentHPUStream`,
//: which asks the *bridge* for *its* stream. `synStreamCreateGeneric` makes a new
//: one and needs no help from the bridge.
//: The bridge's own device id, from its device context.
//:
//: **This is the handle to use, and it is published rather than acquired.**
//: `synDeviceAcquireByDeviceType` returns `synDeviceAlreadyAcquired` in a serving
//: process and hands back an invalid id -- so every `synDeviceMalloc` with it fails.
//: But the bridge has a valid one and exports the accessor:
//:
//:     habana::HPUDeviceContext::syn_device()   ->  synDeviceId
//:
//: which is the missing piece rather than a workaround. `SOLVED_launch.md` records
//: that `synLaunch` *rejects a bridge-allocated arena* and requires a
//: `synDeviceMalloc`'d one -- and the reason malloc kept failing here was that this
//: module was acquiring its own id instead of asking the bridge for the one it holds.
synDeviceId _bridge_device() {
  static synDeviceId cached = 0;
  if (cached != 0) {
    return cached;
  }
  void* symbol = dlsym(RTLD_DEFAULT, "_ZN6habana16HPUDeviceContext10syn_deviceEv");
  if (symbol == nullptr) {
    return static_cast<synDeviceId>(_device_id());
  }
  using SynDeviceFn = synDeviceId (*)();
  cached = reinterpret_cast<SynDeviceFn>(symbol)();
  return cached;
}

uint64_t device_alloc(uint64_t size) {
  synDeviceId device = _bridge_device();
  uint64_t address = 0;
  const synStatus allocated = synDeviceMalloc(device, size, 0, 0, &address);
  if (allocated != synSuccess) {
    throw std::runtime_error("synDeviceMalloc(" + std::to_string(size) +
                             ") failed: synStatus=" +
                             std::to_string(static_cast<int>(allocated)));
  }
  return address;
}

//: The stream a launch runs on. Defined below; declared here because the upload
//: helper needs it and the stream helper is a page further down.
synStreamHandle _stream_for(synDeviceId device);

//: A `synHostMalloc` buffer, which is the only kind `synMemCopyAsync` will read.
//:
//: **Point 2 of `aot_recipe`'s five load-bearing facts:**
//:
//:   *"Every host buffer is a `synHostMalloc` buffer, so the DMA has pinned memory to
//:   read touching it. Without that, `synMemCopyAsync` returns success and moves
//:   nothing, so a read-back holds whatever the buffer already had."*
//:
//: `host_malloc` is one of the calls already measured working from this extension.
uint64_t host_alloc(uint64_t size) {
  void* buffer = nullptr;
  const synStatus allocated = synHostMalloc(
      static_cast<synDeviceId>(_device_id()), size, 0, &buffer);
  if (allocated != synSuccess) {
    throw std::runtime_error("synHostMalloc failed: synStatus=" +
                             std::to_string(static_cast<int>(allocated)));
  }
  return reinterpret_cast<uint64_t>(buffer);
}

//: Copy host bytes into a device section, then wait. `aot_recipe` does both before
//: every launch, and a launch whose inputs were never uploaded validates whatever the
//: section happened to contain.
int64_t upload(int64_t stream_handle, uint64_t host_address, uint64_t device_address,
               uint64_t bytes) {
  const synStreamHandle stream =
      (stream_handle != 0)
          ? reinterpret_cast<synStreamHandle>(stream_handle)
          : _stream_for(static_cast<synDeviceId>(_device_id()));
  const synStatus copied = synMemCopyAsync(
      stream, host_address, bytes, device_address,
      static_cast<synDmaDir>(kHostToDram));
  if (copied != synSuccess) {
    return static_cast<int64_t>(copied);
  }
  return static_cast<int64_t>(synStreamSynchronize(stream));
}

//: The stream a launch runs on, created once per process.
//:
//: **`getCurrentHPUStream` was the wrong answer.** It returns null -- and so does
//: `torch.hpu.current_stream()`'s underlying handle -- because the bridge does not
//: keep a Synapse stream for this. `aot_recipe` creates its own:
//:
//:     synStreamCreateGeneric(ctypes.byref(self._stream), self._device.value, 0)
//:
//: and passes that. Passing 0 is what produced `synInvalidArgument` (1), which is
//: the API saying so.
synStreamHandle _stream_for(synDeviceId device) {
  static std::map<synDeviceId, synStreamHandle> streams;
  auto found = streams.find(device);
  if (found != streams.end()) {
    return found->second;
  }
  synStreamHandle stream = nullptr;
  const synStatus created = synStreamCreateGeneric(&stream, device, 0);
  if (created != synSuccess) {
    throw std::runtime_error("synStreamCreateGeneric failed: synStatus=" +
                             std::to_string(static_cast<int>(created)));
  }
  streams.emplace(device, stream);
  return stream;
}

//: Recipes stay loaded, keyed by path, so a step does not deserialize per launch.
std::map<std::string, synRecipeHandle>& _recipes() {
  static std::map<std::string, synRecipeHandle> cache;
  return cache;
}

//: Launch a deserialized recipe against externally supplied device addresses.
//:
//: **This is the call the seam could not make.** ``aot_recipe`` used
//: ``synLaunchExt`` -- absent from the loaded library -- against sections it
//: allocated with ``synDeviceMalloc`` itself, which cannot succeed because the
//: bridge holds the device. This takes the other arrangement, the one 1Cat's
//: worker names and the one ``synLaunchTensorInfo``'s own documentation describes:
//: *"The tensor ascription will be done via the tensor ID for each tensor in the
//: array"*, with ``pTensorAddress`` supplied by the caller.
//:
//: So the addresses come from Python as torch allocations, ``flags`` is 0 because
//: the ids identify the tensors, and there are no external events.
//:
//: ``pWorkspace`` is a device pointer too, and the vendor's own runner allocates
//: 1 MiB regardless of what the recipe reports -- ``aot_recipe`` records the same
//: constant, measured against a three-tensor add that declared 256 bytes.
int64_t launch(const std::string& path,
               const std::vector<uint64_t>& ids,
               const std::vector<std::string>& names_in,
               const std::vector<uint64_t>& addresses,
               uint64_t workspace_address,
               int64_t stream_handle,
               std::vector<uint64_t> tensor_dims = {},
               uint32_t launch_flags = 0) {
  if (ids.size() != addresses.size() || ids.size() != names_in.size()) {
    throw std::runtime_error("ids, names and addresses must be the same length");
  }

  auto& cache = _recipes();
  auto found = cache.find(path);
  synRecipeHandle recipe = nullptr;
  if (found == cache.end()) {
    const synStatus loaded = synRecipeDeSerialize(&recipe, path.c_str());
    if (loaded != synSuccess || recipe == nullptr) {
      return static_cast<int64_t>(loaded);
    }
    cache.emplace(path, recipe);
  } else {
    recipe = found->second;
  }

  // **Zeroed, and with the name set, mirroring `aot_recipe`'s own call.**
  //
  // Two things it does that the first version here did not, and the difference
  // came back as `synInvalidArgument` (1):
  //
  //   * `tensorSize` is left **zero**. It is a field of the deprecated
  //     `synLaunchTensorInfo` shape and is not what the launch reads when the
  //     tensors are identified by id; filling it with the dims is not merely
  //     redundant, it is wrong.
  //   * `tensorName` is set even though `flags` is 0. `aot_recipe` sets it, and
  //     the header says ascription is by id *unless* `SYN_FLAGS_TENSOR_NAME` --
  //     but a name is what the runtime prints when it rejects a launch, and
  //     leaving it null makes that message useless.
  std::vector<synLaunchTensorInfo> infos(ids.size());
  std::vector<std::string> names(names_in.begin(), names_in.end());
  for (size_t i = 0; i < ids.size(); ++i) {
    auto& info = infos[i];
    info.tensorName = names[i].c_str();
    info.pTensorAddress = addresses[i];
    info.tensorType = static_cast<synTensorType>(0);
    info.tensorId = ids[i];
    // **`tensorSize` filled when the caller gives a shape, zero otherwise.**
    //
    // It was zeroed unconditionally, on the reasoning that it "is not what the
    // launch reads when the tensors are identified by id" -- which was read off the
    // deprecated non-Ext shape and is not true of `synLaunchTensorInfoExt`. For an
    // external tensor the section validation has a size to check against, and zero
    // is what `synFailedSectionValidation` looks like from here.
    std::fill(std::begin(info.tensorSize), std::end(info.tensorSize), 0);
    if (i < tensor_dims.size() && tensor_dims[i] != 0) {
      info.tensorSize[0] = static_cast<TSize>(tensor_dims[i]);
    }
  }

  // A non-null stream is required; `aot_recipe` creates one rather than reusing
  // whatever Synapse thinks the current stream is. A caller may pass one.
  const synStreamHandle stream =
      (stream_handle != 0)
          ? reinterpret_cast<synStreamHandle>(stream_handle)
          : _stream_for(static_cast<synDeviceId>(_device_id()));

  // **The `Ext` form when it can be resolved, and that is the whole ballgame.**
  //
  // `synLaunch` elevates its argument into the Ext form and then calls
  // `allocateRecipeMemory`: it allocates the recipe's memory itself, so the
  // caller's addresses are not the ones the recipe writes to. **The result is
  // `synStatus = 0` and a device buffer full of zeros**, which is exactly what
  // every run of this path reported until now.
  //
  // An earlier version of this file called `synLaunch` and justified it by saying
  // `synLaunchWithExternalEventsExt` was unreachable: "defined in `libSynapse.so`,
  // which Python loads `RTLD_LOCAL`, so an extension with no `DT_NEEDED` on it
  // cannot resolve the symbol at import." **That premise is false once the
  // library is preloaded.** With `LD_PRELOAD=/usr/lib/habanalabs/libSynapse.so`
  // the symbol is on `RTLD_DEFAULT`, which `probe` itself reports:
  //
  //     synLaunchWithExternalEventsExt_present: True
  //
  // so resolving it here costs nothing and is what makes the caller's arena the
  // one the recipe writes to. The `synLaunch` call stays as the fallback for a
  // process that has not preloaded it.
  //
  // `synLaunchTensorInfo` and `synLaunchTensorInfoExt` are byte-for-byte
  // identical -- `name`, address, type, `TSize tensorSize[25]`, id -- so the array
  // built above is passed through unchanged.
  using ExtLaunch = synStatus (*)(synStreamHandle, const synLaunchTensorInfoExt*,
                                  uint32_t, uint64_t, synRecipeHandle,
                                  synEventHandle*, uint32_t, uint32_t);
  static ExtLaunch ext_launch = reinterpret_cast<ExtLaunch>(
      dlsym(RTLD_DEFAULT, "synLaunchWithExternalEventsExt"));

  const uint32_t count = static_cast<uint32_t>(infos.size());
  if (ext_launch != nullptr) {
    g_last_launch_entry = 2;
    return static_cast<int64_t>(ext_launch(
        stream, reinterpret_cast<const synLaunchTensorInfoExt*>(infos.data()),
        count, workspace_address, recipe, nullptr, 0, launch_flags));
  }
  g_last_launch_entry = 1;
  const synStatus launched = synLaunch(stream, infos.data(), count,
                                       workspace_address, recipe, launch_flags);
  return static_cast<int64_t>(launched);
}

//: The deserialized recipe's handle, as an integer.
//:
//: **`synRecipeSectionGetProp` needs it and nothing else exposed one.** The handle
//: lives in this module's cache after `tensors` or `launch` reads a path, and the
//: caller needs it to pull each const section's host copy of the weights out of the
//: recipe and into the arena -- `SECTION_DATA` answers only for const sections, and
//: without that copy the kernels read zeros. Verified by `h` reading back zero:
//: `h` is the embedding, it is a const section, and the recipe holds it.
uint64_t recipe_handle(const std::string& path) {
  auto& cache = _recipes();
  auto found = cache.find(path);
  if (found != cache.end()) {
    return reinterpret_cast<uint64_t>(found->second);
  }
  synRecipeHandle recipe = nullptr;
  if (synRecipeDeSerialize(&recipe, path.c_str()) != synSuccess || recipe == nullptr) {
    return 0;
  }
  cache.emplace(path, recipe);
  return reinterpret_cast<uint64_t>(recipe);
}

//: The recipe's launch tensors: name, id, section, offset and byte size.
//:
//: **This is what lets the arena be allocated before the recipe can be read.**
//: `synDeviceMalloc` only works before the bridge claims the device, and
//: `synRecipeDeSerialize` only works after it -- so the caller allocates a
//: generous arena first, reads the layout here, and places the sections into it.
//: The bytes are computed from the tensor's own `tensorDataType`; an earlier
//: version used a fixed bf16 width and doubled it, which `SOLVED_launch.md`
//: records as a bug that made every bf16 tensor four bytes per element.
py::list tensors(const std::string& path) {
  py::list out;
  auto& cache = _recipes();
  synRecipeHandle recipe = nullptr;
  auto found = cache.find(path);
  if (found == cache.end()) {
    if (synRecipeDeSerialize(&recipe, path.c_str()) != synSuccess || recipe == nullptr) {
      return out;
    }
    cache.emplace(path, recipe);
  } else {
    recipe = found->second;
  }

  uint32_t count = 0;
  if (synTensorRetrieveLaunchAmount(recipe, &count) != synSuccess || count == 0) {
    return out;
  }
  std::vector<uint64_t> ids(count);
  synTensorRetrieveLaunchIds(recipe, ids.data(), count);
  std::vector<synRetrievedLaunchTensorInfoExt> infos(count);
  for (uint32_t i = 0; i < count; ++i) {
    infos[i].tensorId = ids[i];
  }
  if (synTensorRetrieveLaunchInfoByIdExt(recipe, count, infos.data()) != synSuccess) {
    return out;
  }

  for (const auto& info : infos) {
    uint64_t bytes = _element_bytes(info.tensorDataType);
    if (bytes == 0) {
      continue;
    }
    for (uint32_t d = 0; d < info.tensorDims && d < kHabanaDimMax; ++d) {
      bytes *= info.tensorMaxSize[d];
    }
    out.append(py::make_tuple(
        std::string(info.tensorName), static_cast<uint64_t>(info.tensorId),
        static_cast<uint32_t>(info.tensorSectionId),
        static_cast<uint64_t>(info.tensorOffsetInSection), bytes,
        static_cast<int>(info.tensorDataType)));
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "AOT recipe launch primitives for Gaudi DeepSeek-V4.1";
  m.def("probe", &probe,
        "Report whether a linked extension can allocate on the bridge's device");
  m.def("host_alloc", &host_alloc, "A synHostMalloc buffer", py::arg("size"));
  m.def("upload", &upload, "Copy host memory into a device section and wait",
        py::arg("stream_handle"), py::arg("host_address"),
        py::arg("device_address"), py::arg("bytes"));
  m.def("device_alloc", &device_alloc,
        "Allocate device memory through Synapse, for comparison with torch",
        py::arg("size"));
  m.def("launch_dims", &launch,
        "launch with an explicit per-tensor size for the external tensors",
        py::arg("path"), py::arg("ids"), py::arg("names"), py::arg("addresses"),
        py::arg("workspace_address"), py::arg("stream_handle"), py::arg("tensor_dims"),
        py::arg("launch_flags") = 0);
  m.def("launch", &launch,
        "Launch a deserialized recipe against caller-supplied device addresses",
        py::arg("path"), py::arg("ids"), py::arg("names"), py::arg("addresses"),
        py::arg("workspace_address"), py::arg("stream_handle") = 0,
        py::arg("tensor_dims") = std::vector<uint64_t>{}, py::arg("launch_flags") = 0);
  m.def("tensors", &tensors,
        "The recipe's launch tensors: (name, id, section, offset, bytes, dtype)",
        py::arg("path"));
  m.def("last_launch_entry", &last_launch_entry,
        "2 if the last launch used the Ext entry point, 1 if synLaunch, 0 if neither");
  m.def("recipe_handle", &recipe_handle,
        "The deserialized recipe handle, for synRecipeSectionGetProp",
        py::arg("path"));
  m.def("recipe_info", &recipe_info,
        "Deserialize a recipe and report its sections and declared sizes",
        py::arg("path"));
  // **The default device index is -1, not 0.** ``getCurrentHPUStream`` is declared
  // ``DeviceIndex device_index = -1``, and -1 is the sentinel for "whatever the
  // current device is"; passing 0 explicitly asks for device 0 by index, which need
  // not be the same thing in a process the bridge has pinned. That distinction is
  // the first thing to try for the null handle.
  m.def("current_stream", &current_stream,
        "The synStreamHandle for the current device, from the bridge",
        py::arg("device") = -1);
}
