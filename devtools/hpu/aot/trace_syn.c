// Log every Synapse entry point a program calls, then forward to the real one.
//
// Built to answer a single question: `json_tests recipe` runs our recipe, our
// own loader cannot, and the public headers do not describe the step in
// between. Interposing on libSynapse.so shows the calls rather than leaving
// them to inference.
//
//   gcc -shared -fPIC -O1 -o trace_syn.so trace_syn.c \
//       -I/usr/include/habanalabs -ldl
//   GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so \
//     LD_PRELOAD=$PWD/trace_syn.so json_tests recipe \
//     --recipe-file <recipe> --device-type gaudi2
//
// Writes to stderr, and to $TRACE_SYN_LOG if that is set.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <synapse_api.h>
#include <synapse_common_types.hpp>

namespace {

FILE *log_stream() {
  static FILE *stream = nullptr;
  if (stream == nullptr) {
    const char *path = getenv("TRACE_SYN_LOG");
    stream = path ? fopen(path, "w") : stderr;
    if (stream == nullptr) {
      stream = stderr;
    }
  }
  return stream;
}

void note(const char *format, ...) {
  va_list args;
  va_start(args, format);
  vfprintf(log_stream(), format, args);
  va_end(args);
  fputc('\n', log_stream());
  fflush(log_stream());
}

// dlsym(RTLD_NEXT, ...) for the same symbol, cached per call site.
template <typename T> T real(const char *name) {
  return reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
}

} // namespace

extern "C" {

synStatus synLaunch(const synStreamHandle stream, const synLaunchTensorInfo *tensors,
                    const uint32_t count, uint64_t workspace,
                    const synRecipeHandle recipe, uint32_t flags) {
  note("synLaunch(stream=%p, tensors=%p, count=%u, workspace=%llu, recipe=%p, "
       "flags=0x%x)",
       (void *)stream, (const void *)tensors, count,
       (unsigned long long)workspace, (void *)recipe, flags);
  for (uint32_t i = 0; i < count; ++i) {
    note("    tensor[%u] name=%s addr=0x%llx type=%d id=%llu", i,
         tensors[i].tensorName ? tensors[i].tensorName : "(null)",
         (unsigned long long)tensors[i].pTensorAddress, (int)tensors[i].tensorType,
         (unsigned long long)tensors[i].tensorId);
  }
  static auto fn = real<decltype(&synLaunch)>("synLaunch");
  return fn(stream, tensors, count, workspace, recipe, flags);
}

synStatus synHostMap(synDeviceId device, uint64_t size, const void *buffer) {
  note("synHostMap(device=%u, size=%llu, buffer=%p)", device,
       (unsigned long long)size, buffer);
  static auto fn = real<decltype(&synHostMap)>("synHostMap");
  return fn(device, size, buffer);
}

synStatus synHostUnmap(synDeviceId device, const void *buffer) {
  note("synHostUnmap(device=%u, buffer=%p)", device, buffer);
  static auto fn = real<decltype(&synHostUnmap)>("synHostUnmap");
  return fn(device, buffer);
}

synStatus synDeviceMalloc(synDeviceId device, uint64_t size, uint64_t addr,
                          uint32_t flags, uint64_t *buffer) {
  static auto fn = real<decltype(&synDeviceMalloc)>("synDeviceMalloc");
  const synStatus status = fn(device, size, addr, flags, buffer);
  note("synDeviceMalloc(device=%u, size=%llu, flags=0x%x) -> %d, addr=0x%llx",
       device, (unsigned long long)size, flags, (int)status,
       buffer ? (unsigned long long)*buffer : 0ULL);
  return status;
}

synStatus synDeviceFree(synDeviceId device, uint64_t buffer, uint32_t flags) {
  note("synDeviceFree(device=%u, buffer=0x%llx)", device,
       (unsigned long long)buffer);
  static auto fn = real<decltype(&synDeviceFree)>("synDeviceFree");
  return fn(device, buffer, flags);
}

synStatus synMemCopyAsync(synStreamHandle stream, uint64_t src, uint64_t size,
                          uint64_t dst, synDmaDir direction) {
  note("synMemCopyAsync(src=0x%llx, size=%llu, dst=0x%llx, dir=%d)",
       (unsigned long long)src, (unsigned long long)size,
       (unsigned long long)dst, (int)direction);
  static auto fn = real<decltype(&synMemCopyAsync)>("synMemCopyAsync");
  return fn(stream, src, size, dst, direction);
}

synStatus synSectionCreate(synSectionHandle *section, uint64_t descriptor,
                           synGraphHandle graph) {
  static auto fn = real<decltype(&synSectionCreate)>("synSectionCreate");
  const synStatus status = fn(section, descriptor, graph);
  note("synSectionCreate(descriptor=%llu) -> %d, handle=%p",
       (unsigned long long)descriptor, (int)status, section ? (void *)*section : nullptr);
  return status;
}

synStatus synSectionSetPersistent(synSectionHandle section, bool persistent) {
  note("synSectionSetPersistent(handle=%p, %d)", (void *)section, (int)persistent);
  static auto fn = real<decltype(&synSectionSetPersistent)>("synSectionSetPersistent");
  return fn(section, persistent);
}

synStatus synTensorAssignToSection(synTensor tensor, synSectionHandle section,
                                   uint64_t offset) {
  note("synTensorAssignToSection(tensor=%p, section=%p, offset=%llu)",
       (void *)tensor, (void *)section, (unsigned long long)offset);
  static auto fn =
      real<decltype(&synTensorAssignToSection)>("synTensorAssignToSection");
  return fn(tensor, section, offset);
}

synStatus synTensorSetHostPtr(synTensor tensor, void *host, uint64_t size,
                              synDataType type, bool copy) {
  note("synTensorSetHostPtr(tensor=%p, host=%p, size=%llu, type=%d, copy=%d)",
       (void *)tensor, host, (unsigned long long)size, (int)type, (int)copy);
  static auto fn = real<decltype(&synTensorSetHostPtr)>("synTensorSetHostPtr");
  return fn(tensor, host, size, type, copy);
}

synStatus synRecipeDeSerialize(synRecipeHandle *recipe, const char *file) {
  static auto fn = real<decltype(&synRecipeDeSerialize)>("synRecipeDeSerialize");
  const synStatus status = fn(recipe, file);
  note("synRecipeDeSerialize(%s) -> %d, handle=%p", file ? file : "(null)",
       (int)status, recipe ? (void *)*recipe : nullptr);
  return status;
}

synStatus synRecipeGetAttribute(uint64_t *value, const synRecipeAttribute *attribute,
                                unsigned size, synRecipeHandle recipe) {
  static auto fn =
      real<decltype(&synRecipeGetAttribute)>("synRecipeGetAttribute");
  const synStatus status = fn(value, attribute, size, recipe);
  note("synRecipeGetAttribute(size=%u) -> %d, value=%llu", size, (int)status,
       value ? (unsigned long long)*value : 0ULL);
  return status;
}

synStatus synTensorRetrieveLaunchAmount(synRecipeHandle recipe, uint32_t *amount) {
  static auto fn = real<decltype(&synTensorRetrieveLaunchAmount)>(
      "synTensorRetrieveLaunchAmount");
  const synStatus status = fn(recipe, amount);
  note("synTensorRetrieveLaunchAmount -> %d, amount=%u", (int)status,
       amount ? *amount : 0U);
  return status;
}

} // extern "C"
