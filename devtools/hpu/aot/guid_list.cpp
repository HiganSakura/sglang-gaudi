// Ask the installed kernel database what GUIDs it actually publishes.
#include <tpc_kernel_lib_interface.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "/usr/lib/habanalabs/libtpc_kernels.so";
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) { std::printf("dlopen failed: %s\n", dlerror()); return 1; }

  auto get_guids = (tpc_lib_api::pfnGetKernelGuids)dlsym(
      lib, KERNEL_GUIDS_ENTRY_POINT_NAME);
  if (!get_guids) { std::printf("no GetKernelGuids: %s\n", dlerror()); return 1; }

  std::printf("sizeof(GuidInfo)=%zu\n", sizeof(tpc_lib_api::GuidInfo));
  const tpc_lib_api::DeviceId devices[] = {
      tpc_lib_api::DEVICE_ID_GAUDI, tpc_lib_api::DEVICE_ID_GAUDI2};
  const char *names[] = {"GAUDI", "GAUDI2"};

  const char *wanted = argc > 2 ? argv[2] : "add_f32";
  for (int d = 0; d < 2; ++d) {
    uint32_t count = 0;
    tpc_lib_api::GlueCodeReturn rc = get_guids(devices[d], &count, nullptr);
    std::printf("\n%s: rc=%d count=%u\n", names[d], (int)rc, count);
    if (!count || count > 200000) continue;
    std::vector<tpc_lib_api::GuidInfo> guids(count);
    rc = get_guids(devices[d], &count, guids.data());
    std::printf("  fetched rc=%d\n", (int)rc);
    int hits = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (std::strcmp(guids[i].name, wanted) == 0) {
        std::printf("  MATCH %s at %u\n", guids[i].name, i);
        ++hits;
      }
    }
    std::printf("  exact matches for \"%s\": %d\n", wanted, hits);
    for (uint32_t i = 0; i < count && i < 8; ++i)
      std::printf("    e.g. %s\n", guids[i].name);
  }
  return 0;
}
