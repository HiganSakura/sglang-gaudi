// The PyTorch bridge's ordering hooks (3rdparty/gaudi-pytorch-bridge backend/synapse_helpers/graph.cpp), called for
// the AOT runtime: they report failures by throwing, and a C++ exception unwinding into Rust aborts the process, so
// this catches it and hands back its message.

#include <dlfcn.h>

#include <exception>
#include <stdexcept>
#include <string>

namespace {

using Join = void (*)();
using FenceInto = int (*)(void*);
using FenceFrom = void (*)(void*);

void* hook(const char* name) {
  // RTLD_NOLOAD: only the bridge the process already loaded (through torch).
  static void* bridge = dlopen("libhabana_pytorch_backend.so", RTLD_NOW | RTLD_NOLOAD);
  return bridge ? dlsym(bridge, name) : nullptr;
}

thread_local std::string last_error;

}  // namespace

// Phase 0: join the bridge's eager pipeline and fence its streams into `stream` (before a launch); phase 1: fence
// `stream` into the bridge's compute stream (after). Returns nullptr, or the failure's message.
extern "C" const char* sglang_aot_order(void* stream, int phase) {
  try {
    if (phase == 0) {
      auto join = reinterpret_cast<Join>(hook("hpu_join_pipeline"));
      auto fence_into = reinterpret_cast<FenceInto>(hook("hpu_fence_into"));
      if (!join || !fence_into) {
        throw std::runtime_error("the bridge's ordering hooks are not loaded (import habana_frameworks.torch first)");
      }
      join();
      // Returns whether `stream` is the bridge's current compute stream; its other streams are fenced either way.
      fence_into(stream);
    } else {
      auto fence_from = reinterpret_cast<FenceFrom>(hook("hpu_fence_from"));
      if (!fence_from) {
        throw std::runtime_error("the bridge's ordering hooks are not loaded");
      }
      fence_from(stream);
    }
    return nullptr;
  } catch (const std::exception& error) {
    last_error = error.what();
  } catch (...) {
    last_error = "a non-standard C++ exception";
  }
  return last_error.c_str();
}
