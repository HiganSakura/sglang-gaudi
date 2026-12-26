#!/bin/bash
# Make this tree's native DeepSeek-V4.1 extension loadable under EITHER Habana
# frontend, by removing a link-time dependency on one frontend's plugin.
#
# The problem, measured (STEP_LATENCY_NOTES.md 6.37):
#
#   habana_frameworks/torch/__init__.py:56
#     lib_to_load = "libhabana_pytorch{}_plugin{}.so".format(
#         "" if is_lazy() else "2", ...)
#
# so the bridge loads libhabana_pytorch_plugin.so under the lazy frontend and
# libhabana_pytorch2_plugin.so under the eager one.  The extension pins the
# eager one:
#
#   readelf -d hpu_dsv4_sparse_attn_pt2*.so
#     (NEEDED)  libhabana_pytorch2_plugin.so
#     (NEEDED)  libhabana_pytorch_backend.so
#     ... and no RUNPATH / RPATH
#
# Under the lazy frontend that soname is simply not in the process, so
# torch.ops.load_library fails with
#
#   OSError: libhabana_pytorch2_plugin.so: cannot open shared object file
#
# and loading the plugin by hand to satisfy it aborts the process instead:
#
#   hpu::habana_d2d_memcpy_other is already registered!
#
# because both frontend plugins register that kernel.  (That abort is the one
# 6.22 recorded and worked around with a second runtime tree; the cause is this
# collision, not the runtime.)
#
# The DT_NEEDED entry is superfluous.  The symbols the extension calls come
# from libhabana_pytorch_backend.so, libc10, libtorch_cpu and whichever plugin
# the process already loaded; removing the entry lets it load under the lazy
# frontend.  Measured: ``NODEP: LOADED``.
#
# Usage:
#
#   devtools/hpu/native_frontend_fix.sh              # make a patched copy
#   devtools/hpu/native_frontend_fix.sh --apply      # patch the artifact in place
#   devtools/hpu/native_frontend_fix.sh --check      # report, change nothing
#
# The default writes a *copy* and prints the environment variable that selects
# it, so the installed artifact is never mutated without being asked.  --apply
# keeps a one-time .orig backup.
#
# NOTE: loading is not working.  This makes the extension loadable under the
# lazy frontend; whether a tp2-built operator that lowers its own Synapse graph
# behaves correctly when the lazy frontend dispatches it is a separate question
# and is untested.
set -u

_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_DEFAULT_DIR="$_REPO_ROOT/python/sglang/srt/hardware_backend/hpu/dsv4/lib"
_KERNELS_LIBRARY="libdeepseek_v4_gaudi2_kernels.so"
_EAGER_PLUGIN="libhabana_pytorch2_plugin.so"

mode="${1:-copy}"

# Same discovery order as hpu/native.py: explicit file, then a directory, then
# the package's own lib dir.
find_extension() {
  if [ -n "${SGLANG_HPU_DSV4_NATIVE_LIBRARY:-}" ]; then
    [ -f "$SGLANG_HPU_DSV4_NATIVE_LIBRARY" ] && printf '%s\n' "$SGLANG_HPU_DSV4_NATIVE_LIBRARY"
    return
  fi
  local dir
  for dir in "${SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR:-}" "$_DEFAULT_DIR"; do
    [ -n "$dir" ] || continue
    # Sorted, so the choice is at least deterministic when several match.
    local found
    found=$(ls -1 "$dir"/hpu_dsv4_sparse_attn_pt2*.so 2>/dev/null | sort | head -1)
    [ -n "$found" ] && { printf '%s\n' "$found"; return; }
  done
}

extension="$(find_extension)"
if [ -z "$extension" ]; then
  echo "no hpu_dsv4_sparse_attn_pt2*.so found." >&2
  echo "Set SGLANG_HPU_DSV4_NATIVE_LIBRARY or SGLANG_HPU_DSV4_NATIVE_LIBRARY_DIR." >&2
  exit 2
fi
echo "extension: $extension"

needs=$(readelf -d "$extension" 2>/dev/null | grep -c "NEEDED.*$_EAGER_PLUGIN" || true)
if [ "${needs:-0}" = "0" ]; then
  echo "already frontend-agnostic: no DT_NEEDED on $_EAGER_PLUGIN"
  exit 0
fi
echo "found: DT_NEEDED $_EAGER_PLUGIN (the eager-flavour plugin)"

if [ "$mode" = "--check" ]; then
  echo "would remove that entry; run without --check to make a patched copy"
  exit 0
fi

command -v patchelf >/dev/null || { echo "patchelf is required" >&2; exit 2; }

if [ "$mode" = "--apply" ]; then
  if [ ! -f "$extension.orig" ]; then
    cp -p "$extension" "$extension.orig"
    echo "backed up the original to $extension.orig"
  fi
  target="$extension"
  cp -p "$extension.orig" "$target"
else
  # Beside the original, so hpu/native.py still finds the kernel database in
  # the extension's own directory.  Selection is by explicit path precisely
  # because the glob would otherwise be ambiguous - and a sorted glob prefers
  # the original ('.' sorts before '_'), so nothing changes unless asked.
  target="$(dirname "$extension")/hpu_dsv4_sparse_attn_pt2_lazy.so"
  cp -p "$extension" "$target"
fi

patchelf --remove-needed "$_EAGER_PLUGIN" "$target"
echo "patched: $target"
readelf -d "$target" | grep -E "NEEDED.*habana" | sed 's/^/  /'

if [ "$mode" != "--apply" ]; then
  echo
  echo "select it with:"
  echo "  export SGLANG_HPU_DSV4_NATIVE_LIBRARY=$target"
fi

if [ -f "$(dirname "$target")/$_KERNELS_LIBRARY" ]; then
  echo "kernel database present beside it: $_KERNELS_LIBRARY"
else
  echo "NOTE: $_KERNELS_LIBRARY is not beside $target;"
  echo "      the loader will not set GC_KERNEL_PATH from here. Set it explicitly."
fi
