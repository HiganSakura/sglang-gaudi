#!/usr/bin/env bash
# Swap in the bridge libraries built from 3rdparty/gaudi-pytorch-bridge, reversibly.
#
#   install   - back up (once) and install the build's libraries
#   restore   - put the vendor libraries back
#   status    - report which ones are in place
#
# The loader has no env override: habana_frameworks/torch/__init__.py:56 builds
# the filename from is_lazy()/is_torch_fork() and CDLLs it out of the package's
# own lib dir. So the files have to be swapped, and the vendor copies are kept
# under /data/bridge-stage so the swap is always reversible.
#
# TWO libraries, not one. libhabana_pytorch_plugin.so declares
# RUNPATH=$ORIGIN and NEEDED libhabana_pytorch_backend.so, so the backend is
# resolved out of the same directory. Anything built from backend/ -- which is
# where HPUGraph.cpp lives -- has no effect unless the backend is swapped too.
# Swapping only the plugin is a silent no-op for those changes, and it is the
# mistake this script exists to stop repeating.
set -euo pipefail

LIB=/opt/habana-venv/lib/python3.12/site-packages/habana_frameworks/torch/lib
# Built from the vendored source (3rdparty/gaudi-pytorch-bridge) by devtools/hpu/build_bridge.sh.
BUILD=/data/bridge-vendored-build
STAGE=/data/bridge-stage

# name -> known-good vendor md5. The plugin's matches the pip RECORD sha256
# (STEP_LATENCY_NOTES.md 6.323); the backend's is recorded on first backup.
LIBS=(libhabana_pytorch_plugin.so libhabana_pytorch_backend.so)

backup_once() {
  local name=$1
  if [ ! -f "$STAGE/$name.vendor" ]; then
    mkdir -p "$STAGE"
    cp -p "$LIB/$name" "$STAGE/$name.vendor"
    md5sum "$STAGE/$name.vendor" | cut -d' ' -f1 > "$STAGE/$name.vendor.md5"
    echo "backed up vendor $name  $(cat "$STAGE/$name.vendor.md5")"
  fi
}

case "${1:-status}" in
  install)
    for name in "${LIBS[@]}"; do
      test -f "$BUILD/$name" || { echo "no built $name under $BUILD"; exit 1; }
      backup_once "$name"
      # rm first: the installed file has other hard links, and cp would rewrite
      # them all. Removing breaks this name off the link set, leaving the rest.
      rm -f "$LIB/$name"
      cp -p "$BUILD/$name" "$LIB/$name"
      echo "installed built $name  $(md5sum "$LIB/$name" | cut -d' ' -f1)"
    done
    ;;
  restore)
    for name in "${LIBS[@]}"; do
      test -f "$STAGE/$name.vendor" || { echo "no vendor backup for $name"; exit 1; }
      rm -f "$LIB/$name"
      cp -p "$STAGE/$name.vendor" "$LIB/$name"
      got=$(md5sum "$LIB/$name" | cut -d' ' -f1)
      want=$(cat "$STAGE/$name.vendor.md5")
      test "$got" = "$want" || { echo "RESTORE MISMATCH $name: $got != $want"; exit 1; }
      echo "restored vendor $name  $got"
    done
    ;;
  status)
    for name in "${LIBS[@]}"; do
      got=$(md5sum "$LIB/$name" | cut -d' ' -f1)
      if [ -f "$STAGE/$name.vendor.md5" ] && [ "$got" = "$(cat "$STAGE/$name.vendor.md5")" ]; then
        echo "VENDOR  $name  $got"
      else
        echo "BUILT   $name  $got"
      fi
    done
    ;;
  *) echo "usage: $0 {install|restore|status}"; exit 2 ;;
esac
