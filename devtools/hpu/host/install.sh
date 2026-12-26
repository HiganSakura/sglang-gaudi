#!/bin/bash
# Install the host-side configuration this deployment needs.
#
# This is separate from devtools/hpu/venv_patches, which edits packages inside
# the venv. What is here is systemd configuration for the *vLLM* services that
# were serving this host before SGLang; SGLang does not need it, because its
# loader sets GC_KERNEL_PATH itself before the Habana bridge is imported (see
# native.configure_kernel_database) and devtools/hpu/serve.sh launches through
# the launcher that guarantees the ordering.
#
# Kept because it is a change that was made by hand and would otherwise be lost
# with the host: if the vLLM units are ever started again, they need it.
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNITS="${UNITS:-vllm-1 vllm-2}"

for unit in $UNITS; do
  target="/etc/systemd/system/${unit}.service.d"
  if [ ! -d "/etc/systemd/system/${unit}.service" ] && [ ! -d "$target" ]; then
    echo "skip $unit: no such unit" >&2
    continue
  fi
  sudo install -d "$target"
  sudo install -m 0644 "$HERE/vllm-gc-kernel-path.conf" \
    "$target/10-gc-kernel-path.conf"
  echo "installed $target/10-gc-kernel-path.conf"
done

sudo systemctl daemon-reload
echo "reloaded systemd"
