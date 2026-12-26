#!/usr/bin/env bash
# Build the native MoE engine (rust/sglang-hpu-moe) and place its Python module where the source tree imports it:
# python/sglang/srt/hardware_backend/hpu/_native_moe.so.  Gaudi host only: it links Habana's Synapse.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CRATE="$REPO/rust/sglang-hpu-moe"
PYTHON=${DSV41_PYTHON:-/opt/habana-venv/bin/python}
PYO3_PYTHON="$PYTHON" cargo build --release --locked --features python --manifest-path "$CRATE/Cargo.toml"
# A rename, not an overwrite: a running server has the old library mapped.
DEST="$REPO/python/sglang/srt/hardware_backend/hpu/_native_moe.so"
cp "$CRATE/target/release/libsglang_hpu_moe.so" "$DEST.new"
mv -f "$DEST.new" "$DEST"
PYTHONPATH="$REPO/python" "$PYTHON" -c "from sglang.srt.hardware_backend.hpu._native_moe import ExpertLane; print('built', ExpertLane)"
