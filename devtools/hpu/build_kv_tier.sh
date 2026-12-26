#!/usr/bin/env bash
# Build the disk tier of the hierarchical KV cache (rust/sglang-hpu-kv-tier) and place its Python module where the
# source tree imports it: python/sglang/srt/hardware_backend/hpu/_kv_tier.so. Runs its unit test first; the test and
# the tier use O_DIRECT, so KV_TIER_TEST_DIR must be on a real file system (default /data/qwen38/scratch).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CRATE="$REPO/rust/sglang-hpu-kv-tier"
PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$CRATE/target}
cargo test --release --manifest-path "$CRATE/Cargo.toml"
PYO3_PYTHON="$PYTHON" cargo build --release --features python --manifest-path "$CRATE/Cargo.toml"
# A rename, not an overwrite: a running server has the old library mapped.
DEST="$REPO/python/sglang/srt/hardware_backend/hpu/_kv_tier.so"
cp "$CARGO_TARGET_DIR/release/libsglang_hpu_kv_tier.so" "$DEST.new"
mv -f "$DEST.new" "$DEST"
PYTHONPATH="$REPO/python" "$PYTHON" -c "from sglang.srt.hardware_backend.hpu._kv_tier import KvTierStore; print('built', KvTierStore)"
