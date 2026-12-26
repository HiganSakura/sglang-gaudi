#!/bin/bash
# Compile a Qwen3.8 serving profile's hot path ahead of time, with no card (rust/sglang-hpu-moe src/bin/qwen_aot.rs):
#
#   devtools/hpu/qwen38_aot.sh --profile qwen38-27b-dp8-aot     # writes $QWEN38_AOT_DIR
#
# The recipes bind the KV and GDN pools at the profile's pinned sizes (QWEN38_MAX_TOTAL_TOKENS,
# QWEN38_MAX_MAMBA_CACHE), so a profile and its recipes change together. Builds the compiler with cargo: run it on the
# Gaudi host.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${QWEN38_REPO:-$(cd "$HERE/../.." && pwd)}
PROFILE=""
JOBS=48
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
PROFILE_FILE=""
for candidate in "$PROFILE" "$PROFILE.env" "$HERE/profiles/$PROFILE" "$HERE/profiles/$PROFILE.env"; do
  if [ -n "$PROFILE" ] && [ -f "$candidate" ]; then PROFILE_FILE="$candidate"; break; fi
done
[ -n "$PROFILE_FILE" ] || { echo "no such profile: $PROFILE" >&2; exit 2; }
set -a
# shellcheck disable=SC1090
. "$PROFILE_FILE"
set +a
for var in QWEN38_AOT_DIR QWEN38_MAX_TOTAL_TOKENS QWEN38_MAX_MAMBA_CACHE QWEN38_AOT_BATCHES QWEN38_CONTEXT_LENGTH \
           QWEN38_CHUNKED_PREFILL QWEN38_AOT_MAX_DECODE_KEYS; do
  [ -n "${!var:-}" ] || { echo "$PROFILE_FILE sets no $var" >&2; exit 2; }
done
PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
# The server's own bucket rule (paged_backend._bucket): every KV length a context can reach; prefixes likewise, and
# 0 for a first chunk. Chunks: powers of two from one GDN chunk (64 tokens) to the chunked-prefill size.
KV_LENS=$(PYTHONPATH="$REPO/python" "$PYTHON" -c "
from sglang.srt.hardware_backend.hpu.attention.paged_backend import bucket_lengths
print(','.join(map(str, bucket_lengths($QWEN38_CONTEXT_LENGTH))))")
PREFILL_TOKENS=$(PYTHONPATH="$REPO/python" "$PYTHON" -c "
print(','.join(str(64 << i) for i in range(16) if 64 << i <= $QWEN38_CHUNKED_PREFILL))")
echo "KV lengths: $KV_LENS"
echo "prefill chunks: $PREFILL_TOKENS"

# Speculative decoding: a layer's verify buffers hold a row per request of the largest verify batch.
VERIFY=""
if [ -n "${QWEN38_AOT_VERIFY_BATCHES:-}" ]; then
  SPEC_SLOTS=$(tr , '\n' <<< "$QWEN38_AOT_VERIFY_BATCHES" | sort -n | tail -1)
  VERIFY="--verify-batches $QWEN38_AOT_VERIFY_BATCHES --verify-steps $QWEN38_AOT_VERIFY_STEPS --spec-slots $SPEC_SLOTS"
fi

# The KV buffers' type follows the server's --kv-cache-dtype (BF16 without one).
KV_DTYPE=bf16
case " ${QWEN38_EXTRA_ARGS:-} " in
  *" --kv-cache-dtype fp8_e4m3 "*) KV_DTYPE=fp8 ;;
  *" --kv-cache-dtype "*) echo "qwen38_aot.sh compiles BF16 or fp8_e4m3 KV only" >&2; exit 2 ;;
esac

CRATE="$REPO/rust/sglang-hpu-moe"
# CARGO_TARGET_DIR keeps this build apart from other builds of the crate.
TARGET=${CARGO_TARGET_DIR:-$CRATE/target}
(cd "$CRATE" && cargo build --release --offline --bin qwen_aot)
mkdir -p "$QWEN38_AOT_DIR"
# Page size 1: a KV buffer holds the pool's tokens plus the reserved row 0; the GDN pools hold one slot more than
# max_mamba_cache_size (memory_pool.py).
HABANA_VISIBLE_MODULES=none \
LD_LIBRARY_PATH="$QWEN38_SYNAPSE_LIB:${LD_LIBRARY_PATH:-}" \
GC_KERNEL_PATH="$QWEN38_NATIVE_DIR/libflashinfer_gaudi_kernels.so" \
  "$TARGET/release/qwen_aot" "$QWEN38_MODEL/config.json" "$QWEN38_AOT_DIR" \
    --batches "$QWEN38_AOT_BATCHES" --kv-lens "$KV_LENS" --max-decode-keys "$QWEN38_AOT_MAX_DECODE_KEYS" \
    --prefill-tokens "$PREFILL_TOKENS" --prefill-prefixes "0,$KV_LENS" \
    --kv-rows $((QWEN38_MAX_TOTAL_TOKENS + 1)) --kv-dtype "$KV_DTYPE" --slots $((QWEN38_MAX_MAMBA_CACHE + 1)) \
    --max-positions "${QWEN38_AOT_MAX_POSITIONS:-262144}" --jobs "$JOBS" $VERIFY
