#!/bin/bash
# Compile a Qwen4 serving profile's prefill ahead of time, with no card (rust/sglang-hpu-moe src/bin/qwen4_aot.rs):
#
#   devtools/hpu/qwen4_aot.sh --profile qwen4-35b-a3b-abliterated-fp8-card     # writes $SGLANG_HPU_QWEN4_AOT_DIR
#
# The recipes bind the KV, indexer and GDN pools at the profile's sizes (QWEN38_MAX_TOTAL_TOKENS, QWEN38_MAX_MAMBA_CACHE,
# QWEN38_MAX_RUNNING, QWEN38_CONTEXT_LENGTH) and carry the identity of the checkpoint config, the kernel library
# (QWEN38_NATIVE_DIR) and Synapse: a profile and its recipes change together. Builds the compiler with cargo: run it on
# the Gaudi host.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${QWEN38_REPO:-$(cd "$HERE/../.." && pwd)}
PROFILE=""
JOBS=32
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
for var in SGLANG_HPU_QWEN4_AOT_DIR QWEN38_MAX_TOTAL_TOKENS QWEN38_MAX_MAMBA_CACHE QWEN38_MAX_RUNNING QWEN38_CONTEXT_LENGTH \
           QWEN38_CHUNKED_PREFILL QWEN38_NATIVE_DIR QWEN38_MODEL QWEN38_SYNAPSE_LIB; do
  [ -n "${!var:-}" ] || { echo "$PROFILE_FILE sets no $var" >&2; exit 2; }
done
# The pools' sizes as the server allocates them: KV rows = the pool's tokens plus one 64-token page; the GDN pools a
# slot more than max_mamba_cache_size; the indexer's pending ring `ratio` rows a request slot (max_running_requests
# + 1) and its compressed keys one row a `ratio` KV rows.
PAGE=64
RATIO=4
KV_ROWS=$((QWEN38_MAX_TOTAL_TOKENS + PAGE))
RING_ROWS=$(((QWEN38_MAX_RUNNING + 1) * RATIO))
COMPRESSED_ROWS=$(((KV_ROWS + RATIO - 1) / RATIO))
# Chunk buckets: every 64 tokens to 256, every 128 to 512, every 256 to 2048, every 512 to 4096, every 1024 past it,
# up to the chunked-prefill size.
TOKENS=$(python3 -c "
c = $QWEN38_CHUNKED_PREFILL
b = [t for t in range(64, 257, 64)] + list(range(384, 513, 128)) + list(range(768, 2049, 256))
b += list(range(2560, 4097, 512)) + list(range(5120, c + 1, 1024))
print(','.join(str(t) for t in sorted(set(t for t in b if t <= c) | {c})))")
# Key buckets: causal 2048, dense with a selection to 16384, gathered past it in powers of two to the context.
KEYS=$(python3 -c "
k, ctx = [2048, 4096, 8192, 16384], $QWEN38_CONTEXT_LENGTH
while k[-1] < ctx: k.append(k[-1] * 2)
print(','.join(str(x) for x in k))")
# The request table (req_to_token) is the context wide plus 4 columns (ReqToTokenPool).
# Decode: every batch size to max_running_requests; the request table at 32K, 256K (qsa_backend.DECODE_WIDTHS), 512K
# and the context, those within the context. The AOT decode takes the narrowest compiled table holding the longest
# request; a QSA decode layer reads the whole table width (375K tokens: 0.63 ms a layer at 1M, 0.56 at 512K).
BATCHES=$(seq -s, 1 "$QWEN38_MAX_RUNNING")
WIDTHS=$(python3 -c "
ctx = $QWEN38_CONTEXT_LENGTH
print(','.join(str(w) for w in sorted({w for w in (32768, 262144, 524288) if w < ctx} | {ctx})))")
KV_DTYPE=bf16
case " ${QWEN38_EXTRA_ARGS:-} " in
  *" --kv-cache-dtype fp8_e4m3 "*) KV_DTYPE=fp8 ;;
  *" --kv-cache-dtype "*) echo "qwen4_aot.sh compiles BF16 or fp8_e4m3 KV only" >&2; exit 2 ;;
esac
echo "chunks: $TOKENS"
echo "keys: $KEYS"
echo "decode batches: $BATCHES, widths: $WIDTHS"
echo "KV rows $KV_ROWS ($KV_DTYPE), GDN slots $((QWEN38_MAX_MAMBA_CACHE + 1)), ring rows $RING_ROWS, compressed rows $COMPRESSED_ROWS"

CRATE="$REPO/rust/sglang-hpu-moe"
TARGET=${CARGO_TARGET_DIR:-$CRATE/target}
(cd "$CRATE" && cargo build --release --offline --bin qwen4_aot)
rm -rf "$SGLANG_HPU_QWEN4_AOT_DIR.new"
HABANA_VISIBLE_MODULES=none \
LD_LIBRARY_PATH="$QWEN38_SYNAPSE_LIB:${LD_LIBRARY_PATH:-}" \
GC_KERNEL_PATH="$QWEN38_NATIVE_DIR/libflashinfer_gaudi_kernels.so" \
  "$TARGET/release/qwen4_aot" "$QWEN38_MODEL/config.json" "$SGLANG_HPU_QWEN4_AOT_DIR.new" \
    --tokens "$TOKENS" --keys "$KEYS" --kv-rows "$KV_ROWS" --kv-dtype "$KV_DTYPE" \
    --slots $((QWEN38_MAX_MAMBA_CACHE + 1)) --ssm-dtype f32 --max-positions "$QWEN38_CONTEXT_LENGTH" \
    --ring-rows "$RING_ROWS" --compressed-rows "$COMPRESSED_ROWS" --jobs "$JOBS" \
    --batches "$BATCHES" --widths "$WIDTHS" --request-width $((QWEN38_CONTEXT_LENGTH + 4))
# Swapped in whole: a server reading the old set keeps its open files.
rm -rf "$SGLANG_HPU_QWEN4_AOT_DIR.old"
[ -d "$SGLANG_HPU_QWEN4_AOT_DIR" ] && mv "$SGLANG_HPU_QWEN4_AOT_DIR" "$SGLANG_HPU_QWEN4_AOT_DIR.old"
mv "$SGLANG_HPU_QWEN4_AOT_DIR.new" "$SGLANG_HPU_QWEN4_AOT_DIR"
echo "recipes in $SGLANG_HPU_QWEN4_AOT_DIR"
