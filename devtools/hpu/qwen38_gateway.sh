#!/bin/bash
# sgl-model-gateway (cache_aware) in front of a Qwen3.8 fleet of single-card servers (devtools/hpu/qwen38_fleet.sh).
#
#   devtools/hpu/qwen38_gateway.sh --build                       # cargo build on the Gaudi host, install the binary
#   devtools/hpu/qwen38_gateway.sh --profile qwen38-27b-card-radix          # start it in the background
#   devtools/hpu/qwen38_gateway.sh --profile ... --cards 0,1,2 --foreground  # workers on these cards only
#
# Workers are http://127.0.0.1:(QWEN38_FLEET_PORT_BASE + card); QWEN38_GATEWAY_WORKERS (space-separated URLs)
# replaces that list, e.g. for pods. Stop it with devtools/hpu/qwen38_stop.sh --gateway.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${QWEN38_REPO:-$(cd "$HERE/../.." && pwd)}
PROFILE=${QWEN38_PROFILE:-qwen38-27b-card-radix}
MODE=background
CARDS_OVERRIDE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --cards) CARDS_OVERRIDE="$2"; shift 2 ;;
    --build) MODE=build; shift ;;
    --foreground) MODE=foreground; shift ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
PROFILE_FILE=""
for candidate in "$PROFILE" "$PROFILE.env" "$HERE/profiles/$PROFILE" "$HERE/profiles/$PROFILE.env"; do
  if [ -f "$candidate" ]; then PROFILE_FILE="$candidate"; break; fi
done
[ -n "$PROFILE_FILE" ] || { echo "no such profile: $PROFILE" >&2; exit 2; }
set -a
# shellcheck disable=SC1090
. "$PROFILE_FILE"
set +a

if [ "$MODE" = build ]; then
  # The crate pins toolchain 1.90 (rust-toolchain.toml); the host has 1.95, which builds it.
  TARGET=${CARGO_TARGET_DIR:-$(dirname "$QWEN38_GATEWAY_BIN")-target}
  (cd "$REPO/sgl-model-gateway" && RUSTUP_TOOLCHAIN=${QWEN38_GATEWAY_TOOLCHAIN:-1.95} CARGO_TARGET_DIR="$TARGET" \
    cargo build --release --bin sgl-model-gateway)
  mkdir -p "$(dirname "$QWEN38_GATEWAY_BIN")"
  # A rename: a running gateway keeps its mapped copy.
  cp "$TARGET/release/sgl-model-gateway" "$QWEN38_GATEWAY_BIN.new"
  mv -f "$QWEN38_GATEWAY_BIN.new" "$QWEN38_GATEWAY_BIN"
  "$QWEN38_GATEWAY_BIN" --version
  exit 0
fi

[ -x "$QWEN38_GATEWAY_BIN" ] || { echo "missing gateway binary $QWEN38_GATEWAY_BIN (run --build)" >&2; exit 3; }
if [ -n "${QWEN38_GATEWAY_WORKERS:-}" ]; then
  read -r -a WORKERS <<< "$QWEN38_GATEWAY_WORKERS"
else
  WORKERS=()
  IFS=, read -r -a CARDS <<< "${CARDS_OVERRIDE:-$QWEN38_FLEET_CARDS}"
  for card in "${CARDS[@]}"; do WORKERS+=("http://127.0.0.1:$((QWEN38_FLEET_PORT_BASE + card))"); done
fi
read -r -a GATEWAY_ARGS <<< "$QWEN38_GATEWAY_ARGS"
ARGS=(
  --host "${QWEN38_GATEWAY_HOST:-127.0.0.1}" --port "$QWEN38_GATEWAY_PORT"
  --prometheus-host 127.0.0.1 --prometheus-port "$QWEN38_GATEWAY_PROMETHEUS_PORT"
  --worker-urls "${WORKERS[@]}"
  "${GATEWAY_ARGS[@]}"
)
echo "gateway :$QWEN38_GATEWAY_PORT -> ${WORKERS[*]}"
if [ "$MODE" = foreground ]; then
  exec "$QWEN38_GATEWAY_BIN" "${ARGS[@]}"
fi
mkdir -p "$(dirname "$QWEN38_GATEWAY_LOG")"
nohup "$QWEN38_GATEWAY_BIN" "${ARGS[@]}" >> "$QWEN38_GATEWAY_LOG" 2>&1 < /dev/null &
echo "gateway pid $!; log $QWEN38_GATEWAY_LOG"
