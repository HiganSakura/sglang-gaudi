#!/bin/bash
# A Qwen3.8 fleet: one single-card server a card (qwen38_serve.sh) behind sgl-model-gateway (qwen38_gateway.sh).
#
#   devtools/hpu/qwen38_fleet.sh --profile qwen38-27b-card-radix              # every QWEN38_FLEET_CARDS card + gateway
#   devtools/hpu/qwen38_fleet.sh --profile qwen38-27b-card-radix --cards 0,1,2
#   devtools/hpu/qwen38_fleet.sh --profile qwen38-27b-card-radix --cards 3 --join   # boot card 3, add it to the gateway
#   devtools/hpu/qwen38_fleet.sh --profile ... --cards 3 --no-gateway               # a lone card (development)
#   devtools/hpu/qwen38_fleet.sh --profile ... --cards 0,1,2 --restart   # rolling: one card at a time leaves the
#                                                                        # gateway, drains, reboots and rejoins
#
# Card N serves on QWEN38_FLEET_PORT_BASE + N, logs to QWEN38_FLEET_LOG_DIR/card-N.log. Waits until every booted card
# answers /health. Stop: qwen38_stop.sh --port P (one card), qwen38_stop.sh (all), qwen38_stop.sh --gateway.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
PROFILE=${QWEN38_PROFILE:-qwen38-27b-card-radix}
CARDS_OVERRIDE=""
GATEWAY=start
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --cards) CARDS_OVERRIDE="$2"; shift 2 ;;
    --join) GATEWAY=join; shift ;;
    --no-gateway) GATEWAY=none; shift ;;
    --restart) GATEWAY=rolling; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
IFS=, read -r -a CARDS <<< "${CARDS_OVERRIDE:-$QWEN38_FLEET_CARDS}"
mkdir -p "$QWEN38_FLEET_LOG_DIR"

port_of() { echo $((QWEN38_FLEET_PORT_BASE + $1)); }
GATEWAY_URL="http://127.0.0.1:$QWEN38_GATEWAY_PORT"

wait_healthy() {  # card port start
  until curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$2/health" | grep -q 200; do
    if ! pgrep -f "^[^ ]*python[^ ]* -m sglang.launch_server .* --port $2( |$)" > /dev/null; then
      echo "card $1 exited; see $QWEN38_FLEET_LOG_DIR/card-$1.log" >&2
      tail -20 "$QWEN38_FLEET_LOG_DIR/card-$1.log" >&2
      exit 5
    fi
    [ $(($(date +%s) - $3)) -lt 900 ] || { echo "card $1 not healthy after 900 s" >&2; exit 5; }
    sleep 2
  done
  echo "card $1 healthy on :$2 after $(($(date +%s) - $3)) s"
}

join_gateway() {  # port
  curl -sS -m 30 "$GATEWAY_URL/workers" -H 'Content-Type: application/json' -d "{\"url\": \"http://127.0.0.1:$1\"}"
  echo
}

if [ "$GATEWAY" = rolling ]; then
  for card in "${CARDS[@]}"; do
    port=$(port_of "$card")
    log="$QWEN38_FLEET_LOG_DIR/card-$card.log"
    id=$(curl -s -m 10 "$GATEWAY_URL/workers" | python3 -c "
import json, sys
print(next((w['id'] for w in json.load(sys.stdin)['workers'] if w['url'] == 'http://127.0.0.1:$port'), ''))")
    [ -n "$id" ] || { echo "card $card (:$port) is not a gateway worker" >&2; exit 4; }
    curl -sS -m 30 -X DELETE "$GATEWAY_URL/workers/$id"; echo
    # Drained: no request has written to the card's log for 10 s (the gateway no longer health-checks it).
    start=$(date +%s)
    while [ $(($(date +%s) - $(stat -c %Y "$log"))) -lt 10 ] && [ $(($(date +%s) - start)) -lt 600 ]; do sleep 2; done
    echo "card $card drained after $(($(date +%s) - start)) s"
    "$HERE/qwen38_stop.sh" --port "$port"
    "$HERE/qwen38_serve.sh" --boot --profile "$PROFILE_FILE" --cards "$card" --port "$port" --log "$log"
    wait_healthy "$card" "$port" "$(date +%s)"
    join_gateway "$port"
  done
  exit 0
fi

for card in "${CARDS[@]}"; do
  port=$(port_of "$card")
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$port/health"; then
    echo "card $card: port $port is already serving" >&2; exit 4
  fi
  "$HERE/qwen38_serve.sh" --boot --profile "$PROFILE_FILE" --cards "$card" --port "$port" \
    --log "$QWEN38_FLEET_LOG_DIR/card-$card.log"
done
if [ "$GATEWAY" = start ]; then
  "$HERE/qwen38_gateway.sh" --profile "$PROFILE_FILE" --cards "$(IFS=,; echo "${CARDS[*]}")"
fi

start=$(date +%s)
for card in "${CARDS[@]}"; do
  wait_healthy "$card" "$(port_of "$card")" "$start"
  if [ "$GATEWAY" = join ]; then join_gateway "$(port_of "$card")"; fi
done
