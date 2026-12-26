#!/bin/bash
# Stop Qwen3.8 servers and their sglang:: workers, or the gateway in front of them.
#
#   devtools/hpu/qwen38_stop.sh                  # every server of the model (default: the production model)
#   devtools/hpu/qwen38_stop.sh --port 30203     # only the server on that port (one card of a fleet)
#   devtools/hpu/qwen38_stop.sh --gateway        # only the sgl-model-gateway (devtools/hpu/qwen38_gateway.sh)
#
# The patterns live in this file, not on the caller's command line, so pgrep never matches the caller's own shell.
# A server whose replicas died ignores SIGTERM: after 60 s it and its workers get SIGKILL.
set -u
MODEL=/data/Huihui-Qwen3.8-27B-abliterated
PORT=""
GATEWAY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --gateway) GATEWAY=1; shift ;;
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) MODEL="$1"; shift ;;
  esac
done

if [ "$GATEWAY" = 1 ]; then
  pattern="^[^ ]*/sgl-model-gateway( |$)"
  what="the gateway"
elif [ -n "$PORT" ]; then
  pattern="^[^ ]*python[^ ]* -m sglang.launch_server --model-path $MODEL .* --port $PORT( |$)"
  what="$MODEL on port $PORT"
else
  pattern="^[^ ]*python[^ ]* -m sglang.launch_server --model-path $MODEL( |$)"
  what="$MODEL"
fi
target_pids() { pgrep -f "$pattern" | grep -vx "$$"; }

for pid in $(target_pids); do kill "$pid" 2>/dev/null; done
for _ in $(seq 1 30); do [ -z "$(target_pids)" ] && break; sleep 2; done
for pid in $(target_pids); do
  pkill -9 -P "$pid" 2>/dev/null
  kill -9 "$pid" 2>/dev/null
done
sleep 2
echo "processes left for $what: $(target_pids | wc -l)"
