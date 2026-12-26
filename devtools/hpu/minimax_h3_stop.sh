#!/bin/bash
# Stop the MiniMax-H3 server on PORT (default: every H3 server) and its workers.
# The patterns live in this file, not on the caller's command line, so pgrep never matches the caller's own shell.
set -u
PORT=${1:-}
pattern="^[^ ]*python[^ ]* -c from sglang.cli.main import main; main\(\) serve --model-path [^ ]*MiniMax-H3 "
[ -z "$PORT" ] || pattern="$pattern.* --port $PORT( |$)"
server_pids() { pgrep -f "$pattern" | grep -vx "$$"; }
tree() { local p=$1; for c in $(pgrep -P "$p"); do tree "$c"; done; echo "$p"; }

PIDS=$(for pid in $(server_pids); do tree "$pid"; done)
[ -z "$PIDS" ] || kill $PIDS 2>/dev/null
for _ in $(seq 1 30); do [ -z "$(server_pids)" ] && break; sleep 2; done
[ -z "$PIDS" ] || kill -9 $PIDS 2>/dev/null
sleep 2
echo "H3 servers left: $(server_pids | wc -l)"
