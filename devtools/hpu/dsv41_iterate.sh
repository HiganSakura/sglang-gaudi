#!/usr/bin/env bash
# One iteration on a DeepSeek-V4.1 Gaudi profile: stop any server, boot, wait for ready, run a test, stop.
#
#   devtools/hpu/dsv41_iterate.sh PROFILE TEST_COMMAND...
#
# TEST_COMMAND runs from the repository root with DSV41_PORT exported.  Readiness is checked against the booted
# server's own pid, so a server left on the port can never answer for it.  On a failure it prints the first error and
# the repository frames above it.  The server is always stopped afterwards.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LOG=/tmp/dsv41_serve.log
PROFILE="$1"; shift

servers() { ps -eo pid,args | grep -a "[s]glang.launch_server" | awk '{print $1}'; }
stop_servers() {
  for pid in $(servers); do kill "$pid"; done
  for _ in $(seq 1 60); do
    [ "$(ps -eo args | grep -a -c '[s]glang.launch_server\|[s]glang::scheduler')" = 0 ] && return 0
    sleep 1
  done
  echo "servers still running after 60 s" >&2; return 1
}
first_error() {
  local line
  # The launcher's "scheduler died" and the EOFError behind it only report the scheduler's own error, which comes first.
  line=$(grep -a -n -E "^[A-Za-z0-9_.]*(Error|Exception)(:|$)" "$LOG" \
    | grep -v -E "ConnectionRefused|requests.exceptions|OSError|URLError|NewConnection|MaxRetry|scheduler died|:EOFError$" \
    | head -1 | cut -d: -f1)
  [ -z "$line" ] && { echo "no error in $LOG"; return; }
  sed -n "$((line > 40 ? line - 40 : 1)),${line}p" "$LOG" | grep -a "File \"$ROOT" | tail -8 | cut -c1-200
  sed -n "${line}p" "$LOG" | cut -c1-300
}

start=$(date +%s)
stop_servers || exit 3
pid=$("$HERE/dsv41_serve.sh" --profile "$PROFILE" --boot | grep -o "booted pid [0-9]*" | awk '{print $3}')
[ -n "$pid" ] || { echo "boot did not start"; exit 3; }
# A profile is a name under profiles/ or a path, as dsv41_serve.sh takes it.
if [ -f "$PROFILE" ]; then source "$PROFILE"; else source "$HERE/profiles/${PROFILE%.env}.env"; fi
export DSV41_PORT
until curl -s -m 5 "127.0.0.1:$DSV41_PORT/model_info" >/dev/null 2>&1; do
  kill -0 "$pid" 2>/dev/null || { echo "server died during boot ($(( $(date +%s) - start )) s)"; first_error; exit 1; }
  sleep 2
done
echo "ready in $(( $(date +%s) - start )) s"
cd "$ROOT"
test_start=$(date +%s)
"$@"; status=$?
echo "test took $(( $(date +%s) - test_start )) s, exit $status"
kill -0 "$pid" 2>/dev/null || { echo "server died during the test"; first_error; status=1; }
stop_servers
echo "iteration took $(( $(date +%s) - start )) s"
exit "$status"
