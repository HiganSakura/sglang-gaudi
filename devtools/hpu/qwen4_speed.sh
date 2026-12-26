#!/bin/bash
# Decode speed of a Qwen4 server on Gaudi, the way the speed work measured it: warm every decode program, then
# decode_load.py at 1/4/8 streams with the checkpoint's sampling and greedy, then the server's own numbers from its
# log since the warm-up - "Decode batch" gen throughput by running requests (median of the lines at exactly that
# many) and the replayed programs' device ms a step (head + rest) by batch size.
#
#   devtools/hpu/qwen4_speed.sh PORT LOG [STREAMS...]      # e.g. 30401 /data/qwen4/serve-fp8-dev.log
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=$1
LOG=$2
shift 2
STREAMS=${*:-1 4 8}
PYTHON=${QWEN38_PYTHON:-/opt/habana-venv/bin/python}
MAX=$(printf '%s\n' $STREAMS | sort -n | tail -1)
"$PYTHON" "$HERE/qwen4_warm.py" "$PORT" "$MAX" > /dev/null
FROM=$(wc -l < "$LOG")
for sampling in model greedy; do
  echo "== $sampling"
  START=$(wc -l < "$LOG")
  # shellcheck disable=SC2086
  "$PYTHON" "$HERE/decode_load.py" --port "$PORT" --concurrency $STREAMS --input-len 512 --output-len 512 \
    --sampling "$sampling" | grep -v '^sampling'
  tail -n +"$((START + 1))" "$LOG" | "$PYTHON" -c '
import re, statistics, sys
by_running, device = {}, {}
for line in sys.stdin:
    m = re.search(r"Decode batch, #running-req: (\d+),.*gen throughput \(token/s\): ([\d.]+)", line)
    if m:
        by_running.setdefault(int(m.group(1)), []).append(float(m.group(2)))
    # The step is the head program (layers 0-1) plus the rest; keys are (batch, width, ...).
    m = re.search(r"program replay qwen4-decode(-head)?\((\d+), [^)]*\): .*device ([\d.]+) ms", line)
    if m:
        device.setdefault(int(m.group(2)), {})[m.group(1) or "rest"] = float(m.group(3))
for n in sorted(by_running):
    values = by_running[n]
    print(f"  server: {n} running: gen {statistics.median(values):.1f} tok/s (median of {len(values)} lines)"
          + (f", program device {sum(device[n].values()):.2f} ms a step ({len(device[n])} programs)" if n in device else ""))
'
done
