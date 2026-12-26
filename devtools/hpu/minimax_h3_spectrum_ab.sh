#!/bin/bash
# One MiniMax-H3 request twice, same seed: every step ("enable_spectrum": false), then Spectrum (the server's
# default, or SPECTRUM=WARMUP,WINDOW,FLEX), then compare the pair with minimax_h3_video_compare.py.
#
#   OUT=/data/minimax-h3/spectrum-compare HOST=<service IP> devtools/hpu/minimax_h3_spectrum_ab.sh \
#       NAME SECONDS "PROMPT" TYPE=PATH [TYPE=PATH ...]
#
# Writes $OUT/runs/NAME_{exact,spectrum[_W_N_F]}.mp4 (+ .log with the wall time) and $OUT/sheets/NAME*.{json,png},
# $OUT/pairs/NAME*.mp4 (side by side). SKIP_EXACT=1 reuses an existing exact clip. Requests run one at a time;
# REQUEST_ARGS="--wait-idle 120" waits for the production queue to drain before each request.
set -euo pipefail
name=$1 secs=$2 prompt=$3
shift 3
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=${OUT:?set OUT}
host=${HOST:-127.0.0.1} port=${PORT:-30210} seed=${SEED:-2101}
python=${PYTHON:-/opt/habana-venv/bin/python}
mkdir -p "$out/runs" "$out/sheets" "$out/pairs"
refs=()
for r in "$@"; do refs+=(--reference "$r"); done

run() {  # run MODE [request flags]
    local mode=$1
    shift
    echo "$(date -u +%FT%TZ) start $name $mode"
    "$python" "$repo/devtools/hpu/minimax_h3_request.py" "$port" "$out/runs/${name}_$mode.mp4" --host "$host" \
        --seconds "$secs" --seed "$seed" --prompt "$prompt" "${refs[@]}" ${REQUEST_ARGS:-} "$@"
    echo "$(date -u +%FT%TZ) end $name $mode"
}

[ -n "${SKIP_EXACT:-}" ] || run exact --exact
if [ -n "${SPECTRUM:-}" ]; then
    mode=spectrum_${SPECTRUM//,/_}
    run "$mode" --spectrum "$SPECTRUM"
else
    mode=spectrum
    run "$mode"
fi
"$python" "$repo/devtools/hpu/minimax_h3_video_compare.py" "$out/runs/${name}_exact.mp4" "$out/runs/${name}_$mode.mp4" \
    --labels "exact,$mode" --json "$out/sheets/${name}_$mode.json" --sheet "$out/sheets/${name}_$mode.png" \
    --side-by-side "$out/pairs/${name}_exact_vs_$mode.mp4" ${COMPARE_ARGS:-}
