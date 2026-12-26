#!/bin/bash
# Run the SeedVR2-7B upscale server (devtools/hpu/seedvr2/server.py) on one Gaudi2 module, in the foreground.
#
#   devtools/hpu/seedvr2/serve.sh --module 7 --port 30270 [--host 0.0.0.0] [--output-dir DIR]
#
# Modules 0-5 serve production and are refused. The k8s pods (deploy/k8s/seedvr2/) run this with --host 0.0.0.0.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
MODULE=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --module) MODULE="$2"; shift 2 ;;
    --port|--host|--output-dir) ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODULE" ] || { echo "--module is required" >&2; exit 2; }

# shellcheck disable=SC1091
. "$HERE/env.sh"
export HABANA_VISIBLE_MODULES="$MODULE"
export PYTHONUNBUFFERED=1
exec /opt/habana-venv/bin/python "$HERE/server.py" "${ARGS[@]}"
