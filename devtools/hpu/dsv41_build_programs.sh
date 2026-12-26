#!/usr/bin/env bash
# Build a profile's decode step programs ahead of serving: boot it, drive every variant (dsv41_build_programs.py), stop.
# A serving boot of the same code and profile then loads them (dsv4/program_store.py) and compiles no step graph.
#
#   devtools/hpu/dsv41_build_programs.sh PROFILE CARDS [PROMPT_TOKENS ...]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PROFILE="$1"; CARDS="$2"; shift 2
# The port is the profile's, exported by dsv41_iterate.sh for its test command.
"$HERE/dsv41_iterate.sh" "$PROFILE" bash -c "python3 '$HERE/dsv41_build_programs.py' \$DSV41_PORT $CARDS $*"
grep -a -E "program replay .*(saved to|loaded from|does not load|not saved)" /tmp/dsv41_serve.log | grep -a "DP0\|TP0" \
  | sed -E "s/.*program replay //" | cut -c1-200
