#!/bin/bash
# Run a probe against the LIVE split (no boot): argv = the probe command line (run from ~ with $P -I).  With a logit
# record active, the record directory is cleared first and the onset/stage-split analyses run after.
cd ~; P=/opt/habana-venv/bin/python; R=/data/dsv41-1017/logit-record
[ "$(pgrep -fc "sglang.launch_serve[r]")" -ge 2 ] || { echo "no live servers"; exit 1; }
[ -d $R ] && rm -f $R/*
echo "[$(date +%T)] $*"; timeout 3000 $P -I "$@" 2>&1 | LC_ALL=C sed "s/[^[:print:]\t]/?/g" | grep -E "^N=|differs|^req|mixed|Error" | cut -c1-140
if [ -d $R ] && [ "$(ls $R | wc -l)" -gt 0 ]; then
  echo "== onsets"; $P -I probe/rec_ctx2.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-200
  echo "== stage split"; $P -I probe/rec_ctx3.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-220
fi
echo LIVE_DONE
