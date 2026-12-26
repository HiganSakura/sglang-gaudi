#!/bin/bash
# Stop any sglang server and warm/run scripts by PID (patterns bracketed so they never match this script).
for p in $(pgrep -f "probe/run43[0-9].sh"); do kill $p; done
for p in $(pgrep -f "warm_prefil[l]"); do kill $p; done
for i in $(seq 1 12); do
  S=$(pgrep -f "sglang.launch_serve[r]"); [ -z "$S" ] && break
  pkill -f "sglang::schedule[r]"; kill $S 2>/dev/null; sleep 5
done
S=$(pgrep -f "sglang.launch_serve[r]"); [ -n "$S" ] && kill -9 $S
pkill -9 -f "sglang::detokenize[r]"; pkill -9 -f "sglang::schedule[r]"
sleep 3; hl-smi -Q index,memory.used -f csv,noheader | tr "\n" " "
