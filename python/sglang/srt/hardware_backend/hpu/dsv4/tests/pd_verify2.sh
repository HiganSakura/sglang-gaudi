#!/bin/bash
# usage: pd_verify2.sh <up script> <tag>: bring up the PD split (decode graphs captured by the boot warmup), then the
# W0/W7 checks, each phase timestamped.
UP=$1; TAG=$2; P=/opt/habana-venv/bin/python; cd ~
t0=$(date +%s); step() { echo "[$(date +%T) +$(( $(date +%s) - t0 ))s] $1"; }
step "bring-up"; $UP
step "up: $(tail -2 ~/pd_up_pp2.log | tr '\n' ' ')"
grep -q "PD READY" ~/pd_up_pp2.log || { grep -a "Scheduler hit" -A 60 ~/boot_pd_decode.log ~/boot_pd_prefill.log | grep -aE 'File "/home|Error' | tail -8 | cut -c1-220; echo DONE; exit; }
echo "decode warmup captures: $(grep -ac 'Warmup decode_rows' ~/boot_pd_decode.log) row counts, $(grep -ac 'fast step replay confirmed' ~/boot_pd_decode.log) plans"
step "N=1 tpot"; timeout 300 $P -I probe/probe_decode_conc.py 30001 1 200 300 2>&1 | grep -aE "^N=1 req" | cut -c1-100
step "suite"; $P -I probe/probe_consistency.py 30001 /home/user/cons_pd.json > /dev/null 2>&1
$P -c "
import json;a=json.load(open('/home/user/cons_native_ref.json'));b=json.load(open('/home/user/cons_pd.json'))
print('suite same:',{x:sum(p==q for p,q in zip(a[x],b[x])) for x in a})" 2>&1 | tail -1
step "N=2"; timeout 400 $P -I probe/probe_decode_conc.py 30001 2 200 200 2>&1 | LC_ALL=C grep -aE "^N=2: " | cut -c1-110
step "N=4"; timeout 600 $P -I probe/probe_decode_conc.py 30001 4 200 200 2>&1 | LC_ALL=C grep -aE "^N=4: " | cut -c1-110
step "decode under prefill"; timeout 900 $P -I probe/probe_decode_under_prefill.py 30001 8192 4 2>&1 | tail -6
step "recall"; timeout 1200 $P -I probe/probe_recall_long.py 30001 30000 2>&1 | tail -3 | cut -c1-120
step "checks done"
echo "decode crash: $(grep -ac 'Scheduler hit' ~/boot_pd_decode.log) prefill crash: $(grep -ac 'Scheduler hit' ~/boot_pd_prefill.log) decode extends: $(grep -acE 'launch mb=[0-9] EXTEND' ~/boot_pd_decode.log) plans captured after ready: $(( $(grep -ac 'fast step replay confirmed' ~/boot_pd_decode.log) - $(grep -a 'fired up' -B100000 ~/boot_pd_decode.log | grep -ac 'fast step replay confirmed') )) prefill extends with 2 requests: $(grep -a 'pp-trace launch' ~/boot_pd_prefill.log | grep -a 'PP0 TP0' | grep -a EXTEND | grep -ac ',')"
for f in ~/boot_pd_decode.log ~/boot_pd_prefill.log; do n=$(grep -an "Scheduler hit" $f | head -1 | cut -d: -f1); [ -n "$n" ] && sed -n "$n,$((n+90))p" $f | grep -aE 'File "/home|Error' | tail -6 | cut -c1-220; done
[ "$KEEP" = 1 ] || { /home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; }
step "DONE"; echo DONE
