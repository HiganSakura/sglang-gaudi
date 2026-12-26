#!/bin/bash
# usage: pd_quick.sh <tag> [ABLATE list]: bring up the split with the decode instance's ablation, one-stream TPOT and
# four-stream throughput (timings only; outputs wrong by construction under an ablation), stop.  ~25 min a boot.
TAG=$1; ABL=$2; P=/opt/habana-venv/bin/python; cd ~
sed -i "/SGLANG_HPU_DSV4_ABLATE/d" ~/boot_pd_decode_pp.sh
[ -n "$ABL" ] && sed -i "s#^exec #export SGLANG_HPU_DSV4_ABLATE=$ABL\nexec #" ~/boot_pd_decode_pp.sh
t0=$(date +%s); step() { echo "[$(date +%T) +$(( $(date +%s) - t0 ))s] $1"; }
step "=== $TAG ablate=${ABL:-none}"; /home/user/pd_up_pp2.sh; step "up: $(tail -1 ~/pd_up_pp2.log)"
grep -q "PD READY" ~/pd_up_pp2.log || { grep -a "Scheduler hit" -A60 ~/boot_pd_decode.log | grep -aE 'File "/home|Error' | tail -4 | cut -c1-200; }
grep -a "\[ablate\]" ~/boot_pd_decode.log | sort -u | head -4
step "N=1"; timeout 300 $P -I probe/probe_decode_conc.py 30001 1 200 300 2>&1 | grep -aE "^N=1 req" | cut -c1-100
step "N=2"; timeout 400 $P -I probe/probe_decode_conc.py 30001 2 200 200 2>&1 | LC_ALL=C grep -aE "^N=2: all" | cut -c1-110
step "N=4"; timeout 600 $P -I probe/probe_decode_conc.py 30001 4 200 200 2>&1 | LC_ALL=C grep -aE "^N=4: all" | cut -c1-110
grep -a "pp-device\] rank_pp=0 per-launch" ~/boot_pd_decode.log | tail -1 | cut -c1-120
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
sed -i "/SGLANG_HPU_DSV4_ABLATE/d" ~/boot_pd_decode_pp.sh
step "done"
