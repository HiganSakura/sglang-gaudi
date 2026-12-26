#!/bin/bash
# Bisect the four-row long-output divergence by output length (prompt 200 tokens; 312 output tokens reach the 512-token
# SWA ring), and check three rows at 600; keep the probe's per-stream divergence lines.
cd ~; P=/opt/habana-venv/bin/python
for i in $(seq 1 600); do grep -q "^TAP6C_DONE" ~/w0_tap6c.out 2>/dev/null && break; sleep 10; done
grep -oE "max-running-requests [0-9]|ROUTER_ROWS=[0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]|LAYER_TAP" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (4 slots)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
for spec in "4 200 320" "4 200 350" "4 200 400" "4 200 500" "3 200 600" "4 200 600" "4 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo BISECT_DONE
