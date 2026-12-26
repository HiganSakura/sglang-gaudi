#!/bin/bash
# The long-output exactness site: four slots, 600-token outputs at two and four streams, keeping the probe's
# "differs from alone at char k" lines (the divergence position), then the same at 300 tokens.
cd ~; P=/opt/habana-venv/bin/python
for i in $(seq 1 600); do grep -q "^TAP6B_DONE" ~/w0_tap6b.out 2>/dev/null && break; sleep 10; done
grep -oE "max-running-requests [0-9]|ROUTER_ROWS=[0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]|LAYER_TAP" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (4 slots)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
for spec in "4 200 600" "2 200 600" "4 200 300" "1 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | cut -c1-200; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo LONG_DONE
