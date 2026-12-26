#!/bin/bash
# The served four-slot configuration with the only change being SGLANG_HPU_DSV41_WARMUP_ROWS=2 (3- and 4-row plans
# captured on first use instead of at warmup): the 600-token four-stream case twice, then 200 tokens.
cd ~; P=/opt/habana-venv/bin/python
sed -i "/SGLANG_HPU_DSV41_WARMUP_ROWS\|SGLANG_HPU_DSV41_LAYER_TAP\|SGLANG_HPU_DSV41_PROXY_DUMP/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_HPU_DSV41_WARMUP_ROWS=2\nexec #" ~/boot_pd_decode_pp.sh
grep -oE "max-running-requests [0-9]|ROUTER_ROWS=[0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]|DECODE_PULL=[01]" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (served config, warmup 2 rows)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
echo "[$(date +%T)] first-use captures (4 streams x 100)"; timeout 1200 $P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
for spec in "4 200 600" "4 200 600" "4 200 200"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
sed -i "/SGLANG_HPU_DSV41_WARMUP_ROWS/d" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo WARM2_DONE
