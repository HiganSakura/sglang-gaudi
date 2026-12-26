#!/bin/bash
# Verify the engram-predecessor fix: four slots (served config) through the harness plus the 600-token case, then six
# slots at five and six streams.
cd ~; P=/opt/habana-venv/bin/python
grep -oE "max-running-requests [0-9]|ROUTER_ROWS=[0-9]|MLA_ROWS=[01]|WARMUP_ROWS=[0-9]|LAYER_TAP|DECODE_PULL=[01]" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] A: four slots (servers already booting), full harness"
for i in $(seq 1 400); do [ "$(grep -ac "fired up" ~/boot_pd_decode.log)" -ge 1 ] && [ "$(grep -ac "fired up" ~/boot_pd_prefill.log)" -ge 1 ] && break; sleep 5; done; sleep 20; echo "[$(date +%T)] ready"
KEEP=1 ~/probe/pd_verify2.sh /bin/true pdv8 2>&1 | grep -v "^Calling" | LC_ALL=C sed "s/[^[:print:]\t]/?/g" | cut -c1-120
for spec in "4 200 600" "4 200 600" "2 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; sleep 5
cp ~/boot_pd_decode_pp.sh ~/boot_pd_decode_pp.sh.bak4
sed -i "s/--max-running-requests 4/--max-running-requests 6/; s/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=4/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=6/; /VLLM_HPU_DSV41_BATCH_DECODE/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export VLLM_HPU_DSV41_BATCH_DECODE=1\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] B: six slots"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 6 200 100 > /dev/null 2>&1
for spec in "6 200 200" "5 200 200" "6 200 600" "4 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
echo FIX_DONE
