#!/bin/bash
# Verify the selection tie-break: A) four slots - the full harness (14/14, 2/2, 4/4, recall) plus 600-token runs;
# B) six slots - six and five streams at 200 and 600 tokens, four at 600.  Record on throughout.
cd ~; P=/opt/habana-venv/bin/python; R=/data/dsv41-1017/logit-record
for i in $(seq 1 600); do grep -q "^REC8_DONE" ~/w0_rec8.out 2>/dev/null && break; sleep 10; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
sed -i "/SGLANG_HPU_DSV41_LOGIT_RECORD/d" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_HPU_DSV41_LOGIT_RECORD=$R\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] A: four slots, full harness"; KEEP=1 ~/probe/pd_verify2.sh /home/user/pd_up_pp2.sh pdv9 2>&1 | grep -v "^Calling" | LC_ALL=C sed "s/[^[:print:]\t]/?/g" | cut -c1-120
rm -f $R/*
for spec in "4 200 600" "4 200 600" "2 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
echo "== onsets (A)"; $P -I probe/rec_ctx2.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-200
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; sleep 5
sed -i "s/--max-running-requests 4/--max-running-requests 6/; s/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=4/SGLANG_HPU_DSV41_NATIVE_ROUTER_ROWS=6/; /VLLM_HPU_DSV41_BATCH_DECODE/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export VLLM_HPU_DSV41_BATCH_DECODE=1\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] B: six slots"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 6 200 100 > /dev/null 2>&1; rm -f $R/*
for spec in "6 200 200" "5 200 200" "6 200 600" "4 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
echo "== onsets (B)"; $P -I probe/rec_ctx2.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-200
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
echo FIX4_DONE
