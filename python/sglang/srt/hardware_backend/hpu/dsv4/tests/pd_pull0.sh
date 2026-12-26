#!/bin/bash
# After the tapped two-stream run: the served configuration with the logit record, two streams then four at 600
# tokens, onsets and the stage split (the fix6 record of these runs was cleared before its six-slot phase).
cd ~; P=/opt/habana-venv/bin/python; R=/data/dsv41-1017/logit-record
for i in $(seq 1 900); do grep -q "^REC9_DONE" ~/w0_rec9.out 2>/dev/null && break; sleep 10; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; sleep 5
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
sed -i "/SGLANG_HPU_DSV41_LOGIT_RECORD/d; s/SGLANG_HPU_PP_DECODE_PULL=1/SGLANG_HPU_PP_DECODE_PULL=0/" ~/boot_pd_decode_pp.sh; grep -c "DECODE_PULL=0" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_HPU_DSV41_LOGIT_RECORD=$R\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (served config, pull OFF, record)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 60 > /dev/null 2>&1; rm -f $R/*
for spec in "2 200 600" "4 200 600" "4 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; done
echo "== onsets"; $P -I probe/rec_ctx2.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-200
echo "== stage split"; $P -I probe/rec_ctx3.py $R 2>&1 | grep -v "^Calling\|no alone run" | cut -c1-260
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
echo PULL0_DONE
