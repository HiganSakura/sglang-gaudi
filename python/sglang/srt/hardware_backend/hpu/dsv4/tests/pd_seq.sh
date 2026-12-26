#!/bin/bash
# Which prior traffic turns the clean fresh-boot 600-token runs (rec9: 2/2, 4/4) into the failing ones (fix5/6 after
# the full harness: 0/2, 2/4)?  Served configuration + record; N=2 at 600 after each harness step.
cd ~; P=/opt/habana-venv/bin/python; R=/data/dsv41-1017/logit-record
for i in $(seq 1 900); do grep -q "^PULL0_DONE" ~/w0_pull0.out 2>/dev/null && break; sleep 10; done
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; sleep 5
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
sed -i "/SGLANG_HPU_DSV41_LOGIT_RECORD/d" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_HPU_DSV41_LOGIT_RECORD=$R\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (served config + record)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 60 > /dev/null 2>&1
two() { rm -f $R/*; echo "[$(date +%T)] N=2 out=600 ($1)"; timeout 900 $P -I probe/probe_decode_conc.py 30001 2 200 600 2>&1 | LC_ALL=C grep -aE "^N=2: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120; $P -I probe/rec_ctx3.py $R 2>&1 | grep -v "^Calling\|no alone run\|exact over\|prev_pre at" | cut -c1-230; }
two fresh
echo "[$(date +%T)] suite + N=2/N=4 at 200"; $P -I probe/probe_consistency.py 30001 /home/user/cons_pd.json > /dev/null 2>&1; $P -I probe/probe_decode_conc.py 30001 2 200 200 > /dev/null 2>&1; $P -I probe/probe_decode_conc.py 30001 4 200 200 > /dev/null 2>&1
two "after suite"
echo "[$(date +%T)] decode under prefill 8192"; timeout 900 $P -I probe/probe_decode_under_prefill.py 30001 8192 4 > /dev/null 2>&1
two "after 8k prefill"
echo "[$(date +%T)] recall 30000"; timeout 1200 $P -I probe/probe_recall_long.py 30001 30000 > /dev/null 2>&1
two "after recall"
two "again"
rm -f $R/*; echo "[$(date +%T)] N=4 out=600"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 600 2>&1 | LC_ALL=C grep -aE "^N=4: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120
$P -I probe/rec_ctx3.py $R 2>&1 | grep -v "^Calling\|no alone run\|exact over\|prev_pre at" | cut -c1-230
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
cp ~/boot_pd_decode_pp.sh.bak4 ~/boot_pd_decode_pp.sh
echo SEQ_DONE
