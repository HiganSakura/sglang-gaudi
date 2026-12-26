#!/bin/bash
# The served configuration with the logit record plus per-row fingerprints of the proxy hidden state (stage 0's
# output) and the normed output (stage 1's): four streams x 600 tokens (the probe), then the stage split at the onset.
cd ~; P=/opt/habana-venv/bin/python; R=/data/dsv41-1017/logit-record
for i in $(seq 1 600); do true 2>/dev/null && break; sleep 10; done
rm -rf $R; mkdir -p $R
sed -i "/SGLANG_HPU_DSV41_LOGIT_RECORD\|SGLANG_HPU_TP2_SERIAL_STEPS/d" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_HPU_DSV41_LOGIT_RECORD=$R\nexec #" ~/boot_pd_decode_pp.sh
grep -oE "max-running-requests [0-9]|MLA_ROWS=[01]|SERIAL_STEPS=[0-9]|LOGIT_RECORD" ~/boot_pd_decode_pp.sh | tr "\n" " "; echo
echo "[$(date +%T)] bring-up (served config + record + selection tie-break)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1; rm -f $R/*
echo "[$(date +%T)] N=4 out=600"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 600 2>&1 | LC_ALL=C grep -aE "^N=4: |differs from alone" | LC_ALL=C sed "s/: '.*//" | cut -c1-120
sed -i "/SGLANG_HPU_DSV41_LOGIT_RECORD/d" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo "record files: $(ls $R | wc -l)"
echo "== onsets"; $P -I probe/rec_ctx2.py $R 2>&1 | grep -v "^Calling" | cut -c1-200
echo "== stage split"; $P -I probe/rec_ctx3.py $R 2>&1 | grep -v "^Calling" | cut -c1-220
echo REC8_DONE
