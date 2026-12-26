#!/bin/bash
# Hand-off timeline at four streams: SGLANG_DEBUG_HPU_PP_TRACE=1 (one line per token/proxy/dict with time) on the
# decode engine; a 600-token four-stream run; then ~4 steps of both ranks' trace lines from the steady window.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 600); do grep -q "^SIX3_DONE" ~/w0_six3.out 2>/dev/null && break; sleep 10; done
sed -i "/SGLANG_DEBUG_HPU_PP_TRACE/d" ~/boot_pd_decode_pp.sh; sed -i "s#^exec #export SGLANG_DEBUG_HPU_PP_TRACE=1\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (PP trace)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
before=$(wc -l < $LOG)
echo "[$(date +%T)] N=4"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 600 2>&1 | LC_ALL=C grep -aE "^N=4: " | cut -c1-110
cp $LOG ~/boot_pd_decode_trace.log; echo "trace lines in window: $(tail -n +$((before+1)) $LOG | grep -ac "pp-trace\|\[trace\]\|decode_pull")"
tail -n +$((before+1)) $LOG | grep -a "trace" | head -3 | cut -c1-200
sed -i "/SGLANG_DEBUG_HPU_PP_TRACE/d" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo TRACE2_DONE
