#!/bin/bash
# Is Python GC the stall in multi-row decode?  Boot the split with SGLANG_LOG_GC=1 on the decode engine, measure four
# streams, then freeze GC (/freeze_gc on both engines) and measure four and six streams again.  600-token outputs.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 400); do grep -q "^PHASE_DONE" ~/w0_phase.out 2>/dev/null && break; sleep 10; done
sed -i "/SGLANG_LOG_GC/d" ~/boot_pd_decode_pp.sh
sed -i "s#^exec #export SGLANG_LOG_GC=1\nexec #" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (GC log on)"; timeout 1500 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
run() {
  before=$(wc -l < $LOG)
  echo "[$(date +%T)] $1 N=$2"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $2 200 600 2>&1 | LC_ALL=C grep -aE "^N=$2: " | cut -c1-110
  echo "  GC events in window: $(tail -n +$((before+1)) $LOG | grep -ac "GC start")  (gen2: $(tail -n +$((before+1)) $LOG | grep -a "GC start" | grep -ac "Generation 2"))"
  tail -n +$((before+1)) $LOG | grep -a "GC " | head -6 | cut -c1-160
  tail -n +$((before+1)) $LOG | grep -aE "\[pp-phase\] rank_pp=1" | tail -1 | sed "s/pp_commit_send_output_work_and_preprocess_output_tensors/commit_send/; s/pp_recv_proxy_tensors/recv_proxy/; s/ingest_requests/ingest/; s/pp_launch_batch/launch/" | cut -c1-300
}
run "gc-on" 4
echo "[$(date +%T)] freeze_gc"; curl -s -m 20 -X POST localhost:30012/freeze_gc; curl -s -m 20 -X POST localhost:30011/freeze_gc
run "gc-frozen" 4
run "gc-frozen" 6
sed -i "/SGLANG_LOG_GC/d" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo GC_DONE
