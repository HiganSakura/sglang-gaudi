#!/bin/bash
# Six-row exactness: with the rows op on (boot A) and off (boot B), six and five streams at 200 tokens and six at
# 600 tokens, each against the request alone.  The boot script stays at 6 slots + BATCH_DECODE.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 600); do grep -q "^PROF_DONE" ~/w0_prof.out 2>/dev/null && break; sleep 10; done
grep -c "PP_TIMING=2" ~/boot_pd_decode_pp.sh
for mode in 1 0; do
  sed -i "s/SGLANG_HPU_DSV41_MLA_ROWS=[01]/SGLANG_HPU_DSV41_MLA_ROWS=$mode/" ~/boot_pd_decode_pp.sh
  echo "[$(date +%T)] bring-up (MLA_ROWS=$mode, 6 slots)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
  echo "warmup rows: $(grep -ac "Warmup decode_rows" $LOG); crashes: $(grep -ac "Scheduler hit" $LOG)"
  $P -I probe/probe_decode_conc.py 30001 6 200 100 > /dev/null 2>&1
  for spec in "6 200 200" "5 200 200" "4 200 600" "6 200 600"; do set -- $spec; echo "[$(date +%T)] N=$1 out=$3"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $1 $2 $3 2>&1 | LC_ALL=C grep -aE "^N=$1: " | cut -c1-110; done
  /home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done; sleep 5
done
sed -i "s/SGLANG_HPU_DSV41_MLA_ROWS=[01]/SGLANG_HPU_DSV41_MLA_ROWS=1/" ~/boot_pd_decode_pp.sh
echo SIX3_DONE
