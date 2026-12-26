#!/bin/bash
# Device traces of the decode engine's steps at one, four and six streams on one boot of the split (515 follow-up):
# per-kernel-family growth from one row to four and six (probe/ana_cmp2.py), plus six-stream throughput/equality.
cd ~; P=/opt/habana-venv/bin/python; D=/data/dsv41-1017/prof515
echo "[$(date +%T)] bring-up"; timeout 1500 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
echo "[$(date +%T)] N=6"; timeout 900 $P -I probe/probe_decode_conc.py 30001 6 200 200 2>&1 | LC_ALL=C grep -aE "^N=6" | cut -c1-110
rm -rf $D; mkdir -p $D/r1 $D/r4 $D/r6
for n in 1 4 6; do
  ( timeout 400 $P -I probe/probe_decode_conc.py 30001 $n 200 250 2>&1 | LC_ALL=C grep -aE "^N=$n" | head -1 | cut -c1-110 ) &
  sleep 6
  curl -s -m 30 localhost:30012/start_profile -H "Content-Type: application/json" -d "{\"output_dir\": \"$D/r$n\", \"num_steps\": 8, \"activities\": [\"HPU\"]}"; echo
  wait; sleep 45
done
for r in r1 r4 r6; do for f in $D/$r/*.gz; do gunzip -kf "$f"; done; done
for st in 0 1; do
  f1=$(ls -S $D/r1/*TP-0-PP-$st*.json 2>/dev/null | head -1); f4=$(ls -S $D/r4/*TP-0-PP-$st*.json 2>/dev/null | head -1); f6=$(ls -S $D/r6/*TP-0-PP-$st*.json 2>/dev/null | head -1)
  echo "=== stage $st: 1 vs 4 rows ($f1 / $f4)"; [ -n "$f1" ] && [ -n "$f4" ] && $P -I probe/ana_cmp2.py "$f1" "$f4" 8 | head -45
  echo "=== stage $st: 1 vs 6 rows"; [ -n "$f1" ] && [ -n "$f6" ] && $P -I probe/ana_cmp2.py "$f1" "$f6" 8 | head -45
done
ls $D/r1 | head -6
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo TRACE_DONE
