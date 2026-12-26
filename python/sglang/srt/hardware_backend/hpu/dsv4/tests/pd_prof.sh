#!/bin/bash
# Host profile of the multi-row decode launches: SGLANG_HPU_DSV41_PP_TIMING=4 profiles 32 launches of 2+ rows after
# 500 of them on each rank ([pp-profile] cumulative / [pp-profile-self] tottime).  Four streams, 600 tokens.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 600); do grep -q "^SIX2_DONE" ~/w0_six2.out 2>/dev/null && break; sleep 10; done
sed -i "s/SGLANG_HPU_DSV41_PP_TIMING=2/SGLANG_HPU_DSV41_PP_TIMING=4/" ~/boot_pd_decode_pp.sh; grep -c "PP_TIMING=4" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (PP_TIMING=4)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
echo "warmup rows: $(grep -ac "Warmup decode_rows" $LOG); crashes: $(grep -ac "Scheduler hit" $LOG)"
$P -I probe/probe_decode_conc.py 30001 4 200 100 > /dev/null 2>&1
echo "[$(date +%T)] N=4"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 700 2>&1 | LC_ALL=C grep -aE "^N=4: " | cut -c1-110
sleep 5
for r in 0 1; do
  echo "=== [pp-profile] rank $r (cumulative, top 28)"
  awk "/\[pp-profile\] rank_pp=$r 32 launches of 2\+ rows/{f=1} f&&/\[pp-profile-self\]/{exit} f" $LOG | grep -aE "^\s+[0-9]" | head -28 | cut -c1-200
  echo "=== [pp-profile-self] rank $r (tottime, top 16)"
  awk "/\[pp-profile-self\] rank_pp=$r 32 launches of 2\+ rows/{f=1;c=0} f{c++; if(c>60) exit; print}" $LOG | grep -aE "^\s+[0-9]" | head -16 | cut -c1-200
done
sed -i "s/SGLANG_HPU_DSV41_PP_TIMING=4/SGLANG_HPU_DSV41_PP_TIMING=2/" ~/boot_pd_decode_pp.sh
cp $LOG ~/boot_pd_decode_prof.log
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo PROF_DONE
