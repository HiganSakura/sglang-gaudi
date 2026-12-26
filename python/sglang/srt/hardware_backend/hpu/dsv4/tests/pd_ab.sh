#!/bin/bash
# A/B for the 600-token "3 of 4 equal to alone": the same boot (6 slots) with SGLANG_HPU_DSV41_MLA_ROWS=0.
cd ~; P=/opt/habana-venv/bin/python; LOG=~/boot_pd_decode.log
for i in $(seq 1 600); do grep -q "^SIX_DONE" ~/w0_six.out 2>/dev/null && break; sleep 10; done
sed -i "s/SGLANG_HPU_DSV41_MLA_ROWS=1/SGLANG_HPU_DSV41_MLA_ROWS=0/" ~/boot_pd_decode_pp.sh; grep -c "MLA_ROWS=0" ~/boot_pd_decode_pp.sh
echo "[$(date +%T)] bring-up (MLA_ROWS=0, 6 slots)"; timeout 1800 /home/user/pd_up_pp2.sh 2>&1 | grep -a "PD READY" | tail -1
$P -I probe/probe_decode_conc.py 30001 6 200 100 > /dev/null 2>&1
for n in 4 6; do echo "[$(date +%T)] N=$n"; timeout 900 $P -I probe/probe_decode_conc.py 30001 $n 200 600 2>&1 | LC_ALL=C grep -aE "^N=$n: " | cut -c1-110; done
echo "[$(date +%T)] N=4 200 tokens"; timeout 900 $P -I probe/probe_decode_conc.py 30001 4 200 200 2>&1 | LC_ALL=C grep -aE "^N=4: " | cut -c1-110
sed -i "s/SGLANG_HPU_DSV41_MLA_ROWS=0/SGLANG_HPU_DSV41_MLA_ROWS=1/" ~/boot_pd_decode_pp.sh
/home/user/probe/stop_server.sh > /dev/null; for p in $(pgrep -f "hpu_state/prox[y].py"); do kill $p; done
echo AB_DONE
